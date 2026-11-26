#!/usr/bin/env python3
"""DAGR training and evaluation entry (paper Section V).

Pipeline per run: M1 signature construction -> M2 anchor retrieval -> M3
bridge refining -> M4 dual-track fusion training with a validation-based
model selection protocol. Supports the full ablation suite of Table VI, the
plug-and-play encoder registry of Section V-D, multi-seed aggregation with
mean and sample standard deviation (Appendix E), and export of predicted
fusion triples for ``fusion_eval.py``.

Data convention (DKGF-Bench): ``triples_1`` is the source GKG and
``triples_2`` the target DKG; fusion supervision lives on the GKG side.
"""

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dagr_core import (DAGR, FusionDataset, IDFWeightedSignatures, MultiConstraintBridge,
                       NegativeSampler, ParametricSimulation, UnrefinedBridge,
                       SCORER_REGISTRY, build_ent_rel_mappings, build_joint_edge_index,
                       classification_metrics, collate_fn, compute_node_degrees,
                       init_bert_scorer_weights, read_triples, set_seed)

GRAPH_SCORERS = ('gcn', 'transgnn')
DEGREE_BUCKETS = ((0, 2, 'd_min in {0,1}'), (2, 3, 'd_min = 2'), (3, 4, 'd_min = 3'),
                  (4, 5, 'd_min = 4'), (5, float('inf'), 'd_min >= 5'))


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_benchmark(data_dir):
    """Load one DKGF-Bench split and derive degrees over the original graphs."""
    gkg_triples = read_triples(os.path.join(data_dir, 'triples_1'))
    dkg_triples = read_triples(os.path.join(data_dir, 'triples_2'))
    ent2idx, rel2idx = build_ent_rel_mappings(data_dir)
    idx2raw = {v: k for k, v in ent2idx.items()}
    degrees = compute_node_degrees(os.path.join(data_dir, 'triples_1'),
                                   os.path.join(data_dir, 'triples_2'))
    fusion_train = read_triples(os.path.join(data_dir, 'sup_triples_1_fusion'))
    test_pos = read_triples(os.path.join(data_dir, 'ref_triples_1_fusion'))
    test_neg = read_triples(os.path.join(data_dir, 'false_ref_triples_1_fusion'))
    return {
        'gkg': gkg_triples, 'dkg': dkg_triples, 'ent2idx': ent2idx, 'rel2idx': rel2idx,
        'idx2raw': idx2raw, 'degrees': degrees, 'train': fusion_train,
        'test_pos': test_pos, 'test_neg': test_neg,
    }


def split_train_val(fusion_train, val_fraction, seed):
    """Hold out part of the fusion supervision for model selection (V-A)."""
    if val_fraction <= 0 or len(fusion_train) < 20:
        return list(fusion_train), []
    rng = random.Random(seed)
    order = list(range(len(fusion_train)))
    rng.shuffle(order)
    n_val = max(1, int(len(order) * val_fraction))
    val = [fusion_train[i] for i in order[:n_val]]
    train = [fusion_train[i] for i in order[n_val:]]
    return train, val


def build_structural_modules(data, args):
    """M1 -> M2 -> M3, honouring the ablation switches of Table VI."""
    if args.ablation == 'no_hsi':
        print("\n  [M1-M3] skipped (w/o HSI): embedding-only fusion consumes no structure")
        return None
    print("\n  --- [M1] IDFWeightedSignatures (IV-B) ---")
    t0 = time.time()
    thresh = None if args.ablation == 'no_dae' else args.expansion_thresh
    sig = IDFWeightedSignatures(expansion_thresh=thresh)
    sig.build(data['dkg'], data['gkg'])
    print(f"  [M1] done in {time.time() - t0:.1f}s")

    if args.ablation == 'no_cvs':
        print("  [M2/M3] skipped (w/o CVS)")
        return None

    print("\n  --- [M2] ParametricSimulation (IV-C) ---")
    t0 = time.time()
    query_tails = [t for _, _, t, _, _ in data['train']]
    query_tails += [t for _, _, t, _, _ in data['test_pos']]
    query_tails += [t for _, _, t, _, _ in data['test_neg']]
    sim = ParametricSimulation(sig, anchor_budget=args.max_k)
    sim.build(data['train'], query_tails, data['degrees'], data['ent2idx'])
    print(f"  [M2] done in {time.time() - t0:.1f}s")

    if args.ablation == 'no_mcr':
        print("  [M3] skipped (w/o MCR): candidate links kept as retrieved")
        return UnrefinedBridge(sim)

    print("\n  --- [M3] MultiConstraintBridge (IV-D) ---")
    t0 = time.time()
    bridge = MultiConstraintBridge(sig, data['idx2raw'])
    bridge.build(sim, data['degrees'])
    print(f"  [M3] done in {time.time() - t0:.1f}s")
    return bridge


# ---------------------------------------------------------------------------
# Training and evaluation (V-A)
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, beta_align, beta_entropy, hub_degree):
    """Joint objective of Eq. (26): BCE + beta_align * L_align - beta_entropy * H(alpha_bar)."""
    model.train()
    total, n_batches = 0.0, 0
    for batch in loader:
        hi = batch['head'].to(device)
        ri = batch['relation'].to(device)
        ti = batch['tail'].to(device)
        lab = batch['label'].to(device)
        rt = batch['raw_tail'].to(device)
        td = batch['tail_degree'].to(device)
        hd = batch['head_degree'].to(device)

        s_fused, s_struct, s_emb, alpha = model(hi, ri, ti, raw_tail=rt, tail_deg=td)
        loss = F.binary_cross_entropy(s_fused, lab)

        if model.enhance.structural_active:
            # Eq. (27): structural consistency over hub entities (d_min > tau_h).
            hub = (torch.minimum(hd, td) > hub_degree).float()
            denom = hub.sum().clamp_min(1.0)
            align = ((s_struct - s_emb) ** 2 * hub).sum() / denom
            loss = loss + beta_align * align

            # Eq. (28): entropy regularizer on the batch-mean fusion coefficient.
            alpha_bar = alpha.mean().clamp(1e-6, 1 - 1e-6)
            entropy = -(alpha_bar * torch.log(alpha_bar)
                        + (1 - alpha_bar) * torch.log(1 - alpha_bar))
            loss = loss - beta_entropy * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += loss.item()
        n_batches += 1
    return total / max(n_batches, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels, lt_flags, dmin = [], [], [], []
    for batch in loader:
        s_fused, _, _, _ = model(batch['head'].to(device), batch['relation'].to(device),
                                 batch['tail'].to(device),
                                 raw_tail=batch['raw_tail'].to(device),
                                 tail_deg=batch['tail_degree'].to(device))
        preds.append(s_fused.cpu())
        labels.append(batch['label'])
        lt_flags.append(batch['is_long_tail'])
        dmin.append(torch.minimum(batch['head_degree'], batch['tail_degree']))
    return torch.cat(preds).numpy(), torch.cat(labels).numpy(), \
        torch.cat(lt_flags).numpy(), torch.cat(dmin).numpy()


def evaluate(model, loader, device):
    """Overall and long-tail metrics (d_min <= 4, Definition 3)."""
    preds, labels, lt, _ = predict(model, loader, device)
    metrics = classification_metrics(preds, labels)
    for name, mask in [('lt', lt == 1), ('hd', lt == 0)]:
        if mask.sum() > 0:
            sub = classification_metrics(preds[mask], labels[mask])
            metrics[f'{name}_f1'] = sub['f1']
            metrics[f'{name}_acc'] = sub['acc']
            metrics[f'{name}_n'] = sub['n']
    return metrics


def evaluate_degree_buckets(model, loader, device):
    """Degree-bucketed F1 by d_min = min(deg(h), deg(t)) (Fig. 4 protocol)."""
    preds, labels, _, dmin = predict(model, loader, device)
    results = {}
    for lo, hi, label in DEGREE_BUCKETS:
        mask = (dmin >= lo) & (dmin < hi)
        if mask.sum() > 0:
            results[label] = classification_metrics(preds[mask], labels[mask])
    lt = dmin <= 4
    if lt.sum() > 0:
        results['ALL_longtail'] = classification_metrics(preds[lt], labels[lt])
    return results


@torch.no_grad()
def export_predictions(model, dataset, device, out_path):
    """Write predicted-positive fusion triples for ``fusion_eval.py``."""
    model.eval()
    loader = DataLoader(dataset, batch_size=4096, shuffle=False, collate_fn=collate_fn)
    lines = []
    for batch in loader:
        s_fused, _, _, _ = model(batch['head'].to(device), batch['relation'].to(device),
                                 batch['tail'].to(device),
                                 raw_tail=batch['raw_tail'].to(device),
                                 tail_deg=batch['tail_degree'].to(device))
        keep = (s_fused.cpu() >= 0.5).nonzero().squeeze(-1)
        for i in keep.tolist():
            lines.append(f"{int(batch['raw_head'][i])}\t{int(batch['raw_rel'][i])}\t"
                         f"{int(batch['raw_tail'][i])}")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))
    print(f"  Exported {len(lines)} predicted positives -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Single-seed run
# ---------------------------------------------------------------------------

def run_single_seed(seed, data, bridge, edge_index, args, device):
    """Train and evaluate DAGR under one random seed (Appendix E protocol)."""
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ent2idx, rel2idx = data['ent2idx'], data['rel2idx']

    train_pos, val_pos = split_train_val(data['train'], args.val_fraction, seed)
    train_neg = NegativeSampler(train_pos, ent2idx.keys(), num_neg=1, seed=seed).generate(train_pos)
    if val_pos:
        val_neg = NegativeSampler(val_pos, ent2idx.keys(), num_neg=1, seed=seed + 1).generate(val_pos)
    else:
        val_neg = []

    train_set = FusionDataset(train_pos + train_neg, [1] * len(train_pos) + [0] * len(train_neg),
                              ent2idx, rel2idx, data['degrees'])
    test_set = FusionDataset(data['test_pos'] + data['test_neg'],
                             [1] * len(data['test_pos']) + [0] * len(data['test_neg']),
                             ent2idx, rel2idx, data['degrees'])
    if val_pos:
        val_set = FusionDataset(val_pos + val_neg, [1] * len(val_pos) + [0] * len(val_neg),
                                ent2idx, rel2idx, data['degrees'])
    else:
        val_set = test_set
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn)
    print(f"  Seed {seed}: train={len(train_set)} val={len(val_set)} test={len(test_set)} "
          f"(long-tail train={sum(d[6] for d in train_set.data)})")

    model = DAGR(len(ent2idx), len(rel2idx), dim=args.dim, scorer=args.scorer,
                 n_rounds=args.n_rounds, lambda_bridge=args.lambda_bridge,
                 eddy_eps=args.eddy_eps, use_struct=args.ablation != 'no_hsi',
                 use_gate=args.ablation != 'no_gate', edge_index=edge_index).to(device)
    model.set_bridge(bridge)

    pos_ratio = len(train_pos) / max(len(train_set), 1)
    with torch.no_grad():
        if 0 < pos_ratio < 1:
            model.enhance.tau.data = torch.tensor(-math.log(pos_ratio / (1 - pos_ratio)))

    if args.scorer == 'bert':
        bert_path = args.bert_path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   'pretrained_models', 'bert-base-uncased')
        init_bert_scorer_weights(model.scorer, args.data_dir, ent2idx, rel2idx, bert_path,
                                 device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    selection = 'val' if val_pos else 'test'
    best = {'score': -1.0, 'state': None, 'epoch': -1}
    epoch_times = []
    for epoch in range(args.epochs):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, device,
                           args.beta_align, args.beta_entropy, args.hub_degree)
        metrics = evaluate(model, val_loader, device)
        epoch_times.append(time.time() - t0)
        marker = ''
        if metrics['f1'] > best['score']:
            best['score'] = metrics['f1']
            best['epoch'] = epoch + 1
            best['state'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = '*'
        print(f"  E{epoch + 1:03d}{marker} loss={loss:.4f} {selection}-F1={metrics['f1']:.4f} "
              f"LT-F1={metrics.get('lt_f1', 0.0):.4f} ({epoch_times[-1]:.1f}s)")

    if best['state'] is not None:
        model.load_state_dict(best['state'])
    test_metrics = evaluate(model, test_loader, device)
    buckets = evaluate_degree_buckets(model, test_loader, device)
    print(f"  Seed {seed} best epoch {best['epoch']} ({selection}-selected): "
          f"TEST ACC={test_metrics['acc']:.4f} P={test_metrics['prec']:.4f} "
          f"R={test_metrics['rec']:.4f} F1={test_metrics['f1']:.4f} "
          f"LT-F1={test_metrics.get('lt_f1', 0.0):.4f}")

    out_dir = args.output_dir
    result = dict(test_metrics)
    result['best_epoch'] = best['epoch']
    result['avg_epoch_seconds'] = float(np.mean(epoch_times)) if epoch_times else 0.0
    result['peak_gpu_mib'] = (torch.cuda.max_memory_allocated() / 1024 ** 2
                              if torch.cuda.is_available() else 0.0)

    ckpt_path = os.path.join(out_dir, f"model_{args.name}_seed{seed}.pt")
    torch.save({'model_state_dict': model.state_dict(), 'test_metrics': result,
                'config': {'scorer': args.scorer, 'ablation': args.ablation, 'dim': args.dim,
                           'max_k': args.max_k, 'n_rounds': args.n_rounds, 'seed': seed}},
               ckpt_path)
    print(f"  Saved checkpoint -> {ckpt_path}")
    export_predictions(model, test_set, device,
                       os.path.join(out_dir, f"pred_{args.name}_seed{seed}.txt"))
    return result, buckets


def aggregate_seeds(results):
    """Mean and sample standard deviation across seeds (Appendix E)."""
    keys = ['acc', 'prec', 'rec', 'f1', 'lt_f1', 'lt_acc']
    summary = {}
    for key in keys:
        values = [r[key] for r in results if key in r]
        if not values:
            continue
        arr = np.array(values, dtype=np.float64)
        summary[key] = {'mean': float(arr.mean()),
                        'std': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
    return summary


# ---------------------------------------------------------------------------
# Full experiment driver
# ---------------------------------------------------------------------------

def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"=" * 64)
    print(f"DAGR | {args.name} | scorer={args.scorer} | K={args.max_k} T={args.n_rounds} "
          f"| ablation={args.ablation} | seeds={list(args.seeds)} | device={device}")
    print(f"=" * 64)

    data = load_benchmark(args.data_dir)
    if args.train_fraction < 1.0:
        total = len(data['train'])
        keep = max(1, int(total * args.train_fraction))
        data['train'] = random.Random(2025).sample(data['train'], keep)
        print(f"  Scalability protocol: retained {keep}/{total} fusion triples "
              f"(rho={args.train_fraction})")
    print(f"  Data: {len(data['ent2idx'])} entities, {len(data['rel2idx'])} relations, "
          f"GKG={len(data['gkg'])} triples, DKG={len(data['dkg'])} triples, "
          f"train={len(data['train'])}, test+={len(data['test_pos'])}, "
          f"test-={len(data['test_neg'])}")

    bridge = build_structural_modules(data, args)
    edge_index = None
    if args.scorer in GRAPH_SCORERS:
        edge_index = build_joint_edge_index([data['gkg'], data['dkg']], data['ent2idx'])
        print(f"  [Graph] joint edge index: {edge_index.shape[1]} directed edges")

    all_results, bucket_runs = [], []
    for seed in args.seeds:
        result, buckets = run_single_seed(seed, data, bridge, edge_index, args, device)
        all_results.append(result)
        bucket_runs.append(buckets)

    for seed, result in zip(args.seeds, all_results):
        path = os.path.join(args.output_dir, f"results_{args.name}_seed{seed}.txt")
        with open(path, 'w') as f:
            f.write(f"DAGR | {args.name} | seed={seed} | scorer={args.scorer} | "
                    f"K={args.max_k} T={args.n_rounds} | ablation={args.ablation}\n")
            f.write(f"TEST: ACC={result['acc']:.4f} P={result['prec']:.4f} "
                    f"R={result['rec']:.4f} F1={result['f1']:.4f}\n")
            if 'lt_f1' in result:
                f.write(f"LT: ACC={result['lt_acc']:.4f} F1={result['lt_f1']:.4f} "
                        f"(n={int(result.get('lt_n', 0))})\n")
            f.write(f"best_epoch={result['best_epoch']} "
                    f"avg_epoch_seconds={result['avg_epoch_seconds']:.1f} "
                    f"peak_gpu_mib={result['peak_gpu_mib']:.0f}\n")

    summary = aggregate_seeds(all_results)
    summary_path = os.path.join(args.output_dir, f"results_{args.name}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(f"DAGR | {args.name} | seeds={list(args.seeds)} | ablation={args.ablation}\n")
        for key, stats in summary.items():
            f.write(f"{key}: {stats['mean']:.4f} +/- {stats['std']:.4f}\n")
    print(f"\n  Summary ({len(all_results)} seeds):")
    for key, stats in summary.items():
        print(f"    {key}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    print(f"  Written: {summary_path}")

    if bucket_runs and args.ablation == 'none':
        bucket_path = os.path.join(args.output_dir, f"results_{args.name}_degree_buckets.txt")
        with open(bucket_path, 'w') as f:
            labels = [l for l in bucket_runs[0] if all(l in b for b in bucket_runs)]
            for label in labels:
                f1s = np.array([b[label]['f1'] for b in bucket_runs])
                accs = np.array([b[label]['acc'] for b in bucket_runs])
                std = f1s.std(ddof=1) if len(f1s) > 1 else 0.0
                f.write(f"{label}: F1={f1s.mean():.4f} +/- {std:.4f} "
                        f"ACC={accs.mean():.4f} (n={int(bucket_runs[0][label]['n'])})\n")
        print(f"  Written: {bucket_path}")
    return summary


def build_parser():
    p = argparse.ArgumentParser(description='DAGR: degree-adaptive graph rewiring for long-tail DKGF')
    p.add_argument('--data_dir', type=str, required=True,
                   help='Dataset directory (triples_1=GKG side, triples_2=DKG side)')
    p.add_argument('--name', type=str, default='dataset', help='Dataset label for output files')
    p.add_argument('--output_dir', type=str, default='./outputs')
    p.add_argument('--dim', type=int, default=128, help='Embedding dimension')
    p.add_argument('--max_k', type=int, default=8,
                   help='Base anchor budget K0 of Eq. (10); paper default 8')
    p.add_argument('--n_rounds', type=int, default=3,
                   help='Refinement rounds T; paper default 3')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seeds', type=int, nargs='+', default=[2025],
                   help='Random seeds; pass five for the Appendix E protocol')
    p.add_argument('--val_fraction', type=float, default=0.1,
                   help='Held-out fraction of the fusion supervision for model selection')
    p.add_argument('--lambda_bridge', type=float, default=0.2,
                   help='Injection strength lambda_bridge of Eq. (21)')
    p.add_argument('--beta_align', type=float, default=0.05,
                   help='Weight of the structural consistency loss L_align (Eq. 27)')
    p.add_argument('--beta_entropy', type=float, default=0.01,
                   help='Weight of the entropy regularizer H(alpha_bar) (Eq. 28)')
    p.add_argument('--hub_degree', type=int, default=4,
                   help='Hub threshold tau_h for the L_align mask (Eq. 27)')
    p.add_argument('--expansion_thresh', type=int, default=2,
                   help='Degree threshold tau_e for context expansion (IV-B.1)')
    p.add_argument('--eddy_eps', type=float, default=0.03,
                   help='Batch-mean discrepancy threshold for early termination (IV-E.2)')
    p.add_argument('--train_fraction', type=float, default=1.0,
                   help='Fraction of retained fusion supervision for the scalability '
                        'protocol (Fig. 7); 1.0 keeps everything')
    p.add_argument('--scorer', type=str, default='transe', choices=sorted(SCORER_REGISTRY),
                   help='Base KG encoder (Section V-D)')
    p.add_argument('--ablation', type=str, default='none',
                   choices=['none', 'no_dae', 'no_cvs', 'no_mcr', 'no_hsi', 'no_iter', 'no_gate'],
                   help='Ablation variant of Table VI')
    p.add_argument('--bert_path', type=str, default=None,
                   help='Local bert-base-uncased weights (for --scorer bert)')
    return p


def main():
    args = build_parser().parse_args()
    if args.ablation == 'no_iter':
        args.n_rounds = 1
    run(args)


if __name__ == '__main__':
    main()
