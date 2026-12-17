"""Module II on the Tier 1 corpus, evaluated on top-k PARENT RECOVERY.

    python scripts/11_train_tier1.py --epochs 120

Reads  data/processed_tier1/
Writes artifacts_tier1/ (model, label maps, history) and
       artifacts/reports/tier1_module2_report.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import _bootstrap                                                  # noqa: F401
from _bootstrap import ROOT, REPORTS

from envirotrace.corpus_tier1 import load_split, load_templates
from envirotrace.retrieval import (Catalogue, SimilarityBaseline, ScoreWeights,
                                   TemplateEngine, rank_of, retrieve, top_k_hit)
from envirotrace.train import (TrainConfig, build_label_maps, evaluate,
                               load_model, to_graphs, train_model)

DATA = ROOT / "data" / "processed_tier1"
ART = ROOT / "artifacts_tier1"
KS = (1, 3, 5, 10)


def parent_recovery(test, engine, catalogue, model, maps, device,
                    use_model: bool, label: str, top_k_templates: int = 12,
                    weights=None, verify: bool = True, limit=None) -> dict:
    rows = test if limit is None else test[:limit]
    hits = {k: 0 for k in KS}
    ranks, n = [], 0
    by_mech = defaultdict(lambda: {"n": 0, "top5": 0})
    n_cand = 0
    for s in rows:
        cands = retrieve(s.product_smiles, engine, catalogue, model, maps,
                         device=device, top_k_templates=top_k_templates,
                         weights=weights, use_model=use_model, verify=verify)
        n += 1
        n_cand += len(cands)
        for k in KS:
            hits[k] += int(top_k_hit(cands, s.parent_smiles, k))
        r = rank_of(cands, s.parent_smiles)
        if r:
            ranks.append(r)
        by_mech[s.mechanism]["n"] += 1
        by_mech[s.mechanism]["top5"] += int(top_k_hit(cands, s.parent_smiles, 5))
    n = max(1, n)
    mrr = sum(1.0 / r for r in ranks) / n
    return {
        "label": label, "n": n,
        **{f"top{k}": round(hits[k] / n, 4) for k in KS},
        "mrr": round(mrr, 4),
        "recall_at_any_rank": round(len(ranks) / n, 4),
        "mean_candidates_per_product": round(n_cand / n, 1),
        "per_mechanism_top5": {
            k: {"n": v["n"], "top5": round(v["top5"] / max(1, v["n"]), 4)}
            for k, v in sorted(by_mech.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=160)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=45)
    ap.add_argument("--device", default=None)
    ap.add_argument("--top-k-templates", type=int, default=25)
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="evaluate retrieval on the first N test products only")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    train_s = load_split(DATA / "train.jsonl")
    valid_s = load_split(DATA / "valid.jsonl")
    test_s = load_split(DATA / "test.jsonl")
    templates = load_templates(DATA / "tier1_template_library.csv")
    universe = pd.read_csv(DATA / "candidate_universe.csv")
    aux_path = DATA / "envipath_rules.csv"
    aux_rules = (pd.read_csv(aux_path).to_dict("records")
                 if aux_path.exists() else [])

    print("=" * 78)
    print("MODULE II - Tier 1 confirmed reactions only")
    print("=" * 78)
    print(f"  train {len(train_s)}  valid {len(valid_s)}  test {len(test_s)}")
    print(f"  template classes {len(templates)}   catalogue {len(universe)}")

    # the label space is the training-derived library; nothing from the holdouts
    maps = build_label_maps(train_s + valid_s)
    covered = [s for s in test_s if s.rule_id]
    print(f"  held-out reactions the library covers: {len(covered)}/{len(test_s)} "
          f"({len(covered) / max(1, len(test_s)):.1%})")
    print(f"  Head B classes {len(maps.rules)}   Head C classes {len(maps.mechanisms)} "
          f"({maps.mechanisms})")
    unlab = sum(1 for s in train_s if s.mechanism == "unspecified")
    print(f"  mechanism masked in training: {unlab}/{len(train_s)} samples")

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      hidden=args.hidden, layers=args.layers,
                      patience=args.patience)
    if args.device:
        cfg.device = args.device

    if args.skip_train and (ART / "module2_gnn.pt").exists():
        model, maps = load_model(ART / "module2_gnn.pt", cfg.device)
        info = {"note": "loaded from disk"}
    else:
        model, info = train_model(train_s, valid_s, maps, cfg, ART)

    # ---------------------------------------------------------------- heads
    print("\n" + "=" * 78)
    print("HEAD-LEVEL METRICS (diagnostic)")
    print("=" * 78)
    gte = to_graphs(test_s, maps)
    head = evaluate(model, gte, maps, cfg.device)
    for k in ("n", "site_top1_accuracy", "site_f1", "site_roc_auc",
              "rule_top1_accuracy", "rule_top3_accuracy", "mechanism_accuracy",
              "n_mechanism_labelled"):
        v = head[k]
        print(f"  {k:28s} {v if isinstance(v, int) else round(v, 4)}")

    # ------------------------------------------------- parent recovery, top-k
    print("\n" + "=" * 78)
    print("PARENT RECOVERY ON HELD-OUT CONFIRMED REACTIONS (the headline metric)")
    print("=" * 78)
    engine = TemplateEngine(templates, aux_rules=aux_rules)
    print(f"  mined templates {len(templates)} + "
          f"{len(engine.aux)} published enviPath rules")
    catalogue = Catalogue(universe)
    results = []

    print("\n  [1/4] full system (GNN policy + templates + catalogue)")
    results.append(parent_recovery(test_s, engine, catalogue, model, maps,
                                   cfg.device, True, "envirotrace_full",
                                   args.top_k_templates, limit=args.eval_limit))
    results.append(parent_recovery(covered, engine, catalogue, model, maps,
                                   cfg.device, True,
                                   "envirotrace_full (library-covered subset)",
                                   args.top_k_templates, limit=args.eval_limit))

    print("  [2/4] control: same templates, ranked by corpus frequency, NO model")
    results.append(parent_recovery(test_s, engine, catalogue, model, maps,
                                   cfg.device, False, "templates_only_no_model",
                                   args.top_k_templates, limit=args.eval_limit))

    print("  [3/4] ablation: GNN templates, Head A site term switched off")
    w = ScoreWeights(w_site=0.0)
    results.append(parent_recovery(test_s, engine, catalogue, model, maps,
                                   cfg.device, True, "no_site_head",
                                   args.top_k_templates, weights=w,
                                   limit=args.eval_limit))

    print("  [4/4] baseline: Morgan-fingerprint catalogue similarity")
    sim = SimilarityBaseline(catalogue)
    rows = test_s if args.eval_limit is None else test_s[:args.eval_limit]
    hits = {k: 0 for k in KS}
    for s in rows:
        ranked = sim.rank(s.product_smiles, k=max(KS))
        for k in KS:
            hits[k] += int(top_k_hit(ranked, s.parent_smiles, k))
    n = max(1, len(rows))
    results.append({"label": "fingerprint_similarity_baseline", "n": n,
                    **{f"top{k}": round(hits[k] / n, 4) for k in KS}})

    print("\n  " + f"{'system':34s}" + "".join(f"{'top-' + str(k):>8s}" for k in KS)
          + f"{'MRR':>8s}{'cands':>8s}")
    print("  " + "-" * 74)
    for r in results:
        print(f"  {r['label']:34s}"
              + "".join(f"{r.get('top' + str(k), 0):8.3f}" for k in KS)
              + f"{r.get('mrr', 0):8.3f}{r.get('mean_candidates_per_product', 0):8.1f}")

    full = results[0]
    sub = results[1]
    ctrl = results[2]
    print(f"\n  headline  top-5 parent recovery = {full['top5']:.1%} on every "
          "held-out confirmed reaction")
    print(f"            top-5 parent recovery = {sub['top5']:.1%} where the mined "
          "library has a template at all")
    print(f"  the model buys {full['top5'] - ctrl['top5']:+.1%} top-5 over the "
          "no-model control at a matched search budget")

    report = {"splits": {"train": len(train_s), "valid": len(valid_s),
                         "test": len(test_s)},
              "template_classes": len(templates),
              "catalogue_size": len(universe),
              "train_info": {k: v for k, v in info.items() if k != "history"},
              "head_metrics": head,
              "parent_recovery": results}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "tier1_module2_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten -> {REPORTS / 'tier1_module2_report.json'}")


if __name__ == "__main__":
    main()
