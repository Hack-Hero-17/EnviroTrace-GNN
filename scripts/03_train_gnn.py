"""Module II - train the three-head inverse inference GNN and evaluate it against
the non-model baselines.

    python scripts/03_train_gnn.py --epochs 60
"""

from __future__ import annotations

import argparse
import json

import _bootstrap as B  # noqa: F401
from envirotrace.dataset import load_split
from envirotrace.plots import baseline_comparison, per_mechanism_bars, training_curves
from envirotrace.rules import ambiguous_rule_groups, compile_library, edit_classes
from envirotrace.train import (TrainConfig, baseline_metrics, build_label_maps,
                               evaluate, to_graphs, train_model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    train_s = load_split(B.PROCESSED / "train.jsonl")
    valid_s = load_split(B.PROCESSED / "valid.jsonl")
    test_s = load_split(B.PROCESSED / "test.jsonl")
    maps = build_label_maps(train_s + valid_s + test_s)

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      hidden=args.hidden, layers=args.layers)
    if args.device:
        cfg.device = args.device

    lib = compile_library()
    edit_of = edit_classes(lib)
    ambiguous = {k: v for k, v in ambiguous_rule_groups(lib).items()
                 if any(r in maps.rules for r in v)}
    n_amb = sum(1 for s in test_s
                if len([r for r in ambiguous.get(edit_of.get(s.rule_id, ""), [])
                        if r in maps.rules]) > 1)

    print("=" * 78)
    print("MODULE II - INVERSE INFERENCE ENGINE")
    print("=" * 78)
    print(f"train/valid/test : {len(train_s)}/{len(valid_s)}/{len(test_s)}")
    print(f"rule classes     : {len(maps.rules)}   mechanisms: {len(maps.mechanisms)}")
    print(f"edit classes     : {len(set(edit_of[r] for r in maps.rules))}")
    print("\nintrinsic ambiguity of exact rule match - rules sharing one graph edit,")
    print("separable only by a filter on the parent, which the model cannot see:")
    for eid, rids in sorted(ambiguous.items()):
        present = [r for r in rids if r in maps.rules]
        if len(present) > 1:
            mechs = [next(x.mechanism for x in lib if x.rule_id == r) for r in present]
            print(f"  {eid}: {'/'.join(present)}  ({', '.join(mechs)})")
    print(f"test samples whose true rule is in such a group: {n_amb}/{len(test_s)} "
          f"({n_amb / max(1, len(test_s)):.1%})")
    print()

    model, info = train_model(train_s, valid_s, maps, cfg, B.ARTIFACTS,
                              edit_of=edit_of)

    print("\n" + "-" * 78)
    print("TEST SET (scaffold-disjoint from train)")
    print("-" * 78)
    # every (site, rule) label the corpus holds per product graph, for the
    # ambiguity-tolerant metrics
    alt_labels = {}
    for s in train_s + valid_s + test_s:
        alt_labels.setdefault(s.product_smiles, []).append(
            (set(s.site_indices), s.rule_id))

    test_metrics = evaluate(model, to_graphs(test_s, maps), maps, cfg.device,
                            edit_of=edit_of, alt_labels=alt_labels)
    for k in ("site_top1_accuracy", "site_f1", "site_roc_auc",
              "rule_top1_accuracy", "rule_top3_accuracy", "edit_top1_accuracy",
              "mechanism_accuracy", "joint_site_and_rule_accuracy"):
        print(f"  {k:<30} {test_metrics[k]:.4f}")
    print("  (edit_top1 is the number that matters for generating the parent;")
    print("   rule_top1 additionally demands the mechanism-specific rule id)")

    amb = test_metrics.get("ambiguity_tolerant")
    if amb:
        print("\n  ambiguity-tolerant (any chemically valid retro-step for that")
        print("  product counts; transformation is convergent, so one product can")
        print("  legitimately be the last step of several reactions):")
        for k, v in amb.items():
            print(f"    {k:<44} {v:.4f}")

    print("\n  per mechanism:")
    for mech, d in test_metrics["per_mechanism"].items():
        print(f"    {mech:<12} n={d['n']:<4} site@1={d['site_top1']:.3f} "
              f"edit@1={d['edit_top1']:.3f} rule@1={d['rule_top1']:.3f} "
              f"mech={d['mechanism']:.3f}")

    if test_metrics["per_source"]:
        print("\n  by provenance (rule_generated vs confirmed literature reactions):")
        for src, d in test_metrics["per_source"].items():
            print(f"    {src:<16} n={d['n']:<4} site@1={d['site_top1']:.3f} "
                  f"rule@1={d['rule_top1']:.3f}")

    if test_metrics["confusion_top"]:
        print("\n  most frequent rule confusions:")
        for row in test_metrics["confusion_top"][:6]:
            print(f"    {row['true']} -> {row['pred']}  x{row['count']}")

    print("\n" + "-" * 78)
    print("BASELINES  (measured so the model has something to beat)")
    print("-" * 78)
    base = baseline_metrics(train_s, test_s)
    for name, d in base.items():
        print(f"  {name:<26} " + "  ".join(f"{k}={v:.3f}" for k, v in d.items()))

    report = {
        "train_info": {k: v for k, v in info.items() if k != "history"},
        "test": test_metrics,
        "baselines": base,
        "config": vars(args),
    }
    (B.REPORTS / "module2_test_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    f1 = training_curves(info["history"], B.FIGURES / "training_curves.png")
    f2 = per_mechanism_bars(test_metrics["per_mechanism"],
                            B.FIGURES / "per_mechanism_accuracy.png")
    f3 = baseline_comparison([
        {"name": "majority class", "value": base["majority_class"]["rule_top1"]},
        {"name": "functional-group lookup table",
         "value": base["functional_group_lookup"]["rule_top1"]},
        {"name": "1-NN structural similarity",
         "value": base["nn_similarity"]["rule_top1"]},
        {"name": "ENVIROTRACE-GNN (Head B)",
         "value": test_metrics["rule_top1_accuracy"]},
    ], B.FIGURES / "baseline_comparison.png")

    print(f"\nwritten: {B.REPORTS / 'module2_test_report.json'}")
    for f in (f1, f2, f3):
        print(f"written: {f}")


if __name__ == "__main__":
    main()
