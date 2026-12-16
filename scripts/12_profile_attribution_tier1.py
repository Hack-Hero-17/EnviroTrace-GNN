"""Module IV on Tier 1: does joint profile inference beat per-product inference?

This is the proposal's principal experiment, run on confirmed environmental
reactions rather than on reactions the system generated for itself.

A profile is built from a real parent that has several confirmed transformation
products in the Tier 1 corpus.  The parent is hidden, the products are presented
together as one co-detected signature, and two inferences are compared:

    per-product   each product attributed on its own; the parent set is the union
                  of the per-product top-1 answers
    joint         weighted set cover over the whole signature

    python scripts/12_profile_attribution_tier1.py [--min-products 3]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import pandas as pd

import _bootstrap                                                  # noqa: F401
from _bootstrap import ROOT, REPORTS

from envirotrace.chem import inchikey14
from envirotrace.corpus_tier1 import load_split, load_templates
from envirotrace.profile import Detection, attribute_profile
from envirotrace.retrieval import Catalogue, TemplateEngine, retrieve
from envirotrace.train import load_model

DATA = ROOT / "data" / "processed_tier1"
ART = ROOT / "artifacts_tier1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-products", type=int, default=3)
    ap.add_argument("--max-profiles", type=int, default=60)
    ap.add_argument("--parsimony", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    templates = load_templates(DATA / "tier1_template_library.csv")
    engine = TemplateEngine(templates)
    catalogue = Catalogue(pd.read_csv(DATA / "candidate_universe.csv"))
    model, maps = load_model(ART / "module2_gnn.pt", args.device)

    # profiles are built from the held-out partitions only
    samples = load_split(DATA / "valid.jsonl") + load_split(DATA / "test.jsonl")
    by_parent = defaultdict(list)
    for s in samples:
        by_parent[s.parent_smiles].append(s)
    profiles = [(p, v) for p, v in by_parent.items()
                if len(v) >= args.min_products][:args.max_profiles]

    print("=" * 78)
    print("MODULE IV - joint profile inference vs per-product inference")
    print("=" * 78)
    print(f"  {len(profiles)} held-out parents with >= {args.min_products} "
          "confirmed co-detected products")

    single_hit = joint_hit = 0
    single_set_sizes, joint_set_sizes = [], []
    residuals, coverages = [], []
    worked_example = None

    for parent, members in profiles:
        target = inchikey14(parent)
        products = sorted({m.product_smiles for m in members})
        cands = {p: retrieve(p, engine, catalogue, model, maps, device=args.device)
                 for p in products}

        # per-product inference: every product answered on its own
        per_product_top1 = {inchikey14(c[0].parent_smiles)
                            for c in cands.values() if c}
        single_hit += int(target in per_product_top1)
        single_set_sizes.append(len(per_product_top1))

        # joint inference over the whole signature
        dets = [Detection(p, abundance=1.0, id_confidence=1.0) for p in products]
        res = attribute_profile(dets, cands, parsimony=args.parsimony)
        picked = {inchikey14(a.parent_smiles) for a in res.parents}
        joint_hit += int(target in picked)
        joint_set_sizes.append(len(res.parents))
        residuals.append(len(res.residual) / max(1, len(products)))
        coverages.append(res.coverage)

        if worked_example is None and target in picked and len(products) >= 3:
            worked_example = {
                "true_parent": parent,
                "true_parent_name": members[0].parent_name,
                "co_detected_products": products,
                "per_product_distinct_top1_parents": len(per_product_top1),
                "joint_parent_set": [a.parent_smiles for a in res.parents],
                "joint_set_size": len(res.parents),
                "coverage": round(res.coverage, 3),
                "residual": res.residual,
                "alternatives_of_comparable_cost": [a[0] for a in res.alternatives],
            }

    n = max(1, len(profiles))
    print(f"\n  {'metric':46s}{'per-product':>14s}{'joint':>10s}")
    print("  " + "-" * 70)
    print(f"  {'true parent recovered':46s}"
          f"{single_hit / n:14.3f}{joint_hit / n:10.3f}")
    print(f"  {'mean size of the parent set returned':46s}"
          f"{sum(single_set_sizes) / n:14.2f}{sum(joint_set_sizes) / n:10.2f}")
    print(f"\n  joint inference leaves {sum(residuals) / n:.1%} of the signature "
          "unexplained (reported, not forced)")
    print(f"  mean abundance-weighted coverage {sum(coverages) / n:.1%}")

    # Recovery alone flatters per-product inference: it nominates several parents
    # per discharge and is credited whenever any of them is right.  What an
    # analyst pays for is a short list, so the comparable figure is recovery per
    # nominated parent.
    p_single = single_hit / max(1e-9, sum(single_set_sizes))
    p_joint = joint_hit / max(1e-9, sum(joint_set_sizes))
    print(f"  {'recovery per nominated parent (precision)':46s}"
          f"{p_single:14.3f}{p_joint:10.3f}")
    print("\n  Recovery alone flatters per-product inference, which nominates "
          f"{sum(single_set_sizes) / n:.1f}")
    print(f"  parents per discharge against {sum(joint_set_sizes) / n:.1f} for joint "
          f"inference and is credited")
    print(f"  whenever any of them is right.  Per nominated parent, joint inference "
          f"is {p_joint / max(1e-9, p_single):.1f}x")
    print("  more precise - the convergent ambiguity it is there to resolve.")

    if worked_example:
        print("\n  worked example:")
        print(f"    true parent      {worked_example['true_parent_name']} "
              f"({worked_example['true_parent']})")
        print(f"    co-detected      {len(worked_example['co_detected_products'])} products")
        print(f"    per-product      {worked_example['per_product_distinct_top1_parents']} "
              "distinct parents nominated")
        print(f"    joint            {worked_example['joint_set_size']} parent(s), "
              f"coverage {worked_example['coverage']:.0%}, "
              f"residual {len(worked_example['residual'])}")

    report = {
        "profiles": len(profiles),
        "min_products_per_profile": args.min_products,
        "parsimony": args.parsimony,
        "per_product": {
            "parent_recovered": round(single_hit / n, 4),
            "mean_parent_set_size": round(sum(single_set_sizes) / n, 3),
            "precision_per_nominated_parent": round(p_single, 4)},
        "joint": {
            "parent_recovered": round(joint_hit / n, 4),
            "mean_parent_set_size": round(sum(joint_set_sizes) / n, 3),
            "precision_per_nominated_parent": round(p_joint, 4),
            "mean_residual_fraction": round(sum(residuals) / n, 4),
            "mean_coverage": round(sum(coverages) / n, 4)},
        "worked_example": worked_example,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "tier1_module4_profile.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten -> {REPORTS / 'tier1_module4_profile.json'}")


if __name__ == "__main__":
    main()
