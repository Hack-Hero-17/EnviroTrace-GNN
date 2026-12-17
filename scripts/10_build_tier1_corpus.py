"""Module I at Tier 1 scale: mine a reverse template library from confirmed
environmental transformations and build the corpus Module II trains on.

    python scripts/10_build_tier1_corpus.py [--min-support 3]

Reads  data/Tier1/**            (confirmed reactions + candidate universe)
Writes data/processed_tier1/    (template library, corpus, scaffold split)
       artifacts/reports/tier1_*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap                                                  # noqa: F401
from _bootstrap import ROOT, REPORTS

from envirotrace.corpus_tier1 import (assign_templates, build_samples,
                                      build_templates, corpus_stats, mine_tier1,
                                      save, split_reactions)
from envirotrace.tier1 import load_all, load_candidate_universe

TIER1 = ROOT / "data" / "Tier1"
OUT = ROOT / "data" / "processed_tier1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-support", type=int, default=3,
                    help="smallest number of confirmed reactions a template class "
                         "must carry to be learnable")
    ap.add_argument("--radii", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()

    print("=" * 78)
    print("TIER 1 - confirmed environmental transformations")
    print("=" * 78)
    pairs, src_stats = load_all(TIER1)
    if pairs.empty:
        raise SystemExit("no Tier 1 reactions found under data/Tier1/")

    for name, n in src_stats["pairs_read_per_file"].items():
        print(f"  {name:38s} {n:6d} pairs")
    print(f"  {'-' * 38} {'-' * 6}")
    print(f"  {'parsed, deduplicated':38s} {src_stats['pairs']:6d} pairs "
          f"({src_stats['duplicate_edges_removed']} duplicate edges removed)")
    print(f"  substrates {src_stats['unique_substrates']}, "
          f"products {src_stats['unique_products']}")
    print("\n  mechanism labels, by how the label was established:")
    for k, v in sorted(src_stats["mechanism_label_provenance"].items()):
        print(f"    {k:22s} {v:6d}")
    print("  mechanism distribution:")
    for k, v in sorted(src_stats["by_mechanism"].items(), key=lambda kv: -kv[1]):
        print(f"    {k:22s} {v:6d}")
    print("  NB 'unspecified' is a label the sources do not state; those reactions")
    print("     train Heads A and B and are MASKED OUT of the mechanism loss.")

    print("\n" + "=" * 78)
    print("MODULE I - reverse template mining with round-trip validation")
    print("=" * 78)
    reactions, mstats = mine_tier1(pairs, radii=tuple(args.radii))

    print(f"\n  pairs mined                  {mstats['mined']}")
    print(f"  round-trip validated         {mstats['validated']} "
          f"({mstats['validation_rate']:.1%})")
    print(f"  quarantined                  {mstats['quarantined']}")
    for reason, n in sorted(mstats["quarantine_reasons"].items(),
                            key=lambda kv: -kv[1]):
        if reason:
            print(f"      {reason[:60]:60s} {n}")
    print(f"  template radius used         {mstats['by_template_radius']} "
          "(0 = minimal, 1 = widened fallback)")

    # --- split BEFORE the library is built ---------------------------------
    validated = [r for r in reactions if r.validated]
    rsplits = split_reactions(validated)
    print("\n  scaffold-disjoint split of the confirmed reactions:")
    for k, v in rsplits.items():
        print(f"    {k:6s} {len(v):5d}")

    print("\n" + "=" * 78)
    print("TEMPLATE LIBRARY - built from the TRAINING split only")
    print("=" * 78)
    templates, tstats = build_templates(rsplits["train"], args.min_support)
    assign_templates(reactions, templates)
    mstats.update(tstats)

    print(f"  distinct templates in train  {tstats['distinct_templates_in_train']}")
    print(f"  classes with support >= {args.min_support:<4d} "
          f"{tstats['template_classes_kept']}")
    cov = {k: sum(1 for r in v if r.template_id) / max(1, len(v))
           for k, v in rsplits.items()}
    print(f"  share of each split the library covers: "
          + "  ".join(f"{k} {v:.1%}" for k, v in cov.items()))
    print("  A held-out reaction the library does not cover is KEPT in the test set.")
    print("  It is a reaction the system cannot solve, and dropping it would")
    print("  flatter every recovery number below.")

    print("\n  largest template classes:")
    for t in templates[:10]:
        print(f"    {t.template_id}  n={t.support:4d}  {t.mechanism:12s} "
              f"{t.reverse_template[:62]}")

    print("\n" + "=" * 78)
    print("CORPUS FOR MODULE II")
    print("=" * 78)
    # train and valid need a label; test keeps everything it was dealt
    splits = {
        "train": build_samples(rsplits["train"], require_template=True),
        # valid mirrors test, uncovered reactions included, so anything tuned on
        # it is tuned on the mix the system will actually face
        "valid": build_samples(rsplits["valid"], require_template=False),
        "test": build_samples(rsplits["test"], require_template=False),
    }
    samples = splits["train"] + splits["valid"] + splits["test"]
    cstats = corpus_stats(samples)
    for k in ("samples", "unique_products", "unique_parents", "unique_scaffolds",
              "template_classes", "mean_site_atoms", "atom_level_labels",
              "mechanism_labelled_share", "degeneracy_index_parents_per_product",
              "products_with_multiple_parents"):
        print(f"  {k:42s} {cstats[k]}")
    print("\n  corpus split:")
    for k, v in splits.items():
        lab = sum(1 for s in v if s.rule_id)
        print(f"    {k:6s} {len(v):5d}   ({lab} with a library template)")

    save(reactions, templates, samples, splits, mstats, cstats, OUT)

    # enviPath's own curated rule library, exported for Module III.  It is an
    # independent published resource rather than something mined from this
    # project's training split, so it widens candidate generation for chemistry
    # the mined library does not cover.
    from envirotrace.envipath import load_packages
    ep_rules = []
    for pkg in load_packages(TIER1 / "biotic_eawag"):
        for r in pkg.rules:
            ep_rules.append({
                "rule_id": r.rule_id, "name": r.name, "description": r.description,
                "forward_smirks": r.forward_smirks,
                "reverse_smirks": r.reverse_smirks,
                "package": r.package, "composite": r.composite,
                "mechanism": r.mechanism,
            })
    if ep_rules:
        import pandas as _pd
        _pd.DataFrame(ep_rules).drop_duplicates(subset="reverse_smirks").to_csv(
            OUT / "envipath_rules.csv", index=False)
        print(f"\n  enviPath curated rules exported: {len(ep_rules)}")

    print("\n" + "=" * 78)
    print("CANDIDATE UNIVERSE (Module III retrieval, P4)")
    print("=" * 78)
    universe = load_candidate_universe(
        TIER1 / "candidate_universe" / "S60_SWISSPEST19.xlsx",
        TIER1 / "biotic_eawag" / "EawagTPandParents.xlsx",
        TIER1 / "abiotic_epa_cts" / "epa_chet_chemicals_all.csv",
        TIER1 / "biotic_eawag",
    )
    universe.to_csv(OUT / "candidate_universe.csv", index=False)
    print(f"  {len(universe)} retrievable compounds, "
          f"{int(universe.is_endpoint.sum())} recorded as applied parents")
    print(f"  by source: {dict(universe.source.value_counts())}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "tier1_sources.json").write_text(
        json.dumps(src_stats, indent=2), encoding="utf-8")
    print(f"\nwritten -> {OUT}")


if __name__ == "__main__":
    main()
