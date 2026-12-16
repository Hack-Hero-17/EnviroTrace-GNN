"""Module I - mine reverse transformation rules from confirmed reaction pairs,
validate them by round trip, and cross-check the hand-written unified library
against the same literature pairs.

    python scripts/01_mine_rules.py
"""

from __future__ import annotations

import json

import pandas as pd

import _bootstrap as B  # noqa: F401  (sys.path side effect)
from envirotrace.module1_mining import library_coverage, mine_rules, save_mined
from envirotrace.rules import compile_library, library_summary


def main() -> None:
    pairs = pd.read_csv(B.RAW / "seed_reactions.csv")
    print("=" * 78)
    print("MODULE I - TRANSFORMATION RULE MINING")
    print("=" * 78)
    print(f"confirmed substrate/product pairs loaded : {len(pairs)}")
    print(f"mechanisms represented                   : "
          f"{', '.join(sorted(pairs['mechanism'].unique()))}\n")

    lib = compile_library(verbose=True)
    print(library_summary(lib))
    print()

    # ---- mine templates from the pairs ----------------------------------
    mined, stats = mine_rules(pairs)
    save_mined(mined, stats, B.PROCESSED)

    print("-" * 78)
    print("mined reverse templates")
    print("-" * 78)
    print(f"templates extracted   : {stats['templates_extracted']} / {stats['pairs_in']}")
    print(f"round-trip validated  : {stats['validated']} "
          f"({stats['validation_rate']:.1%})")
    print(f"quarantined           : {stats['quarantined']}")
    print(f"extraction failures   : {stats['extraction_failures']}")
    print(f"mean site size (atoms): {stats['mean_site_size']}")
    print("\nby mechanism (validated / extracted):")
    for mech, d in stats["by_mechanism"].items():
        print(f"  {mech:<12} {d['validated']:>3} / {d['extracted']:<3}")
    if stats["quarantine_reasons"]:
        print("\nquarantine reasons:")
        for reason, n in stats["quarantine_reasons"].items():
            print(f"  {n:>3}  {reason}")

    print("\nexample validated reverse templates (product >> parent):")
    shown = 0
    for r in mined:
        if r.validated and shown < 6:
            print(f"  [{r.mechanism:<11}] {r.pair_id}")
            print(f"      {r.reverse_template}")
            shown += 1

    # ---- cross-check the unified library against real data --------------
    cov = library_coverage(pairs, lib)
    (B.REPORTS / "module1_library_coverage.json").write_text(
        json.dumps(cov, indent=2), encoding="utf-8")
    pd.DataFrame(cov["detail"]).to_csv(
        B.REPORTS / "module1_library_coverage.csv", index=False)

    s = cov["summary"]
    print("\n" + "-" * 78)
    print("unified library cross-check against the literature pairs")
    print("-" * 78)
    print(f"pairs reproduced by a library rule : {s['reproduced_by_library']}"
          f"/{s['pairs']}  ({s['coverage']:.1%})")
    print(f"correct mechanism tag offered      : {s['mechanism_recovered']}"
          f"/{s['pairs']}  ({s['mechanism_recovery_rate']:.1%})")
    print("\nper mechanism (n / reproduced / mechanism recovered):")
    for mech, d in s["per_mechanism"].items():
        print(f"  {mech:<12} {d['n']:>3} / {d['covered']:>3} / {d['mech_correct']:>3}")

    uncovered = [r["pair"] for r in cov["detail"] if not r["covered"]]
    if uncovered:
        print(f"\nnot reproduced by any rule ({len(uncovered)}) - the honest "
              f"coverage gap of the current library:")
        for p in uncovered[:12]:
            print(f"  - {p}")

    print(f"\nwritten: {B.PROCESSED / 'mined_rules.csv'}")
    print(f"written: {B.PROCESSED / 'module1_mining_stats.json'}")
    print(f"written: {B.REPORTS / 'module1_library_coverage.csv'}")


if __name__ == "__main__":
    main()
