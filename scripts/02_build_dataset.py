"""Build the labelled corpus for Module II and partition it by scaffold.

    python scripts/02_build_dataset.py
"""

from __future__ import annotations

import json

import pandas as pd

import _bootstrap as B  # noqa: F401
from envirotrace.dataset import build_corpus, save_corpus, scaffold_split
from envirotrace.plots import corpus_composition
from envirotrace.rules import compile_library


def main() -> None:
    catalogue = pd.read_csv(B.RAW / "industrial_catalogue.csv")
    seed = pd.read_csv(B.RAW / "seed_reactions.csv")
    lib = compile_library()

    print("=" * 78)
    print("CORPUS CONSTRUCTION  (forward rule library x industrial catalogue)")
    print("=" * 78)
    print(f"catalogue compounds : {len(catalogue)}")
    print(f"rules in library    : {len(lib)}")
    print("applying every rule to every compatible parent ...\n")

    samples, stats = build_corpus(catalogue, seed, lib)
    splits = scaffold_split(samples)
    save_corpus(samples, splits, stats, B.PROCESSED)

    print(f"labelled reactions          : {stats['samples']}")
    print(f"unique product graphs       : {stats['unique_products']}")
    print(f"unique parents              : {stats['unique_parents']}")
    print(f"unique product scaffolds    : {stats['unique_scaffolds']}")
    print(f"rule classes retained       : {stats['rules_used']}")
    if stats["rules_dropped_low_support"]:
        print(f"rules dropped (low support) : {stats['rules_dropped_low_support']}")
    print(f"samples from literature     : {stats['literature_samples']}")
    print()
    print("atom-level supervision (design principle P3):")
    print(f"  atom labels total         : {stats['atom_level_labels']}")
    print(f"  positive (site) labels    : {stats['positive_atom_labels']}")
    print(f"  labels per reaction       : {stats['label_amplification_vs_molecule_level']}"
          f"  (molecule-level task gives 1)")
    print()
    print("convergence of the inverse problem (why Module IV exists):")
    print(f"  parents per product       : "
          f"{stats['degeneracy_index_parents_per_product']}")
    print(f"  products from >1 parent   : {stats['products_with_multiple_parents']}")
    print(f"  products from >1 rule     : {stats['products_with_multiple_rules']}")
    print()
    print("by mechanism :", stats["by_mechanism"])
    print("by branch    :", stats["by_branch"])
    print()
    print("compound-disjoint split (whole industrial compounds held out, with their")
    print("entire transformation cascade):")
    for name, part in splits.items():
        print(f"  {name:<6} {len(part):>5} samples  "
              f"{len({s.root_parent_smiles for s in part}):>4} root compounds  "
              f"{len({s.scaffold for s in part}):>3} scaffolds")
    print("  leakage checks (all must be 0):")
    print(f"    shared root compounds train/test : "
          f"{len({s.root_parent_smiles for s in splits['train']} & {s.root_parent_smiles for s in splits['test']})}")
    print(f"    shared product graphs train/test : "
          f"{len({s.product_smiles for s in splits['train']} & {s.product_smiles for s in splits['test']})}")
    print(f"  (shared Murcko scaffolds train/test: "
          f"{len({s.scaffold for s in splits['train']} & {s.scaffold for s in splits['test']})}"
          f" - unavoidable, the corpus has only "
          f"{stats['unique_scaffolds']} scaffolds, mostly benzene cores)")

    fig = corpus_composition(stats["by_mechanism"], B.FIGURES / "corpus_composition.png")
    print(f"\nwritten: {B.PROCESSED / 'corpus.csv'}")
    print(f"written: {B.PROCESSED / 'train.jsonl'} / valid.jsonl / test.jsonl")
    print(f"written: {fig}")


if __name__ == "__main__":
    main()
