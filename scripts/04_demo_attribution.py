"""End-to-end demonstration: detected transformation products -> parent attribution.

Takes a set of parents as the (hidden) ground truth, lets the frozen forward engine
generate the products an analyst would detect, then runs the trained GNN, reverse
rule application, forward verification and profile-level set cover over those
products alone - and reports what it recovered, plus the residual it could not
explain.

    python scripts/04_demo_attribution.py
    python scripts/04_demo_attribution.py --product "Oc1ccc(Cl)cc1Cl"
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

import _bootstrap as B  # noqa: F401
from envirotrace.chem import canonical, molecular_formula, exact_mass
from envirotrace.dataset import load_split
from envirotrace.infer import (CandidateGenerator, ForwardEngine, attribute_profile,
                               predict, simulate_sample)
from envirotrace.plots import draw_site_prediction
from envirotrace.train import load_model

SCENARIOS = {
    "textile_district": ["Methyl_orange", "4-Nonylphenol", "Disperse_Orange_3"],
    "metal_finishing_estate": ["Tetrachloroethylene", "1H-Benzotriazole",
                               "Tributyl_phosphate"],
    "municipal_wwtp": ["Di-2-ethylhexyl_phthalate", "Triclosan", "Venlafaxine"],
}


def single_product_report(model, maps, gen, smiles: str, device: str) -> None:
    pred = predict(model, maps, smiles, device=device)
    if pred is None:
        print(f"could not parse {smiles}")
        return
    print("=" * 78)
    print(f"DETECTED PRODUCT : {pred.product_smiles}")
    print(f"formula {molecular_formula(pred.product_smiles)}   "
          f"exact mass {exact_mass(pred.product_smiles):.4f}")
    print("=" * 78)
    print("Head A - transformation site")
    top = sorted(range(len(pred.site_probs)),
                 key=lambda i: -pred.site_probs[i])[:5]
    for i in top:
        print(f"   atom {i:>3}  p(site) = {pred.site_probs[i]:.3f}")
    print(f"   sites above threshold: {pred.predicted_site}")
    print("\nHead B - structural edit (reverse rule)")
    for rid, p in pred.rule_ranking:
        rule = gen.rules.get(rid)
        print(f"   {rid}  p={p:.3f}  {rule.name if rule else '?'}"
              f"  [{rule.mechanism if rule else '?'}]")
    print("\nHead C - mechanism")
    for m, p in pred.mechanism_ranking:
        print(f"   {m:<12} p={p:.3f}")

    cands = gen.candidates_for(pred)
    print(f"\nModule III - parent candidates ({len(cands)}; "
          f"{sum(1 for c in cands if c.verified)} pass forward verification)")
    print(f"   {'rank':<5}{'score':<8}{'verif':<7}{'cat':<5}{'parent'}")
    for i, c in enumerate(cands[:10], 1):
        print(f"   {i:<5}{c.score:<8.3f}{str(c.verified):<7}{str(c.in_catalogue):<5}"
              f"{c.parent_name}  {c.parent_smiles}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="textile_district", choices=list(SCENARIOS))
    ap.add_argument("--product", default=None,
                    help="SMILES of a single detected product to analyse")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    catalogue = pd.read_csv(B.RAW / "industrial_catalogue.csv")
    engine = ForwardEngine(cache_path=B.PROCESSED / "forward_cache.json")
    model, maps = load_model(B.ARTIFACTS / "module2_gnn.pt", device=args.device)
    gen = CandidateGenerator(catalogue, engine, site_context=args.scenario)

    if args.product:
        single_product_report(model, maps, gen, args.product, args.device)
        engine.save()
        return

    # ---- scenario: simulate a discharge, then attribute it ---------------
    parents = SCENARIOS[args.scenario]
    observed, truth = simulate_sample(parents, catalogue, engine)
    print("=" * 78)
    print(f"SCENARIO: {args.scenario}")
    print("=" * 78)
    print("ground truth discharged parents (hidden from the pipeline):")
    for p in parents:
        print(f"   {p}  -> {len(truth.get(p, []))} products deposited")
    print(f"\ndetected profile: {len(observed)} co-detected transformation products")
    for s in observed:
        print(f"   {molecular_formula(s):<14} {s}")

    result = attribute_profile(observed, gen, model, maps, device=args.device)

    print("\n" + "-" * 78)
    print("MODULE IV - PROFILE ATTRIBUTION (greedy weighted set cover)")
    print("-" * 78)
    if not result.attributed:
        print("   no parent passed verification - nothing attributed")
    for i, a in enumerate(result.attributed, 1):
        print(f"{i}. {a['parent_name']}   score={a['score']:.3f}   "
              f"sector={a['sector']}")
        print(f"   explains {a['n_explained']}/{len(observed)} detected products"
              f"   mechanisms={a['mechanisms'] or '-'}")
    print(f"\nunexplained residual: {len(result.residual)}/{len(observed)} products"
          f"  (reported, not forced into an attribution)")
    for s in result.residual:
        print(f"   {s}")

    recovered = {a["parent_name"] for a in result.attributed}
    target = set(parents)
    tp = len(recovered & target)
    print("\n" + "-" * 78)
    print("attribution performance against the hidden ground truth")
    print("-" * 78)
    print(f"   parents recovered : {sorted(recovered & target)}")
    print(f"   missed            : {sorted(target - recovered)}")
    print(f"   extra proposed    : {sorted(recovered - target)}")
    print(f"   precision {tp / max(1, len(recovered)):.3f}   "
          f"recall {tp / max(1, len(target)):.3f}")
    deg = result.degeneracy
    if deg:
        print(f"\n   degeneracy index (verified parents per product): "
              f"{sum(deg.values()) / len(deg):.2f}")
        worst = sorted(deg.items(), key=lambda kv: -kv[1])[:3]
        for smi, n in worst:
            print(f"     {n:>3} verified parents for {smi}")

    # ---- a site-prediction picture for the report ------------------------
    test_s = load_split(B.PROCESSED / "test.jsonl")
    if test_s:
        s = test_s[0]
        pred = predict(model, maps, s.product_smiles, device=args.device)
        if pred is not None:
            out = draw_site_prediction(
                s.product_smiles, pred.site_probs, s.site_indices,
                B.FIGURES / "site_prediction_example.png")
            print(f"\nwritten: {out}")
            print(f"   (aqua = correctly localised site, orange = false positive, "
                  f"grey = missed; true rule {s.rule_id}, predicted {pred.top_rule})")

    (B.REPORTS / f"module4_attribution_{args.scenario}.json").write_text(
        json.dumps({
            "scenario": args.scenario,
            "ground_truth_parents": parents,
            "observed_products": observed,
            "attributed": result.attributed,
            "residual": result.residual,
            "degeneracy": result.degeneracy,
            "per_product_candidates": result.per_product,
        }, indent=2), encoding="utf-8")
    engine.save()
    print(f"written: {B.REPORTS / f'module4_attribution_{args.scenario}.json'}")


if __name__ == "__main__":
    main()
