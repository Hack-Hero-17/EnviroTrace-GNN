"""Trace one held-out detection through every stage, and record what happened.

This backs the walkthrough in the review guide.  Rather than describing the
pipeline in prose, it runs a single real test-split reaction and writes every
intermediate - graph shape, the three head outputs, each template application,
the verification result, the score arithmetic and the Module IV set cover - to
``artifacts/reports/demo_trace.json``, which the guide's figures read.

The default example is the Eawag TP/parent record

    N-desmethylpheniramine  ->  Pheniramine

chosen because the parent is a recognisable wastewater pharmaceutical, the
transformation (one N-demethylation) is a single edit at a single atom, the
mechanism is stated per reaction rather than inherited from a library default,
and the same parent has three co-detected products in the holdout, so Module IV
can be shown on the same compound.

    python scripts/13_demo_trace.py [--product SMILES --parent SMILES]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

import _bootstrap                                                  # noqa: F401
from _bootstrap import ROOT, REPORTS

from envirotrace.chem import inchikey14
from envirotrace.corpus_tier1 import load_split, load_templates
from envirotrace.featurize import mol_to_graph
from envirotrace.profile import Detection, attribute_profile
from envirotrace.retrieval import (Catalogue, ScoreWeights, SimilarityBaseline,
                                   TemplateEngine, _template_term, model_scores,
                                   rank_of, retrieve)
from envirotrace.train import load_model

DATA = ROOT / "data" / "processed_tier1"
ART = ROOT / "artifacts_tier1"

DEFAULT_PRODUCT = "CNCCC(c1ccccc1)c1ccccn1"
DEFAULT_PARENT = "CN(C)CCC(c1ccccc1)c1ccccn1"


def depiction(smiles: str) -> dict:
    """A plain-data 2-D depiction, so the figure script needs no RDKit."""
    m = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(m)
    conf = m.GetConformer()
    return dict(
        atoms=[dict(i=a.GetIdx(), sym=a.GetSymbol(), hs=a.GetTotalNumHs(),
                    chg=a.GetFormalCharge(), arom=a.GetIsAromatic(),
                    x=round(conf.GetAtomPosition(a.GetIdx()).x, 4),
                    y=round(conf.GetAtomPosition(a.GetIdx()).y, 4))
               for a in m.GetAtoms()],
        bonds=[dict(a=b.GetBeginAtomIdx(), b=b.GetEndAtomIdx(),
                    order=str(b.GetBondType()), arom=b.GetIsAromatic())
               for b in m.GetBonds()],
        arom_rings=[list(r) for r in m.GetRingInfo().AtomRings()
                    if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)],
        neighbours={a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()]
                    for a in m.GetAtoms()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default=DEFAULT_PRODUCT)
    ap.add_argument("--parent", default=DEFAULT_PARENT)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    product, parent = args.product, args.parent

    templates = load_templates(DATA / "tier1_template_library.csv")
    engine = TemplateEngine(templates)
    catalogue = Catalogue(pd.read_csv(DATA / "candidate_universe.csv"))
    model, maps = load_model(ART / "module2_gnn.pt", args.device)
    test = load_split(DATA / "test.jsonl")
    valid = load_split(DATA / "valid.jsonl")

    hits = [s for s in test
            if s.product_smiles == product and s.parent_smiles == parent]
    if not hits:
        raise SystemExit("that reaction is not in the test split")
    row = hits[0]
    out: dict = {"row": dict(
        product=row.product_smiles, parent=row.parent_smiles,
        parent_name=row.parent_name, mechanism=row.mechanism,
        rule_id=row.rule_id, dataset=row.dataset, scaffold=row.scaffold,
        n_atoms=row.n_atoms, mass=row.product_mass,
        evidence=row.evidence_ref, mech_evidence=row.mechanism_evidence,
        sites=list(row.site_indices))}

    # ---- step 1: the detection ------------------------------------------- #
    m, mp = Chem.MolFromSmiles(product), Chem.MolFromSmiles(parent)
    out["mol"] = dict(formula=rdMolDescriptors.CalcMolFormula(m),
                      mw=Descriptors.MolWt(m), exact=Descriptors.ExactMolWt(m),
                      heavy=m.GetNumHeavyAtoms(), bonds=m.GetNumBonds(),
                      rings=rdMolDescriptors.CalcNumRings(m),
                      inchikey=Chem.MolToInchiKey(m), ik14=inchikey14(product))
    out["parent_mol"] = dict(formula=rdMolDescriptors.CalcMolFormula(mp),
                             exact=Descriptors.ExactMolWt(mp),
                             heavy=mp.GetNumHeavyAtoms(),
                             inchikey=Chem.MolToInchiKey(mp), ik14=inchikey14(parent))
    out["mass_delta"] = Descriptors.ExactMolWt(mp) - Descriptors.ExactMolWt(m)

    # ---- step 2: the graph ------------------------------------------------ #
    g = mol_to_graph(product)
    out["graph"] = dict(n_nodes=int(g.x.shape[0]), node_dim=int(g.x.shape[1]),
                        n_edges=int(g.edge_attr.shape[0]),
                        edge_dim=int(g.edge_attr.shape[1]))

    # ---- steps 3-4: the three heads --------------------------------------- #
    tmpl, site, mech = model_scores(model, maps, product, args.device)
    site = np.asarray(site).reshape(-1)
    rules = list(maps.rules)
    order = np.argsort(-tmpl)
    out["headB"] = [dict(rank=i + 1, rule=rules[j], p=float(tmpl[j]),
                         sqrt=float(tmpl[j] ** 0.5))
                    for i, j in enumerate(order[:8])]
    out["headA"] = [dict(i=int(k), p=float(site[k]),
                         sym=m.GetAtomWithIdx(int(k)).GetSymbol(),
                         true=int(k) in set(row.site_indices))
                    for k in range(len(site))]
    out["headA_top"] = sorted(out["headA"], key=lambda d: -d["p"])[:6]
    out["headC"] = [dict(name=maps.mechanisms[j], p=float(mech[j]))
                    for j in np.argsort(-mech)[:5] if j < len(maps.mechanisms)]
    if row.rule_id in rules:
        out["true_rule_rank"] = int(np.where(order == rules.index(row.rule_id))[0][0]) + 1
        out["true_rule_p"] = float(tmpl[rules.index(row.rule_id)])

    # ---- steps 5-7: retrieval --------------------------------------------- #
    cands = retrieve(product, engine, catalogue, model, maps)
    out["n_candidates"] = len(cands)
    out["rank"] = rank_of(cands, parent)
    names = dict(zip(catalogue.smiles, catalogue.names))
    out["cands"] = [dict(
        rank=i + 1, smiles=c.parent_smiles, score=round(c.score, 3),
        template=c.template_id, tp=round(c.template_prob, 4),
        site=round(c.site_score, 3), cat=c.in_catalogue, ep=c.is_endpoint,
        ver=c.verified, origin=c.origin, mech=c.mechanism,
        name=str(names.get(c.parent_smiles, "")),
        is_true=inchikey14(c.parent_smiles) == inchikey14(parent),
        mass=round(Descriptors.ExactMolWt(Chem.MolFromSmiles(c.parent_smiles)), 3))
        for i, c in enumerate(cands[:12])]

    w, c0 = ScoreWeights(), cands[0]
    out["score_math"] = dict(
        w_template=w.w_template, w_site=w.w_site, w_catalogue=w.w_catalogue,
        w_endpoint=w.w_endpoint, w_verified=w.w_verified,
        t_term=round(_template_term(c0.template_prob, w.template_term), 4),
        site=round(c0.site_score, 4),
        parts={"template": round(w.w_template * _template_term(c0.template_prob,
                                                               w.template_term), 3),
               "site": round(w.w_site * c0.site_score, 3),
               "catalogue": round(w.w_catalogue * float(c0.in_catalogue), 3),
               "endpoint": round(w.w_endpoint * float(c0.is_endpoint), 3),
               "verified": round(w.w_verified * float(c0.verified), 3)},
        total=round(c0.score, 3))
    out["census"] = dict(
        template=sum(1 for c in cands if c.origin == "template"),
        catalogue=sum(1 for c in cands if c.origin == "catalogue"),
        verified=sum(1 for c in cands if c.verified),
        in_cat=sum(1 for c in cands if c.in_catalogue))

    # ---- the two baselines on the same molecule --------------------------- #
    out["control_rank"] = rank_of(retrieve(product, engine, catalogue, model, maps,
                                           use_model=False), parent)
    bl = SimilarityBaseline(catalogue).rank(product, k=20)
    out["baseline_top5"] = bl[:5]
    out["baseline_rank"] = next((i + 1 for i, x in enumerate(bl)
                                 if inchikey14(x) == inchikey14(parent)), None)

    # ---- the template record, and what it was mined from ------------------ #
    lib = pd.read_csv(DATA / "tier1_template_library.csv")
    rec = lib[lib["template_id"] == row.rule_id]
    if len(rec):
        out["template"] = {k: (float(v) if isinstance(v, (int, float, np.integer,
                                                          np.floating)) else str(v))
                           for k, v in rec.iloc[0].to_dict().items()}
    train = load_split(DATA / "train.jsonl")
    sup = [s for s in train if s.rule_id == row.rule_id]
    byds: dict = defaultdict(int)
    for s in sup:
        byds[s.dataset] += 1
    out["template_support"] = dict(
        n=len(sup), by_dataset=dict(sorted(byds.items(), key=lambda kv: -kv[1])),
        example_parents=[s.parent_name for s in sup[:10] if s.parent_name])

    # ---- Module IV on the same parent ------------------------------------- #
    by = defaultdict(list)
    for s in valid + test:
        by[s.parent_smiles].append(s)
    fam = by[parent]
    out["profile_inputs"] = [dict(
        smiles=s.product_smiles, mech=s.mechanism, ds=s.dataset, mass=s.product_mass,
        formula=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s.product_smiles)))
        for s in fam]
    per, cpp = [], {}
    for s in fam:
        cs = retrieve(s.product_smiles, engine, catalogue, model, maps)
        cpp[s.product_smiles] = cs
        per.append(dict(product=s.product_smiles, n=len(cs),
                        top1=cs[0].parent_smiles if cs else None,
                        top1_score=round(cs[0].score, 3) if cs else None,
                        top1_true=bool(cs) and inchikey14(cs[0].parent_smiles)
                        == inchikey14(parent),
                        rank=rank_of(cs, parent)))
    out["per_product"] = per
    out["per_product_union"] = sorted({p["top1"] for p in per if p["top1"]})
    out["per_product_union_n"] = len(out["per_product_union"])
    res = attribute_profile([Detection(product_smiles=s.product_smiles) for s in fam],
                            cpp, parsimony=0.25)
    out["profile"] = dict(
        parents=[dict(parent=a.parent_smiles, name=a.parent_name,
                      score=round(a.score, 3), gain=round(a.marginal_gain, 3),
                      explains=list(a.explains), n=len(a.explains),
                      shared=list(a.shared_with_others),
                      is_true=inchikey14(a.parent_smiles) == inchikey14(parent))
                 for a in res.parents],
        residual=list(res.residual), coverage=round(res.coverage, 4),
        alternatives=[[x, round(y, 3)] for x, y in res.alternatives[:5]],
        single_product_candidates=dict(res.single_product_candidates))

    # ---- depictions for the figures --------------------------------------- #
    out["draw_product"] = depiction(product)
    out["draw_parent"] = depiction(parent)
    if "template" in out:
        out["draw_tpl_example_product"] = depiction(out["template"]["example_product"])
        out["draw_tpl_example_parent"] = depiction(out["template"]["example_parent"])

    dest = Path(REPORTS) / "demo_trace.json"
    dest.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"{row.parent_name} recovered at rank {out['rank']} of {out['n_candidates']}")
    print(f"  fingerprint baseline rank {out['baseline_rank']}, "
          f"template-only control rank {out['control_rank']}")
    print(f"  profile: {out['per_product_union_n']} parents per-product vs "
          f"{len(out['profile']['parents'])} joint, "
          f"coverage {out['profile']['coverage']:.0%}")
    print(f"written: {dest}")


if __name__ == "__main__":
    main()
