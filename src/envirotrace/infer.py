"""Modules III and IV in minimal but working form.

Module III  candidate generation and verification
    predicted reverse rules are applied to the detected product to generate parent
    hypotheses; those are unioned with catalogue compounds retrieved by mass window
    and substructure (P4 retrieve rather than generate); every candidate is then
    checked against a FROZEN rule-based forward engine (P2) - it passes only if the
    observed product reappears among its predicted products.

Module IV   profile attribution
    greedy weighted set cover over the whole co-detected profile, seeking the
    smallest set of parents whose combined transformation profiles account for the
    observed signature, and REPORTING the unexplained residual rather than forcing
    attribution beyond the evidence (P5).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd
import torch

from .chem import canonical, exact_mass, inchikey14, largest_fragment, parse, tanimoto
from .featurize import mol_to_graph, collate
from .module1_mining import apply_template
from .rules import TransformationRule, compile_library
from .train import LabelMaps

# A crude stand-in for a release-register prior (EPA TRI / ECHA REACH).  Keys are
# sector names from the catalogue; values are relative discharge likelihoods for a
# named site context.  This is what makes the output forensic rather than merely
# cheminformatic.
SECTOR_PRIORS: Dict[str, Dict[str, float]] = {
    "textile_district": {
        "textile_dyeing": 1.0, "textile_finishing": 0.9, "dye_manufacturing": 0.8,
        "detergent_manufacturing": 0.5, "plastics_manufacturing": 0.3,
        "chemical_synthesis": 0.3, "pharma_manufacturing": 0.15,
        "metal_degreasing": 0.1, "fluoropolymer_manufacturing": 0.05,
        "fire_fighting_foam": 0.05, "electronics_manufacturing": 0.1,
    },
    "metal_finishing_estate": {
        "metal_degreasing": 1.0, "electronics_manufacturing": 0.8,
        "cooling_water_treatment": 0.7, "chemical_synthesis": 0.4,
        "plastics_manufacturing": 0.3, "textile_dyeing": 0.05,
        "fluoropolymer_manufacturing": 0.3, "fire_fighting_foam": 0.2,
    },
    "municipal_wwtp": {
        "pharma_manufacturing": 0.9, "personal_care_manufacturing": 0.9,
        "detergent_manufacturing": 0.8, "plastics_manufacturing": 0.6,
        "cooling_water_treatment": 0.5, "textile_dyeing": 0.4,
        "chemical_synthesis": 0.4, "food_processing": 0.6,
        "metal_degreasing": 0.2, "fire_fighting_foam": 0.2,
    },
    "uniform": {},
}
DEFAULT_PRIOR = 0.25


# --------------------------------------------------------------------------- #
# frozen forward engine, with a persistent cache
# --------------------------------------------------------------------------- #
class ForwardEngine:
    """Deterministic rule-based forward predictor used only for verification."""

    def __init__(self, library: Optional[Sequence[TransformationRule]] = None,
                 cache_path: Optional[Path] = None):
        self.lib = list(library) if library is not None else compile_library()
        self.cache_path = cache_path
        self._cache: Dict[str, List[str]] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:                                      # noqa: BLE001
                self._cache = {}

    def products(self, parent_smiles: str) -> List[str]:
        key = canonical(parent_smiles) or parent_smiles
        if key in self._cache:
            return self._cache[key]
        mol = parse(key)
        out: Set[str] = set()
        if mol is not None:
            for rule in self.lib:
                if rule.filt is not None and not mol.HasSubstructMatch(rule.filt):
                    continue
                for smi in apply_template(rule.forward_smirks, key):
                    out.add(smi)
        self._cache[key] = sorted(out)
        return self._cache[key]

    def product_keys(self, parent_smiles: str) -> Set[str]:
        return {inchikey14(s) for s in self.products(parent_smiles)}

    def verifies(self, parent_smiles: str, product_smiles: str) -> bool:
        return inchikey14(product_smiles) in self.product_keys(parent_smiles)

    def save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Module II inference wrapper
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    product_smiles: str
    site_probs: List[float]
    predicted_site: List[int]
    rule_ranking: List[Tuple[str, float]]       # (rule_id, probability)
    mechanism_ranking: List[Tuple[str, float]]

    @property
    def top_rule(self) -> str:
        return self.rule_ranking[0][0]

    @property
    def top_mechanism(self) -> str:
        return self.mechanism_ranking[0][0]


@torch.no_grad()
def predict(model, maps: LabelMaps, product_smiles: str,
            device: str = "cpu", site_threshold: float = 0.5,
            top_k_rules: int = 5) -> Optional[Prediction]:
    g = mol_to_graph(product_smiles)
    if g is None:
        return None
    batch = collate([g]).to(device)
    out = model(batch)
    sp = torch.sigmoid(out["site_logit"]).cpu().tolist()
    rp = torch.softmax(out["rule_logit"][0], -1).cpu()
    mp = torch.softmax(out["mech_logit"][0], -1).cpu()
    k = min(top_k_rules, rp.shape[-1])
    rules = [(maps.rules[int(i)], float(rp[int(i)])) for i in rp.topk(k).indices]
    mechs = [(maps.mechanisms[int(i)], float(mp[int(i)]))
             for i in mp.topk(min(3, mp.shape[-1])).indices]
    site = [i for i, p in enumerate(sp) if p >= site_threshold]
    if not site and sp:
        site = [int(max(range(len(sp)), key=lambda i: sp[i]))]
    return Prediction(canonical(product_smiles) or product_smiles,
                      sp, site, rules, mechs)


# --------------------------------------------------------------------------- #
# Module III candidate generation
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    parent_smiles: str
    parent_name: str = "(generated)"
    origin: Set[str] = field(default_factory=set)   # reverse_rule / catalogue
    rules_implicated: Set[str] = field(default_factory=set)
    model_confidence: float = 0.0
    verified: bool = False
    in_catalogue: bool = False
    sector: str = ""
    chem_class: str = ""
    prior: float = DEFAULT_PRIOR
    similarity: float = 0.0
    score: float = 0.0

    def as_row(self) -> Dict:
        return {
            "parent_name": self.parent_name,
            "parent_smiles": self.parent_smiles,
            "score": round(self.score, 4),
            "verified": self.verified,
            "in_catalogue": self.in_catalogue,
            "model_confidence": round(self.model_confidence, 4),
            "prior": round(self.prior, 3),
            "rules": ",".join(sorted(self.rules_implicated)),
            "origin": ",".join(sorted(self.origin)),
            "sector": self.sector,
        }


class CandidateGenerator:
    def __init__(self, catalogue: pd.DataFrame, engine: ForwardEngine,
                 site_context: str = "uniform", mass_window: float = 250.0):
        self.engine = engine
        self.mass_window = mass_window
        self.priors = SECTOR_PRIORS.get(site_context, {})
        self.rules = {r.rule_id: r for r in engine.lib}
        self.catalogue = []
        for _, row in catalogue.iterrows():
            smi = canonical(row["smiles"])
            if smi is None:
                continue
            self.catalogue.append({
                "name": row["name"], "smiles": smi,
                "chem_class": row.get("chem_class", ""),
                "sector": row.get("sector", ""),
                "mass": exact_mass(smi),
                "key": inchikey14(smi),
            })

    # ---------------- generation ---------------------------------------- #
    def from_reverse_rules(self, pred: Prediction,
                           max_rules: int = 3, max_per_rule: int = 10) -> List[Candidate]:
        out: Dict[str, Candidate] = {}
        for rule_id, prob in pred.rule_ranking[:max_rules]:
            rule = self.rules.get(rule_id)
            if rule is None or not rule.reverse_available:
                continue
            for smi in apply_template(rule.reverse_smirks, pred.product_smiles)[:max_per_rule]:
                c = out.setdefault(smi, Candidate(parent_smiles=smi))
                c.origin.add("reverse_rule")
                c.rules_implicated.add(rule_id)
                c.model_confidence = max(c.model_confidence, prob)
        return list(out.values())

    def from_catalogue(self, pred: Prediction) -> List[Candidate]:
        """Retrieval arm: catalogue entries whose forward products contain the
        observation.  Covers the rules whose reverse needs an unobservable partner."""
        target_key = inchikey14(pred.product_smiles)
        pmass = exact_mass(pred.product_smiles)
        out: List[Candidate] = []
        for entry in self.catalogue:
            if abs(entry["mass"] - pmass) > self.mass_window:
                continue
            if target_key not in self.engine.product_keys(entry["smiles"]):
                continue
            out.append(Candidate(
                parent_smiles=entry["smiles"], parent_name=entry["name"],
                origin={"catalogue"}, in_catalogue=True,
                sector=entry["sector"], chem_class=entry["chem_class"],
            ))
        return out

    # ---------------- verification + scoring ---------------------------- #
    def annotate(self, cands: Iterable[Candidate], pred: Prediction) -> List[Candidate]:
        by_key: Dict[str, Candidate] = {}
        cat_by_key = {e["key"]: e for e in self.catalogue}
        for c in cands:
            key = inchikey14(c.parent_smiles)
            if key is None:
                continue
            if key in by_key:                      # merge duplicates from both arms
                m = by_key[key]
                m.origin |= c.origin
                m.rules_implicated |= c.rules_implicated
                m.model_confidence = max(m.model_confidence, c.model_confidence)
                m.in_catalogue = m.in_catalogue or c.in_catalogue
                continue
            by_key[key] = c

        out = []
        for key, c in by_key.items():
            entry = cat_by_key.get(key)
            if entry:
                c.in_catalogue = True
                c.parent_name = entry["name"]
                c.sector = entry["sector"]
                c.chem_class = entry["chem_class"]
            c.verified = self.engine.verifies(c.parent_smiles, pred.product_smiles)
            c.prior = self.priors.get(c.sector, DEFAULT_PRIOR) if self.priors else DEFAULT_PRIOR
            c.similarity = tanimoto(c.parent_smiles, pred.product_smiles)
            c.score = (0.35 * c.model_confidence
                       + 0.30 * float(c.verified)
                       + 0.20 * float(c.in_catalogue)
                       + 0.15 * c.prior)
            out.append(c)
        out.sort(key=lambda c: (-c.score, c.parent_name))
        return out

    def candidates_for(self, pred: Prediction) -> List[Candidate]:
        return self.annotate(
            self.from_reverse_rules(pred) + self.from_catalogue(pred), pred)


# --------------------------------------------------------------------------- #
# Module IV profile attribution
# --------------------------------------------------------------------------- #
@dataclass
class AttributionResult:
    attributed: List[Dict]
    residual: List[str]
    per_product: Dict[str, List[Dict]]
    degeneracy: Dict[str, int]


def attribute_profile(products: Sequence[str],
                      generator: CandidateGenerator,
                      model, maps: LabelMaps,
                      abundances: Optional[Dict[str, float]] = None,
                      device: str = "cpu",
                      max_parents: int = 6) -> AttributionResult:
    """Greedy weighted set cover: pick the parent explaining the most unexplained
    observed signal per step, stop when nothing further is explained."""
    products = [canonical(p) for p in products]
    products = [p for p in products if p]
    abundances = abundances or {p: 1.0 for p in products}

    per_product: Dict[str, List[Dict]] = {}
    cand_pool: Dict[str, Candidate] = {}
    explains: Dict[str, Set[str]] = defaultdict(set)
    degeneracy: Dict[str, int] = {}

    for prod in products:
        pred = predict(model, maps, prod, device=device)
        if pred is None:
            continue
        cands = generator.candidates_for(pred)
        per_product[prod] = [c.as_row() for c in cands[:8]]
        degeneracy[prod] = sum(1 for c in cands if c.verified)
        for c in cands:
            key = inchikey14(c.parent_smiles)
            if key is None or not c.verified:
                continue
            kept = cand_pool.get(key)
            if kept is None or c.score > kept.score:
                cand_pool[key] = c
            explains[key].add(prod)

    unexplained = set(products)
    chosen: List[Dict] = []
    while unexplained and len(chosen) < max_parents:
        best_key, best_gain, best_set = None, 0.0, set()
        for key, cand in cand_pool.items():
            covered = explains[key] & unexplained
            if not covered:
                continue
            gain = sum(abundances.get(p, 1.0) for p in covered) * (0.5 + cand.score)
            if gain > best_gain:
                best_key, best_gain, best_set = key, gain, set(covered)
        if best_key is None:
            break
        cand = cand_pool[best_key]
        chosen.append({
            "parent_name": cand.parent_name,
            "parent_smiles": cand.parent_smiles,
            "sector": cand.sector,
            "chem_class": cand.chem_class,
            "score": round(cand.score, 4),
            "explains": sorted(best_set),
            "n_explained": len(best_set),
            "mechanisms": sorted({generator.rules[r].mechanism
                                  for r in cand.rules_implicated
                                  if r in generator.rules}),
        })
        unexplained -= best_set
        del cand_pool[best_key]

    return AttributionResult(chosen, sorted(unexplained), per_product, degeneracy)


def simulate_sample(parents: Sequence[str], catalogue: pd.DataFrame,
                    engine: ForwardEngine, max_per_parent: int = 4,
                    seed: int = 7) -> Tuple[List[str], Dict[str, List[str]]]:
    """Build a synthetic environmental sample: the union of the products that the
    frozen forward engine predicts for a known set of discharged parents.  Ground
    truth is therefore known, which is what makes Module IV measurable."""
    import random as _r
    rng = _r.Random(seed)
    name_to_smiles = {r["name"]: canonical(r["smiles"]) for _, r in catalogue.iterrows()}
    truth: Dict[str, List[str]] = {}
    observed: List[str] = []
    for p in parents:
        smi = name_to_smiles.get(p, canonical(p))
        if not smi:
            continue
        prods = engine.products(smi)
        rng.shuffle(prods)
        picked = prods[:max_per_parent]
        truth[p] = picked
        observed.extend(picked)
    seen, uniq = set(), []
    for s in observed:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq, truth
