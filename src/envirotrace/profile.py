"""Module IV - profile attribution over a co-detected signature.

Single-product attribution is formally ill-posed.  Transformation is convergent:
several distinct parents reach the same product, each satisfying verification
identically and correctly, so verification establishes chemical plausibility and
not forensic identity.

What breaks the tie is a property of the forensic setting that retrosynthesis does
not have: a discharge deposits a WHOLE signature of co-detected products at once,
and different parents leave different secondary products beside any shared one.
The module therefore seeks the smallest set of parents whose combined
transformation profiles account for the observed signature.

Two decisions keep it from over-attributing.  Products are weighted by relative
abundance times identification confidence, so a trace peak known only by formula
cannot outweigh a dominant peak confirmed against a standard.  A parsimony penalty
is charged before any additional parent is admitted, and whatever is still
unexplained is REPORTED as a residual rather than forced onto a parent - a system
that attributes every detection produces confident falsehoods.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .chem import inchikey14
from .retrieval import Candidate


@dataclass
class Detection:
    """One feature an analyst reports."""
    product_smiles: str
    abundance: float = 1.0
    id_confidence: float = 1.0       # 1.0 reference standard ... 0.3 formula only

    @property
    def weight(self) -> float:
        return max(0.0, self.abundance) * max(0.0, self.id_confidence)


@dataclass
class Attribution:
    parent_smiles: str
    parent_name: str
    explains: List[str] = field(default_factory=list)
    shared_with_others: List[str] = field(default_factory=list)
    score: float = 0.0
    marginal_gain: float = 0.0


@dataclass
class ProfileResult:
    parents: List[Attribution]
    residual: List[str]
    covered_weight: float
    total_weight: float
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    single_product_candidates: Dict[str, int] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.covered_weight / max(1e-9, self.total_weight)


def attribute_profile(detections: Sequence[Detection],
                      candidates_per_product: Dict[str, List[Candidate]],
                      parsimony: float = 0.25,
                      max_parents: int = 5,
                      top_n_per_product: int = 10) -> ProfileResult:
    """Greedy weighted set cover with a parsimony penalty.

    ``candidates_per_product`` is Module III's output: the ranked parent
    hypotheses for each detected product.
    """
    weight = {d.product_smiles: d.weight for d in detections}
    total = sum(weight.values()) or 1e-9

    # parent -> {product: best score for that pairing}
    explains: Dict[str, Dict[str, float]] = defaultdict(dict)
    names: Dict[str, str] = {}
    for prod, cands in candidates_per_product.items():
        if prod not in weight:
            continue
        for c in cands[:top_n_per_product]:
            key = inchikey14(c.parent_smiles) or c.parent_smiles
            names.setdefault(key, c.parent_smiles)
            prev = explains[key].get(prod)
            if prev is None or c.score > prev:
                explains[key][prod] = c.score

    uncovered: Set[str] = {d.product_smiles for d in detections if d.weight > 0}
    chosen: List[Attribution] = []
    penalty = parsimony * total

    while uncovered and len(chosen) < max_parents:
        best_key, best_gain, best_new = None, 0.0, set()
        for key, prods in explains.items():
            if any(a.parent_smiles == names[key] for a in chosen):
                continue
            new = set(prods) & uncovered
            if not new:
                continue
            gain = sum(weight[p] for p in new)
            if gain > best_gain:
                best_key, best_gain, best_new = key, gain, new
        if best_key is None:
            break
        # a second or later parent is admitted only if what it newly explains
        # outweighs the cost of complicating the hypothesis
        if chosen and best_gain < penalty:
            break
        chosen.append(Attribution(
            parent_smiles=names[best_key], parent_name="",
            explains=sorted(best_new),
            score=sum(explains[best_key][p] for p in best_new) / max(1, len(best_new)),
            marginal_gain=best_gain,
        ))
        uncovered -= best_new

    # products another selected parent could equally explain are flagged, not
    # silently assigned to whichever parent the greedy order happened to pick
    for a in chosen:
        key = inchikey14(a.parent_smiles) or a.parent_smiles
        others = [o for o in chosen if o is not a]
        a.shared_with_others = sorted(
            p for p in a.explains
            if any(p in explains.get(inchikey14(o.parent_smiles)
                                     or o.parent_smiles, {}) for o in others))

    covered = total - sum(weight[p] for p in uncovered)

    # alternative covers of comparable cost: in a forensic setting the
    # alternatives are themselves the finding
    alts = []
    if chosen:
        first = chosen[0]
        target = set(first.explains)
        for key, prods in explains.items():
            if names[key] == first.parent_smiles:
                continue
            if set(prods) & target == target:
                alts.append((names[key],
                             sum(prods[p] for p in target) / max(1, len(target))))
        alts.sort(key=lambda kv: -kv[1])

    return ProfileResult(
        parents=chosen,
        residual=sorted(uncovered),
        covered_weight=covered,
        total_weight=total,
        alternatives=alts[:5],
        single_product_candidates={
            p: len(c) for p, c in candidates_per_product.items()},
    )
