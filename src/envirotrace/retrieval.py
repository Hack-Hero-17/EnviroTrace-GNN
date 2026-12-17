"""Parent retrieval: turning Module II's predictions into a ranked parent list.

This is the output the proposal is actually judged on.  Rule top-1 accuracy is a
diagnostic; what a forensic analyst receives is a short ranked list of industrial
compounds to order standards for, so the metric that matters is whether the true
parent appears in the top k.

For a detected product the search is:

    1. Module II scores every template class and every atom.
    2. The top-k template classes are applied to the product IN REVERSE.  A
       template that matches at several positions yields several different
       parents; the match is carried with the candidate so Head A can tell them
       apart - this is where atom-level localisation earns its place, and it is
       invisible to any molecule-level classifier.
    3. Catalogue retrieval by exact-mass window adds parents the templates cannot
       propose, because the true parent is a real industrial chemical with a
       procurable standard (P4, retrieve rather than generate).
    4. Candidates are scored, deduplicated by structure, and ranked.

Every scoring term is reported separately so the contribution of each can be
ablated, and the no-model control (templates ranked by their corpus frequency
alone) is implemented here too - if the network cannot beat it, it is not earning
its place.
"""

from __future__ import annotations

import math
from functools import lru_cache
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

from .chem import canonical, exact_mass, inchikey14, largest_fragment, parse
from .corpus_tier1 import TemplateClass
from .featurize import collate, mol_to_graph

RDLogger.DisableLog("rdApp.*")

MIN_HEAVY = 3
MAX_HEAVY = 70

_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=200_000)
def _fingerprint(smiles: str):
    mol = parse(smiles)
    return None if mol is None else _FPGEN.GetFingerprint(mol)


def _similarity(a: str, b: str) -> float:
    fa, fb = _fingerprint(a), _fingerprint(b)
    if fa is None or fb is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(fa, fb)


@dataclass
class Candidate:
    parent_smiles: str
    score: float
    template_id: str
    template_prob: float
    site_score: float              # mean Head A probability over the matched atoms
    in_catalogue: bool
    is_endpoint: bool
    verified: bool
    origin: str                    # 'template' | 'catalogue'
    mechanism: str = ""

    @property
    def key(self) -> str:
        return inchikey14(self.parent_smiles) or self.parent_smiles


@dataclass
class ScoreWeights:
    """Each term is a separate weight so the ablation in the evaluation can switch
    them off one at a time rather than arguing about them."""
    w_template: float = 1.0        # Head B's confidence in the template class
    w_site: float = 3.0            # Head A agreement at the position the rule fires
    w_catalogue: float = 0.8       # the candidate is a real, procurable compound
    w_endpoint: float = 0.4        # a source records it as an applied parent
    w_verified: float = 1.5        # frozen forward check reproduces the product
    template_term: str = "sqrt"    # how Head B's probability enters the score
    w_aux_rule: float = 0.45       # flat prior for a published rule Head B cannot rank
    w_similarity: float = 1.0      # orders mass-window hits, which have no mechanism
    catalogue_only_penalty: float = 0.0   # kept for ablation; slots now do the work
    merge_pattern: str = "TTTRR"   # how generated and retrieved candidates share slots


# --------------------------------------------------------------------------- #
class TemplateEngine:
    """Compiled reverse templates, with the match positions they fire at."""

    def __init__(self, templates: Sequence[TemplateClass], aux_rules=None):
        """``aux_rules`` is an independent published library (enviPath's curated
        biotransformation rules).  Unlike the mined templates it is not derived
        from this project's training split, so it can propose candidates for
        chemistry the mined library has no template for - which is half the
        held-out set."""
        self.templates = list(templates)
        self.by_id = {t.template_id: t for t in self.templates}
        self._rxn: Dict[str, object] = {}
        self._query: Dict[str, object] = {}
        self._fwd: Dict[str, object] = {}
        # Compiling a reaction SMARTS costs far more than running it, and both
        # directions are run tens of thousands of times per evaluation, so every
        # template is compiled exactly once here.
        for t in self.templates:
            try:
                rxn = AllChem.ReactionFromSmarts(t.reverse_template)
                if rxn is not None:
                    rxn.Initialize()
                    self._rxn[t.template_id] = rxn
                    self._query[t.template_id] = rxn.GetReactantTemplate(0)
            except Exception:                                      # noqa: BLE001
                pass
            try:
                if t.forward_template:
                    fwd = AllChem.ReactionFromSmarts(t.forward_template)
                    if fwd is not None:
                        fwd.Initialize()
                        self._fwd[t.template_id] = fwd
            except Exception:                                      # noqa: BLE001
                pass
        # auxiliary published rules, compiled once, in both directions
        self.aux: List[Tuple[str, str]] = []
        for r in (aux_rules or []):
            rid = str(r.get("rule_id") or r.get("name") or f"EP{len(self.aux):04d}")
            try:
                rev = AllChem.ReactionFromSmarts(r["reverse_smirks"])
                if rev is None:
                    continue
                rev.Initialize()
                self._rxn[rid] = rev
                self._query[rid] = rev.GetReactantTemplate(0)
                fwd = AllChem.ReactionFromSmarts(r["forward_smirks"])
                if fwd is not None:
                    fwd.Initialize()
                    self._fwd[rid] = fwd
                self.aux.append((rid, str(r.get("description") or "")))
            except Exception:                                      # noqa: BLE001
                continue

        self._apply_cache: Dict[Tuple[str, str], List[Tuple[str, Tuple[int, ...]]]] = {}
        self._verify_cache: Dict[Tuple[str, str, str], bool] = {}
        self.total_support = sum(t.support for t in self.templates) or 1

    def prior(self, template_id: str) -> float:
        t = self.by_id.get(template_id)
        return (t.support / self.total_support) if t else 1e-9

    def apply(self, template_id: str, product_smiles: str,
              max_products: int = 25) -> List[Tuple[str, Tuple[int, ...]]]:
        """Reverse-apply one template; return (parent_smiles, matched atom idx).

        ``RunReactants`` enumerates in substructure-match order, so zipping its
        results with ``GetSubstructMatches`` recovers WHERE each candidate parent
        came from.  Without that, a template firing at three ring positions would
        give three parents with no way to prefer one - which is precisely the
        discrimination Head A provides.
        """
        ck = (template_id, product_smiles)
        if ck in self._apply_cache:
            return self._apply_cache[ck]
        rxn = self._rxn.get(template_id)
        query = self._query.get(template_id)
        mol = parse(product_smiles)
        if rxn is None or mol is None:
            self._apply_cache[ck] = []
            return []
        try:
            matches = (mol.GetSubstructMatches(query, uniquify=False)
                       if query is not None else ())
            runs = rxn.RunReactants((mol,))
        except Exception:                                          # noqa: BLE001
            return []

        out: List[Tuple[str, Tuple[int, ...]]] = []
        seen: Set[str] = set()
        for i, prods in enumerate(runs[:max_products]):
            match = matches[i] if i < len(matches) else ()
            for p in prods:
                try:
                    p = largest_fragment(p)
                    Chem.SanitizeMol(p)
                except Exception:                                  # noqa: BLE001
                    continue
                if not (MIN_HEAVY <= p.GetNumHeavyAtoms() <= MAX_HEAVY):
                    continue
                smi = canonical(p)
                if not smi or smi in seen:
                    continue
                seen.add(smi)
                out.append((smi, tuple(match)))
        self._apply_cache[ck] = out
        return out

    def verifies(self, template_id: str, parent_smiles: str,
                 product_smiles: str) -> bool:
        """Frozen forward check: does the class's forward template reproduce it?"""
        ck = (template_id, parent_smiles, product_smiles)
        if ck in self._verify_cache:
            return self._verify_cache[ck]
        ok = False
        rxn = self._fwd.get(template_id)
        mol = parse(parent_smiles)
        if rxn is not None and mol is not None:
            target = inchikey14(product_smiles)
            try:
                for prods in rxn.RunReactants((mol,))[:25]:
                    for p in prods:
                        try:
                            p = largest_fragment(p)
                            Chem.SanitizeMol(p)
                        except Exception:                          # noqa: BLE001
                            continue
                        if inchikey14(Chem.MolToSmiles(p)) == target:
                            ok = True
                            break
                    if ok:
                        break
            except Exception:                                      # noqa: BLE001
                ok = False
        self._verify_cache[ck] = ok
        return ok


# --------------------------------------------------------------------------- #
class Catalogue:
    """The retrievable compound universe, indexed by exact mass."""

    def __init__(self, df):
        self.smiles: List[str] = []
        self.names: List[str] = []
        self.endpoint: List[bool] = []
        self.mass: List[float] = []
        self._key: Set[str] = set()
        self._endpoint_keys: Set[str] = set()
        self.fps: List = []
        if df is None or len(df) == 0:
            self.mass_arr = np.zeros(0)
            return
        for r in df.to_dict("records"):
            smi = r.get("smiles")
            m = exact_mass(smi)
            if not smi or not math.isfinite(m):
                continue
            self.smiles.append(smi)
            self.names.append(str(r.get("name", "")))
            ep = bool(r.get("is_endpoint", False))
            self.endpoint.append(ep)
            self.mass.append(m)
            k = inchikey14(smi)
            if k:
                self._key.add(k)
                if ep:
                    self._endpoint_keys.add(k)
        self.mass_arr = np.array(self.mass)
        self.fps = [_fingerprint(s) for s in self.smiles]
        keep = [i for i, f in enumerate(self.fps) if f is not None]
        if len(keep) != len(self.smiles):
            self.smiles = [self.smiles[i] for i in keep]
            self.names = [self.names[i] for i in keep]
            self.endpoint = [self.endpoint[i] for i in keep]
            self.mass = [self.mass[i] for i in keep]
            self.mass_arr = np.array(self.mass)
            self.fps = [self.fps[i] for i in keep]

    def __len__(self) -> int:
        return len(self.smiles)

    def contains(self, smiles: str) -> bool:
        k = inchikey14(smiles)
        return bool(k and k in self._key)

    def is_endpoint(self, smiles: str) -> bool:
        k = inchikey14(smiles)
        return bool(k and k in self._endpoint_keys)

    def by_mass_window(self, product_mass: float, lo: float = -250.0,
                       hi: float = 250.0, limit: int = 300) -> List[str]:
        """Catalogue compounds within a plausible transformation mass shift.

        Transformation formula deltas are exact quantities and HRMS measures mass
        to a few ppm, so this constraint costs nothing and needs no scaffold.

        The window is SIGNED and roughly symmetric on purpose.  Half of confirmed
        environmental transformations make the product heavier than its parent -
        hydroxylation, oxidation and conjugation all add mass - so a window that
        only admits parents heavier than the product discards the true parent in
        half of all cases.  The defaults bracket the 2nd-98th percentile of the
        signed parent-minus-product mass shift measured on the training split.
        """
        if len(self.mass_arr) == 0:
            return []
        delta = self.mass_arr - product_mass
        sel = np.where((delta >= lo) & (delta <= hi))[0]
        if len(sel) > limit:
            sel = sel[np.argsort(np.abs(delta[sel]))[:limit]]
        return [self.smiles[i] for i in sel]

    def retrieve_similar(self, product_smiles: str, product_mass: float,
                         lo: float = -250.0, hi: float = 250.0,
                         top_n: int = 60) -> List[str]:
        """In-window catalogue compounds, ranked by similarity to the product.

        The mass window is a FILTER and similarity is the RANKING.  Truncating
        the window by mass difference instead keeps a few hundred unrelated
        isobars and discards the true parent, which typically sits a whole
        functional group away - 16 Da for a hydroxylation, behind hundreds of
        compounds that happen to match the product's mass more closely.
        """
        if not self.fps:
            return []
        delta = self.mass_arr - product_mass
        sel = np.where((delta >= lo) & (delta <= hi))[0]
        if len(sel) == 0:
            return []
        q = _fingerprint(product_smiles)
        if q is None:
            return []
        fps = [self.fps[i] for i in sel]
        sims = np.array(DataStructs.BulkTanimotoSimilarity(q, fps))
        order = np.argsort(-sims)[:top_n]
        return [self.smiles[int(sel[i])] for i in order]


# --------------------------------------------------------------------------- #
@torch.no_grad()
def model_scores(model, maps, product_smiles: str,
                 device: str = "cpu") -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(template probabilities, per-atom site probabilities, mechanism probs)."""
    g = mol_to_graph(product_smiles)
    if g is None:
        return None
    batch = collate([g]).to(device)
    out = model(batch)
    tmpl = torch.softmax(out["rule_logit"][0], -1).cpu().numpy()
    site = torch.sigmoid(out["site_logit"]).cpu().numpy()
    mech = torch.softmax(out["mech_logit"][0], -1).cpu().numpy()
    return tmpl, site, mech


def _template_term(p: float, mode: str) -> float:
    """How Head B's probability enters the score.

    A raw log probability spans orders of magnitude, so a template the network
    ranked tenth can never be overturned by chemical evidence however strong -
    the ranking collapses onto Head B alone and the search budget stops mattering.
    Keeping every term on a comparable [0, 1] scale is what lets verification and
    site agreement actually re-rank, which is where top-5 recovery is won.
    """
    p = max(min(float(p), 1.0), 1e-9)
    if mode == "log":
        return math.log(p)
    if mode == "clipped_log":
        return max(math.log(p), -8.0) / 8.0 + 1.0
    if mode == "sqrt":
        return p ** 0.5
    return p                                   # 'linear'


def _site_agreement(site_probs: np.ndarray, match: Sequence[int]) -> float:
    if len(site_probs) == 0:
        return 0.0
    if not match:
        return float(site_probs.mean())
    idx = [i for i in match if 0 <= i < len(site_probs)]
    if not idx:
        return float(site_probs.mean())
    return float(np.mean([site_probs[i] for i in idx]))


def retrieve(product_smiles: str,
             engine: TemplateEngine,
             catalogue: Optional[Catalogue] = None,
             model=None, maps=None,
             device: str = "cpu",
             top_k_templates: int = 25,
             max_candidates: int = 200,
             weights: Optional[ScoreWeights] = None,
             use_model: bool = True,
             verify: bool = True,
             use_aux: bool = False,
             catalogue_limit: int = 60,
             verify_budget: int = 6) -> List[Candidate]:
    """Ranked parent hypotheses for one detected product.

    ``use_model=False`` is the pre-registered control: the same templates, ranked
    by how often they occur in the corpus, with no network at all.
    """
    w = weights or ScoreWeights()
    prod = parse(product_smiles)
    if prod is None:
        return []
    n_atoms = prod.GetNumHeavyAtoms()

    tmpl_prob: Dict[str, float] = {}
    site_probs = np.full(n_atoms, 0.5)
    mech_name = ""
    if use_model and model is not None and maps is not None:
        got = model_scores(model, maps, product_smiles, device)
        if got is None:
            return []
        probs, site_probs, mprob = got
        order = np.argsort(-probs)[:top_k_templates]
        tmpl_prob = {maps.rules[i]: float(probs[i]) for i in order
                     if i < len(maps.rules)}
        if len(maps.mechanisms):
            mech_name = maps.mechanisms[int(np.argmax(mprob))]
    else:
        ranked = sorted(engine.templates, key=lambda t: -t.support)[:top_k_templates]
        tmpl_prob = {t.template_id: engine.prior(t.template_id) for t in ranked}

    best: Dict[str, Candidate] = {}

    def offer(c: Candidate) -> None:
        cur = best.get(c.key)
        if cur is None or c.score > cur.score:
            best[c.key] = c

    # --- generation: reverse-apply the predicted templates -------------------
    for tid, p in tmpl_prob.items():
        for parent, match in engine.apply(tid, product_smiles):
            if inchikey14(parent) == inchikey14(product_smiles):
                continue
            s_site = _site_agreement(site_probs, match)
            in_cat = catalogue.contains(parent) if catalogue else False
            is_end = catalogue.is_endpoint(parent) if catalogue else False
            ver = engine.verifies(tid, parent, product_smiles) if verify else False
            # structural similarity enters on the SAME scale as for a retrieved
            # candidate, so a weak template firing blindly does not outrank a
            # near-identical catalogue compound just for having a mechanism
            score = (w.w_template * _template_term(p, w.template_term)
                     + w.w_site * s_site
                     + w.w_similarity * _similarity(product_smiles, parent)
                     + w.w_catalogue * float(in_cat)
                     + w.w_endpoint * float(is_end)
                     + w.w_verified * float(ver))
            offer(Candidate(parent_smiles=parent, score=score, template_id=tid,
                            template_prob=p, site_score=s_site,
                            in_catalogue=in_cat, is_endpoint=is_end,
                            verified=ver, origin="template",
                            mechanism=engine.by_id[tid].mechanism
                            if tid in engine.by_id else mech_name))

    # --- generation 2: the independent published rule library ----------------
    # MEASURED AND OFF BY DEFAULT.  enviPath's 290 curated rules reproduce only
    # ~22% of confirmed Eawag-BBD reactions, and on validation they bought
    # nothing: 'TTTRR' scores identically with and without them (0.573 top-5),
    # and every slot pattern that gives them places costs 2-10 points because
    # they displace better candidates.  The branch is kept because it is the
    # proposal's stated design and the negative result is worth reporting, but
    # use_aux defaults to False so it does not cost runtime.  They enter on a
    # flat prior - Head B has no class for them - with Head A scoring the
    # position each one fires at.
    if use_aux and engine.aux:
        for rid, _desc in engine.aux:
            for parent, match in engine.apply(rid, product_smiles):
                k = inchikey14(parent)
                if not k or k == inchikey14(product_smiles) or k in best:
                    continue
                s_site = _site_agreement(site_probs, match)
                in_cat = catalogue.contains(parent) if catalogue else False
                is_end = catalogue.is_endpoint(parent) if catalogue else False
                ver = engine.verifies(rid, parent, product_smiles) if verify else False
                score = (w.w_aux_rule
                         + w.w_site * s_site
                         + w.w_similarity * _similarity(product_smiles, parent)
                         + w.w_catalogue * float(in_cat)
                         + w.w_endpoint * float(is_end)
                         + w.w_verified * float(ver))
                offer(Candidate(parent_smiles=parent, score=score, template_id=rid,
                                template_prob=0.0, site_score=s_site,
                                in_catalogue=in_cat, is_endpoint=is_end,
                                verified=ver, origin="envipath",
                                mechanism="microbial"))

    # --- retrieval: catalogue compounds inside the mass window ---------------
    # These carry no mechanism connecting them to the product, so they rank below
    # every template-generated candidate; they exist to recover parents whose
    # chemistry no mined template encodes (P6) rather than to compete.
    if catalogue is not None and len(catalogue) and w.w_catalogue > 0:
        pmass = exact_mass(product_smiles)
        pk = inchikey14(product_smiles)
        verify_ids = list(tmpl_prob)[:verify_budget] if verify else []
        for parent in catalogue.retrieve_similar(product_smiles, pmass,
                                                 top_n=catalogue_limit):
            k = inchikey14(parent)
            if not k or k in best or k == pk:
                continue
            ver = any(engine.verifies(tid, parent, product_smiles)
                      for tid in verify_ids)
            is_end = catalogue.is_endpoint(parent)
            sim = _similarity(product_smiles, parent)
            score = (w.w_catalogue + w.w_endpoint * float(is_end)
                     + w.w_verified * float(ver) + w.w_similarity * sim
                     - w.catalogue_only_penalty)
            offer(Candidate(parent_smiles=parent, score=score, template_id="",
                            template_prob=0.0, site_score=0.0, in_catalogue=True,
                            is_endpoint=is_end, verified=ver, origin="catalogue"))

    ranked = sorted(best.values(), key=lambda c: -c.score)
    return _merge_by_origin(ranked, w.merge_pattern)[:max_candidates]


def _merge_by_origin(ranked: List[Candidate], pattern: str) -> List[Candidate]:
    """Interleave generated and retrieved candidates instead of score-merging them.

    Module III takes the UNION of reverse-rule application and catalogue
    retrieval, but the two produce scores on incomparable scales: a template that
    fired carries a mechanism and always outscores a mass-window hit, so a pure
    score merge hands every top slot to generation.  Where the mined library has
    no template for the chemistry, the network still returns a confident class -
    softmax has to sum to one - and those wrong candidates then crowd out the
    retrieved parent that was in fact correct.

    Reserving slots for each kind of evidence keeps the union honest.  The
    pattern 'TTTRR' gives the first three places to template-generated candidates
    and the next two to retrieval, then repeats.
    """
    lanes = {
        "T": [c for c in ranked if c.origin == "template"],
        "E": [c for c in ranked if c.origin == "envipath"],
        "R": [c for c in ranked if c.origin == "catalogue"],
    }
    if sum(1 for v in lanes.values() if v) < 2:
        return ranked
    pattern = pattern or "TTTRR"
    pos = {k: 0 for k in lanes}
    out: List[Candidate] = []
    total = sum(len(v) for v in lanes.values())
    while len(out) < total:
        slot = pattern[len(out) % len(pattern)]
        order = [slot] + [k for k in ("T", "E", "R") if k != slot]
        for k in order:                      # fall through to any lane with stock
            if pos[k] < len(lanes[k]):
                out.append(lanes[k][pos[k]])
                pos[k] += 1
                break
        else:
            break
    return out


# --------------------------------------------------------------------------- #
# baseline: structural similarity retrieval, no reaction knowledge at all
# --------------------------------------------------------------------------- #
class SimilarityBaseline:
    """Rank catalogue compounds by Morgan-fingerprint similarity to the product.

    This is the proposal's first baseline: does the problem require a model at
    all, or is the parent simply the most similar catalogue entry?
    """

    def __init__(self, catalogue: Catalogue):
        self.cat = catalogue
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.fps = []
        self.smiles = []
        for smi in catalogue.smiles:
            m = parse(smi)
            if m is None:
                continue
            self.fps.append(self.gen.GetFingerprint(m))
            self.smiles.append(smi)

    def rank(self, product_smiles: str, k: int = 10) -> List[str]:
        m = parse(product_smiles)
        if m is None or not self.fps:
            return []
        sims = DataStructs.BulkTanimotoSimilarity(self.gen.GetFingerprint(m), self.fps)
        pk = inchikey14(product_smiles)
        order = np.argsort(sims)[::-1]
        out = []
        for i in order:
            smi = self.smiles[int(i)]
            if inchikey14(smi) == pk:                  # the product itself
                continue
            out.append(smi)
            if len(out) >= k:
                break
        return out


def top_k_hit(candidates: Sequence, true_parent: str, k: int) -> bool:
    target = inchikey14(true_parent)
    for c in candidates[:k]:
        smi = c.parent_smiles if isinstance(c, Candidate) else c
        if inchikey14(smi) == target:
            return True
    return False


def rank_of(candidates: Sequence, true_parent: str) -> Optional[int]:
    target = inchikey14(true_parent)
    for i, c in enumerate(candidates, 1):
        smi = c.parent_smiles if isinstance(c, Candidate) else c
        if inchikey14(smi) == target:
            return i
    return None
