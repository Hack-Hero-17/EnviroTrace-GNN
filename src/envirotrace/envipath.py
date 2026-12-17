"""enviPath package loader - the Eawag BBD, Soil and Sludge packages.

These are the full enviPath exports, not the flat transformation CSV: each package
carries its reactions as mapped reaction SMIRKS, its pathways with node depth, its
compound structures, and - for Eawag-BBD - enviPath's own curated biotransformation
rule library.

What each part is used for:

    reactions   confirmed substrate -> product pairs.  Only single-step, reviewed
                reactions are taken; a ``multistep`` record compresses a whole
                sub-pathway into one row and would teach the model an edit that
                does not exist as a single transformation.

    pathways    node ``depth`` is the supervised signal the terminal classifier
                needs: a node at depth 0 is the compound that was applied or
                discharged, deeper nodes are intermediates.  Catalogue membership
                alone cannot make that distinction, because many intermediates are
                themselves commercial chemicals.

    rules       enviPath's curated biotransformation rules, as reaction SMARTS.
                They are an INDEPENDENT, published library - not derived from this
                project's training split - so they widen candidate generation
                without the leakage a self-mined template would carry.  Their
                provenance caveat is recorded in the README: they were curated
                from Eawag-BBD, so for a test reaction drawn from Eawag-BBD the
                independence is indirect rather than absolute.

    structures  names and canonical structures, used to label compounds and to
                extend the retrieval catalogue.

A reaction in these packages often carries co-substrates and small leaving
fragments (carbon dioxide, formate, acetate).  Emitting those as "detected
products" would be wrong twice over: they are not what an analyst attributes, and
they are reachable from almost any parent.  A product is therefore kept only if it
retains a substantial part of the substrate.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

from .chem import canonical, inchikey14, parse

RDLogger.DisableLog("rdApp.*")

MIN_HEAVY = 4
MAX_HEAVY = 70
#: a product must keep at least this share of the substrate's heavy atoms to count
#: as a transformation product rather than a leaving fragment
MIN_RETAINED_FRACTION = 0.30

_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: co-substrates and redox partners that take part in enzymatic steps but are not
#: transformation products of the compound under investigation
COFACTORS = {
    "nad", "nadh", "nad+", "nadp", "nadph", "nadp+", "atp", "adp", "amp",
    "coa", "coenzyme a", "acetyl-coa", "fad", "fadh2", "fmn", "fmnh2",
    "glutathione", "oxidized glutathione", "s-adenosylmethionine",
    "s-adenosyl-l-methionine", "s-adenosylhomocysteine",
    "water", "dioxygen", "oxygen", "hydrogen peroxide", "carbon dioxide",
    "ammonia", "ammonium", "phosphate", "sulfate", "sulfite", "nitrate",
    "nitrite", "hydrogen", "proton", "chloride", "bromide", "fluoride",
    "succinate", "2-oxoglutarate", "alpha-ketoglutarate",
}


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


@dataclass
class EnviPathRule:
    """One curated enviPath transformation rule, usable in both directions."""
    rule_id: str
    name: str
    description: str
    forward_smirks: str
    reverse_smirks: str
    package: str
    composite: bool = False

    @property
    def mechanism(self) -> str:
        return "microbial"


@dataclass
class Package:
    label: str
    pairs: List[Dict] = field(default_factory=list)
    rules: List[EnviPathRule] = field(default_factory=list)
    roots: Set[str] = field(default_factory=set)        # depth-0 pathway nodes
    structures: List[Dict] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
def _mols(side: str) -> List[Chem.Mol]:
    out = []
    for frag in side.split("."):
        m = parse(frag)
        if m is not None and m.GetNumAtoms():
            out.append(m)
    return out


def _fp(mol: Chem.Mol):
    try:
        return _FPGEN.GetFingerprint(mol)
    except Exception:                                              # noqa: BLE001
        return None


def _best_substrate(educts: Sequence[Chem.Mol], product: Chem.Mol) -> Optional[Chem.Mol]:
    """Which educt is this product's precursor?

    A transformation keeps most of the scaffold, so the precursor is the educt
    most similar to the product.  Picking the largest educt instead would hand a
    reaction such as ``catechol + NADH >> product + NAD+`` to the cofactor.
    """
    if not educts:
        return None
    if len(educts) == 1:
        return educts[0]
    pf = _fp(product)
    if pf is None:
        return max(educts, key=lambda m: m.GetNumHeavyAtoms())
    best, best_sim = None, -1.0
    for e in educts:
        ef = _fp(e)
        sim = DataStructs.TanimotoSimilarity(pf, ef) if ef is not None else 0.0
        if sim > best_sim:
            best, best_sim = e, sim
    return best


def _structure_index(pkg: dict) -> Dict[str, str]:
    """canonical SMILES -> compound name."""
    idx: Dict[str, str] = {}
    for st in pkg.get("structures") or []:
        smi = canonical(st.get("canonicalSmiles") or st.get("smiles") or "")
        if smi and smi not in idx:
            idx[smi] = str(st.get("name") or "")
    return idx


def _reaction_pairs(pkg: dict, label: str, names: Dict[str, str]) -> Tuple[List[Dict], Dict]:
    pairs: List[Dict] = []
    skipped = Counter()

    for rx in pkg.get("reactions") or []:
        if rx.get("multistep"):
            skipped["multistep"] += 1
            continue
        if str(rx.get("reviewStatus", "")).lower() not in ("reviewed", ""):
            skipped["not reviewed"] += 1
            continue
        smirks = rx.get("smirks") or ""
        if ">>" not in smirks:
            skipped["no smirks"] += 1
            continue
        left, right = smirks.split(">>", 1)
        educts, products = _mols(left), _mols(right)
        if not educts or not products:
            skipped["unparsable"] += 1
            continue

        # drop declared co-substrates by name before pairing
        declared = {_norm(e.get("compoundName", ""))
                    for e in (rx.get("educts") or [])}
        if declared & COFACTORS and len(educts) > 1:
            educts = [m for m in educts
                      if _norm(names.get(canonical(m) or "", "")) not in COFACTORS] or educts

        refs = rx.get("medlineRefs") or []
        evidence = (f"enviPath {label} {rx.get('name', '')}"
                    + (f" · PMID {','.join(str(x) for x in refs[:3])}" if refs else ""))

        for prod in products:
            hp = prod.GetNumHeavyAtoms()
            if not (MIN_HEAVY <= hp <= MAX_HEAVY):
                skipped["product size"] += 1
                continue
            sub = _best_substrate(educts, prod)
            if sub is None:
                continue
            hs = sub.GetNumHeavyAtoms()
            if not (MIN_HEAVY <= hs <= MAX_HEAVY):
                skipped["substrate size"] += 1
                continue
            if hp < MIN_RETAINED_FRACTION * hs:
                skipped["leaving fragment"] += 1
                continue
            s, p = canonical(sub), canonical(prod)
            if not s or not p or inchikey14(s) == inchikey14(p):
                skipped["identical"] += 1
                continue
            if _norm(names.get(p, "")) in COFACTORS:
                skipped["cofactor product"] += 1
                continue
            pairs.append({
                "substrate_name": names.get(s, ""),
                "substrate_smiles": s,
                "product_name": names.get(p, ""),
                "product_smiles": p,
                "mechanism": "microbial",
                "branch": "biotic",
                "mechanism_evidence": "library_default",
                "dataset": f"envipath::{label}",
                "annotation": rx.get("name", ""),
                "evidence_ref": evidence,
                "matrix": label,
            })
    return pairs, dict(skipped)


def _rules(pkg: dict, label: str) -> List[EnviPathRule]:
    out: List[EnviPathRule] = []
    seen: Set[str] = set()
    for r in pkg.get("rules") or []:
        smirks = r.get("smirks")
        if not smirks or ">>" not in smirks or smirks in seen:
            continue
        left, right = smirks.split(">>", 1)
        try:                                    # must compile in BOTH directions
            fwd = AllChem.ReactionFromSmarts(smirks)
            rev = AllChem.ReactionFromSmarts(f"{right}>>{left}")
            if fwd is None or rev is None:
                continue
            fwd.Initialize()
            rev.Initialize()
        except Exception:                                          # noqa: BLE001
            continue
        seen.add(smirks)
        out.append(EnviPathRule(
            rule_id=str(r.get("name") or f"ep{len(out):04d}"),
            name=str(r.get("name") or ""),
            description=re.sub(r"<[^>]+>|&rarr;", " ",
                               str(r.get("description") or "")).strip()[:160],
            forward_smirks=smirks,
            reverse_smirks=f"{right}>>{left}",
            package=label,
            composite=bool(r.get("isCompositeRule")),
        ))
    return out


def _roots(pkg: dict) -> Set[str]:
    """Compounds at pathway depth 0 - what was applied or discharged."""
    out: Set[str] = set()
    for pw in pkg.get("pathways") or []:
        for node in pw.get("nodes") or []:
            if node.get("depth") == 0 and node.get("smiles"):
                smi = canonical(node["smiles"])
                if smi:
                    out.add(smi)
    return out


def load_package(path: Path) -> Package:
    pkg = json.loads(Path(path).read_text(encoding="utf-8"))
    label = str(pkg.get("package_label") or Path(path).stem)
    names = _structure_index(pkg)
    pairs, skipped = _reaction_pairs(pkg, label, names)
    rules = _rules(pkg, label)
    roots = _roots(pkg)

    structures = []
    for st in pkg.get("structures") or []:
        smi = canonical(st.get("canonicalSmiles") or st.get("smiles") or "")
        if smi:
            structures.append({"name": st.get("name") or "", "smiles": smi,
                               "source": f"envipath::{label}"})

    return Package(
        label=label, pairs=pairs, rules=rules, roots=roots, structures=structures,
        stats={
            "reactions_in_package": len(pkg.get("reactions") or []),
            "pairs_extracted": len(pairs),
            "reactions_skipped": skipped,
            "rules": len(rules),
            "pathways": len(pkg.get("pathways") or []),
            "pathway_root_compounds": len(roots),
            "structures": len(structures),
        })


def load_packages(directory: Path,
                  patterns: Iterable[str] = ("*_full.json",)) -> List[Package]:
    directory = Path(directory)
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(directory.glob(pat)))
    return [load_package(f) for f in files]
