"""Module I - Transformation Rule Mining.

Converts experimentally confirmed substrate/product pairs (biotic and abiotic alike)
into a unified library of REVERSIBLE structural rules.

Pipeline, per pair:
    1. establish atom correspondence between substrate and product (MCS based);
    2. mark the positions exhibiting structural change -> the transformation site;
    3. extract a template around that site and write it in reverse, so that
       application proceeds from product toward parent;
    4. validate the mined rule by re-application and comparison with the known
       counterpart.  Failures are QUARANTINED and reported, never silently dropped
       (mapping errors otherwise turn valuable reaction data into noise, ref [16]).

A second routine cross-checks the hand-written library in ``rules.py`` against the
same literature pairs, giving an honest coverage figure per mechanism.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS

from .chem import canonical, inchikey14, largest_fragment, parse
from .rules import MECH_TO_BRANCH, TransformationRule, compile_library

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------------------- #
# 1-2.  atom correspondence and transformation site
# --------------------------------------------------------------------------- #
def atom_correspondence(sub: Chem.Mol, prod: Chem.Mol,
                        timeout: int = 10) -> Dict[int, int]:
    """Product atom index -> substrate atom index, via maximum common substructure.

    Bonds are compared with CompareAny so that a bond-order change does not break
    the common core; the change is then detected explicitly in ``transformation_site``.
    """
    try:
        mcs = rdFMCS.FindMCS(
            [sub, prod],
            timeout=timeout,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
        )
    except Exception:                                              # noqa: BLE001
        return {}
    if not mcs.smartsString:
        return {}
    q = Chem.MolFromSmarts(mcs.smartsString)
    if q is None:
        return {}
    ms = sub.GetSubstructMatch(q)
    mp = prod.GetSubstructMatch(q)
    if not ms or not mp or len(ms) != len(mp):
        return {}
    return dict(zip(mp, ms))


def transformation_site(sub: Chem.Mol, prod: Chem.Mol,
                        corr: Dict[int, int]) -> Set[int]:
    """Indices, on the PRODUCT, of atoms whose local structure changed."""
    site: Set[int] = set()
    inv = {v: k for k, v in corr.items()}

    for pidx in range(prod.GetNumAtoms()):
        if pidx not in corr:                       # atom created by the reaction
            site.add(pidx)
            continue
        pa = prod.GetAtomWithIdx(pidx)
        sa = sub.GetAtomWithIdx(corr[pidx])
        if (pa.GetTotalNumHs() != sa.GetTotalNumHs()
                or pa.GetFormalCharge() != sa.GetFormalCharge()
                or pa.GetDegree() != sa.GetDegree()
                or pa.GetIsAromatic() != sa.GetIsAromatic()):
            site.add(pidx)
            continue
        # bond-level comparison across the correspondence
        for bond in pa.GetBonds():
            nb = bond.GetOtherAtomIdx(pidx)
            if nb not in corr:                     # neighbour is new
                site.add(pidx)
                break
            sbond = sub.GetBondBetweenAtoms(corr[pidx], corr[nb])
            if sbond is None or sbond.GetBondType() != bond.GetBondType():
                site.add(pidx)
                break

    # substrate atoms that disappeared: mark their surviving neighbours on the product
    for sidx in range(sub.GetNumAtoms()):
        if sidx in inv:
            continue
        for nb in sub.GetAtomWithIdx(sidx).GetNeighbors():
            if nb.GetIdx() in inv:
                site.add(inv[nb.GetIdx()])
    return site


def _environment(mol: Chem.Mol, core: Set[int], radius: int = 1) -> Set[int]:
    env = set(core)
    for _ in range(radius):
        for idx in list(env):
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                env.add(nb.GetIdx())
    return env


# --------------------------------------------------------------------------- #
# 3.  reverse template extraction
# --------------------------------------------------------------------------- #
@dataclass
class MinedRule:
    pair_id: str
    mechanism: str
    reverse_template: str          # product >> substrate  (retro direction)
    forward_template: str          # substrate >> product
    site_size: int
    substrate_smiles: str
    product_smiles: str
    validated: bool = False
    quarantine_reason: str = ""
    matrix: str = ""

    @property
    def branch(self) -> str:
        return MECH_TO_BRANCH.get(self.mechanism, "unknown")


def _fragment_smarts(mol: Chem.Mol, atoms: Set[int], mapnums: Dict[int, int],
                     explicit_h: bool) -> Optional[str]:
    work = Chem.RWMol(mol)
    for idx, num in mapnums.items():
        work.GetAtomWithIdx(idx).SetAtomMapNum(num)
    try:
        frag = Chem.MolFragmentToSmiles(
            work.GetMol(), atomsToUse=sorted(atoms),
            canonical=True, isomericSmiles=False,
            allHsExplicit=explicit_h, allBondsExplicit=True,
        )
    except Exception:                                              # noqa: BLE001
        return None
    return frag or None


def extract_reverse_template(sub: Chem.Mol, prod: Chem.Mol,
                             corr: Dict[int, int], site: Set[int],
                             radius: int = 1) -> Optional[Tuple[str, str]]:
    """Return (reverse_template, forward_template) as reaction SMARTS strings."""
    if not site:
        return None
    prod_env = _environment(prod, site, radius)
    sub_env = {corr[p] for p in prod_env if p in corr}
    sub_site = {corr[p] for p in site if p in corr}
    sub_env |= _environment(sub, sub_site, radius)
    # atoms deleted by the forward reaction must appear on the substrate side
    for sidx in range(sub.GetNumAtoms()):
        if sidx not in corr.values():
            for nb in sub.GetAtomWithIdx(sidx).GetNeighbors():
                if nb.GetIdx() in sub_env:
                    sub_env.add(sidx)
                    break
    if not sub_env:
        return None

    # map numbers only on atoms present on both sides of the template
    shared = [p for p in sorted(prod_env) if p in corr and corr[p] in sub_env]
    pmap = {p: i + 1 for i, p in enumerate(shared)}
    smap = {corr[p]: i + 1 for i, p in enumerate(shared)}

    prod_q = _fragment_smarts(prod, prod_env, pmap, explicit_h=True)
    prod_p = _fragment_smarts(prod, prod_env, pmap, explicit_h=False)
    sub_q = _fragment_smarts(sub, sub_env, smap, explicit_h=True)
    sub_p = _fragment_smarts(sub, sub_env, smap, explicit_h=False)
    if not all([prod_q, prod_p, sub_q, sub_p]):
        return None
    return f"{prod_q}>>{sub_p}", f"{sub_q}>>{prod_p}"


# --------------------------------------------------------------------------- #
# 4.  round-trip validation of the mined rule
# --------------------------------------------------------------------------- #
def apply_template(template: str, smiles: str, max_products: int = 50) -> List[str]:
    rxn = AllChem.ReactionFromSmarts(template)
    if rxn is None:
        return []
    mol = parse(smiles)
    if mol is None:
        return []
    out: List[str] = []
    try:
        rxn.Initialize()
        for prods in rxn.RunReactants((mol,))[:max_products]:
            for p in prods:
                try:
                    p = largest_fragment(p)
                    Chem.SanitizeMol(p)
                except Exception:                                  # noqa: BLE001
                    continue
                smi = canonical(p)
                if smi:
                    out.append(smi)
    except Exception:                                              # noqa: BLE001
        return []
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def validate_mined_rule(rule: MinedRule) -> MinedRule:
    """Reapply the mined reverse rule to its own product; compare with the substrate."""
    target = inchikey14(rule.substrate_smiles)
    produced = apply_template(rule.reverse_template, rule.product_smiles)
    if not produced:
        rule.validated = False
        rule.quarantine_reason = "reverse template produced no output"
        return rule
    keys = {inchikey14(s) for s in produced}
    if target in keys:
        rule.validated = True
        rule.quarantine_reason = ""
    else:
        rule.validated = False
        rule.quarantine_reason = (
            f"round-trip mismatch ({len(produced)} candidate(s), substrate not recovered)"
        )
    return rule


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def mine_rules(pairs: pd.DataFrame, radius: int = 1) -> Tuple[List[MinedRule], Dict]:
    mined: List[MinedRule] = []
    failures: List[Dict[str, str]] = []

    for i, row in pairs.reset_index(drop=True).iterrows():
        pair_id = f"{row['substrate_name']}->{row['product_name']}"
        sub, prod = parse(row["substrate_smiles"]), parse(row["product_smiles"])
        if sub is None or prod is None:
            failures.append({"pair": pair_id, "reason": "unparsable SMILES"})
            continue
        corr = atom_correspondence(sub, prod)
        if not corr:
            failures.append({"pair": pair_id, "reason": "no atom correspondence"})
            continue
        site = transformation_site(sub, prod, corr)
        if not site:
            failures.append({"pair": pair_id, "reason": "no structural change detected"})
            continue
        tmpl = extract_reverse_template(sub, prod, corr, site, radius)
        if tmpl is None:
            failures.append({"pair": pair_id, "reason": "template extraction failed"})
            continue
        rule = MinedRule(
            pair_id=pair_id,
            mechanism=row["mechanism"],
            reverse_template=tmpl[0],
            forward_template=tmpl[1],
            site_size=len(site),
            substrate_smiles=canonical(row["substrate_smiles"]),
            product_smiles=canonical(row["product_smiles"]),
            matrix=row.get("matrix", ""),
        )
        mined.append(validate_mined_rule(rule))

    validated = [r for r in mined if r.validated]
    quarantined = [r for r in mined if not r.validated]
    stats = {
        "pairs_in": int(len(pairs)),
        "templates_extracted": len(mined),
        "validated": len(validated),
        "quarantined": len(quarantined),
        "extraction_failures": len(failures),
        "validation_rate": round(len(validated) / max(1, len(mined)), 3),
        "by_mechanism": {
            m: {
                "extracted": sum(1 for r in mined if r.mechanism == m),
                "validated": sum(1 for r in mined if r.mechanism == m and r.validated),
            }
            for m in sorted({r.mechanism for r in mined})
        },
        "quarantine_reasons": dict(Counter(r.quarantine_reason for r in quarantined)),
        "extraction_failure_detail": failures,
        "mean_site_size": round(
            sum(r.site_size for r in mined) / max(1, len(mined)), 2),
    }
    return mined, stats


# --------------------------------------------------------------------------- #
# cross-check: does the hand-written library reproduce the literature pairs?
# --------------------------------------------------------------------------- #
def library_coverage(pairs: pd.DataFrame,
                     library: Optional[Sequence[TransformationRule]] = None) -> Dict:
    lib = list(library) if library is not None else compile_library()
    per_mech = defaultdict(lambda: {"n": 0, "covered": 0, "mech_correct": 0})
    rows = []

    for _, row in pairs.iterrows():
        sub, prod = row["substrate_smiles"], row["product_smiles"]
        target = inchikey14(prod)
        hits = []
        for r in lib:
            if r.filt is not None:
                m = parse(sub)
                if m is None or not m.HasSubstructMatch(r.filt):
                    continue
            produced = apply_template(r.forward_smirks, sub)
            if target in {inchikey14(s) for s in produced}:
                hits.append(r)
        mech = row["mechanism"]
        per_mech[mech]["n"] += 1
        if hits:
            per_mech[mech]["covered"] += 1
            if any(h.mechanism == mech for h in hits):
                per_mech[mech]["mech_correct"] += 1
        rows.append({
            "pair": f"{row['substrate_name']}->{row['product_name']}",
            "true_mechanism": mech,
            "rules_reproducing": ",".join(h.rule_id for h in hits) or "-",
            "mechanisms_offered": ",".join(sorted({h.mechanism for h in hits})) or "-",
            "covered": bool(hits),
            "mechanism_recovered": any(h.mechanism == mech for h in hits),
        })

    n = len(pairs)
    covered = sum(1 for r in rows if r["covered"])
    mech_ok = sum(1 for r in rows if r["mechanism_recovered"])
    summary = {
        "pairs": int(n),
        "reproduced_by_library": covered,
        "coverage": round(covered / max(1, n), 3),
        "mechanism_recovered": mech_ok,
        "mechanism_recovery_rate": round(mech_ok / max(1, n), 3),
        "per_mechanism": {k: dict(v) for k, v in sorted(per_mech.items())},
    }
    return {"summary": summary, "detail": rows}


def save_mined(mined: List[MinedRule], stats: Dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in mined]).to_csv(
        outdir / "mined_rules.csv", index=False)
    (outdir / "module1_mining_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
