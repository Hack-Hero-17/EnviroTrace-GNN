"""Tier 1 loaders - confirmed environmental transformation reactions.

The proof of concept previously trained on reactions it had generated itself: the
hand-written forward library applied to a 104-compound catalogue.  That corpus is
circular (the engine that generates a reaction also verifies it) and structurally
narrow (22 Bemis-Murcko scaffolds), so nothing measured on it transfers.

This module reads the Tier 1 sources in ``data/Tier1/`` and normalises them into a
single table of CONFIRMED substrate/product pairs:

    data/Tier1/biotic_eawag/
        EAWAGBBD_Transformations.csv   Eawag-BBD pathway steps (microbial)
        EawagTPandParents.xlsx         curated TP <-> parent pairs, named transformation
    data/Tier1/abiotic_epa_cts/
        epa_chet_reactions_with_smiles.csv   EPA CTS / CHET reaction libraries
        epa_chet_chemicals_all.csv           their compound table
    data/Tier1/literature_reftps/
        S74_REFTPS_Transformations.csv  literature TPs with per-reaction DOI
    data/Tier1/candidate_universe/
        S60_SWISSPEST19.xlsx            parents + metabolites, retrieval universe

Mechanism labelling is explicit about its own provenance.  ``mechanism_evidence``
records whether the mechanism came from a per-reaction annotation (``scheme`` /
``transformation_name``) or merely from the library a reaction belongs to
(``library_default``).  Reactions whose route is genuinely not recorded are
labelled ``unspecified`` and masked out of the mechanism loss rather than being
given a guessed tag - P6, absence of a rule is not evidence of absence, applied to
the labels themselves.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from rdkit import Chem, RDLogger

from .chem import canonical, inchikey14, largest_fragment, parse

RDLogger.DisableLog("rdApp.*")

MIN_HEAVY = 3
MAX_HEAVY = 70

MECHANISMS = ["microbial", "metabolic", "photolytic", "hydrolytic",
              "oxidative", "reductive", "unspecified"]
MECH_TO_BRANCH = {
    "microbial": "biotic", "metabolic": "biotic",
    "photolytic": "abiotic", "hydrolytic": "abiotic",
    "oxidative": "abiotic", "reductive": "abiotic",
    "unspecified": "unspecified",
}

# Keyword -> mechanism, applied to a per-reaction annotation (scheme or
# transformation name).  Ordered: the first match wins, so the more specific
# phrases come first.
_MECH_KEYWORDS: List[tuple] = [
    (r"photo|photoly|irradiat|sunlight|uv ", "photolytic"),
    (r"hydroly|hydrolys|ester cleavage|amide cleavage|ring contraction", "hydrolytic"),
    (r"reduct|reduced|nitro reduction|dehalogenation.*reduct|hydrogenat"
     r"|sulfur reduction", "reductive"),
    (r"ozon|chlorinat|oxidat|oxidation|sulphoxid|sulfoxid|epoxid|hydroxylat"
     r"|n-oxid|s-oxid|dehydrogenat", "oxidative"),
    (r"conjugat|glucuronid|sulfat(e|ion)|acetylat|glutathion|methylat", "metabolic"),
    (r"dealkylat|demethylat|deethylat|desisopropyl|desmethyl|didesmethyl"
     r"|deamin|desamino|decarboxylat|cleavage|ether cleavage|dehalogenat"
     r"|substitution|elimination|mineralis|mineraliz", "microbial"),
]


def _mechanism_from_text(text: Optional[str]) -> Optional[str]:
    if not isinstance(text, str):
        return None
    t = text.strip().lower()
    if not t or t in {"na", "nan", "none", "multiple", "unknown", "-"}:
        return None
    for pattern, mech in _MECH_KEYWORDS:
        if re.search(pattern, t):
            return mech
    return None


# library -> (mechanism, note).  Used only where no per-reaction annotation exists.
_CHET_LIB_DEFAULT = {
    "CTS Abiotic Hydrolysis": "hydrolytic",
    "EFSA MetaPath": "metabolic",
    "EPA PFAS": "microbial",
    # these three are degradate relationships collected from EPA analytical
    # methods and fact sheets; the route that produced them is not recorded,
    # so they are NOT given a mechanism they do not have
    "EPA Environmental Chemistry Methods": "unspecified",
    "AMOS Methods & Fact Sheets": "unspecified",
    "Miscellaneous": "unspecified",
}


@dataclass
class Pair:
    substrate_name: str
    substrate_smiles: str
    product_name: str
    product_smiles: str
    mechanism: str
    branch: str
    mechanism_evidence: str      # scheme | transformation_name | library_default
    dataset: str                 # which Tier 1 file it came from
    annotation: str = ""         # the raw annotation text, kept for audit
    evidence_ref: str = ""       # DOI / citation where the source carries one
    matrix: str = ""


# --------------------------------------------------------------------------- #
def _clean(smiles) -> Optional[str]:
    """Canonical SMILES of the largest fragment, or None if unusable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = parse(smiles.strip())
    if mol is None:
        return None
    mol = largest_fragment(mol)
    try:
        Chem.SanitizeMol(mol)
    except Exception:                                              # noqa: BLE001
        return None
    if not (MIN_HEAVY <= mol.GetNumHeavyAtoms() <= MAX_HEAVY):
        return None
    return canonical(mol)


def _make_pair(sub, prod, mech, evidence, dataset, **kw) -> Optional[Pair]:
    s, p = _clean(sub), _clean(prod)
    if s is None or p is None:
        return None
    if inchikey14(s) == inchikey14(p):            # not a transformation
        return None
    mech = mech or "unspecified"
    return Pair(
        substrate_smiles=s, product_smiles=p,
        substrate_name=str(kw.get("substrate_name", "") or "")[:120],
        product_name=str(kw.get("product_name", "") or "")[:120],
        mechanism=mech, branch=MECH_TO_BRANCH.get(mech, "unspecified"),
        mechanism_evidence=evidence, dataset=dataset,
        annotation=str(kw.get("annotation", "") or "")[:120],
        evidence_ref=str(kw.get("evidence_ref", "") or "")[:200],
        matrix=str(kw.get("matrix", "") or "")[:80],
    )


# --------------------------------------------------------------------------- #
# individual sources
# --------------------------------------------------------------------------- #
def load_eawag_bbd(path: Path) -> List[Pair]:
    """Eawag-BBD pathway steps: microbial degradation, predecessor -> successor."""
    df = pd.read_csv(path, encoding="latin-1")
    out = []
    for _, r in df.iterrows():
        mech = _mechanism_from_text(r.get("Transformation")) or "microbial"
        pair = _make_pair(
            r.get("Predecessor_SMILES"), r.get("Successor_SMILES"),
            mech, "library_default", "eawag_bbd",
            substrate_name=r.get("Predecessor_Name"),
            product_name=r.get("Successor_Name"),
            annotation=r.get("Transformation"),
            evidence_ref=r.get("Reference_Description"),
            matrix=r.get("Biosystem") or "soil_sludge",
        )
        if pair:
            out.append(pair)
    return out


def load_eawag_tp_parents(path: Path) -> List[Pair]:
    """Curated TP <-> parent pairs with a named transformation on each row."""
    df = pd.read_excel(path)
    smiles = dict(zip(df["Eawag_ID"], df["SMILES"]))
    names = dict(zip(df["Eawag_ID"], df["Name"]))
    out = []
    for _, r in df[df["ParentOrTP"] == "TP"].iterrows():
        parent_id = r.get("Eawag_ID_of_Pair")
        if parent_id not in smiles:
            continue
        annot = r.get("Transformation")
        mech = _mechanism_from_text(annot)
        pair = _make_pair(
            smiles[parent_id], r.get("SMILES"),
            mech or "microbial",
            "transformation_name" if mech else "library_default",
            "eawag_tp_parents",
            substrate_name=names.get(parent_id),
            product_name=r.get("Name"),
            annotation=annot,
            matrix="wastewater",
        )
        if pair:
            out.append(pair)
    return out


def load_epa_cts(path: Path) -> List[Pair]:
    """EPA CTS / CHET reaction libraries, parent -> product with SMILES resolved."""
    df = pd.read_csv(path)
    out = []
    for _, r in df.iterrows():
        lib = r.get("lib_name")
        scheme = r.get("reaction_scheme")
        process = r.get("reaction_process")
        mech = _mechanism_from_text(scheme) or _mechanism_from_text(process)
        evidence = "scheme" if mech else "library_default"
        if mech is None:
            mech = _CHET_LIB_DEFAULT.get(lib, "unspecified")
        pair = _make_pair(
            r.get("parent_smiles"), r.get("product_smiles"),
            mech, evidence, f"epa_cts::{lib}",
            substrate_name=r.get("parent_name"),
            product_name=r.get("product_name"),
            annotation=scheme if isinstance(scheme, str) else process,
            evidence_ref=r.get("parent_dtxsid"),
            matrix=lib,
        )
        if pair:
            out.append(pair)
    return out


def load_reftps(path: Path) -> List[Pair]:
    """S74 REFTPS: literature transformation products, one DOI per reaction."""
    df = pd.read_csv(path)
    out = []
    for _, r in df.iterrows():
        annot = r.get("Transformation")
        mech = _mechanism_from_text(annot)
        pair = _make_pair(
            r.get("Predecessor_SMILES"), r.get("Successor_SMILES"),
            mech or "unspecified",
            "transformation_name" if mech else "library_default",
            "reftps",
            substrate_name=r.get("Predecessor_Name"),
            product_name=r.get("Successor_Name"),
            annotation=annot,
            evidence_ref=r.get("Evidence_DOI"),
            matrix=r.get("Biosystem"),
        )
        if pair:
            out.append(pair)
    return out


# --------------------------------------------------------------------------- #
# candidate universe (not reactions): who may be nominated as a parent
# --------------------------------------------------------------------------- #
def load_candidate_universe(swisspest: Path,
                            eawag_tp_parents: Optional[Path] = None,
                            chet_chemicals: Optional[Path] = None,
                            envipath_dir: Optional[Path] = None) -> pd.DataFrame:
    """Compounds the system is allowed to RETRIEVE as a parent (P4).

    ``is_endpoint`` marks a compound a source records as a parent / applied
    substance rather than a transformation product.  That is the supervised signal
    the terminal classifier needs: a compound can be both, and catalogue membership
    alone cannot decide where the retro search stops.
    """
    rows: List[Dict] = []

    df = pd.read_excel(swisspest)
    for _, r in df.iterrows():
        smi = _clean(r.get("SMILES_MS_Ready") or r.get("SMILES_approvedPPP"))
        if smi is None:
            continue
        rows.append({
            "name": r.get("Name"), "smiles": smi,
            "is_endpoint": str(r.get("ParentOrMetabolite", "")).strip() == "Parent",
            "chem_class": "pesticide", "source": "swisspest19",
        })

    if eawag_tp_parents is not None and Path(eawag_tp_parents).exists():
        df = pd.read_excel(eawag_tp_parents)
        for _, r in df.iterrows():
            smi = _clean(r.get("SMILES"))
            if smi is None:
                continue
            rows.append({
                "name": r.get("Name"), "smiles": smi,
                "is_endpoint": str(r.get("ParentOrTP", "")).strip() == "Parent",
                "chem_class": str(r.get("Category", "") or "unknown"),
                "source": "eawag_tp_parents",
            })

    if chet_chemicals is not None and Path(chet_chemicals).exists():
        df = pd.read_csv(chet_chemicals)
        for _, r in df.iterrows():
            smi = _clean(r.get("smiles"))
            if smi is None:
                continue
            rows.append({
                "name": r.get("primary_name"), "smiles": smi,
                "is_endpoint": False,          # CHET does not state applied status
                "chem_class": "industrial", "source": "epa_chet",
            })

    if envipath_dir is not None and Path(envipath_dir).exists():
        # A compound at pathway depth 0 is what was applied or discharged - the
        # endpoint signal the terminal classifier needs, and the one thing
        # catalogue membership cannot supply, since many intermediates are
        # themselves commercial chemicals.
        from .envipath import load_packages
        for pkg in load_packages(Path(envipath_dir)):
            for st in pkg.structures:
                rows.append({
                    "name": st["name"], "smiles": st["smiles"],
                    "is_endpoint": st["smiles"] in pkg.roots,
                    "chem_class": "envipath", "source": st["source"],
                })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # a compound stated to be a parent anywhere is an endpoint candidate
    out = (out.sort_values("is_endpoint", ascending=False)
              .drop_duplicates(subset="smiles", keep="first")
              .reset_index(drop=True))
    return out


# --------------------------------------------------------------------------- #
def load_envipath(directory: Path) -> List[Pair]:
    """The full enviPath package exports (Eawag BBD, Soil, Sludge).

    These supersede the flat transformation CSV: they carry mapped reaction
    SMIRKS, so a reaction's substrate and products are read from the reaction
    itself rather than from a pre-flattened pair list, and multistep records -
    which compress a whole sub-pathway into one row - can be excluded.
    """
    from .envipath import load_packages
    out: List[Pair] = []
    for pkg in load_packages(Path(directory)):
        for r in pkg.pairs:
            pair = _make_pair(
                r["substrate_smiles"], r["product_smiles"],
                r["mechanism"], r["mechanism_evidence"], r["dataset"],
                substrate_name=r["substrate_name"], product_name=r["product_name"],
                annotation=r["annotation"], evidence_ref=r["evidence_ref"],
                matrix=r["matrix"])
            if pair:
                out.append(pair)
    return out


def load_all(tier1_dir: Path) -> tuple:
    """Read every Tier 1 reaction source and return (DataFrame, stats)."""
    tier1_dir = Path(tier1_dir)
    sources = [
        (load_envipath, tier1_dir / "biotic_eawag"),
        (load_eawag_bbd, tier1_dir / "biotic_eawag" / "EAWAGBBD_Transformations.csv"),
        (load_eawag_tp_parents, tier1_dir / "biotic_eawag" / "EawagTPandParents.xlsx"),
        (load_epa_cts,
         tier1_dir / "abiotic_epa_cts" / "epa_chet_reactions_with_smiles.csv"),
        (load_reftps,
         tier1_dir / "literature_reftps" / "S74_REFTPS_Transformations.csv"),
    ]
    pairs: List[Pair] = []
    per_file: Dict[str, int] = {}
    for fn, path in sources:
        if not path.exists():
            per_file[path.name] = 0
            continue
        got = fn(path)
        per_file[path.name] = len(got)
        pairs.extend(got)

    df = pd.DataFrame([asdict(p) for p in pairs])
    if df.empty:
        return df, {"pairs": 0}

    before = len(df)
    # One reaction is one (substrate, product) edge.  Where two sources record the
    # same edge, keep the one whose mechanism is actually annotated.
    rank = {"scheme": 0, "transformation_name": 0, "library_default": 1}
    df["_rank"] = df["mechanism_evidence"].map(rank).fillna(2)
    df["_unspec"] = (df["mechanism"] == "unspecified").astype(int)
    # where the same edge appears in both, the enviPath package wins over the
    # flattened CSV: it carries the reaction it came from and its citation
    df["_src"] = (~df["dataset"].astype(str).str.startswith("envipath::")).astype(int)
    df = (df.sort_values(["_unspec", "_rank", "_src"])
            .drop_duplicates(subset=["substrate_smiles", "product_smiles"],
                             keep="first")
            .drop(columns=["_rank", "_unspec", "_src"])
            .reset_index(drop=True))

    stats = {
        "pairs_read_per_file": per_file,
        "pairs_after_parsing": before,
        "duplicate_edges_removed": before - len(df),
        "pairs": len(df),
        "unique_substrates": int(df.substrate_smiles.nunique()),
        "unique_products": int(df.product_smiles.nunique()),
        "by_dataset": dict(Counter(df.dataset)),
        "by_mechanism": dict(Counter(df.mechanism)),
        "by_branch": dict(Counter(df.branch)),
        "mechanism_label_provenance": dict(Counter(df.mechanism_evidence)),
        "pairs_with_evidence_ref": int((df.evidence_ref.fillna("") != "").sum()),
    }
    return df, stats
