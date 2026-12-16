"""Shared cheminformatics helpers: canonicalisation, site-index tracking, scaffolds."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def parse(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:                                              # noqa: BLE001
        return None
    return mol


def canonical(smiles_or_mol) -> Optional[str]:
    mol = parse(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def canonical_with_site_remap(mol: Chem.Mol,
                              site_idx: Iterable[int]) -> Optional[Tuple[str, List[int]]]:
    """Canonicalise ``mol`` and remap atom indices in ``site_idx`` to the atom order
    that re-parsing the canonical SMILES will produce.

    RDKit exposes the output atom order on the molecule after MolToSmiles, so the
    canonical SMILES can be used as the stored representation without losing the
    atom-level labels.  This is what lets the dataset be a plain text file.
    """
    try:
        smi = Chem.MolToSmiles(mol)
        # the property is "[0,1,2,...]" - with a trailing comma in some RDKit
        # versions and without it in others, so parse it tolerantly
        raw = mol.GetProp("_smilesAtomOutputOrder").strip().strip("[]")
        order = [int(tok) for tok in raw.split(",") if tok.strip()]
    except Exception:                                              # noqa: BLE001
        return None
    if len(order) != mol.GetNumAtoms():
        return None
    old_to_new = {old: new for new, old in enumerate(order)}
    remapped = sorted({old_to_new[i] for i in site_idx if i in old_to_new})
    if canonical(smi) is None:
        return None
    return smi, remapped


@lru_cache(maxsize=200_000)
def _inchikey14_cached(smiles: str) -> Optional[str]:
    mol = parse(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol).split("-")[0]
    except Exception:                                              # noqa: BLE001
        return None


def inchikey14(smiles_or_mol) -> Optional[str]:
    """First (skeleton) block of the InChIKey - the identity used for verification.

    Memoised on SMILES: structure identity is asked for tens of thousands of times
    per retrieval run and InChI generation is the dominant cost when it is not.
    """
    if isinstance(smiles_or_mol, str):
        return _inchikey14_cached(smiles_or_mol)
    if smiles_or_mol is None:
        return None
    try:
        return Chem.MolToInchiKey(smiles_or_mol).split("-")[0]
    except Exception:                                              # noqa: BLE001
        return None


def scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold, used for leakage-free partitioning."""
    mol = parse(smiles)
    if mol is None:
        return ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        smi = Chem.MolToSmiles(core)
        return smi if smi else "ACYCLIC"
    except Exception:                                              # noqa: BLE001
        return "ACYCLIC"


def exact_mass(smiles_or_mol) -> float:
    mol = parse(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    if mol is None:
        return float("nan")
    return Descriptors.ExactMolWt(mol)


def molecular_formula(smiles_or_mol) -> str:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = parse(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    return "" if mol is None else CalcMolFormula(mol)


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def heavy_atoms(smiles: str) -> int:
    mol = parse(smiles)
    return 0 if mol is None else mol.GetNumHeavyAtoms()


def reaction_site_from_products(product_mol: Chem.Mol) -> Set[int]:
    """Atom indices of the reaction site on an RDKit reaction product.

    RunReactants annotates product atoms: ``old_mapno`` marks atoms that matched a
    mapped template atom (i.e. the edited region) and the absence of
    ``react_atom_idx`` marks atoms created by the template.  Their union is the
    transformation site, obtained deterministically - no atom-mapping model, hence
    none of the mapping noise that corrupts mined rule libraries (ref [16]).
    """
    site: Set[int] = set()
    for atom in product_mol.GetAtoms():
        if atom.HasProp("old_mapno") or not atom.HasProp("react_atom_idx"):
            site.add(atom.GetIdx())
    return site


def expand_symmetry(mol: Chem.Mol, site: Iterable[int]) -> Set[int]:
    """Add every atom topologically equivalent to a site atom.

    Atoms in the same canonical symmetry class are indistinguishable, so marking
    only one of them would score a chemically correct localisation as an error
    (4-chlorophenol has two equivalent ring positions, for instance).
    """
    site = set(site)
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:                                              # noqa: BLE001
        return site
    classes = {ranks[i] for i in site if i < len(ranks)}
    return {i for i, r in enumerate(ranks) if r in classes} | site


def dilate_site(mol: Chem.Mol, site: Iterable[int], radius: int = 0) -> Set[int]:
    """Optionally grow the site label by ``radius`` bonds (label smoothing)."""
    out = set(site)
    for _ in range(radius):
        for idx in list(out):
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                out.add(nb.GetIdx())
    return out


def tanimoto(a: str, b: str) -> float:
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs
    ma, mb = parse(a), parse(b)
    if ma is None or mb is None:
        return 0.0
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma), gen.GetFingerprint(mb))


def unique_canonical(smiles_list: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for s in smiles_list:
        c = canonical(s)
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out
