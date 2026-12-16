"""Molecular graph featurisation and batching (no torch-geometric dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from rdkit import Chem

from .chem import parse

ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"]
HYBRIDISATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

# functional-group context: gives the network the chemistry the rules key on
GROUP_SMARTS = {
    "phenol": "[c][OX2H]",
    "aniline": "[c][NX3;H1,H2]",
    "aryl_halide": "[c][F,Cl,Br,I]",
    "alkyl_halide": "[CX4][F,Cl,Br,I]",
    "nitro": "[N+](=O)[O-]",
    "azo": "[NX2]=[NX2]",
    "carboxylic_acid": "[CX3](=O)[OX2H]",
    "ester": "[CX3](=O)[OX2][#6]",
    "amide": "[CX3](=O)[NX3]",
    "ether": "[#6][OX2][#6]",
    "sulfonate": "[SX4](=O)(=O)[OX2H,OX1-]",
    "sulfoxide": "[SX3](=O)",
    "sulfide": "[#6][SX2][#6]",
    "phosphate_ester": "[PX4](=O)[OX2][#6]",
    "alcohol": "[CX4][OX2H]",
    "aldehyde_ketone": "[CX3]=[OX1]",
    "nitrile": "[CX2]#[NX1]",
    "alkene": "[#6]=[#6]",
    "perfluoroalkyl": "[CX4](F)(F)F",
    "benzotriazole": "c1ccc2nnnc2c1",
}
_GROUP_QUERIES = {k: Chem.MolFromSmarts(v) for k, v in GROUP_SMARTS.items()}

ATOM_FEATURE_NAMES = (
    [f"elem_{e}" for e in ELEMENTS] + ["elem_other"]
    + [f"deg_{i}" for i in range(5)]
    + [f"nH_{i}" for i in range(5)]
    + ["charge_neg", "charge_zero", "charge_pos"]
    + [f"hyb_{i}" for i in range(len(HYBRIDISATIONS))] + ["hyb_other"]
    + ["aromatic", "in_ring", "ring3", "ring5", "ring6", "halogen",
       "heteroatom", "is_terminal", "explicit_valence_norm", "mass_norm"]
    + [f"grp_{g}" for g in GROUP_SMARTS]
)
ATOM_FDIM = len(ATOM_FEATURE_NAMES)
BOND_FDIM = len(BOND_TYPES) + 4   # + conjugated, in_ring, stereo_any, ring_size6


def _onehot(value, choices) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(value)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(mol: Chem.Mol) -> np.ndarray:
    group_members = {g: set() for g in GROUP_SMARTS}
    for g, q in _GROUP_QUERIES.items():
        if q is None:
            continue
        for match in mol.GetSubstructMatches(q):
            group_members[g].update(match)

    rows = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        f: List[float] = []
        f += _onehot(atom.GetSymbol(), ELEMENTS)
        f += [1.0 if atom.GetDegree() == i else 0.0 for i in range(5)]
        f += [1.0 if atom.GetTotalNumHs() == i else 0.0 for i in range(5)]
        c = atom.GetFormalCharge()
        f += [float(c < 0), float(c == 0), float(c > 0)]
        f += _onehot(atom.GetHybridization(), HYBRIDISATIONS)
        f += [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.IsInRingSize(3)),
            float(atom.IsInRingSize(5)),
            float(atom.IsInRingSize(6)),
            float(atom.GetSymbol() in ("F", "Cl", "Br", "I")),
            float(atom.GetAtomicNum() not in (6, 1)),
            float(atom.GetDegree() == 1),
            atom.GetExplicitValence() / 6.0,
            atom.GetMass() / 100.0,
        ]
        f += [float(idx in group_members[g]) for g in GROUP_SMARTS]
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)


def bond_features(bond: Chem.Bond) -> List[float]:
    f = [1.0 if bond.GetBondType() == t else 0.0 for t in BOND_TYPES]
    f += [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
        float(bond.IsInRingSize(6)),
    ]
    return f


@dataclass
class Graph:
    x: torch.Tensor            # [n_atoms, ATOM_FDIM]
    edge_index: torch.Tensor   # [2, n_edges] (both directions)
    edge_attr: torch.Tensor    # [n_edges, BOND_FDIM]
    site: torch.Tensor         # [n_atoms] float 0/1
    rule: int
    mech: int
    smiles: str
    meta: dict


def mol_to_graph(smiles: str, site_indices: Sequence[int] = (),
                 rule: int = -1, mech: int = -1,
                 meta: Optional[dict] = None) -> Optional[Graph]:
    mol = parse(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.from_numpy(atom_features(mol))
    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        eattr += [bf, bf]
    if not src:                                    # single-atom molecule: self loop
        src, dst = [0], [0]
        eattr = [[0.0] * BOND_FDIM]
    site = torch.zeros(mol.GetNumAtoms())
    for i in site_indices:
        if 0 <= i < mol.GetNumAtoms():
            site[i] = 1.0
    return Graph(
        x=x,
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(eattr, dtype=torch.float32),
        site=site,
        rule=rule,
        mech=mech,
        smiles=smiles,
        meta=meta or {},
    )


@dataclass
class Batch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch_idx: torch.Tensor    # [n_atoms] graph id per atom
    site: torch.Tensor
    rule: torch.Tensor
    mech: torch.Tensor
    n_graphs: int
    graphs: List[Graph]

    def to(self, device) -> "Batch":
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.batch_idx = self.batch_idx.to(device)
        self.site = self.site.to(device)
        self.rule = self.rule.to(device)
        self.mech = self.mech.to(device)
        return self


def collate(graphs: Sequence[Graph]) -> Batch:
    xs, eidx, eattr, bidx, sites, rules, mechs = [], [], [], [], [], [], []
    offset = 0
    for gi, g in enumerate(graphs):
        n = g.x.shape[0]
        xs.append(g.x)
        eidx.append(g.edge_index + offset)
        eattr.append(g.edge_attr)
        bidx.append(torch.full((n,), gi, dtype=torch.long))
        sites.append(g.site)
        rules.append(g.rule)
        mechs.append(g.mech)
        offset += n
    return Batch(
        x=torch.cat(xs, 0),
        edge_index=torch.cat(eidx, 1),
        edge_attr=torch.cat(eattr, 0),
        batch_idx=torch.cat(bidx, 0),
        site=torch.cat(sites, 0),
        rule=torch.tensor(rules, dtype=torch.long),
        mech=torch.tensor(mechs, dtype=torch.long),
        n_graphs=len(graphs),
        graphs=list(graphs),
    )
