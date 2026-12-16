"""Unified biotic / abiotic transformation rule library (Module I core artefact).

Design principle P1 (mechanism independence at graph level): a transformation is a
local edit on a molecular graph, and the same edit can arise from enzymatic and
chemical routes alike.  Biotic and abiotic rules therefore populate ONE library and
are separated by a ``mechanism`` tag, not by separate models.

Each rule carries:
    forward_smirks   applied parent -> product (used by the FROZEN verifier, P2)
    reverse_smirks   applied product -> parent (retro direction, Module III)
                     None where the reverse needs a partner fragment that is not
                     observable from a single product; those fall back to catalogue
                     retrieval (P4: retrieve rather than generate).
    substrate_filter SMARTS the PARENT must match for this mechanism to be chemically
                     plausible.  This is what makes the mechanism head (Head C)
                     learnable rather than noise: the same structural edit is gated
                     on a different chemical context per mechanism (e.g. photolytic
                     dehalogenation needs a chromophore, reductive dehalogenation
                     operates on aliphatic polyhalides).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# mechanism taxonomy
# --------------------------------------------------------------------------- #
MECHANISMS = [
    "microbial",    # biotic   - soil / sludge / sediment enzymatic action
    "metabolic",    # biotic   - in-organism phase I processing
    "photolytic",   # abiotic  - direct photolysis in sunlit surface water
    "hydrolytic",   # abiotic  - pH driven hydrolysis
    "oxidative",    # abiotic  - chlorination / ozonation in municipal treatment
    "reductive",    # abiotic  - Fe(0) / sulfide mediated reduction, anoxic
]
MECH_TO_BRANCH = {
    "microbial": "biotic",
    "metabolic": "biotic",
    "photolytic": "abiotic",
    "hydrolytic": "abiotic",
    "oxidative": "abiotic",
    "reductive": "abiotic",
}

# recurring substrate context patterns
_CHROMOPHORE = "[$([c][F,Cl,Br,I]),$([c][N+](=O)[O-]),$([#6]=[#6][c]),$([c]C(=O)[c])]"
_ELECTRON_RICH_ARENE = "[$([c][OX2H]),$([c][NX3;H2,H1]),$([c][OX2][CH3])]"
_ALIPHATIC_POLYHALIDE = "[CX4]([F,Cl,Br])[F,Cl,Br]"


@dataclass
class TransformationRule:
    rule_id: str
    name: str
    mechanism: str
    forward_smirks: str
    reverse_smirks: Optional[str] = None
    substrate_filter: Optional[str] = None
    note: str = ""

    # compiled objects, filled by compile_library()
    fwd: object = field(default=None, repr=False, compare=False)
    rev: object = field(default=None, repr=False, compare=False)
    filt: object = field(default=None, repr=False, compare=False)

    @property
    def branch(self) -> str:
        return MECH_TO_BRANCH[self.mechanism]

    @property
    def reverse_available(self) -> bool:
        return self.rev is not None


# --------------------------------------------------------------------------- #
# the library
# --------------------------------------------------------------------------- #
RAW_RULES: List[TransformationRule] = [
    # ---------------- biotic: microbial (soil / sludge / sediment) ----------
    TransformationRule(
        "B01", "aromatic_hydroxylation", "microbial",
        "[cH:1]>>[c:1]O", "[c:1][OX2H]>>[cH:1]",
        substrate_filter="[c][CX4]",
        note="ring-monooxygenase attack on alkyl-substituted arenes",
    ),
    TransformationRule(
        "B02", "benzylic_hydroxylation", "microbial",
        "[c:1][CH3:2]>>[c:1][CH2:2]O", "[c:1][CH2:2][OX2H]>>[c:1][CH3:2]",
        note="side-chain oxidation of methyl-arenes",
    ),
    TransformationRule(
        "B03", "O_demethylation", "microbial",
        "[c:1][OX2][CH3]>>[c:1][OX2H]", None,
        note="aryl methyl ether cleavage; reverse needs the lost methyl -> retrieval",
    ),
    TransformationRule(
        "B04", "alcohol_to_carboxylic_acid", "microbial",
        "[CX4;H2:1][OX2H]>>[CX3:1](=O)[OX2H]", "[CX3:1](=O)[OX2H]>>[CX4;H2:1][OX2H]",
        note="two-step oxidation lumped as one observed edit (e.g. FTOH -> FTCA)",
    ),
    TransformationRule(
        "B05", "ether_side_chain_cleavage", "microbial",
        "[c:1][OX2][CH2][CH2][OX2H]>>[c:1][OX2H]", None,
        note="ethoxylate shortening of surfactants (NPnEO -> NP)",
    ),
    TransformationRule(
        "B06", "desulfonation", "microbial",
        "[c:1][SX4](=O)(=O)[OX2H]>>[cH:1]", "[cH:1]>>[c:1]S(=O)(=O)O",
        note="aromatic sulfonate removal, common for LAS / azo dye residues",
    ),
    TransformationRule(
        "B07", "aromatic_dehalogenation", "microbial",
        "[c:1][Cl]>>[cH:1]", "[cH:1]>>[c:1]Cl",
        substrate_filter="[c][OX2H]",
        note="reductive dehalogenation of chlorophenolics by anaerobic consortia",
    ),
    TransformationRule(
        "B08", "decarboxylation", "microbial",
        "[c:1][CX3](=O)[OX2H]>>[cH:1]", "[cH:1]>>[c:1]C(=O)O",
        note="",
    ),

    # ---------------- biotic: metabolic (phase I, in-organism) -------------
    TransformationRule(
        "M01", "N_dealkylation", "metabolic",
        "[NX3:1][CH2][CH3]>>[NX3:1]", None,
        note="loss of N-ethyl; reverse needs the lost alkyl -> retrieval",
    ),
    TransformationRule(
        "M02", "N_demethylation", "metabolic",
        "[NX3:1][CH3]>>[NX3:1]", None,
        note="",
    ),
    TransformationRule(
        "M03", "S_oxidation", "metabolic",
        "[#6:1][SX2:2][#6:3]>>[#6:1][SX3:2](=O)[#6:3]",
        "[#6:1][SX3:2](=O)[#6:3]>>[#6:1][SX2:2][#6:3]",
        note="sulfide -> sulfoxide",
    ),
    TransformationRule(
        "M04", "aromatic_hydroxylation_metabolic", "metabolic",
        "[cH:1]>>[c:1]O", "[c:1][OX2H]>>[cH:1]",
        substrate_filter="[c][NX3]",
        note="CYP attack on anilide / aniline xenobiotics",
    ),
    TransformationRule(
        "M05", "oxidative_deamination", "metabolic",
        "[c:1][NX3;H2]>>[c:1][OX2H]", "[c:1][OX2H]>>[c:1]N",
        note="",
    ),

    # ---------------- abiotic: photolytic ----------------------------------
    TransformationRule(
        "P01", "photo_dehalogenation", "photolytic",
        "[c:1][Cl]>>[cH:1]", "[cH:1]>>[c:1]Cl",
        substrate_filter=_CHROMOPHORE,
        note="aryl C-Cl homolysis under solar irradiation",
    ),
    TransformationRule(
        "P02", "photo_hydroxylation", "photolytic",
        "[c:1][Cl]>>[c:1][OX2H]", "[c:1][OX2H]>>[c:1]Cl",
        substrate_filter=_CHROMOPHORE,
        note="halide photo-substitution by water",
    ),
    TransformationRule(
        "P03", "photo_denitration", "photolytic",
        "[c:1][N+](=O)[O-]>>[c:1][OX2H]", "[c:1][OX2H]>>[c:1][N+](=O)[O-]",
        note="nitroaromatic photo-substitution",
    ),
    TransformationRule(
        "P04", "photo_ester_cleavage", "photolytic",
        "[c:1][OX2][PX4:2](=O)>>[c:1][OX2H]", None,
        substrate_filter="[c][OX2]P(=O)",
        note="aryl phosphate ester photolysis (TPHP -> phenol route)",
    ),
    TransformationRule(
        "P05", "photo_azo_cleavage", "photolytic",
        "[c:1][NX2]=[NX2][c:2]>>[c:1][NX3;H2].[c:2][NX3;H2]", None,
        note="azo bond photo-reduction; two products, reverse needs partner",
    ),

    # ---------------- abiotic: hydrolytic ----------------------------------
    TransformationRule(
        "H01", "ester_hydrolysis", "hydrolytic",
        "[CX3:1](=[OX1:2])[OX2][#6:3]>>[CX3:1](=[OX1:2])[OX2H].[#6:3][OX2H]", None,
        note="phthalate diester -> monoester; dominant plasticiser route",
    ),
    TransformationRule(
        "H02", "amide_hydrolysis", "hydrolytic",
        "[CX3:1](=[OX1:2])[NX3:3]>>[CX3:1](=[OX1:2])[OX2H].[NX3:3]", None,
        note="",
    ),
    TransformationRule(
        "H03", "phosphate_ester_hydrolysis", "hydrolytic",
        "[PX4:1](=[OX1:2])[OX2][#6:3]>>[PX4:1](=[OX1:2])[OX2H].[#6:3][OX2H]", None,
        substrate_filter="P(=O)(O[#6])(O[#6])O[#6]",
        note="organophosphate flame retardant -> diester",
    ),
    TransformationRule(
        "H04", "nitrile_hydrolysis", "hydrolytic",
        "[CX2:1]#[NX1]>>[CX3:1](=O)[OX2H]", "[CX3:1](=O)[OX2H]>>[CX2:1]#N",
        note="",
    ),
    TransformationRule(
        "H05", "epoxide_hydrolysis", "hydrolytic",
        "[C:1]1[OX2][C:2]1>>[C:1]([OX2H])[C:2][OX2H]", None,
        note="",
    ),

    # ---------------- abiotic: oxidative (chlorination / ozonation) --------
    TransformationRule(
        "O01", "ring_chlorination", "oxidative",
        "[cH:1]>>[c:1]Cl", "[c:1][Cl]>>[cH:1]",
        substrate_filter=_ELECTRON_RICH_ARENE,
        note="HOCl attack on electron-rich arenes during municipal chlorination",
    ),
    TransformationRule(
        "O02", "ozonation_ring_hydroxylation", "oxidative",
        "[cH:1]>>[c:1]O", "[c:1][OX2H]>>[cH:1]",
        substrate_filter=_ELECTRON_RICH_ARENE,
        note="ozone / OH radical attack on phenolics and anilines",
    ),
    TransformationRule(
        "O03", "ozonation_olefin_cleavage", "oxidative",
        "[#6:1]=[#6:2]>>[#6:1]=[OX1].[#6:2]=[OX1]", None,
        note="Criegee cleavage of C=C; two carbonyl products",
    ),
    TransformationRule(
        "O04", "ozonation_S_oxidation", "oxidative",
        "[#6:1][SX2:2][#6:3]>>[#6:1][SX3:2](=O)[#6:3]",
        "[#6:1][SX3:2](=O)[#6:3]>>[#6:1][SX2:2][#6:3]",
        note="same edit as M03, different mechanism tag (illustrates P1)",
    ),
    TransformationRule(
        "O05", "N_chlorination", "oxidative",
        "[c:1][NX3;H2:2]>>[c:1][NX3;H1:2]Cl", "[c:1][NX3;H1:2][Cl]>>[c:1][NX3;H2:2]",
        note="chloramine formation on aromatic amines",
    ),

    # ---------------- abiotic: reductive (Fe(0) / sulfide, anoxic) ---------
    TransformationRule(
        "R01", "nitro_reduction", "reductive",
        "[c:1][N+](=O)[O-]>>[c:1][NX3;H2]", "[c:1][NX3;H2]>>[c:1][N+](=O)[O-]",
        note="nitroaromatic -> aromatic amine, Fe(0) / sulfide mediated",
    ),
    TransformationRule(
        "R02", "azo_reduction", "reductive",
        "[c:1][NX2]=[NX2][c:2]>>[c:1][NX3;H2].[c:2][NX3;H2]", None,
        note="azo dye cleavage to aromatic amines; the classic textile signature",
    ),
    TransformationRule(
        "R03", "aliphatic_hydrodehalogenation", "reductive",
        "[CX4:1][Cl]>>[CX4;H1:1]", "[CX4;H1:1]>>[C:1]Cl",
        substrate_filter=_ALIPHATIC_POLYHALIDE,
        note="chlorinated solvent sequential dechlorination",
    ),
    TransformationRule(
        "R04", "vinylic_hydrodehalogenation", "reductive",
        "[CX3:1]([Cl])=[CX3:2]>>[CX3;H1:1]=[CX3:2]", "[CX3;H1:1]=[CX3:2]>>[C:1]([Cl])=[C:2]",
        note="PCE -> TCE -> DCE -> VC cascade",
    ),
]


# --------------------------------------------------------------------------- #
# compilation / validation
# --------------------------------------------------------------------------- #
def compile_library(rules: Optional[List[TransformationRule]] = None,
                    verbose: bool = False) -> List[TransformationRule]:
    """Compile SMIRKS / SMARTS and quarantine any rule that fails to compile."""
    rules = list(RAW_RULES if rules is None else rules)
    good, bad = [], []
    for r in rules:
        try:
            fwd = AllChem.ReactionFromSmarts(r.forward_smirks)
            if fwd is None:
                raise ValueError("forward SMIRKS did not parse")
            fwd.Initialize()
            rev = None
            if r.reverse_smirks:
                rev = AllChem.ReactionFromSmarts(r.reverse_smirks)
                if rev is None:
                    raise ValueError("reverse SMIRKS did not parse")
                rev.Initialize()
            filt = Chem.MolFromSmarts(r.substrate_filter) if r.substrate_filter else None
            if r.substrate_filter and filt is None:
                raise ValueError("substrate filter did not parse")
            r.fwd, r.rev, r.filt = fwd, rev, filt
            good.append(r)
        except Exception as exc:                                   # noqa: BLE001
            bad.append((r.rule_id, str(exc)))
    if bad and verbose:
        print(f"[rules] quarantined {len(bad)} rule(s): {bad}")
    return good


def rule_index(rules: List[TransformationRule]) -> Dict[str, TransformationRule]:
    return {r.rule_id: r for r in rules}


def edit_classes(rules: List[TransformationRule]) -> Dict[str, str]:
    """Map rule_id -> structural-edit class.

    Several rules in the library describe the SAME graph edit under different
    mechanisms (design principle P1) and are separated only by a filter on the
    PARENT - information the inverse model, which sees the product alone, does not
    have.  Aryl dehalogenation B07/P01 and ring hydroxylation B01/M04/O02 are
    examples.  Exact rule match therefore carries an intrinsic ceiling, while the
    EDIT class is what determines whether the correct parent gets generated, so the
    two are reported separately rather than conflated.
    """
    by_smirks: Dict[str, str] = {}
    out: Dict[str, str] = {}
    for r in sorted(rules, key=lambda x: x.rule_id):
        key = r.forward_smirks.replace(" ", "")
        if key not in by_smirks:
            by_smirks[key] = f"E{len(by_smirks) + 1:02d}"
        out[r.rule_id] = by_smirks[key]
    return out


def ambiguous_rule_groups(rules: List[TransformationRule]) -> Dict[str, List[str]]:
    """Edit class -> the rule ids that share it (groups of size > 1 are ambiguous)."""
    groups: Dict[str, List[str]] = {}
    for rid, eid in edit_classes(rules).items():
        groups.setdefault(eid, []).append(rid)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def library_summary(rules: List[TransformationRule]) -> str:
    from collections import Counter
    mech = Counter(r.mechanism for r in rules)
    branch = Counter(r.branch for r in rules)
    rev = sum(1 for r in rules if r.reverse_available)
    lines = [
        f"rules compiled        : {len(rules)}",
        f"  biotic / abiotic    : {branch['biotic']} / {branch['abiotic']}",
        f"  reverse-applicable  : {rev}  (remainder fall back to catalogue retrieval)",
        "  by mechanism        : " + ", ".join(f"{k}={v}" for k, v in sorted(mech.items())),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    lib = compile_library(verbose=True)
    print(library_summary(lib))
