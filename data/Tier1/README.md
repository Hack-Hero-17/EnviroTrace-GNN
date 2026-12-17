# Tier 1 — confirmed environmental transformation data

Tier 1 of the proposal's data plan: the target domain. Every reaction here is an
experimentally confirmed substrate → product pair, as opposed to the rule-generated
pairs of Tier 3. The whole folder is open access.

Loaded by `src/envirotrace/tier1.py`; built into a corpus by
`scripts/10_build_tier1_corpus.py`.

## `biotic_eawag/` — microbial and wastewater transformation

The three `*_full.json` files are the **original enviPath package exports**,
obtained under academic access. They are **not committed** (106 MB; see
`.gitignore`) — the corpus built from them is, in `data/processed_tier1/`, so every
reported result is reproducible without them. To rebuild from source, re-export the
packages from envipath.org into this folder and run
`scripts/10_build_tier1_corpus.py`. They supersede the flat CSV: each carries its
reactions as mapped reaction SMIRKS, its pathways with node depth, its compound
structures, and — for Eawag-BBD — enviPath's own curated rule library.

| File | What is used | Role |
|---|---|---|
| `eawag_bbd_full.json` | 1,382 pairs · 290 rules · 248 pathway roots | Eawag-BBD. 1,480 reactions, all reviewed; 91 multistep records are excluded because they compress a whole sub-pathway into one row. Its **rule library** is the only curated rule set in Tier 1 and is exported to `data/processed_tier1/envipath_rules.csv` for Module III. |
| `eawag_soil_full.json` | 1,755 pairs · 461 pathway roots | Eawag-SOIL. The largest package, 2,445 reactions, 604 of them multistep and excluded. Pesticide degradation in soil. |
| `eawag_sludge_full.json` | 485 pairs · 184 pathway roots | Eawag-SLUDGE. Activated-sludge transformation — the closest match to municipal treatment. |
| `EAWAGBBD_Transformations.csv` | 701 pairs | The flat transformation export. Mostly duplicated by `eawag_bbd_full.json`; where an edge appears in both, the package version wins because it carries its reaction and citation. Retained for the edges the package does not expose. |
| `EawagTPandParents.xlsx` | 193 pairs + 210 compounds | Curated TP ↔ parent pairs, each row naming the transformation. The only source stating a mechanism per reaction, so it carries disproportionate weight in mechanism labelling. |

**Pathway node depth** is the supervised signal the terminal classifier needs: a
node at depth 0 is the compound that was applied or discharged, deeper nodes are
intermediates. 846 root compounds enter the candidate universe flagged as
endpoints. Catalogue membership alone cannot make that call, because many
intermediates are themselves commercial chemicals.

**Reaction filtering.** A reaction often carries co-substrates and small leaving
fragments (carbon dioxide, formate, acetate). A product is kept only if it retains
at least 30% of the substrate's heavy atoms, and each product is paired with the
educt most similar to it — so `catechol + NADH >> product + NAD+` is not handed to
the cofactor.

## `abiotic_epa_cts/` — EPA Chemical Transformation Simulator libraries

| File | Rows used | Role |
|---|---|---|
| `epa_chet_reactions_with_smiles.csv` | 4,120 pairs | Six reaction libraries: *CTS Abiotic Hydrolysis* (264, the abiotic branch the proposal added as its scope correction), *EFSA MetaPath* (1,679, metabolic), *EPA PFAS* (184, fluorinated precursor degradation), *EPA Environmental Chemistry Methods* / *AMOS* / *Miscellaneous* (1,993, degradate relationships whose route is not recorded). |
| `epa_chet_chemicals_all.csv` | 2,922 compounds | Compound table behind those reactions; contributes the industrial bulk of the retrieval universe. |

## `literature_reftps/`

| File | Rows used | Role |
|---|---|---|
| `S74_REFTPS_Transformations.csv` | 98 pairs | NORMAN-SLE S74: literature transformation products with a DOI **per reaction** and an identification-confidence level. The highest-evidence pairs in the corpus — 6PPD-quinone, leucomalachite green demethylation, and similar. |

## `candidate_universe/`

| File | Rows used | Role |
|---|---|---|
| `S60_SWISSPEST19.xlsx` | 332 compounds | NORMAN-SLE S60: pesticide parents and metabolites, each flagged `Parent` or `Metabolite`. Not reactions — this is the universe Module III is allowed to *retrieve* from (P4, retrieve rather than generate), and its `Parent` flag is the supervised signal for "is this an endpoint or an intermediate". |

## Mechanism labels and their provenance

Only 536 of 8,583 pairs carry a per-reaction statement of mechanism (a scheme name
or a transformation name). The rest inherit the mechanism of the library they come
from, and three CHET libraries record no route at all.

Those 2,020 pairs are labelled `unspecified` and **masked out of the mechanism loss** — they
still train Heads A and B. Giving them a guessed tag would teach Head C the
library's default rather than the chemistry. `mechanism_evidence` on every row
records which case it is, so any number quoted from Head C can be restricted to
the reactions that actually carry evidence.

## Not used

`../unused_tier1/` holds the files that reached this folder but carry no reactions:
see the README there.
