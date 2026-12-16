# Tier 1 — confirmed environmental transformation data

Tier 1 of the proposal's data plan: the target domain. Every reaction here is an
experimentally confirmed substrate → product pair, as opposed to the rule-generated
pairs of Tier 3. The whole folder is open access.

Loaded by `src/envirotrace/tier1.py`; built into a corpus by
`scripts/10_build_tier1_corpus.py`.

## `biotic_eawag/` — microbial and wastewater transformation

| File | Rows used | Role |
|---|---|---|
| `EAWAGBBD_Transformations.csv` | 1,571 pairs | Eawag-BBD pathway steps, predecessor → successor with SMILES on both sides. The biotic branch's backbone. |
| `EawagTPandParents.xlsx` | 197 pairs + 227 compounds | Curated TP ↔ parent pairs, each row naming the transformation (demethylation, nitro reduction, amide hydrolysis…). The only source here that states a mechanism per reaction, so it carries disproportionate weight in mechanism labelling. Also contributes to the candidate universe with its `ParentOrTP` flag. |

## `abiotic_epa_cts/` — EPA Chemical Transformation Simulator libraries

| File | Rows used | Role |
|---|---|---|
| `epa_chet_reactions_with_smiles.csv` | 4,227 pairs | Six reaction libraries: *CTS Abiotic Hydrolysis* (264, the abiotic branch the proposal added as its scope correction), *EFSA MetaPath* (1,822, metabolic), *EPA PFAS* (184, fluorinated precursor degradation), *EPA Environmental Chemistry Methods* / *AMOS* / *Miscellaneous* (2,186, degradate relationships whose route is not recorded). |
| `epa_chet_chemicals_all.csv` | 3,498 compounds | Compound table behind those reactions; contributes the industrial bulk of the retrieval universe. |

## `literature_reftps/`

| File | Rows used | Role |
|---|---|---|
| `S74_REFTPS_Transformations.csv` | 98 pairs | NORMAN-SLE S74: literature transformation products with a DOI **per reaction** and an identification-confidence level. The highest-evidence pairs in the corpus — 6PPD-quinone, leucomalachite green demethylation, and similar. |

## `candidate_universe/`

| File | Rows used | Role |
|---|---|---|
| `S60_SWISSPEST19.xlsx` | 1,181 compounds | NORMAN-SLE S60: pesticide parents and metabolites, each flagged `Parent` or `Metabolite`. Not reactions — this is the universe Module III is allowed to *retrieve* from (P4, retrieve rather than generate), and its `Parent` flag is the supervised signal for "is this an endpoint or an intermediate". |

## Mechanism labels and their provenance

Only 536 of 6,322 pairs carry a per-reaction statement of mechanism (a scheme name
or a transformation name). The rest inherit the mechanism of the library they come
from, and three CHET libraries record no route at all.

Those are labelled `unspecified` and **masked out of the mechanism loss** — they
still train Heads A and B. Giving them a guessed tag would teach Head C the
library's default rather than the chemistry. `mechanism_evidence` on every row
records which case it is, so any number quoted from Head C can be restricted to
the reactions that actually carry evidence.

## Not used

`../unused_tier1/` holds the files that reached this folder but carry no reactions:
see the README there.
