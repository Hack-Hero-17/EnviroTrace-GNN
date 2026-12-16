# ENVIROTRACE-GNN — proof of concept (Modules I & II)

Retro-transformation inference for industrial waste source attribution: given
transformation products detected in an environmental sample, infer the industrial
parent compounds they most plausibly came from.

This repository implements the first two modules of the proposal as working,
runnable code, plus minimal versions of Modules III and IV so that the output is
demonstrable end to end.

| Proposal module | Status here | Where |
|---|---|---|
| I — Transformation rule mining | implemented | `src/envirotrace/module1_mining.py`, `rules.py` |
| II — Inverse inference GNN (3 heads) | implemented, trained | `src/envirotrace/model.py`, `train.py` |
| III — Candidate generation + frozen forward verification | minimal, working | `src/envirotrace/infer.py` |
| IV — Profile attribution (set cover + residual) | minimal, working | `src/envirotrace/infer.py` |
| Spectrum → structure elucidation (DiffMS stage) | **not implemented** — the pipeline starts from a structure | — |

## Install

```powershell
winget install --id Python.Python.3.11 -e      # then restart the terminal
cd d:\FYP
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or /cpu
pip install -r requirements.txt
```

## Run

```powershell
.\scripts\run_all.ps1          # or the four steps individually:

python scripts/01_mine_rules.py                       # Module I
python scripts/02_build_dataset.py                    # corpus + scaffold split
python scripts/03_train_gnn.py --epochs 60            # Module II
python scripts/04_demo_attribution.py --scenario textile_district
python scripts/04_demo_attribution.py --product "Oc1ccc(Cl)cc1Cl"
```

Everything runs on CPU in a few minutes; the GNN is ~0.4 M parameters.

## Dashboard for the project guide

```powershell
python presentation/build_dashboard.py     # then open presentation/index.html
```

A single self-contained page: abstract, the five-stage pipeline with per-stage
implementation status, three worked examples rendered as real chemical structures
with the predicted transformation site highlighted, the measured performance table
(strict and ambiguity-tolerant), the comparison against enviPath / BioTransformer /
CTS / GLORYx / DiffMS / LocalRetro / RetroDFM-R, and a prioritised list of
improvements. Every number and structure is read from `artifacts/` and drawn by the
live pipeline, so rerunning the four scripts refreshes the page. `presentation/`
copies the figures in, so the folder can be sent on its own.

## What each step shows

**`01_mine_rules.py` — Module I.** Reads 45 confirmed substrate/product pairs
(`data/raw/seed_reactions.csv`, biotic and abiotic), establishes atom
correspondence by maximum common substructure, marks the atoms whose local
structure changed, extracts a template around that site, writes it in **reverse**
(product → parent), and then **validates each mined rule by re-applying it to its
own product**. Rules that fail to recover the known substrate are quarantined with
a reason, never silently dropped. It then cross-checks the hand-written unified
library in `rules.py` against the same pairs and prints an honest coverage figure
per mechanism, including the pairs no rule reproduces.

**`02_build_dataset.py` — the corpus.** Applies the 31-rule forward library to a
104-compound industrial catalogue (`data/raw/industrial_catalogue.csv`: chlorinated
solvents, chlorophenolics, phthalate plasticisers, bisphenols, alkylphenol and
anionic surfactants, benzotriazoles, organophosphate and brominated flame
retardants, PFAS, azo dyes, aromatic amines, nitroaromatics, BTEX, and
wastewater-relevant pharmaceuticals). Every generated reaction yields

* the product graph → model input,
* the **exact atom indices that changed** → Head A target,
* the rule → Head B target, its mechanism tag → Head C target,
* the parent → ground truth for Modules III/IV.

Atom-level labels come from RDKit's own reaction bookkeeping, not from a learned
atom mapper, so the corpus carries none of the mapping noise that corrupts mined
template libraries. The script prints the label amplification of the atom-level
formulation over molecule-level classification (design principle P3) and the
**degeneracy index** — how many distinct parents produce the same product — which
is the measurement that motivates Module IV. Partitioning is **scaffold-based** on
the product (Bemis–Murcko), and the script prints the train/test scaffold overlap
so leakage is visible rather than assumed away.

**`03_train_gnn.py` — Module II.** A 3-layer edge-conditioned message-passing
network with a GRU update and three heads:

* **Head A** atom-level transformation-site localisation (binary per atom, positive-weighted);
* **Head B** which structural edit applied — conditioned on Head A *architecturally*: the
  graph vector fed to it includes a site-attention pooled component whose weights are
  Head A's own probabilities;
* **Head C** mechanism (microbial / metabolic / photolytic / hydrolytic / oxidative / reductive).

Reported on the scaffold-disjoint test set: site top-1 and F1, site ROC-AUC,
rule top-1/top-3, mechanism accuracy, joint site+rule accuracy, a per-mechanism
breakdown, a `rule_generated` vs confirmed-`literature` split, and the most
frequent rule confusions. Three non-model baselines are measured for comparison
(majority class, functional-group lookup table, 1-NN Morgan-fingerprint
similarity) — the proposal's point that simple baselines must be measured *before*
the model is trusted.

**`04_demo_attribution.py` — Modules III/IV demo.** Picks a discharge scenario,
lets the frozen forward engine deposit the products an analyst would detect, hides
the parents, and runs the pipeline on the products alone: GNN prediction → reverse
rule application (generation) ∪ catalogue retrieval by mass window → **frozen
rule-based forward verification** (a candidate passes only if the observed product
reappears among its predicted products) → scoring by model confidence,
verification, catalogue membership and a sector discharge prior → greedy weighted
set cover across the co-detected profile. It prints the recovered parents,
precision/recall against the hidden truth, the **unexplained residual**, and the
degeneracy index per product. It also writes a molecule image with the predicted
transformation site highlighted (aqua = hit, orange = false positive, grey =
missed).

## Design principles, as implemented

* **P1 mechanism independence** — one rule library, mechanism as a tag. The same
  structural edit appears under different mechanisms (`M03`/`O04` sulfoxidation;
  `B07`/`P01` aryl dehalogenation), separated by a chemically-motivated
  `substrate_filter` on the parent. That is what makes Head C learnable rather than
  noise.
* **P2 frozen rule-based verifier** — `ForwardEngine` is deterministic, untrained,
  and caches to `data/processed/forward_cache.json`.
* **P3 localise before classifying** — atom-level Head A, and Head B reads a
  site-attention pooled vector.
* **P4 retrieve rather than generate** — rules whose reverse needs an unobservable
  leaving group (`reverse_smirks=None`) fall back to catalogue retrieval, so the
  attributed compound is always a real, procurable industrial chemical.
* **P5 report ambiguity** — Module IV terminates when nothing further is explained
  and prints the residual; degeneracy is reported as a result in its own right.

## Honest limitations of this proof of concept

1. **The spectrum→structure stage is absent.** Inference starts from a structure,
   not from an MS/MS spectrum. Top-k candidate propagation and marginalisation are
   not implemented.
2. **Most of the corpus is rule-generated, not confirmed environmental data.** It
   is the synthetic tier of the proposal's data plan. The consequence is circular
   for the rule label: the forward engine that generated a reaction is the same one
   that verifies it, so Module III verification rates here are an upper bound.
   Numbers on the `literature` subset and the Module I library-coverage figure are
   the non-circular ones to quote.
3. **No enviPath / BioTransformer / CTS integration yet.** The 31-rule library is
   hand-written in the spirit of those resources, not mined from them. Module I is
   the machinery that will ingest them.
4. **The discharge prior is a stand-in**, not EPA TRI or ECHA REACH data.
5. The literature pairs are drawn from well-established transformation chemistry
   but carry no per-reaction citation yet — add DOIs to
   `data/raw/seed_reactions.csv` before any of it goes in the report.

## Layout

```
data/raw/                 seed_reactions.csv, industrial_catalogue.csv
data/processed/           corpus.csv, train/valid/test.jsonl, mined_rules.csv, stats
src/envirotrace/
  rules.py                unified biotic/abiotic reversible rule library
  chem.py                 canonicalisation, site tracking, scaffolds
  module1_mining.py       Module I: MCS mapping, site detection, template extraction, validation
  dataset.py              corpus construction + scaffold split
  featurize.py            atom/bond features, graph batching (no torch-geometric)
  model.py                Module II: MPNN + three heads
  train.py                training loop, metrics, baselines
  infer.py                Modules III/IV: verification, candidates, set cover
  plots.py                figures
scripts/                  01..04 + run_all.ps1
artifacts/                module2_gnn.pt, reports/*.json, figures/*.png
```
