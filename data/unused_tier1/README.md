# Not used by the proof of concept

These files arrived with the Tier 1 download but contribute no confirmed
transformation reactions, so they are kept out of `data/Tier1/` to stop the
loaders picking them up. They are retained rather than deleted because two of
them document where the Tier 1 data came from.

| File | What it is | Why it is not used |
|---|---|---|
| `epa_chet_reactions_all.csv` | The same 13,964 CHET reaction rows as `epa_chet_reactions_with_smiles.csv`, but **without** resolved SMILES — only DTXSIDs and names. | Strictly superseded. Structures are what the pipeline needs; the `_with_smiles` version is the same table with them already resolved. Using both would double-count every reaction. |
| `epa_chet_failed_dtxsids.csv` | 105 DTXSIDs whose structure lookup failed when that resolution was done. | Provenance for the gap between the two files above. No structures, so nothing can be mined from it. Worth keeping as the audit trail for why 105 CHET reactions are absent. |
| `PubChem_literature_EAWAG-BBD.csv` | 10 rows of **bibliography** — titles, abstracts, DOIs of papers that cite Eawag-BBD. | Contains no SMILES and no substrate/product pairs. It is literature *about* the data, not data. The per-reaction citations the pipeline actually uses come from the `Reference_Description` column of `EAWAGBBD_Transformations.csv` and the `Evidence_DOI` column of `S74_REFTPS_Transformations.csv`. |
