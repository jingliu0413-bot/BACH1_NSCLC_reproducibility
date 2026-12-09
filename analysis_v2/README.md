# Additional analyses for manuscript version 2 (release v2.0)

This folder contains the analyses added in version 2 of the manuscript
*Patient-resolved single-cell analysis links a BACH1-associated transcriptional score to hypoxia-related epithelial states in non-small cell lung cancer*.
It builds on the v1.0 pipeline (`../scripts/`), whose outputs it reads, and adds:

| Analysis | Scripts | Main outputs (`res/`, copies in `../source_data/analysis_v2/`) |
|---|---|---|
| Uniform re-processing from raw UMI counts and HGNC symbol harmonization; integration diagnostics (iLISI) | `harm.py`, `n_atlas_harm.py`, `k_batch.py` | `T_gene_annotation_audit.csv`, `T_atlas_lisi.csv`, `T_atlas_annotation_concordance.csv`, `T_qc_by_dataset.csv` |
| CNV inference on harmonized counts | `o_cnv_harm.py` | `cnv_harmonized_calls.pkl` |
| BACH1 expression landscape, epithelial markers | `a_bach1_landscape.py`, `l_epimarkers.py` | `T_bach1_*.csv`, `T_epi_*.csv` |
| Gene-set scores (UCell, mean-z), patient- and cell-level associations | `c_scores.py`, `d_assoc.py` | `T_patient_level_bach1_expression_scores.csv`, `T_bach1_hypoxia_*.csv` |
| Scorer comparison (UCell, mean-z, scanpy, AUCell), UCell maxRank sensitivity | `e_scorers.py`, `f_maxrank.py` | `T_scorer_comparison_bach1_hypoxia.csv`, `T_ucell_maxrank_sensitivity.csv` |
| Depth thinning, equal-cell downsampling | `g_thin.py`, `j_downsample.py` | `T_depth_matched_thinning_scorers.csv`, `T_equal_cells_per_patient_downsampling_*.csv` |
| Partial correlations, Hallmark/MSigDB pathway ranking | `h_partial.py`, `i_pathways.py` | `T_bach1_expression_partial_within_patient.csv`, `T_hallmark_ranking_bach1.csv`, `T_msigdb_collections_ranking_bach1_patient_level.csv` |
| Epithelial-state context | `m_states.py` | `T_state_ucell_summary.csv`, `T_within_patient_detected_delta_ucell.csv` |
| Key estimates, original vs harmonized | `p_keyest.py` | `T_key_estimates_*.csv`, `T_holm_family_original.csv` |
| External replication in the core LuCA atlas | `extract/luca_extract.py`, `q_luca.py` | `luca_patient_scores.csv`, `luca_summary.json`, `T_luca_*.csv` |
| Figures 1-6 and Supplementary Figures 3-5 | `fig*.py`, `sty.py` | `fig/` |
| Supplementary Tables S1-S10 | `tables.py` | `out/Supplementary_Tables_S1-S10.xlsx` |

Figure 7 and Supplementary Figures 1-2 of the current manuscript are Figure 5 and Supplementary Figures 1-2 of the v1.0 submission (`../submission/`), produced by the v1.0 scripts. `lib.py` holds shared loaders and the vectorized UCell implementation.

## Inputs

All scripts run from this folder and read `in/`, `res/` and `../gs/`.

1. **v1.0 outputs.** Run the v1.0 workflow (`../docs/WORKFLOW.md`) so that `../out/` and `../data/` exist, then run the scripts in `extract/` (paths can be overridden with `BACH1_REPO`, `BACH1_STAGE`).
2. **GENCODE v44** gene coordinates: `python extract/gencode_gene_table.py gencode.v44.annotation.gtf.gz`.
3. **LuCA core atlas** (CZ CELLxGENE Discover dataset `46e0287b-9a33-4e83-99f3-8c044131bfdc`, h5ad): set `LUCA_H5AD` before `extract/luca_extract.py`.
4. **Gene sets** in `../gs/`: `h.all.v2024.1.Hs.symbols.gmt` (MSigDB Hallmark v2024.1), `msigdbr_7.5.1_sysdata.rda` (`R/sysdata.rda` of the msigdbr 7.5.1 source package; converted by `prepare_gene_sets.py`) and `hgnc.table.rda` (`data/hgnc.table.rda` of the HGNChelper R package).

`run_all.sh` runs the full sequence. Environment: `../environment/requirements-analysis-v2.txt` (Python 3.13).
Random seeds are fixed in each script. Raw data, intermediate matrices and the LuCA h5ad are not redistributed.
