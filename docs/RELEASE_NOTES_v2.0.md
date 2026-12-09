# Release notes: v2.0-hypoxia-states (manuscript version 2)

Branch `manuscript-v2-hypoxia-states` extends `manuscript-v1-hypoxia-states` (tag `v1.0-hypoxia-states`) with the analyses added in version 2 of the manuscript. All v1.0 code and source tables are unchanged.

## Added
- `analysis_v2/`: extraction scripts, analysis scripts, figure scripts and the supplementary-table builder for manuscript version 2 (see `analysis_v2/README.md`).
  - Uniform re-processing of GSE131907 and GSE274934 from raw UMI counts with HGNC symbol harmonization; integration diagnostics (iLISI) and annotation concordance.
  - UCell, mean-z, scanpy and AUCell scoring; UCell maxRank sensitivity; depth-matched thinning; equal-cell downsampling.
  - Hallmark and MSigDB (7.5.1) pathway ranking; partial and within-patient analyses; epithelial-state context.
  - External replication in the core single-cell lung cancer atlas (LuCA; CELLxGENE dataset 46e0287b-9a33-4e83-99f3-8c044131bfdc; 80 patients after excluding Kim_Lee_2020 and Smart-seq2 data).
- `source_data/analysis_v2/`: result tables underlying the current figures and Supplementary Tables S1-S10.
- `environment/requirements-analysis-v2.txt`: Python 3.13 environment for `analysis_v2/`.

## Notes
- The tumour-versus-normal difference in BACH1 detection observed in GSE131907 was not reproduced in LuCA (13 of 20 patients; `T_luca_tumour_normal.csv`); the manuscript reports this.
- UCell scores use activating DoRothEA targets only, because NQO1 is the single repressed target and dominated a signed rank score.
