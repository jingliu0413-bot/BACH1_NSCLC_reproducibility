#!/usr/bin/env bash
# Reproduce the analyses added in manuscript version 2 (v2.0). Run from analysis_v2/.
# Prerequisites: v1 pipeline outputs in ../out and raw data in ../data (see ../docs/WORKFLOW.md),
# gene-set resources in ../gs (see README.md), LUCA_H5AD pointing to the core LuCA h5ad.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p in res fig out
(cd extract && python stage_v1_tables.py && python source_gene_lists.py && python extract_atlas.py \
   && python shard_atlas_counts.py && python extract_epi.py && python luca_extract.py)
[ -f in/rev_gencode44_genes.csv ] || { echo "Run extract/gencode_gene_table.py gencode.v44.annotation.gtf.gz first"; exit 1; }
[ -f ../gs/msigdb751_H_C2CP_GOBP.parquet ] || python prepare_gene_sets.py
for s in n_atlas_harm k_batch o_cnv_harm a_bach1_landscape l_epimarkers c_scores d_assoc e_scorers f_maxrank \
         g_thin h_partial i_pathways j_downsample m_states p_keyest q_luca; do
  echo "== $s"; python $s.py
done
for s in fig1 fig2 fig3 fig4 fig5 fig6 figS3 figS4 figS5; do python $s.py; done
python tables.py
