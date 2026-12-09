"""Build gene-set resources used by the additional analyses (run once, from analysis_v2/).
Inputs (download from original providers into ../gs/):
  msigdbr_7.5.1_sysdata.rda  - R/sysdata.rda from the msigdbr 7.5.1 CRAN source package (MSigDB 7.5.1)
  h.all.v2024.1.Hs.symbols.gmt - MSigDB Hallmark v2024.1 (gsea-msigdb.org)
  hgnc.table.rda             - data/hgnc.table.rda from the HGNChelper R package
Output: ../gs/msigdb751_H_C2CP_GOBP.parquet (Hallmark, C2 canonical pathways, GO:BP; human symbols)
"""
import pandas as pd, pyreadr
r=pyreadr.read_r('../gs/msigdbr_7.5.1_sysdata.rda')
gs=r['msigdbr_genesets']; gg=r['msigdbr_geneset_genes']; ge=r['msigdbr_genes']
keep=(gs.gs_cat=='H')|((gs.gs_cat=='C2')&gs.gs_subcat.astype(str).str.startswith('CP:'))|((gs.gs_cat=='C5')&(gs.gs_subcat=='GO:BP'))
d=gs[keep][['gs_id','gs_name','gs_cat','gs_subcat']].merge(gg,on='gs_id').merge(ge[['gene_id','human_gene_symbol']],on='gene_id')
d=d[['gs_name','gs_cat','gs_subcat','human_gene_symbol']].dropna().drop_duplicates()
d.to_parquet('../gs/msigdb751_H_C2CP_GOBP.parquet'); print(d.shape, d.gs_name.nunique())
