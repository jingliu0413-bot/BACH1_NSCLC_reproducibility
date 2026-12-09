import pandas as pd, numpy as np, openpyxl, json, os
from openpyxl.styles import Font, Alignment, PatternFill
X='../submission/Supplementary_Table.xlsx'
old={s:pd.read_excel(X,s) for s in pd.ExcelFile(X).sheet_names}
a=pd.read_pickle('in/rev_atlas_obs.pkl'); m=pd.read_pickle('in/rev_mal_obs.pkl'); e=pd.read_pickle('res/epi_obs_annot.pkl')
# S1A per-sample
s1=a.groupby(['dataset','sample_id','patient','sample_origin'],observed=True).agg(cells_after_qc=('total_counts','size'),median_umis=('total_counts','median'),median_genes=('n_genes_by_counts','median'),median_pct_mt=('pct_counts_mt','median')).reset_index()
s1=s1.merge(e.groupby('sample_id',observed=True).size().rename('epithelial_cells').reset_index(),how='left').merge(m.groupby('sample_id',observed=True).size().rename('primary_malignant_cells').reset_index(),how='left').fillna({'epithelial_cells':0,'primary_malignant_cells':0})
s1['cell_ranger_version']=np.where(s1.dataset=='GSE131907','2.1.0 (author processed)','6.1.1 (author processed)')
lu_tab=[]
if os.path.exists('res/luca_patient_scores.csv'): lu_tab=[('S9D','LuCA patient-level scores','Patient-level mean scores of LuCA malignant cells (independent replication).',pd.read_csv('res/luca_patient_scores.csv'))]
if os.path.exists('res/T_luca_summary.csv'): lu_tab.append(('S9E','LuCA summary statistics','Replication statistics in the LuCA core atlas.',pd.read_csv('res/T_luca_summary.csv')))
if os.path.exists('res/T_luca_tumour_normal.csv'): lu_tab.append(('S5F','LuCA BACH1 tumour versus normal epithelium','BACH1 detection in LuCA malignant cells versus normal-lung epithelial cells.',pd.read_csv('res/T_luca_tumour_normal.csv')))
renamed=[]
import harm
mp=harm.approved_map(); g1=pd.read_csv('in/rev_gse131907_genes.csv').iloc[:,0].tolist(); f2=pd.read_csv('in/rev_gse274934_features.csv'); g2=f2[f2.type=='Gene Expression'].name.tolist()
s1set,s2set=set(g1),set(g2)
for g in sorted(s1set-s2set):
    ap=mp.get(g,g)
    if ap!=g and ap in s2set: renamed.append((g,ap))
ren=pd.DataFrame(renamed,columns=['GSE131907_symbol','approved_symbol_in_GSE274934'])
audit=pd.read_csv('res/T_gene_annotation_audit.csv',index_col=0).reset_index(); audit.columns=['item','value']
ko=pd.read_csv('res/T_key_estimates_original.csv',index_col=0).iloc[:,0]; kh=pd.read_csv('res/T_key_estimates_harmonized.csv',index_col=0).iloc[:,0]
keyest=pd.DataFrame({'estimate':ko.index,'original_feature_space':ko.values,'harmonized_feature_space':kh.values})
cc=pd.read_pickle('res/cnv_compare.pkl'); cct=pd.crosstab(cc[cc.dataset=='GSE274934'].orig_primary,cc[cc.dataset=='GSE274934'].new_primary).reset_index(); cct.columns=['original_primary_malignant','harmonized_not_malignant','harmonized_malignant']
dm=pd.DataFrame([{'reference':'GSE274934 T/NK only (dataset-matched)','original_primary_cells':8555,'retained':6844,'pct':80.0}])
T=[
 ('S1A','Samples and quality control','Per-sample cell numbers and quality-control summaries after uniform processing.',s1),
 ('S2A','Signature genes','Gene membership, weights and sources of BACH1 and phenotype signatures (unchanged from the original submission).',old['S1A_signature_genes']),
 ('S2B','Signature score summary','Number of requested and matched genes per signature.',old['S1B_score_summary']),
 ('S2C','Signature overlap summary','Overlap between BACH1 signatures and phenotype programmes.',old['S1C_overlap_summary']),
 ('S2D','Signature overlap genes','Genes shared between BACH1 signatures and phenotype programmes.',old['S1D_overlap_genes']),
 ('S3A','Reference gene audit','Gene features in the two Cell Ranger references and in the harmonized space.',audit),
 ('S3B','Renamed genes merged','GSE131907 legacy symbols mapped to HGNC-approved symbols present in GSE274934.',ren),
 ('S3C','Integration metrics','Median LISI for dataset, sample and cell type before and after Harmony (40,000 sampled cells).',pd.read_csv('res/T_atlas_lisi.csv')),
 ('S3D','Annotation concordance','Original versus harmonized broad cell-type annotation (cell counts).',pd.read_csv('res/T_atlas_annotation_concordance.csv')),
 ('S3E','CNV call concordance','GSE274934 malignant calls in the original and harmonized feature spaces, and with a dataset-matched reference.',pd.concat([cct,dm],axis=1)),
 ('S3F','Key estimates by feature space','Principal estimates recomputed in the original and harmonized feature spaces.',keyest),
 ('S3G','QC by dataset','Cell numbers and median QC metrics by dataset and tissue.',pd.read_csv('res/T_qc_by_dataset.csv')),
 ('S4A','Epithelial cluster summary','Size, patient composition, malignant fraction, CNV burden and BACH1 detection for the 26 epithelial Leiden clusters.',pd.read_csv('res/T_epi_cluster_summary.csv')),
 ('S4B','Cluster marker means','Mean log-normalised expression of lineage and malignancy markers per cluster.',pd.read_csv('res/T_epi_cluster_marker_mean.csv')),
 ('S4C','Cluster marker fractions','Fraction of cells expressing each marker per cluster.',pd.read_csv('res/T_epi_cluster_marker_frac.csv')),
 ('S4D','Annotation marker means','Marker expression in cells grouped by annotation (normal lung, non-malignant tumour, malignant states).',pd.read_csv('res/T_epi_annotation_marker_mean.csv')),
 ('S5A','BACH1 by cell type and tissue','BACH1 detection and expression by cell type in GSE131907 tumour and normal lung.',pd.read_csv('res/T_bach1_celltype_by_origin_GSE131907.csv')),
 ('S5B','BACH1 by category and dataset','BACH1 detection by cell category and dataset.',pd.read_csv('res/T_bach1_by_category_dataset.csv')),
 ('S5C','Paired tumour versus normal','Patient-level pseudobulk comparison of tumour versus paired normal lung for each cell type.',pd.read_csv('res/T_bach1_paired_tumour_normal_pseudobulk.csv')),
 ('S5D','Epithelial compartments per patient','BACH1 pseudobulk CPM and detection by epithelial compartment and patient.',pd.read_csv('res/T_bach1_epithelial_category_patient_pseudobulk.csv')),
 ('S5E','Depth-adjusted detection model','Logistic model of BACH1 detection in malignant versus normal-lung epithelium.',pd.read_csv('res/T_bach1_detection_logit_malignant_vs_normal.csv')),
 *[t for t in lu_tab if t[0].startswith('S5')],
 ('S6A','Within-patient score differences','Five-score Holm family (original analysis) and UCell differences between BACH1-detected and undetected cells.',pd.concat([pd.read_csv('res/T_holm_family_original.csv').assign(family='original five-score Holm family'),pd.read_csv('res/T_within_patient_detected_delta_ucell.csv').assign(family='additional: UCell and mean-z (nominal P)')],axis=0)),
 ('S6B','Patient versus cell level','DoRothEA BACH1–hypoxia association at patient and single-cell levels (UCell and mean-z).',pd.read_csv('res/T_bach1_hypoxia_patient_vs_cell_level.csv')),
 ('S6C','Within-patient correlations','Per-patient single-cell correlations.',pd.read_csv('res/T_bach1_hypoxia_within_patient_cell_level.csv')),
 ('S6D','Four scoring methods','Patient-level and within-patient correlations for mean-z, UCell, scanpy score_genes and AUCell.',pd.read_csv('res/T_scorer_comparison_bach1_hypoxia.csv')),
 ('S6E','Depth-matched counts','Associations after down-sampling each cell to 1,500 or 3,000 UMIs.',pd.read_csv('res/T_depth_matched_thinning_scorers.csv')),
 ('S6F','Equal cells per patient','Patient-level correlations after sampling equal cell numbers per patient (500 draws).',pd.read_csv('res/T_equal_cells_per_patient_downsampling_summary.csv')),
 ('S6G','UCell rank cap','Sensitivity of UCell results to maxRank.',pd.read_csv('res/T_ucell_maxrank_sensitivity.csv')),
 ('S6H','Matched null parameters','Matched random gene-set null parameters (original analysis).',old['S2A_null_parameters']),
 ('S6I','Matched null summary','Observed correlations, null distributions and empirical P values.',old['S2B_null_summary']),
 ('S6J','Matched null input genes','Input gene counts for the matched nulls.',old['S2C_input_gene_counts']),
 ('S6K','BACH1 transcript as predictor','Patient-level and within-patient associations with BACH1 transcript level.',pd.read_csv('res/T_bach1_expression_xaxis.csv')),
 ('S6L','Depth-adjusted partial correlations','Within-patient partial correlations of BACH1 transcript with hypoxia and BACH1 target scores.',pd.read_csv('res/T_bach1_expression_partial_within_patient.csv')),
 ('S7A','Hallmark ranking','All 50 Hallmark programmes ranked by patient- and cell-level association with the DoRothEA BACH1 score.',pd.read_csv('res/T_hallmark_ranking_bach1.csv')),
 ('S7B','MSigDB collection ranking','Patient-level association of the DoRothEA BACH1 score with all gene sets in seven MSigDB collections.',pd.read_csv('res/T_msigdb_collections_ranking_bach1_patient_level.csv')),
 ('S8A','State summary (mean-z)','Programme scores by epithelial state with mean-z scoring (original analysis).',old['S4E_state_summary']),
 ('S8B','State summary (UCell)','Programme scores by epithelial state with UCell scoring.',pd.read_csv('res/T_state_ucell_summary.csv')),
 ('S8C','Attenuation analysis','Patient-level correlations before and after residualization.',old['S4F_attenuation']),
 ('S8D','Within-state correlations','Exact permutation within-state correlations.',old['S4G_within_state']),
 ('S8E','State malignancy audit','Malignancy evidence and patient composition by state.',old['S4I_state_malignancy_audit']),
 ('S8F','Immediate-early sensitivity by state','Programme scores after removing immediate-early genes.',old['S4J_IE_sensitivity_state']),
 ('S8G','Immediate-early gene handling','Genes scored and removed in the immediate-early sensitivity analysis.',old['S4K_IE_sensitivity_genes']),
 ('S8H','Immediate-early overlap','Overlap between state marker sets and canonical immediate-early genes.',old['S4L_IE_overlap']),
 ('S8I','CLR composition sensitivity','Residualization with centred log-ratio-transformed state proportions.',old['S4M_CLR_composition_sens']),
 ('S9A','Pan-TF benchmark','All 267 evaluable DoRothEA regulons ranked by patient-level correlation with hypoxia.',old['S5A_TF_all_benchmark']),
 ('S9B','Selected TFs','Selected comparator regulons.',old['S5B_TF_selected']),
 ('S9C','Cohort-stratified analysis','Patient-level correlations by scRNA-seq cohort.',old['S5C_scRNA_split']),
 *[t for t in lu_tab if t[0].startswith('S9')],
 ('S10A','pySCENIC runs','BACH1 targets per pySCENIC seed.',old['S4A_pyscenic_runs']),
 ('S10B','pySCENIC Jaccard','Pairwise Jaccard indices between seeds.',old['S4B_pyscenic_jaccard']),
 ('S10C','Recurrent targets','BACH1 targets recovered across seeds.',old['S4C_recurrent_targets']),
 ('S10D','Candidate matrix','Candidate prioritisation matrix for the 14 four-seed candidates.',old['S4H_candidate_matrix']),
 ('S10E','scATAC summary','scATAC-seq analysis parameters and summaries.',old['S3A_atac_summary']),
 ('S10F','scATAC target support','Motif-overlapping accessible peak support per candidate.',old['S3B_target_support']),
 ('S10G','Motif score thresholds','Candidate support across UCSC motif-score thresholds.',old['S3C_score_thresholds']),
 ('S10H','Unmapped candidates','Candidates without GENCODE coordinates.',old['S3D_missing_targets']),
 ('S10I','Resources and software','Resources, versions and access dates.',old['S4D_resources']),
]
groups={'S1':'Datasets and samples','S2':'Gene signatures','S3':'Uniform processing, harmonization and integration','S4':'Epithelial clusters','S5':'BACH1 expression','S6':'BACH1 score–hypoxia association and robustness','S7':'Pathway specificity','S8':'Epithelial-state context','S9':'Pan-TF benchmark and external replication','S10':'Regulatory candidates, chromatin context and resources'}
wb=openpyxl.Workbook(); ws=wb.active; ws.title='Contents'
ws['A1']='Supplementary Tables S1–S10'; ws['A1'].font=Font(bold=True,size=13)
ws['A2']='Each sheet starts with its title and a one-line description. Sheets are grouped into ten tables (S1–S10) that are cited in the main text; letters denote sub-tables.'
r=4; ws.cell(r,1,'Sheet').font=Font(bold=True); ws.cell(r,2,'Table').font=Font(bold=True); ws.cell(r,3,'Title').font=Font(bold=True); ws.cell(r,4,'Description').font=Font(bold=True)
lastg=None
for code,title,desc,df in T:
    g=code[:3] if code[:3]=='S10' else code[:2]
    if g!=lastg:
        r+=1; ws.cell(r,1,f'Table {g}. {groups[g]}').font=Font(bold=True,color='1F3864'); lastg=g
    r+=1; ws.cell(r,1,code); ws.cell(r,2,f'Table {g}'); ws.cell(r,3,title); ws.cell(r,4,desc)
    sh=wb.create_sheet(code+'_'+''.join(ch for ch in title if ch.isalnum() or ch==' ').replace(' ','_')[:24])
    sh['A1']=f'Table {code}. {title}'; sh['A1'].font=Font(bold=True,size=12); sh['A2']=desc
    df=df.copy(); df.columns=[str(c) for c in df.columns]
    for j,c in enumerate(df.columns): sh.cell(4,j+1,c).font=Font(bold=True)
    for i,row in enumerate(df.itertuples(index=False)):
        for j,v in enumerate(row):
            if isinstance(v,(np.floating,float)) and np.isnan(v): v=None
            elif isinstance(v,np.generic): v=v.item()
            sh.cell(5+i,j+1,v)
ws.column_dimensions['A'].width=12; ws.column_dimensions['B'].width=10; ws.column_dimensions['C'].width=40; ws.column_dimensions['D'].width=110
os.makedirs('out',exist_ok=True); wb.save('out/Supplementary_Tables_S1-S10.xlsx'); print(len(T),'sheets')
