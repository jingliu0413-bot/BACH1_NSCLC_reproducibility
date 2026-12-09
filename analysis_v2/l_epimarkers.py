import lib, pandas as pd, numpy as np
C,obs,var=lib.load_epi(); X=lib.lognorm(C); G={g:i for i,g in enumerate(var.index.astype(str))}
e=pd.read_pickle('res/epi_obs_bach1.pkl'); m=pd.read_pickle('in/rev_mal_obs.pkl')
genes=['EPCAM','KRT8','KRT18','KRT19','CDH1','SFTPC','SFTPB','NAPSA','LAMP3','AGER','CAV1','SCGB1A1','SCGB3A2','FOXJ1','CAPS','KRT5','TP63','KRT17','CEACAM5','CEACAM6','MDK','S100P','KRT6A','MKI67','TOP2A','PTPRC','COL1A1','BACH1']
genes=[g for g in genes if g in G]
E=pd.DataFrame(X[:,[G[g] for g in genes]].toarray(),columns=genes,index=obs.index)
E.to_pickle('res/epi_marker_expr.pkl')
cl=e.epi_leiden_r0_6.astype(str)
mean=E.groupby(cl.values).mean(); frac=(E>0).groupby(cl.values).mean()
mean.to_csv('res/T_epi_cluster_marker_mean.csv'); frac.to_csv('res/T_epi_cluster_marker_frac.csv')
# cluster summary
e['primary']=e.index.isin(m.index)
burden='cnv_burden_adjacent_ref'
g=e.groupby(cl.values)
S=pd.DataFrame({'n_cells':g.size(),'n_patients':g.patient.nunique(),'largest_patient_fraction':g.patient.agg(lambda x:x.value_counts(normalize=True).iloc[0]),
 'pct_normal_lung':g.sample_origin.agg(lambda x:(x=='nLung').mean()*100),'pct_GSE274934':g.dataset.agg(lambda x:(x=='GSE274934').mean()*100),
 'pct_primary_malignant':g.primary.mean()*100,'median_cnv_burden_epithelial_ref':g[burden].median(),'dominant_auto_label':g.epi_subtype_auto.agg(lambda x:x.value_counts().index[0]),
 'pct_BACH1_detected':g.BACH1.apply(lambda x:(x>0).mean()*100)})
S.index.name='cluster'; S=S.loc[sorted(S.index,key=int)]; S.to_csv('res/T_epi_cluster_summary.csv'); print(S.round(2).to_string())
# annotation-based groups
ann=pd.Series('Other non-malignant',index=e.index)
sub=e.gse131907_author_Cell_subtype.astype(str)
lab=e.epi_subtype_auto.astype(str)
for k,v in {'AT2':'AT2','AT1':'AT1','Club':'Club/secretory','Ciliated':'Ciliated'}.items(): ann[(sub==k)]=v
for k,v in {'AT2_like':'AT2','AT1_like':'AT1','Club_secretory':'Club/secretory','Ciliated':'Ciliated','Basal_squamous':'Basal'}.items(): ann[(~e.primary)&(sub.isin(['nan','None']))&(lab==k)]=v
ann[e.primary]='Malignant'
e['annot_group']=ann; e['annot_split']=np.where(e.primary,'Malignant ('+m.reindex(e.index).epi_marker_only_broad_class.astype(str).replace({'GSE131907_tS_Epithelial_core':'Epithelial_core','GSE131907_tS_AT2_like':'AT2_like','AT1_like':'Other','Club_secretory':'Other','EMT_stromal_like':'Other'})+')', 'Non-malignant '+ann+(' ['+e.sample_origin.astype(str)+']'))
print(e.annot_split.value_counts())
e.to_pickle('res/epi_obs_annot.pkl')
mean2=E.groupby(e.annot_split.values).mean(); frac2=(E>0).groupby(e.annot_split.values).mean()
mean2.to_csv('res/T_epi_annotation_marker_mean.csv'); frac2.to_csv('res/T_epi_annotation_marker_frac.csv')
