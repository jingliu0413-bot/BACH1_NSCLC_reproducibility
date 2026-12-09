import pandas as pd, numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
a=pd.read_pickle('in/rev_atlas_obs.pkl'); X=pd.read_pickle('in/rev_atlas_panel_X.pkl'); Cn=pd.read_pickle('in/rev_atlas_panel_counts.pkl')
m=pd.read_pickle('in/rev_mal_obs.pkl'); e=pd.read_pickle('in/rev_epi_obs.pkl')
a['BACH1']=X['BACH1'].values; a['BACH1_counts']=Cn['BACH1'].values
# epithelial category
a['epi_cat']=a.major_celltype_auto.astype(str)
isep=a.major_celltype_auto=='Epithelial'
a.loc[isep&(a.sample_origin=='nLung'),'epi_cat']='Epithelial (normal lung)'
a.loc[isep&(a.sample_origin=='tLung'),'epi_cat']='Epithelial (tumour, non-malignant)'
a.loc[a.index.isin(m.index),'epi_cat']='Malignant epithelial'
a.to_pickle('res/atlas_obs_bach1.pkl')
# 1) by cell type x origin (GSE131907 only for tumour-normal; plus all-tumour)
def summ(df,keys):
    g=df.groupby(keys,observed=True)
    return pd.DataFrame({'n_cells':g.size(),'n_patients':g.patient.nunique(),'pct_detected':g.BACH1.apply(lambda x:(x>0).mean()*100),
        'mean_lognorm':g.BACH1.mean(),'mean_lognorm_detected':g.BACH1.apply(lambda x:x[x>0].mean()),
        'pseudobulk_cpm':g.apply(lambda d:d.BACH1_counts.sum()/d.total_counts.sum()*1e6)}).reset_index()
g7=a[a.dataset=='GSE131907']
t1=summ(g7,['major_celltype_auto','sample_origin']); t1['cohort']='GSE131907 (tLung vs nLung)'
t1b=summ(a,['epi_cat','dataset']); 
t1.to_csv('res/T_bach1_celltype_by_origin_GSE131907.csv',index=False); t1b.to_csv('res/T_bach1_by_category_dataset.csv',index=False)
# 2) paired patient pseudobulk tests per cell type (10 paired patients)
pairs=g7.groupby('patient',observed=True).sample_origin.nunique(); pp=pairs[pairs==2].index
rows=[]
for ct in sorted(g7.major_celltype_auto.unique()):
    d=g7[(g7.major_celltype_auto==ct)&g7.patient.isin(pp)]
    pb=d.groupby(['patient','sample_origin'],observed=True).apply(lambda x:pd.Series({'cpm':x.BACH1_counts.sum()/x.total_counts.sum()*1e6,'pct':(x.BACH1>0).mean()*100,'n':len(x)})).reset_index()
    pb=pb[pb.n>=10]
    w=pb.pivot(index='patient',columns='sample_origin',values=['cpm','pct']).dropna()
    if len(w)<4: continue
    for met in ['cpm','pct']:
        dlt=w[(met,'tLung')]-w[(met,'nLung')]
        p=wilcoxon(w[(met,'tLung')],w[(met,'nLung')]).pvalue
        rows.append(dict(cell_type=ct,metric=met,n_pairs=len(w),median_tumour=w[(met,'tLung')].median(),median_normal=w[(met,'nLung')].median(),median_paired_diff=dlt.median(),n_tumour_higher=int((dlt>0).sum()),wilcoxon_p=p))
t2=pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests
for met in ['cpm','pct']:
    k=t2.metric==met; t2.loc[k,'bh_fdr']=multipletests(t2.loc[k,'wilcoxon_p'],method='fdr_bh')[1]
t2.to_csv('res/T_bach1_paired_tumour_normal_pseudobulk.csv',index=False); print(t2.round(4).to_string())
# 3) epithelial categories: malignant vs normal epithelium, patient-level
d=a[isep].copy()
pb=d.groupby(['patient','epi_cat','dataset'],observed=True).apply(lambda x:pd.Series({'cpm':x.BACH1_counts.sum()/x.total_counts.sum()*1e6,'pct':(x.BACH1>0).mean()*100,'n':len(x),'median_umis':x.total_counts.median()})).reset_index()
pb=pb[pb.n>=10]; pb.to_csv('res/T_bach1_epithelial_category_patient_pseudobulk.csv',index=False)
print(pb.groupby(['epi_cat','dataset']).agg(n=('patient','nunique'),cpm=('cpm','median'),pct=('pct','median')).round(2))
# paired malignant vs normal-lung epithelium (same GSE131907 patients)
w=pb[pb.dataset=='GSE131907'].pivot(index='patient',columns='epi_cat',values='cpm')
w2=w[['Malignant epithelial','Epithelial (normal lung)']].dropna(); print('paired mal vs normal epi', len(w2), wilcoxon(w2.iloc[:,0],w2.iloc[:,1]), (w2.iloc[:,0]>w2.iloc[:,1]).sum())
w=pb[pb.dataset=='GSE131907'].pivot(index='patient',columns='epi_cat',values='pct')
w3=w[['Malignant epithelial','Epithelial (normal lung)']].dropna(); print('pct', wilcoxon(w3.iloc[:,0],w3.iloc[:,1]), (w3.iloc[:,0]>w3.iloc[:,1]).sum())
# cell-level, depth-aware: logistic model detection ~ malignant + log UMIs within GSE131907 epithelium
import statsmodels.formula.api as smf
dd=d[(d.dataset=='GSE131907')&d.epi_cat.isin(['Malignant epithelial','Epithelial (normal lung)'])].copy()
dd['det']=(dd.BACH1>0).astype(int); dd['mal']=(dd.epi_cat=='Malignant epithelial').astype(int); dd['lu']=np.log10(dd.total_counts)
r=smf.glm('det~mal+lu+C(patient)',dd,family=__import__('statsmodels.api').api.families.Binomial()).fit()
print('logit mal OR',np.exp(r.params['mal']),np.exp(r.conf_int().loc['mal']).values,r.pvalues['mal'])
pd.DataFrame({'term':['malignant_vs_normal_lung_epithelium'],'odds_ratio':[np.exp(r.params['mal'])],'ci_low':[np.exp(r.conf_int().loc['mal'][0])],'ci_high':[np.exp(r.conf_int().loc['mal'][1])],'p':[r.pvalues['mal']],'n_cells':[len(dd)],'model':['logistic: detection ~ malignant + log10 UMI + patient fixed effects (GSE131907)']}).to_csv('res/T_bach1_detection_logit_malignant_vs_normal.csv',index=False)
# 4) epithelial clusters BACH1
e['BACH1']=a.loc[e.index,'BACH1'].values; e['BACH1_counts']=a.loc[e.index,'BACH1_counts'].values; e['total_counts']=a.loc[e.index,'total_counts'].values
e['primary_malignant']=e.index.isin(m.index)
t4=summ(e.assign(patient=e.patient),['epi_leiden_r0_6']); t4.to_csv('res/T_bach1_epithelial_clusters.csv',index=False)
e.to_pickle('res/epi_obs_bach1.pkl')
