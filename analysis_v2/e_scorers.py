import lib, pandas as pd, numpy as np, scanpy as sc, anndata as ad
from scipy.stats import spearmanr, wilcoxon
C,obs,var=lib.load_epi(); X=lib.lognorm(C); G={g:i for i,g in enumerate(var.index.astype(str))}; lib.genes_idx.update(G)
m=pd.read_pickle('in/rev_mal_obs.pkl'); mi=obs.index.get_indexer(m.index)
A=ad.AnnData(X[mi],obs=pd.DataFrame(index=m.index),var=pd.DataFrame(index=var.index.astype(str)))
M=pd.read_pickle('res/mal_meta.pkl'); U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl')
S=lib.sigs(); sh={'ALDOA','HMOX1','IL6'}
dpos=[g for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items() if g in G and w>0 and g not in sh]
hyp=[g for g in S['HALLMARK_HYPOXIA'] if g in G and g not in sh]
sc.tl.score_genes(A,dpos,ctrl_size=50,n_bins=25,random_state=0,score_name='sg_bach1'); sc.tl.score_genes(A,hyp,ctrl_size=50,n_bins=25,random_state=0,score_name='sg_hyp')
import decoupler as dc
net=pd.DataFrame({'source':['BACH1']*len(dpos)+['HYP']*len(hyp),'target':dpos+hyp,'weight':1.0})
try:
    dc.mt.aucell(A,net,tmin=3,verbose=False); au=A.obsm['score_aucell']
except Exception as e:
    print('aucell err',e); au=None
D=pd.DataFrame({'p':M.patient,'ds':M.dataset,'ng':M.n_genes,'tc':M.total_counts,
 'meanz_b':Z.MZ_BACH1_DOROTHEA_deov,'meanz_h':Z.MZ_HYPOXIA_deov,'ucell_b':U.UCELL_BACH1_DOROTHEA_deov,'ucell_h':U.HYPOXIA_deov,
 'scanpy_b':A.obs.sg_bach1,'scanpy_h':A.obs.sg_hyp})
if au is not None: D['aucell_b']=au['BACH1'].values; D['aucell_h']=au['HYP'].values
D.to_pickle('res/mal_multiscorer.pkl')
pm=D.groupby('p').agg({**{c:'mean' for c in D.columns if c.endswith(('_b','_h'))},'ng':'median','tc':'median'})
rows=[]
for s in ['meanz','ucell','scanpy','aucell']:
    if s+'_b' not in D: continue
    r=spearmanr(pm[s+'_b'],pm[s+'_h']); rd=spearmanr(pm[s+'_b'],pm.ng); rh=spearmanr(pm[s+'_h'],pm.ng)
    per=[spearmanr(g[s+'_b'],g[s+'_h']).statistic for _,g in D.groupby('p') if len(g)>=20]
    cb=np.median([spearmanr(g[s+'_b'],g.ng).statistic for _,g in D.groupby('p') if len(g)>=20])
    rows.append(dict(scorer=s,patient_rho=r.statistic,patient_p=r.pvalue,within_patient_median_rho=np.median(per),n_pos=int((np.array(per)>0).sum()),n_pat=len(per),wp_p=wilcoxon(per).pvalue,
        patient_rho_bach1_vs_median_genes=rd.statistic,patient_rho_hyp_vs_median_genes=rh.statistic,within_patient_rho_bach1_vs_ngenes=cb))
T=pd.DataFrame(rows); T.to_csv('res/T_scorer_comparison_bach1_hypoxia.csv',index=False); print(T.round(3).to_string())
