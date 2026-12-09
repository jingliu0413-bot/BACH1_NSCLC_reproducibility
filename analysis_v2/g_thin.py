import lib, pandas as pd, numpy as np, scanpy as sc, anndata as ad, decoupler as dc, scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
C,obs,var=lib.load_epi(); G={g:i for i,g in enumerate(var.index.astype(str))}; lib.genes_idx.update(G)
m=pd.read_pickle('in/rev_mal_obs.pkl'); mi=obs.index.get_indexer(m.index); Cm=C[mi].tocsr()
M=pd.read_pickle('res/mal_meta.pkl'); S=lib.sigs(); sh={'ALDOA','HMOX1','IL6'}
dor={g:w for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items() if g in G and g not in sh}
dpos=[g for g,w in dor.items() if w>0]; dneg=[g for g,w in dor.items() if w<0]
hyp=[g for g in S['HALLMARK_HYPOXIA'] if g in G and g not in sh]
print(M.total_counts.describe())
rng=np.random.default_rng(1)
out=[]
for T in [1500,3000]:
    keep=np.where(M.total_counts.values>=T)[0]; Ck=Cm[keep].tocsr().astype(np.int64)
    # multivariate hypergeometric thinning per cell to exactly T
    data=Ck.data.copy()
    for r in range(Ck.shape[0]):
        a,b=Ck.indptr[r],Ck.indptr[r+1]
        data[a:b]=rng.multivariate_hypergeometric(Ck.data[a:b],T)
    Ct=sp.csr_matrix((data.astype(np.float32),Ck.indices,Ck.indptr),shape=Ck.shape); Ct.eliminate_zeros()
    Xt=lib.lognorm(Ct); A=ad.AnnData(Xt,obs=pd.DataFrame(index=M.index[keep]),var=pd.DataFrame(index=var.index.astype(str)))
    sc.tl.score_genes(A,dpos,ctrl_size=50,n_bins=25,random_state=0,score_name='sb'); sc.tl.score_genes(A,hyp,ctrl_size=50,n_bins=25,random_state=0,score_name='sh')
    net=pd.DataFrame({'source':['B']*len(dpos)+['H']*len(hyp),'target':dpos+hyp,'weight':1.0}); dc.mt.aucell(A,net,tmin=3,verbose=False)
    U=lib.ucell_multi(Xt,{'bp':dpos,'bn':dneg,'h':hyp})
    D=pd.DataFrame({'p':M.patient.values[keep],'meanz_b':lib.mean_z(Xt,list(dor),list(dor.values())),'meanz_h':lib.mean_z(Xt,hyp),
        'ucell_b':U.bp.values,'ucell_signed_b':(U.bp-U.bn).values,'ucell_h':U.h.values,'scanpy_b':A.obs.sb.values,'scanpy_h':A.obs.sh.values,
        'aucell_b':A.obsm['score_aucell']['B'].values,'aucell_h':A.obsm['score_aucell']['H'].values,'det':np.asarray(Xt[:,G['BACH1']].todense()).ravel()>0})
    cnt=D.p.value_counts(); okp=cnt[cnt>=20].index; D=D[D.p.isin(okp)]
    pm=D.groupby('p').mean()
    D['ucell_signed_h']=D['ucell_h']
    pm=D.groupby('p').mean()
    for s in ['meanz','ucell','ucell_signed','scanpy','aucell']:
        r=spearmanr(pm[s+'_b'],pm[s+'_h']); per=[spearmanr(g[s+'_b'],g[s+'_h']).statistic for _,g in D.groupby('p')]
        dl=[g.loc[g.det,s+'_b'].mean()-g.loc[~g.det,s+'_b'].mean() for _,g in D.groupby('p') if g.det.sum()>=3 and (~g.det).sum()>=3]
        out.append(dict(target_umis=T,n_cells=len(D),n_patients=len(pm),scorer=s,patient_rho=r.statistic,patient_p=r.pvalue,within_median_rho=np.median(per),within_n_pos=int((np.array(per)>0).sum()),within_wilcoxon_p=wilcoxon(per).pvalue,
                        bach1det_delta_median=np.median(dl),bach1det_delta_npos=int((np.array(dl)>0).sum()),bach1det_n=len(dl),bach1det_p=wilcoxon(dl).pvalue,bach1_detect_frac=D.det.mean()))
    print(T,'done',flush=True)
O=pd.DataFrame(out); O.to_csv('res/T_depth_matched_thinning_scorers.csv',index=False); print(O.round(4).to_string())
