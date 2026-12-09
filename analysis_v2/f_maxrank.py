import lib, pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon
C,obs,var=lib.load_epi(); X=lib.lognorm(C); lib.genes_idx.update({g:i for i,g in enumerate(var.index.astype(str))}); G=lib.genes_idx
m=pd.read_pickle('in/rev_mal_obs.pkl'); mi=obs.index.get_indexer(m.index); Xm=X[mi]
M=pd.read_pickle('res/mal_meta.pkl'); S=lib.sigs(); sh={'ALDOA','HMOX1','IL6'}
dor=S['DOROTHEA_BACH1_ABC_TF_ACTIVITY']
sets={'bp':[g for g,w in dor.items() if g in G and w>0 and g not in sh],'bn':[g for g,w in dor.items() if g in G and w<0 and g not in sh],'h':[g for g in S['HALLMARK_HYPOXIA'] if g in G and g not in sh]}
print('median n_genes',M.n_genes.median())
rows=[]
for mr in [1500,3000,5000]:
    U=lib.ucell_multi(Xm,sets,maxRank=mr); U.index=M.index; b=U.bp
    D=pd.DataFrame({'b':b.values,'h':U.h.values,'p':M.patient.values,'ng':M.n_genes.values})
    pm=D.groupby('p').agg(b=('b','mean'),h=('h','mean'),ng=('ng','median'))
    per=[spearmanr(g.b,g.h).statistic for _,g in D.groupby('p') if len(g)>=20]
    r=spearmanr(pm.b,pm.h)
    rows.append(dict(maxRank=mr,patient_rho=r.statistic,patient_p=r.pvalue,within_median=np.median(per),n_pos=sum(np.array(per)>0),bach1_vs_ngenes_patient=spearmanr(pm.b,pm.ng).statistic,frac_cells_score0=(U.bp==0).mean()))
    U.to_pickle(f'res/mal_ucell_maxrank{mr}.pkl')
T=pd.DataFrame(rows); print(T.round(3)); T.to_csv('res/T_ucell_maxrank_sensitivity.csv',index=False)
