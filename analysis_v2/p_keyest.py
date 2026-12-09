import lib, harm, pandas as pd, numpy as np, statsmodels.formula.api as smf, sys
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
space=sys.argv[1]
Craw,obs,var=lib.load_epi(); genes=list(var.index.astype(str))
mp=harm.approved_map() if space=='harmonized' else {}
if space=='harmonized':
    g1=pd.read_csv('in/rev_gse131907_genes.csv').iloc[:,0].tolist(); f2=pd.read_csv('in/rev_gse274934_features.csv'); g2=f2[f2.type=='Gene Expression'].name.tolist()
    Craw,ug,_=harm.harmonize(Craw,genes,g1,g2); genes=list(ug)
m=pd.read_pickle('in/rev_mal_obs.pkl'); mi=obs.index.get_indexer(m.index); Cm=Craw[mi].tocsr(); Xm=lib.lognorm(Cm)
G={g:i for i,g in enumerate(genes)}; lib.genes_idx.clear(); lib.genes_idx.update(G)
S=lib.sigs(); sh={'ALDOA','HMOX1','IL6'}
dor={mp.get(g,g):w for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items()}; dor={g:w for g,w in dor.items() if g in G}
hyp=[g for g in dict.fromkeys(mp.get(g,g) for g in S['HALLMARK_HYPOXIA']) if g in G]
d2={g:w for g,w in dor.items() if g not in sh}; h2=[g for g in hyp if g not in sh]
M=pd.read_pickle('res/mal_meta.pkl')
b0=lib.mean_z(Xm,list(dor),list(dor.values())); h0=lib.mean_z(Xm,hyp); b=lib.mean_z(Xm,list(d2),list(d2.values())); h=lib.mean_z(Xm,h2)
U=lib.ucell_multi(Xm,{'b':[g for g,w in d2.items() if w>0],'h':h2})
det=np.asarray(Xm[:,G['BACH1']].todense()).ravel()>0
D=pd.DataFrame({'p':M.patient.values,'ds':M.dataset.values,'state':M.state.values,'b0':b0,'h0':h0,'b':b,'h':h,'ub':U.b.values,'uh':U.h.values,'det':det,
   'ltc':np.log(np.asarray(Cm.sum(1)).ravel()),'ng':np.diff(Cm.indptr),'mt':M.pct_mt.values},index=m.index)
out={'space':space,'n_genes':len(genes),'n_dorothea':len(d2),'n_hypoxia':len(h2)}
pm=D.groupby('p').mean(numeric_only=True)
out['rho_original']=spearmanr(pm.b0,pm.h0).statistic; out['rho_deov']=spearmanr(pm.b,pm.h).statistic; out['p_deov']=spearmanr(pm.b,pm.h).pvalue
out['rho_ucell']=spearmanr(pm.ub,pm.uh).statistic; out['p_ucell']=spearmanr(pm.ub,pm.uh).pvalue
lopo=[spearmanr(pm.drop(p).b,pm.drop(p).h).statistic for p in pm.index]; out['lopo_min'],out['lopo_max']=min(lopo),max(lopo)
dl=[g.b[g.det].mean()-g.b[~g.det].mean() for _,g in D.groupby('p') if g.det.sum()>=1 and (~g.det).sum()>=1]
out['delta_n']=len(dl); out['delta_median']=np.median(dl); out['delta_p']=wilcoxon(dl).pvalue
betas=[]
for p,g in D.groupby('p'):
    if len(g)<20 or g.det.sum()<3 or (~g.det).sum()<3: continue
    g=g.copy()
    for c in ['ltc','ng','mt']: g[c+'z']=(g[c]-g[c].mean())/g[c].std() if g[c].std()>0 else 0
    vc=g.state.value_counts(); g['sm']=g.state.where(g.state.isin(vc[vc>=10].index),'Other'); st=g.sm.nunique()-1
    f='b ~ det + ltcz + ngz + mtz'+(' + C(sm)' if st>0 and len(g)-(1+4+st)>=5 else '')
    g['det']=g.det.astype(int); betas.append(smf.ols(f,g).fit(cov_type='HC3').params['det'])
out['qc_n']=len(betas); out['qc_npos']=int(np.sum(np.array(betas)>0)); out['qc_median_beta']=np.median(betas); out['qc_p']=wilcoxon(betas).pvalue
# matched null (seed 1702, 1000)
rng=np.random.default_rng(1702)
det_frac=np.asarray((Cm>0).mean(0)).ravel(); mean_e=np.asarray(Xm.mean(0)).ravel()
bins_m=pd.qcut(pd.Series(mean_e).rank(method='first'),20,labels=False).values; bins_d=pd.qcut(pd.Series(det_frac).rank(method='first'),20,labels=False).values
excl=set(dor)|set(hyp)|{'BACH1'}|sh; pool=np.array([i for g,i in G.items() if g not in excl and det_frac[i]>0])
key=bins_m*100+bins_d; from collections import defaultdict
bykey=defaultdict(list)
for i in pool: bykey[key[i]].append(i)
src=[G[g] for g in d2]; w=np.array(list(d2.values()))
hz=pd.Series(h,index=m.index).groupby(M.patient.values).mean()
Xd=Xm[:, :]  # sparse
nulls=[]
for it in range(1000):
    pick=[]; used=set()
    for s in src:
        cand=[c for c in bykey[key[s]] if c not in used]
        if not cand:  # widen to same mean bin
            cand=[c for c in pool if bins_m[c]==bins_m[s] and c not in used]
        c=cand[rng.integers(len(cand))]; used.add(c); pick.append(c)
    gnames=[genes[i] for i in pick]
    sc=lib.mean_z(Xm,gnames,list(w)); nulls.append(spearmanr(pd.Series(sc).groupby(M.patient.values).mean(),hz).statistic)
nulls=np.array(nulls); np.save(f'res/null_{space}.npy',nulls); out['null_mean']=nulls.mean(); out['null_p']=(np.sum(nulls>=out['rho_deov'])+1)/1001
# residualization
props=pd.crosstab(D.p,D.state,normalize='index'); Pc=props-props.mean(); u,s,vt=np.linalg.svd(Pc.values,full_matrices=False)
pcs=pd.DataFrame(u[:,:2]*s[:2],index=props.index,columns=['pc1','pc2']); pcs=(pcs-pcs.mean())/pcs.std()
P=D.groupby('p').agg(b=('b','mean'),h=('h','mean'),ds=('ds','first'),n=('b','size'),tc=('ltc',lambda x:np.log1p(np.exp(x).median())),ng=('ng','median'),mt=('mt','median')).join(pcs)
for c in ['tc','ng','mt']: P[c]=(P[c]-P[c].mean())/P[c].std()
for c in ['b','h']: P[c+'z']=(P[c]-P[c].mean())/P[c].std()
def resid(df,f): return smf.ols(f,df).fit().resid
r1=spearmanr(resid(P,'bz~C(ds)+tc+ng+mt'),resid(P,'hz~C(ds)+tc+ng+mt')); r2=spearmanr(resid(P,'bz~C(ds)+tc+ng+mt+pc1+pc2'),resid(P,'hz~C(ds)+tc+ng+mt+pc1+pc2'))
P20=P[P.n>=20]; r3=spearmanr(resid(P20,'bz~C(ds)+tc+ng+mt+pc1+pc2'),resid(P20,'hz~C(ds)+tc+ng+mt+pc1+pc2'))
out.update(resid_qc_rho=r1.statistic,resid_qc_p=r1.pvalue,resid_full_rho=r2.statistic,resid_full_p=r2.pvalue,resid_full20_rho=r3.statistic,resid_full20_p=r3.pvalue)
# cohort split
for ds in ['GSE131907','GSE274934']:
    q=pm[D.groupby('p').ds.first()==ds]; r=spearmanr(q.b,q.h); out[f'split_{ds}_rho']=r.statistic; out[f'split_{ds}_p']=r.pvalue
# pan-TF
net=pd.read_csv('in/dorothea_human_ABC_decoupler.csv'); net['target']=net.target.map(lambda g:mp.get(g,g))
pz_scores={}
hset=set(hyp)
for tf,g in net.groupby('source'):
    gg=g[g.target.isin(G)&~g.target.isin(hset)].drop_duplicates('target')
    if len(gg)<10: continue
    pz_scores[tf]=pd.Series(lib.mean_z(Xm,list(gg.target),list(gg.weight))).groupby(M.patient.values).mean()
tfs=pd.DataFrame(pz_scores)
# hypoxia score de-overlapped per TF: the original removed TF-specific overlap from TF set only and correlated with de-overlapped hypoxia (h2)
rr=tfs.apply(lambda c:spearmanr(c,hz).statistic).sort_values(ascending=False)
out['pan_tf_n']=len(rr); out['bach1_rank']=int(rr.rank(ascending=False,method='min')['BACH1']) if 'BACH1' in rr else None; out['bach1_rho_pan']=rr.get('BACH1')
out['top5']=';'.join(rr.index[:5])
pd.Series(out).to_csv(f'res/T_key_estimates_{space}.csv'); print(pd.Series(out).to_string())
