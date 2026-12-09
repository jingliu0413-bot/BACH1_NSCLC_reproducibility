import lib, pandas as pd, numpy as np, scipy.sparse as sp, scanpy as sc, anndata as ad, decoupler as dc, json, statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
Ccnt=sp.load_npz('in/luca_sel_counts.npz').tocsr(); o=pd.read_pickle('in/luca_sel_obs.pkl'); genes=pd.read_csv('in/luca_genes.csv').iloc[:,0].astype(str).values
G={g:i for i,g in enumerate(genes)}; lib.genes_idx.clear(); lib.genes_idx.update(G)
X=lib.lognorm(Ccnt); tot=np.asarray(Ccnt.sum(1)).ravel(); ng=np.diff(Ccnt.indptr); b=np.asarray(Ccnt[:,G['BACH1']].todense()).ravel()
o=o.assign(total=tot,ngenes=ng,BACH1=b,det=b>0,pid=o.donor_id.astype(str),ds=o.dataset.astype(str))
S=lib.sigs(); sh={'ALDOA','HMOX1','IL6'}
dor={g:w for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items() if g in G and g not in sh}; dpos=[g for g,w in dor.items() if w>0]
hyp=[g for g in S['HALLMARK_HYPOXIA'] if g in G and g not in sh]
H={}
for l in open('../gs/h.all.v2024.1.Hs.symbols.gmt'):
    f=l.rstrip('\n').split('\t'); H[f[0]]=[x for x in f[2:] if x in G and x not in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY']]
summ={'n_dorothea_genes':len(dor),'n_hypoxia_genes':len(hyp)}
M=o.grp.values=='malignant'; Xm=X[M]; om=o[M].copy()
summ.update(n_cells=int(M.sum()),n_patients=int(om.pid.nunique()),n_datasets=int(om.ds.nunique()))
om['zb']=lib.mean_z(Xm,list(dor),list(dor.values())); om['zh']=lib.mean_z(Xm,hyp)
U=lib.ucell_multi(Xm,{'ub':dpos,'uh':hyp,**{'H|'+k:v for k,v in H.items()}}); U.index=om.index
om['ub']=U.ub; om['uh']=U.uh
A=ad.AnnData(Xm,obs=pd.DataFrame(index=om.index),var=pd.DataFrame(index=genes))
sc.tl.score_genes(A,dpos,ctrl_size=50,n_bins=25,random_state=0,score_name='sb'); sc.tl.score_genes(A,hyp,ctrl_size=50,n_bins=25,random_state=0,score_name='shh')
net=pd.DataFrame({'source':['B']*len(dpos)+['H']*len(hyp),'target':dpos+hyp,'weight':1.0}); dc.mt.aucell(A,net,tmin=3,verbose=False)
om['sb']=A.obs.sb.values; om['sh']=A.obs.shh.values; om['ab']=A.obsm['score_aucell']['B'].values; om['ah']=A.obsm['score_aucell']['H'].values
P=om.groupby('pid').agg(ds=('ds','first'),platform=('platform','first'),disease=('disease','first'),n=('zb','size'),zb=('zb','mean'),zh=('zh','mean'),ub=('ub','mean'),uh=('uh','mean'),sb=('sb','mean'),sh=('sh','mean'),ab=('ab','mean'),ah=('ah','mean'),
  det=('det','mean'),bc=('BACH1','sum'),tc=('total','sum'),mu=('total','median'),mg=('ngenes','median'))
P['logcpm']=np.log1p(P.bc/P.tc*1e6)
rows=[]
def fz(r,n):
    z=np.arctanh(r); se=1/np.sqrt(n-3); return np.tanh(z-1.96*se),np.tanh(z+1.96*se)
for meth,x,y in [('mean-z','zb','zh'),('UCell','ub','uh'),('scanpy','sb','sh'),('AUCell','ab','ah')]:
    r=spearmanr(P[x],P[y]); lo,hi=fz(r.statistic,len(P))
    # dataset-centred
    Pc=P[P.groupby('ds').pid.transform('size') if False else P.index.isin(P.index)].copy()
    big=P.groupby('ds').size(); Pd=P[P.ds.isin(big[big>=3].index)].copy()
    for c in [x,y]: Pd[c+'_c']=Pd[c]-Pd.groupby('ds')[c].transform('mean')
    rc=spearmanr(Pd[x+'_c'],Pd[y+'_c'])
    per=[spearmanr(g[x],g[y]).statistic for _,g in om.groupby('pid')]
    zs=om[[x,y,'pid','ds']].copy(); zs[x]=(zs[x]-zs[x].mean())/zs[x].std(); zs[y]=(zs[y]-zs[y].mean())/zs[y].std(); zs.columns=['xx','yy','pid','ds']
    try: mm=smf.mixedlm('yy~xx',zs,groups=zs.pid,re_formula='~xx').fit(); beta,pb=mm.params['xx'],mm.pvalues['xx']
    except Exception as e: beta,pb=np.nan,np.nan
    rows.append(dict(scorer=meth,n_patients=len(P),patient_rho=r.statistic,patient_p=r.pvalue,ci_low=lo,ci_high=hi,dataset_centred_rho=rc.statistic,dataset_centred_p=rc.pvalue,dataset_centred_n=len(Pd),
        within_patient_median_rho=np.median(per),within_n_positive=int(np.sum(np.array(per)>0)),within_wilcoxon_p=wilcoxon(per).pvalue,lmm_beta=beta,lmm_p=pb))
T=pd.DataFrame(rows); print(T.round(4).to_string()); T.to_csv('res/T_luca_summary.csv',index=False)
# detected vs undetected
for meth,x in [('mean-z','zb'),('UCell','ub')]:
    dl=[g[x][g.det].mean()-g[x][~g.det].mean() for _,g in om.groupby('pid') if g.det.sum()>=3 and (~g.det).sum()>=3]
    summ[f'delta_{meth}_n']=len(dl); summ[f'delta_{meth}_median']=float(np.median(dl)); summ[f'delta_{meth}_npos']=int(np.sum(np.array(dl)>0)); summ[f'delta_{meth}_p']=float(wilcoxon(dl).pvalue)
# BACH1 transcript vs hypoxia (patient)
r=spearmanr(P.logcpm,P.uh); summ['bach1_logcpm_vs_hyp_ucell_rho']=r.statistic; summ['bach1_logcpm_vs_hyp_ucell_p']=r.pvalue
# hallmark ranking (UCell)
hr=[]
for k in H:
    pm=U[['ub','H|'+k]].groupby(om.pid.values).mean(); r=spearmanr(pm.ub,pm['H|'+k])
    per=[spearmanr(g.ub,g['H|'+k]).statistic for _,g in U.groupby(om.pid.values)]
    hr.append(dict(pathway=k,patient_rho=r.statistic,patient_p=r.pvalue,cell_median_rho=np.median(per)))
HR=pd.DataFrame(hr); HR['patient_fdr']=multipletests(HR.patient_p,method='fdr_bh')[1]; HR['patient_rank']=HR.patient_rho.rank(ascending=False,method='min'); HR['cell_rank']=HR.cell_median_rho.rank(ascending=False,method='min')
HR.to_csv('res/T_luca_hallmark_ranking.csv',index=False); print(HR.sort_values('patient_rank').head(8).round(3).to_string()); print(HR[HR.pathway=='HALLMARK_HYPOXIA'])
hh=HR[HR.pathway=='HALLMARK_HYPOXIA'].iloc[0]; summ.update(hyp_patient_rank=int(hh.patient_rank),hyp_cell_rank=int(hh.cell_rank))
t=T.set_index('scorer'); summ.update(rho_meanz=t.loc['mean-z','patient_rho'],p_meanz=t.loc['mean-z','patient_p'],ci_low=t.loc['mean-z','ci_low'],ci_high=t.loc['mean-z','ci_high'],rho_ucell=t.loc['UCell','patient_rho'],p_ucell=t.loc['UCell','patient_p'])
P.reset_index().rename(columns={'zb':'bach1_meanz','zh':'hyp_meanz','ub':'bach1_ucell','uh':'hyp_ucell'}).to_csv('res/luca_patient_scores.csv',index=False)
om[['pid','ds','platform','disease','total','ngenes','BACH1','zb','zh','ub','uh']].to_pickle('res/luca_mal_cells.pkl')
# tumour vs normal epithelium
on=o[~M]; both=set(om.pid)&set(on.pid)
pb=o[o.pid.isin(both)].groupby(['pid','grp']).agg(pct=('det','mean'),n=('det','size'),cpm=('BACH1','sum'),tc=('total','sum')).reset_index(); pb['cpm']=pb.cpm/pb.tc*1e6
pb=pb[pb.n>=10]; w=pb.pivot(index='pid',columns='grp',values='pct').dropna()
summ.update(tn_n=len(w),tn_npos=int((w.malignant>w.normal_epithelium).sum()),tn_p=float(wilcoxon(w.malignant,w.normal_epithelium).pvalue),tn_median_mal=float(w.malignant.median()*100),tn_median_norm=float(w.normal_epithelium.median()*100))
dd=o[o.pid.isin(w.index)].copy(); dd['y']=dd.det.astype(int); dd['mal']=(dd.grp=='malignant').astype(int); dd['lu']=np.log10(dd.total)
import statsmodels.api as sm
rr=smf.glm('y~mal+lu+C(pid)',dd,family=sm.families.Binomial()).fit(); summ.update(tn_or=float(np.exp(rr.params['mal'])),tn_or_lo=float(np.exp(rr.conf_int().loc['mal'][0])),tn_or_hi=float(np.exp(rr.conf_int().loc['mal'][1])),tn_or_p=float(rr.pvalues['mal']))
pb.to_csv('res/T_luca_tumour_normal.csv',index=False)
json.dump({k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in summ.items()},open('res/luca_summary.json','w'),indent=1); print(json.dumps(summ,indent=1,default=float))
print(P.ds.value_counts())
