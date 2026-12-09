import pandas as pd, numpy as np, statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
M['BACH1_logcpm']=np.log1p(M.BACH1_counts/M.total_counts*1e6)
pairs={'UCell':('UCELL_BACH1_DOROTHEA_deov','HYPOXIA_deov',U),'mean-z':('MZ_BACH1_DOROTHEA_deov','MZ_HYPOXIA_deov',Z)}
rows=[];cellrows=[]
for meth,(a,b,D) in pairs.items():
    df=pd.DataFrame({'x':D[a],'y':D[b],'p':M.patient,'ds':M.dataset})
    pm=df.groupby('p').mean(numeric_only=True); r=spearmanr(pm.x,pm.y)
    rows.append(dict(method=meth,level='patient',n=len(pm),rho=r.statistic,p=r.pvalue))
    r=spearmanr(df.x,df.y); rows.append(dict(method=meth,level='cell (pooled)',n=len(df),rho=r.statistic,p=r.pvalue))
    dc=df.copy(); dc[['x','y']]=dc.groupby('p')[['x','y']].transform(lambda s:s-s.mean())
    r=spearmanr(dc.x,dc.y); rows.append(dict(method=meth,level='cell (patient-centred)',n=len(df),rho=r.statistic,p=r.pvalue))
    per=[]
    for pt,g in df.groupby('p'):
        if len(g)>=20: rr=spearmanr(g.x,g.y); per.append(dict(method=meth,patient=pt,dataset=g.ds.iloc[0],n_cells=len(g),rho=rr.statistic,p=rr.pvalue))
    per=pd.DataFrame(per); cellrows.append(per)
    w=wilcoxon(per.rho); rows.append(dict(method=meth,level=f'cell (within-patient, median of {len(per)})',n=len(per),rho=per.rho.median(),p=w.pvalue,n_positive=int((per.rho>0).sum())))
    zs=df.copy(); zs['x']=(zs.x-zs.x.mean())/zs.x.std(); zs['y']=(zs.y-zs.y.mean())/zs.y.std()
    mm=smf.mixedlm('y~x+C(ds)',zs,groups=zs.p,re_formula='~x').fit()
    rows.append(dict(method=meth,level='cell (LMM, random intercept+slope per patient)',n=len(df),rho=mm.params['x'],p=mm.pvalues['x'],note='standardized beta'))
T=pd.DataFrame(rows); T.to_csv('res/T_bach1_hypoxia_patient_vs_cell_level.csv',index=False); print(T.round(5).to_string())
pd.concat(cellrows).to_csv('res/T_bach1_hypoxia_within_patient_cell_level.csv',index=False)
# cross-method concordance of patient scores
pu=pd.DataFrame({'u':U.UCELL_BACH1_DOROTHEA_deov,'z':Z.MZ_BACH1_DOROTHEA_deov,'uh':U.HYPOXIA_deov,'zh':Z.MZ_HYPOXIA_deov,'p':M.patient}).groupby('p').mean()
print('UCell vs meanz patient BACH1',spearmanr(pu.u,pu.z).statistic,'hyp',spearmanr(pu.uh,pu.zh).statistic)
# ---- BACH1 expression on x-axis
rows=[]
P=pd.DataFrame({'p':M.patient,'b':M.BACH1,'bc':M.BACH1_counts,'tc':M.total_counts,'det':(M.BACH1>0).astype(float),'hu':U.HYPOXIA_deov,'hz':Z.MZ_HYPOXIA_deov,'du':U.UCELL_BACH1_DOROTHEA_deov,'dz':Z.MZ_BACH1_DOROTHEA_deov})
pp=P.groupby('p').agg(b=('b','mean'),bc=('bc','sum'),tc=('tc','sum'),det=('det','mean'),hu=('hu','mean'),hz=('hz','mean'),du=('du','mean'),dz=('dz','mean'))
pp['logcpm']=np.log1p(pp.bc/pp.tc*1e6); pp.to_csv('res/T_patient_level_bach1_expression_scores.csv')
for xn,xl in [('b','mean log-normalised BACH1'),('logcpm','pseudobulk BACH1 log(CPM+1)'),('det','BACH1 detection fraction')]:
    for yn,yl in [('hu','Hallmark hypoxia (UCell)'),('hz','Hallmark hypoxia (mean-z)'),('du','DoRothEA BACH1 (UCell)'),('dz','DoRothEA BACH1 (mean-z)')]:
        r=spearmanr(pp[xn],pp[yn]); rows.append(dict(level='patient',x=xl,y=yl,n=16,rho=r.statistic,p=r.pvalue))
for yn,yl in [('hu','Hallmark hypoxia (UCell)'),('du','DoRothEA BACH1 (UCell)')]:
    per=[];perd=[]
    for pt,g in P.groupby('p'):
        if len(g)>=20: per.append(spearmanr(g.b,g[yn]).statistic)
        gd=g[g.b>0]
        if len(gd)>=20: perd.append(spearmanr(gd.b,gd[yn]).statistic)
    per=np.array(per); perd=np.array(perd)
    rows.append(dict(level=f'cell, within-patient (all cells; median of {len(per)})',x='log-normalised BACH1',y=yl,n=len(per),rho=np.median(per),p=wilcoxon(per).pvalue,n_positive=int((per>0).sum())))
    rows.append(dict(level=f'cell, within-patient (BACH1-detected cells; median of {len(perd)})',x='log-normalised BACH1',y=yl,n=len(perd),rho=np.median(perd),p=wilcoxon(perd).pvalue if len(perd)>5 else np.nan,n_positive=int((perd>0).sum())))
T2=pd.DataFrame(rows); T2.to_csv('res/T_bach1_expression_xaxis.csv',index=False); print(T2.round(4).to_string())
