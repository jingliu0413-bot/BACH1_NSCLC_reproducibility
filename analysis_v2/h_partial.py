import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon, rankdata
import statsmodels.api as sm
U=pd.read_pickle('res/mal_ucell.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
D=pd.DataFrame({'p':M.patient,'b':M.BACH1,'det':(M.BACH1_counts>0).astype(float),'h':U.HYPOXIA_deov,'d':U.UCELL_BACH1_DOROTHEA_deov,'lu':np.log10(M.total_counts),'lg':np.log10(M.n_genes)})
def pspear(x,y,Zc):
    rx=rankdata(x);ry=rankdata(y);Zr=np.column_stack([rankdata(z) for z in Zc.T]); Zr=sm.add_constant(Zr)
    ex=rx-Zr@np.linalg.lstsq(Zr,rx,rcond=None)[0]; ey=ry-Zr@np.linalg.lstsq(Zr,ry,rcond=None)[0]; return np.corrcoef(ex,ey)[0,1]
rows=[]
for yn,yl in [('h','Hallmark hypoxia (UCell)'),('d','DoRothEA BACH1 targets (UCell)')]:
    for xn,xl in [('b','log-normalised BACH1'),('det','BACH1 detected (0/1)')]:
        per=[pspear(g[xn].values,g[yn].values,g[['lu','lg']].values) for _,g in D.groupby('p') if len(g)>=20 and g.det.sum()>=3]
        rows.append(dict(x=xl,y=yl,adjustment='within-patient partial Spearman, adjusted for log UMI and log detected genes',n_patients=len(per),median_rho=np.median(per),n_positive=int((np.array(per)>0).sum()),wilcoxon_p=wilcoxon(per).pvalue))
T=pd.DataFrame(rows); T.to_csv('res/T_bach1_expression_partial_within_patient.csv',index=False); print(T.round(4).to_string())
