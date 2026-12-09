import pandas as pd, numpy as np
from scipy.stats import spearmanr
U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
D=pd.DataFrame({'p':M.patient,'ds':M.dataset,'zb':Z.MZ_BACH1_DOROTHEA_deov,'zh':Z.MZ_HYPOXIA_deov,'ub':U.UCELL_BACH1_DOROTHEA_deov,'uh':U.HYPOXIA_deov,'det':(M.BACH1>0)})

rng=np.random.default_rng(7); rows=[]
for n in [30,50,100]:
    elig=D.p.value_counts(); elig=elig[elig>=n].index
    for it in range(500):
        idx=np.concatenate([rng.choice(np.where(D.p.values==p)[0],n,replace=False) for p in elig]); s=D.iloc[idx]
        pm=s.groupby('p').mean(numeric_only=True)
        rows.append(dict(n_cells_per_patient=n,n_patients=len(pm),iter=it,rho_meanz=spearmanr(pm.zb,pm.zh).statistic,rho_ucell=spearmanr(pm.ub,pm.uh).statistic))
R=pd.DataFrame(rows); R.to_csv('res/T_equal_cells_per_patient_downsampling_iterations.csv',index=False)
S=R.groupby(['n_cells_per_patient','n_patients']).agg(meanz_median=('rho_meanz','median'),meanz_q025=('rho_meanz',lambda x:x.quantile(.025)),meanz_q975=('rho_meanz',lambda x:x.quantile(.975)),
  ucell_median=('rho_ucell','median'),ucell_q025=('rho_ucell',lambda x:x.quantile(.025)),ucell_q975=('rho_ucell',lambda x:x.quantile(.975))).reset_index()
S.to_csv('res/T_equal_cells_per_patient_downsampling_summary.csv',index=False); print(S.round(3).to_string())
