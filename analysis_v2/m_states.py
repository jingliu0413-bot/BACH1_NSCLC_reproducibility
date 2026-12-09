import pandas as pd, numpy as np
from scipy.stats import wilcoxon
U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
# within-patient detected vs undetected (UCell)
rows=[]
for meth,s in [('UCell DoRothEA BACH1 (de-overlapped)',U.UCELL_BACH1_DOROTHEA_deov),('mean-z DoRothEA BACH1 (de-overlapped)',Z.MZ_BACH1_DOROTHEA_deov),('UCell Hallmark hypoxia (de-overlapped)',U.HYPOXIA_deov)]:
    dl=[]
    for p,g in pd.DataFrame({'s':s,'d':M.BACH1>0,'p':M.patient}).groupby('p'):
        if g.d.sum()>=1 and (~g.d).sum()>=1: dl.append(g.s[g.d].mean()-g.s[~g.d].mean())
    dl=np.array(dl); rows.append(dict(score=meth,n_patients=len(dl),median_delta=np.median(dl),n_positive=int((dl>0).sum()),wilcoxon_p=wilcoxon(dl).pvalue))
T=pd.DataFrame(rows); T.to_csv('res/T_within_patient_detected_delta_ucell.csv',index=False); print(T.round(5))
# state UCell summary
cols={'UCELL_BACH1_DOROTHEA_deov':'DoRothEA BACH1','HYPOXIA_deov':'Hypoxia','HALLMARK_GLYCOLYSIS':'Glycolysis','CURATED_NRF2_ANTIOXIDANT_RESPONSE':'NRF2/oxidative','HALLMARK_HEME_METABOLISM':'Heme metabolism','HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY':'ROS pathway','HALLMARK_OXIDATIVE_PHOSPHORYLATION':'OXPHOS','HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION':'EMT','HALLMARK_G2M_CHECKPOINT':'G2M checkpoint'}
D=U[list(cols)].rename(columns=cols); D['state']=M.state.values; D['BACH1 detected']=(M.BACH1>0).astype(float).values
S=D.groupby('state').mean(); S['n_cells']=D.groupby('state').size(); S['n_patients']=M.groupby('state').patient.nunique()
S.to_csv('res/T_state_ucell_summary.csv'); print(S.round(3).to_string())
