import pandas as pd, numpy as np, lib
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
hall=[c for c in U.columns if c.startswith('H|')]
rows=[]
for meth,D,b in [('UCell',U,'UCELL_BACH1_DOROTHEA_all'),('mean-z',Z,'MZ_BACH1_DOROTHEA_all')]:
    P=D[[b]+hall].groupby(M.patient.values).mean()
    for h in hall:
        r=spearmanr(P[b],P[h])
        per=[spearmanr(g[b],g[h]).statistic for _,g in D[[b,h]].groupby(M.patient.values) if len(g)>=20]
        rows.append(dict(method=meth,pathway=h[2:],patient_rho=r.statistic,patient_p=r.pvalue,cell_within_patient_median_rho=np.median(per),cell_n_positive=int((np.array(per)>0).sum()),cell_wilcoxon_p=wilcoxon(per).pvalue))
T=pd.DataFrame(rows)
for meth in T.method.unique():
    k=T.method==meth
    T.loc[k,'patient_fdr']=multipletests(T.loc[k,'patient_p'],method='fdr_bh')[1]; T.loc[k,'cell_fdr']=multipletests(T.loc[k,'cell_wilcoxon_p'],method='fdr_bh')[1]
    T.loc[k,'patient_rank']=T.loc[k,'patient_rho'].rank(ascending=False,method='min'); T.loc[k,'cell_rank']=T.loc[k,'cell_within_patient_median_rho'].rank(ascending=False,method='min')
T.to_csv('res/T_hallmark_ranking_bach1.csv',index=False)
for meth in ['UCell','mean-z']:
    print(meth); print(T[T.method==meth].sort_values('patient_rank').head(10)[['pathway','patient_rho','patient_fdr','patient_rank','cell_within_patient_median_rho','cell_rank']].round(3).to_string())
    print(T[(T.method==meth)&(T.pathway=='HALLMARK_HYPOXIA')][['patient_rho','patient_rank','cell_within_patient_median_rho','cell_rank']])
# other databases, linear mean-z at patient level (genes z across malignant cells, patient means)
pz=pd.read_pickle('res/patient_gene_zmeans.pkl'); genes=pz.columns
S=lib.sigs(); dor={g:w for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items() if g in genes}
db=pd.read_parquet('../gs/msigdb751_H_C2CP_GOBP.parquet'); db=db[db.human_gene_symbol.isin(genes)]
db['coll']=np.where(db.gs_cat=='H','Hallmark',db.gs_subcat.str.replace('CP:','').str.replace('GO:BP','GO_BP'))
rows=[]
gi={g:i for i,g in enumerate(genes)}; PZ=pz.values
for (coll,name),g in db.groupby(['coll','gs_name']):
    gs=set(g.human_gene_symbol)
    if not (15<=len(gs)<=500): continue
    bd={k:w for k,w in dor.items() if k not in gs}
    bi=[gi[k] for k in bd]; bw=np.array(list(bd.values()))
    bs=(PZ[:,bi]*bw).sum(1)/np.abs(bw).sum()
    ps=PZ[:,[gi[x] for x in gs if x not in dor]].mean(1)
    r=spearmanr(bs,ps); rows.append(dict(collection=coll,gene_set=name,n_genes=len(gs),patient_rho=r.statistic,p=r.pvalue))
O=pd.DataFrame(rows)
for c in O.collection.unique():
    k=O.collection==c; O.loc[k,'fdr']=multipletests(O.loc[k,'p'],method='fdr_bh')[1]; O.loc[k,'rank']=O.loc[k,'patient_rho'].rank(ascending=False,method='min'); O.loc[k,'n_sets']=k.sum()
O.to_csv('res/T_msigdb_collections_ranking_bach1_patient_level.csv',index=False)
for c in ['Hallmark','KEGG','REACTOME','WIKIPATHWAYS','BIOCARTA','PID','GO_BP']:
    o=O[O.collection==c].sort_values('rank')
    print(c,len(o)); print(o.head(8)[['gene_set','patient_rho','fdr','rank']].round(4).to_string(index=False))
    print(o[o.gene_set.str.contains('HYPOX|HIF|GLYCOLY|OXYGEN')][['gene_set','patient_rho','fdr','rank']].head(8).round(4).to_string(index=False))
