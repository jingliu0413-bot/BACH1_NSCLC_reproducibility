# Select primary-tumour malignant cells (<=500 per donor, donors with >=20 cells) and adjacent normal epithelium
# (<=300 per donor) from UMI-based LuCA datasets, excluding Kim_Lee_2020 (overlaps GSE131907); export raw counts.
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
from anndata.io import read_elem
from _paths import LUCA, LT, O
h=h5py.File(LUCA,'r'); obs=read_elem(h['obs'])
rv=read_elem(h['raw/var']); names=rv['feature_name'].astype(str).values if 'feature_name' in rv else rv.index.astype(str).values
g=h['raw/X']
umi=~obs.platform.astype(str).isin(['Smart-seq2']); notkim=obs.dataset.astype(str)!='Kim_Lee_2020'
mal=obs[(obs.cell_type.astype(str)=='malignant cell')&(obs.origin.astype(str)=='tumor_primary')&umi&notkim]
cnt=mal.donor_id.value_counts(); mal=mal[mal.donor_id.isin(cnt[cnt>=20].index)]
mal=mal.groupby('donor_id',observed=True,group_keys=False).apply(lambda d:d.sample(min(len(d),500),random_state=7))
epi=['pulmonary alveolar type 2 cell','pulmonary alveolar type 1 cell','multiciliated epithelial cell','club cell','epithelial cell of lung']
nor=obs[obs.cell_type.astype(str).isin(epi)&(obs.origin.astype(str)=='normal_adjacent')&umi&notkim]
nor=nor.groupby('donor_id',observed=True,group_keys=False).apply(lambda d:d.sample(min(len(d),300),random_state=7))
sel=pd.concat([mal.assign(grp='malignant'),nor.assign(grp='normal_epithelium')])
rows=np.sort(obs.index.get_indexer(sel.index)); sel=sel.iloc[np.argsort(obs.index.get_indexer(sel.index))]
ip=g['indptr'][:]; data=[];ind=[];lens=[]; i=0
while i<len(rows):
    j=i
    while j+1<len(rows) and rows[j+1]-rows[i]<4000: j+=1
    a,b=ip[rows[i]],ip[rows[j]+1]; D=g['data'][a:b]; I=g['indices'][a:b]
    for r in rows[i:j+1]:
        s,e=ip[r]-a,ip[r+1]-a; data.append(D[s:e].astype(np.float32)); ind.append(I[s:e].astype(np.int32)); lens.append(e-s)
    i=j+1
C=sp.csr_matrix((np.concatenate(data),np.concatenate(ind),np.concatenate([[0],np.cumsum(lens)])),shape=(len(rows),len(names)))
sp.save_npz(O+'/luca_sel_counts.npz',C); sel.to_pickle(O+'/luca_sel_obs.pkl'); pd.Series(names).to_csv(O+'/luca_genes.csv',index=False)
print(C.shape, sel.grp.value_counts().to_dict())
