# Export atlas metadata, embeddings and a marker panel (log-normalized and raw counts) from the v1 integrated object.
import h5py, numpy as np, pandas as pd
from anndata.io import read_elem
from _paths import R, O
h=h5py.File(R+'/out/scanpy_downstream_scrublet/nsclc_gse131907_gse274934_scanpy_downstream_analysis.h5ad','r')
obs=read_elem(h['obs']); var=read_elem(h['var'])
obs['umap1'],obs['umap2']=h['obsm']['X_umap'][:,0],h['obsm']['X_umap'][:,1]
obs.to_pickle(O+'/rev_atlas_obs.pkl'); var.to_pickle(O+'/rev_atlas_var.pkl')
np.save(O+'/rev_atlas_pca.npy',h['obsm']['X_pca'][:,:30].astype(np.float32)); np.save(O+'/rev_atlas_harmony.npy',h['obsm']['X_pca_harmony'][:,:30].astype(np.float32))
panel="BACH1 EPCAM KRT8 KRT18 KRT19 KRT7 CDH1 SFTPC SFTPB SFTPA1 NAPSA LAMP3 AGER PDPN CAV1 SCGB1A1 SCGB3A2 FOXJ1 TPPP3 CAPS KRT5 TP63 KRT17 MUC5AC MUC5B CEACAM5 CEACAM6 MDK S100P KRT6A MKI67 TOP2A PTPRC CD3D CD3E NKG7 LYZ CD68 CD14 MS4A1 CD79A JCHAIN MZB1 COL1A1 DCN LUM PECAM1 VWF CLDN5 TPSAB1 CPA3 KIT NFE2L2 HMOX1 MAFK HIF1A EPAS1 VEGFA CA9".split()
names=np.array(var.index.astype(str)); pos={g:i for i,g in enumerate(names)}
cols=np.array([pos[g] for g in panel if g in pos]); keep=[g for g in panel if g in pos]
lut=-np.ones(len(names),int); lut[cols]=np.arange(len(cols))
for layer,key in [('X','X'),('layers/counts','counts')]:
    g=h[layer]; ip=g['indptr'][:]; n=len(ip)-1; out=np.zeros((n,len(cols)),np.float32)
    for s in range(0,n,10000):
        e=min(n,s+10000); a,b=ip[s],ip[e]; ind=g['indices'][a:b]; dat=g['data'][a:b]; m=lut[ind]>=0
        rows=np.repeat(np.arange(s,e),np.diff(ip[s:e+1])); out[rows[m],lut[ind[m]]]=dat[m]
    pd.DataFrame(out,index=obs.index,columns=keep).to_pickle(O+f'/rev_atlas_panel_{key}.pkl')
