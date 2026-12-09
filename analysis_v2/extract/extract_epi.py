# Export raw UMI counts and metadata of the epithelial reclustering object and malignant-cell metadata.
import h5py, numpy as np, scipy.sparse as sp, os
from anndata.io import read_elem
from _paths import R, O
h=h5py.File(R+'/out/epithelial_reclustering/nsclc_gse131907_gse274934_epithelial_recluster_analysis.h5ad','r')
obs=read_elem(h['obs']); var=read_elem(h['var'])
g=h['layers/counts']; C=sp.csr_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=tuple(h['X'].attrs['shape']))
C.data=C.data.astype(np.float32); assert np.allclose(C.data[:100000],np.round(C.data[:100000]))
sp.save_npz(O+'/rev_epi_counts.npz',C,compressed=True)
obs['umap1']=h['obsm']['X_umap'][:,0]; obs['umap2']=h['obsm']['X_umap'][:,1]
np.save(O+'/rev_epi_harmony.npy',h['obsm']['X_pca_harmony_dataset'][:].astype(np.float32))
obs.to_pickle(O+'/rev_epi_obs.pkl'); var.to_pickle(O+'/rev_epi_var.pkl')
h2=h5py.File(R+'/out/bach1_malignant_epithelial_primary/nsclc_malignant_epithelial_primary_bach1_analysis_object.h5ad','r')
o2=read_elem(h2['obs']); o2['umap1']=h2['obsm']['X_umap'][:,0]; o2['umap2']=h2['obsm']['X_umap'][:,1]
o2.to_pickle(O+'/rev_mal_obs.pkl'); print(C.shape, o2.shape)
