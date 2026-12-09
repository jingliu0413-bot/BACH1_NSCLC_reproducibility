# Write raw UMI counts of the full atlas in four row shards (memory-bounded harmonization in n_atlas_harm.py).
import h5py, numpy as np, scipy.sparse as sp
from _paths import R, O
h=h5py.File(R+'/out/scanpy_downstream_scrublet/nsclc_gse131907_gse274934_scanpy_downstream_analysis.h5ad','r')
g=h['layers/counts']; ip=g['indptr'][:]; n=len(ip)-1; ng=h['X'].attrs['shape'][1]
bounds=np.linspace(0,n,5).astype(int)
for k in range(4):
    s,e=bounds[k],bounds[k+1]; a,b=ip[s],ip[e]
    M=sp.csr_matrix((g['data'][a:b].astype(np.float32),g['indices'][a:b],ip[s:e+1]-a),shape=(e-s,ng))
    sp.save_npz(O+f'/rev_atlas_counts_shard{k}.npz',M,compressed=True)
