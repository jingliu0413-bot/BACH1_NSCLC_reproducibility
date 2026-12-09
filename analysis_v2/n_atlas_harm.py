import pandas as pd, numpy as np, scipy.sparse as sp, scanpy as sc, anndata as ad, gc, time
t0=time.time()
def log(*a): print(f'[{time.time()-t0:.0f}s]',*a,flush=True)
obs=pd.read_pickle('in/rev_atlas_obs.pkl'); ug=pd.read_csv('res/atlas_genes_harmonized.csv').iloc[:,0].values
X=sp.vstack([sp.load_npz(f'res/atlas_h_shard{k}.npz') for k in range(4)],format='csr'); gc.collect(); log('loaded',X.shape)
ncell=np.diff(X.indptr); 
det=np.bincount(X.indices,minlength=X.shape[1]); keepg=det>=20; log('genes>=20 cells',keepg.sum())
tot=np.asarray(X.sum(1)).ravel().astype(np.float32)
X.data/=np.repeat(tot/1e4,ncell); np.log1p(X.data,out=X.data); log('norm')
mods={'Epithelial':['EPCAM','KRT8','KRT18','KRT19','CDH1'],'T/NK':['CD3D','CD3E','NKG7','GNLY','CD2'],'B':['MS4A1','CD79A','CD79B','BANK1'],'Plasma':['JCHAIN','MZB1','IGHG1','XBP1'],
      'Myeloid':['LYZ','CD68','CD14','FCGR3A','C1QA'],'Mast':['TPSAB1','CPA3','KIT','MS4A2'],'Endothelial':['PECAM1','VWF','CLDN5','RAMP2'],'Fibroblast':['COL1A1','COL1A2','DCN','LUM']}
gi={g:i for i,g in enumerate(ug)}
mz={}
for k,v in mods.items():
    idx=[gi[g] for g in v if g in gi]; M=X[:,idx].toarray(); mz[k]=((M-M.mean(0))/M.std(0)).mean(1)
mz=pd.DataFrame(mz,index=obs.index); log('module z')
rng=np.random.default_rng(7); sub=np.sort(rng.choice(X.shape[0],60000,replace=False))
S=ad.AnnData(X[sub][:,np.where(keepg)[0]],obs=obs.iloc[sub][['dataset']].copy(),var=pd.DataFrame(index=ug[keepg]))
sc.pp.highly_variable_genes(S,n_top_genes=3000,batch_key='dataset',flavor='seurat'); hv=S.var_names[S.var.highly_variable].values; del S; gc.collect(); log('hvg',len(hv))
H=X[:,[gi[g] for g in hv]].tocsr(); del X; gc.collect(); log('hvg matrix',H.nnz)
B=ad.AnnData(H,obs=obs[['dataset','sample_id','patient','sample_origin','major_celltype_auto']].copy(),var=pd.DataFrame(index=hv))
sc.tl.pca(B,n_comps=50,svd_solver='arpack',random_state=7); log('pca')
import harmonypy
ho=harmonypy.run_harmony(B.obsm['X_pca'],B.obs,'sample_id',random_state=7,max_iter_harmony=20)
Z=np.asarray(ho.Z_corr); Hm=Z.T if Z.shape[0]==50 else Z; B.obsm['X_harm']=Hm; log('harmony',Hm.shape)
np.save('res/atlas_harm_pca.npy',B.obsm['X_pca'].astype(np.float32)); np.save('res/atlas_harm_harmony.npy',Hm.astype(np.float32))
sc.pp.neighbors(B,use_rep='X_harm',n_pcs=40,n_neighbors=15,random_state=7); log('nn')
sc.tl.leiden(B,resolution=0.3,key_added='leiden_r03',random_state=7,flavor='igraph',n_iterations=2); log('leiden',B.obs.leiden_r03.nunique())
sc.tl.umap(B,min_dist=0.35,random_state=7); log('umap')
lab=mz.groupby(B.obs.leiden_r03.values).mean().idxmax(1)
out=B.obs.copy(); out['celltype_harmonized']=out.leiden_r03.map(lab).astype(str); out['umap1']=B.obsm['X_umap'][:,0]; out['umap2']=B.obsm['X_umap'][:,1]
out=out.join(mz.add_prefix('mz_'))
out.to_pickle('res/atlas_harmonized_obs.pkl')
ct=pd.crosstab(out.major_celltype_auto,out.celltype_harmonized); ct.to_csv('res/T_atlas_annotation_concordance.csv'); log('\n'+ct.to_string())
from sklearn.metrics import adjusted_rand_score
log('agreement',(out.major_celltype_auto.astype(str)==out.celltype_harmonized).mean(),'ARI',adjusted_rand_score(out.major_celltype_auto.astype(str),out.celltype_harmonized))
