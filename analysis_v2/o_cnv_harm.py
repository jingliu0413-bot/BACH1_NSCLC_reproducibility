import pandas as pd, numpy as np, scipy.sparse as sp, scanpy as sc, anndata as ad, infercnvpy as cnv, gc, time, sys
t0=time.time()
def log(*a): print(f'[{time.time()-t0:.0f}s]',*a,flush=True)
obs=pd.read_pickle('in/rev_atlas_obs.pkl'); ug=pd.read_csv('res/atlas_genes_harmonized.csv').iloc[:,0].values
gp=pd.read_csv('in/rev_gencode44_genes.csv').drop_duplicates('gene_name'); gp=gp[gp.chromosome.isin([f'chr{i}' for i in range(1,23)])].set_index('gene_name')
rng=np.random.default_rng(7)
epi=np.where(obs.major_celltype_auto.values=='Epithelial')[0]
tnk=[]
for s,g in obs[obs.major_celltype_auto=='T/NK'].groupby('sample_id',observed=True):
    n=max(1,int(round(len(g)*0.05))); tnk+=list(rng.choice(np.where(obs.index.isin(g.index))[0],n,replace=False))
tnk=np.array(sorted(tnk)); rows=np.concatenate([epi,tnk])
X=sp.vstack([sp.load_npz(f'res/atlas_h_shard{k}.npz') for k in range(4)],format='csr')[rows]; gc.collect()
keep=np.array([g in gp.index for g in ug]); X=X[:,np.where(keep)[0]]; genes=ug[keep]
tot=np.asarray(X.sum(1)).ravel(); X=sp.diags(1e4/tot)@X; X=X.tocsr(); X.data=np.log1p(X.data)
o=obs.iloc[rows][['dataset','sample_id','patient','sample_origin','major_celltype_auto']].copy(); o['grp']=np.where(o.major_celltype_auto=='T/NK','T/NK_reference','epithelial')
A=ad.AnnData(X.astype(np.float32),obs=o,var=gp.loc[genes,['chromosome','start','end']].copy())
A=A[:,(np.asarray((A.X>0).sum(0)).ravel()>=10)].copy(); log('input',A.shape,'ref',(o.grp!='epithelial').sum())
def run(A,refmask_name,dyn,label):
    B=A.copy()
    cnv.tl.infercnv(B,reference_key='grp',reference_cat=refmask_name,window_size=100,step=10,dynamic_threshold=dyn,lfc_clip=3,n_jobs=2)
    cnv.tl.pca(B,n_comps=28); cnv.pp.neighbors(B,n_neighbors=15); cnv.tl.leiden(B,resolution=0.5,random_state=7)
    Xc=B.obsm['X_cnv']; burden=np.asarray(abs(Xc).mean(1)).ravel() if sp.issparse(Xc) else np.abs(Xc).mean(1)
    B.obs['burden']=burden; ref=B.obs.grp==refmask_name; r=burden[ref.values]
    med=np.median(r); mad=1.4826*np.median(np.abs(r-med)); thr=max(np.quantile(r,.99),med+3*mad)
    cs=B.obs[~ref].groupby('cnv_leiden',observed=True).burden.agg(['size','median'])
    mal=cs[(cs['size']>=20)&(cs['median']>=thr)].index
    B.obs['call']=(B.obs.cnv_leiden.isin(mal))&(~ref)
    log(label,'thr',round(thr,4),'malignant',int(B.obs.call.sum()))
    return B.obs[['burden','call']].rename(columns=lambda c:f'{label}_{c}')
res=[]
res.append(run(A,'T/NK_reference',1.5,'tnk_strict'))
res.append(run(A,'T/NK_reference',None,'tnk_sensitive'))
# dataset-matched reference: GSE274934 epithelium vs GSE274934 T/NK only
A2=A[(A.obs.dataset=='GSE274934').values].copy(); res.append(run(A2,'T/NK_reference',1.5,'tnk_matched_GSE274934'))
# epithelial reference: GSE131907 normal-lung epithelium as reference (shared gene space)
A3=A[(A.obs.grp=='epithelial').values].copy(); A3.obs['grp']=np.where(A3.obs.sample_origin=='nLung','normal_epi_ref','epithelial')
res.append(run(A3,'normal_epi_ref',1.5,'epiref'))
R=pd.concat(res,axis=1); R.to_pickle('res/cnv_harmonized_calls.pkl'); log('done')
