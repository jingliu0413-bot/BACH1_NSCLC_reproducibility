import pandas as pd, numpy as np, scipy.sparse as sp
IN='in/'
def load_epi():
    C=sp.load_npz(IN+'rev_epi_counts.npz').tocsr()
    obs=pd.read_pickle(IN+'rev_epi_obs.pkl'); var=pd.read_pickle(IN+'rev_epi_var.pkl')
    return C,obs,var
def lognorm(C):
    s=np.asarray(C.sum(1)).ravel(); X=sp.diags(1e4/s)@C; X=X.tocsr(); X.data=np.log1p(X.data); return X.astype(np.float32)
def sigs():
    e=pd.read_csv(IN+'external_bach1_signature_targets.csv'); p=pd.read_csv(IN+'phenotype_pathway_signature_targets.csv')
    d={}
    for df in (e,p):
        for s,g in df.groupby('signature'): d[s]=dict(zip(g.target_in_adata.fillna(g.target),g.weight))
    return d
def mean_z(X,genes,weights=None,mu=None,sd=None):
    """directional mean-z: gene-wise z of log-norm across given cells, weighted mean"""
    idx=[genes_idx[g] for g in genes]
    M=X[:,idx].toarray()
    m=M.mean(0) if mu is None else mu; s=M.std(0,ddof=0) if sd is None else sd
    ok=s>0; Z=(M[:,ok]-m[ok])/s[ok]
    w=np.ones(ok.sum()) if weights is None else np.array(weights)[ok]
    return (Z*w).sum(1)/np.abs(w).sum()
genes_idx={}
def ucell_multi(X, sets, maxRank=1500):
    """UCell (Andreatta & Carmona 2021): per-cell Mann-Whitney U on gene ranks, ranks>maxRank set to maxRank+1, ties averaged.
    sets: dict name->list of genes. Returns DataFrame cells x sets."""
    X=X.tocsr(); names=list(sets)
    uni=sorted({genes_idx[g] for k in names for g in sets[k] if g in genes_idx}); pos={g:i for i,g in enumerate(uni)}
    members=[np.array([pos[genes_idx[g]] for g in sets[k] if g in genes_idx]) for k in names]
    out=np.zeros((X.shape[0],len(names)),np.float32)
    ch=4000
    for s0 in range(0,X.shape[0],ch):
        B=X[s0:s0+ch]; D=B[:,uni].toarray()
        for r in range(B.shape[0]):
            a,b=B.indptr[r],B.indptr[r+1]; v=np.sort(B.data[a:b]); nnz=b-a
            x=D[r]; lo=np.searchsorted(v,x,'left'); hi=np.searchsorted(v,x,'right')
            rk=(nnz-hi)+(hi-lo+1)/2.0
            rk[x<=0]=maxRank+1; rk[rk>maxRank]=maxRank+1
            for j,mm in enumerate(members):
                n=len(mm); U=rk[mm].sum()-n*(n+1)/2; out[s0+r,j]=1-U/(n*maxRank)
    return pd.DataFrame(out,columns=names)
