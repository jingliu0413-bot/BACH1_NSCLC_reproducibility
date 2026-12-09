import pandas as pd, numpy as np
from sklearn.neighbors import NearestNeighbors
a=pd.read_pickle('in/rev_atlas_obs.pkl'); P=np.load('in/rev_atlas_pca.npy'); H=np.load('in/rev_atlas_harmony.npy')
rng=np.random.default_rng(0); idx=rng.choice(len(a),40000,replace=False)
def lisi(E,lab,k=90,perp=30):
    nn=NearestNeighbors(n_neighbors=k+1).fit(E); d,ix=nn.kneighbors(E); d=d[:,1:]; ix=ix[:,1:]
    out=np.zeros(len(E)); codes=pd.Categorical(lab).codes; ncat=codes.max()+1
    for i in range(len(E)):
        di=d[i]**2; lo,hi=1e-10,1e4; beta=1.0
        for _ in range(50):
            p=np.exp(-di*beta); s=p.sum();
            if s==0: p=np.ones_like(di); s=p.sum()
            p/=s; Hh=-(p*np.log(p+1e-300)).sum()
            if abs(Hh-np.log(perp))<1e-5: break
            if Hh>np.log(perp): lo=beta; beta=beta*2 if hi==1e4 else (beta+hi)/2
            else: hi=beta; beta=(beta+lo)/2
        w=np.bincount(codes[ix[i]],weights=p,minlength=ncat); out[i]=1/(w**2).sum()
    return out
sub=a.iloc[idx]
rows=[]
for emb,E in [('PCA (no integration)',P[idx]),('Harmony (sample)',H[idx])]:
    for lab in ['dataset','sample_id','major_celltype_auto']:
        L=lisi(E[:,:30],sub[lab].astype(str).values)
        rows.append(dict(embedding=emb,label=lab,median_LISI=np.median(L),mean_LISI=L.mean(),n_categories=sub[lab].nunique()))
        if lab=='dataset': sub[f'iLISI_dataset_{emb[:3]}']=L
T=pd.DataFrame(rows); T.to_csv('res/T_atlas_lisi.csv',index=False); print(T.round(3).to_string())
# per cell type dataset iLISI (tumour samples only to compare like with like)
sub2=sub[sub.sample_origin=='tLung']
print(sub2.groupby('major_celltype_auto')[[c for c in sub.columns if c.startswith('iLISI')]].median().round(3))
sub[[c for c in sub.columns if c.startswith('iLISI')]+['dataset','major_celltype_auto','sample_origin']].to_pickle('res/atlas_lisi_cells.pkl')
# QC distributions per dataset
q=a.groupby(['dataset','sample_origin'],observed=True).agg(n_cells=('total_counts','size'),n_samples=('sample_id','nunique'),median_umis=('total_counts','median'),median_genes=('n_genes_by_counts','median'),median_pct_mt=('pct_counts_mt','median')).reset_index()
q.to_csv('res/T_qc_by_dataset.csv',index=False); print(q)
# cell-type composition by dataset (tumour)
comp=pd.crosstab(a[a.sample_origin=='tLung'].dataset,a[a.sample_origin=='tLung'].major_celltype_auto,normalize='index').round(3); print(comp); comp.to_csv('res/T_celltype_composition_tumour_by_dataset.csv')
# gene annotation audit
g1=set(pd.read_csv('in/rev_gse131907_genes.csv').iloc[:,0]); f2=pd.read_csv('in/rev_gse274934_features.csv'); f2=f2[f2.type=='Gene Expression']; g2=set(f2.name)
v=pd.read_pickle('in/rev_atlas_var.pkl'); ga=set(v.index.astype(str))
aud=dict(GSE131907_genes=len(g1),GSE274934_genes=len(g2),shared=len(g1&g2),only_GSE131907=len(g1-g2),only_GSE274934=len(g2-g1),atlas_genes_after_filter=len(ga),BACH1_in_both='BACH1' in g1 and 'BACH1' in g2,
  BACH1_ensembl_GSE274934=f2[f2.name=='BACH1'].id.tolist())
print(aud); pd.Series(aud).to_csv('res/T_gene_annotation_audit.csv')
S=__import__('lib').sigs(); allsig=set().union(*[set(x) for x in S.values()])
print('signature genes missing from one dataset:', sorted((allsig&(g1^g2))))
