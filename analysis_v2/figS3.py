from sty import *
import matplotlib.gridspec as gs
a=pd.read_pickle('in/rev_atlas_obs.pkl'); L=pd.read_pickle('res/atlas_lisi_cells.pkl'); LT=pd.read_csv('res/T_atlas_lisi.csv')
h=pd.read_pickle('res/atlas_harmonized_obs.pkl'); CC=pd.read_pickle('res/cnv_compare.pkl')
ko=pd.read_csv('res/T_key_estimates_original.csv',index_col=0).iloc[:,0]; kh=pd.read_csv('res/T_key_estimates_harmonized.csv',index_col=0).iloc[:,0]
fig=plt.figure(figsize=(7.2,7.6)); G=gs.GridSpec(3,3,figure=fig,hspace=0.75,wspace=0.85)
# a QC per sample
ax=fig.add_subplot(G[0,0]); q=a.groupby(['dataset','sample_id','sample_origin'],observed=True).agg(u=('total_counts','median'),g=('n_genes_by_counts','median')).reset_index()
grp=[('GSE131907','nLung'),('GSE131907','tLung'),('GSE274934','tLung')]
for i,(d,o) in enumerate(grp):
    v=q[(q.dataset==d)&(q.sample_origin==o)]
    ax.scatter(np.full(len(v),i)+np.random.default_rng(i).uniform(-0.12,0.12,len(v)),v.g,s=10,c=DS[d],lw=0)
    ax.plot([i-0.25,i+0.25],[v.g.median()]*2,color=INK,lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels(['GSE131907\nnormal','GSE131907\ntumour','GSE274934\ntumour'],fontsize=5.3); ax.set_ylabel('Median detected genes per cell\n(per sample)')
ax.set_title('Per-sample depth'); panel(ax,'a',x=-0.35)
# b gene audit
ax=fig.add_subplot(G[0,1]); vals=[('Shared symbol',20311),('GSE131907 only',9323),('GSE274934 only',16280),('Renamed pairs\nmerged (HGNC)',700),('Harmonized\nshared genes',18953)]
ax.barh(range(len(vals)),[v for _,v in vals],color=['#9fb7d9',DS['GSE131907'],DS['GSE274934'],'#eda100','#1baf7a'],height=0.65)
for i,(_,v) in enumerate(vals): ax.text(v+300,i,f'{v:,}',va='center',fontsize=5)
ax.set_yticks(range(len(vals))); ax.set_yticklabels([k for k,_ in vals],fontsize=5.3); ax.invert_yaxis(); ax.set_xlim(0,26000); ax.set_xlabel('Genes (feature symbols)')
ax.set_title('Reference gene features'); panel(ax,'b',x=-0.5)
# c renamed gene example (detection by dataset) before harmonization
ax=fig.add_subplot(G[0,2]); P=pd.read_pickle('in/rev_atlas_panel_counts.pkl')
# use epithelial counts from epi file for CYR61/CCN1
import lib; C,obs,var=lib.load_epi(); v=list(var.index.astype(str)); ds=obs.dataset.astype(str).values
rows=[]
for old,new in [('CYR61','CCN1'),('PTRF','CAVIN1'),('CTGF','CCN2')]:
    for g in [old,new]:
        x=C[:,v.index(g)].toarray().ravel()>0
        rows.append((f'{g}',(x[ds=='GSE131907']).mean()*100,(x[ds=='GSE274934']).mean()*100))
R=pd.DataFrame(rows,columns=['g','a','b']); y=np.arange(len(R))
ax.barh(y-0.18,R.a,height=0.34,color=DS['GSE131907'],label='GSE131907'); ax.barh(y+0.18,R.b,height=0.34,color=DS['GSE274934'],label='GSE274934')
ax.set_yticks(y); ax.set_yticklabels(R.g,fontstyle='italic'); ax.invert_yaxis(); ax.set_xlabel('Epithelial cells detecting gene (%)'); ax.legend(fontsize=5,loc='lower right')
ax.set_title('Renamed hypoxia genes before merging'); panel(ax,'c',x=-0.3)
# d LISI
ax=fig.add_subplot(G[1,0]); cts=['Epithelial','T/NK','Myeloid','B','Plasma','Fibroblast','Mast','Endothelial']
t=L[L.sample_origin=='tLung'].groupby('major_celltype_auto',observed=True)[['iLISI_dataset_PCA','iLISI_dataset_Har']].median().loc[cts]
x=np.arange(len(cts)); ax.bar(x-0.2,t.iloc[:,0],0.38,color='#bdbdbd',label='PCA (no integration)'); ax.bar(x+0.2,t.iloc[:,1],0.38,color='#2a78d6',label='Harmony (sample)')
ax.set_xticks(x); ax.set_xticklabels(cts,rotation=60,ha='right',fontsize=5.3); ax.set_ylim(1,2); ax.set_ylabel('Median dataset iLISI\n(1 = unmixed, 2 = fully mixed)'); ax.legend(fontsize=5,loc='upper left')
ax.set_title('Dataset mixing within cell types (tumour)'); panel(ax,'d',x=-0.35)
# e harmonized UMAP by dataset
ax=fig.add_subplot(G[1,1]); o=np.random.default_rng(1).permutation(len(h))
ax.scatter(h.umap1.values[o],h.umap2.values[o],s=0.1,c=h.dataset.astype(str).map(DS).values[o],rasterized=True,lw=0)
ax.set_xticks([]);ax.set_yticks([]); ax.set_title('Harmonized atlas, by dataset'); panel(ax,'e',x=-0.1)
from matplotlib.patches import Patch; ax.legend(handles=[Patch(color=DS[k],label=k) for k in ['GSE131907','GSE274934']],fontsize=5,loc='lower left')
# f annotation concordance
ax=fig.add_subplot(G[1,2]); ct=pd.crosstab(h.major_celltype_auto.astype(str),h.celltype_harmonized).reindex(index=cts,columns=cts).fillna(0)
cn=ct.div(ct.sum(1),axis=0); im=ax.imshow(cn.values,cmap='Blues',vmin=0,vmax=1)
for i in range(len(cts)):
    for j in range(len(cts)):
        if cn.iloc[i,j]>=0.01: ax.text(j,i,f'{cn.iloc[i,j]*100:.0f}',ha='center',va='center',fontsize=4.3,color='white' if cn.iloc[i,j]>0.6 else '#222222')
ax.set_xticks(range(len(cts))); ax.set_xticklabels(cts,rotation=60,ha='right',fontsize=5); ax.set_yticks(range(len(cts))); ax.set_yticklabels(cts,fontsize=5)
ax.set_xlabel('Harmonized annotation'); ax.set_ylabel('Original annotation'); ax.set_title('Agreement 97.2% (ARI 0.95)'); panel(ax,'f',x=-0.45)
# g CNV concordance
G2=G[2,:].subgridspec(1,3,width_ratios=[0.8,0.55,1.65],wspace=0.05)
ax=fig.add_subplot(G2[0,0]); g4=CC[CC.dataset=='GSE274934']
ct=pd.crosstab(g4.orig_primary.map({True:'Malignant',False:'Not malignant'}),g4.new_primary.map({True:'Malignant',False:'Not malignant'})).loc[['Malignant','Not malignant'],['Malignant','Not malignant']]
ax.imshow(ct.values/ct.values.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
for i in range(2):
    for j in range(2): ax.text(j,i,f'{ct.iloc[i,j]:,}',ha='center',va='center',fontsize=6,color='white' if ct.iloc[i,j]/ct.iloc[i].sum()>0.6 else '#222222')
ax.set_xticks([0,1]); ax.set_xticklabels(ct.columns); ax.set_yticks([0,1]); ax.set_yticklabels(ct.index); ax.set_xlabel('Harmonized CNV re-analysis'); ax.set_ylabel('Original primary set')
ax.set_title('GSE274934 malignant calls (κ=0.96)'); panel(ax,'g',x=-0.5)
# h key estimates
ax=fig.add_subplot(G2[0,2]); keys=[('rho_deov','Patient ρ, mean-z'),('rho_ucell','Patient ρ, UCell'),('null_mean','Matched-null mean ρ'),('delta_median','Within-patient Δ (×10)'),('qc_median_beta','QC-model β (×10)'),
   ('resid_qc_rho','Residual ρ, dataset+QC'),('resid_full_rho','Residual ρ, + state PCs'),('split_GSE131907_rho','GSE131907 only ρ'),('split_GSE274934_rho','GSE274934 only ρ')]
for i,(k,l) in enumerate(keys):
    f=10 if k in ('delta_median','qc_median_beta') else 1
    ax.scatter(float(ko[k])*f,i,s=22,c='#bdbdbd',label='Original' if i==0 else None,zorder=3); ax.scatter(float(kh[k])*f,i,s=10,c='#1baf7a',label='Harmonized' if i==0 else None,zorder=4)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([l for _,l in keys],fontsize=5.3); ax.invert_yaxis(); ax.axvline(0,color=GREY,lw=0.5,ls='--'); ax.set_xlim(-0.2,1)
ax.text(1.0,0.02,f"Matched-null P: {float(ko.null_p):.3f} vs {float(kh.null_p):.3f}\nBACH1 pan-TF rank: {int(float(ko.bach1_rank))} vs {int(float(kh.bach1_rank))} of 267",transform=ax.transAxes,ha='right',va='bottom',fontsize=5)
ax.legend(fontsize=5,loc='lower left'); ax.set_xlabel('Estimate'); ax.set_title('Key estimates: original vs harmonized feature space'); panel(ax,'h',x=-0.5)
save(fig,'fig/FigureS3')
