from sty import *
import matplotlib.gridspec as gs
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
M=pd.read_pickle('res/mal_meta.pkl'); U=pd.read_pickle('res/mal_ucell.pkl'); Z=pd.read_pickle('res/mal_meanz.pkl')
S=pd.read_csv('in/external_bach1_activity_scores_by_cell.csv.gz',index_col=0).loc[M.index]
det=(M.BACH1>0)
fig=plt.figure(figsize=(7.2,6.2)); G=gs.GridSpec(2,3,figure=fig,hspace=0.6,wspace=0.55)
# a detection per patient
ax=fig.add_subplot(G[0,0]); q=pd.DataFrame({'p':M.patient,'ds':M.dataset,'d':det}).groupby(['ds','p']).agg(f=('d','mean'),n=('d','size')).reset_index().sort_values(['ds','f'])
ax.bar(range(len(q)),q.f*100,color=[DS[d] for d in q.ds],width=0.75,lw=0)
for i,r in enumerate(q.itertuples()): ax.text(i,r.f*100+0.8,f'{r.n:,}',rotation=90,ha='center',va='bottom',fontsize=4.3,color='#555555')
ax.set_xticks(range(len(q))); ax.set_xticklabels(q.p,rotation=90,fontsize=4.8); ax.set_ylabel('BACH1-detected malignant cells (%)'); ax.set_ylim(0,58)
ax.set_title('Detection by patient (numbers: cells)'); from matplotlib.patches import Patch; ax.legend(handles=[Patch(color=DS[k],label=k) for k in ['GSE131907','GSE274934']],loc='upper left',fontsize=5); panel(ax,'a',x=-0.3)
# b within-patient deltas
ax=fig.add_subplot(G[0,1:3])
scores=[('DoRothEA mean-z',S['DOROTHEA_BACH1_ABC_TF_ACTIVITY__mean_z']),('DoRothEA mean-z,\nshared genes removed',Z.MZ_BACH1_DOROTHEA_deov),('Lung effector mean-z',S['LITERATURE_LUNG_BACH1_EFFECTOR_ACTIVITY__mean_z']),
        ('CollecTRI mean-z',S['COLLECTRI_BACH1_TF_ACTIVITY__mean_z']),('Klenja-Skudrinja\ninverse mean-z',S['KLENJA2025_BACH1_INVERSE_ACTIVITY__mean_z']),('DoRothEA UCell,\nshared genes removed',U.UCELL_BACH1_DOROTHEA_deov)]
rows=[]
for i,(nm,s) in enumerate(scores):
    ok=s.notna(); dl=pd.Series([s[(M.patient==p)&det&ok].mean()-s[(M.patient==p)&~det&ok].mean() for p in M.patient.unique() if ((M.patient==p)&det&ok).sum()>=1 and ((M.patient==p)&~det&ok).sum()>=1])
    if 'UCell' in nm: dl=dl/s.std()*1.0  # express UCell in SD units for display
    rows.append((nm,dl,wilcoxon(dl).pvalue))
holm=[0.00030517578125,0.00030517578125,0.00128173828125,0.0511474609375,0.5015869140625]  # published five-score Holm family (figure2c_within_patient_score_comparison_holm_family.csv)
for i,(nm,dl,p) in enumerate(rows):
    y=i; ax.scatter(dl,np.full(len(dl),y)+np.random.default_rng(i).uniform(-0.15,0.15,len(dl)),s=8,c=METH['UCell'] if 'UCell' in nm else METH['mean-z'],lw=0,alpha=0.85)
    ax.plot([dl.median()]*2,[y-0.3,y+0.3],color=INK,lw=1.2)
    lab=f'n={len(dl) if i!=4 else 14}, {int((dl>0).sum())} positive, '+(f'Holm P={holm[i]:.2g}' if i<5 else f'P={p:.2g} (SD units)')
    ax.text(1.01,y,lab,transform=ax.get_yaxis_transform(),fontsize=5,va='center')
ax.axvline(0,color=GREY,lw=0.6,ls='--'); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=5.5); ax.invert_yaxis()
ax.set_xlabel('Within-patient difference, BACH1-detected − undetected'); ax.set_title('External BACH1 scores in BACH1-detected cells'); panel(ax,'b',x=-0.25)
# c,d patient level scatter
P=pd.DataFrame({'p':M.patient,'ds':M.dataset,'zb':Z.MZ_BACH1_DOROTHEA_deov,'zh':Z.MZ_HYPOXIA_deov,'ub':U.UCELL_BACH1_DOROTHEA_deov,'uh':U.HYPOXIA_deov}).groupby(['p','ds']).mean().reset_index()
for k,(x,y,ttl,xl,yl,let) in enumerate([('zb','zh','Patient level, mean-z','DoRothEA BACH1 (mean-z)','Hallmark hypoxia (mean-z)','c'),('ub','uh','Patient level, UCell','DoRothEA BACH1 (UCell)','Hallmark hypoxia (UCell)','d')]):
    ax=fig.add_subplot(G[1,k]); ax.scatter(P[x],P[y],c=[DS[d] for d in P.ds],s=16,edgecolors='white',lw=0.4)
    r=spearmanr(P[x],P[y]); ax.text(0.04,0.96,f'ρ={r.statistic:.3f}\nP={r.pvalue:.1e}\nn=16 patients',transform=ax.transAxes,va='top',fontsize=5.5)
    ax.set_xlabel(xl+'\nshared genes removed'); ax.set_ylabel(yl); ax.set_title(ttl); panel(ax,let,x=-0.3)
# e cell level within-patient
ax=fig.add_subplot(G[1,2]); W=pd.read_csv('res/T_bach1_hypoxia_within_patient_cell_level.csv')
order=W[W.method=='UCell'].sort_values('rho').patient.tolist()
for meth,off in [('mean-z',0.15),('UCell',-0.15)]:
    w=W[W.method==meth].set_index('patient').loc[order]
    ax.scatter(w.rho,np.arange(len(w))+off,s=np.clip(w.n_cells/40,4,40),c=METH[meth],lw=0,label=meth,alpha=0.9)
ax.axvline(0,color=GREY,lw=0.6,ls='--'); ax.set_yticks(range(len(order))); ax.set_yticklabels(order,fontsize=4.8)
T=pd.read_csv('res/T_bach1_hypoxia_patient_vs_cell_level.csv')
lu=T[(T.method=='UCell')&T.level.str.contains('LMM')].iloc[0]; lz=T[(T.method=='mean-z')&T.level.str.contains('LMM')].iloc[0]
ax.set_xlabel('Within-patient cell-level Spearman ρ\n(DoRothEA BACH1 vs hypoxia)'); ax.legend(loc='upper left',fontsize=5,markerscale=0.8)
ax.set_title('Cell level, within patients'); ax.text(0.03,0.02,f'14/14 patients ρ>0 (both scorers)\nLMM β: UCell {lu.rho:.2f}, mean-z {lz.rho:.2f}',transform=ax.transAxes,fontsize=4.8,va='bottom',bbox=dict(fc='white',ec='none',pad=0.5))
ax.set_xlim(-0.2,1); panel(ax,'e',x=-0.3)
save(fig,'fig/Figure3')
print([(r[0],len(r[1]),r[1].median(),h) for r,h in zip(rows,list(holm)+[None])])
