from sty import *
import matplotlib.gridspec as gs, os
from scipy.stats import spearmanr
TF=pd.read_csv('in/dorothea_all_tf_hypoxia_contextual_benchmark.csv'); CS=pd.read_csv('in/scrna_cohort_split_dorothea_hypoxia_correlations.csv')
TS=pd.read_csv('in/tcga_luad_lusc_bach1_hypoxia_patient_scores.csv'); TM=pd.read_csv('in/tcga_bach1_hypoxia_adjusted_models.csv')
LU=pd.read_csv('res/luca_patient_scores.csv') if os.path.exists('res/luca_patient_scores.csv') else None
fig=plt.figure(figsize=(7.2,5.6)); G=gs.GridSpec(2,3,figure=fig,hspace=0.6,wspace=0.95)
ax=fig.add_subplot(G[0,0]); top=TF.sort_values('rank_by_rho_desc').head(10).tf.tolist(); sel=top+[t for t in ['EPAS1','HIF1A','FOS','NFE2L2','ATF4','JUN','MYC'] if t not in top]
d=TF.set_index('tf').loc[sel].reset_index()
for i,r in d.iterrows():
    c='#d1495b' if r.tf=='BACH1' else ('#2a78d6' if r.tf in ('EPAS1','HIF1A') else '#555555')
    ax.plot([r.ci_low,r.ci_high],[i,i],color=c,lw=0.7); ax.scatter(r.spearman_rho_with_hypoxia,i,s=12,c=c,zorder=3)
ax.set_yticks(range(len(d))); ax.set_yticklabels([f'{t} ({int(k)})' for t,k in zip(d.tf,d.rank_by_rho_desc)],fontsize=5); ax.invert_yaxis(); ax.axvline(0,color=GREY,lw=0.5,ls='--')
ax.set_xlabel('Patient-level ρ with hypoxia'); ax.set_title('267 DoRothEA regulons (rank)'); panel(ax,'a',x=-0.45)
ax=fig.add_subplot(G[0,1]); rows=[(r.dataset,r.n_patients,r.rho,r.ci_low,r.ci_high,r.p_value) for r in CS.itertuples()]
if LU is not None:
    import json; L=json.load(open('res/luca_summary.json')); rows.append(('LuCA (independent)',L['n_patients'],L['rho_meanz'],L['ci_low'],L['ci_high'],L['p_meanz']))
for i,(n,k,r,lo,hi,p) in enumerate(rows):
    col={'All patients':INK,'GSE131907':DS['GSE131907'],'GSE274934':DS['GSE274934']}.get(n,DS['LuCA'])
    ax.plot([lo,hi],[i,i],color=col,lw=0.9); ax.scatter(r,i,s=18,c=col,zorder=3); ax.text(r,i-0.22,f'ρ={r:.2f}, P={p:.2g}',fontsize=4.8,ha='center',va='bottom')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f'{n}\n(n={k})' for n,k,*_ in rows],fontsize=5.3); ax.invert_yaxis(); ax.axvline(0,color=GREY,lw=0.5,ls='--'); ax.set_xlim(-1,1)
ax.set_xlabel('Patient-level ρ (95% CI)'); ax.set_title('Cohort-stratified and external'); panel(ax,'b',x=-0.45)
ax=fig.add_subplot(G[0,2])
if LU is not None:
    ax.scatter(LU.bach1_meanz,LU.hyp_meanz,s=9,c=DS['LuCA'],lw=0,alpha=0.8); r=spearmanr(LU.bach1_meanz,LU.hyp_meanz)
    ax.text(0.03,0.97,f'ρ={r.statistic:.2f}, P={r.pvalue:.1e}\nn={len(LU)} patients',transform=ax.transAxes,va='top',fontsize=5.3)
    ax.set_xlabel('DoRothEA BACH1 (mean-z)\nshared genes removed'); ax.set_ylabel('Hallmark hypoxia (mean-z)'); ax.set_title('LuCA malignant cells, patient level')
else: ax.text(0.5,0.5,'LuCA pending',ha='center')
panel(ax,'c',x=-0.35)
ax=fig.add_subplot(G[1,0:2]); T=TS.copy()
for c in ['DOROTHEA_BACH1_ABC_TF_ACTIVITY_NO_HYPOXIA_OVERLAP__mean_z','HALLMARK_HYPOXIA_NO_DOROTHEA_OVERLAP__mean_z']: T[c+'_z']=T.groupby('cohort')[c].transform(lambda x:(x-x.mean())/x.std())
cc={'LUAD':'#2a78d6','LUSC':'#eb6834'}
for k,g in T.groupby('cohort'): ax.scatter(g.iloc[:,-2],g.iloc[:,-1],s=3,c=cc[k],lw=0,alpha=0.6,label=f'{k} (n={len(g)})',rasterized=True)
x=T.iloc[:,-2];y=T.iloc[:,-1]; b=np.polyfit(x,y,1); xs=np.linspace(x.min(),x.max(),10); ax.plot(xs,b[0]*xs+b[1],color=INK,lw=0.8)
ax.text(0.02,0.97,f'Combined ρ=0.307 (Holm P=2.8e-23); LUAD 0.396; LUSC 0.224\nn=1,017 primary tumours',transform=ax.transAxes,va='top',fontsize=5.3)
ax.set_xlabel('DoRothEA BACH1 score (within-cohort z)'); ax.set_ylabel('Hallmark hypoxia (within-cohort z)'); ax.legend(fontsize=5,loc='lower right',markerscale=3); ax.set_title('TCGA-LUAD/LUSC'); panel(ax,'d',x=-0.12)
ax=fig.add_subplot(G[1,2]); keep=['combined_deoverlap_cohort_stage_smoking','combined_deoverlap_cohort_stage','LUAD_deoverlap_purity_stage_smoking','LUAD_deoverlap_purity_stage','LUSC_deoverlap_stage_smoking','LUSC_deoverlap_stage']
lab=['Combined: cohort+stage+smoking','Combined: cohort+stage','LUAD: purity+stage+smoking','LUAD: purity+stage','LUSC: stage+smoking','LUSC: stage']
m=TM.set_index('model').loc[keep]
for i,(k,r) in enumerate(m.iterrows()): ax.plot([r.ci_low,r.ci_high],[i,i],color=INK,lw=0.8); ax.scatter(r.beta,i,s=14,c=INK,zorder=3); ax.text(0.62,i,f'n={int(r.n_patients)}',fontsize=4.8,va='center')
ax.set_yticks(range(len(keep))); ax.set_yticklabels(lab,fontsize=5); ax.invert_yaxis(); ax.axvline(0,color=GREY,lw=0.5,ls='--'); ax.set_xlim(0,0.75)
ax.set_xlabel('Standardized β (95% CI)'); ax.set_title('Adjusted TCGA models'); panel(ax,'e',x=-0.95)
save(fig,'fig/Figure6')
