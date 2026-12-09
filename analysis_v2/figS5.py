from sty import *
import matplotlib.gridspec as gs, json
from scipy.stats import spearmanr
T=pd.read_csv('res/T_luca_summary.csv'); HR=pd.read_csv('res/T_luca_hallmark_ranking.csv'); L=json.load(open('res/luca_summary.json')); TN=pd.read_csv('res/T_luca_tumour_normal.csv')
cells=pd.read_pickle('res/luca_mal_cells.pkl'); P=pd.read_csv('res/luca_patient_scores.csv')
fig=plt.figure(figsize=(7.2,5.0)); G=gs.GridSpec(2,3,figure=fig,hspace=0.75,wspace=0.75)
ax=fig.add_subplot(G[0,0]); lab=T.scorer.tolist()
ax.bar(np.arange(4)-0.18,T.patient_rho,0.34,color=[METH[s] for s in lab],label='All 80 patients'); ax.bar(np.arange(4)+0.18,T.dataset_centred_rho,0.34,color=[METH[s] for s in lab],alpha=0.45,label='Dataset-centred (78)')
for i,r in T.iterrows(): ax.text(i-0.18,r.patient_rho+0.02,f'{r.patient_rho:.2f}',ha='center',fontsize=4.8)
ax.set_xticks(range(4)); ax.set_xticklabels(lab,fontsize=5.5); ax.set_ylim(0,1); ax.set_ylabel('Patient-level ρ'); ax.legend(fontsize=4.8,loc='upper right'); ax.set_title('Four scorers'); panel(ax,'a',x=-0.3)
ax=fig.add_subplot(G[0,1]); per=[spearmanr(g.ub,g.uh).statistic for _,g in cells.groupby('pid')]; per2=[spearmanr(g.zb,g.zh).statistic for _,g in cells.groupby('pid')]
ax.hist(per,bins=20,color=METH['UCell'],alpha=0.8,label='UCell'); ax.hist(per2,bins=20,color=METH['mean-z'],alpha=0.6,label='mean-z'); ax.axvline(0,color=GREY,lw=0.6,ls='--')
ax.set_xlabel('Within-patient single-cell ρ'); ax.set_ylabel('Patients'); ax.legend(fontsize=5); ax.set_title(f'Within patients: ρ>0 in {int(T.loc[1,"within_n_positive"])}/80 (UCell)',fontsize=6.3); panel(ax,'b',x=-0.3)
ax=fig.add_subplot(G[0,2]); HR['lab']=HR.pathway.str.replace('HALLMARK_','').str.replace('_',' ').str.lower(); hy=HR.pathway=='HALLMARK_HYPOXIA'
ax.scatter(HR.patient_rho[~hy],HR.cell_median_rho[~hy],s=9,c='#9fb7d9',lw=0); ax.scatter(HR.patient_rho[hy],HR.cell_median_rho[hy],s=20,c='#d1495b')
from adjustText import adjust_text
tx=[ax.text(r.patient_rho,r.cell_median_rho,r.lab,fontsize=4.4,color='#d1495b' if r.pathway=='HALLMARK_HYPOXIA' else '#333') for _,r in HR[(HR.patient_rank<=2)|hy].iterrows()]
adjust_text(tx,ax=ax,arrowprops=dict(arrowstyle='-',lw=0.3,color='#777'))
ax.text(0.98,0.03,f'Hypoxia rank: patient {L["hyp_patient_rank"]}/50\ncell level {L["hyp_cell_rank"]}/50',transform=ax.transAxes,ha='right',fontsize=5,color='#d1495b')
ax.set_xlabel('Patient-level ρ (UCell)'); ax.set_ylabel('Median within-patient ρ'); ax.set_title('Hallmark ranking'); panel(ax,'c',x=-0.3)
ax=fig.add_subplot(G[1,0]); w=TN.pivot(index='pid',columns='grp',values='pct').dropna()*100
for p,r in w.iterrows(): ax.plot([0,1],[r.normal_epithelium,r.malignant],'-o',color=DS['LuCA'],ms=2.5,lw=0.5)
ax.set_xticks([0,1]); ax.set_xticklabels(['Normal-adjacent\nepithelium','Malignant']); ax.set_xlim(-0.4,1.4); ax.set_ylabel('BACH1-detected cells (%)')
ax.set_title(f'{L["tn_npos"]}/{L["tn_n"]} higher in malignant, P={L["tn_p"]:.2f}'); panel(ax,'d',x=-0.3)
ax=fig.add_subplot(G[1,1]); ax.scatter(P.logcpm,P.hyp_ucell,s=8,c=DS['LuCA'],lw=0); ax.set_xlabel('Pseudobulk BACH1, log(CPM+1)'); ax.set_ylabel('Hallmark hypoxia (UCell)')
ax.set_title('BACH1 transcript vs hypoxia'); ax.text(0.03,0.97,f'ρ={L["bach1_logcpm_vs_hyp_ucell_rho"]:.2f}, P={L["bach1_logcpm_vs_hyp_ucell_p"]:.3f}',transform=ax.transAxes,va='top',fontsize=5.3); panel(ax,'e',x=-0.3)
ax=fig.add_subplot(G[1,2]); vc=P.ds.value_counts(); ax.barh(range(len(vc)),vc.values,color=DS['LuCA']); ax.set_yticks(range(len(vc))); ax.set_yticklabels([s.replace('_Thienpont','').replace('_',' ') for s in vc.index],fontsize=4.6); ax.invert_yaxis(); ax.set_xlabel('Patients'); ax.set_title('Contributing LuCA datasets'); panel(ax,'f',x=-0.75)
save(fig,'fig/FigureS5')
