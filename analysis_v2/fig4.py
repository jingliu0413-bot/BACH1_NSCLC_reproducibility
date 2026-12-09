from sty import *
import matplotlib.gridspec as gs
from scipy.stats import spearmanr
H=pd.read_csv('res/T_hallmark_ranking_bach1.csv'); O=pd.read_csv('res/T_msigdb_collections_ranking_bach1_patient_level.csv')
D=pd.read_csv('res/T_equal_cells_per_patient_downsampling_iterations.csv'); TH=pd.read_csv('res/T_depth_matched_thinning_scorers.csv'); SC=pd.read_csv('res/T_scorer_comparison_bach1_hypoxia.csv')
PP=pd.read_csv('res/T_patient_level_bach1_expression_scores.csv'); PART=pd.read_csv('res/T_bach1_expression_partial_within_patient.csv')
fig=plt.figure(figsize=(7.2,6.3)); G=gs.GridSpec(2,3,figure=fig,hspace=0.62,wspace=0.7)
# a hallmark ranking UCell
ax=fig.add_subplot(G[0,0]); h=H[H.method=='UCell'].copy(); h['lab']=h.pathway.str.replace('HALLMARK_','').str.replace('_',' ').str.lower()
hy=h.pathway=='HALLMARK_HYPOXIA'
ax.scatter(h.patient_rho[~hy],h.cell_within_patient_median_rho[~hy],s=10,c='#9fb7d9',lw=0); ax.scatter(h.patient_rho[hy],h.cell_within_patient_median_rho[hy],s=22,c='#d1495b',lw=0)
from adjustText import adjust_text
txt=[ax.text(r.patient_rho,r.cell_within_patient_median_rho,r.lab,fontsize=4.6,color='#d1495b' if r.pathway=='HALLMARK_HYPOXIA' else '#333333') for _,r in h[(h.patient_rank<=3)|(h.cell_rank<=2)|hy].iterrows()]
adjust_text(txt,ax=ax,arrowprops=dict(arrowstyle='-',lw=0.3,color='#777777'),expand=(1.3,1.6))
r=h[hy].iloc[0]; ax.text(0.98,0.03,f'Hypoxia rank: patient {int(r.patient_rank)}/50\ncell level {int(r.cell_rank)}/50',transform=ax.transAxes,va='bottom',ha='right',fontsize=5.2,color='#d1495b')
ax.set_xlabel('Patient-level ρ with DoRothEA BACH1\n(UCell, n=16)'); ax.set_ylabel('Median within-patient\ncell-level ρ (n=14)'); ax.set_title('50 Hallmark pathways'); panel(ax,'a',x=-0.32)
# b other collections
ax=fig.add_subplot(G[0,1:3]); cols=['Hallmark','KEGG','REACTOME','WIKIPATHWAYS','BIOCARTA','PID','GO_BP']
pat='HYPOX|HIF1|HIF2|HIF_|RESPONSE_TO_OXYGEN'
for i,c in enumerate(cols):
    o=O[O.collection==c]; y=o.patient_rho.values
    vp=ax.violinplot([y],positions=[i],widths=0.75,showextrema=False); [b.set_facecolor('#d9e4f2') or b.set_alpha(1) for b in vp['bodies']]
    hh=o[o.gene_set.str.contains(pat)]
    ax.scatter(np.full(len(hh),i),hh.patient_rho,s=9,c='#d1495b',lw=0,zorder=3)
    ax.text(i,1.05,f'n={len(o)}',ha='center',fontsize=4.8)
    if len(hh): b=hh.sort_values('rank').iloc[0]; ax.text(i+0.12,b.patient_rho,f'top {b["rank"]/len(o)*100:.0f}%',fontsize=4.5,va='center',color='#d1495b')
ax.set_xticks(range(len(cols))); ax.set_xticklabels(['Hallmark','KEGG','Reactome','WikiPathways','BioCarta','PID','GO BP'],fontsize=5.5); ax.set_ylim(-1,1.12)
ax.set_ylabel('Patient-level ρ with DoRothEA BACH1\n(mean-z, overlap removed)'); ax.axhline(0,color=GREY,lw=0.5,ls='--')
ax.set_title('MSigDB collections (red: hypoxia/HIF/oxygen-response sets; label: best rank)'); panel(ax,'b',x=-0.14)
ax.text(1,0.35,'no hypoxia set',ha='center',fontsize=4.5,color='#888888')
# c equal cells downsampling
ax=fig.add_subplot(G[1,0])
for j,(meth,col) in enumerate([('mean-z','rho_meanz'),('UCell','rho_ucell')]):
    data=[D[D.n_cells_per_patient==n][col] for n in [30,50,100]]
    bp=ax.boxplot(data,positions=np.arange(3)+(-0.18 if j==0 else 0.18),widths=0.3,patch_artist=True,showfliers=False,medianprops=dict(color=INK,lw=0.8),whiskerprops=dict(lw=0.6),capprops=dict(lw=0.6))
    [b.set(facecolor=METH[meth],alpha=0.75,lw=0.5) for b in bp['boxes']]
ax.axhline(0,color=GREY,lw=0.5,ls='--'); ax.set_xticks(range(3)); ax.set_xticklabels(['30\n(13 pts)','50\n(13 pts)','100\n(12 pts)']); ax.set_ylim(-0.1,1)
ax.set_xlabel('Cells sampled per patient (500 draws)'); ax.set_ylabel('Patient-level ρ'); ax.set_title('Equal cells per patient')
from matplotlib.patches import Patch; ax.legend(handles=[Patch(color=METH[m],label=m) for m in ['mean-z','UCell']],loc='lower right',fontsize=5); panel(ax,'c',x=-0.32)
# d depth-matched scorers
ax=fig.add_subplot(G[1,1]); sc=['meanz','ucell','scanpy','aucell']; lab={'meanz':'mean-z','ucell':'UCell','scanpy':'scanpy','aucell':'AUCell'}
full=SC.set_index('scorer').patient_rho
for i,s in enumerate(sc):
    vals=[full[s]]+[TH[(TH.scorer==s)&(TH.target_umis==t)].patient_rho.iloc[0] for t in [3000,1500]]
    ax.plot([0,1,2],vals,'-o',color=METH[lab[s]],ms=3.5,lw=0.9,label=lab[s])
ax.set_xticks([0,1,2]); ax.set_xticklabels(['All UMIs\n(16 pts)','3,000 UMIs\n(13 pts)','1,500 UMIs\n(14 pts)']); ax.set_ylim(0,1); ax.set_ylabel('Patient-level ρ')
ax.set_title('Depth-matched counts, four scorers'); ax.legend(fontsize=5,loc='lower left'); panel(ax,'d',x=-0.32)
# e BACH1 expression on x-axis
ax=fig.add_subplot(G[1,2]); r=spearmanr(PP.logcpm,PP.hu)
dsm={p:('GSE274934' if p.startswith('AL') else 'GSE131907') for p in PP.p}
ax.scatter(PP.logcpm,PP.hu,c=[DS[dsm[p]] for p in PP.p],s=16,edgecolors='white',lw=0.4)
pr=PART[(PART.x=='log-normalised BACH1')&(PART.y.str.contains('hypoxia'))].iloc[0]
ax.text(0.03,0.97,f'Patient level: ρ={r.statistic:.2f}, P={r.pvalue:.2f}\nWithin patients (depth-adjusted):\nmedian partial ρ={pr.median_rho:.2f}, {int(pr.n_positive)}/14 >0, P={pr.wilcoxon_p:.3f}',transform=ax.transAxes,va='top',fontsize=4.7,bbox=dict(fc='white',ec='none',alpha=0.85,pad=0.4)); ax.set_ylim(0.135,0.205)
ax.set_xlabel('Pseudobulk BACH1, log(CPM+1)'); ax.set_ylabel('Hallmark hypoxia (UCell)'); ax.set_title('BACH1 transcript level vs hypoxia'); panel(ax,'e',x=-0.32)
save(fig,'fig/Figure4')
