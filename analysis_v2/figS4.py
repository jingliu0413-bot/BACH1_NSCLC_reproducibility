from sty import *
import matplotlib.gridspec as gs
from scipy.stats import spearmanr
nul=np.load('res/null_original.npy'); MR=pd.read_csv('res/T_ucell_maxrank_sensitivity.csv'); TH=pd.read_csv('res/T_depth_matched_thinning_scorers.csv')
Z=pd.read_pickle('res/mal_meanz.pkl'); M=pd.read_pickle('res/mal_meta.pkl'); U=pd.read_pickle('res/mal_ucell.pkl')
fig=plt.figure(figsize=(7.2,4.6)); G=gs.GridSpec(2,3,figure=fig,hspace=0.75,wspace=0.6)
ax=fig.add_subplot(G[0,0]); ax.hist(nul,bins=40,color='#9fb7d9'); ax.axvline(0.868,color='#d1495b',lw=1.2)
ax.text(0.03,0.97,f'observed ρ=0.868\nnull mean {nul.mean():.3f}\nempirical P={(np.sum(nul>=0.8676)+1)/1001:.3f}',transform=ax.transAxes,va='top',fontsize=5.2)
ax.set_xlabel('Patient-level ρ, matched random set vs hypoxia'); ax.set_ylabel('Permutations'); ax.set_title('Matched-gene null'); panel(ax,'a',x=-0.3)
ax=fig.add_subplot(G[0,1]); P=pd.DataFrame({'p':M.patient,'b':Z.MZ_BACH1_DOROTHEA_deov,'h':Z.MZ_HYPOXIA_deov,'b0':Z.MZ_BACH1_DOROTHEA_all,'h0':Z.MZ_HYPOXIA_all}).groupby('p').mean()
for j,(x,y,l) in enumerate([('b0','h0','Original'),('b','h','Shared genes removed')]):
    lo=[spearmanr(P.drop(p)[x],P.drop(p)[y]).statistic for p in P.index]
    ax.plot([min(lo),max(lo)],[j,j],color=INK,lw=1); ax.scatter(spearmanr(P[x],P[y]).statistic,j,s=18,c=INK); ax.text(max(lo)+0.005,j,f'{min(lo):.3f}–{max(lo):.3f}',va='center',fontsize=5)
ax.set_yticks([0,1]); ax.set_yticklabels(['Original','Shared genes\nremoved']); ax.set_ylim(-0.6,1.6); ax.set_xlim(0.8,0.97); ax.set_xlabel('Spearman ρ (line: leave-one-patient-out range)'); ax.set_title('Leave-one-patient-out'); panel(ax,'b',x=-0.35)
ax=fig.add_subplot(G[0,2]); ax.plot(MR.maxRank,MR.patient_rho,'-o',color=METH['UCell'],ms=3.5); ax.set_xticks(MR.maxRank); ax.set_ylim(0,1)
ax.set_xlabel('UCell maxRank'); ax.set_ylabel('Patient-level ρ'); ax.set_title('UCell rank cap'); panel(ax,'c',x=-0.3)
ax=fig.add_subplot(G[1,0]); sp=U.UCELL_BACH1_DOROTHEA_deov_signed; PP=pd.DataFrame({'p':M.patient,'pos':U.BACH1_pos_deov,'neg':U.BACH1_neg_deov,'h':U.HYPOXIA_deov}).groupby('p').mean()
for i,(c,l) in enumerate([('pos','80 activating targets'),('neg','NQO1 (single repressed target)')]):
    r=spearmanr(PP[c],PP.h); ax.bar(i,r.statistic,color=['#2a78d6','#bdbdbd'][i],width=0.6); ax.text(i,r.statistic+(0.03 if r.statistic>0 else -0.08),f'P={r.pvalue:.2g}',ha='center',fontsize=5)
r=spearmanr(PP.pos-PP.neg,PP.h); ax.bar(2,r.statistic,color='#d1495b',width=0.6); ax.text(2,r.statistic-0.08,f'P={r.pvalue:.2g}',ha='center',fontsize=5)
ax.set_xticks(range(3)); ax.set_xticklabels(['Activating\ntargets','NQO1\nonly','Signed\n(pos − neg)'],fontsize=5.3); ax.axhline(0,color=GREY,lw=0.5); ax.set_ylim(-0.5,1); ax.set_ylabel('Patient-level ρ with hypoxia')
ax.set_title('UCell sign handling'); panel(ax,'d',x=-0.3)
ax=fig.add_subplot(G[1,1:3]); sc=['meanz','ucell','scanpy','aucell']; lab={'meanz':'mean-z','ucell':'UCell','scanpy':'scanpy','aucell':'AUCell'}
for k,t in enumerate([3000,1500]):
    d=TH[TH.target_umis==t].set_index('scorer')
    x=np.arange(4)+k*5
    ax.bar(x,[d.loc[s,'within_median_rho'] for s in sc],color=[METH[lab[s]] for s in sc],width=0.7)
    for xi,s in zip(x,sc): ax.text(xi,d.loc[s,'within_median_rho']+0.01,f"{int(d.loc[s,'within_n_pos'])}/{int(d.loc[s,'n_patients'])}",ha='center',fontsize=4.8)
    ax.text(1.5+k*5,-0.07,f'{t:,} UMIs per cell',ha='center',fontsize=5.5)
ax.set_xticks([]); ax.set_ylim(-0.1,0.35); ax.set_ylabel('Median within-patient ρ'); ax.spines['bottom'].set_position(('data',0))
from matplotlib.patches import Patch; ax.legend(handles=[Patch(color=METH[lab[s]],label=lab[s]) for s in sc],fontsize=5,ncol=4,loc='upper center')
ax.set_title('Cell-level association after depth matching (labels: patients with ρ>0)'); panel(ax,'e',x=-0.12)
save(fig,'fig/FigureS4')
