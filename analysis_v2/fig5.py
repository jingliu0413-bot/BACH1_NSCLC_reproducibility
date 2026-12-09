from sty import *
import matplotlib.gridspec as gs
X='../submission/Supplementary_Table.xlsx'
F=pd.read_excel(X,'S4F_attenuation'); W=pd.read_excel(X,'S4G_within_state'); W=W.dropna(subset=['spearman_rho']); St=pd.read_csv('res/T_state_ucell_summary.csv',index_col=0)
m=pd.read_pickle('in/rev_mal_obs.pkl'); M=pd.read_pickle('res/mal_meta.pkl')
print(F.to_string()); print(W.to_string())
fig=plt.figure(figsize=(7.2,5.6)); G=gs.GridSpec(2,2,figure=fig,hspace=0.6,wspace=0.95,width_ratios=[1,1.25])
ax=fig.add_subplot(G[0,0])
for s in ['AT2_like','Epithelial_core','Proliferative','Stress_AP1','Ciliated','Other']:
    k=M.state==s; ax.scatter(m.umap1[k.values],m.umap2[k.values],s=0.4,c=STATE[s],rasterized=True,lw=0,label=f'{STATE_LAB[s]} ({k.sum():,})')
ax.legend(markerscale=7,fontsize=5,loc='upper left',bbox_to_anchor=(0,-0.02),ncol=2,columnspacing=0.5,handletextpad=0.1); ax.set_xticks([]);ax.set_yticks([]);ax.set_ylabel('UMAP 2'); ax.set_title('Malignant epithelial states'); panel(ax,'a',x=-0.1)
ax=fig.add_subplot(G[0,1]); order=['Stress_AP1','Ciliated','Epithelial_core','Proliferative','AT2_like','Other']
cols=['BACH1 detected','DoRothEA BACH1','Hypoxia','Glycolysis','NRF2/oxidative','Heme metabolism','ROS pathway','OXPHOS','EMT','G2M checkpoint']
S=St.loc[order,cols]; Zs=(S-S.mean())/S.std()
im=ax.imshow(Zs.values,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
ax.set_xticks(range(len(cols))); ax.set_xticklabels(['BACH1\ndetected (%)']+cols[1:],rotation=55,ha='right',fontsize=5.3)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f'{STATE_LAB[s]}\n{int(St.loc[s,"n_cells"]):,} cells, {int(St.loc[s,"n_patients"])} pts' for s in order],fontsize=5.0)
for i in range(len(order)):
    for j in range(len(cols)):
        v=S.iloc[i,j]; ax.text(j,i,f'{v*100:.0f}' if j==0 else f'{v:.3f}',ha='center',va='center',fontsize=3.9,color='white' if abs(Zs.iloc[i,j])>1.3 else '#222222')
ax.axvline(0.5,color='black',lw=0.8); ax.set_title('State programme scores (UCell means; colour: column z-score)')
cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.02); cb.set_label('Column z',fontsize=5.5); cb.ax.tick_params(labelsize=5); panel(ax,'b',x=-0.32)
ax=fig.add_subplot(G[1,0]); F=F.iloc[::-1].reset_index(drop=True)
labs={'original':'Original scores','shared':'Shared genes removed'}
for i,r in F.iterrows():
    ax.plot([r.ci_low,r.ci_high],[i,i],color=INK,lw=0.8); ax.scatter(r.rho,i,s=18,c=INK,zorder=3)
    ax.text(1.03,i+0.28,f'ρ={r.rho:.2f}, P={r.p_value:.2g}\nn={int(r.n_patients)}',transform=ax.get_yaxis_transform(),fontsize=4.6,va='center')
ax.set_yticks(range(len(F))); ax.set_yticklabels(['Original scores','Shared genes removed','Dataset + QC\nresidualized','+ state-composition PCs','Full model,\n≥20-cell patients'][::-1],fontsize=5); ax.axvline(0,color=GREY,lw=0.6,ls='--'); ax.set_xlim(-1,1)
ax.set_xlabel('Spearman ρ (95% CI)'); ax.set_title('Patient-level attenuation'); panel(ax,'c',x=-0.45)
ax=fig.add_subplot(G[1,1]); W=W.iloc[::-1].reset_index(drop=True)
for i,r in W.iterrows():
    ax.plot([r.ci_low,r.ci_high],[i,i],color='#2a78d6',lw=0.8); ax.scatter(r.spearman_rho,i,s=18,c='#2a78d6',zorder=3)
    hp=[c for c in W.columns if 'holm' in c.lower()]; lab=f'ρ={r.spearman_rho:.2f}, n={int(r.n_patient_state_units)}'+(f', Holm P={r[hp[0]]:.3g}' if hp and pd.notna(r[hp[0]]) else '')
    ax.text(1.03,i,lab,transform=ax.get_yaxis_transform(),fontsize=4.8,va='center')
ax.set_yticks(range(len(W))); ax.set_yticklabels([STATE_LAB.get(s,s) for s in W.state],fontsize=5.5); ax.axvline(0,color=GREY,lw=0.6,ls='--'); ax.set_xlim(-1,1)
ax.set_xlabel('Within-state patient-level ρ (95% CI)'); ax.set_title('Within-state association'); panel(ax,'d',x=-0.25)
save(fig,'fig/Figure5')
