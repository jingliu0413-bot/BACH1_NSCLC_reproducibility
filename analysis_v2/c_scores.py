import lib, pandas as pd, numpy as np, time
C,obs,var=lib.load_epi(); X=lib.lognorm(C); lib.genes_idx.update({g:i for i,g in enumerate(var.index.astype(str))})
m=pd.read_pickle('in/rev_mal_obs.pkl'); mi=obs.index.get_indexer(m.index); Xm=X[mi]; Cm=C[mi]
S=lib.sigs(); G=lib.genes_idx
sh={'ALDOA','HMOX1','IL6'}
dor={g:w for g,w in S['DOROTHEA_BACH1_ABC_TF_ACTIVITY'].items() if g in G}
hyp=[g for g in S['HALLMARK_HYPOXIA'] if g in G]
H={}
for l in open('../gs/h.all.v2024.1.Hs.symbols.gmt'):
    f=l.rstrip('\n').split('\t'); H[f[0]]=[g for g in f[2:] if g in G]
state=m.epi_marker_only_broad_class.astype(str).replace({'GSE131907_tS_Epithelial_core':'Epithelial_core','GSE131907_tS_AT2_like':'AT2_like','AT1_like':'Other','Club_secretory':'Other','EMT_stromal_like':'Other'})
sets={'BACH1_pos_deov':[g for g,w in dor.items() if w>0 and g not in sh],'BACH1_neg_deov':[g for g,w in dor.items() if w<0 and g not in sh],
      'BACH1_pos_all':[g for g,w in dor.items() if w>0],'BACH1_neg_all':[g for g,w in dor.items() if w<0],
      'HYPOXIA_deov':[g for g in hyp if g not in sh],'HYPOXIA_all':hyp}
for k in ['CURATED_NRF2_ANTIOXIDANT_RESPONSE','HALLMARK_GLYCOLYSIS','HALLMARK_HEME_METABOLISM','HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY','HALLMARK_OXIDATIVE_PHOSPHORYLATION','HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION']:
    sets[k]=[g for g in S[k] if g in G]
sets['HALLMARK_G2M_CHECKPOINT']=H['HALLMARK_G2M_CHECKPOINT']
bt=set(dor)
for k,v in H.items(): sets['H|'+k]=[g for g in v if g not in bt]   # hallmark with BACH1 targets removed
t=time.time(); U=lib.ucell_multi(Xm,sets); print('ucell',time.time()-t,flush=True)
U.index=m.index
U['UCELL_BACH1_DOROTHEA_deov']=U.BACH1_pos_deov; U['UCELL_BACH1_DOROTHEA_deov_signed']=U.BACH1_pos_deov-U.BACH1_neg_deov
U['UCELL_BACH1_DOROTHEA_all']=U.BACH1_pos_all
U.to_pickle('res/mal_ucell.pkl')
# mean-z for same
d2={g:w for g,w in dor.items() if g not in sh}
Z=pd.DataFrame(index=m.index)
Z['MZ_BACH1_DOROTHEA_deov']=lib.mean_z(Xm,list(d2),list(d2.values())); Z['MZ_HYPOXIA_deov']=lib.mean_z(Xm,sets['HYPOXIA_deov'])
Z['MZ_BACH1_DOROTHEA_all']=lib.mean_z(Xm,list(dor),list(dor.values())); Z['MZ_HYPOXIA_all']=lib.mean_z(Xm,hyp)
for k,v in H.items(): Z['H|'+k]=lib.mean_z(Xm,v)
Z.to_pickle('res/mal_meanz.pkl')
meta=pd.DataFrame({'patient':m.patient.astype(str).values,'dataset':m.dataset.astype(str).values,'state':state.values,'BACH1':np.asarray(Xm[:,G['BACH1']].todense()).ravel(),
   'BACH1_counts':np.asarray(Cm[:,G['BACH1']].todense()).ravel(),'total_counts':np.asarray(Cm.sum(1)).ravel(),'n_genes':np.diff(Cm.indptr),'pct_mt':m.pct_counts_mt.values},index=m.index)
meta.to_pickle('res/mal_meta.pkl'); print(meta.state.value_counts())
# patient-level gene z means for linear set scoring (all expressed genes)
expd=np.asarray((Cm>0).mean(0)).ravel()>=0.01
keep=np.where(expd)[0]; Xk=Xm[:,keep].toarray()
mu=Xk.mean(0); sd=Xk.std(0); ok=sd>0; Zk=(Xk[:,ok]-mu[ok])/sd[ok]
pz=pd.DataFrame(Zk,index=m.index).groupby(meta.patient.values).mean(); pz.columns=var.index[keep][ok]
pz.to_pickle('res/patient_gene_zmeans.pkl'); print(pz.shape)
