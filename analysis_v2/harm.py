import pandas as pd, numpy as np, scipy.sparse as sp, pyreadr
def approved_map():
    t=list(pyreadr.read_r('../gs/hgnc.table.rda').values())[0]
    t=t.dropna(); t=t[t['Approved.Symbol']!='']
    # symbols that are themselves approved map to themselves
    appr=set(t['Approved.Symbol']); mp=dict(zip(t.Symbol,t['Approved.Symbol']))
    for a in appr: mp[a]=a
    return mp
def harmonize(C, genes, g1, g2):
    """C: cells x genes counts (outer-joined symbols). Map each symbol to HGNC-approved symbol (HGNChelper table),
    sum columns that map to the same approved symbol, keep only approved symbols present in BOTH source references."""
    mp=approved_map()
    ap=np.array([mp.get(g,g) for g in genes]); a1={mp.get(g,g) for g in g1}; a2={mp.get(g,g) for g in g2}
    shared=a1&a2
    keep=np.array([a in shared for a in ap])
    ug=sorted(set(ap[keep])); pos={g:i for i,g in enumerate(ug)}
    cols=np.where(keep)[0]
    T=sp.csr_matrix((np.ones(len(cols),np.float32),(cols,[pos[a] for a in ap[keep]])),shape=(len(genes),len(ug)))
    return (C@T).tocsr(), np.array(ug), dict(n_input=len(genes),n_shared_approved=len(ug),n_merged_pairs=int(len(cols)-len(ug)),n_dropped=int((~keep).sum()))
