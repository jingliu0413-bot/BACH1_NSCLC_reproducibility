# Gene coordinate table for CNV inference (o_cnv_harm.py) from the GENCODE v44 primary annotation.
# Usage: python gencode_gene_table.py gencode.v44.annotation.gtf.gz
import gzip, re, sys, pandas as pd
from _paths import O
rows=[]
with gzip.open(sys.argv[1],'rt') as f:
    for l in f:
        if l.startswith('#'): continue
        x=l.split('\t')
        if x[2]!='gene': continue
        a=dict(re.findall(r'(\S+) "([^"]*)"',x[8]))
        rows.append((a['gene_name'],a['gene_id'].split('.')[0],a['gene_type'],x[0],int(x[3]),int(x[4])))
pd.DataFrame(rows,columns=['gene_name','gene_id','gene_type','chromosome','start','end']).to_csv(O+'/rev_gencode44_genes.csv',index=False)
