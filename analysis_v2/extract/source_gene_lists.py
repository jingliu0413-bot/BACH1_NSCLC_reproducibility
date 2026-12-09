# Record the gene symbols of each source reference (needed to keep only HGNC-approved symbols shared by both cohorts).
import gzip, glob, h5py, pandas as pd
from _paths import R, O
D=R+'/data'; g=[]
with gzip.open(D+'/GSE131907/GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz','rt') as f:
    f.readline()
    for line in f: g.append(line.split('\t',1)[0])
pd.Series(g).to_csv(O+'/rev_gse131907_genes.csv',index=False)
fn=sorted(glob.glob(D+'/GSE274934/GEX_filtered_h5/*.h5'))[0]; ft=h5py.File(fn,'r')['matrix/features']
pd.DataFrame({k:[x.decode() for x in ft[v][:]] for k,v in [('id','id'),('name','name'),('type','feature_type')]}).to_csv(O+'/rev_gse274934_features.csv',index=False)
