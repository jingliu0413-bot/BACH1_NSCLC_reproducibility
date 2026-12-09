"""Shared paths for the extraction step. Override with environment variables.
BACH1_REPO : repository root containing out/ and data/ from the v1 pipeline (default: ../..)
BACH1_STAGE: directory receiving extracted inputs; analysis scripts read it as in/ (default: ../in)
LUCA_H5AD  : core LuCA atlas h5ad (CELLxGENE dataset 46e0287b-9a33-4e83-99f3-8c044131bfdc)
LUCA_TMP   : scratch directory for LuCA extraction (default: ../luca_tmp)
"""
import os
HERE=os.path.dirname(os.path.abspath(__file__))
R=os.path.abspath(os.environ.get('BACH1_REPO',os.path.join(HERE,'..','..')))
O=os.path.abspath(os.environ.get('BACH1_STAGE',os.path.join(HERE,'..','in')))
LUCA=os.environ.get('LUCA_H5AD','46e0287b-9a33-4e83-99f3-8c044131bfdc.h5ad')
LT=os.path.abspath(os.environ.get('LUCA_TMP',os.path.join(HERE,'..','luca_tmp')))
os.makedirs(O,exist_ok=True); os.makedirs(LT,exist_ok=True)
