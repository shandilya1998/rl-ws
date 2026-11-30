import sys, glob, os, re
sys.path.insert(0,'/ws/scratch/tron1_ft/pylib'); sys.path.insert(0,'/ws/scratch/pylib')
import pandas as pd, numpy as np
L='/ws/IsaacLab/logs/rsl_rl/'
def gens(run):
    fs=glob.glob(L+run+'/designs/design_parameters_*.csv')
    out={}
    for f in fs:
        it=int(re.findall(r'_(\d+)\.csv',f)[0]); out[(it+1)//400-1]=pd.read_csv(f)
    return dict(sorted(out.items()))
