import pandas as pd, glob, re, sys, collections
D=sys.argv[1]
rows=[]
for f in sorted(glob.glob(D+'/design_parameters_*.csv'), key=lambda s:int(re.findall(r'(\d+)\.csv',s)[0])):
    it=int(re.findall(r'(\d+)\.csv',f)[0])
    try: df=pd.read_csv(f)
    except Exception: continue
    if len(df)==0: continue
    df['iteration']=it; rows.append(df)
A=pd.concat(rows); A.to_csv('new_designs_all.csv',index=False)
print('iterations', sorted(A.iteration.unique()))
print(A.groupby('iteration')[['thigh_length_scale','shank_length_scale','thigh_bend_offset','knee_bend_offset','total_mass','nominal_height']].agg(['min','max']).round(3).to_string())
for g in ['abad','hip','knee']:
    ct=pd.crosstab(A.iteration, A[g+'_actuator'])
    print('\n==',g); print(ct.to_string())
