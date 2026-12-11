from pathlib import Path
import pandas as pd
import numpy as np
d=pd.read_csv('annual.csv')
d['m']=100*d.operating_income/d.revenue
d['x']=d.groupby('ticker').m.shift()
d['date']=d.groupby('ticker').filed.shift()
d=d.dropna()
s=d[d.end>='2018'].copy()
for i,r in s.iterrows():
 t=d[d.filed<r.date]
 s.loc[i,'fit']=np.polyval(np.polyfit(t.x,t.m,1),r.x)
 s.loc[i,'mean']=t.m.mean()
print(s.assign(diff=abs(s.fit-s.m)-abs(s.x-s.m)).groupby('ticker')['diff'].mean())
import subprocess,json
results=iter(subprocess.check_output(['node','check.js'],text=True).splitlines())
for firm in ['',*d.ticker.unique()]:
 for year in ['2018','2020','2022','2024']:
  for k in ['fit','mean']:
    v=s[s.end>=year]
    if firm:v=v[v.ticker==firm]
    assert json.loads(next(results))==[str(len(v))]+[f'{abs(v[z]-v.m).mean():.2f} pp' for z in ['x',k]]
assert next(results,None) is None
print('56 checks passed')
