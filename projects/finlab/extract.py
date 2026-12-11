"""Run with a directory containing SEC Company Facts JSON named by padded CIK."""
import sys,json,csv
from datetime import date
from pathlib import Path
firms=dict(AAPL='0000320193',MSFT='0000789019',AMZN='0001018724',GOOG='0001652044',META='0001326801',NVDA='0001045810')
tags=['RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet']
with open('annual.csv','w',newline='') as out:
 w=csv.writer(out)
 w.writerow('ticker cik end filed accession revenue_tag revenue operating_income'.split())
 for name,cik in firms.items():
    path=Path(sys.argv[1])/cik
    if not path.exists(): continue
    raw=json.loads(path.read_bytes())
    assert int(cik)==int(raw['cik'])
    pairs={}
    for tag in tags+['OperatingIncomeLoss']:
        for f in raw['facts']['us-gaap'].get(tag,{}).get('units',{}).get('USD',[]):
            if f['form']!='10-K' or 'start' not in f: continue
            start,end,filed=map(date.fromisoformat,[f['start'],f['end'],f['filed']])
            if 350<=(end-start).days<=375 and 0<(filed-end).days<150 and 2010<=end.year<=2025 and filed<=date(2026,6,30):
                pairs.setdefault((end,filed,f['accn'],start),{})[tag]=f['val']
    used=set()
    for (end,filed,acc,start),vals in sorted(pairs.items()):
        tag=next((k for k in tags if k in vals),None)
        if tag and 'OperatingIncomeLoss' in vals and end not in used:
            w.writerow([name,cik,end,filed,acc,tag,vals[tag],vals['OperatingIncomeLoss']])
            used.add(end)
    print(name,len(used))
