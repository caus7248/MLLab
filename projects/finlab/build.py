import csv,json
from pathlib import Path
rows=list(csv.DictReader(open('annual.csv')))
assert len(set((r['ticker'],r['end']) for r in rows))==len(rows)
Path('FinLab.html').write_text(Path('template.html').read_text().replace('DATA_HERE',json.dumps(rows)))
