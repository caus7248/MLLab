# FinLab

Open FinLab.html in a JavaScript-enabled browser. Choose controls and press Go. Read FinLab.md for both courses. No login, remote scripts or brokerage access. Only filing links need internet.

## Reproduce

From this folder run `python build.py` with Python 3 to embed annual.csv in template.html. With Node.js, pandas and NumPy installed, run `python verify.py`. This compares all 56 combinations of displayed counts and rounded errors with independent NumPy fits. check.js uses a minimal simulated DOM for calculation tests. It does not validate rendering.

## Provenance

[SEC EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) • https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json

For optional re-extraction, save each response under its ten-digit CIK without extension in a separate folder following SEC fair access guidance. Run `python extract.py /path/to/folder` in a copy of this directory. It overwrites annual.csv. The CSV is the frozen input. Live API responses may change.

extract.py matches USD OperatingIncomeLoss with the first available revenue concept in the ordered tags list by accession, start, end and filing date. It takes the earliest qualifying annual 10-K per period, excluding amendments. Period and filing lag filters are heuristics. Company Facts is a current extract with historical dates. We have not independently audited all original documents. Values are dollars. The dashboard pairs periods 350–380 days apart. Fiscal end year determines the score bucket.

## Architecture

Current flow runs from extraction through a frozen CSV to a standalone browser experiment. Future modules should store separate dated feature and outcome tables, fold-specific preprocessing, one prediction ledger keyed by issuer, origin, target and model version, and separate research and teaching views. Keep market data outside the fundamentals table. Reuse this ledger for both courses.
