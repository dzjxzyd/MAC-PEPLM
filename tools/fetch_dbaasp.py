"""Download the DBAASP peptide list through its public JSON API (26 pages, one request every 2 s)."""
import json
import time
import urllib.request

from mac_peplm.data.sources import RAW

rows, offset = [], 0
while True:
    req = urllib.request.Request(f"https://dbaasp.org/peptides?limit=1000&offset={offset}", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        page = json.load(r)
    rows += page["data"]
    offset += 1000
    if offset >= page["totalCount"] or not page["data"]:
        break
    time.sleep(2)
(RAW / "dbaasp.json").write_text(json.dumps(rows))
print(len(rows), "of", page["totalCount"])
