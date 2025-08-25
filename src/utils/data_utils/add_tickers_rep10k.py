import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

# ─── PARAMETERS ────────────────────────────────────────────────────────────────
SEC_MAPPING_URL = "https://www.sec.gov/files/company_tickers.json"
INPUT_PATH      = "/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/predictors/mda_text_enriched.parquet"
OUTPUT_PATH     = "/Users/eddlimi/Desktop/Machine-Learning-Fund-5NNvest/data/predictors/mda_text_enriched_2.parquet"

HEADERS        = {"User-Agent": "Souhail Eddlimi <eddlimis@gmail.com>"}
BULK_SLEEP     = 1.0   # after bulk JSON fetch
LOOKUP_SLEEP   = 1.0   # after each JSON fallback lookup
SCRAPE_SLEEP   = 1.0   # after each HTML scrape

# ─── 1) BULK MAPPING ──────────────────────────────────────────────────────────
print("1) Downloading SEC bulk CIK→ticker mapping…")
resp = requests.get(SEC_MAPPING_URL, headers=HEADERS)
resp.raise_for_status()
mapping = resp.json()
time.sleep(BULK_SLEEP)

cik_to_ticker = {
    str(info["cik_str"]).zfill(10): info["ticker"]
    for info in mapping.values()
}

# ─── 2) LOAD & CLEAN ─────────────────────────────────────────────────────────
print("2) Loading & cleaning input Parquet…")
df = pd.read_parquet(INPUT_PATH)
df["cik"] = df["cik"].astype(str).str.strip().str.zfill(10)

# ─── 3) INITIAL MAP ──────────────────────────────────────────────────────────
df["ticker"] = df["cik"].map(cik_to_ticker)
missing = sorted(df.loc[df["ticker"].isna(), "cik"].unique())
print(f"   → {len(missing)} unique CIKs missing after bulk map.")

# ─── 4) JSON FALLBACK (EDGAR) ─────────────────────────────────────────────────
def lookup_via_edgar_json(cik10):
    url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
    r = requests.get(url, headers=HEADERS)
    r.raise_for_status()
    return r.json().get("companyInfo", {}).get("ticker")

print("3) Trying JSON fallback via /submissions/…")
for i, cik10 in enumerate(missing):
    try:
        t = lookup_via_edgar_json(cik10)
        if t:
            df.loc[df["cik"] == cik10, "ticker"] = t
            print(f"   ✔ {cik10} → {t}")
        else:
            print(f"   ✖ {cik10} → no ticker in JSON")
    except Exception as e:
        print(f"   ⚠ {cik10} JSON lookup failed: {e}")
    
    if i > 0 and i % 200 == 0:
        time.sleep(LOOKUP_SLEEP)

# ─── 5) HTML SCRAPE FALLBACK ───────────────────────────────────────────────────
def lookup_via_html(cik10):
    """
    Scrape the SEC company search page and extract the 'Ticker Symbol' field.
    """
    url = (
        "https://www.sec.gov/cgi-bin/browse-edgar"
        f"?CIK={int(cik10)}&owner=exclude&action=getcompany"
    )
    r = requests.get(url, headers=HEADERS)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    # The company info table has <td class="identInfo">Ticker Symbol</td>
    for label in soup.select("td.identInfo"):
        if label.get_text(strip=True) == "Ticker Symbol":
            return label.find_next_sibling("td").get_text(strip=True)
    return None

# re-compute missing after JSON fallback
missing = sorted(df.loc[df["ticker"].isna(), "cik"].unique())
print(f"4) {len(missing)} still missing → trying HTML scrape…")

for i, cik10 in enumerate(missing):
    try:
        t = lookup_via_html(cik10)
        if t:
            df.loc[df["cik"] == cik10, "ticker"] = t
            print(f"{cik10} → {t}")
        else:
            print(f"{cik10} → no ticker on HTML page")
    except Exception as e:
        print(f"   ⚠ {cik10} HTML scrape failed: {e}")
    
    if i > 0 and i % 200 == 0:
        time.sleep(SCRAPE_SLEEP)

# ─── 6) FINAL REPORT & SAVE ───────────────────────────────────────────────────
still_missing = df["ticker"].isna().sum()
print(f"Done – {still_missing} rows still have no ticker.")
print(f"Writing enriched Parquet to:\n  {OUTPUT_PATH}")
df.to_parquet(OUTPUT_PATH, index=False)