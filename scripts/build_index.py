import re
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3 import Retry

try:
    import requests
except ImportError:
    print("Please install the development dependencies")
    sys.exit(1)

ROOT_DIR = Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "src" / "magnesia" / "data"
INDEX_DIR = ROOT_DIR / "build" / "index"
INDEX_DIR.mkdir(exist_ok=True, parents=True)

SCRIPT_PATTERNS = {
    "lc": re.compile(r'href="[^"]*tesscurl_sector_(\d+)_lc\.sh"'),
    "fast-lc": re.compile(r'href="[^"]*tesscurl_sector_(\d+)_fast-lc\.sh"'),
}

OBSERVATION_PATTERN = re.compile(
    r"tess\d*-s(?P<sector>\d{4})-(?P<tic>\d{16})-.*\.fits\s(?P<url>https://.*\.fits)$",
    re.MULTILINE,
)


retry = Retry(
    total=6,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    raise_on_status=False,
)
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retry))


def get_text(url):
    res = session.get(url, timeout=60)
    res.raise_for_status()
    return res.text


def build_spoc_index(product: Literal["lc", "fast-lc"] = "lc"):
    sector_list = get_text(
        "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_ffi-tp-lc-dv.html",
    )
    sectors = sorted(set(SCRIPT_PATTERNS[product].findall(sector_list)), key=int)
    if not sectors:
        raise RuntimeError(
            "No sectors found on MAST bulk download page, layout may have changed."
        )

    dfs = []
    for sector in tqdm(sectors, desc=f"Building {product} index"):
        url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_{product}.sh"
        script = get_text(url)
        schema = {"tic": int, "sector": int, "url": str}
        dfs.append(
            pd.DataFrame(m.groupdict() for m in OBSERVATION_PATTERN.finditer(script))  # pyright: ignore[reportCallIssue]
            .astype(schema)
            .select(["tic", "sector", "url"])
        )

    df = pd.concat(dfs)
    df["cadence"] = 20 if product == "fast-lc" else 120
    return df.select(["tic", "sector", "url", "cadence"]).sort_values(
        ["sector", "tic"], ignore_index=True
    )


spoc_index = build_spoc_index(product="lc")
fast_index = build_spoc_index(product="fast-lc")
best_index = (
    pd.concat([spoc_index, fast_index])
    .sort_values(["tic", "sector", "cadence"])
    .drop_duplicates(["tic", "sector"])
)

compression_settings = {"method": "gzip", "mtime": 0}
spoc_index.to_csv(
    INDEX_DIR / "spoc_index.csv.gz", index=False, compression=compression_settings
)
fast_index.to_csv(
    INDEX_DIR / "spoc_fast_index.csv.gz", index=False, compression=compression_settings
)
best_index.to_csv(
    INDEX_DIR / "spoc_best_index.csv.gz", index=False, compression=compression_settings
)
