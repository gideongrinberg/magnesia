"""
Aggregates a list of all known complex rotators (aka scallop shells/complex periodic variables) from:

    Rebull et al. (2016) -- EPIC 211070495
    Stauffer et al. (2017) -- Upper Sco "class 1 and 2" stars from Table 1
    Stauffer et al. (2018) -- Scallop shells in Upper Sco, rho Oph and Taurus from Table 1
    Zhan et al. (2019) -- Table 2 ("Rapidly Rotating M Stars with Complex Rotation Modulation Profiles")
    Bouma et al. (2020) -- One object, PTF0 8-8695, which is ambigious
    Stauffer et al. (2021) -- Table 1 ("Scallop Shells") and Table 2 ("Persistent, Broad Flux Dips")
    Popinchalk et al. (2023) -- TIC 165184400, TIC 141306513, and TIC 65347864 from Tuc Hor
    Bouma et al. (2024) --  36 new TESS CPVs from Table 1
"""

# %%
import io

import pandas as pd
from astropy.table import Table
from astroquery.mast import Catalogs
from curl_cffi import requests

from magnesia.data._data import _DATA_DIR

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
}


def get_url(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.text


def read_ascii_table(t: str, dtypes={}) -> pd.DataFrame:
    """Parse non-MRT ASCII tables from AJ articles into Pandas dataframes"""
    t = t.split("\n", 2)[-1].strip("\n").split("Notes.")[0]
    header = t.split("\n", 1)[0]
    columns = [s.split("^")[0] for s in header.split("\t")]
    body = "\t".join(columns) + "\n" + t.split("\n", 2)[-1]
    return pd.read_csv(io.StringIO(body), sep="\t", dtype=dtypes)


def add_ids(ids: list | str, source: str):
    """Add an ID or list of IDs and the corresponding source to the ID and source lists."""
    if isinstance(ids, str):
        original_ids.append(ids)
        sources.append(source)
    else:
        original_ids.extend(ids)
        sources.extend([source] * len(ids))


original_ids = []
sources = []
bibcodes = {
    "Rebull 2016": "2016AJ....152..114R",
    "Stauffer 2017": "2017AJ....153..152S",
    "Stauffer 2018": "2018AJ....155...63S",
    "Zhan 2019": "2019ApJ...876..127Z",
    "Bouma 2020": "2020AJ....160...86B",
    "Stauffer 2021": "2021AJ....161...60S",
    "Palumbo 2022": "2022ApJ...925...75P",
    "Popinchalk 2023": "2023ApJ...945..114P",
    "Bouma 2024": "2024AJ....167...38B",
}

# Aggregate the CRs' TIC/EPIC IDs
# Rebull 2016
add_ids("EPIC 211070495", "Rebull 2016")

#  Stauffer 2017
print("Loading Stauffer 2017 tables")
s17txt = get_url(
    "https://iopscience.iop.org/1538-3881/153/4/152/suppdata/ajaa5eb9t1_ascii.txt?doi=10.3847/1538-3881/aa5eb9"
)
s17tbl = read_ascii_table(s17txt, {"EPIC ID": str})
s17tbl = s17tbl[s17tbl["Class"] != 3]
s17ids = list("EPIC " + s17tbl.dropna(axis=0, how="all")["EPIC ID"])
add_ids(s17ids, "Stauffer 2017")

# Stauffer 2018
print("Loading Stauffer 2018 tables")
s18txt = get_url(
    "https://iopscience.iop.org/1538-3881/155/2/63/suppdata/ajaaa19dt1_ascii.txt?doi=10.3847/1538-3881/aaa19d"
)
s18ids = []
for line in s18txt.splitlines():
    s = line.split()
    if len(s) > 1 and s[0].isnumeric():
        s18ids.append(f"EPIC {int(s[0].strip())}")
add_ids(s18ids, "Stauffer 2018")

# Zhan 2019
print("Loading Zhan 2019 tables")
z19txt = get_url(
    "https://iopscience.iop.org/0004-637X/876/2/127/suppdata/apjab158ct2_ascii.txt?doi=10.3847/1538-4357/ab158c"
)
z19tics = z19txt.splitlines()[4].removeprefix("Object Name").split()
z19ids = [f"TIC {int(s.strip())}" for s in z19tics]
add_ids(z19ids, "Zhan 2019")

# Bouma 2020 (PTF0 8-8695)
add_ids("TIC 264461976", "Bouma 2020")

# Stauffer 2021
print("Loading Stauffer 2021 tables")
s21tbls = [
    "https://iopscience.iop.org/1538-3881/161/2/60/suppdata/ajabc7c6t1_ascii.txt?doi=10.3847/1538-3881/abc7c6",
    "https://iopscience.iop.org/1538-3881/161/2/60/suppdata/ajabc7c6t2_ascii.txt?doi=10.3847/1538-3881/abc7c6",
]

s21ids = []
for tbl in s21tbls:
    txt = get_url(tbl)
    tbl = read_ascii_table(txt, {"TIC": str})
    s21ids.extend(list("TIC " + tbl["TIC"]))

add_ids(s21ids, "Stauffer 2021")

# Palumbo 2022
p22ids = ["TIC 234284556"]
add_ids(p22ids, "Palumbo 2022")

# Popinchalk 2023
p23ids = [f"TIC {t}" for t in [165184400, 141306513, 65347864]]
add_ids(p23ids, "Popinchalk 2023")

# Bouma 2024
print("Loading Bouma 2024 table")
b24table = Table.read(
    "https://content.cld.iop.org/journals/1538-3881/167/1/38/revision1/ajad0c4ct1_mrt.txt",
    format="ascii.mrt",
)

b24table = b24table[b24table["Qual"] == 1]
add_ids(["TIC " + str(tic) for tic in b24table["TIC"]], "Bouma 2024")

# %%
df = pd.DataFrame({"original_id": original_ids, "source": sources})
df["EPIC"] = df["original_id"].where(df["original_id"].str.startswith("EPIC"), None)
df["TIC"] = df["original_id"].where(df["original_id"].str.startswith("TIC"), None)

xmatch = pd.read_csv(
    "https://exofop.ipac.caltech.edu/tess/k2ticxmatch_20210831.csv.gz",
    dtype={
        "tid": "Int64",
        "epic": "Int64",
        "ra": float,
        "dec": float,
        "k2": float,
        "notes": str,
    },
)

xmatch = xmatch.drop_duplicates(subset=["tid"]).drop_duplicates(subset=["epic"])
epic_to_tic = xmatch.set_index("epic")["tid"]
tic_to_epic = xmatch.set_index("tid")["epic"]

epic_ids = df["EPIC"].str.extract(r"(\d+)", expand=False).astype("Int64")
tic_ids = df["TIC"].str.extract(r"(\d+)", expand=False).astype("Int64")

df["EPIC"] = df["EPIC"].fillna("EPIC " + tic_ids.map(tic_to_epic).astype("string"))
df["TIC"] = df["TIC"].fillna("TIC " + epic_ids.map(epic_to_tic).astype("string"))
df = df[["TIC", "original_id", "source"]]

tic_corrections = {
    "EPIC 204364515": "TIC 1259657177",
    "EPIC 246682490": "TIC 502809982",
    "TIC 289840928": "TIC 289840926",
}
df["TIC"] = df["original_id"].map(tic_corrections).fillna(df["TIC"])
df = df.drop_duplicates(subset=["TIC"], keep="first").reset_index(drop=True)

# %%
ids = [int(tic.split()[1]) for tic in df["TIC"]]
tic8 = Catalogs.query_criteria(catalog="Tic", ID=ids).to_pandas()
result_df = tic8.rename(
    columns={
        "GAIA": "gaia_dr2",
        "TWOMASS": "2mass",
        "Tmag": "tmag",
        "plx": "parallax",
        "d": "dist_pc",
        "pmRA": "pmra",
        "pmDEC": "pmdec",
        "gaiabp": "gaia_bp",
        "gaiarp": "gaia_rp",
    }
)

result_df["TIC"] = "TIC " + result_df["ID"].astype(str)
result_df = result_df[
    [
        "TIC",
        "gaia_dr2",
        "2mass",
        "ra",
        "dec",
        "tmag",
        "parallax",
        "dist_pc",
        "pmra",
        "pmdec",
        "gaia_bp",
        "gaia_rp",
    ]
]

# %%
df = result_df.merge(df, on="TIC")
df["bibcode"] = df["source"].map(bibcodes)
df[
    [
        "TIC",
        "original_id",
        "source",
        "bibcode",
        "gaia_dr2",
        "2mass",
        "ra",
        "dec",
        "tmag",
        "parallax",
        "dist_pc",
        "pmra",
        "pmdec",
        "gaia_bp",
        "gaia_rp",
    ]
].to_csv(str(_DATA_DIR.joinpath("cr_catalog.csv")), index=False)

# %%
