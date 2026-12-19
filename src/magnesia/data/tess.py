import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pooch
from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning
from tqdm.auto import tqdm

type ProductName = Literal["spoc-120s", "spoc-20s"]
type TicLike = int | str | np.integer | float
type Row = Mapping[str, Any]

_INDEX = pooch.create(
    path=pooch.os_cache("magnesia"),
    base_url="",
    env="MAGNESIA_CACHE_DIR",
    retry_if_failed=3,
)
with files("magnesia.data").joinpath("registry.txt").open() as f:
    _INDEX.load_registry(f)  # pyright: ignore[reportArgumentType]


@cache
def _load_index(file: str, product: str) -> pd.DataFrame:
    return pd.read_csv(_INDEX.fetch(file, progressbar=True)).assign(product=product)


@dataclass(frozen=True, kw_only=True)
class Product(ABC):
    name: str

    def load_index(self) -> pd.DataFrame:
        raise NotImplementedError(f"{self.name!r} has no prebuilt index")

    @abstractmethod
    def filename(self, row: Row) -> str: ...

    def path(self, row: Row, root: Path) -> Path:
        return root / self.name / f"s{int(row['sector']):04d}" / self.filename(row)

    @abstractmethod
    def fetch(self, row: Row, dest: Path) -> None:
        """Write the file for `row` to `dest` (a temporary path)."""

    def verify(self, row: Row, path: Path) -> None:
        """Raise if `path` is not a complete, correct copy. Default: no check."""


@dataclass(frozen=True, kw_only=True)
class SpocProduct(Product):
    cadence: int
    index_file: str

    def load_index(self) -> pd.DataFrame:
        return _load_index(self.index_file, self.name)

    def filename(self, row: Row) -> str:
        return str(row["url"]).rsplit("/", 1)[-1]

    def path(self, row: Row, root: Path) -> Path:
        name = self.filename(row)
        obs_id = name.removesuffix("_lc.fits").removesuffix("-lc.fits")
        return root / "mastDownload" / "TESS" / obs_id / name

    def fetch(self, row: Row, dest: Path) -> None:
        pooch.HTTPDownloader(progressbar=False, timeout=120)(
            str(row["url"]), str(dest), None
        )

    def verify(self, row: Row, path: Path) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", AstropyUserWarning)
            with fits.open(path, checksum=True) as hdul:
                for hdu in hdul:
                    _ = hdu.data  # pyright: ignore[reportAttributeAccessIssue]
                header = hdul[0].header  # pyright: ignore[reportAttributeAccessIssue]
        for key, col in (("TICID", "tic"), ("SECTOR", "sector")):
            if key in header and int(header[key]) != int(row[col]):
                raise ValueError(
                    f"{path.name}: {key}={header[key]}, expected {row[col]}"
                )


SPOC_120S = SpocProduct(name="spoc-120s", cadence=120, index_file="spoc_index.csv.gz")
SPOC_20S = SpocProduct(name="spoc-20s", cadence=20, index_file="spoc_fast_index.csv.gz")

PRODUCTS: dict[str, Product] = {p.name: p for p in (SPOC_120S, SPOC_20S)}


def get_product(product: ProductName | Product) -> Product:
    if isinstance(product, Product):
        return product
    try:
        return PRODUCTS[product]
    except KeyError:
        raise ValueError(
            f"{product!r} is not a valid product. Use one of {list(PRODUCTS)}."
        ) from None


def load_index(product: ProductName | Product) -> pd.DataFrame:
    return get_product(product).load_index()


def parse_tic(tic: TicLike) -> int:
    if isinstance(tic, bool):
        raise TypeError("A bool is not a TIC")
    elif isinstance(tic, Integral):
        value = int(tic)
    elif isinstance(tic, Real):
        if not float(tic).is_integer():
            raise ValueError(f"{tic!r} is not a valid TIC")
        value = int(tic)
    elif isinstance(tic, str):
        digits = tic.strip().upper().removeprefix("TIC").lstrip(" _")
        if not digits.isdecimal():
            raise ValueError(f"{tic!r} is not a valid TIC")
        value = int(digits)
    else:
        raise TypeError("TIC must be a string or integer")

    if value <= 0:
        raise ValueError("TIC must be positive")
    return value


def parse_tics(values) -> pd.Series:
    s = pd.Series(values)
    if pd.api.types.is_integer_dtype(s) and (s > 0).all():
        return s.astype("int64")
    return s.map(parse_tic).astype("int64")


def observations(
    targets: TicLike | Iterable[TicLike],
    products: ProductName | Product | Sequence[ProductName | Product] = (SPOC_120S,),
    one_per_sector: bool = False,
) -> pd.DataFrame:
    if isinstance(targets, Iterable) and not isinstance(targets, str):
        tics = np.unique([parse_tic(t) for t in targets])
    else:
        tics = np.unique([parse_tic(targets)])

    if isinstance(products, (str, Product)):
        products = (products,)
    if not products:
        raise ValueError("products must name at least one product")

    frames: list[pd.DataFrame] = []
    for product in products:
        index = load_index(product)
        frames.append(index[index["tic"].isin(tics)])
    obs = pd.concat(frames, ignore_index=True)
    if one_per_sector:
        obs = obs.drop_duplicates(["tic", "sector"], keep="first")

    return obs.sort_values(["tic", "sector", "product"], ignore_index=True)


def download(
    obs: pd.DataFrame | Row,
    *,
    workers: int = 8,
    verify: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    frame = obs if isinstance(obs, pd.DataFrame) else pd.DataFrame([dict(obs)])
    root = Path(_INDEX.abspath)

    def one(row: Row) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tic": row["tic"],
            "sector": row["sector"],
            "product": row["product"],
            "path": None,
            "status": "failed",
            "error": None,
        }
        try:
            product = get_product(row["product"])
            path = product.path(row, root)
            out["path"] = str(path)

            def check(fname: str, action: str, _) -> str:
                if verify and action != "fetch":
                    try:
                        product.verify(row, Path(fname))
                    except Exception:
                        Path(fname).unlink()
                        raise
                out["status"] = "cached" if action == "fetch" else "downloaded"
                return fname

            pooch.retrieve(
                str(row.get("url", path.name)),
                known_hash=None,
                fname=path.name,
                path=path.parent,
                downloader=lambda _url, output, _pooch: product.fetch(
                    row,
                    Path(output),  # pyright: ignore[reportArgumentType]
                ),  # pyright: ignore[reportArgumentType]
                processor=check,
            )
        except Exception as e:  # noqa: BLE001 - reported, not raised
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    rows = frame.to_dict("records")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(
            tqdm(
                pool.map(one, rows),
                total=len(rows),
                desc="Downloading",
                disable=not progress,
            )
        )
    return pd.DataFrame(results)
