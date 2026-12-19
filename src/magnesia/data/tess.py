import logging
import uuid
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from lightkurve.io.tess import read_tess_lightcurve

import numpy as np
import pandas as pd
import pooch
from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from lightkurve import LightCurve

log = logging.getLogger(__name__)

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
        pass

    def read(self, path: Path, **kwargs: Any) -> "LightCurve":
        """Read a downloaded file as a light curve."""
        raise NotImplementedError(f"{self.name!r} cannot be read as a light curve")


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
        return

    def read(
        self,
        path: Path,
        *,
        flux_column: str = "pdcsap_flux",
        quality_bitmask: str | int = "default",
    ) -> "LightCurve":
        return read_tess_lightcurve(
            str(path), flux_column=flux_column, quality_bitmask=quality_bitmask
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
    frame = obs if isinstance(obs, pd.DataFrame) else pd.DataFrame([_as_row(obs)])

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
            path, status = _retrieve(row, verify=verify)
            out.update(path=str(path), status=status)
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


class ObservationNotFound(LookupError):
    """The index has no observation matching the request."""


def _as_row(obs: Any) -> dict[str, Any]:
    if isinstance(obs, pd.Series):
        return obs.to_dict()  # pyright: ignore[reportReturnType]
    if isinstance(obs, Mapping):
        return dict(obs)
    if hasattr(obs, "_asdict"):
        return obs._asdict()
    raise TypeError(
        f"Expected an observation row (dict or DataFrame row), got {type(obs).__name__}"
    )


def _retrieve(row: Row, *, verify: bool = True) -> tuple[Path, str]:
    product = get_product(row["product"])
    path = product.path(row, Path(_INDEX.abspath))
    if path.exists():
        return path, "cached"

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        product.fetch(row, tmp)
        if verify:
            product.verify(row, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path, "downloaded"


def _lookup(
    tic: TicLike, sector: int, product: ProductName | Product
) -> dict[str, Any]:
    product = get_product(product)
    tic = parse_tic(tic)
    index = product.load_index()
    match = index[(index["tic"] == tic) & (index["sector"] == int(sector))]
    if match.empty:
        raise ObservationNotFound(
            f"TIC {tic} has no {product.name} light curve in sector {sector}"
        )
    return match.iloc[0].to_dict()  # pyright: ignore[reportReturnType]


def load_lightcurve(
    obs: Row | pd.Series | TicLike,
    sector: int | None = None,
    product: ProductName | Product = SPOC_120S,
    *,
    flux_column: str = "pdcsap_flux",
    quality_bitmask: str | int = "default",
    verify: bool = True,
) -> "LightCurve":
    if sector is not None:
        row = _lookup(obs, sector, product)  # pyright: ignore[reportArgumentType]
    elif isinstance(obs, (str, Integral, Real)):
        raise TypeError(
            "Pass a sector along with the TIC, e.g. load_lightcurve(tic, 68)"
        )
    else:
        row = _as_row(obs)

    path, _ = _retrieve(row, verify=verify)
    try:
        return get_product(row["product"]).read(
            path, flux_column=flux_column, quality_bitmask=quality_bitmask
        )
    except Exception as e:
        e.add_note(f"Reading cached file {path}. Delete it to download it again.")
        raise


__all__ = [
    "SPOC_20S",
    "SPOC_120S",
    "ObservationNotFound",
    "Product",
    "SpocProduct",
    "download",
    "load_lightcurve",
    "observations",
    "parse_tic",
    "parse_tics",
]
