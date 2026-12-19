from collections.abc import Iterable, Sequence
from functools import cache
from importlib.resources import files
from numbers import Integral, Real
from typing import Literal

import numpy as np
import pandas as pd
import pooch

type ProductName = Literal["spoc-120s", "spoc-20s"]
type TicLike = int | str | np.integer | float

_PRODUCT_DTYPE = pd.CategoricalDtype(["spoc-120s", "spoc-20s"])

_INDEX = pooch.create(
    path=pooch.os_cache("magnesia"),
    base_url="",
    env="MAGNESIA_CACHE_DIR",
    retry_if_failed=3,
)
with files("magnesia.data").joinpath("registry.txt").open() as f:
    _INDEX.load_registry(f)  # pyright: ignore[reportArgumentType]


@cache
def _load_index(file, product):
    return (
        pd.read_csv(_INDEX.fetch(file, progressbar=True))
        .assign(product=product)
    )

@cache
def load_index(product: ProductName) -> pd.DataFrame:
    names = {
        "spoc-120s": "spoc_index.csv.gz",
        "spoc-20s": "spoc_fast_index.csv.gz",
    }

    try:
        return _load_index(names[product], product)
    except KeyError:
        raise ValueError(
            f'"{product}" is not a valid product. Use one of {names.keys()}.'
        )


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
    products: ProductName | Sequence[ProductName] = ("spoc-120s",),
    one_per_sector: bool = False,
) -> pd.DataFrame:
    if isinstance(targets, (str, int, np.integer)):
        targets = [targets]
    tics = np.unique([parse_tic(t) for t in targets])

    if isinstance(products, str):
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
