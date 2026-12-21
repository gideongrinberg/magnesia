from . import tess
from ._data import _DATA_DIR

CR_CATALOG = _DATA_DIR.joinpath("cr_catalog.csv")

__all__ = ["tess", "CR_CATALOG"]
