from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import data
    from .data import tess

try:
    __version__ = _version(__name__)
except PackageNotFoundError:
    pass

__all__ = [
    "data",
    "tess"
]
