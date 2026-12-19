from importlib.metadata import version as _version, PackageNotFoundError  # noqa: I001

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
