from importlib.metadata import version as _version, PackageNotFoundError  # noqa: I001

try:
    __version__ = _version(__name__)
except PackageNotFoundError:
    pass
