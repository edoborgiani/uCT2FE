"""uCT2FE: convert µCT volumes into Abaqus tetrahedral finite element models."""

from .config import Config

__version__ = "0.2.0"
__all__ = ["Config", "run", "__version__"]


def run(cfg, log=print, progress=None):
    from .pipeline import run as _run

    return _run(cfg, log=log, progress=progress)
