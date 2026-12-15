"""runviz: turn a runs/ folder (config.json + metrics.npz per run) into one self-contained interactive HTML dashboard."""

from .build import build

__all__ = ["build"]
__version__ = "0.1.0"
