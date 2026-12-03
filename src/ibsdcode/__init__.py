"""Iterative B-spline decomposition methods used in the manuscript."""

from .baselines import UngroupedIBSDClassifier
from .ibsd import CIBSDClassifier
from .representation import IBSDTransformer, RepresentationDiagnostics
from .rhibsd import FIBSDClassifier

__all__ = [
    "CIBSDClassifier",
    "FIBSDClassifier",
    "IBSDTransformer",
    "RepresentationDiagnostics",
    "UngroupedIBSDClassifier",
]

__version__ = "1.0.1"
