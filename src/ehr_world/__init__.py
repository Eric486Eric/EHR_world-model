"""EHR-World: structured hospital-trajectory world modelling.

Importing :mod:`ehr_world` does not allocate a Qwen model or require a GPU.
"""

from .spec import BEST_SPEC, BestArchitectureSpec

__all__ = ["BEST_SPEC", "BestArchitectureSpec"]
__version__ = "0.1.0"
