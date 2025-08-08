"""Dynamic Dependence Network Models (DDNM)

A research-oriented Python implementation scaffold for Dynamic Dependence Network Models
covering structure definition, discounted DLM filtering, model selection, forecasting,
and portfolio optimization.

Modules are intentionally minimal and well-documented to maximize clarity.
"""

from . import structure
from . import dlm_filter
from . import tvar_model
from . import model_select
from . import forecasting
from . import portfolio
from . import utils

__all__ = [
    "structure",
    "dlm_filter",
    "tvar_model",
    "model_select",
    "forecasting",
    "portfolio",
    "utils",
]
