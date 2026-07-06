"""General, disease-agnostic target-definition framework.

Define a categorical target by declaring its components (variable roles) and a
classifier callable, and get back the labels plus automatic leakage-exclusion
records. Experimental submodule API. Studies supply the domain specifics (which
variables, which rule); NHANESPy encodes no specific outcome.
"""

from .core import (
    Classifier,
    LeakageExclusion,
    TargetComponent,
    TargetResult,
    apply_leakage_exclusions,
    derive_categorical_target,
    leakage_exclusions_from_components,
)

__all__ = [
    "Classifier",
    "LeakageExclusion",
    "TargetComponent",
    "TargetResult",
    "apply_leakage_exclusions",
    "derive_categorical_target",
    "leakage_exclusions_from_components",
]
