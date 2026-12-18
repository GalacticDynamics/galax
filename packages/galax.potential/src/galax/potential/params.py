"""`galax.potential.params`."""

__all__ = [
    # Fields
    "ParameterField",
    # Parameters
    "AbstractParameter",
    "ParameterCallable",
    "Constant",
    "Linear",
    "Integrated",
    "QuinticRamp",
    "LogisticRamp",
    "PiecewiseConstant",
    "Custom",
    "TimeDependentTranslationParameter",
    # Attributes
    "AbstractParamObjsAttribute",
    "ParamObjsAttribute",
    "CompositeParamObjsAttribute",
    # Evaluation
    "eval_params",
]

import warnings

from typing import Any

from ._src.base import eval_params
from ._src.params import (
    AbstractParameter,
    AbstractParamObjsAttribute,
    CompositeParamObjsAttribute,
    Constant,
    Custom,
    Integrated,
    Linear,
    LogisticRamp,
    ParameterCallable,
    ParameterField,
    ParamObjsAttribute,
    PiecewiseConstant,
    QuinticRamp,
)
from ._src.xfm.translate import TimeDependentTranslationParameter

_DEPRECATED_NAMES = {
    "ConstantParameter": Constant,
    "LinearParameter": Linear,
    "CustomParameter": Custom,
}


def __getattr__(name: str) -> Any:
    """Serve the old parameter class names, with a warning."""
    if (new := _DEPRECATED_NAMES.get(name)) is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    warnings.warn(
        f"`{name}` is deprecated; use `{new.__name__}`.",
        DeprecationWarning,
        stacklevel=2,
    )
    return new
