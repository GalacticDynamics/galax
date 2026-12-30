# Parameters

Potential parameters are callables of time. This page lists the parameter
classes, from a constant to ramps and your own functions, `eval_params`, which
evaluates every parameter of a potential at once, and the mappings that hold a
potential's parameter fields.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`params.ParameterField`][galax.potential.params.ParameterField] |  |
| [`params.AbstractParameter`][galax.potential.params.AbstractParameter] | Abstract base class for Parameters on a Potential. |
| [`params.ParameterCallable`][galax.potential.params.ParameterCallable] | Protocol for a Parameter callable. |
| `galax.potential.params.Constant` | |
| `galax.potential.params.Linear` | |
| `galax.potential.params.Integrated` | |
| `galax.potential.params.QuinticRamp` | |
| `galax.potential.params.LogisticRamp` | |
| `galax.potential.params.PiecewiseConstant` | |
| [`params.Custom`][galax.potential.params.Custom] | User-defined Parameter. |
| [`params.TimeDependentTranslationParameter`][galax.potential.params.TimeDependentTranslationParameter] | A translation given by its values at some times, interpolated by a cubic spline. |
| `galax.potential.params.AbstractParamObjsAttribute` | |
| `galax.potential.params.ParamObjsAttribute` | |
| `galax.potential.params.CompositeParamObjsAttribute` | |
| [`params.eval_params`][galax.potential.params.eval_params] | Evaluate the parameters of a potential at time ``t``. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
