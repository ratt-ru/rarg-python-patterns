"""Build the values a function passes on by injection: each value is named by a
parameter, and found by that name in keyword arguments and mappings, or built
by an :class:`Injectable` class from values found the same way."""

from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
  "LOOKUP",
  "Alias",
  "Binding",
  "DimNames",
  "Dimensioned",
  "Dims",
  "DimsArray",
  "Injectable",
  "InjectionError",
  "Lookup",
  "resolve",
]

DimNames = tuple[str, ...]
"""The dimension names of an array, such as ``("time", "antenna_name")``"""

DimsArray = tuple[DimNames, Any]
"""An array with its dimension names, as the ``(dims, array)`` tuple xarray's
``Dataset`` constructor takes. A value in this form is read as a
:class:`Dimensioned`."""


class InjectionError(TypeError):
  """The values of a call couldn't all be found or built."""


_MISSING = object()


class Lookup:
  """The default of a keyword-only parameter whose value :func:`resolve` looks
  up, when the caller doesn't pass one. Use :data:`LOOKUP` for a required
  value, or ``Lookup(default=...)`` for an optional one."""

  __slots__ = ("default",)

  def __init__(self, default: Any = _MISSING):
    self.default = default

  def __repr__(self) -> str:
    if self.default is _MISSING:
      return "LOOKUP"
    return f"Lookup(default={self.default!r})"


LOOKUP = Lookup()
"""The default of a keyword-only parameter whose value is required and looked up"""


class _Names:
  """``Annotated`` metadata holding a tuple of names"""

  __slots__ = ("names",)

  def __init__(self, *names: str):
    self.names = names

  def __repr__(self) -> str:
    return f"{type(self).__name__}{self.names!r}"


class Alias(_Names):
  """Other names a parameter is looked up under, after its own name, in order.

  Written as ``Annotated`` metadata::

    frequency: Annotated[ArrayLike, Alias("chan_freq", "CHAN_FREQ")] = LOOKUP
  """


class Dims(_Names):
  """The default dimension names of an array parameter.

  Written as ``Annotated`` metadata::

    data: Annotated[ArrayLike, Dims("time", "antenna_name")]

  A plain array, such as a NumPy array, given for the parameter must have this
  many dimensions, and ``inject`` receives it as a :class:`Dimensioned` with
  these names. A ``DataArray``, a :data:`DimsArray` or a :class:`Dimensioned` keeps
  its own: on a parameter of the resolving function they must equal these, since
  the namespace holds the bare array; on an ``inject`` parameter, ``inject``
  checks which dims it supports.
  """


@dataclass(frozen=True)
class Dimensioned:
  """An array with dimension names, like a minimal xarray ``DataArray``.

  Pass one to give a plain array dims other than its parameter's default.
  """

  data: Any
  dims: DimNames

  def __post_init__(self):
    object.__setattr__(self, "dims", tuple(self.dims))
    if len(self.dims) != self.data.ndim:
      raise ValueError(
        f"dims {self.dims} don't match an array with {self.data.ndim} dimensions"
      )


class Injectable:
  """Mixin for a class built by injection.

  A subclass defines the classmethod ``inject``, the factory injection calls,
  separate from the class's own constructor. Each of its parameters is looked up
  by its name and its :class:`Alias` names, and those without defaults are
  required. ``inject`` turns what it's given into what the constructor takes,
  such as a :class:`Dimensioned` into its dims and a contiguous array.
  """

  def __init_subclass__(cls, **kwargs):
    super().__init_subclass__(**kwargs)
    if not isinstance(inspect.getattr_static(cls, "inject", None), classmethod):
      raise TypeError(f"{cls.__qualname__} must define a classmethod inject")
    _check_named(cls.inject.__func__, skip=1)

  @classmethod
  def using(cls, **renames: str) -> Binding:
    """Bind this class, looking ``inject``'s parameters up under new names.

    A rename replaces the parameter's own name and its aliases:
    ``JonesData.using(data="gain")`` looks ``data`` up only as ``gain``.
    """
    return Binding(cls, renames)


@dataclass(frozen=True)
class Binding:
  """An :class:`Injectable` class, with renames for its parameters."""

  cls: type[Injectable]
  renames: Mapping[str, str]

  def parameters(self) -> tuple[_Parameter, ...]:
    """The parameters of ``inject``, with renames applied"""
    return tuple(
      replace(p, names=(self.renames[p.name],)) if p.name in self.renames else p
      for p in self._inject_parameters()
    )

  def unknown_renames(self) -> list[str]:
    known = {p.name for p in self._inject_parameters()}
    return sorted(set(self.renames) - known)

  def _inject_parameters(self) -> tuple[_Parameter, ...]:
    return _parameters(self.cls.inject.__func__, skip=1)  # type: ignore[attr-defined]


def resolve(func: Callable, values: Mapping[str, Any], /, **bindings: Any) -> dict:
  """Return the namespace ``func`` passes on: its positional values, its looked-up
  values and what ``bindings`` build, each by name.

  Call it first thing in ``func``, as ``resolve(func, locals(), **bindings)``.
  ``func``'s signature is read through any wrapper that sets ``__wrapped__``,
  such as ``functools.wraps``, and must be ``f(a, b, /, *mappings, <keyword-only>,
  **kw)``:

  - each positional-only parameter is a value given directly. It can have
    :class:`Dims`, but not an :class:`Alias`;
  - each keyword-only parameter whose default is :data:`LOOKUP` or a
    :class:`Lookup` is a value looked up, unless the caller passed it. Other
    keyword-only parameters are controls, and are left alone;
  - ``*mappings`` and ``**kw`` are where values are looked up.

  A name is looked up in the positional and looked-up values, then ``kw``, then
  each of ``mappings`` in turn, such as xarray Datasets. In each, the parameter's
  own name is tried, then its :class:`Alias` names, and the first match wins.

  Each binding is an :class:`Injectable` class, a :class:`Binding` from
  ``Cls.using(...)``, or a tuple of these. A class is built by its ``inject``,
  whose parameters are looked up the same way. A ready-built :class:`Injectable`
  isn't a binding: its class builds it from values found by name instead.

  A value may be a plain array, a ``DataArray``, a :data:`DimsArray` ``(dims,
  array)`` tuple, or anything else. The namespace holds arrays without their
  dims. ``inject`` gets each value as given, except that a :data:`DimsArray`
  arrives as a :class:`Dimensioned`, and so does a plain array for a parameter
  with :class:`Dims`. An :class:`Injectable` is always passed as given.

  No ``inject`` is called unless every value can be found.

  Raises:
    InjectionError: listing every problem: missing values, arrays with the wrong
      number of dimensions, arrays given to ``func`` whose own dims differ from
      its parameter's :class:`Dims`, keyword arguments in ``kw`` that repeat a
      positional value or that nothing used, and renames of parameters
      ``inject`` doesn't have.
    TypeError: if ``func``'s signature or a binding is malformed.
  """
  func = inspect.unwrap(func)
  signature = _signature(func)
  qualname = func.__qualname__
  for name in signature.names:
    if name not in values:
      raise TypeError(f"values lacks {name!r}: pass locals() first thing in {qualname}")
  for key in bindings:
    if key in signature.names:
      raise TypeError(f"{qualname}'s binding {key!r} is also a parameter")

  mappings = values[signature.mappings] if signature.mappings else ()
  kw = values[signature.kw] if signature.kw else {}
  plan = _Plan(qualname, mappings, kw)
  for p in signature.positional:
    plan.add_named(p, plan.dims_array(values[p.name], p))
  for p in signature.lookups:
    value = values[p.name]
    if isinstance(value, Lookup):
      value = plan.lookup(p, qualname)
    plan.add_named(p, plan.dims_array(value, p))
  steps = {
    key: plan.bind(binding, f"{qualname}.{key}") for key, binding in bindings.items()
  }
  plan.check()
  namespace = {name: _data(value) for name, value in plan.named.items()}
  namespace.update((key, step.build()) for key, step in steps.items())
  return namespace


@dataclass(frozen=True)
class _Parameter:
  name: str
  names: tuple[str, ...]
  default: Any
  dims: tuple[str, ...] | None


@dataclass(frozen=True)
class _Signature:
  """A function that resolves its values, read once"""

  positional: tuple[_Parameter, ...]
  lookups: tuple[_Parameter, ...]
  mappings: str | None
  kw: str | None
  names: tuple[str, ...]


@functools.cache
def _signature(func: Callable) -> _Signature:
  hints = typing.get_type_hints(func, include_extras=True)
  positional, lookups, names = [], [], []
  mappings = kw = None
  for name, parameter in inspect.signature(func).parameters.items():
    names.append(name)
    if parameter.kind == parameter.VAR_POSITIONAL:
      mappings = name
    elif parameter.kind == parameter.VAR_KEYWORD:
      kw = name
    elif parameter.kind == parameter.POSITIONAL_OR_KEYWORD:
      raise TypeError(
        f"{func.__qualname__}'s {name!r} must be positional-only or keyword-only"
      )
    elif parameter.kind == parameter.POSITIONAL_ONLY:
      p = _parameter(func, hints, name, _MISSING)
      if p.names != (name,):
        raise TypeError(
          f"{func.__qualname__}'s positional-only {name!r} can't have an Alias"
        )
      positional.append(p)
    elif isinstance(parameter.default, Lookup):
      lookups.append(_parameter(func, hints, name, parameter.default.default))
  return _Signature(tuple(positional), tuple(lookups), mappings, kw, tuple(names))


def _check_named(func: Callable, skip: int = 0) -> None:
  """Raise if func, after its first skip parameters, takes ``*args`` or ``**kw``"""
  for name, parameter in list(inspect.signature(func).parameters.items())[skip:]:
    if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
      stars = "*" if parameter.kind == parameter.VAR_POSITIONAL else "**"
      raise TypeError(
        f"{func.__qualname__} takes {stars}{name}: "
        f"injection needs every parameter named"
      )


@functools.cache
def _parameters(func: Callable, skip: int = 0) -> tuple[_Parameter, ...]:
  """The parameters of func after the first skip (``cls``, for inject)"""
  _check_named(func, skip)
  hints = typing.get_type_hints(func, include_extras=True)
  return tuple(
    _parameter(
      func,
      hints,
      name,
      _MISSING if parameter.default is parameter.empty else parameter.default,
    )
    for name, parameter in list(inspect.signature(func).parameters.items())[skip:]
  )


def _parameter(func: Callable, hints: dict, name: str, default: Any) -> _Parameter:
  metadata = getattr(hints.get(name), "__metadata__", ())
  alias = _single_metadata(metadata, Alias, func, name)
  dims = _single_metadata(metadata, Dims, func, name)
  return _Parameter(
    name,
    (name, *(alias.names if alias else ())),
    default,
    dims.names if dims else None,
  )


def _single_metadata(metadata: tuple, cls: type, func: Callable, name: str) -> Any:
  found = [m for m in metadata if isinstance(m, cls)]
  if len(found) > 1:
    raise TypeError(
      f"{func.__qualname__} parameter {name!r} has more than one {cls.__name__}"
    )
  return found[0] if found else None


@dataclass(frozen=True)
class _Tuple:
  steps: tuple

  def build(self) -> tuple:
    return tuple(step.build() for step in self.steps)


@dataclass(frozen=True)
class _Construct:
  cls: type[Injectable]
  kwargs: dict[str, Any]

  def build(self) -> Any:
    return self.cls.inject(**self.kwargs)  # type: ignore[attr-defined]


class _Plan:
  """The argument namespace of one call, and the problems found in it"""

  def __init__(self, qualname: str, mappings: tuple, kw: Mapping[str, Any]):
    self.qualname = qualname
    self.named: dict[str, Any] = {}
    self.sources = (self.named, kw, *mappings)
    self.kw = kw
    self.used: set[str] = set()
    self.problems: list[str] = []

  def add_named(self, parameter: _Parameter, value: Any) -> None:
    """Add a positional or looked-up value, checking it against its Dims"""
    if parameter.name in self.kw:
      self.problems.append(f"{parameter.name!r} is given positionally and in kw")
      # Reported as a duplicate, not again as unused
      self.used.add(parameter.name)
    if dims := self.default_dims(value, parameter):
      value = Dimensioned(value, dims)
    elif parameter.dims is not None and _has_dims(value):
      # The namespace drops these dims, so the function can't check them itself
      if tuple(value.dims) != parameter.dims:
        self.problems.append(
          f"{parameter.name!r} has dims {tuple(value.dims)}, but its parameter's "
          f"dims are {parameter.dims}"
        )
    self.named[parameter.name] = value

  def lookup(self, parameter: _Parameter, path: str) -> Any:
    for source in self.sources:
      for name in parameter.names:
        if name in source:
          if source is self.kw:
            self.used.add(name)
          return source[name]
    if parameter.default is _MISSING:
      tried = ", ".join(parameter.names)
      self.problems.append(f"missing: {path} {parameter.name!r} (tried {tried})")
    return parameter.default

  def bind(self, binding: Any, path: str) -> _Tuple | _Construct:
    if isinstance(binding, tuple):
      return _Tuple(tuple(self.bind(b, f"{path}[{i}]") for i, b in enumerate(binding)))
    if isinstance(binding, Injectable):
      name = type(binding).__qualname__
      raise TypeError(
        f"{path} is bound to a ready-built {name}: bind {name} or "
        f"{name}.using(...), and pass the values it's built from by name"
      )
    if isinstance(binding, type) and issubclass(binding, Injectable):
      binding = Binding(binding, {})
    if not isinstance(binding, Binding):
      raise TypeError(
        f"{path} is bound to {binding!r}: bind an Injectable class, "
        f"Cls.using(...) or a tuple of these"
      )
    path = f"{path} ({binding.cls.__qualname__})"
    if unknown := binding.unknown_renames():
      self.problems.append(f"{path} has no parameters {unknown} to rename")
    kwargs = {}
    for p in binding.parameters():
      value = self.lookup(p, path)
      if value is not _MISSING:
        kwargs[p.name] = self.for_inject(self.dims_array(value, p), p)
    return _Construct(binding.cls, kwargs)

  def for_inject(self, value: Any, parameter: _Parameter) -> Any:
    """A value as ``inject`` takes it"""
    if dims := self.default_dims(value, parameter):
      return Dimensioned(value, dims)
    return value

  def default_dims(self, value: Any, parameter: _Parameter) -> tuple[str, ...] | None:
    """The default dims value takes, if it's a plain array for a parameter with
    them. Reports one whose number of dimensions doesn't match."""
    if parameter.dims is None or not _is_plain_array(value):
      return None
    if value.ndim != len(parameter.dims):
      self.problems.append(
        f"{parameter.name!r} has {value.ndim} dimensions, but its default dims are "
        f"{parameter.dims}: pass a DataArray or a Dimensioned"
      )
      return None
    return parameter.dims

  def dims_array(self, value: Any, parameter: _Parameter) -> Any:
    """value as a :class:`Dimensioned` if it's a :data:`DimsArray`, else value.
    Reports one whose dims don't match its array."""
    if not _is_dims_array(value):
      return value
    dims, data = value
    if len(dims) != data.ndim:
      self.problems.append(
        f"{parameter.name!r} has {data.ndim} dimensions, but dims {dims} were "
        f"given with it"
      )
      return value
    return Dimensioned(data, dims)

  def check(self) -> None:
    unused = [repr(name) for name in self.kw if name not in self.used]
    if unused:
      self.problems.append(f"unused keyword arguments: {', '.join(unused)}")
    if self.problems:
      lines = "\n".join(f"  {p}" for p in self.problems)
      raise InjectionError(f"can't resolve the values of {self.qualname}:\n{lines}")


def _is_dims_array(value: Any) -> bool:
  return (
    isinstance(value, tuple)
    and len(value) == 2
    and isinstance(value[0], tuple)
    and all(isinstance(d, str) for d in value[0])
    and hasattr(value[1], "ndim")
  )


def _is_plain_array(value: Any) -> bool:
  """An array without dims of its own, such as a NumPy array"""
  return (
    hasattr(value, "ndim")
    and not hasattr(value, "dims")
    and not isinstance(value, Injectable)
  )


def _has_dims(value: Any) -> bool:
  """A :class:`Dimensioned` or a ``DataArray``"""
  return isinstance(value, Dimensioned) or _is_data_array(value)


def _is_data_array(value: Any) -> bool:
  """An xarray ``DataArray``, by duck typing. ``coords`` tells it apart from
  other objects with ``dims`` and ``data``, such as a term."""
  return all(hasattr(value, a) for a in ("dims", "data", "coords"))


def _data(value: Any) -> Any:
  """The array in a :class:`Dimensioned`, a :data:`DimsArray` or a ``DataArray``,
  else value"""
  if isinstance(value, Injectable):
    return value
  if _has_dims(value):
    return value.data
  if _is_dims_array(value):
    return value[1]
  return value
