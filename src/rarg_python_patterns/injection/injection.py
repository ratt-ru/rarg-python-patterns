"""Build a callee's arguments by injection: each parameter names the value it
needs, and the value is looked up by that name in keyword arguments and mappings,
or built by an :class:`Injectable` class."""

from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
  "Alias",
  "Binding",
  "DimNames",
  "Dimensioned",
  "Dims",
  "DimsArray",
  "Injectable",
  "InjectionError",
  "resolve",
]

DimNames = tuple[str, ...]
"""The dimension names of an array, such as ``("time", "antenna_name")``"""

DimsArray = tuple[DimNames, Any]
"""An array with its dimension names, as the ``(dims, array)`` tuple xarray's
``Dataset`` constructor takes. A value in this form is read as a
:class:`Dimensioned`."""


class InjectionError(TypeError):
  """The arguments of a call couldn't all be built."""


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

    frequency: Annotated[ArrayLike, Alias("chan_freq", "CHAN_FREQ")]
  """


class Dims(_Names):
  """The default dimension names of an array parameter.

  Written as ``Annotated`` metadata::

    data: Annotated[ArrayLike, Dims("time", "antenna_name")]

  A plain array, such as a NumPy array, passed for the parameter must have this
  many dimensions, and ``inject`` receives it as a :class:`Dimensioned` with
  these names. A ``DataArray`` or a :class:`Dimensioned` keeps its own. ``inject``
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


def resolve(
  callee: Callable,
  positional: Mapping[str, Any],
  mappings: tuple[Mapping, ...],
  kw: Mapping[str, Any],
  *,
  bindings: Mapping[str, Any] | None = None,
  explicit: Mapping[str, Any] | None = None,
) -> tuple:
  """Return the arguments to call ``callee`` with.

  ``callee``'s signature is read through any wrapper that sets ``__wrapped__``,
  such as ``functools.wraps`` or numba's dispatcher. Each of its parameters
  takes, in order of preference:

  1. its value in ``explicit``, unchanged, such as a configuration. Only
     ``callee`` sees these;
  2. what its entry in ``bindings`` builds: an :class:`Injectable` class, a
     :class:`Binding` from ``Cls.using(...)``, a ready-built :class:`Injectable`,
     or a tuple of these;
  3. a value looked up by name.

  A name is looked up in ``positional``, then ``kw``, then each of ``mappings`` in
  turn, such as xarray Datasets. In each, the parameter's own name is tried, then
  its :class:`Alias` names, and the first match wins. A value may be a plain
  array, a ``DataArray``, a :data:`DimsArray` ``(dims, array)`` tuple, or
  anything else.

  ``callee`` gets an array without its dims. ``inject`` gets each value as given,
  except that a :data:`DimsArray` arrives as a :class:`Dimensioned`, and so does
  a plain array for a parameter with :class:`Dims`. An :class:`Injectable` is
  always passed as given.

  No ``inject`` is called unless every argument can be built.

  Raises:
    InjectionError: listing every problem: missing arguments, arrays with the wrong
      number of dimensions or backed by dask, and keyword arguments in ``kw``
      that repeat ``positional`` or that nothing used.
  """
  bindings = bindings or {}
  explicit = explicit or {}
  func = inspect.unwrap(callee)
  plan = _Plan(func, positional, mappings, kw)
  steps: list[_Value | _Tuple | _Construct] = []
  for p in _parameters(func):
    path = f"{func.__qualname__}.{p.name}"
    if p.name in explicit:
      steps.append(_Value(explicit[p.name]))
    elif p.name in bindings:
      steps.append(plan.bind(bindings[p.name], path))
    else:
      steps.append(_Value(plan.for_callee(plan.lookup(p, path), p)))
  plan.check()
  return tuple(step.build() for step in steps)


_MISSING = object()


@dataclass(frozen=True)
class _Parameter:
  name: str
  names: tuple[str, ...]
  default: Any
  dims: tuple[str, ...] | None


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
  out = []
  for name, parameter in list(inspect.signature(func).parameters.items())[skip:]:
    metadata = getattr(hints.get(name), "__metadata__", ())
    alias = _single_metadata(metadata, Alias, func, name)
    dims = _single_metadata(metadata, Dims, func, name)
    empty = parameter.default is parameter.empty
    out.append(
      _Parameter(
        name,
        (name, *(alias.names if alias else ())),
        _MISSING if empty else parameter.default,
        dims.names if dims else None,
      )
    )
  return tuple(out)


def _single_metadata(metadata: tuple, cls: type, func: Callable, name: str) -> Any:
  found = [m for m in metadata if isinstance(m, cls)]
  if len(found) > 1:
    raise TypeError(
      f"{func.__qualname__} parameter {name!r} has more than one {cls.__name__}"
    )
  return found[0] if found else None


@dataclass(frozen=True)
class _Value:
  value: Any

  def build(self) -> Any:
    return self.value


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

  def __init__(
    self,
    func: Callable,
    positional: Mapping[str, Any],
    mappings: tuple[Mapping, ...],
    kw: Mapping[str, Any],
  ):
    self.func = func
    self.sources = (positional, kw, *mappings)
    self.kw = kw
    duplicates = [name for name in kw if name in positional]
    # A duplicate is reported as such, not again as unused
    self.used = set(duplicates)
    self.problems = [f"{name!r} is given positionally and in kw" for name in duplicates]

  def lookup(self, parameter: _Parameter, path: str) -> Any:
    for source in self.sources:
      for name in parameter.names:
        if name in source:
          if source is self.kw:
            self.used.add(name)
          return self.dims_array(source[name], parameter)
    if parameter.default is _MISSING:
      tried = ", ".join(parameter.names)
      self.problems.append(f"missing: {path} {parameter.name!r} (tried {tried})")
    return parameter.default

  def bind(self, binding: Any, path: str) -> _Value | _Tuple | _Construct:
    if isinstance(binding, tuple):
      return _Tuple(tuple(self.bind(b, f"{path}[{i}]") for i, b in enumerate(binding)))
    if isinstance(binding, Injectable):
      return _Value(binding)
    if isinstance(binding, type) and issubclass(binding, Injectable):
      binding = Binding(binding, {})
    if not isinstance(binding, Binding):
      raise TypeError(
        f"{path} is bound to {binding!r}: bind an Injectable class, "
        f"Cls.using(...), an Injectable or a tuple of these"
      )
    path = f"{path} ({binding.cls.__qualname__})"
    if unknown := binding.unknown_renames():
      self.problems.append(f"{path} has no parameters {unknown} to rename")
    kwargs = {}
    for p in binding.parameters():
      value = self.lookup(p, path)
      if value is not _MISSING:
        kwargs[p.name] = self.for_constructor(value, p)
    return _Construct(binding.cls, kwargs)

  def for_constructor(self, value: Any, parameter: _Parameter) -> Any:
    """A value as ``inject`` takes it"""
    self.refuse_dask(_data(value), parameter)
    if dims := self.default_dims(value, parameter):
      return Dimensioned(value, dims)
    return value

  def for_callee(self, value: Any, parameter: _Parameter) -> Any:
    """A value as the callee takes it"""
    data = _data(value)
    self.refuse_dask(data, parameter)
    self.default_dims(value, parameter)
    return data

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

  def refuse_dask(self, data: Any, parameter: _Parameter) -> None:
    if type(data).__module__.partition(".")[0] == "dask":
      self.problems.append(f"{parameter.name!r} is a dask array: compute it first")

  def check(self) -> None:
    unused = [repr(name) for name in self.kw if name not in self.used]
    if unused:
      self.problems.append(f"unused keyword arguments: {', '.join(unused)}")
    if self.problems:
      lines = "\n".join(f"  {p}" for p in self.problems)
      name = self.func.__qualname__
      raise InjectionError(f"can't build the arguments of {name}:\n{lines}")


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


def _is_data_array(value: Any) -> bool:
  """An xarray ``DataArray``, by duck typing. ``coords`` tells it apart from
  other objects with ``dims`` and ``data``, such as a term."""
  return all(hasattr(value, a) for a in ("dims", "data", "coords"))


def _data(value: Any) -> Any:
  """The array in a :class:`Dimensioned` or a ``DataArray``, else value"""
  if isinstance(value, Injectable):
    return value
  if isinstance(value, Dimensioned) or _is_data_array(value):
    return value.data
  return value
