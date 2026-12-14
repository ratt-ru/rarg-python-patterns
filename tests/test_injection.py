import functools
from typing import Annotated, Any

import numpy as np
import pytest
import xarray as xr

from rarg_python_patterns.injection import (
  LOOKUP,
  Alias,
  Dimensioned,
  Dims,
  Injectable,
  InjectionError,
  Lookup,
  resolve,
)


def kernel(
  uvw: Annotated[Any, Dims("row", "uvw_label")],
  /,
  *mappings,
  frequency: Annotated[Any, Alias("chan_freq", "CHAN_FREQ")] = LOOKUP,
  flag: Annotated[Any, Alias("FLAG")] = Lookup(default=None),
  bindings=None,
  nthreads=None,
  **kw,
):
  return resolve(kernel, locals(), **(bindings or {}))


UVW = np.zeros((2, 3))


def gridding(
  uvw: Annotated[Any, Dims("row", "uvw_label")],
  /,
  *mappings,
  frequency: Annotated[Any, Dims("frequency")] = LOOKUP,
  **kw,
):
  return resolve(gridding, locals())


# Positional-only values


def test_a_positional_value_is_in_the_namespace():
  assert kernel(UVW, frequency=1)["uvw"] is UVW


def test_a_positional_data_array_is_unwrapped():
  uvw = xr.DataArray(UVW, dims=("row", "uvw_label"))
  assert kernel(uvw, frequency=1)["uvw"] is UVW


def test_a_positional_dims_array_tuple_is_unwrapped():
  assert kernel((("row", "uvw_label"), UVW), frequency=1)["uvw"] is UVW


def test_a_positional_array_with_the_wrong_ndim_for_its_dims_raises():
  with pytest.raises(InjectionError, match="'uvw' has 1 dimensions, but its default"):
    kernel(np.zeros(3), frequency=1)


def test_a_positional_data_array_with_other_dims_raises():
  uvw = xr.DataArray(UVW, dims=("row", "x"))
  with pytest.raises(InjectionError, match=r"'uvw' has dims \('row', 'x'\), but"):
    kernel(uvw, frequency=1)


def test_a_positional_dims_array_tuple_with_other_dims_raises():
  with pytest.raises(InjectionError, match="'uvw' has dims"):
    kernel((("uvw_label", "row"), UVW), frequency=1)


def test_a_positional_dimensioned_with_other_dims_raises():
  with pytest.raises(InjectionError, match="'uvw' has dims"):
    kernel(Dimensioned(UVW, ("row", "x")), frequency=1)


def test_a_looked_up_data_array_with_other_dims_raises():
  data = xr.DataArray(np.zeros(3), dims=("chan",))
  with pytest.raises(InjectionError, match="'frequency' has dims"):
    gridding(UVW, {"frequency": data})


def test_a_looked_up_data_array_with_its_dims_is_unwrapped():
  data = xr.DataArray(np.zeros(3), dims=("frequency",))
  assert gridding(UVW, frequency=data)["frequency"] is data.data


def test_a_kw_name_duplicating_a_positional_value_raises():
  with pytest.raises(InjectionError, match="'uvw' is given positionally and in kw"):
    kernel(UVW, frequency=1, uvw=2)


def test_an_alias_on_a_positional_parameter_raises():
  def aliased(uvw: Annotated[Any, Alias("UVW")], /, *mappings, **kw):
    return resolve(aliased, locals())

  with pytest.raises(TypeError, match="positional-only 'uvw' can't have an Alias"):
    aliased(UVW)


# Lookup parameters


def test_a_lookup_parameter_is_found_in_a_mapping():
  assert kernel(UVW, {"frequency": 3})["frequency"] == 3


def test_a_lookup_parameter_is_found_under_an_alias():
  assert kernel(UVW, {"CHAN_FREQ": 3})["frequency"] == 3


def test_the_first_alias_wins_when_two_match_in_one_mapping():
  assert kernel(UVW, {"CHAN_FREQ": 3, "chan_freq": 4})["frequency"] == 4


def test_an_earlier_mapping_wins_whatever_name_matches():
  assert kernel(UVW, {"CHAN_FREQ": 3}, {"frequency": 4})["frequency"] == 3


def test_kw_wins_over_the_mappings():
  assert kernel(UVW, {"frequency": 3}, chan_freq=5)["frequency"] == 5


def test_a_value_passed_for_a_lookup_parameter_wins():
  assert kernel(UVW, {"frequency": 3}, frequency=6)["frequency"] == 6


def test_an_optional_lookup_parameter_takes_its_default():
  assert kernel(UVW, frequency=1)["flag"] is None


def test_a_missing_lookup_parameter_raises():
  with pytest.raises(
    InjectionError,
    match=r"kernel 'frequency' \(tried frequency, chan_freq, CHAN_FREQ\)",
  ):
    kernel(UVW, {})


def test_the_namespace_gets_a_data_arrays_data():
  frequency = np.ones(4)
  ds = xr.Dataset({"CHAN_FREQ": (("frequency",), frequency)})
  assert kernel(UVW, ds)["frequency"] is frequency


def test_the_namespace_gets_a_dataset_coordinate_as_numpy():
  ds = xr.Dataset(coords={"frequency": [1.0, 2.0]})
  assert isinstance(kernel(UVW, ds)["frequency"], np.ndarray)


def test_unused_mapping_keys_are_ignored():
  assert kernel(UVW, {"frequency": 1, "WEIGHT": 2})["frequency"] == 1


def test_an_unused_kw_name_raises():
  with pytest.raises(InjectionError, match="unused keyword arguments: 'nthread'"):
    kernel(UVW, frequency=1, nthread=4)


def test_controls_are_not_in_the_namespace():
  assert set(kernel(UVW, frequency=1, nthreads=4)) == {"uvw", "frequency", "flag"}


def test_a_wrapped_function_is_read_through_its_wrapper():
  def decorate(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
      return f(*args, **kwargs)

    return wrapper

  @decorate
  def wrapped(uvw, /, *mappings, frequency=LOOKUP, **kw):
    return resolve(wrapped, locals())

  assert wrapped(1, {"frequency": 2}) == {"uvw": 1, "frequency": 2}


def test_a_positional_or_keyword_parameter_raises():
  def loose(uvw, *mappings, **kw):
    return resolve(loose, locals())

  with pytest.raises(TypeError, match="'uvw' must be positional-only or keyword-only"):
    loose(UVW)


def test_values_missing_a_parameter_raise():
  def early(uvw, /, *mappings, **kw):
    return resolve(early, {"uvw": uvw})

  with pytest.raises(TypeError, match="pass locals\\(\\) first thing in .*early"):
    early(UVW)


# Bindings


class Term(Injectable):
  data: Any
  time: Any
  kind: str

  @classmethod
  def inject(cls, data, time, kind="full"):
    self = cls()
    self.data, self.time, self.kind = data, time, kind
    return self


def test_a_bound_class_is_built_by_inject_from_looked_up_values():
  namespace = kernel(UVW, {"data": 2, "time": 3}, frequency=1, bindings={"term": Term})
  term = namespace["term"]
  assert (term.data, term.time, term.kind) == (2, 3, "full")


def test_inject_sees_positional_values():
  class NeedsUvw(Injectable):
    @classmethod
    def inject(cls, uvw):
      self = cls()
      self.uvw = uvw
      return self

  term = kernel(UVW, frequency=1, bindings={"t": NeedsUvw})["t"]
  assert term.uvw.data is UVW and term.uvw.dims == ("row", "uvw_label")


def test_inject_sees_a_value_passed_for_a_lookup_parameter():
  class NeedsFrequency(Injectable):
    @classmethod
    def inject(cls, frequency):
      self = cls()
      self.frequency = frequency
      return self

  assert kernel(UVW, frequency=7, bindings={"t": NeedsFrequency})["t"].frequency == 7


def test_a_kw_name_used_by_inject_is_not_unused():
  namespace = kernel(UVW, frequency=1, data=2, time=3, bindings={"term": Term})
  assert namespace["term"].data == 2


def test_a_subclass_inherits_inject():
  class Subterm(Term):
    pass

  term = kernel(UVW, {"data": 2, "time": 3}, frequency=1, bindings={"t": Subterm})["t"]
  assert isinstance(term, Subterm) and term.data == 2


def test_a_rename_is_looked_up_in_place_of_the_parameter_name():
  mapping = {"data": 2, "gain": 5, "time": 3}
  bindings = {"term": Term.using(data="gain")}
  assert kernel(UVW, mapping, frequency=1, bindings=bindings)["term"].data == 5


def test_a_renamed_parameter_is_not_looked_up_under_its_own_name():
  bindings = {"term": Term.using(data="gain")}
  with pytest.raises(InjectionError, match=r"'data' \(tried gain\)"):
    kernel(UVW, {"data": 2, "time": 3}, frequency=1, bindings=bindings)


def test_a_rename_of_an_unknown_parameter_raises():
  bindings = {"term": Term.using(flux="f")}
  with pytest.raises(InjectionError, match=r"has no parameters \['flux'\] to rename"):
    kernel(UVW, {"data": 2, "time": 3}, frequency=1, bindings=bindings)


def test_a_rename_replaces_the_parameters_aliases():
  class Aliased(Injectable):
    @classmethod
    def inject(cls, data: Annotated[Any, Alias("DATA")]):
      return cls()

  bindings = {"term": Aliased.using(data="gain")}
  with pytest.raises(InjectionError, match=r"'data' \(tried gain\)"):
    kernel(UVW, {"DATA": 1}, frequency=1, bindings=bindings)


def test_a_tuple_of_bindings_builds_a_tuple_in_order():
  bindings = {"chain": (Gridded.using(data="gain"), Term.using(data="gain"))}
  mapping = {"gain": np.zeros((2, 3)), "time": 1}
  gridded_term, term = kernel(UVW, mapping, frequency=1, bindings=bindings)["chain"]
  assert isinstance(gridded_term, Gridded) and isinstance(term, Term)


def test_a_binding_named_like_a_parameter_raises():
  with pytest.raises(TypeError, match="binding 'frequency' is also a parameter"):
    kernel(UVW, frequency=1, bindings={"frequency": Term})


def test_a_binding_to_anything_but_an_injectable_raises():
  with pytest.raises(TypeError, match="is bound to"):
    kernel(UVW, frequency=1, bindings={"t": object()})


def test_every_problem_is_reported_in_one_error():
  with pytest.raises(InjectionError) as e:
    kernel(UVW, {}, nthread=4, bindings={"term": Term})
  message = str(e.value)
  assert "kernel 'frequency' (tried frequency, chan_freq, CHAN_FREQ)" in message
  assert "'data' (tried data)" in message
  assert "unused keyword arguments: 'nthread'" in message


def test_nothing_is_built_when_anything_is_missing():
  built = []

  class Recorded(Injectable):
    @classmethod
    def inject(cls, data):
      built.append(data)
      return cls()

  with pytest.raises(InjectionError):
    kernel(UVW, {"data": 1}, bindings={"term": Recorded})
  assert built == []


# Dims for inject


class Gridded(Injectable):
  data: Any

  @classmethod
  def inject(cls, data: Annotated[Any, Dims("time", "antenna_name")]):
    self = cls()
    self.data = data
    return self


def gridded(value):
  namespace = kernel(UVW, {"data": value}, frequency=1, bindings={"t": Gridded})
  return namespace["t"].data


def test_a_numpy_array_takes_the_default_dims():
  data = np.zeros((2, 3))
  value = gridded(data)
  assert value.data is data and value.dims == ("time", "antenna_name")


def test_a_data_array_keeps_its_own_dims():
  value = gridded(xr.DataArray(np.zeros(3), dims=("antenna_name",)))
  assert value.dims == ("antenna_name",)


def test_a_dimensioned_keeps_its_own_dims():
  assert gridded(Dimensioned(np.zeros(4), ("frequency",))).dims == ("frequency",)


def test_a_dims_array_tuple_gives_inject_its_dims():
  data = np.zeros(4)
  value = gridded((("frequency",), data))
  assert value.data is data and value.dims == ("frequency",)


def test_a_dims_array_tuple_with_the_wrong_ndim_raises():
  with pytest.raises(InjectionError, match="'data' has 1 dimensions, but dims"):
    gridded((("time", "antenna_name"), np.zeros(3)))


def test_a_numpy_array_with_the_wrong_ndim_for_the_default_raises():
  with pytest.raises(InjectionError, match="has 1 dimensions, but its default dims"):
    gridded(np.zeros(3))


def test_a_tuple_of_other_values_is_passed_unchanged():
  assert gridded((1, 2)) == (1, 2)


def test_a_parameter_without_dims_gets_its_value_unchanged():
  data = xr.DataArray(np.zeros(3), dims=("antenna_name",))
  mapping = {"data": data, "time": 3}
  assert kernel(UVW, mapping, frequency=1, bindings={"t": Term})["t"].data is data


# Ready-built Injectables


class Term2D(Injectable):
  """A stand-in for a StructRef term: an Injectable with .dims and .data"""

  dims = ("time", "antenna_name")
  data = np.zeros((2, 3))

  @classmethod
  def inject(cls, data):
    return cls()


def test_a_ready_built_injectable_in_a_binding_raises():
  with pytest.raises(TypeError, match=r"kernel\.t is bound to a ready-built Term2D"):
    kernel(UVW, frequency=1, bindings={"t": Term2D()})


def test_a_ready_built_injectable_in_a_tuple_binding_raises():
  with pytest.raises(TypeError, match=r"\.t\[1\] is bound to a ready-built Term2D"):
    bindings = {"t": (Term.using(data="gain"), Term2D())}
    kernel(UVW, {"gain": np.zeros(3), "time": 1}, frequency=1, bindings=bindings)


def test_a_ready_built_injectable_found_by_lookup_is_passed_through():
  term = Term2D()
  assert kernel(UVW, frequency=term)["frequency"] is term


class DimsAndData:
  """Not a DataArray, though it has .dims and .data"""

  dims = ("antenna_name",)
  data = np.zeros(3)


def test_a_value_with_dims_and_data_but_no_coords_is_passed_unchanged():
  value = DimsAndData()
  assert kernel(UVW, frequency=value)["frequency"] is value


# Defining an Injectable


def test_an_injectable_without_inject_raises_when_defined():
  with pytest.raises(TypeError, match="must define a classmethod inject"):

    class Uninjectable(Injectable):
      pass


def test_an_inject_that_is_not_a_classmethod_raises_when_defined():
  with pytest.raises(TypeError, match="must define a classmethod inject"):

    class Plain(Injectable):
      def inject(self, data):
        pass


def test_an_inject_without_named_parameters_raises_when_defined():
  with pytest.raises(TypeError, match="takes \\*args"):

    class Unnamed(Injectable):
      @classmethod
      def inject(cls, *args):
        pass
