import functools
from typing import Annotated, Any

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from rarg_python_patterns.injection import (
  Alias,
  Dimensioned,
  Dims,
  Injectable,
  InjectionError,
  resolve,
)


def entry(uvw, frequency):
  pass


def test_parameters_are_looked_up_by_name_in_kw():
  uvw, frequency = np.zeros((3, 3)), np.ones(4)
  args = resolve(entry, {}, (), {"uvw": uvw, "frequency": frequency})
  assert args[0] is uvw and args[1] is frequency


def test_an_earlier_mapping_wins_over_a_later_one():
  first, second = {"uvw": 1, "frequency": 2}, {"uvw": 3, "frequency": 4}
  assert resolve(entry, {}, (first, second), {}) == (1, 2)


def test_kw_wins_over_the_mappings():
  assert resolve(entry, {}, ({"uvw": 1, "frequency": 2},), {"uvw": 5}) == (5, 2)


def test_positional_values_win_over_the_mappings():
  assert resolve(entry, {"uvw": 7}, ({"uvw": 1, "frequency": 2},), {}) == (7, 2)


def test_a_wrapped_callee_is_read_through_its_wrapper():
  @functools.wraps(entry)
  def wrapper(*args, **kwargs):
    return entry(*args, **kwargs)

  assert resolve(wrapper, {}, ({"uvw": 1, "frequency": 2},), {}) == (1, 2)


def aliased(frequency: Annotated[np.ndarray, Alias("chan_freq", "CHAN_FREQ")]):
  pass


def test_a_parameter_is_found_under_an_alias():
  assert resolve(aliased, {}, ({"CHAN_FREQ": 3},), {}) == (3,)


def test_the_first_alias_wins_when_two_match_in_one_mapping():
  assert resolve(aliased, {}, ({"CHAN_FREQ": 3, "chan_freq": 4},), {}) == (4,)


def test_an_earlier_source_wins_over_a_later_one_whatever_name_matches():
  assert resolve(aliased, {}, ({"CHAN_FREQ": 3}, {"frequency": 4}), {}) == (3,)


def test_a_second_alias_on_one_parameter_raises():
  def twice(frequency: Annotated[np.ndarray, Alias("a"), Alias("b")]):
    pass

  with pytest.raises(TypeError, match="more than one Alias"):
    resolve(twice, {}, ({"a": 1},), {})


def test_every_missing_name_is_reported_in_one_error():
  def needs(uvw, frequency: Annotated[np.ndarray, Alias("chan_freq")]):
    pass

  with pytest.raises(InjectionError) as e:
    resolve(needs, {}, ({},), {})
  message = str(e.value)
  assert "'uvw' (tried uvw)" in message
  assert "'frequency' (tried frequency, chan_freq)" in message


def test_a_kw_name_duplicating_a_positional_value_raises():
  with pytest.raises(InjectionError, match="'uvw' is given positionally and in kw"):
    resolve(entry, {"uvw": 1}, (), {"uvw": 2, "frequency": 3})


def test_an_unused_kw_name_raises():
  with pytest.raises(InjectionError, match="unused keyword arguments: 'nthread'"):
    resolve(entry, {}, (), {"uvw": 1, "frequency": 2, "nthread": 4})


def test_unused_mapping_keys_are_ignored():
  assert resolve(entry, {}, ({"uvw": 1, "frequency": 2, "FLAG": 3},), {}) == (1, 2)


def aliased_uvw(uvw: Annotated[np.ndarray, Alias("UVW")], frequency):
  pass


def test_the_callee_receives_a_data_arrays_data():
  uvw = np.zeros((2, 3))
  ds = xr.Dataset({"UVW": (("row", "uvw_label"), uvw), "frequency": [1.0, 2.0]})
  assert resolve(aliased_uvw, {}, (ds,), {})[0] is uvw


def test_the_callee_receives_a_dataset_coordinate_as_numpy():
  ds = xr.Dataset({"UVW": (("row", "uvw_label"), np.zeros((2, 3)))})
  ds = ds.assign_coords(frequency=[1.0, 2.0])
  assert isinstance(resolve(aliased_uvw, {}, (ds,), {})[1], np.ndarray)


class DimsAndData:
  """Not a DataArray, though it has .dims and .data, like a StructRef term"""

  dims = ("antenna_name",)
  data = np.zeros(3)


def test_a_value_with_dims_and_data_but_no_coords_is_passed_unchanged():
  value = DimsAndData()
  assert resolve(entry, {}, ({"uvw": value, "frequency": 1},), {})[0] is value


def test_a_dask_backed_array_raises():
  ds = xr.Dataset({"UVW": (("row", "uvw_label"), da.zeros((2, 3)))})
  with pytest.raises(InjectionError, match="'uvw' is a dask array: compute it first"):
    resolve(aliased_uvw, {}, (ds,), {"frequency": np.ones(2)})


class Term(Injectable):
  data: Any
  time: Any
  kind: str

  @classmethod
  def inject(cls, data, time, kind="full"):
    self = cls()
    self.data, self.time, self.kind = data, time, kind
    return self


def with_term(uvw, term):
  pass


def test_a_bound_class_is_built_by_inject_from_its_looked_up_parameters():
  _, term = resolve(
    with_term, {}, ({"uvw": 1, "data": 2, "time": 3},), {}, bindings={"term": Term}
  )
  assert (term.data, term.time, term.kind) == (2, 3, "full")


def test_a_subclass_inherits_inject():
  class Subterm(Term):
    pass

  _, term = resolve(
    with_term, {}, ({"uvw": 1, "data": 2, "time": 3},), {}, bindings={"term": Subterm}
  )
  assert isinstance(term, Subterm) and term.data == 2


def test_a_rename_is_looked_up_in_place_of_the_parameter_name():
  namespace = {"uvw": 1, "data": 2, "gain": 5, "time": 3}
  _, term = resolve(
    with_term, {}, (namespace,), {}, bindings={"term": Term.using(data="gain")}
  )
  assert term.data == 5


def test_a_renamed_parameter_is_not_looked_up_under_its_own_name():
  namespace = {"uvw": 1, "data": 2, "time": 3}
  with pytest.raises(InjectionError, match=r"'data' \(tried gain\)"):
    resolve(with_term, {}, (namespace,), {}, bindings={"term": Term.using(data="gain")})


def test_a_rename_of_an_unknown_parameter_raises():
  namespace = {"uvw": 1, "data": 2, "time": 3}
  with pytest.raises(InjectionError, match=r"has no parameters \['flux'\] to rename"):
    resolve(with_term, {}, (namespace,), {}, bindings={"term": Term.using(flux="f")})


def test_a_rename_replaces_the_parameters_aliases():
  class Aliased(Injectable):
    @classmethod
    def inject(cls, data: Annotated[np.ndarray, Alias("DATA")]):
      return cls()

  def needs(term):
    pass

  with pytest.raises(InjectionError, match=r"'data' \(tried gain\)"):
    resolve(
      needs, {}, ({"DATA": 1},), {}, bindings={"term": Aliased.using(data="gain")}
    )


class Gridded(Injectable):
  data: Any

  @classmethod
  def inject(cls, data: Annotated[np.ndarray, Dims("time", "antenna_name")]):
    self = cls()
    self.data = data
    return self


def with_gridded(term):
  pass


def gridded(value):
  (term,) = resolve(
    with_gridded, {}, ({"data": value},), {}, bindings={"term": Gridded}
  )
  return term.data


def test_a_numpy_array_takes_the_default_dims():
  data = np.zeros((2, 3))
  value = gridded(data)
  assert value.data is data and value.dims == ("time", "antenna_name")


def test_a_data_array_keeps_its_own_dims():
  value = gridded(xr.DataArray(np.zeros(3), dims=("antenna_name",)))
  assert value.dims == ("antenna_name",)


def test_explicit_dims_on_a_numpy_array_win():
  value = gridded(Dimensioned(np.zeros(4), ("frequency",)))
  assert value.dims == ("frequency",)


def test_a_dims_array_tuple_gives_inject_its_dims():
  data = np.zeros(4)
  value = gridded((("frequency",), data))
  assert value.data is data and value.dims == ("frequency",)


def test_the_callee_receives_a_dims_array_tuples_array():
  uvw = np.zeros((2, 3))
  namespace = {"uvw": (("row", "uvw_label"), uvw), "frequency": 1}
  assert resolve(entry, {}, (namespace,), {})[0] is uvw


def test_a_dims_array_tuple_with_the_wrong_ndim_raises():
  with pytest.raises(InjectionError, match="'data' has 1 dimensions, but dims"):
    gridded((("time", "antenna_name"), np.zeros(3)))


def test_a_dask_backed_dims_array_tuple_raises():
  with pytest.raises(InjectionError, match="'data' is a dask array: compute it first"):
    gridded((("time", "antenna_name"), da.zeros((2, 3))))


def test_a_tuple_of_other_values_is_passed_unchanged():
  namespace = {"uvw": (1, 2), "frequency": ("a", "b")}
  assert resolve(entry, {}, (namespace,), {}) == ((1, 2), ("a", "b"))


def test_a_numpy_array_with_the_wrong_ndim_for_the_default_raises():
  with pytest.raises(InjectionError, match="has 1 dimensions, but its default dims"):
    gridded(np.zeros(3))


def test_a_parameter_without_dims_gets_its_value_unchanged():
  data = xr.DataArray(np.zeros(3), dims=("antenna_name",))
  _, term = resolve(
    with_term, {}, ({"uvw": 1, "data": data, "time": 3},), {}, bindings={"term": Term}
  )
  assert term.data is data


def test_a_dask_backed_inject_argument_raises():
  with pytest.raises(InjectionError, match="'data' is a dask array: compute it first"):
    gridded(da.zeros((2, 3)))


class Term2D(Injectable):
  """A stand-in for a StructRef term: an Injectable with .dims and .data"""

  dims = ("time", "antenna_name")
  data = np.zeros((2, 3))

  @classmethod
  def inject(cls, data):
    return cls()


def with_term2d(term2d):
  pass


def test_a_prebuilt_injectable_in_a_binding_is_passed_through():
  term = Term2D()
  assert resolve(with_term2d, {}, (), {}, bindings={"term2d": term})[0] is term


def test_a_prebuilt_injectable_found_by_lookup_is_passed_through():
  term = Term2D()
  assert resolve(with_term2d, {}, (), {"term2d": term})[0] is term


def test_a_binding_to_anything_but_an_injectable_raises():
  with pytest.raises(TypeError, match="is bound to"):
    resolve(with_term2d, {}, (), {}, bindings={"term2d": DimsAndData()})


def test_a_tuple_of_bindings_builds_a_tuple_in_order():
  def chain_entry(chain):
    pass

  namespace = {"gain": np.zeros((2, 3)), "time": 1}
  ((gridded_term, term),) = resolve(
    chain_entry,
    {},
    (namespace,),
    {},
    bindings={"chain": (Gridded.using(data="gain"), Term.using(data="gain"))},
  )
  assert isinstance(gridded_term, Gridded) and isinstance(term, Term)


def test_an_explicit_value_goes_to_the_callee_unchanged():
  def configured(uvw, config):
    pass

  config = object()
  args = resolve(configured, {}, ({"uvw": 1},), {}, explicit={"config": config})
  assert args == (1, config)


def test_an_explicit_value_is_not_visible_to_inject():
  def configured(term, config):
    pass

  class NeedsConfig(Injectable):
    @classmethod
    def inject(cls, config):
      return cls()

  with pytest.raises(InjectionError, match="'config' \\(tried config\\)"):
    resolve(
      configured, {}, (), {}, bindings={"term": NeedsConfig}, explicit={"config": 1}
    )


def test_nothing_is_built_when_anything_is_missing():
  built = []

  class Recorded(Injectable):
    @classmethod
    def inject(cls, data):
      built.append(data)
      return cls()

  def needs(term, uvw):
    pass

  with pytest.raises(InjectionError):
    resolve(needs, {}, ({"data": 1},), {}, bindings={"term": Recorded})
  assert built == []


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


def entry_with_dims(
  data: Annotated[np.ndarray, Alias("GAIN"), Dims("time", "antenna_name")],
):
  pass


def test_alias_and_dims_together_on_a_callee_parameter():
  data = np.zeros((2, 3))
  assert resolve(entry_with_dims, {}, ({"GAIN": data},), {})[0] is data


def test_a_numpy_array_with_the_wrong_ndim_for_a_callee_default_raises():
  with pytest.raises(InjectionError, match="has 1 dimensions, but its default dims"):
    resolve(entry_with_dims, {}, ({"GAIN": np.zeros(3)},), {})
