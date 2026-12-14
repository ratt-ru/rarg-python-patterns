=========
Changelog
=========

All notable changes to ``rarg-python-patterns`` are documented in this file.

The format is based on `Keep a Changelog`_, and this project adheres to
`Semantic Versioning`_.

Unreleased X.Y.Z (DD-MM-YYYY)
=============================

Changed
-------
- ``resolve`` raises ``TypeError`` for a ready-built ``Injectable`` given as a
  binding. Bind its class, or ``Cls.using(...)``, and pass the values it's built
  from by name. A ready-built ``Injectable`` found by lookup is still passed
  through unchanged.

0.0.6 (14-12-2026)
==================

Added
-----
- ``resolve(func, locals(), **bindings)``, called first thing in a function,
  returns the values it passes on by name: its positional-only values, its
  keyword-only ``LOOKUP`` parameters looked up in keyword arguments and mappings
  such as xarray Datasets, and ``Injectable`` classes built by their classmethod
  ``inject``. ``Alias`` gives a parameter other names, ``Dims`` gives an array
  parameter its default dimension names, and ``Cls.using(...)`` renames
  ``inject``'s parameters. A value can be an array, an xarray ``DataArray`` or a
  ``(dims, array)`` tuple (``DimsArray``); one given to the function must have
  its parameter's ``Dims``. Every problem is reported in one
  ``InjectionError``. There are no new runtime dependencies.

0.0.5 (28-08-2026)
==================

Added
-----
- Freeze Multitons using their internal FrozenKey (:pr:`10`)
- Add ``Multiton.clear_cache`` to evict all cached instances, or only those
  matching an instance type and/or a ``where(instance)`` predicate

Changed
-------

Fixed
-----

Removed
-------

0.0.4 (13-07-2026)
==================

Added
-----
- Add ``Multiton.with_serialise_instance()``: when enabled, serialising a
  Multiton also serialises the underlying instance (constructing it first if
  necessary) and deserialisation seeds the cache with it, so the factory never
  runs in the receiving process (:pr:`8`)

Changed
-------

Fixed
-----

Removed
-------


0.0.3 (12-06-2026)
==================

Added
-----
- Normalise factory args via inspect.signature, fixing class factories (:pr:`7`)
- Run factories under per-key locks instead of the global instance lock (:pr:`6`)

0.0.2 (11-06-2026)
==================

Changed
-------
- Rename the project from ``rarg-multiton`` to ``rarg-python-patterns`` and
  restructure it as a patterns collection: the Multiton now lives under the
  ``rarg_python_patterns.multiton`` subpackage. ``from rarg_python_patterns
  import Multiton`` continues to work via top-level re-exports (:pr:`5`).

0.0.1 (04-06-2026)
==================

Added
-----
- Inline the deploy step in ``ci.yml`` (:pr:`4`)
- Support infinite TTL: ``with_ttl(math.inf)`` (and the ``with_infinite_ttl()``
  shorthand) makes a cache entry eternal — it never expires and is only removed
  by ``release()`` (:pr:`3`).
- Use ``rarg-gh-workflows`` to simplify and modularise Continuous Integration (:pr:`2`)
- Add ``register_freezer`` for custom type canonicalisation (:pr:`1`)
- Initial release: ``Multiton`` pattern with TTL-based cache expiry, extracted
  from `ratt-ru/xarray-kat`_.

.. _Keep a Changelog: https://keepachangelog.com/en/1.1.0/
.. _Semantic Versioning: https://semver.org/spec/v2.0.0.html
.. _ratt-ru/xarray-kat: https://github.com/ratt-ru/xarray-kat
