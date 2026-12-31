# Changelog

All notable changes to pyDARNmusic are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
major version is `0`, breaking changes increment the **minor** version.

## [Unreleased]

### Fixed

- **`load_fitacf()` can read one channel.** For radars that write one file per channel
  (`<date>.<time>.<radar>.<c>.<sfx>.bz2`), the loader read every channel's files and
  concatenated their records, so channels running on different frequencies were mixed into
  one time series; the `channel` argument of `musicArray` was stored but never used. The new
  `channel` argument selects one channel's files plus files with no channel letter. The
  default, `None` (or `'all'`), keeps the previous behavior, so existing callers are unchanged.

- **`load_fitacf()` now works with pydarnio 2.0.** pydarnio 2.0 removed the class-based
  `SDarnRead` reader and the `pydarnio.exceptions.dmap_exceptions` submodule, so every
  FITACF read raised `AttributeError` on a fresh install. The loader now calls
  `pydarnio.read_fitacf(stream, mode='lax')` and catches `OSError` where it previously
  caught `EmptyFileError`. Record format is unchanged, so callers see the same list of
  `dict` records with the same `time.*` keys. (#5)

### Added

- **`load_fitacf(..., tfreq_range=(low, high))`** keeps only records whose transmit frequency
  (kHz) lies in the range. Radars running a two-frequency mode in one file (twofsound before
  channels were written to separate files, icescan) alternate frequencies record by record;
  this separates them. The default, `None`, keeps every record.

- **`load_fitacf(..., on_corrupt=...)`**, either `'skip'` (default) or `'keep'`. In `lax`
  mode pydarnio 2.0 reports corruption by returning a byte offset instead of raising, which
  silently changed a corrupt file from "dropped" under 1.x to "partially loaded". `'skip'`
  restores the 1.x behavior and is the setting that reproduces previously published results;
  `'keep'` retains the records that parsed before the corruption. Both log the byte offset,
  which pydarnio 1.x did not report. The docstring Notes explain why `'skip'` is the default
  and why `'keep'` recovers little: `checkDataQuality()` rejects any window containing a gap
  longer than `max_off_time` (10 min), and FITACF files and MSTID windows are both 2 h, so a
  file truncated much before its end loses its window either way.
- **`scripts/scan_fitacf_corruption.py`**, which measures an archive's corruption rate and
  what `'keep'` would recover. On `/data/sd-data_fitexfilter`, a 2,000-file sample across ten
  North American radars and the 2010--2021 NH winters (population 238,997) read 1,995 clean,
  5 empty, and 0 partially corrupt.
- **`tests/`**, covering the read path and the pydarnio API surface this package depends on.
  There was previously no test directory, and therefore nothing to catch the pydarnio 2.0
  break at install time. The tests read the committed `TestData/` FITACF tree and skip when
  it is unavailable.

### Changed

- **`pydarnio` is pinned to `>=2.0`** in `pyproject.toml` and `requirements.txt`. Both
  previously declared a bare `pydarnio`, which is the root cause of the break: pip resolved
  to whatever was current at install time.

## [0.2.0] - 2026-08-02

### Removed

- **BREAKING**: `boxcarFilter()` has been removed from `pyDARNmusic.utils.musicUtils` and
  from the top-level `pyDARNmusic` namespace. `from pyDARNmusic import boxcarFilter` now
  raises `ImportError`.

  The function was an unused, crude in-Python reimplementation of a median despeckle. It was
  not called anywhere in this package or in DARNtids, and it was not part of the processing
  chain that produced the published MSTID index. Despeckling of SuperDARN fitacf is performed
  upstream by the `fitexfilter` binary (RST `FilterRadarScan`), before the data ever reach
  pyDARNmusic — see the DARNtids pipeline documentation, Stage 0.

  **Migration**: no action is expected for any known consumer. If you were calling
  `boxcarFilter()`, despeckle upstream with `fitexfilter` instead; the two are not
  equivalent, and results from the removed function should not be treated as comparable to
  `fitexfilter` output.

## [0.1.0]

Initial packaged release on PyPI.

Python 3 reimplementation of the MUSIC algorithm for SuperDARN MSTID detection, migrated
from DaViTpy to PyDARN/pyDARNio by Francis Hassan Tholley (2023 MS thesis), with subsequent
HDF5 migration and updates.
