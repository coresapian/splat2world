# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

- Lossless delivery: the PLY master is the judged default in the 4K4World adapter metadata and the world explorer; SPZ and RAD are labelled lossy distribution copies (scene.distribution.spz / .rad) with manifest roles, never the default web copy.

### Added

- Depth validation gating module (`depth_validation_gating.py`) ported into the repository from the run deployment, with behavior unchanged and test coverage in `tests/test_depth_validation_gating.py`.
- Depth Pro 2 runner (`depthpro2_runner.py`, console entry point `splat2world-depthpro2`) behind the new `depthpro2` optional dependency: adapter depth bundles in the saved-intermediates format, gated against splat depth in the validation and gated-fill roles, with the depth source recorded as depth-pro-2.

## [0.1.1] - 2026-12-07

### Added

- Packaging and FastAPI surface.

## [0.1.0] - 2026-12-04

### Added

- MVTracker capture adapter and TSDF per-view intermediates.
