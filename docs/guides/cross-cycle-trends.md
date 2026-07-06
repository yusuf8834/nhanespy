# Cross-Cycle Trends

This guide describes the package direction for multi-cycle trend work and the
current practical approach.

## Current State

NHANESPy already supports raw loading of public tables across many cycles.
However, the higher-level metadata-backed builder is still one-cycle only.

That means the current practical route for trend work is:

1. load raw public tables cycle by cycle
2. apply careful, documented variable mappings
3. merge only tables that are safe at the person level
4. document fallback variables and cross-cycle caveats

## Planned Package Direction

Phase 2.7 introduces the package direction for:

- reusable cycle helpers
- safe multi-cycle builders
- harmonized derived features
- repeated cross-sectional trend exports
- experimental pseudo-longitudinal cohort builders

## Important Caveat

Cross-cycle NHANES trend datasets are usually repeated cross-sectional, not
true longitudinal data. Any future package support should preserve that
distinction in both API naming and documentation.

