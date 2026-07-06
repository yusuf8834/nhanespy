# Repeated Cross-Sectional Data

Public NHANES is not a true person-level longitudinal dataset.

## What NHANES Public Data Represents

Continuous NHANES cycles are repeated cross-sectional surveys. Each cycle is a
population snapshot. Public-use records do not follow the same respondents
across repeated visits in the way a true longitudinal cohort would.

## Why This Matters

A multi-cycle NHANES dataset can support:

- cross-cycle comparisons
- population trend analysis
- repeated cross-sectional modeling

But it should not be described as:

- observed individual trajectories
- person-level follow-up
- true longitudinal follow-up in public-use data

## How NHANESPy Plans To Handle This

NHANESPy’s roadmap includes repeated cross-sectional trend builders and
experimental pseudo-longitudinal workflows. When those arrive, they should be
labeled clearly as:

- repeated cross-sectional trend datasets
- synthetic cohort tracks

not true longitudinal patient records.

