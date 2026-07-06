# NHANES Data Model

NHANES data is organized by survey cycle and by component. Understanding that
structure makes the package much easier to use correctly.

## Cycles

NHANES is released in survey cycles such as:

- `2007-2008`
- `2015-2016`
- `2017-2018`

Many public table names use a suffix that encodes the cycle. For example:

- `DEMO_J`
- `BMX_J`
- `TCHOL_J`

## Components

Common NHANES components include:

- demographics
- examination
- laboratory
- questionnaire
- dietary

The same participant can appear in multiple tables across different
components.

## Tables And Variables

A table such as `DEMO_J` contains many variables. NHANESPy currently supports:

- loading raw tables directly by public table name
- listing variables for a public table
- searching table and variable manifests

## Join Key

Many person-level NHANES tables can be joined by `SEQN`, the participant
identifier.

However, not every NHANES table is safely one-row-per-`SEQN`. Some tables are
long-format or require composite keys. This is why NHANESPy treats safe dataset
building and raw table access as separate concerns.

Read [Safe Joins](safe-joins.md) for the practical implications.

