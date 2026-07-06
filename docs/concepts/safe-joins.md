# Safe Joins

NHANES tables are not all equally safe to merge.

## The Simple Case

Many person-level tables have one row per participant and can be joined on
`SEQN`.

Examples often include person-level tables such as:

- demographics
- some body-measure tables
- some lab tables

## The Unsafe Case

Some NHANES tables are long-format or have repeated rows per participant. In
those cases, a blind `SEQN` merge can duplicate participants and silently alter
row counts.

This is why NHANESPy:

- keeps raw table access broad
- keeps the safer dataset builder narrower
- adds join diagnostics and key metadata as part of the package direction

## Practical Rule

If you are building merged datasets, always ask:

1. Is this table one-row-per-`SEQN` for the cycle I am using?
2. Does the table actually need a composite key?
3. Am I doing a person-level merge or a long-format merge?

If you are not sure, prefer the safer dataset-builder path or inspect the
table structure first before merging.

