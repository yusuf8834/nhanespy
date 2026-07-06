# Dataset Building

NHANESPy includes a metadata-backed dataset builder for small analysis-oriented
datasets.

## Example

```python
import nhanespy as nh

df = nh.get(
    variables=["RIDAGEYR", "RIAGENDR", "BMXBMI"],
    cycles="2015-2016",
)
```

## What The Builder Does

- looks up requested variables in the metadata catalog
- finds the source tables
- loads the source tables
- merges on `SEQN`
- returns a pandas DataFrame with requested variables

## Current Limits

Right now the builder is intentionally conservative:

- one cycle at a time
- prototype metadata coverage
- one-row-per-`SEQN` joinable tables only

If you need broad public-table access without those constraints, use the raw
table path instead.

## When To Use The Builder

Use it when:

- you want a small merged dataset quickly
- the variables are covered by current metadata
- you want a safer default path than hand-merging raw tables

