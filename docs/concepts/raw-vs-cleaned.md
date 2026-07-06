# Raw vs Cleaned Data

NHANESPy currently supports both raw public table access and a narrower
metadata-backed cleaning path. They are related, but they are not the same.

## Raw Public Tables

The raw-table path looks like this:

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
```

This gives you broad access to CDC public XPT tables without requiring full
NHANES-wide harmonization or cleaning metadata.

Use this path when you want:

- direct access to a known public table
- broad public-table exploration
- your own downstream cleaning or harmonization logic

## Cleaned Or Metadata-Backed Data

The dataset-builder and cleaning helpers aim for a more analysis-ready result:

```python
df = nh.get(["RIDAGEYR", "BMXBMI"], cycles="2015-2016")
```

This path depends on package metadata and is still more limited than raw public
table access.

Use this path when you want:

- a small merged dataset built for you
- metadata-backed label decoding
- metadata-backed missing-code handling

## Why The Split Matters

Broad NHANES public access is easier to support than fully correct
cross-cycle translation, cleaning, and harmonization. NHANESPy intentionally
keeps those layers separate so users can still access real data early.

