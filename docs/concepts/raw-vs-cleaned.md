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

## Refused And Don't-Know Codes

NHANES stores refused, don't-know, and similar answers as numbers, and the
numbers differ by variable. In `MCQ300C` 7 means "Refused" and 9 means
"Don't know"; in `PAQ610` the codes are 77 and 99 because 7 is a valid number of
days; in `PAD615` they are 7777 and 9999. In `RIDRETH3`, 7 is a real group
("Other Race - Including Multi-Racial"). A rule like "drop every 7 and 9" is
therefore wrong.

`apply_special_codes` reads these codes from the table's CDC codebook and sets
them to missing. Other values stay numeric, labels are not decoded, and no
extra columns are added:

```python
import nhanespy as nh

mcq = nh.table("P_MCQ")
mcq_clean, report = nh.apply_special_codes(
    mcq,
    table_name="P_MCQ",
    return_report=True,
)
report[["variable", "codes", "meaning", "converted_count"]]
```

Which codebook descriptions count as missing:

- In every variable: "Refused", "Don't know" (any capitalization or
  apostrophe), "Don't know/not sure", "SP refused", and "Missing".
- Only in numeric variables (codebooks with a "Range of Values" row):
  not-ascertained codes such as "Could not obtain" and "Cannot be assessed".
  In coded variables, such as exam comment codes, these are real categories.
- Never: top codes ("80 years or older"), answers such as "Less than 1 year",
  "None", or "No / don't know", and survey-weight codes.

Use `nh.translation_lookup(nh.codebook("P_MCQ"))` to see how every code is
classified. A codebook describes one table, so for a frame built from several
tables, call `apply_special_codes` once per table with `variables=` limited to
that table's columns.

`nh.clean()` only knows the variables in the built-in prototype catalog and
warns about other columns. `nh.translate(..., cleanse_numeric=True)` also uses
the codebook, but it replaces codes with text labels and adds `_raw` columns.

## Why The Split Matters

Broad NHANES public access is easier to support than fully correct
cross-cycle translation, cleaning, and harmonization. NHANESPy intentionally
keeps those layers separate so users can still access real data early.

