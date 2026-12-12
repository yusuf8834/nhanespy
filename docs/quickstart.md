# Quickstart

This quickstart shows the smallest useful NHANESPy workflow.

## 1. Load One Public Table

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
demo.head()
```

`DEMO_J` is the demographics table for the `2017-2018` cycle.

## 2. Discover Related Tables

```python
nh.search_public_tables("BMX")
```

This helps you find likely tables before you load them.

## 3. Inspect Variables For A Table

```python
nh.public_table_variables("DEMO_J", component="DEMO")
```

This is useful when you know the table but need to confirm what variables it
contains.

## 4. Build A Small One-Cycle Dataset

```python
df = nh.get(
    variables=["RIDAGEYR", "RIAGENDR", "BMXBMI"],
    cycles="2015-2016",
)
```

This metadata-backed builder is currently limited:

- one cycle at a time
- one-row-per-`SEQN` joinable tables
- prototype metadata coverage

## 5. Clean Or Decode When Metadata Exists

```python
cleaned = nh.clean(df)
labeled = nh.decode_labels(df)
```

These helpers depend on the built-in metadata catalog, which is a small
prototype (`SEQN`, `RIDAGEYR`, `RIAGENDR`, `BMXBMI`, `LBXTC`). `clean()` leaves
other columns unchanged and warns about them.

To turn refused, don't-know, and similar answers into missing values for any
public table, use the table's CDC codebook:

```python
mcq = nh.table("P_MCQ")
mcq_clean, report = nh.apply_special_codes(mcq, table_name="P_MCQ", return_report=True)
```

The codes come from each variable's codebook (7/9, 77/99, 7777/9999, ...), so
real categories such as `RIDRETH3 == 7` are kept. See
[Raw vs Cleaned Data](concepts/raw-vs-cleaned.md#refused-and-dont-know-codes).

## Important Caveat

NHANESPy currently has two different levels of data access:

- raw public table access, which is broad and useful now
- metadata-backed cleaned dataset building, which is narrower but more
  analysis-oriented

Read [Raw vs Cleaned Data](concepts/raw-vs-cleaned.md) before mixing the two.

