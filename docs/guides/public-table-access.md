# Public Table Access

This guide covers the strongest current NHANESPy workflow: loading and
discovering raw public NHANES tables.

## Load A Table By Name

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
```

This resolves the CDC source URL, downloads the XPT file if needed, and parses
it into pandas.

## Search Public Tables

```python
nh.search_public_tables("BMX")
```

Use this when you know part of a table name or description.

## Search Public Variables

```python
nh.search_public_variables("body mass index")
```

Use this when you want to discover where a variable may live in the public
manifests.

## List Variables For One Table

```python
nh.public_table_variables("DEMO_J", component="DEMO")
```

This helps confirm variable coverage before you download or merge more tables.

## What This Path Does Not Promise

The raw public path does not guarantee:

- safe merged datasets across arbitrary tables
- NHANES-wide cleaning and label translation
- cross-cycle harmonization

Those are separate concerns in NHANESPy.

