# Survey Weights

Survey weights are important in NHANES analysis, but NHANESPy does not yet
provide full survey-analysis utilities.

## Why Weights Matter

NHANES uses a complex survey design. Variables such as `WTINT2YR` and
`WTMEC2YR` are often needed for valid population-level inference.

## Current Package State

Today, NHANESPy helps users access tables that contain weight variables, but it
does not yet automate full survey-weight handling.

## Practical Guidance

- keep weight variables when building analysis datasets
- document which weight variable matches the analysis design
- do not assume unweighted descriptive results represent population estimates

Future roadmap work includes stronger survey-weight support.

