"""Python tools for working with NHANES data.

NHANESPy is a beta-stage package for accessing, exploring, cleaning, and
preparing National Health and Nutrition Examination Survey data in Python.

The top-level API stays focused on stable access, metadata, cleaning, and
single-cycle dataset workflows. Newer Phase 6 cross-cycle helpers are exposed
through their submodules, such as :mod:`nhanespy.cycles`,
:mod:`nhanespy.mapping`, and :mod:`nhanespy.dataset`, while that experimental
surface is documented and hardened. Two helpers that work on cross-cycle
build output are also top-level: :func:`add_pooled_weight` and
:func:`apply_special_codes_by_source`.
"""

from ._version import __version__, get_version
from .cleaning import (
    SpecialCodeRule,
    apply_missing_codes,
    apply_special_codes,
    apply_special_codes_by_source,
    clean,
    decode_labels,
    translate,
    translation_lookup,
)
from .dataset import build_dataset, get
from .diagnostics import doctor
from .download import (
    list_limited_access_tables,
    list_public_tables,
    list_public_variables,
    manifest,
    public_table_variables,
    search_public_tables,
    search_public_variable_names,
    search_public_variables,
    table,
    table_summary,
)
from .metadata import get_variable, search_variables
from .metadata.codebook import codebook, codebook_from_url, codebook_to_dataframe
from .options import (
    NHANESPyOptions,
    get_options,
    options_context,
    reset_options,
    set_options,
)
from .weights import add_pooled_weight

__all__ = [
    "__version__",
    "NHANESPyOptions",
    "SpecialCodeRule",
    "add_pooled_weight",
    "apply_missing_codes",
    "apply_special_codes",
    "apply_special_codes_by_source",
    "build_dataset",
    "clean",
    "codebook",
    "codebook_from_url",
    "codebook_to_dataframe",
    "decode_labels",
    "doctor",
    "get",
    "get_options",
    "get_variable",
    "get_version",
    "list_limited_access_tables",
    "list_public_tables",
    "list_public_variables",
    "manifest",
    "options_context",
    "public_table_variables",
    "reset_options",
    "search_public_variable_names",
    "search_public_tables",
    "search_public_variables",
    "search_variables",
    "set_options",
    "table",
    "table_summary",
    "translate",
    "translation_lookup",
]
