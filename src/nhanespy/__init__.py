"""Python tools for working with NHANES data.

NHANESPy accesses, explores, cleans, and prepares National Health and
Nutrition Examination Survey data as pandas DataFrames. The top-level
namespace covers the common workflow:

* download and listing: :func:`table`, :func:`manifest`,
  :func:`table_summary`, and the ``list_*`` / ``search_public_*`` helpers;
* metadata: :func:`codebook`, :func:`get_variable`, and
  :func:`search_variables`;
* cleaning: :func:`clean`, :func:`apply_missing_codes`,
  :func:`apply_special_codes`, :func:`decode_labels`, and :func:`translate`;
* datasets: :func:`get` and :func:`build_dataset` for one survey cycle;
* cross-cycle helpers: :func:`select_cycles` and :func:`cycle_mask` to filter
  by cycle, :func:`add_pooled_weight`, and
  :func:`apply_special_codes_by_source` for cross-cycle build output;
* configuration and diagnostics: :func:`set_options`, :func:`get_options`,
  :func:`options_context`, and :func:`doctor`.

Further tools live in submodules: :mod:`nhanespy.cycles` (cycle and table-name
rules), :mod:`nhanespy.dataset` (cross-cycle builds and recipes),
:mod:`nhanespy.mapping`, :mod:`nhanespy.features`, :mod:`nhanespy.explore`,
:mod:`nhanespy.ml`, and :mod:`nhanespy.evaluation`. The package is in beta, so
submodule APIs can still change between minor releases.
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
from .cycles import cycle_mask, select_cycles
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
    "cycle_mask",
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
    "select_cycles",
    "set_options",
    "table",
    "table_summary",
    "translate",
    "translation_lookup",
]
