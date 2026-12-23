import os
import sys
from pathlib import Path

# Import from the src layout when documentation is built without installation.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from RESource import __version__

# For Read the Docs compatibility
on_rtd = os.environ.get("READTHEDOCS") == "True"
if on_rtd:
    # Set up minimal environment for Read the Docs
    import warnings

    warnings.filterwarnings("ignore")

    # Add additional mock imports for Read the Docs
    additional_mocks = [
        "numba",
        "dask",
        "distributed",
        "lxml",
        "openpyxl",
        "xlrd",
        "pyarrow",
        "fastparquet",
        "tables",
        "bottleneck",
        "numexpr",
        "atlite",
        "rasterio",
        "rasterio.features",
        "shapely",
        "shapely.geometry",
        "cartopy",
        "cartopy.crs",
        "folium",
        "cdsapi",
        "pyproj",
    ]

project = "RESource"
copyright = "2025, Md Eliasinul Islam"
author = "Md Eliasinul Islam"
release = __version__

extensions = [
    "myst_parser",  # For Markdown support - must be first
    "sphinx.ext.duration",  # For generating documentation
    "sphinx.ext.autodoc",  # For automatic documentation generation from docstrings
    "sphinx.ext.napoleon",  # For Google-style docstrings
    "nbsphinx",  # For Jupyter Notebook support in Sphinx
    "sphinx.ext.autosummary",  # For generating summary tables from docstrings
    "sphinx.ext.viewcode",  # For linking to source code
    "sphinx.ext.autosectionlabel",  # For automatic section labels
]

# MyST parser configuration
myst_heading_anchors = 3
myst_enable_extensions = [
    "colon_fence",
    "html_admonition",
]

# MyST configuration for eval-rst
myst_fence_as_directive = ["eval-rst"]

templates_path = ["_templates"]
exclude_patterns = []
exclude_patterns.extend(
    [
        "notes/New_Region_Setup_Guide.md",
        "notes/aboutrasters.md",
        "notes/case_BC_full.md",
        "notes/debug_api.md",
        "notes/physics_on_suitability.md",
        # Maintainer-only notes: kept in the repository, never published on the website.
        "notes/deployment.md",
        "notes/publishing.md",
        "notes/licensing.md",
        "notes/development_pipeline.md",
        "notes/documentation_guide.md",
        "notes/osm_local_extract.md",
    ]
)

language = "Python"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
# The landing page, tabs, glass styling and test highlights are template-side only:
# _static/css/resource.css, _static/js/resource.js and the hook at the end of this file.
# Build commands are unchanged (see notes/deployment.md).

html_title = "RESource"
html_theme_options = {
    "logo": {
        "image_light": "_static/brand/resource-mark.svg",
        "image_dark": "_static/brand/resource-mark.svg",
        "text": "RESource",
        "alt_text": "RESource home",
    },
    "navbar_align": "left",
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["search-button", "theme-switcher", "navbar-icon-links"],
    "navbar_persistent": [],
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "show_prev_next": True,
    "secondary_sidebar_items": {
        "**": ["page-toc", "edit-this-page", "sourcelink"],
        "index": [],
        "sections/studies": [],
    },
    "use_edit_page_button": True,
    "back_to_top_button": True,
    "icon_links": [
        {
            "name": "Source on GitHub",
            "url": "https://github.com/DeltaE/RESource",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "Delta E+ Research Lab, Simon Fraser University",
            "url": "https://github.com/DeltaE",
            "icon": "_static/brand/delta-e.png",
            "type": "local",
        },
    ],
}
html_context = {
    "github_user": "DeltaE",
    "github_repo": "RESource",
    "github_version": "main",
    "doc_path": "docs/source",
    "default_mode": "light",
}
html_sidebars = {"index": [], "sections/testing": [], "sections/studies": []}
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap",
    "css/resource.css",
    "css/glass.css",
]
html_js_files = [
    ("js/resource.js", {"defer": "defer"}),
    ("js/bar-icons.js", {"defer": "defer"}),
]

html_static_path = ["_static"]

autodoc_default_options = {
    "undoc-members": False,
    "show-inheritance": True,
    "private-members": False,  # Exclude private members
    "special-members": False,  # Exclude special members (dunder methods)
}

autosectionlabel_prefix_document = True

# Suppress warnings and errors for Read the Docs compatibility
suppress_warnings = ["autodoc.import_error", "autodoc", "app.add_autodoc_attrgetter"]
autodoc_inherit_docstrings = False

# Suppress warnings for missing imports
suppress_warnings = ["autodoc.import_error"]

# html_logo = "_static/RESource_logo_2025.07.jpg"
# html_logo = "_static/graphic_RES_logo_202508.jpg"
# html_logo = "_static/logo_full.jpg"
html_logo = "_static/logo_dash_animated.svg"
html_favicon = "_static/logo_mark.jpg"

# NBSphinx configuration for Jupyter notebooks
nbsphinx_execute = "never"  # Don't execute notebooks during build
nbsphinx_allow_errors = True  # Allow notebooks with errors to be included
nbsphinx_timeout = 60  # Timeout for notebook execution

# Additional NBSphinx settings for better compatibility
nbsphinx_kernel_name = "python3"
nbsphinx_codecell_lexer = "none"


# Function to skip documentation based on NODOC or :nodoc: markers
def skip_nodoc_members(app, what, name, obj, skip, options):
    """
    Skip documentation for members that contain NODOC or :nodoc: markers.
    Also automatically skip dunder methods (methods starting and ending with __).

    This function checks:
    1. Dunder methods (e.g., __init__, __str__, __repr__, etc.)
    2. Docstrings containing 'NODOC' or ':nodoc:' (case insensitive)
    3. Names containing 'NODOC' or ':nodoc:'
    4. Module-level comments or attributes with these markers

    Args:
        app: The Sphinx application object
        what: The type of object being documented ('module', 'class', 'method', etc.)
        name: The fully qualified name of the object
        obj: The object itself
        skip: Current skip decision
        options: The options given to the directive

    Returns:
        bool: True to skip documentation, False to include it
    """
    if skip:  # If already marked to skip, respect that
        return True

    # Skip dunder methods (methods starting and ending with double underscores)
    if name and hasattr(obj, "__name__"):
        method_name = obj.__name__
        if method_name.startswith("__") and method_name.endswith("__"):
            # Allow some common dunder methods that might be useful in documentation
            allowed_dunder = ["__call__", "__iter__", "__len__", "__getitem__", "__setitem__"]
            if method_name not in allowed_dunder:
                return True

    # Also check the qualified name for dunder methods
    if name:
        parts = name.split(".")
        if parts:
            last_part = parts[-1]
            if last_part.startswith("__") and last_part.endswith("__"):
                # Allow the same exceptions
                allowed_dunder = ["__call__", "__iter__", "__len__", "__getitem__", "__setitem__"]
                if last_part not in allowed_dunder:
                    return True

    # Check the object's docstring for NODOC or :nodoc: markers
    docstring = getattr(obj, "__doc__", None)
    if docstring:
        docstring_lower = docstring.lower()
        if "nodoc" in docstring_lower or ":nodoc:" in docstring_lower:
            return True

    # Check the object's name for NODOC markers
    if name:
        name_lower = name.lower()
        if "nodoc" in name_lower:
            return True

    # Check for module-level NODOC markers
    if what == "module" and hasattr(obj, "__all__"):
        # Check if NODOC is in __all__ (unlikely but possible)
        all_items = getattr(obj, "__all__", [])
        if any("nodoc" in str(item).lower() for item in all_items):
            return True

    # For classes and functions, check for NODOC in various attributes
    if hasattr(obj, "__name__"):
        obj_name_lower = obj.__name__.lower()
        if "nodoc" in obj_name_lower:
            return True

    # Check for NODOC in module file path or module docstring
    if what == "module" and hasattr(obj, "__file__"):
        module_file = getattr(obj, "__file__", "")
        if module_file and "nodoc" in module_file.lower():
            return True

    return False


def _single_home_title(app, pagename, templatename, context, doctree):
    """Show the site name once in the home page's browser tab, not "NAME — NAME"."""
    if pagename == app.config.root_doc:
        context["docstitle"] = ""  # the theme appends this to the page title


def setup(app):
    """
    Set up the Sphinx application with custom event handlers.
    """
    # Connect the skip function to the autodoc-skip-member event
    app.connect("autodoc-skip-member", skip_nodoc_members)
    app.connect("source-read", _inject_test_stats)
    app.connect("source-read", _inject_maps)
    app.connect("html-page-context", _single_home_title)

    return {
        "version": "1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }


# -- Landing-page test highlights ---------------------------------------------
# Counts are derived from tests/ at build time so the landing page cannot drift
# from the suite. Tokens such as {{tests_files}} are replaced in index.md only.


def _test_stats():
    import ast
    import re

    tests_dir = PROJECT_ROOT / "tests"
    files = sorted(tests_dir.glob("test_*.py"))
    functions = 0
    strict_xfail = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        functions += sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            for node in ast.walk(tree)
        )
        strict_xfail += len(re.findall(r"xfail\([^)]*strict\s*=\s*True", text))
    snapshots = len(list((tests_dir / "fixtures" / "config_snapshots").glob("*.json")))

    # Rows per "### <group>" table in the tests/README.md catalogue.
    groups = {}
    current = None
    for line in (tests_dir / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = None
        elif line.startswith("### "):
            current = line[4:].strip()
            groups[current] = 0
        elif current and line.startswith("| `test_"):
            groups[current] += line.split("|")[1].count("`test_")
    stats = {
        "tests_files": len(files),
        "tests_functions": functions,
        "tests_xfail": strict_xfail,
        "tests_snapshots": snapshots,
    }
    for key, title in {
        "science": "Science and numerical core",
        "weather": "Weather (ERA5)",
        "data": "Data inputs and storage",
        "config": "Configuration contract",
        "cli": "CLI, reporting, notebooks and packaging",
    }.items():
        stats[f"tests_rows_{key}"] = groups.get(title, 0)
    return stats


def _inject_test_stats(app, docname, source):
    if docname != "index":
        return
    text = source[0]
    for key, value in _test_stats().items():
        text = text.replace("{{" + key + "}}", str(value))
    source[0] = text


# -- Region maps ---------------------------------------------------------------
# {{map:NAME}} is replaced by _static/maps/NAME.svg, inline so that CSS can colour it
# and its regions can be links. The files come from docs/build_region_maps.py.


def _inject_maps(app, docname, source):
    import re

    maps = Path(__file__).resolve().parent / "_static/maps"
    source[0] = re.sub(
        r"\{\{map:(\w+)\}\}",
        lambda match: (maps / f"{match[1]}.svg").read_text(encoding="utf-8").strip(),
        source[0],
    )
