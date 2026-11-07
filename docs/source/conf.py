# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import os
import sys
from pathlib import Path

# Add the project root and services/ directories to the Python path for
# autodoc. The agents no longer import from `prusa_mcp_server.client` -- that
# client moved to `src.tools.mcp_client` -- but services/ is still needed:
# `excalidraw_mcp_server` imports its own submodules by top-level name, and the
# back-compat shim at services/prusa_mcp_server/client.py is still documented.
# This mirrors `pythonpath` in pyproject.toml's [tool.pytest.ini_options].
_project_root = Path("../..").resolve()
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "services"))

# -- Project information -----------------------------------------------------

project = "EngiAI"
copyright = "2026, EngiAI Contributors"
author = "Gioele Molinari"
release = "2.13.11"  # stamped by semantic-release on each release; see pyproject.toml

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
    "sphinx.ext.mathjax",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns: list[str] = []

# Napoleon settings
napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

# Autodoc settings
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "exclude-members": "__weakref__",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

# Every module under api/ is pulled in with `automodule`, so autodoc imports the
# real package -- and through `src.tools` that reaches torch, engibench and
# engiopt. Building the docs would then mean installing the whole ML stack.
#
# Worse, it fails *quietly*. Sphinx treats an autodoc import error as a warning,
# so a build without those packages exits 0 and publishes an API reference with
# the pages present and empty: measured at 11% of its real size for `tools`,
# with zero Python objects rendered. `-W` in the Makefile is the other half of
# this fix -- it turns that warning into the build failure it should be.
#
# Mocking the third-party imports instead lets autodoc read our own modules
# without importing anything heavy. The list is the set of non-stdlib,
# Five packages are deliberately NOT mocked and installed for real instead,
# because they appear in annotations that are evaluated at import time --
# `RunnableConfig | None`, `BaseModel | BaseModel` -- and `X | Y` raises
# TypeError when either side is a mock: langchain-core, pydantic, numpy,
# typing-extensions, requests. All are small and pure Python (see the `docs`
# extra in pyproject.toml).
#
# Deferring those annotations with `from __future__ import annotations` is NOT
# an alternative. It silences the import error but makes langgraph's `add_node`
# see `config`'s annotation as a string and stop recognising the parameter --
# 74 UserWarnings and a change in runtime behaviour, for a docs-only benefit.
#
# non-local top-level imports reached *transitively* from the modules under
# api/ -- following local modules too, since `config` is what drags in dotenv
# and `src.ui.database` is what drags in sqlalchemy. A direct-imports-only list
# misses ten of these. It needs extending when a documented module starts
# importing something new; `-W` is what makes that omission a build failure
# rather than a silently empty page.
autodoc_mock_imports = [
    "arxiv",
    "bs4",
    "cryptography",
    "datasets",
    "ddgs",
    "diffusers",
    "dotenv",
    "engibench",
    "engiopt",
    "fabric",
    "gymnasium",
    "langchain",
    "langchain_tavily",
    "langgraph",
    "matplotlib",
    "mcp",
    "nest_asyncio",
    "pandas",
    "PIL",
    "scipy",
    "sqlalchemy",
    "torch",
    "trimesh",
    "tyro",
    "wandb",
    "weave",
    "xeltofab",
]

# MyST Parser configuration
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

# Generate anchors for h1-h3 so `[text](file.md#heading-slug)` and same-page
# `[text](#heading-slug)` links resolve. Without this MyST defaults to 0 and
# every such link is a build warning that renders as a dead link.
myst_heading_anchors = 3

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "EngiAI Documentation"
# Canonical URLs need an absolute base, and a hosted build only learns its own
# domain from the environment. Vercel sets VERCEL_PROJECT_PRODUCTION_URL (a bare
# hostname) on every build including previews, so a preview advertises the
# production URL as canonical instead of its own throwaway hostname -- which is
# what you want, or search engines index the previews. DOCS_BASE_URL overrides
# it for any other host; empty means no canonical tags, as before.
_docs_base_url = os.environ.get("DOCS_BASE_URL") or os.environ.get(
    "VERCEL_PROJECT_PRODUCTION_URL", ""
)
if _docs_base_url and not _docs_base_url.startswith(("http://", "https://")):
    _docs_base_url = f"https://{_docs_base_url}"
html_baseurl = f"{_docs_base_url.rstrip('/')}/" if _docs_base_url else ""
html_copy_source = False
html_logo = "_static/logo.png"
html_favicon = "_static/logo_notext.png"

# Theme options - matching EngiBench style
html_theme_options = {
    "repository_url": "https://github.com/gioelemo/EngiAI",
    "repository_branch": "main",
    "path_to_docs": "docs/",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "logo": {
        "text": "EngiAI",
    },
}

html_static_path = ["_static"]
html_css_files: list[str] = []

# Add version information to the context
html_context = {
    "version_info": {
        "current": release,
        "versions": {
            "main": "/",
        },
    }
}

# Add version switcher to the left sidebar
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "search-field.html",
        "sbt-sidebar-nav.html",
    ]
}

# Intersphinx configuration
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}
