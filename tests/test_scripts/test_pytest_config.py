"""Guards that pytest's own strictness settings are declared in a form that works.

``--strict-markers`` and ``--strict-config`` are silently inert when passed via
``addopts`` on pytest 9: the flags set ``config.option.strict_markers``, but the
collection-time check reads ``config.getini("strict_markers")``, which stays unset.
The suite then runs green with a typo'd marker, and the only signal is a
``PytestUnknownMarkWarning`` buried in the warnings summary.

Typed on the command line the same flags *do* error, which is what makes the
``addopts`` form so easy to trust by mistake.

The two forms are mutually exclusive across the 8/9 boundary -- on pytest 8 the ini
keys are unknown options and only ``addopts`` enforces; on pytest 9 it is the exact
reverse -- so the ``test`` extra pins ``pytest>=9.0``. These assertions are what
makes that pin load-bearing rather than decorative.

They assert the effective (``getini``) values, so moving either setting back into
``addopts`` -- an entirely reasonable-looking "tidy-up" -- fails here instead of
quietly disarming marker validation again.
"""

import pytest


@pytest.mark.unit
def test_strict_markers_is_effective(pytestconfig):
    """An unregistered marker must be a collection error, not a warning."""
    assert pytestconfig.getini("strict_markers") is True, (
        "strict_markers is not in effect -- declare it as an ini key under "
        "[tool.pytest.ini_options], not as --strict-markers in addopts."
    )


@pytest.mark.unit
def test_strict_config_is_effective(pytestconfig):
    """An unknown ini option must be an error, not a warning."""
    assert pytestconfig.getini("strict_config") is True, (
        "strict_config is not in effect -- declare it as an ini key under "
        "[tool.pytest.ini_options], not as --strict-config in addopts."
    )


@pytest.mark.unit
def test_every_marker_the_suite_applies_is_registered(pytestconfig):
    """The markers auto-applied by ``conftest`` must appear in the registry.

    ``pytest_collection_modifyitems`` adds markers programmatically, after the
    point where ``strict_markers`` validates decorators -- so those additions are
    *not* covered by the setting above and need checking here.
    """
    registered = {
        line.split(":", 1)[0].strip() for line in pytestconfig.getini("markers")
    }
    assert {"unit", "integration", "slow", "e2e"} <= registered
