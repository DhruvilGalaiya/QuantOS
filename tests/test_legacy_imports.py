"""The daily jobs run on GitHub's machines, which have only the package's dependencies (pyproject.toml)."""

import importlib
import sys

import pytest

from quantos_platform.legacy import legacy_module


@pytest.mark.parametrize("name", ["build_live_features", "run_live_hmm", "build_hmm_prediction_history"])
def test_v10_chain_imports_without_the_research_database(monkeypatch, name):
    # sqlalchemy/psycopg2 belong to the PostgreSQL research scripts only; block them and import the chain afresh
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    for mod in ("quantos_hmm_v10", name):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    legacy_module(name)
    importlib.import_module("quantos_hmm_v10")
