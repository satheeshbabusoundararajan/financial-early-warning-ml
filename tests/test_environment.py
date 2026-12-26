import importlib
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_python_version():
    assert sys.version_info[:2] in {(3, 11), (3, 12)}


@pytest.mark.parametrize(
    "module",
    ["numpy", "pandas", "scipy", "sklearn", "imblearn", "matplotlib", "seaborn", "shap", "ucimlrepo"],
)
def test_required_packages_import(module):
    importlib.import_module(module)


def test_experiment_config_core_settings():
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment.yaml").read_text())
    assert config["seed"] == 42
    assert config["split"]["test_size"] == 0.20
    assert config["cross_validation"]["n_splits"] == 5
    assert config["target"]["column"] == "Debtor"
    assert "Target" in config["target"]["always_excluded"]
