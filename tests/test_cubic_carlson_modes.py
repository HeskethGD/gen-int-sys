"""Direct cubic reconstruction with interaction weights (1,2)."""
import importlib.util
from pathlib import Path
import sys

import mpmath as mp
import pytest


@pytest.fixture(scope="module")
def experiment():
    path = Path(__file__).resolve().parents[1]/"code"/"09_cubic_carlson_modes.py"
    spec = importlib.util.spec_from_file_location("cubic_carlson_modes", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_weighted_hamiltonian_and_scalar_checks(experiment):
    data = experiment.cubic_symbolic()
    assert all(value == 0 for value in data["residuals"].values())
    assert all(rhs.is_rational_function(*data["variables"]) for rhs in data["reduced"])


def test_direct_cubic_rf_matches_legendre(experiment):
    with mp.workdps(55):
        for rho in [-mp.mpf(4)/3-t for t in map(mp.mpf, [".001", ".3", "2", "20"])]:
            legendre = mp.ellipf(mp.asin(2/mp.sqrt(mp.mpf(8)/3-rho)), mp.mpf(3)/4)/2
            assert abs(experiment.cubic_RF(rho)-legendre) < mp.mpf("1e-45")


def test_all_modes_differentiated_at_high_precision(experiment):
    assert experiment.cubic_high_precision_checks() < 1e-50


@pytest.mark.parametrize("end", [10., 45.])
@pytest.mark.parametrize("gamma1", [None, "-0.5"])
def test_explicit_modes_against_full_hamiltonian(experiment, end, gamma1):
    report = experiment.cubic_validation(end=end, points=61, gamma1=gamma1)["report"]
    for key in ["max_mode_error", "max_energy", "power_error", "manley_rowe_error", "component_error", "mean_normalization_error"]:
        assert report[key] < 1e-8, (key, report)


def test_gamma_sum_normalization_is_required(experiment):
    with pytest.raises(ValueError, match="gamma1\\+gamma2=0"):
        experiment.cubic_scalar(0, gamma1=-1, gamma2=2)
