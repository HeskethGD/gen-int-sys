"""Lambert-W powers with incomplete elliptic-integral reconstruction."""
import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def experiment():
    path = Path(__file__).resolve().parents[1]/"code"/"10_three_wave_lambert_ba.py"
    spec = importlib.util.spec_from_file_location("three_wave_lambert_ba", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_canonical_equations_scalar_and_phase_cancellation(experiment):
    assert all(value == 0 for value in experiment.elliptic_mode_symbolic()["residuals"].values())


def test_numeric_curve_is_nonsingular_elliptic(experiment):
    data = experiment.elliptic_mode_symbolic()
    assert data["discriminant"].subs({data["kappa"]: 1, data["d"]: 1, data["e"]: 2}) == 592


def test_legendre_primitives_modes_and_lambert_at_60_digits(experiment):
    assert experiment.elliptic_identity_checks() < 1e-48


@pytest.mark.parametrize("end", [8., 30.])
def test_all_modes_against_original_hamiltonian(experiment, end):
    report = experiment.elliptic_mode_validation(end=end, points=73)["report"]
    for key in ["max_mode_error", "max_energy", "power_error", "constant_product_difference_error",
                "manley_rowe_error", "rational_equation_error"]:
        assert report[key] < 1e-8, (key, report)


def test_displayed_equations_have_only_mode_symbols_and_kappa(experiment):
    data = experiment.elliptic_mode_symbolic()
    allowed = set(data["variables"]+(data["kappa"],))
    assert all(rhs.free_symbols <= allowed for rhs in data["reduced"])
    assert all(rhs.is_rational_function(*data["variables"]) for rhs in data["reduced"])


def test_sigma_modes_against_carlson_and_full_hamiltonian(experiment):
    report = experiment.elliptic_sigma_checks()
    assert max(report.values()) < 1e-45


def test_rational_clock_and_ba_lattice_sum(experiment):
    report = experiment.elliptic_time_checks()
    assert max(report["errors"].values()) < 1e-45
    assert report["symbolic_equations"] == ("v2*v3", "v1*v3", "v1*v2", "u2*u3", "u1*u3", "u1*u2")


def test_quadratic_three_wave_integration(experiment):
    report = experiment.elliptic_time_validation()["report"]
    assert report["max_mode_error"] < 1e-8
    assert report["max_manley_rowe_error"] < 1e-9
