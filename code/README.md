# Computational notebooks

Ten self-contained Marimo notebooks accompany the main paper and supplementary material:

1. `01_general_hamiltonian.py` — canonical equations, power invariants, scalar reduction, reconstruction, initial compatibility and a general proof of Liouville integrability on the regular locus.
2. `02_inverse_construction.py` — prescribed scalar ODEs, admissible square roots, time reparameterisation and equivalent mixing functions.
3. `03_total_phase.py` — prescribed phases, correction quadratures and preservation of weighted products (Supplementary Material, Section S1).
4. `04_algebraic_examples.py` — selected main-paper summary-table checks, and the scalar degree/genus, extended Euler and Fermat/incomplete-beta families in Supplementary Material, Section S3.
5. `05_log_augmented.py` — the paper's first- and second-power logarithmic examples, explicit Lambert-W mode solutions, conservation laws and a supplementary Weierstrass reparameterisation.
6. `06_rational_generators.py` — rational scalar equations, generalised Lambert-W-type inverse laws and rational mode equations.
7. `07_inverse_spherical_bessel.py` — the supplement's branch-specific construction and independent full-system validation (Section S1.1).
8. `08_modular_lambda.py` — the paper's Hamiltonian, theta-constant modes, parameter constraints, Darboux–Halphen map and validation.
9. `09_cubic_carlson_modes.py` — Lambert-W modal powers, first-kind elliptic reconstruction, explicit rational equations with weights (1,2), and the manuscript's monochrome validation figure. The derivation retains the paper's rho/gamma notation and symbolic conserved quantities.

10. `10_three_wave_lambert_ba.py` — the three-pair example in Supplementary Section S4: Lambert-W powers, Carlson RJ and sigma/BA mode formulas, the rational clock giving the quadratic three-wave equations, and the lattice sum of the BA points.

Each notebook defines its own functions and runs independently.

## Read the executed notebooks

- [General Hamiltonian and reconstruction](exports/01_general_hamiltonian.html)
- [Inverse construction and equivalent forms](exports/02_inverse_construction.html)
- [Total modal phase and correction](exports/03_total_phase.html)
- [Algebraic examples and incomplete beta inversion](exports/04_algebraic_examples.html)
- [Log-augmented polynomial systems](exports/05_log_augmented.html)
- [Rational generators and generalised inverse laws](exports/06_rational_generators.html)
- [Inverse spherical Bessel construction](exports/07_inverse_spherical_bessel.html)
- [Modular lambda and Darboux–Halphen](exports/08_modular_lambda.html)
- [Lambert W powers and cubic Carlson mode reconstruction](exports/09_cubic_carlson_modes.html)

- [Three-wave Lambert W and Baker–Akhiezer reconstruction](exports/10_three_wave_lambert_ba.html)

The sources are authoritative; HTML files are executed walkthroughs. Run and export them using the commands in the [root README](../README.md#computational-companion). Notebook 09's `cubic_paper_figure(cubic_validation())` returns the monochrome figure used in `latex/figures/lambert_elliptic_modes.pdf`; save it with Matplotlib's `savefig` to regenerate that asset. Notebook 08's `modular_paper_figure(modular_validation())` likewise returns the figure used in `latex/figures/quartic_two_mode_validation.pdf`. The [mathematical tests](../tests/README.md) import the notebook-defined functions through Marimo's top-level function support.

Notebook 10's `three_wave_figure(elliptic_mode_validation(), elliptic_time_validation())` generates `supplementary/figures/three_wave_lambert_ba.pdf`. Its visible derivation uses the canonical rho/gamma notation; the numerical helpers use a shifted positive power internally for independent Legendre evaluation.
