# Verification

Run from the repository root after installing the dependencies described in the [root README](../README.md):

```sh
python -m pytest -q
python -m marimo check code/*.py
```

The tests execute the original eight notebooks as well as checking their mathematical functions. Notebooks 09 and 10 have the focused checks described below; their complete execution is also verified through the HTML exports. The notebook structure check is a separate command.

## Framework checks

`test_framework.py` checks notebooks 01–03.

The checks cover arbitrary symbolic coefficient functions P,Q for weight vectors `(1,)`, `(2,)`, `(1,2)`, `(1,-2)` and `(1,1,1)`, the off-level residuals underlying the selected-level reduction, commuting power invariants, and exact regular and constant-power examples. They verify that a constant root of the scalar equation alone does not guarantee mode reconstruction, and that constant powers can coexist with nonconstant modes. They also check the inverse construction, common-factor and exponential/Möbius mixing equivalences, and the total-phase correction. Mixing equivalences are checked on the selected energy level; the tests also demonstrate that equivalence need not hold off that level.

An independent 90-digit evaluation compares derivatives of explicitly corrected modes against derivatives of the original unreduced phase Hamiltonian at three points. It requires scaled residuals below 1e-55 and checks that uncorrected modes do not pass the same comparison. This is a local equation-residual check, not a numerical trajectory integration or a claim of global continuation.

The general reduction arguments remain in the paper, and notebook 01 contains the general proof of Liouville integrability on the regular locus. Finite weight-vector checks do not replace those arguments or establish independence on degenerate loci.

## Example verification

`test_examples.py` covers notebooks 04–08. It checks the representative polynomial weight families, square-factor normalization, extended Euler restriction and nine Fermat/beta cases. For the logarithmic section it checks Sergyeyev's integrals and transformed equations, the explicit Lambert-W equation, Lotka–Volterra, the PT logarithmic conservation law and scalar equation, the principal inverse-sine sign condition, the constructed three-mode change of variables and the two-mode polynomial/scalar equations. These checks do not claim a global branch-continuation theorem or independently verify the entire PT canonical coordinate transformation.

Rational inverse laws are checked by differentiation, and denominator clearing is checked only on the selected level. The Bessel and modular numerical vector fields are compared off level against high-precision derivatives of their full Hamiltonians. Their trajectories are compared with inverse-function and theta-constant solutions. The modular tests also check theta continuation, the lambda ODE and the Darboux–Halphen map.

The squared-time Lambert-W example checks the rational one-mode equations against the differentiated Hamiltonian on its selected zero-energy branch, the conserved logarithmic integral, and the scalar reduction. High-precision differentiation checks the explicit modes across two signs of the parameter, two Lambert branches, two conserved levels and both common-root signs. Independent integrations compare the explicit modes with the rational equations, the full Hamilton equations and the cubic equations in a reparameterised clock; the latter reconstructs the original time along a short complex path. Off-level high-precision gradients check the implemented full Hamilton equations separately. All comparisons use local branches away from the singular denominators.

The example-notebook checks also require recognised display-math elements and bracket delimiters in source.

`test_cubic_carlson_modes.py` checks the Lambert-W/elliptic example in Section 6.1 and notebook 09. It verifies the Hamiltonian derivatives, rational selected-level equations, rho/gamma normalization, symbolic conserved power difference, scalar clock, and reconstruction differentials. A 65-digit calculation differentiates all four explicit mode formulas and the Carlson primitive for two invariant choices. The numerical tests compare with the full Hamilton equations over intervals ending at z=10 and z=45 for both choices. The manuscript figure uses `cubic_paper_figure(cubic_validation())`, with black lines, distinct line styles and open markers.

`test_three_wave_lambert_ba.py` checks notebook 10 and Supplementary Section S4. It verifies the original Hamiltonian derivatives, the Lambert power law, the elliptic curve, all six mode formulas, and their agreement with the full Hamiltonian integration. Independent 60-digit checks compare Carlson RJ, Legendre and sigma formulas, differentiate the BA solutions directly, and verify the rational clock and the BA lattice sum for two parameter choices. A separate integration of the quadratic three-wave system checks the reparameterised trajectory and its conserved quantities.

## Numerical settings and limits

The Bessel trajectory test uses DOP853 with `rtol=1e-11`, `atol=1e-13` and `max_step=0.05`, stopping at 98% of the selected inverse branch before its critical endpoint. The tests allow `1e-7` for mode, modal-power and absolute Hamiltonian errors, and `1e-11` for the inverse-function residual.

Notebook 07 and the supplementary document use `alpha_1=alpha_2=1`, with initial modal powers `x_1(0)=5.8116` and `x_2(0)=3.4584`. Initial modes are computed from the sine-integral formulas:

```text
u_j(0) = sqrt(x_j(0))*exp(a_j*Si(b_j*x_j(0)))
v_j(0) = sqrt(x_j(0))*exp(-a_j*Si(b_j*x_j(0)))
```

These data satisfy the selected `H=0` branch without additive phase constants. The supplement's Bessel comparison figure is generated by notebook 07's `bessel_figure` function from the full-system validation.

The modular trajectory test uses DOP853 with `rtol=1e-10` and `atol=1e-12` over real tau in `[0,8]`, sampled at 257 points. The tests allow `2e-7` for complex mode, invariant, modal-power and absolute Hamiltonian errors.

Solver tolerances and observed errors are distinct quantities. These checks supplement the mathematical arguments; they do not establish global existence or branch regularity. There is no implementation of general hyperelliptic sigma functions, and the optical hierarchy is covered by selected scalar examples rather than every optical solution or classical-mechanics projection.

## Validation record

The recorded validation on 18 October 2026 used Python 3.13.4 and the dependency versions in [environment.json](../environment.json) and [requirements-lock.txt](../requirements-lock.txt):

- All 61 tests passed, including complete execution of all eight notebooks.
- Marimo's notebook structure check reported no issues.
- All eight HTML exports executed successfully.
- `python -m pip check` reported no broken requirements.
- The same 61 tests passed with the notebook sources, tests and pytest configuration copied to a separate temporary directory using the same installed environment. This checks source-path independence, not a second installation or platform.

The recorded maximum Bessel mode error was approximately `4.7e-9`, with maximum absolute Hamiltonian residual `1.7e-9`. The modular equivalents were approximately `4.4e-10` and `1.4e-10`. These are observed results for the selected trajectories, separate from the solver tolerances and test thresholds above.
