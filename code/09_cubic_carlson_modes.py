import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import sympy as sp
    import mpmath as mp
    import numpy as np
    from scipy.integrate import solve_ivp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


@app.function
def cubic_symbolic():
    u1, u2, v1, v2 = sp.symbols("u1 u2 v1 v2")
    variables = (u1, u2, v1, v2)
    x1, x2 = u1*v1, u2*v2
    U, V = u1*u2**2, v1*v2**2
    P = 1/(4*(1+x2))
    G = 16*x1**2+4*x1*x2**2
    Y = sp.sqrt(G)
    H = P*(U+V-Y)
    full = (sp.diff(H, v1), sp.diff(H, v2), -sp.diff(H, u1), -sp.diff(H, u2))
    root = sp.Symbol("root")
    formal = tuple(sp.diff(P, t)*(U+V-root)+P*sp.diff(U+V, t)-P*sp.diff(G, t)/(2*root) for t in (v1, v2))
    formal += tuple(-sp.diff(P, t)*(U+V-root)-P*sp.diff(U+V, t)+P*sp.diff(G, t)/(2*root) for t in (u1, u2))
    reduced = tuple(sp.factor(t.subs(root, U+V)) for t in formal)
    residuals = {}
    for j in range(4):
        residuals[f"full Hamiltonian derivative {j+1}"] = sp.factor(full[j]-formal[j].subs(root, Y))
    for j, (u, v, beta) in enumerate([(u1, v1, 1), (u2, v2, 2)]):
        residuals[f"modal power equation {j+1}"] = sp.factor(reduced[j]*v+u*reduced[j+2]+beta*P*(U-V))
    F = x1/(1+x2)
    residuals["target scalar square"] = sp.factor((P*Y)**2-4*P**2*x1*x2**2-F**2)
    rho, gamma1, gamma2 = sp.symbols("rho gamma1 gamma2", real=True)
    power1, power2 = gamma1-rho, gamma2-2*rho
    branch_difference = sp.sqrt(1+2*gamma2-4*gamma1)
    rf_args = (power1, (1+gamma2-branch_difference)/2-rho,
               (1+gamma2+branch_difference)/2-rho)
    residuals["general cubic factorisation"] = sp.expand(
        16*power1**2+4*power1*power2**2-16*sp.prod(rf_args))
    residuals["mean normalization"] = sp.expand(-(power1+power2)/3-rho).subs(gamma2, -gamma1)
    residuals["symbolic Manley-Rowe level"] = sp.expand(power2-2*power1-(gamma2-2*gamma1))
    clock = 2*rho-(1+gamma2-2*gamma1)*sp.log(gamma1-rho)
    residuals["general scalar clock"] = sp.factor(sp.diff(clock, rho)*power1/(1+power2)-1)
    positive1, positive2 = sp.symbols("positive1 positive2", positive=True)
    E = sp.asinh(2*sp.sqrt(positive1)/positive2)
    phase_root = 2*sp.sqrt(positive1)*sp.sqrt(4*positive1+positive2**2)
    residuals["elementary weighted phase sum"] = sp.simplify(
        -sp.diff(E, positive1)-2*sp.diff(E, positive2)
        -(-2+8*positive1/positive2)/phase_root)
    rational_F = positive1/(1+positive2)
    rational_P = 1/(4*(1+positive2))
    for j, (variable, beta, expected) in enumerate([
            (positive1, 1, -2/phase_root),
            (positive2, 2, 4*positive1/(positive2*phase_root))]):
        phase_derivative = (beta*rational_F/(2*variable)
            +rational_F*sp.diff(rational_P, variable)/rational_P
            -sp.diff(rational_F, variable))/(rational_P*phase_root)
        residuals[f"general reconstruction differential {j+1}"] = sp.simplify(phase_derivative-expected)
    assert all(value == 0 for value in residuals.values()), residuals
    assert all(t.is_rational_function(*variables) for t in reduced)
    return dict(variables=variables, H=H, full=full, reduced=reduced, residuals=residuals,
                rho=rho, gamma=(gamma1, gamma2), rf_args=rf_args)


@app.function
def cubic_gamma(gamma1=None, gamma2=None):
    gamma1 = -mp.mpf(4)/3 if gamma1 is None else mp.mpf(gamma1)
    gamma2 = -gamma1 if gamma2 is None else mp.mpf(gamma2)
    if not mp.almosteq(gamma1+gamma2, 0):
        raise ValueError("The canonical normalization requires gamma1+gamma2=0.")
    if gamma2-2*gamma1 <= 0:
        raise ValueError("This real plotting chart uses gamma2-2*gamma1>0.")
    return gamma1, gamma2


@app.function
def cubic_RF(rho, gamma1=None, gamma2=None):
    gamma1, gamma2 = cubic_gamma(gamma1, gamma2)
    difference = mp.sqrt(1+2*gamma2-4*gamma1)
    return mp.elliprf(gamma1-rho, (1+gamma2-difference)/2-rho,
                     (1+gamma2+difference)/2-rho)


@app.function
def cubic_scalar(z, rho0=None, gamma1=None, gamma2=None):
    gamma1, gamma2 = cubic_gamma(gamma1, gamma2)
    rho0 = gamma1-2 if rho0 is None else mp.mpf(rho0)
    if rho0 >= gamma1:
        raise ValueError("The positive real branch requires rho0<gamma1.")
    coefficient = 1+gamma2-2*gamma1
    return gamma1-coefficient/2*mp.lambertw(
        2*(gamma1-rho0)/coefficient*mp.exp((2*(gamma1-rho0)-z)/coefficient))


@app.function
def cubic_modes(rho, rho0=None, gamma1=None, gamma2=None):
    gamma1, gamma2 = cubic_gamma(gamma1, gamma2)
    rho = mp.mpf(rho)
    rho0 = gamma1-2 if rho0 is None else mp.mpf(rho0)
    x1, x2 = gamma1-rho, gamma2-2*rho
    x10, x20 = gamma1-rho0, gamma2-2*rho0
    y0 = mp.sqrt(16*x10*x10+4*x10*x20*x20)
    U0 = (y0+4*x10)/2
    u10 = mp.mpf("1.2")
    u20 = mp.sqrt(U0/u10)
    v10, v20 = x10/u10, x20/u20
    delta_RF = cubic_RF(rho, gamma1, gamma2)-cubic_RF(rho0, gamma1, gamma2)
    delta_E = mp.asinh(2*mp.sqrt(x1)/x2)-mp.asinh(2*mp.sqrt(x10)/x20)
    chi1 = -delta_RF
    chi2 = delta_E/2+delta_RF/2
    u1 = u10*mp.sqrt(x1/x10)*mp.exp(chi1)
    u2 = u20*mp.sqrt(x2/x20)*mp.exp(chi2)
    v1 = v10*mp.sqrt(x1/x10)*mp.exp(-chi1)
    v2 = v20*mp.sqrt(x2/x20)*mp.exp(-chi2)
    return u1, u2, v1, v2


@app.function
def cubic_high_precision_checks():
    with mp.workdps(65):
        errors = []
        for gamma1 in [-mp.mpf(4)/3, -mp.mpf(1)/2]:
            gamma2 = -gamma1
            for margin in map(mp.mpf, ["2", ".3", ".001"]):
                rho = gamma1-margin
                x1, x2 = gamma1-rho, gamma2-2*rho
                y = mp.sqrt(16*x1*x1+4*x1*x2*x2)
                errors.append(abs(mp.diff(lambda t: cubic_RF(t, gamma1, gamma2), rho)-2/y))
                u1, u2, v1, v2 = cubic_modes(rho, gamma1=gamma1, gamma2=gamma2)
                U, V = u1*u2*u2, v1*v2*v2
                errors.extend([abs(u1*v1-x1), abs(u2*v2-x2), abs(U-V-4*x1), abs(U+V-y)])
                p = 1/(4*(1+x2))
                rates = (p*(v2*v2-u1*(16*x1+2*x2*x2)/(U+V)),
                         p*(2*v1*v2-u2*4*x1*x2/(U+V)),
                         p*(-u2*u2+v1*(16*x1+2*x2*x2)/(U+V)),
                         p*(-2*u1*u2+v2*4*x1*x2/(U+V)))
                for j in range(4):
                    errors.append(abs(mp.diff(lambda t: cubic_modes(t, gamma1=gamma1, gamma2=gamma2)[j], rho)*x1/(1+x2)-rates[j]))
            for z in map(mp.mpf, ["0", "8", "40"]):
                rho = cubic_scalar(z, gamma1=gamma1, gamma2=gamma2)
                errors.append(abs(mp.diff(lambda t: cubic_scalar(t, gamma1=gamma1, gamma2=gamma2), z)
                                  -(gamma1-rho)/(1+gamma2-2*rho)))
        maximum = max(errors)
        assert maximum < mp.mpf("1e-50"), maximum
        return float(maximum)


@app.function
def cubic_validation(end=45., points=221, gamma1=None):
    data = cubic_symbolic()
    times = np.linspace(0, end, points)
    with mp.workdps(45):
        gamma1, gamma2 = cubic_gamma(gamma1)
        rho = np.array([float(cubic_scalar(mp.mpf(float(t)), gamma1=gamma1, gamma2=gamma2)) for t in times])
        exact = np.array([[float(v) for v in cubic_modes(cubic_scalar(mp.mpf(float(t)), gamma1=gamma1, gamma2=gamma2), gamma1=gamma1, gamma2=gamma2)] for t in times])
        gamma = np.array([float(gamma1), float(gamma2)])
    full = sp.lambdify(data["variables"], data["full"], "numpy", cse=True)
    H = sp.lambdify(data["variables"], data["H"], "numpy", cse=True)
    def rhs(t, y):
        return np.asarray(full(*y), dtype=float)
    solution = solve_ivp(rhs, (0, end), exact[0], t_eval=times, method="DOP853",
                         rtol=2e-12, atol=2e-14, max_step=.15)
    if not solution.success:
        raise RuntimeError(solution.message)
    numeric = solution.y.T
    powers = numeric[:, :2]*numeric[:, 2:]
    U, V = numeric[:, 0]*numeric[:, 1]**2, numeric[:, 2]*numeric[:, 3]**2
    report = dict(max_mode_error=float(np.max(abs(numeric-exact))),
                  max_energy=float(max(abs(H(*y)) for y in numeric)),
                  power_error=float(np.max(abs(powers-(gamma[None, :]-rho[:, None]*np.array([1, 2]))))),
                  manley_rowe_error=float(max(abs(powers[:, 1]-2*powers[:, 0]-(gamma[1]-2*gamma[0])))),
                  mean_normalization_error=float(max(abs(-(powers[:, 0]+powers[:, 1])/3-rho))),
                  component_error=float(max(abs(U-V-4*powers[:, 0]))))
    assert report["max_mode_error"] < 1e-8, report
    assert report["max_energy"] < 1e-9, report
    return dict(times=times, rho=rho, gamma=gamma, exact=exact, numeric=numeric, report=report)


@app.function
def cubic_paper_figure(result):
    """Monochrome vector-ready figure; mode indices use line styles and markers."""
    with plt.rc_context({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), constrained_layout=True)
        times = result["times"]
        indices = np.linspace(0, len(times)-1, 19, dtype=int)
        for axis, offset, name, panel in [(axes[0], 0, "u", "(a)"), (axes[1], 2, "v", "(b)")]:
            for j, (style, marker) in enumerate([("-", "o"), ("--", "s")]):
                axis.plot(times, result["exact"][:, j+offset], color="black", linestyle=style,
                          linewidth=1.3, label=rf"${name}_{j+1}$")
                axis.plot(times[indices], result["numeric"][indices, j+offset], color="black",
                          linestyle="none", marker=marker, markersize=3.7,
                          markerfacecolor="white", markeredgewidth=.8)
            axis.set_xlabel(r"$z$")
            axis.set_ylabel(rf"${name}_j$")
            axis.set_title(panel, loc="left", fontsize=10)
            axis.set_xlim(0, times[-1])
            axis.grid(color="0.85", linewidth=.45)
            axis.legend(frameon=False)
        return fig


@app.cell
def _():
    mo.md(r"""
    # Lambert W modal powers and elliptic mode reconstruction

    This notebook derives and verifies the two-pair Hamiltonian system in
    Section 6.1 of the paper, with interaction weights
    $(\beta_1,\beta_2)=(1,2)$ and interaction $u_1u_2^2+v_1v_2^2$.
    Its modal powers are expressed through Lambert W, while the individual
    modes involve elliptic integrals of the first kind on a cubic curve.

    The derivation uses the canonical coordinate $\rho$ and conserved constants
    $\gamma_j$, with $x_j=u_jv_j=\gamma_j-\beta_j\rho$ and
    $\gamma_1+\gamma_2=0$. It gives the Hamiltonian, the rational mode equations
    on the selected zero-energy component, and explicit solutions for all four
    amplitudes. Symbolic identities and independent numerical integration
    verify the solutions and produce the figure used in the paper.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 1. Hamiltonian and scalar generating equation

    With $x_1=u_1v_1,x_2=u_2v_2$, choose
    \[
    F=\frac{x_1}{1+x_2},\qquad P=\frac1{4(1+x_2)},\qquad
    Q=P\sqrt{16x_1^2+4x_1x_2^2}.
    \]
    The weighted power product is $R=x_1x_2^2$, so
    $Q^2-4P^2R=F^2$. The Hamiltonian is explicitly
    \[
    H=\frac{u_1u_2^2+v_1v_2^2
       -\sqrt{16u_1^2v_1^2+4u_1v_1u_2^2v_2^2}}
       {4(1+u_2v_2)}.
    \]
    Differentiate before imposing $H=0$. Select its positive real component
    \[
    u_1u_2^2-v_1v_2^2=4u_1v_1.
    \]
    Then $x_1'=-F$, $x_2'=-2F$. The canonical coordinate and conserved constants satisfy
    \[
    \rho=-\frac{x_1+x_2}{3},\quad
    x_1=\gamma_1-\rho,\quad x_2=\gamma_2-2\rho,\quad
    \gamma_1+\gamma_2=0.
    \]
    The conserved Manley–Rowe value is therefore $\gamma_2-2\gamma_1$:
    \[
    x_2-2x_1=\gamma_2-2\gamma_1,\qquad
    \boxed{\rho'=\frac{\gamma_1-\rho}{1+\gamma_2-2\rho}}.
    \]
    The factor $4$ in the Hamiltonian coefficients is a fixed model parameter,
    independent of the conserved Manley–Rowe value.

    Separation gives
    \[
    2(\rho-\rho_0)-(1+\gamma_2-2\gamma_1)
    \log\frac{\gamma_1-\rho}{\gamma_1-\rho_0}=z.
    \]
    For $1+\gamma_2-2\gamma_1\ne0$, the corresponding local solution is
    \[
    \boxed{\rho(z)=\gamma_1-\frac{1+\gamma_2-2\gamma_1}{2}
    W\!\left[\frac{2(\gamma_1-\rho_0)}{1+\gamma_2-2\gamma_1}
    \exp\!\left(\frac{2(\gamma_1-\rho_0)-z}{1+\gamma_2-2\gamma_1}\right)\right]}.
    \]
    Here $W$ denotes the Lambert function, defined by $W(ζ)e^{W(ζ)}=ζ$.
    For the real chart used in the numerical validation, assume $\gamma_2-2\gamma_1>0$ and
    $\rho_0<\gamma_1$, and choose $W_0$. Both modal powers then remain positive
    and $1+\gamma_2-2\rho$ stays nonzero for every finite $z\ge0$.
    """)
    return


@app.cell
def _():
    _data = cubic_symbolic()
    # Display the rational equations with their mode dependence explicit.
    _u1, _u2, _v1, _v2 = _data["variables"]
    _sum = _u1*_u2**2+_v1*_v2**2
    _denom = 4*(1+_u2*_v2)
    _term1 = 16*_u1*_v1+2*_u2**2*_v2**2
    _term2 = 4*_u1*_v1*_u2*_v2
    _terms = [(_v2**2/_denom, -_u1*_term1/(_denom*_sum)),
              (2*_v1*_v2/_denom, -_u2*_term2/(_denom*_sum)),
              (-_u2**2/_denom, _v1*_term1/(_denom*_sum)),
              (-2*_u1*_u2/_denom, _v2*_term2/(_denom*_sum))]
    _blocks = []
    for _variable, _rhs, _pair in zip(_data["variables"], _data["reduced"], _terms):
        assert sp.factor(sum(_pair)-_rhs) == 0
        _blocks.append(r"\[\frac{d "+sp.latex(_variable)+r"}{dz}="+sp.latex(_pair[0])+r"+\left("+sp.latex(_pair[1])+r"\right).\]")
    mo.md(r"""
    ## 2. The four rational mode equations

    Here are Hamilton's equations on $H=0$, with all mode dependence explicit:
    """+"\n".join(_blocks))
    return


@app.cell
def _():
    mo.md(r"""
    ## 3. Cubic reconstruction curve and elliptic integrals

    In terms of the conserved constants, the cubic is
    \[
    16x_1^2+4x_1x_2^2
    =16(\gamma_1-\rho)\left[(\gamma_1-\rho)
       +\frac{(\gamma_2-2\rho)^2}{4}\right].
    \]
    Carlson's symmetric elliptic integral of the first kind is
    \[
    R_F(a,b,c)=\frac12\int_0^\infty
       \frac{dt}{\sqrt{(t+a)(t+b)(t+c)}},\qquad a,b,c>0.
    \]
    Define its value along the power line by
    \[
    B(\rho)=R_F\!\left(\gamma_1-\rho,
      \frac{1+\gamma_2-\sqrt{1+2\gamma_2-4\gamma_1}}2-\rho,
      \frac{1+\gamma_2+\sqrt{1+2\gamma_2-4\gamma_1}}2-\rho\right).
    \]
    If $y(\rho)=\sqrt{16(\gamma_1-\rho)^2
    +4(\gamma_1-\rho)(\gamma_2-2\rho)^2}$ on the positive real branch, then
    \[
    \frac{dB}{d\rho}=\frac{2}{y(\rho)}.
    \]
    The cubic has three distinct roots provided
    $(\gamma_2-2\gamma_1)^2(1+2\gamma_2-4\gamma_1)\ne0$.
    The real chart $\gamma_2-2\gamma_1>0$, $\rho<\gamma_1$ makes all three
    Carlson arguments positive. Other charts require compatible complex branches.

    Put
    \[
    E(\rho)=\operatorname{arsinh}\frac{2\sqrt{\gamma_1-\rho}}{\gamma_2-2\rho},
    \]
    \[
    \chi_1(\rho)=-[B(\rho)-B(\rho_0)],\qquad
    \chi_2(\rho)=\frac{E(\rho)-E(\rho_0)}2
        +\frac{B(\rho)-B(\rho_0)}2.
    \]
    The weighted sum $\chi_1+2\chi_2=E(\rho)-E(\rho_0)$ is elementary, while each
    individual phase contains a nonzero first-kind integral.
    Since the first-kind differential is nonzero and holomorphic on the compact
    elliptic curve, that remaining first-kind part is non-elementary.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 4. All four amplitudes explicitly

    For compatible nonzero initial mode values at $\rho_0$, the solutions are
    \[
    u_1(z)=u_1(0)\sqrt{\frac{\gamma_1-\rho(z)}{\gamma_1-\rho_0}}
       \,e^{\chi_1(\rho(z))},\quad
    v_1(z)=v_1(0)\sqrt{\frac{\gamma_1-\rho(z)}{\gamma_1-\rho_0}}
       \,e^{-\chi_1(\rho(z))},
    \]
    \[
    u_2(z)=u_2(0)\sqrt{\frac{\gamma_2-2\rho(z)}{\gamma_2-2\rho_0}}
       \,e^{\chi_2(\rho(z))},\quad
    v_2(z)=v_2(0)\sqrt{\frac{\gamma_2-2\rho(z)}{\gamma_2-2\rho_0}}
       \,e^{-\chi_2(\rho(z))}.
    \]
    Initial compatibility is expressed without fixing the conserved quantities:
    \[
    u_1(0)v_1(0)=\gamma_1-\rho_0,\quad
    u_2(0)v_2(0)=\gamma_2-2\rho_0,\quad
    u_1(0)u_2(0)^2=\frac{y(\rho_0)+4(\gamma_1-\rho_0)}2.
    \]
    No quadrature remains in the evaluation: only Lambert W, one Carlson RF,
    algebraic operations and exponentiation. The exponential of the elementary
    phase contribution is algebraic because
    \[
    e^{E(\rho)}=
    \frac{2\sqrt{\gamma_1-\rho}
       +\sqrt{(\gamma_2-2\rho)^2+4(\gamma_1-\rho)}}{\gamma_2-2\rho}.
    \]
    The construction is asserted on the chosen component of $H=0$ and fixed
    invariant $x_2-2x_1=\gamma_2-2\gamma_1$, not across all energies of the fixed Hamiltonian.
    """)
    return


@app.cell
def _():
    cubic_result = cubic_validation()
    cubic_precision = cubic_high_precision_checks()
    mo.md(r"""
    ## 5. Numerical validation

    For the numerical validation, choose
    $\gamma_1=-4/3$, $\gamma_2=4/3$, $\rho_0=-10/3$, $u_1(0)=1.2$.
    The initial compatibility condition fixes $u_2(0)=\sqrt{16/1.2}$,
    $v_1(0)=2/1.2$, $v_2(0)=8/u_2(0)$.
    The conserved value is $\gamma_2-2\gamma_1=4$, and the Carlson function becomes
    \[
    B(\rho)=R_F(-4/3-\rho,-1/3-\rho,8/3-\rho).
    \]
    Its Legendre form is
    \[
    B(\rho)=\frac12\mathrm F\!\left(
       \arcsin\frac{2}{\sqrt{8/3-\rho}}\,\middle|\,3/4\right).
    \]
    The plotted power laws follow from
    \[
    \rho(z)=-\frac43-\frac52 W_0\!\left(\frac45e^{(4-z)/5}\right),\quad
    x_1=-\frac43-\rho,\quad x_2=\frac43-2\rho.
    \]

    Every rational equation is checked symbolically against differentiation of
    the original Hamiltonian. A separate 65-digit calculation differentiates
    the Carlson function, all four mode formulas, and Lambert W, and verifies
    both power laws, the mean normalization, and the weighted product constraints
    for two different choices of $\gamma_j$.
    Maximum residual: """ + f"{cubic_precision:.2e}." + r"""

    Lines evaluate the explicit formulas at 45-digit precision. Markers
    independently integrate the **full original Hamilton equations**, before
    restriction, over $0\le z\le45$, with DOP853, rtol $2\times10^{-12}$,
    atol $2\times10^{-14}$, maximum step $0.15$.
    """)
    return (cubic_result,)


@app.cell
def _(cubic_result):
    mo.ui.table([dict(check=key, value=value) for key, value in cubic_result["report"].items()], selection=None)
    return


@app.cell
def _(cubic_result):
    fig = cubic_paper_figure(cubic_result)
    fig
    return


if __name__ == "__main__":
    app.run()
