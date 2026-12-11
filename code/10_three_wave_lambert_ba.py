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
def elliptic_mode_symbolic():
    """Full Hamiltonian differentiation and exact rational mode equations on H=0."""
    u, v = sp.symbols("u1:4", positive=True), sp.symbols("v1:4", positive=True)
    kappa = sp.Symbol("kappa", positive=True)
    x = tuple(u[j]*v[j] for j in range(3))
    U, V = sp.prod(u), sp.prod(v)
    F = x[0]/(1+x[1])
    Y = sp.sqrt(1+4*kappa**2*sp.prod(x))
    H = F*(kappa*(U+V)-Y)
    full = tuple(sp.diff(H, value) for value in v)+tuple(-sp.diff(H, value) for value in u)
    reduced = tuple(kappa*F*sp.prod(v[k] for k in range(3) if k != j)*(V-U)/(U+V) for j in range(3))
    reduced += tuple(kappa*F*sp.prod(u[k] for k in range(3) if k != j)*(V-U)/(U+V) for j in range(3))
    residuals = {}
    for j in range(6):
        residuals[f"canonical equation {j+1} on H=0"] = sp.factor(
            full[j].subs(Y, kappa*(U+V))-reduced[j])
    for j in range(3):
        residuals[f"power equation {j+1}"] = sp.factor(
            reduced[j]*v[j]+u[j]*reduced[j+3]+kappa*F*(U-V))
    residuals["constant U-V"] = sp.factor(sum(
        sp.prod(u[k] for k in range(3) if k != j)*reduced[j]
        -sp.prod(v[k] for k in range(3) if k != j)*reduced[j+3] for j in range(3)))
    s, d, e, s0, z = sp.symbols("s d e s0 z", positive=True)
    K = 1+d
    T = s+K*sp.log(s)
    scalar = -s/(s+K)
    residuals["scalar separated clock"] = sp.factor(sp.diff(T, s)*scalar+1)
    W = sp.LambertW(s0/K*sp.exp((s0-z)/K))
    explicit_s = K*W
    residuals["Lambert W scalar solution"] = sp.simplify(sp.diff(explicit_s, z)+explicit_s/(explicit_s+K))
    # Cancellation of transverse derivatives when P=kappa*F, before any
    # assumption that F is a function of the mean.
    fj, f, t = sp.symbols("Fj f x", nonzero=True)
    residuals["phase cancellation"] = sp.cancel((f/(2*t)+f*(fj/f)-fj)-f/(2*t))
    N = 1+4*kappa**2*s*(s+d)*(s+e)
    disc = sp.factor(sp.discriminant(N, s))
    assert all(value == 0 for value in residuals.values()), residuals
    assert all(value.is_rational_function(*(u+v)) for value in reduced)
    return dict(variables=u+v, kappa=kappa, F=F, H=H, full=full,
                reduced=reduced, residuals=residuals, N=N, discriminant=disc,
                s=s, d=d, e=e, explicit_s=explicit_s)


@app.function
def elliptic_curve_parameters(kappa="1", d="1", e="2"):
    """Legendre form for three distinct real roots r1>r2>r3, all negative."""
    kappa, d, e = mp.mpf(kappa), mp.mpf(d), mp.mpf(e)
    roots = mp.polyroots([1, d+e, d*e, 1/(4*kappa*kappa)], maxsteps=300)
    if any(abs(mp.im(r)) > 100*mp.eps for r in roots):
        raise ValueError("This real Legendre chart requires three distinct real roots.")
    r1, r2, r3 = sorted([mp.re(r) for r in roots], reverse=True)
    if not r3 < r2 < r1 < 0:
        raise ValueError("Use three distinct negative roots for the positive real s branch.")
    A = r1-r3
    return dict(kappa=kappa, d=d, e=e, roots=(r1, r2, r3), A=A, m=(r2-r3)/A)


@app.function
def elliptic_phase_primitive(s, delta, curve):
    """Primitive in s of -1/[2(s+delta)sqrt(1+4*kappa^2*s(s+d)(s+e))]."""
    r3 = curve["roots"][2]
    A, m, kappa = curve["A"], curve["m"], curve["kappa"]
    phi = mp.asin(mp.sqrt(A/(s-r3)))
    characteristic = -(r3+delta)/A
    return (mp.ellipf(phi, m)-mp.ellippi(characteristic, phi, m))/(2*kappa*mp.sqrt(A)*(r3+delta))


@app.function
def elliptic_modes_from_s(s, curve, s0="2"):
    """All six amplitudes from incomplete Legendre elliptic integrals, no quadrature."""
    s, s0 = mp.mpf(s), mp.mpf(s0)
    offsets = (mp.mpf(0), curve["d"], curve["e"])
    x0 = [s0+t for t in offsets]
    R0 = mp.fprod(x0)
    y0 = mp.sqrt(1+4*curve["kappa"]**2*R0)
    U0 = (y0+1)/(2*curve["kappa"])
    alpha = [mp.mpf("1.1"), mp.mpf(".8")]
    alpha.append(U0/(mp.sqrt(R0)*mp.fprod(alpha)))
    phases = [elliptic_phase_primitive(s, t, curve)-elliptic_phase_primitive(s0, t, curve) for t in offsets]
    u = [a*mp.sqrt(s+t)*mp.exp(I) for a, t, I in zip(alpha, offsets, phases)]
    v = [(s+t)/a for a, t in zip(u, offsets)]
    return tuple(u+v)


@app.function
def elliptic_scalar(z, s0="2", d="1"):
    s0, K = mp.mpf(s0), 1+mp.mpf(d)
    return K*mp.lambertw(s0/K*mp.exp((s0-z)/K))


@app.function
def elliptic_identity_checks():
    """60-digit checks of elliptic primitives and all mode derivatives in two charts."""
    with mp.workdps(60):
        errors = []
        for settings in [("1", "1", "2"), ("1.3", ".8", "1.7")]:
            curve = elliptic_curve_parameters(*settings)
            kappa, d, e = curve["kappa"], curve["d"], curve["e"]
            for s in map(mp.mpf, ["1.8", ".3", ".005"]):
                y = mp.sqrt(1+4*kappa*kappa*s*(s+d)*(s+e))
                for delta in (mp.mpf(0), d, e):
                    expected = -1/(2*(s+delta)*y)
                    errors.append(abs(mp.diff(lambda t: elliptic_phase_primitive(t, delta, curve), s)-expected))
                modes = elliptic_modes_from_s(s, curve)
                u, v = modes[:3], modes[3:]
                U, V = mp.fprod(u), mp.fprod(v)
                errors.append(abs(kappa*(U-V)-1))
                errors.append(abs(kappa*(U+V)-y))
                f = s/(1+s+d)
                for j in range(3):
                    du = -f*mp.fprod(v[k] for k in range(3) if k != j)/(U+V)
                    dv = -f*mp.fprod(u[k] for k in range(3) if k != j)/(U+V)
                    errors.append(abs(mp.diff(lambda t: elliptic_modes_from_s(t, curve)[j], s)*(-f)-du))
                    errors.append(abs(mp.diff(lambda t: elliptic_modes_from_s(t, curve)[j+3], s)*(-f)-dv))
            for z in map(mp.mpf, ["0", "7", "25"]):
                s = elliptic_scalar(z, d=d)
                errors.append(abs(mp.diff(lambda t: elliptic_scalar(t, d=d), z)+s/(s+1+d)))
        maximum = max(errors)
        assert maximum < mp.mpf("1e-48"), maximum
        return float(maximum)


@app.function
def elliptic_mode_validation(end=30., points=241):
    data = elliptic_mode_symbolic()
    times = np.linspace(0, end, points)
    with mp.workdps(45):
        curve = elliptic_curve_parameters()
        scalar = np.array([float(elliptic_scalar(mp.mpf(float(t)))) for t in times])
        exact = np.array([[float(value) for value in elliptic_modes_from_s(elliptic_scalar(mp.mpf(float(t))), curve)] for t in times])
        curve_report = dict(roots=[float(r) for r in curve["roots"]], modulus=float(curve["m"]))
    full = sp.lambdify(data["variables"], [r.subs(data["kappa"], 1) for r in data["full"]], "numpy", cse=True)
    restricted = sp.lambdify(data["variables"], [r.subs(data["kappa"], 1) for r in data["reduced"]], "numpy", cse=True)
    H = sp.lambdify(data["variables"], data["H"].subs(data["kappa"], 1), "numpy", cse=True)
    def rhs(t, values):
        return np.asarray(full(*values), dtype=float)
    solution = solve_ivp(rhs, (0, end), exact[0], t_eval=times, method="DOP853",
                         rtol=2e-12, atol=2e-14, max_step=.15)
    if not solution.success:
        raise RuntimeError(solution.message)
    numeric = solution.y.T
    powers = numeric[:, :3]*numeric[:, 3:]
    U, V = np.prod(numeric[:, :3], axis=1), np.prod(numeric[:, 3:], axis=1)
    report = dict(max_mode_error=float(np.max(abs(numeric-exact))),
                  max_energy=float(max(abs(H(*values)) for values in numeric)),
                  power_error=float(np.max(abs(powers-(scalar[:, None]+np.array([0., 1., 2.]))))),
                  constant_product_difference_error=float(max(abs(U-V-1))),
                  manley_rowe_error=float(np.max(abs(powers[:, 1:]-powers[:, :1]-np.array([1., 2.])))),
                  rational_equation_error=float(max(np.max(abs(rhs(t, y)-restricted(*y))) for t, y in zip(times, exact))),
                  final_s=float(scalar[-1]), end_time=float(end))
    assert report["max_mode_error"] < 1e-8, report
    assert report["max_energy"] < 1e-9, report
    assert report["rational_equation_error"] < 1e-10, report
    return dict(times=times, scalar=scalar, exact=exact, numeric=numeric, report=report, curve_report=curve_report)



@app.function
def elliptic_sigma_chart(curve):
    """Rectangular Weierstrass lattice, with wp'(xi)=Y/kappa."""
    shift = (curve["d"]+curve["e"])/3
    roots = tuple(r+shift for r in curve["roots"])
    A, m = curve["A"], curve["m"]
    omega1 = mp.ellipk(m)/mp.sqrt(A)
    omega3 = 1j*mp.ellipk(1-m)/mp.sqrt(A)
    q = mp.exp(1j*mp.pi*omega3/omega1)
    eta1 = mp.sqrt(A)*mp.ellipe(m)-roots[0]*omega1
    def wp(value):
        sn = mp.ellipfun("sn", mp.sqrt(A)*value, m)
        return roots[2]+A/sn**2
    def wpprime(value):
        arg = mp.sqrt(A)*value
        sn, cn, dn = (mp.ellipfun(name, arg, m) for name in ("sn", "cn", "dn"))
        return -2*A**mp.mpf("1.5")*cn*dn/sn**3
    def inverse(value):
        return mp.ellipf(mp.asin(mp.sqrt(A/(value-roots[2]))), m)/mp.sqrt(A)
    def sigma(value):
        v = mp.pi*value/(2*omega1)
        return (2*omega1/mp.pi*mp.exp(eta1*value**2/(2*omega1))
                *mp.jtheta(1, v, q)/mp.jtheta(1, 0, q, 1))
    def zeta(value):
        v = mp.pi*value/(2*omega1)
        return eta1*value/omega1+mp.pi/(2*omega1)*mp.jtheta(1, v, q, 1)/mp.jtheta(1, v, q)
    offsets = (mp.mpf(0), curve["d"], curve["e"])
    points = []
    for delta in offsets:
        point = inverse(shift-delta)
        if abs(wpprime(point)-1/curve["kappa"]) > abs(wpprime(-point)-1/curve["kappa"]):
            point = -point
        points.append(point)
    def argument(rho):
        # rho = -s-shift; this sign selects the positive wp' sheet.
        return -mp.elliprf(-rho-roots[0], -rho-roots[1], -rho-roots[2])
    return dict(shift=shift, roots=roots, omega1=omega1, omega3=omega3,
                q=q, eta1=eta1, points=tuple(points), argument=argument,
                wp=wp, wpprime=wpprime, sigma=sigma, zeta=zeta,
                gamma=tuple(delta-shift for delta in offsets))


@app.function
def elliptic_BA_ratio(xi, xi0, point, chart):
    """Psi(xi,a)/Psi(xi0,a), evaluated as explicit sigma ratios."""
    sigma, zeta = chart["sigma"], chart["zeta"]
    return (sigma(xi+point)*sigma(xi0)/(sigma(xi)*sigma(xi0+point))
            *mp.exp(-zeta(point)*(xi-xi0)))


@app.function
def elliptic_sigma_modes(rho, curve, chart=None, rho0=None):
    """All six BA/sigma modes in the canonical rho coordinate."""
    chart = elliptic_sigma_chart(curve) if chart is None else chart
    rho0 = -2-chart["shift"] if rho0 is None else mp.mpf(rho0)
    initial = elliptic_modes_from_s(-rho0-chart["shift"], curve,
                                   s0=-rho0-chart["shift"])
    xi, xi0 = chart["argument"](rho), chart["argument"](rho0)
    return tuple(initial[j]*elliptic_BA_ratio(xi, xi0, a, chart)
                 for j, a in enumerate(chart["points"]))+tuple(
        initial[j+3]*elliptic_BA_ratio(xi, xi0, -a, chart)
        for j, a in enumerate(chart["points"]))


@app.function
def elliptic_sigma_checks():
    """Independent RJ, Legendre, sigma, and full-Hamiltonian checks at 60 digits."""
    with mp.workdps(60):
        errors = {name: mp.mpf(0) for name in (
            "uniformisation", "pole points", "sigma logarithmic derivative",
            "BA logarithmic derivative", "RJ versus Legendre phases",
            "sigma versus Legendre modes", "exponentiated RJ versus BA ratio",
            "modal powers", "full Hamiltonian derivative", "energy")}
        def record(name, residual, scale=1):
            errors[name] = max(errors[name], abs(residual)/max(1, abs(scale)))
        for settings in [("1", "1", "2"), ("1.3", ".8", "1.7")]:
            curve = elliptic_curve_parameters(*settings)
            chart = elliptic_sigma_chart(curve)
            kappa, d, e = curve["kappa"], curve["d"], curve["e"]
            rho0 = -2-chart["shift"]
            xi0 = chart["argument"](rho0)
            for gamma, point in zip(chart["gamma"], chart["points"]):
                record("pole points", chart["wp"](point)+gamma)
                record("pole points", chart["wpprime"](point)-1/kappa)
            for power in map(mp.mpf, ["2", "1.8", ".3", ".005"]):
                rho = -power-chart["shift"]
                xi = chart["argument"](rho)
                Y = mp.sqrt(1+4*kappa**2*power*(power+d)*(power+e))
                record("uniformisation", chart["wp"](xi)+rho)
                record("uniformisation", chart["wpprime"](xi)-Y/kappa)
                record("sigma logarithmic derivative",
                       mp.diff(chart["sigma"], xi)/chart["sigma"](xi)-chart["zeta"](xi))
                modes = elliptic_sigma_modes(rho, curve, chart)
                reference = elliptic_modes_from_s(power, curve)
                for value, target in zip(modes, reference):
                    record("sigma versus Legendre modes", value-target, target)
                for j, (delta, gamma, point) in enumerate(zip(
                        (mp.mpf(0), d, e), chart["gamma"], chart["points"])):
                    expected = (chart["wpprime"](xi)-1/kappa)/(2*(gamma-rho))
                    actual = mp.diff(lambda t: elliptic_BA_ratio(t, xi0, point, chart), xi)
                    actual /= elliptic_BA_ratio(xi, xi0, point, chart)
                    record("BA logarithmic derivative", actual-expected, expected)
                    def rj_at(value):
                        return mp.elliprj(*(value-r for r in curve["roots"]), value+delta)
                    chi_rj = (rj_at(power)-rj_at(mp.mpf(2)))/(6*kappa)
                    chi_legendre = elliptic_phase_primitive(power, delta, curve)-elliptic_phase_primitive(mp.mpf(2), delta, curve)
                    record("RJ versus Legendre phases", chi_rj-chi_legendre)
                    ratio = elliptic_BA_ratio(xi, xi0, point, chart)/elliptic_BA_ratio(xi, xi0, -point, chart)
                    record("exponentiated RJ versus BA ratio", ratio-mp.exp(2*chi_rj), ratio)
                    record("modal powers", modes[j]*modes[j+3]-(gamma-rho))
                def energy(*values):
                    u, v = values[:3], values[3:]
                    x = [u[j]*v[j] for j in range(3)]
                    return x[0]/(1+x[1])*(kappa*(mp.fprod(u)+mp.fprod(v))
                               -mp.sqrt(1+4*kappa**2*mp.fprod(x)))
                record("energy", energy(*modes))
                f = power/(1+power+d)
                for j in range(6):
                    # Differentiate the original off-level Hamiltonian directly.
                    index = j+3 if j < 3 else j-3
                    def vary(value):
                        values = list(modes)
                        values[index] = value
                        return energy(*values)
                    full = mp.diff(vary, modes[index])*(1 if j < 3 else -1)
                    derivative = mp.diff(lambda r: elliptic_sigma_modes(r, curve, chart)[j], rho)*f
                    record("full Hamiltonian derivative", derivative-full, full)
        assert max(errors.values()) < mp.mpf("1e-45"), errors
        return {key: float(value) for key, value in errors.items()}



@app.function
def elliptic_time_checks():
    """Exact quadratic reparameterisation and 60-digit BA/lattice checks."""
    data = elliptic_mode_symbolic()
    variables = data["variables"]
    u, v = variables[:3], variables[3:]
    U, V = sp.prod(u), sp.prod(v)
    K = V-U
    polynomial = tuple(sp.diff(K, t) for t in v)+tuple(-sp.diff(K, t) for t in u)
    clock = -data["F"]/(U+V)
    # On the selected component kappa*(U-V)=1, every residual vanishes.
    for rhs, target in zip(data["reduced"], polynomial):
        assert sp.factor(rhs/clock-target
                         -(data["kappa"]*(U-V)-1)*target) == 0
    report = {key: mp.mpf(0) for key in (
        "algebraic clock", "BA derivative in elliptic time", "BA lattice representative invariance",
        "a1+a2+a3 modulo lattice", "elliptic-time Hamiltonian level")}
    lattice_records = []
    with mp.workdps(60):
        for settings in [("1", "1", "2"), ("1.3", ".8", "1.7")]:
            curve = elliptic_curve_parameters(*settings)
            chart = elliptic_sigma_chart(curve)
            xi0 = chart["argument"](-2-chart["shift"])
            initial = elliptic_sigma_modes(-2-chart["shift"], curve, chart)
            total = sum(chart["points"])
            n = int(mp.nint(mp.re(total)/(2*chart["omega1"])))
            m = int(mp.nint(mp.im(total)/(2*mp.im(chart["omega3"]))))
            residual = total-2*n*chart["omega1"]-2*m*chart["omega3"]
            report["a1+a2+a3 modulo lattice"] = max(report["a1+a2+a3 modulo lattice"], abs(residual))
            lattice_records.append(dict(kappa=settings[0], d=settings[1], e=settings[2],
                                        real_periods=n, imaginary_periods=m,
                                        lattice_residual=float(abs(residual))))
            for power in map(mp.mpf, ["2", ".3", ".005"]):
                rho = -power-chart["shift"]
                xi = chart["argument"](rho)
                def ba_modes(arg):
                    return tuple(initial[j]*elliptic_BA_ratio(arg, xi0, a, chart)
                                 for j, a in enumerate(chart["points"]))+tuple(
                        initial[j+3]*elliptic_BA_ratio(arg, xi0, -a, chart)
                        for j, a in enumerate(chart["points"]))
                values = ba_modes(xi)
                U_value, V_value = mp.fprod(values[:3]), mp.fprod(values[3:])
                F = power/(1+power+curve["d"])
                clock_modes = -values[0]*values[3]/((1+values[1]*values[4])*(U_value+V_value))
                clock_derivative = mp.diff(chart["argument"], rho)*F
                report["algebraic clock"] = max(report["algebraic clock"], abs(clock_modes-clock_derivative))
                report["elliptic-time Hamiltonian level"] = max(
                    report["elliptic-time Hamiltonian level"], abs(V_value-U_value+1/curve["kappa"]))
                for j in range(6):
                    block = values[3:] if j < 3 else values[:3]
                    target = mp.fprod(block[k] for k in range(3) if k != j%3)
                    derivative = mp.diff(lambda arg: ba_modes(arg)[j], xi)
                    report["BA derivative in elliptic time"] = max(
                        report["BA derivative in elliptic time"], abs(derivative-target)/max(1,abs(target)))
                # Shift one point so that the sum of representatives is zero.
                a = chart["points"][0]
                before = elliptic_BA_ratio(xi, xi0, a, chart)
                after = elliptic_BA_ratio(xi, xi0, a-total, chart)
                report["BA lattice representative invariance"] = max(
                    report["BA lattice representative invariance"], abs(after-before)/max(1,abs(before)))
        assert max(report.values()) < mp.mpf("1e-45"), report
    return dict(symbolic_equations=tuple(map(str, polynomial)),
                errors={key:float(value) for key,value in report.items()},
                lattice=lattice_records)


@app.function
def elliptic_time_validation(end=30., points=101):
    """Integrate the quadratic equations in xi, independently of the z system."""
    times = np.linspace(0, end, points)
    with mp.workdps(45):
        curve = elliptic_curve_parameters()
        chart = elliptic_sigma_chart(curve)
        xis = np.array([float(mp.re(chart["argument"](
            -elliptic_scalar(mp.mpf(float(z)))-chart["shift"]))) for z in times])
        # Keep the exact starting argument for BA initial normalisation.
        exact_xi0 = chart["argument"](-2-chart["shift"])
        initial = elliptic_sigma_modes(-2-chart["shift"], curve, chart)
        exact = np.array([[complex(initial[j]*elliptic_BA_ratio(
            chart["argument"](-elliptic_scalar(mp.mpf(float(z)))-chart["shift"]),
            exact_xi0, (chart["points"][j] if j<3 else -chart["points"][j-3]), chart))
            for j in range(6)] for z in times])
    def rhs(xi, values):
        u1,u2,u3,v1,v2,v3 = values
        return np.array([v2*v3,v1*v3,v1*v2,u2*u3,u1*u3,u1*u2])
    solution = solve_ivp(rhs, (xis[0],xis[-1]), np.real(exact[0]), t_eval=xis,
                         method="DOP853", rtol=2e-12,atol=2e-14,max_step=.01)
    assert solution.success, solution.message
    numeric = solution.y.T
    powers = numeric[:,:3]*numeric[:,3:]
    U,V = np.prod(numeric[:,:3],axis=1), np.prod(numeric[:,3:],axis=1)
    report = dict(max_mode_error=float(np.max(abs(numeric-exact))),
                  max_hamiltonian_error=float(np.max(abs(V-U+1))),
                  max_manley_rowe_error=float(np.max(abs(powers[:,1:]-powers[:,:1]-[1,2]))),
                  xi_start=float(xis[0]),xi_end=float(xis[-1]),original_time_end=float(end))
    assert report["max_mode_error"] < 1e-8, report
    assert report["max_hamiltonian_error"] < 1e-9, report
    return dict(times=times,xis=xis,exact=exact,numeric=numeric,report=report)



@app.function
def three_wave_figure(original, elliptic):
    """Monochrome comparison in original time and elliptic time."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for row, result, clock, xlabel in (
            (0, original, "times", r"$z$"), (1, elliptic, "xis", r"$\xi$")):
        for column, offset, name in ((0, 0, "u"), (1, 3, "v")):
            axis = axes[row, column]
            indices = np.unique(np.linspace(0, len(result[clock])-1, 19).astype(int))
            for j, (style, marker) in enumerate(zip(("-", "--", ":"), ("o", "s", "^"))):
                axis.plot(result[clock], np.real(result["exact"][:, j+offset]),
                          color="black", linestyle=style, label=rf"${name}_{j+1}$")
                axis.plot(result[clock][indices], np.real(result["numeric"][indices, j+offset]),
                          color="black", linestyle="none", marker=marker,
                          markersize=3.5, markerfacecolor="white", markeredgewidth=.8)
            axis.set_xlabel(xlabel)
            axis.set_ylabel(rf"${name}_j$")
            axis.set_title(("Original Hamilton equations" if row == 0 else "Quadratic three-wave equations"), fontsize=10)
            axis.grid(color=".85", linewidth=.5)
            axis.legend(frameon=False)
    return fig


@app.cell
def _():
    mo.md(r"""
    # Three-wave modes with Lambert W evolution and Baker–Akhiezer reconstruction

    This notebook accompanies Section S4 of the Supplementary Material. A
    Hamiltonian with three canonical mode pairs gives rational mode equations
    on a selected zero-energy component. Its modal powers follow Lambert W,
    and each individual mode has both a third-kind elliptic-integral formula
    and a Weierstrass sigma-ratio formula.

    A rational change of time transforms the equations into the quadratic
    three-wave system. The sigma expressions are its genus-one
    Baker–Akhiezer (BA) solutions evaluated along the original-time trajectory.
    Symbolic identities, 60-digit calculations and independent integrations
    check the construction. All statements use compatible local branches,
    nonzero displayed denominators and a nonsingular elliptic curve.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 1. Hamiltonian and selected energy component

    Take $N=3$, $\beta_j=1$, $x_j=u_jv_j$, $\kappa>0$, and choose
    \[
    F=\frac{x_1}{1+x_2},\qquad P=\kappa F,\qquad
    Q=F\sqrt{1+4\kappa^2x_1x_2x_3}.
    \]
    Then $Q^2-4P^2x_1x_2x_3=F^2$. In the modes the Hamiltonian is
    \[
    H=\frac{u_1v_1}{1+u_2v_2}
    \left[\kappa(u_1u_2u_3+v_1v_2v_3)
    -\sqrt{1+4\kappa^2u_1u_2u_3v_1v_2v_3}\right].
    \]
    Differentiate before restricting to $H=0$. Where $F\ne0$, the zero-energy
    relation implies $\kappa(u_1u_2u_3-v_1v_2v_3)=\pm1$. Select the plus
    sign with initially positive real modes and the positive square root.
    The powers satisfy $x_j'=-F$. Thus
    \[
    \rho=-\frac{x_1+x_2+x_3}{3},\qquad
    x_j=\gamma_j-\rho,\qquad \sum_j\gamma_j=0,
    \]
    and
    \[
    \rho'=\frac{\gamma_1-\rho}{1+\gamma_2-\rho}.
    \]
    The two independent power differences are the Manley–Rowe constants.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 2. Explicit rational mode equations

    On the selected component, Hamilton's equations are
    \[
    u_1'=-\frac{u_1v_1v_2v_3}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)},\qquad
    u_2'=-\frac{u_1v_1^2v_3}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)},
    \]
    \[
    u_3'=-\frac{u_1v_1^2v_2}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)},\qquad
    v_1'=-\frac{u_1u_2u_3v_1}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)},
    \]
    \[
    v_2'=-\frac{u_1^2u_3v_1}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)},\qquad
    v_3'=-\frac{u_1^2u_2v_1}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)}.
    \]
    These equations describe the chosen component, not all energy levels of
    the fixed Hamiltonian. The symbolic checks differentiate the original
    Hamiltonian before imposing the energy and component constraints.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 3. Lambert W modal powers

    Write $C=1+\gamma_2-\gamma_1$, with $C\ne0$. Separation gives
    \[
    (\rho-\rho_0)-C\log\frac{\gamma_1-\rho}{\gamma_1-\rho_0}=z.
    \]
    Therefore
    \[
    \rho(z)=\gamma_1-CW\!\left[
       \frac{\gamma_1-\rho_0}{C}
       \exp\!\left(\frac{\gamma_1-\rho_0-z}{C}\right)\right],
    \qquad x_j(z)=\gamma_j-\rho(z).
    \]
    Here $W$ is Lambert's function, $W(w)e^{W(w)}=w$. The local branch is
    fixed by the initial condition. If $C=0$, the regular scalar equation is
    simply $\rho'=1$.

    In the numerical chart, $\gamma=(-1,0,1)$, $\rho_0=-3$, $\kappa=1$:
    \[
    \rho(z)=-1-2W_0(e^{1-z/2}),\qquad
    (x_1,x_2,x_3)=(-1-\rho,-\rho,1-\rho).
    \]
    All three powers remain positive for finite $z\ge0$.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 4. Third-kind reconstruction and Carlson RJ

    Define
    \[
    Y(\rho)^2=1+4\kappa^2\prod_j(\gamma_j-\rho),\qquad
    \frac{d\chi_j}{d\rho}=\frac{1}{2(\gamma_j-\rho)Y(\rho)},
    \quad \chi_j(\rho_0)=0.
    \]
    The solutions are
    \[
    u_j(z)=u_j(0)\sqrt{\frac{\gamma_j-\rho(z)}{\gamma_j-\rho_0}}
       e^{\chi_j(\rho(z))},\qquad
    v_j(z)=v_j(0)\sqrt{\frac{\gamma_j-\rho(z)}{\gamma_j-\rho_0}}
       e^{-\chi_j(\rho(z))}.
    \]
    Initial data must satisfy $u_j(0)v_j(0)=\gamma_j-\rho_0$ and
    \[
    \prod_j u_j(0)=\frac{Y(\rho_0)+1}{2\kappa},\qquad
    \prod_j v_j(0)=\frac{Y(\rho_0)-1}{2\kappa}.
    \]
    Set
    \[
    g_2=-4\sum_{j<k}\gamma_j\gamma_k,\qquad
    g_3=-4\gamma_1\gamma_2\gamma_3-\kappa^{-2},
    \]
    and let $e_i$ be the roots of $4X^3-g_2X-g_3$.
    For the positive real chart with three distinct real roots,
    \[
    \mathcal J_j(\rho)=\frac{1}{6\kappa}
       R_J(-\rho-e_1,-\rho-e_2,-\rho-e_3,\gamma_j-\rho),
    \qquad \chi_j=\mathcal J_j(\rho)-\mathcal J_j(\rho_0).
    \]
    Carlson's convention is
    \[
    R_J(a,b,c,p)=\frac32\int_0^\infty
       \frac{dt}{(t+p)\sqrt{(t+a)(t+b)(t+c)}}.
    \]
    These are Abelian integrals of the third kind. Their weighted product
    constraint fixes the elementary sum
    \[
    e^{2\sum_j\chi_j}=
    \frac{(Y(\rho)+1)/(Y(\rho)-1)}{(Y(\rho_0)+1)/(Y(\rho_0)-1)}.
    \]
    The implementation also evaluates the phases independently using
    Legendre elliptic integrals, providing a separate comparison.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 5. Sigma ratios and Baker–Akhiezer factors

    Choose the elliptic argument $\xi$ so that
    \[
    \wp(\xi)=-\rho,\qquad \wp'(\xi)=Y(\rho)/\kappa,
    \qquad \frac{d\xi}{d\rho}=-\frac{\kappa}{Y(\rho)}.
    \]
    The sign in the positive real chart is fixed by
    $\xi=-R_F(-\rho-e_1,-\rho-e_2,-\rho-e_3)$.
    Choose $a_j$ with $\wp(a_j)=-\gamma_j$, $\wp'(a_j)=1/\kappa$ and define
    \[
    \Psi(\xi,a)=\frac{\sigma(\xi+a)}{\sigma(\xi)\sigma(a)}e^{-\zeta(a)\xi}.
    \]
    The zeta addition formula gives
    \[
    \partial_\xi\log\Psi(\xi,a_j)
       =\frac{\wp'(\xi)-1/\kappa}{2(\wp(\xi)+\gamma_j)}.
    \]
    Combining the square-root power factor and third-kind phase yields
    \[
    u_j(z)=u_j(0)\frac{\Psi(\xi(z),a_j)}{\Psi(\xi_0,a_j)},\qquad
    v_j(z)=v_j(0)\frac{\Psi(\xi(z),-a_j)}{\Psi(\xi_0,-a_j)}.
    \]
    In particular,
    \[
    \frac{u_j(z)}{u_j(0)}=
    \frac{\sigma(\xi(z)+a_j)\sigma(\xi_0)}
         {\sigma(\xi(z))\sigma(\xi_0+a_j)}
    e^{-\zeta(a_j)(\xi(z)-\xi_0)}.
    \]
    The exponential of the Carlson contribution satisfies
    \[
    e^{2\chi_j}=
    \frac{\Psi(\xi,a_j)/\Psi(\xi,-a_j)}
         {\Psi(\xi_0,a_j)/\Psi(\xi_0,-a_j)}.
    \]
    Each BA factor is generally quasiperiodic in $\xi$; its product with the
    opposite-shift factor gives the elliptic modal power. The original time
    dependence is the composition of Lambert W, the inverse Weierstrass
    function, and these sigma ratios. No inversion of $R_J$ is needed.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## 6. Rational clock and the quadratic three-wave system

    On the chosen component the clock is explicitly rational in the modes:
    \[
    \frac{d\xi}{dz}=-\frac{\kappa F}{Y}
       =-\frac{u_1v_1}{(1+u_2v_2)(u_1u_2u_3+v_1v_2v_3)}.
    \]
    Dividing the mode equations by this factor gives
    \[
    \frac{du_1}{d\xi}=v_2v_3,\quad
    \frac{du_2}{d\xi}=v_1v_3,\quad
    \frac{du_3}{d\xi}=v_1v_2,
    \]
    \[
    \frac{dv_1}{d\xi}=u_2u_3,\quad
    \frac{dv_2}{d\xi}=u_1u_3,\quad
    \frac{dv_3}{d\xi}=u_1u_2.
    \]
    The canonical Hamiltonian is $\mathcal K=V-U$, on the level
    $\mathcal K=-1/\kappa$. The BA solutions solve these quadratic equations
    directly, and $u_jv_j=\gamma_j+\wp(\xi)$.

    The points $(\wp(a_j),\wp'(a_j))=(-\gamma_j,1/\kappa)$ lie on the same
    horizontal line of the Weierstrass cubic. Its three intersections sum to
    the identity in the elliptic-curve group law, hence
    \[
    a_1+a_2+a_3\equiv0\pmod{2\omega_1\mathbb Z+2\omega_3\mathbb Z}.
    \]
    Changing lattice representatives preserves the normalised BA formulas.
    These points are not half-periods, since $\wp'(a_j)=1/\kappa\ne0$.
    The proportional-mode Euler/Jacobi reduction has $v_j=c_ju_j$ with
    $\prod_j c_j=1$, giving $U=V$ and $\mathcal K=0$.
    """)
    return


@app.cell
def _():
    symbolic_report = elliptic_mode_symbolic()["residuals"]
    precision_report = elliptic_sigma_checks()
    time_report = elliptic_time_checks()
    original_result = elliptic_mode_validation()
    elliptic_result = elliptic_time_validation()
    mo.md(r"""
    ## 7. Verification and plots

    The plots use $\kappa=1$, $\gamma=(-1,0,1)$, $\rho_0=-3$.
    Set $u_j(0)=\alpha_j\sqrt{\gamma_j-\rho_0}$,
    $v_j(0)=\alpha_j^{-1}\sqrt{\gamma_j-\rho_0}$ with
    $\alpha_1=1.1$, $\alpha_2=0.8$ and
    \[
    \alpha_3=\frac{\sqrt{97}+1}{2\sqrt{24}\,\alpha_1\alpha_2}.
    \]
    Lines evaluate the Legendre formulas in original time and the sigma/BA
    formulas in elliptic time. Markers integrate the full original Hamilton
    equations and the quadratic three-wave equations independently, with
    DOP853, relative tolerance $2\times10^{-12}$ and absolute tolerance
    $2\times10^{-14}$. Maximum steps are $0.15$ in $z$ and $0.01$ in $\xi$.

    Symbolic checks verify the Hamiltonian derivatives and the selected-level
    reparameterisation. At 60-digit precision, two parameter choices compare
    Carlson, Legendre and sigma formulas; differentiate all six BA modes
    against the full Hamiltonian and the quadratic equations; and check the
    elliptic sheet, power constraints, lattice sum and representative invariance.
    These checks concern regular local branches, not global continuation.
    """)
    return symbolic_report, precision_report, time_report, original_result, elliptic_result


@app.cell
def _(symbolic_report):
    mo.ui.table([dict(identity=key,residual=str(value)) for key,value in symbolic_report.items()],selection=None)
    return


@app.cell
def _(precision_report):
    mo.ui.table([dict(check=key,maximum_error=value) for key,value in precision_report.items()],selection=None)
    return


@app.cell
def _(time_report):
    mo.ui.table([dict(check=key,maximum_error=value) for key,value in time_report["errors"].items()],selection=None)
    return


@app.cell
def _(time_report):
    mo.ui.table(time_report["lattice"],selection=None)
    return


@app.cell
def _(original_result, elliptic_result):
    mo.ui.table([dict(clock=clock,check=key,value=value)
                 for clock,result in (("z",original_result),("xi",elliptic_result))
                 for key,value in result["report"].items() if key!="final_s"],selection=None)
    return


@app.cell
def _(original_result, elliptic_result):
    three_wave_figure(original_result, elliptic_result)
    return


if __name__ == "__main__":
    app.run()
