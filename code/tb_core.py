"""Planar three-body problem with pair potential V_ij = -m_i m_j / r^n  (0 < n < 2; Newton n = 1).

Coordinates: Jacobi vectors for the current closest pair (j,k) and the third body i,
    r = x_j - x_k,   rho = x_i - CM_jk      (total CM at rest at the origin),
re-chosen whenever another pair becomes clearly closer. The close pair's separation is then a primary variable,
so near-collisions keep full relative precision.
Integrator: Dormand-Prince 5(4), adaptive, on a time-transformed system
    dt/ds = U^{-(n+2)/(2n)},   U = sum m_a m_b / r_ab^n,
so the step tracks the local dynamical time r^{(n+2)/2} through close encounters.

Escape: outer body i with |rho| > R_esc, moving outward, (j,k) bound, outer two-body (monopole) energy > 0,
|r| < |rho|/4.  Lifetime tau = last time the escaper was within R_close of the CM of the other two.
Units: masses as given, positions rescaled so the cold (zero-velocity) start has E = -1.
"""
import numpy as np
from numba import njit

C2, C3, C4, C5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
A21 = 1 / 5
A31, A32 = 3 / 40, 9 / 40
A41, A42, A43 = 44 / 45, -56 / 15, 32 / 9
A51, A52, A53, A54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
A61, A62, A63, A64, A65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
B1, B3, B4, B5, B6 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
E1, E3, E4, E5, E6, E7 = (71 / 57600, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


@njit(cache=True)
def rhs(y, mi, mj, mk, n, out):
    """y = [rx, ry, px, py, ux, uy, wx, wy, t]  (r, rho, rdot, rhodot, t); derivative wrt s."""
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    rx, ry, px, py = y[0], y[1], y[2], y[3]
    ijx = px - cj * rx; ijy = py - cj * ry
    ikx = px + ck * rx; iky = py + ck * ry
    r2 = rx * rx + ry * ry; a2 = ijx * ijx + ijy * ijy; b2 = ikx * ikx + iky * iky
    r = np.sqrt(r2); a = np.sqrt(a2); b = np.sqrt(b2)
    rn = r ** n; an = a ** n; bn = b ** n
    U = mj * mk / rn + mi * mj / an + mi * mk / bn
    fjk = n / (rn * r2); fij = n / (an * a2); fik = n / (bn * b2)
    rax = -Mjk * fjk * rx + mi * (fij * ijx - fik * ikx)
    ray = -Mjk * fjk * ry + mi * (fij * ijy - fik * iky)
    q = M / Mjk
    pax = -q * (mj * fij * ijx + mk * fik * ikx)
    pay = -q * (mj * fij * ijy + mk * fik * iky)
    g = U ** (-(n + 2.0) / (2.0 * n))
    out[0] = g * y[4]; out[1] = g * y[5]; out[2] = g * y[6]; out[3] = g * y[7]
    out[4] = g * rax; out[5] = g * ray; out[6] = g * pax; out[7] = g * pay
    out[8] = g


@njit(cache=True)
def energy(y, mi, mj, mk, n):
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    mur = mj * mk / Mjk
    mup = mi * Mjk / M
    T = 0.5 * mur * (y[4] ** 2 + y[5] ** 2) + 0.5 * mup * (y[6] ** 2 + y[7] ** 2)
    r = np.sqrt(y[0] ** 2 + y[1] ** 2)
    a = np.sqrt((y[2] - cj * y[0]) ** 2 + (y[3] - cj * y[1]) ** 2)
    b = np.sqrt((y[2] + ck * y[0]) ** 2 + (y[3] + ck * y[1]) ** 2)
    return T - (mj * mk / r ** n + mi * mj / a ** n + mi * mk / b ** n)


@njit(cache=True)
def to_cartesian(y, lab, m, X, V):
    i, j, k = lab[0], lab[1], lab[2]
    mi, mj, mk = m[i], m[j], m[k]
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    for d in range(2):
        Cx = -(mi / M) * y[2 + d]
        Cv = -(mi / M) * y[6 + d]
        X[i, d] = (Mjk / M) * y[2 + d]
        V[i, d] = (Mjk / M) * y[6 + d]
        X[j, d] = Cx + cj * y[d]
        V[j, d] = Cv + cj * y[4 + d]
        X[k, d] = Cx - ck * y[d]
        V[k, d] = Cv - ck * y[4 + d]


@njit(cache=True)
def from_cartesian(X, V, lab, m, y):
    i, j, k = lab[0], lab[1], lab[2]
    Mjk = m[j] + m[k]
    for d in range(2):
        y[d] = X[j, d] - X[k, d]
        y[4 + d] = V[j, d] - V[k, d]
        y[2 + d] = X[i, d] - (m[j] * X[j, d] + m[k] * X[k, d]) / Mjk
        y[6 + d] = V[i, d] - (m[j] * V[j, d] + m[k] * V[k, d]) / Mjk


@njit(cache=True)
def peri_bin(Ep, Lp, mur, k, n):
    """bin of a pair pericentre by l = |L|/L_max(E): 0:[0,.01) 1:[.01,.03) 2:[.03,.1) 3:[.1,.3) 4:[.3,1] 5:unbound."""
    if Ep >= 0:
        return 5
    rc = (abs(Ep) / (k * (1.0 - 0.5 * n))) ** (-1.0 / n)
    l = abs(Lp) / np.sqrt(mur * n * k * rc ** (2.0 - n))
    if l < 0.01:
        return 0
    if l < 0.03:
        return 1
    if l < 0.1:
        return 2
    if l < 0.3:
        return 3
    return 4


@njit(cache=True)
def blocknorm(e, y, yn, o, floor):
    num = np.sqrt(e[o] ** 2 + e[o + 1] ** 2)
    s = max(np.sqrt(y[o] ** 2 + y[o + 1] ** 2), np.sqrt(yn[o] ** 2 + yn[o + 1] ** 2)) + floor
    return num / s


@njit(cache=True)
def integrate(X0, V0, m, n, t_max, R_esc, R_close, rtol, max_steps, vfloor):
    """X0: (3,2) cold-start positions in CM frame (zero velocity).
    returns status(0 escaped, 1 t_max, 2 max_steps, 3 step underflow), escaper, t_end, tau, E_out, E_bin,
    rel. energy error, steps, pair angular momentum L_b, number of relabels."""
    X = X0.copy()
    V = V0.copy()
    lab = np.zeros(3, dtype=np.int64)
    # initial labels: closest pair
    d01 = np.hypot(X[0, 0] - X[1, 0], X[0, 1] - X[1, 1])
    d12 = np.hypot(X[1, 0] - X[2, 0], X[1, 1] - X[2, 1])
    d02 = np.hypot(X[0, 0] - X[2, 0], X[0, 1] - X[2, 1])
    if d01 <= d12 and d01 <= d02:
        lab[0], lab[1], lab[2] = 2, 0, 1
    elif d12 <= d02:
        lab[0], lab[1], lab[2] = 0, 1, 2
    else:
        lab[0], lab[1], lab[2] = 1, 0, 2
    y = np.zeros(9)
    from_cartesian(X, V, lab, m, y)
    E0 = energy(y, m[lab[0]], m[lab[1]], m[lab[2]], n)
    k1 = np.zeros(9); k2 = np.zeros(9); k3 = np.zeros(9); k4 = np.zeros(9)
    k5 = np.zeros(9); k6 = np.zeros(9); k7 = np.zeros(9)
    yt = np.zeros(9); yn = np.zeros(9); e = np.zeros(9)
    tlast = np.zeros(3)
    h = 1e-3
    mi, mj, mk = m[lab[0]], m[lab[1]], m[lab[2]]
    rhs(y, mi, mj, mk, n, k1)
    steps = 0
    relabels = 0
    status = 1
    esc = -1
    Eout = 0.0
    Eb = 0.0
    Lb = 0.0
    Imin = 1e300
    tImin = 0.0
    hist = np.zeros(6, dtype=np.int64)
    r2a = -1.0
    r2b = -1.0
    Epp = 0.0
    Lpp = 0.0
    while y[8] < t_max:
        if steps >= max_steps:
            status = 2
            break
        if h < 1e-16:
            status = 3
            break
        for q in range(9):
            yt[q] = y[q] + h * A21 * k1[q]
        rhs(yt, mi, mj, mk, n, k2)
        for q in range(9):
            yt[q] = y[q] + h * (A31 * k1[q] + A32 * k2[q])
        rhs(yt, mi, mj, mk, n, k3)
        for q in range(9):
            yt[q] = y[q] + h * (A41 * k1[q] + A42 * k2[q] + A43 * k3[q])
        rhs(yt, mi, mj, mk, n, k4)
        for q in range(9):
            yt[q] = y[q] + h * (A51 * k1[q] + A52 * k2[q] + A53 * k3[q] + A54 * k4[q])
        rhs(yt, mi, mj, mk, n, k5)
        for q in range(9):
            yt[q] = y[q] + h * (A61 * k1[q] + A62 * k2[q] + A63 * k3[q] + A64 * k4[q] + A65 * k5[q])
        rhs(yt, mi, mj, mk, n, k6)
        for q in range(9):
            yn[q] = y[q] + h * (B1 * k1[q] + B3 * k3[q] + B4 * k4[q] + B5 * k5[q] + B6 * k6[q])
        rhs(yn, mi, mj, mk, n, k7)
        for q in range(9):
            e[q] = h * (E1 * k1[q] + E3 * k3[q] + E4 * k4[q] + E5 * k5[q] + E6 * k6[q] + E7 * k7[q])
        err = max(blocknorm(e, y, yn, 0, 0.0), blocknorm(e, y, yn, 2, 0.0),
                  blocknorm(e, y, yn, 4, vfloor), blocknorm(e, y, yn, 6, vfloor)) / rtol
        if err <= 1.0:
            steps += 1
            for q in range(9):
                y[q] = yn[q]
                k1[q] = k7[q]
            Mjk = mj + mk
            cj = mk / Mjk
            ck = mj / Mjk
            r = np.hypot(y[0], y[1])
            rho = np.hypot(y[2], y[3])
            a = np.hypot(y[2] - cj * y[0], y[3] - cj * y[1])   # |x_i - x_j|
            b = np.hypot(y[2] + ck * y[0], y[3] + ck * y[1])   # |x_i - x_k|
            # last close passages: distance of each body to the CM of the other two
            if rho < R_close:
                tlast[lab[0]] = y[8]
            # body j to CM(i,k), body k to CM(i,j)  (cheap from cartesian)
            to_cartesian(y, lab, m, X, V)
            Inow = 0.0
            for p in range(3):
                Inow += m[p] * (X[p, 0] ** 2 + X[p, 1] ** 2)
            if Inow < Imin:
                Imin = Inow
                tImin = y[8]
            mur_ = mj * mk / Mjk
            r2n = y[0] ** 2 + y[1] ** 2
            Epn = 0.5 * mur_ * (y[4] ** 2 + y[5] ** 2) - mj * mk / r2n ** (0.5 * n)
            Lpn = mur_ * (y[0] * y[5] - y[1] * y[4])
            if r2b > 0 and r2a < r2b and r2a <= r2n:
                hist[peri_bin(Epp, Lpp, mur_, mj * mk, n)] += 1
            r2b = r2a
            r2a = r2n
            Epp = Epn
            Lpp = Lpn
            for p in range(3):
                q1 = (p + 1) % 3
                q2 = (p + 2) % 3
                cmx = (m[q1] * X[q1, 0] + m[q2] * X[q2, 0]) / (m[q1] + m[q2])
                cmy = (m[q1] * X[q1, 1] + m[q2] * X[q2, 1]) / (m[q1] + m[q2])
                if (X[p, 0] - cmx) ** 2 + (X[p, 1] - cmy) ** 2 < R_close * R_close:
                    tlast[p] = y[8]
            # relabel if another pair is clearly closer
            if a < 0.8 * r or b < 0.8 * r:
                i0, j0, k0 = lab[0], lab[1], lab[2]
                if a <= b:      # new pair (i, j), outer k
                    lab[0], lab[1], lab[2] = k0, i0, j0
                else:           # new pair (i, k), outer j
                    lab[0], lab[1], lab[2] = j0, i0, k0
                t_keep = y[8]
                from_cartesian(X, V, lab, m, y)
                y[8] = t_keep
                mi, mj, mk = m[lab[0]], m[lab[1]], m[lab[2]]
                rhs(y, mi, mj, mk, n, k1)
                relabels += 1
                r2a = -1.0
                r2b = -1.0
                continue
            # escape test for the outer body
            if rho > R_esc and 4.0 * r < rho and (y[2] * y[6] + y[3] * y[7]) > 0:
                M = mi + Mjk
                mup = mi * Mjk / M
                Eo = 0.5 * mup * (y[6] ** 2 + y[7] ** 2) - mi * Mjk / rho ** n
                mur = mj * mk / Mjk
                Ebb = 0.5 * mur * (y[4] ** 2 + y[5] ** 2) - mj * mk / r ** n
                if Eo > 0 and Ebb < 0:
                    status = 0
                    esc = lab[0]
                    Eout = Eo
                    Eb = Ebb
                    Lb = mur * (y[0] * y[5] - y[1] * y[4])
                    break
            fac = 0.9 * err ** (-0.2) if err > 1e-10 else 5.0
            h *= min(5.0, fac)
        else:
            h *= max(0.1, 0.9 * err ** (-0.25))
    E1_ = energy(y, mi, mj, mk, n)
    dE = abs((E1_ - E0) / E0)
    tau = tlast[esc] if esc >= 0 else y[8]
    return status, esc, y[8], tau, Eout, Eb, dE, steps, Lb, relabels, Imin, tImin, hist


def cold_start(xc, yc, m, n, q=0.0):
    """Agekyan-Anosova start: A=(-1/2,0), B=(1/2,0), C=(xc,yc); CM frame; rigid counter-clockwise rotation with
    kinetic/|potential| = q (q = 0: cold start, zero velocity); rescaled to E = -1  (x -> lam x, v -> lam^(-n/2) v).
    Returns X, V, lam (q = 0 callers may ignore V)."""
    p = np.array([[-0.5, 0.0], [0.5, 0.0], [xc, yc]], dtype=float)
    M = m.sum()
    p -= (m[:, None] * p).sum(0) / M
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            U += m[i] * m[j] / np.linalg.norm(p[i] - p[j]) ** n
    I = (m * (p ** 2).sum(1)).sum()
    Om = np.sqrt(2 * q * U / I)
    v = Om * np.stack([-p[:, 1], p[:, 0]], 1)
    lam = ((1 - q) * U) ** (1.0 / n)
    return p * lam, v * lam ** (-n / 2.0), lam


def aa_sample(rng, N):
    """uniform points in the Agekyan-Anosova region: x>=0, y>=0, (x+1/2)^2 + y^2 <= 1."""
    out = []
    while len(out) < N:
        x = rng.uniform(0, 0.5, 4 * N)
        y = rng.uniform(0, np.sqrt(3) / 2, 4 * N)
        ok = (x + 0.5) ** 2 + y ** 2 <= 1
        out.extend(zip(x[ok], y[ok]))
    return np.array(out[:N])


def scales(n):
    """size R and crossing time t_cr for equal unit masses at E = -1 (three pairs at distance R: 3/R^n = 1)."""
    R = 3.0 ** (1.0 / n)
    return R, R ** ((n + 2) / 2.0)


def pack(out, tc):
    st, esc, tend, tau, Eout, Eb, dE, steps, Lb, nrel, Imin, tImin, hist = out
    return dict(st=int(st), esc=int(esc), tend=tend / tc, tau=tau / tc, Eout=Eout, Eb=Eb, dE=dE, steps=int(steps),
                Lb=Lb, nrel=int(nrel), Imin=Imin, tImin=tImin / tc, peri=[int(v) for v in hist])


def run_one_ic(X0, V0, m, n, t_max_cr=1000.0, rtol=1e-10, R_fac=(20.0, 3.0), max_steps=20_000_000):
    m = np.asarray(m, dtype=float)
    R, tc = scales(n)
    return pack(integrate(X0, V0, m, n, t_max_cr * tc, R_fac[0] * R, R_fac[1] * R, rtol, max_steps, 1e-3), tc)


def run_one(xc, yc, m, n, t_max_cr=1000.0, rtol=1e-10, R_fac=(20.0, 3.0), max_steps=20_000_000, pert=0.0, q=0.0):
    m = np.asarray(m, dtype=float)
    X0, V0, lam = cold_start(xc + pert, yc, m, n, q)
    return run_one_ic(X0, V0, m, n, t_max_cr, rtol, R_fac, max_steps)


def Lmax_pair(E, mu, k, n):
    """largest angular momentum of a pair (reduced mass mu, coupling k) at energy E < 0 (circular orbit)."""
    rc = (abs(E) / (k * (1.0 - 0.5 * n))) ** (-1.0 / n)
    return np.sqrt(mu * n * k * rc ** (2.0 - n))


def _energy_L(X, V, m, n):
    K = 0.5 * (m * (V ** 2).sum(1)).sum()
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            U += m[i] * m[j] / np.linalg.norm(X[i] - X[j]) ** n
    L = (m * (X[:, 0] * V[:, 1] - X[:, 1] * V[:, 0])).sum()
    return K - U, L


def _to_cm_scaled(X, V, m, n):
    M = m.sum()
    X = X - (m[:, None] * X).sum(0) / M
    V = V - (m[:, None] * V).sum(0) / M
    E, L = _energy_L(X, V, m, n)
    lam = (-E) ** (1.0 / n)           # E -> -1
    return X * lam, V * lam ** (-n / 2.0)


def rotating_matched(xc, yc, m, n, target):
    """Agekyan-Anosova triangle with rigid rotation chosen so that L / L0 = target exactly, then E = -1.
    L0 = L_max of the (m0, m1) pair at the total energy (the ratio is scale invariant)."""
    m = np.asarray(m, dtype=float)
    X, _, _ = cold_start(xc, yc, m, n, 0.0)
    I = (m * (X ** 2).sum(1)).sum()
    mu01, k01 = m[0] * m[1] / (m[0] + m[1]), m[0] * m[1]
    U = -_energy_L(X, np.zeros_like(X), m, n)[0]

    def ratio(Om):
        E = 0.5 * I * Om ** 2 - U
        return I * Om / Lmax_pair(E, mu01, k01, n)
    # L/L0 rises from 0, peaks, and falls back to 0 as E -> 0: bisect on the rising branch
    grid = np.linspace(1e-9, 1 - 1e-9, 2001) * np.sqrt(2 * U / I)
    vals = np.array([ratio(g) for g in grid])
    ipk = int(np.argmax(vals))
    if vals[ipk] < target:
        return None
    lo, hi = 0.0, grid[ipk]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
    Om = 0.5 * (lo + hi)
    V = Om * np.stack([-X[:, 1], X[:, 0]], 1)
    return _to_cm_scaled(X, V, m, n)


def scatter_matched(seed, m, n, target, dfac=10.0):
    """paper-style start: bodies 0,1 form a binary at separation 1 with the circular-orbit speed, the single (body 2)
    at rest at distance dfac from the binary CM in a random direction; the binary's tangential speed is chosen so that
    L / L0 = target exactly (radial speed takes the rest of the fixed binary energy); then E = -1."""
    m = np.asarray(m, dtype=float)
    rng = np.random.default_rng(seed)
    mu, k = m[0] * m[1] / (m[0] + m[1]), m[0] * m[1]
    vc = np.sqrt(n * k / mu)                     # circular relative speed at separation 1
    th, ph = rng.uniform(0, 2 * np.pi, 2)
    r_rel = np.array([np.cos(th), np.sin(th)])
    Mb = m[0] + m[1]
    X = np.zeros((3, 2))
    X[0] = m[1] / Mb * r_rel
    X[1] = -m[0] / Mb * r_rel
    X[2] = dfac * np.array([np.cos(ph), np.sin(ph)])
    E_raw, _ = _energy_L(X, np.zeros((3, 2)), m, n)
    E_raw += 0.5 * mu * vc ** 2                  # binary kinetic energy is fixed by the speed vc
    Lb = target * Lmax_pair(E_raw, mu, k, n)
    vt = Lb / mu
    if vt > vc:
        return None
    vr = np.sqrt(vc ** 2 - vt ** 2) * (1 if rng.uniform() < 0.5 else -1)
    t_hat = np.array([-r_rel[1], r_rel[0]])
    u = vr * r_rel + vt * t_hat                  # velocity of body 0 relative to body 1
    V = np.zeros((3, 2))
    V[0] = m[1] / Mb * u
    V[1] = -m[0] / Mb * u
    return _to_cm_scaled(X, V, m, n)
