"""Regularized planar three-body integrator for V_ij = -m_i m_j / r^n with n = 2 - 2/p, p integer >= 2.

Close pair (j,k):  r = x_j - x_k = w^p  (complex power; generalized Levi-Civita), outer Jacobi vector rho.
Poincare time transform dt = |r|^n dtau on the energy shell H = E0 gives the regular Hamiltonian
  Gamma = |P_w|^2 / (2 mu_r p^2) + |w|^{pn} (|P_rho|^2/(2 mu_rho) - E0 - U_t(r, rho)) - m_j m_k,
U_t = m_i m_j/|rho - cj r|^n + m_i m_k/|rho + ck r|^n.  (pn = 2p - 2, an even integer: |w|^{pn} is a polynomial.)
Collisions are smoothly continuable exactly for these n (McGehee 1981), which is why p must be an integer.
Gradient rule for r = f(w) holomorphic: grad_w F = conj(f'(w)) * grad_r F (complex notation).
Same escape / lifetime definitions and outputs as tb_core.integrate.
"""
import numpy as np
from numba import njit
from tb_core import (A21, A31, A32, A41, A42, A43, A51, A52, A53, A54, A61, A62, A63, A64, A65,
                     B1, B3, B4, B5, B6, E1, E3, E4, E5, E6, E7, cold_start, scales, aa_sample,
                     peri_bin, pack)


@njit(cache=True)
def cpow(x, y, p):
    """(x + i y)^p for integer p >= 0."""
    rx, ry = 1.0, 0.0
    for _ in range(p):
        rx, ry = rx * x - ry * y, rx * y + ry * x
    return rx, ry


@njit(cache=True)
def rhs_reg(y, mi, mj, mk, n, p, E0, out):
    """y = [wx, wy, Pwx, Pwy, rhox, rhoy, Prx, Pry, t]; derivative wrt tau."""
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    mur = mj * mk / Mjk
    mup = mi * Mjk / M
    wx, wy = y[0], y[1]
    fx, fy = cpow(wx, wy, p - 1)
    rx = fx * wx - fy * wy
    ry = fx * wy + fy * wx
    fx *= p
    fy *= p                               # f'(w) = p w^{p-1}
    w2 = wx * wx + wy * wy
    pn2 = p - 1                           # pn/2
    g = w2 ** pn2                         # |w|^{pn} = |r|^n
    ax = y[4] - cj * rx
    ay = y[5] - cj * ry
    bx = y[4] + ck * rx
    by = y[5] + ck * ry
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    an = a2 ** (0.5 * n)
    bn = b2 ** (0.5 * n)
    Ut = mi * mj / an + mi * mk / bn
    fa = n * mi * mj / (an * a2)
    fb = n * mi * mk / (bn * b2)
    grx = cj * fa * ax - ck * fb * bx      # grad_r Ut
    gry = cj * fa * ay - ck * fb * by
    gpx = -(fa * ax + fb * bx)             # grad_rho Ut
    gpy = -(fa * ay + fb * by)
    gwx = fx * grx + fy * gry              # conj(f') * grad_r Ut
    gwy = fx * gry - fy * grx
    Kp = (y[6] ** 2 + y[7] ** 2) / (2 * mup)
    F = Kp - E0 - Ut
    dg = (2.0 * pn2) * (w2 ** (pn2 - 1))   # grad_w |w|^{pn} = dg * w
    out[0] = y[2] / (mur * p * p)
    out[1] = y[3] / (mur * p * p)
    out[2] = -dg * wx * F + g * gwx
    out[3] = -dg * wy * F + g * gwy
    out[4] = g * y[6] / mup
    out[5] = g * y[7] / mup
    out[6] = g * gpx
    out[7] = g * gpy
    out[8] = g


@njit(cache=True)
def phys(y, p, Z):
    """Z = [rx, ry, rhox, rhoy, P_r x, P_r y, P_rho x, P_rho y] (physical Jacobi variables, momenta)."""
    fx, fy = cpow(y[0], y[1], p - 1)
    Z[0] = fx * y[0] - fy * y[1]
    Z[1] = fx * y[1] + fy * y[0]
    fx *= p
    fy *= p
    d = fx * fx + fy * fy
    Z[2] = y[4]
    Z[3] = y[5]
    Z[4] = (y[2] * fx - y[3] * fy) / d     # P_r = P_w / conj(f')
    Z[5] = (y[2] * fy + y[3] * fx) / d
    Z[6] = y[6]
    Z[7] = y[7]


@njit(cache=True)
def energy_phys(Z, mi, mj, mk, n):
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    mur = mj * mk / Mjk
    mup = mi * Mjk / M
    T = (Z[4] ** 2 + Z[5] ** 2) / (2 * mur) + (Z[6] ** 2 + Z[7] ** 2) / (2 * mup)
    r = np.hypot(Z[0], Z[1])
    a = np.hypot(Z[2] - cj * Z[0], Z[3] - cj * Z[1])
    b = np.hypot(Z[2] + ck * Z[0], Z[3] + ck * Z[1])
    return T - (mj * mk / r ** n + mi * mj / a ** n + mi * mk / b ** n)


@njit(cache=True)
def set_from_cart(X, V, lab, m, p, y):
    i, j, k = lab[0], lab[1], lab[2]
    mj, mk, mi = m[j], m[k], m[i]
    Mjk = mj + mk
    M = mi + Mjk
    mur = mj * mk / Mjk
    mup = mi * Mjk / M
    rx = X[j, 0] - X[k, 0]
    ry = X[j, 1] - X[k, 1]
    ux = V[j, 0] - V[k, 0]
    uy = V[j, 1] - V[k, 1]
    rr = np.hypot(rx, ry)
    th = np.arctan2(ry, rx)
    wm = rr ** (1.0 / p)
    wx = wm * np.cos(th / p)
    wy = wm * np.sin(th / p)
    fx, fy = cpow(wx, wy, p - 1)
    fx *= p
    fy *= p
    Prx = mur * ux
    Pry = mur * uy
    y[0] = wx
    y[1] = wy
    y[2] = fx * Prx + fy * Pry             # P_w = conj(f') P_r
    y[3] = fx * Pry - fy * Prx
    y[4] = X[i, 0] - (mj * X[j, 0] + mk * X[k, 0]) / Mjk
    y[5] = X[i, 1] - (mj * X[j, 1] + mk * X[k, 1]) / Mjk
    y[6] = mup * (V[i, 0] - (mj * V[j, 0] + mk * V[k, 0]) / Mjk)
    y[7] = mup * (V[i, 1] - (mj * V[j, 1] + mk * V[k, 1]) / Mjk)


@njit(cache=True)
def to_cart(Z, lab, m, X, V):
    i, j, k = lab[0], lab[1], lab[2]
    mi, mj, mk = m[i], m[j], m[k]
    Mjk = mj + mk
    M = mi + Mjk
    cj = mk / Mjk
    ck = mj / Mjk
    mur = mj * mk / Mjk
    mup = mi * Mjk / M
    for d in range(2):
        rd = Z[d]
        pd = Z[2 + d]
        ud = Z[4 + d] / mur
        vd = Z[6 + d] / mup
        X[i, d] = (Mjk / M) * pd
        V[i, d] = (Mjk / M) * vd
        X[j, d] = -(mi / M) * pd + cj * rd
        V[j, d] = -(mi / M) * vd + cj * ud
        X[k, d] = -(mi / M) * pd - ck * rd
        V[k, d] = -(mi / M) * vd - ck * ud


@njit(cache=True)
def bn_(e, y, yn, dy, h, o):
    num = np.sqrt(e[o] ** 2 + e[o + 1] ** 2)
    s = max(np.sqrt(y[o] ** 2 + y[o + 1] ** 2), np.sqrt(yn[o] ** 2 + yn[o + 1] ** 2)) \
        + abs(h) * np.sqrt(dy[o] ** 2 + dy[o + 1] ** 2) + 1e-300
    return num / s


@njit(cache=True)
def integrate_reg(X0, V0, m, n, p, t_max, R_esc, R_close, rtol, max_steps):
    X = X0.copy()
    V = V0.copy()
    lab = np.zeros(3, dtype=np.int64)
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
    set_from_cart(X, V, lab, m, p, y)
    Z = np.zeros(8)
    mi, mj, mk = m[lab[0]], m[lab[1]], m[lab[2]]
    phys(y, p, Z)
    E0 = energy_phys(Z, mi, mj, mk, n)
    k1 = np.zeros(9); k2 = np.zeros(9); k3 = np.zeros(9); k4 = np.zeros(9)
    k5 = np.zeros(9); k6 = np.zeros(9); k7 = np.zeros(9)
    yt = np.zeros(9); yn = np.zeros(9); e = np.zeros(9)
    tlast = np.zeros(3)
    h = 1e-3
    rhs_reg(y, mi, mj, mk, n, p, E0, k1)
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
        rhs_reg(yt, mi, mj, mk, n, p, E0, k2)
        for q in range(9):
            yt[q] = y[q] + h * (A31 * k1[q] + A32 * k2[q])
        rhs_reg(yt, mi, mj, mk, n, p, E0, k3)
        for q in range(9):
            yt[q] = y[q] + h * (A41 * k1[q] + A42 * k2[q] + A43 * k3[q])
        rhs_reg(yt, mi, mj, mk, n, p, E0, k4)
        for q in range(9):
            yt[q] = y[q] + h * (A51 * k1[q] + A52 * k2[q] + A53 * k3[q] + A54 * k4[q])
        rhs_reg(yt, mi, mj, mk, n, p, E0, k5)
        for q in range(9):
            yt[q] = y[q] + h * (A61 * k1[q] + A62 * k2[q] + A63 * k3[q] + A64 * k4[q] + A65 * k5[q])
        rhs_reg(yt, mi, mj, mk, n, p, E0, k6)
        for q in range(9):
            yn[q] = y[q] + h * (B1 * k1[q] + B3 * k3[q] + B4 * k4[q] + B5 * k5[q] + B6 * k6[q])
        rhs_reg(yn, mi, mj, mk, n, p, E0, k7)
        for q in range(9):
            e[q] = h * (E1 * k1[q] + E3 * k3[q] + E4 * k4[q] + E5 * k5[q] + E6 * k6[q] + E7 * k7[q])
        err = max(max(bn_(e, y, yn, k1, h, 0), bn_(e, y, yn, k1, h, 2)),
                  max(bn_(e, y, yn, k1, h, 4), bn_(e, y, yn, k1, h, 6))) / rtol
        if err <= 1.0:
            steps += 1
            for q in range(9):
                y[q] = yn[q]
                k1[q] = k7[q]
            phys(y, p, Z)
            Mjk = mj + mk
            cj = mk / Mjk
            ck = mj / Mjk
            r = np.hypot(Z[0], Z[1])
            rho = np.hypot(Z[2], Z[3])
            a = np.hypot(Z[2] - cj * Z[0], Z[3] - cj * Z[1])
            b = np.hypot(Z[2] + ck * Z[0], Z[3] + ck * Z[1])
            to_cart(Z, lab, m, X, V)
            mur_ = mj * mk / Mjk
            Inow = mur_ * r * r + (mi * Mjk / (mi + Mjk)) * rho * rho
            if Inow < Imin:
                Imin = Inow
                tImin = y[8]
            r2n = r * r
            Epn = (Z[4] ** 2 + Z[5] ** 2) / (2 * mur_) - mj * mk / r ** n
            Lpn = Z[0] * Z[5] - Z[1] * Z[4]
            if r2b > 0 and r2a < r2b and r2a <= r2n:
                hist[peri_bin(Epp, Lpp, mur_, mj * mk, n)] += 1
            r2b = r2a
            r2a = r2n
            Epp = Epn
            Lpp = Lpn
            for pp in range(3):
                q1 = (pp + 1) % 3
                q2 = (pp + 2) % 3
                cmx = (m[q1] * X[q1, 0] + m[q2] * X[q2, 0]) / (m[q1] + m[q2])
                cmy = (m[q1] * X[q1, 1] + m[q2] * X[q2, 1]) / (m[q1] + m[q2])
                if (X[pp, 0] - cmx) ** 2 + (X[pp, 1] - cmy) ** 2 < R_close * R_close:
                    tlast[pp] = y[8]
            if a < 0.8 * r or b < 0.8 * r:
                i0, j0, k0 = lab[0], lab[1], lab[2]
                if a <= b:
                    lab[0], lab[1], lab[2] = k0, i0, j0
                else:
                    lab[0], lab[1], lab[2] = j0, i0, k0
                t_keep = y[8]
                set_from_cart(X, V, lab, m, p, y)
                y[8] = t_keep
                mi, mj, mk = m[lab[0]], m[lab[1]], m[lab[2]]
                rhs_reg(y, mi, mj, mk, n, p, E0, k1)
                relabels += 1
                r2a = -1.0
                r2b = -1.0
                continue
            if rho > R_esc and 4.0 * r < rho and (Z[2] * Z[6] + Z[3] * Z[7]) > 0:
                M = mi + Mjk
                mup = mi * Mjk / M
                mur = mj * mk / Mjk
                Eo = (Z[6] ** 2 + Z[7] ** 2) / (2 * mup) - mi * Mjk / rho ** n
                Ebb = (Z[4] ** 2 + Z[5] ** 2) / (2 * mur) - mj * mk / r ** n
                if Eo > 0 and Ebb < 0:
                    status = 0
                    esc = lab[0]
                    Eout = Eo
                    Eb = Ebb
                    Lb = Z[0] * Z[5] - Z[1] * Z[4]
                    break
            fac = 0.9 * err ** (-0.2) if err > 1e-10 else 5.0
            h *= min(5.0, fac)
        else:
            h *= max(0.1, 0.9 * err ** (-0.25))
    phys(y, p, Z)
    dE = abs((energy_phys(Z, mi, mj, mk, n) - E0) / E0)
    tau = tlast[esc] if esc >= 0 else y[8]
    return status, esc, y[8], tau, Eout, Eb, dE, steps, Lb, relabels, Imin, tImin, hist


def run_reg_ic(X0, V0, m, p, t_max_cr=1000.0, rtol=1e-10, R_fac=(20.0, 3.0), max_steps=20_000_000):
    n = 2.0 - 2.0 / p
    m = np.asarray(m, dtype=float)
    R, tc = scales(n)
    return pack(integrate_reg(X0, V0, m, n, p, t_max_cr * tc, R_fac[0] * R, R_fac[1] * R, rtol, max_steps), tc)


def run_reg(xc, yc, m, p, t_max_cr=1000.0, rtol=1e-10, R_fac=(20.0, 3.0), max_steps=20_000_000, pert=0.0, q=0.0):
    n = 2.0 - 2.0 / p
    m = np.asarray(m, dtype=float)
    X0, V0, lam = cold_start(xc + pert, yc, m, n, q)
    return run_reg_ic(X0, V0, m, p, t_max_cr, rtol, R_fac, max_steps)
