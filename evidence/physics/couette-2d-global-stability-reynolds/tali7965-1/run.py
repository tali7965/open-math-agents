"""Candidate certified enclosure for 2-D Couette flow at L=1659/1000: [0,1/533].

This second pass adds a third stress pair (mean and third harmonic),
independent pair multipliers, and a refined occupation partition to the
Re=531 submission by tali7965 (#396210). Adapted under Apache-2.0 from laurilehtinen #383236, MarcinSiennicki #355265,
Lemonum1 #333242, treybeathard-jpg #304796 and predecessors (see README).
Modifications by Mana for tali7965: paired local stresses using a rational
phase polygon, exact phase restriction in the outer Schur test, direct
residual checks, exact tensor Bernstein tests, new profiles and witnesses.
This is a finite lower bound on Re_G, not a determination of its value.
"""
# ====================================================================================================
# Core verifier of PR #304796 (treybeathard; Apache-2.0), modified for this contribution; its 526 driver
# (verify_all) is left out.
# ====================================================================================================
"""Adaptive-Tier & Grouped-Identity Ball-Arithmetic Verifier Core for 2D Plane Couette Global Stability.

Incorporates all Strike-1 Astra 6.3 pre-mortem requirements:
  - F5: Explicit physical indexing documentation; H_in rebuilt cleanly from exact profile data per tier.
  - F6: Separated vertex certification & stage-wide cover verification (global duplicate rejection,
        merged integer Y_int dict across tiers, single check_moment_cover call per stage).
  - F7: Sequential per-tier streaming inside each stage (retains only compact predecessor row +
        integer Y_int bounds, keeping peak RSS around ~400 MiB, well within the 2 GiB Docker limit).
  - Signed horizontal/vertical predecessor mass tail deduction (Astra Strike-1 Harvest):
        c0_h = (s_v - rho + R * bound[0]) / 2  on omitted horizontal modes |k| > K,
        c0_v = (|s_v - rho| + R * bound[0]) / 2 on vertical modes n > N.
  - Grouped equivariant stress identities `thetas[g]` in verify_basin (5 harmonic buckets preserved).
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import base64
import itertools
import json
import lzma
import sys
import time
from fractions import Fraction as F
from math import isqrt

import numpy as np


def check(ok, msg="certificate mismatch"):
    if not ok:
        raise ArithmeticError(msg)


def mag(x):
    return np.abs(x.real) + np.abs(x.imag) if np.iscomplexobj(x) else np.abs(x)


EPS = 2.0**-47
PAD = 1.0e-220
ID_SCALE = 2**30
Y_SCALE = 2**28
PHASE = 15000

# Adaptive truncation tiers (N, K, d=17): dim in {511, 647, 883} <= 1024.
# Every fixed profile / moment / outer Fij row has |k| <= 4 and physical vertical index <= 19 < 35.
TIERS = (
    (35, 7, 17),   # Tier 0: dim=511, h_cap=918.0
    (39, 8, 17),   # Tier 1: dim=647, h_cap=1161.9
    (43, 10, 17),  # Tier 2: dim=883, h_cap=1735.6
)


class B:
    """Complex disks in the l1 norm on real and imaginary parts."""

    __array_priority__ = 10000

    def __init__(self, c, r=0.0):
        self.c = np.asarray(c, dtype=complex if np.iscomplexobj(c) else float)
        self.r = np.broadcast_to(np.asarray(r, dtype=float), self.c.shape)

    def __getitem__(self, key):
        return B(self.c[key], self.r[key])

    def __neg__(self):
        return B(-self.c, self.r)

    @property
    def H(self):
        return B(self.c.conj().T, self.r.T)

    @property
    def conj(self):
        return B(self.c.conj(), self.r)

    @property
    def re(self):
        return B(self.c.real, self.r)

    @property
    def im(self):
        return B(self.c.imag, self.r)

    def __add__(self, Y):
        y = ball(Y)
        c = self.c + y.c
        r = (self.r + y.r + EPS * mag(c)) * (1 + EPS) + PAD
        return B(c, r)

    __radd__ = __add__

    def __sub__(self, y):
        return self + (-ball(y))

    def __rsub__(self, y):
        return ball(y) + (-self)

    def __mul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        r = (a * (y.r + EPS * b) + self.r * (b + y.r)) * (1 + 4 * EPS) + PAD
        return B(self.c * y.c, r)

    __rmul__ = __mul__

    def __matmul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        q = EPS * (self.c.shape[-1] + 1)
        r = (a @ (y.r + q * b) + self.r @ (b + y.r)) * (1 + 4 * q) + PAD
        return B(self.c @ y.c, r)

    def reciprocal(self):
        x = self.c
        check(x.ndim == 0 and not np.iscomplexobj(x) and x > self.r, "reciprocal not positive")
        d = 1.0 / x
        return B(d, (d * self.r / (x - self.r) + EPS * d) * (1 + 4 * EPS) + PAD)

    def upper(self):
        return float(np.nextafter(self.c + self.r, np.inf))

    def lower(self):
        return float(np.nextafter(self.c - self.r, -np.inf))

    def abs_upper_ball(self):
        """Outward nonnegative scalar ball bounding |x| for all real x in self."""
        check(self.c.ndim == 0 and not np.iscomplexobj(self.c), "abs_upper_ball scalar real")
        u = float(np.nextafter(abs(float(self.c)) + float(self.r), np.inf))
        return B(u, 0.0)

    def sym(self):
        return (self + self.H) * 0.5


def ball(x):
    return x if isinstance(x, B) else B(x)


def vec(x, scale_exp=35):
    a = np.asarray(x, dtype=object)
    check(all(type(v) is int and abs(v) < 2**53 for v in a.flat), "vec int range")
    return B(np.asarray(x, dtype=float) * (2.0**-scale_exp))


def scalar(x, scale_exp=35):
    return vec([x], scale_exp=scale_exp)[0]


def rational(x):
    u = float(x)
    check(np.isfinite(u) and (x == 0 or abs(u) > 1.0e-140), "rational range")
    return B(u, abs(u) * EPS + PAD)


def exactroot(x):
    q = 1 << 52
    a = isqrt(x.numerator * q * q // x.denominator)
    check(0 <= a < 2**53)
    return B(a / q, 2.0**-52)


def atan_rat(q):
    return sum(F((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(19))


def wave():
    w = (16 * atan_rat(5) - 4 * atan_rat(239)) * F(2000, 1659)
    return B(float(w), 2.0**-48)


def outer(a, b):
    a = ball(a)
    b = ball(b)
    return a[:, None] * b[None, :]


def zero(n):
    return B(np.zeros((n, n)))


def blank(n):
    t = zero(n)
    t.r = t.r.copy()
    return t


def hcat(a, b):
    return B(np.hstack((a.c, b.c)), np.hstack((a.r, b.r)))


def patch(A, rows, cols, T):
    key = np.ix_(rows, cols)
    v = A[key] + T
    A.c[key] = v.c
    A.r[key] = v.r


def sparse(dim, indices, value):
    ve = np.zeros(dim)
    ve[indices] = value.c
    check(np.all(value.r == 0))
    return B(ve)


def scatter(t, a, i):
    x = B(np.zeros(a))
    x.r = x.r.copy()
    x.c[i] = t.c
    x.r[i] = t.r
    return x


def asrat(matrix):
    c = np.array(matrix, dtype=float)
    return B(c, EPS * np.abs(c) + PAD)


def gaunt(d, n):
    out = np.zeros((n * n, d))
    for i in range(n):
        v = [F(int(i == j), 2 * i + 1) for j in range(n + d)]
        last = [F(0)] * len(v)
        for k in range(d):
            out[i * n : i * n + n, k] = list(map(float, v[:n]))
            if k == d - 1:
                break
            t = []
            for j in range(len(v) - 1):
                z = ((j + 1) * v[j + 1] + j * v[j - 1]) / (2 * j + 1)
                t.append(((2 * k + 1) * z - k * last[j]) / (k + 1))
            last, v = v, t
    return B(out, EPS * np.abs(out) + PAD)


def bernstein_poly(d):
    M = []

    def raise1(row, a=F(1), b=F(1)):
        n = len(row)
        return [
            ((n - k) * a * x + k * b * y) / n for k, (x, y) in enumerate(zip(row + [F(0)], [F(0)] + row))
        ]

    for i in range(32):
        a = F(i - 16, 16)
        b = a + F(1, 16)
        p = [[F(1)], [a, b]]
        for k in range(1, d - 1):
            t = raise1(p[-1], a, b)
            u = raise1(raise1(p[-2]))
            p.append([((2 * k + 1) * x - k * y) / (k + 1) for x, y in zip(t, u)])
        for r in range(d):
            while len(p[r]) < d:
                p[r] = raise1(p[r])
        M.extend(zip(*p))
    return asrat(M)


class Forms:
    """Exact-polynomial Fourier--Legendre operators with outward ball bounds."""

    def __init__(self, N=41, K=9, d=17):
        self.N = N
        self.K = K
        self.d = d
        self.tail_shift = d + 2
        self.alpha = wave()
        self.n = N + 3
        self.dim = N + 2 * K * (N - 1)
        n = self.n
        J = np.arange(n)
        u = np.sqrt(2 * J + 1.0)
        self.root = B(u, u * EPS)
        P = np.zeros((n, n))
        for i in range(1, n - 1):
            x = F(1, 2 * (2 * i + 1))
            P[i + 1, i] = float(x)
            P[i - 1, i] = -float(x)
        self.P = B(P, np.abs(P) * EPS + PAD)
        self.inj = B(np.eye(n)) * self.root[None, :]
        self.I = self.P @ self.inj
        self.II = self.P @ self.I
        self.gaunt = gaunt(d, n)
        self.bern = bernstein_poly(d)
        self.measure = B(1 / (2 * J + 1.0), EPS / (2 * J + 1.0))
        self.mass = B(np.diag(self.measure.c), np.diag(self.measure.r))
        self.coord = self.mult(B(np.eye(d)[:, 1] * 0.5))

        self.ids = {0: np.arange(N)}
        self.fields = {0: (self.I[:, 1 : N + 1], B(np.zeros((n, N))))}
        self.l = [B(np.zeros((N, N)))]
        self.g = [self.gram(self.fields[0][0])]
        self.diff = [B(np.eye(N))]
        self.proj = [B(np.eye(N))]
        self.zeta = B(np.array([1j**i for i in range(N - 1)])) * exactroot(F(1, 2))
        for k in range(1, K + 1):
            a = self.alpha * k
            ids = N + np.arange((2 * k - 2) * (N - 1), 2 * k * (N - 1))
            self.ids[k] = self.ids[-k] = ids
            X = self.extend(self.I)
            Y = self.extend(self.II) * (-1j) * a
            self.fields[k] = (X, Y)
            self.fields[-k] = (X.conj, Y.conj)
            xg = self.gram(X) * 2
            yg = self.gram(Y) * 2
            self.g.append(xg + yg)
            L = (X.H @ (self.coord @ X) + Y.H @ (self.coord @ Y)) * (1j) * a + X.H @ (self.mass @ Y)
            self.l.append(2 * L.re)
            E = B(np.eye(len(ids)))
            self.diff.append(E + a * a * (2 * xg + yg))
            self.proj.append(E + a * a * (4 * self.gram(X, N) + 2 * self.gram(Y, N - 1)))

    def extend(self, H):
        u = H[:, 2 : self.N + 1] * self.zeta[None, :]
        return hcat(u, 1j * u)

    def mult(self, c):
        a = self.gaunt @ c[: self.d]
        return B(a.c.reshape(self.n, self.n), a.r.reshape(self.n, self.n))

    def gram(self, X, j=None):
        Y = X[:j, :]
        return (Y.H @ (Y * self.measure[:j, None])).re

    def coeffs(self, k, c):
        t = c * self.zeta[: len(c.c)]
        a = self.alpha * k
        ids = np.arange(2, 2 + len(c.c))
        H = self.inj[:, ids] @ t
        X = self.I[:, ids] @ t
        Y = self.II[:, ids] @ t
        return 1j * a * X, 0.5 * (H + a * a * Y)

    def mono(self, x):
        check(np.max(mag(x.c[self.d :]), initial=0.0) == 0.0, "polynomial degree exceeds H.d")
        return self.bern @ x[: self.d]

    def sup(self, x):
        y = self.mono(x)
        return B(float(np.max(np.sqrt(y.c.real**2 + y.c.imag**2) + y.r)) * (1 + 1.0e-10) + 1.0e-12)

    def stress(self, k, c):
        f, g = self.coeffs(k, c)
        bound = max(self.sup(f + 1j * g).c, self.sup(f - 1j * g).c)
        u = self.mult(f)
        v = self.mult(g)
        Re = blank(self.dim + 1)
        Im = blank(self.dim + 1)
        for i in range(-self.K, self.K - k + 1):
            j = i + k
            x, y = self.fields[i]
            X, Y = self.fields[j]
            h = X.H @ (u @ x + v @ y) + Y.H @ (v @ x - u @ y)
            patch(Re, self.ids[j], self.ids[i], 2 * h.re)
            patch(Im, self.ids[j], self.ids[i], -2 * h.im)
        return Re.sym(), Im.sym(), B(bound)

    def stress_k0(self, v0_full):
        Vp = self.inj[:, 1 : self.N + 1] @ v0_full
        bound = self.sup(Vp) * 0.5
        T = self.mult(Vp)
        S0 = blank(self.dim)
        for k in range(1, self.K + 1):
            X, Y = self.fields[k]
            blk = (2 * (X.H @ (T @ Y)).re).sym()
            patch(S0, self.ids[k], self.ids[k], blk)
        return S0.sym(), bound


def loss(H, j):
    return (1 + (H.alpha * H.alpha) * (H.K**2) * rational(F(1, (2 * j - 3) * (2 * j + 1)))) * rational(
        F(1, (2 * j - 1) * (2 * j + 3))
    )


def pd_factor_rowsum(X, r_rowsum, margins=(2.0**-15,2.0**-18,2.0**-21,2.0**-24,2.0**-28,2.0**-32)):
    """Accept the numerically proposed L only after bounding X - m I - LL^T.
    No bound on the error of the Cholesky algorithm itself is needed."""
    n=len(X)
    check(n<=1024 and np.all(np.isfinite(X)) and np.all(np.isfinite(r_rowsum)) and np.min(r_rowsum)>=0)
    xrows=np.sum(np.abs(X),axis=1)
    for m in margins:
        try:
            A=X-m*np.eye(n)
            L=np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            continue
        residual=np.abs(A-L@L.T)
        al=np.abs(L)
        # A-posteriori product error via the absolute row sums of |L| |L|^T.
        products=al@np.sum(al,axis=0)
        rows=r_rowsum+np.sum(residual,axis=1)+EPS*(xrows+m+(n+2)*products)
        err=float(np.max(rows))*1.000001+1e-100
        if err<m:
            return L,float(np.nextafter(m-err,-np.inf))
    raise ArithmeticError('PD residual not certified')


def pd_factor(A, margins=(2.0**-15, 2.0**-18, 2.0**-21, 2.0**-24, 2.0**-28, 2.0**-32)):
    X = A.c
    n = len(X)
    check(n <= 1024 and np.all(np.isfinite(X)), "pd shape/finite")
    r_sym = np.maximum(A.r, A.r.T)
    return pd_factor_rowsum(X, np.sum(r_sym, axis=1), margins=margins)


def pd(A):
    _, gamma = pd_factor(A)
    return gamma


def component(H, p, im):
    n = H.N
    if p == 0:
        return H.ids[0]
    return H.ids[p][(n - 1) * im : (n - 1) * (im + 1)]


def build_H_in(H, modes):
    """Build exact representation of the inner quadratic form I = ||u||^2 + sum eta_a |a_a|^2 on Forms H."""
    H_in = blank(H.dim)
    for k in range(H.K + 1):
        ix = H.ids[k]
        patch(H_in, ix, ix, H.g[k])
    for md in modes:
        p = int(md["k"])
        eta = F(md["eta"])
        check(-1 < eta < 0 and 0 <= p <= min(H.K, 3), "H_in mode spec")
        ix = H.ids[p]
        G = H.g[p]
        co = vec(md["coeff"])
        if p == 0:
            check(len(co.c) <= (H.d - 1) // 2, "H_in k0 deg")
            v = sparse(H.N, np.arange(1, 2 * len(co.c), 2), co)
            mom = G @ v
            patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
        else:
            check(len(co.c) <= H.d - 4, "H_in kp deg")
            for ph in (0, 1):
                v = sparse(len(ix), ph * (H.N - 1) + np.arange(len(co.c)), co)
                mom = G @ v
                patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
    return H_in


def direct_entry(stage, H_in, radius):
    d = stage.H.dim
    target = blank(d + 1)
    block = H_in * 0.5
    target.c[:d, :d], target.r[:d, :d] = block.c, block.r
    value = rational(-radius * radius / 2)
    target.c[d, d], target.r[d, d] = value.c, value.r
    change = (stage.target - target) * stage.s
    stage.E = stage.E + change
    stage.A[5] = stage.A[5] + change
    stage.target = target


def reduce_form(Q, M, r, rho, c1, c2):
    """Exact horizontal and vertical tail deduction (with exact signed predecessor mass term)."""
    H = Q.H
    n = H.N
    k = H.K
    diff_sr = Q.s - rho
    c0_h = (diff_sr + r * Q.bound[0]) * 0.5 + Q.delta
    c0_v = (diff_sr.abs_upper_ball() + r * Q.bound[0]) * 0.5 + Q.delta
    c = c1 + c2
    check((H.alpha * H.alpha * (k + 1) ** 2 - c0_h - 2 * c).lower() > 0, "horiz tail")
    a = M.sym()
    a.r = a.r.copy()
    for i, t in [(k, c), (k - 1, c2)]:
        patch(a, H.ids[i], H.ids[i], -t * H.g[i])
    C = c0_v + 3 * c
    j = n + 1 - H.tail_shift
    tail = loss(H, n + 1)
    p = C * C * tail * loss(H, j) * (1 - C * tail).reciprocal()
    shell = np.where(np.r_[np.arange(1, n + 1), np.tile(np.arange(2, n + 1), 2 * k)] >= j)[0]
    minus = a[shell, shell] - p
    a.c[shell, shell] = minus.c
    a.r[shell, shell] = minus.r
    g = np.ones(H.dim + 1)
    g[-1] = 5.0
    return a * B(g[:, None] * g[None, :])


def solve_lower_blocked(L, RHS, bs=64):
    n = L.shape[0]
    Z = RHS.copy()
    for i in range(0, n, bs):
        i2 = min(n, i + bs)
        Z[i:i2] = np.linalg.solve(L[i:i2, i:i2], Z[i:i2])
        if i2 < n:
            Z[i2:] -= L[i2:, i:i2] @ Z[i:i2]
    return Z


def close_tails_basin(H, R_val, matrix, harmonic, charge, delta_eff, factors=None):
    if factors is None:
        factors = [F(1)] * 5
    dmin, dh = min(factors), factors[-1]
    c0 = B(R_val * 0.5) + rational(delta_eff)
    global_charge = charge * rational(1 / dmin)
    tail_charge = charge * rational(1 / dh)
    if harmonic == 0:
        check(
            (H.alpha * H.alpha * (H.K + 1) ** 2 - c0 - tail_charge).lower() > 0, "basin k=0 horiz tail"
        )
        lowered = matrix.sym()
        lowered.r = lowered.r.copy()
        C = c0 + global_charge
    else:
        check(
            (H.alpha * H.alpha * (H.K + 1) ** 2 - c0 - 2 * tail_charge).lower() > 0, "basin horiz tail"
        )
        lowered = matrix.sym()
        lowered.r = lowered.r.copy()
        for k in range(H.K - harmonic + 1, H.K + 1):
            patch(lowered, H.ids[k], H.ids[k], -charge * H.g[k])
        C = c0 + 3 * global_charge
    first = H.N + 1 - H.tail_shift
    tail = loss(H, H.N + 1)
    cost = C * C * tail * loss(H, first) * (1 - C * tail).reciprocal()
    degrees = np.r_[np.arange(1, H.N + 1), np.tile(np.arange(2, H.N + 1), 2 * H.K)]
    shell = np.where(degrees >= first)[0]
    weights = np.concatenate([np.full(len(H.ids[k]), float(factors[min(k, 4)])) for k in range(H.K + 1)])
    diagonals = lowered[shell, shell] - cost * asrat(weights[shell])
    lowered.c[shell, shell] = diagonals.c
    lowered.r[shell, shell] = diagonals.r
    return lowered


def basin_identities_spec(modes, K, N, id_deg):
    m = len(modes)
    check(id_deg == 13 and 2 * id_deg <= N and K >= 6)
    n0 = 2 * id_deg
    nk = min(id_deg, N - 1)
    specs = []
    for a in range(m):
        pa = modes[a]["k"]
        if pa >= 1:
            for j in range(0, n0, 2):
                specs.append([(a, F(1), a, 1, 0, 0, j)])
    for a in range(m):
        pa = modes[a]["k"]
        ea = F(modes[a]["eta"])
        for b in range(a + 1, m):
            pb = modes[b]["k"]
            eb = F(modes[b]["eta"])
            if pa == 0 and pb == 0:
                for j in range(1, n0, 2):
                    specs.append([(a, F(1) / ea, b, 0, 0, 0, j), (b, F(-1) / eb, a, 0, 0, 0, j)])
            elif pa == 0 and pb >= 1:
                for j in range(nk):
                    specs.append(
                        [
                            (b, F(1) / eb, a, 0, pb, 0, j),
                            (a, F(-1) / ea, b, 0, pb, 0, j),
                            (a, F(-1) / ea, b, 1, pb, 1, j),
                        ]
                    )
            else:
                r = pb - pa
                if r == 0:
                    for j in range(1, n0, 2):
                        specs.append([(a, F(1) / ea, b, 0, 0, 0, j), (b, F(-1) / eb, a, 0, 0, 0, j)])
                    for j in range(0, n0, 2):
                        specs.append([(a, F(1) / ea, b, 1, 0, 0, j), (b, F(1) / eb, a, 1, 0, 0, j)])
                elif r <= K:
                    for j in range(nk):
                        specs.append(
                            [
                                (a, F(1) / ea, b, 0, r, 0, j),
                                (a, F(1) / ea, b, 1, r, 1, j),
                                (b, F(-1) / eb, a, 0, r, 0, j),
                                (b, F(1) / eb, a, 1, r, 1, j),
                            ]
                        )
                rs = pa + pb
                if rs <= K:
                    for j in range(nk):
                        specs.append(
                            [
                                (a, F(1) / ea, b, 0, rs, 0, j),
                                (a, F(1) / ea, b, 1, rs, 1, j),
                                (b, F(-1) / eb, a, 0, rs, 0, j),
                                (b, F(-1) / eb, a, 1, rs, 1, j),
                            ]
                        )
    return specs



def circumscribed():
    # Counterclockwise polygon. Rational checks below, not a trig library,
    # establish containment of the closed unit disk.
    seq=[(10200,0),(9424,3903),(7213,7213),(3903,9424)]
    pts=[]
    for k in range(4):
        pts.extend(seq); seq=[(-y,x) for x,y in seq]
    for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1]):
        det=x*v-y*u
        check(det>0 and det**2 >= 10000**2*((x-u)**2+(y-v)**2), 'disk edge')
        check(all((u-x)*(b-y)>=(v-y)*(a-x) for a,b in pts),'convex polygon')
    return [(F(x,10000),F(y,10000)) for x,y in pts]


def quarter_turn_p2(H, A):
    # Evaluate the real stress on the translated field theta=pi/4:
    # R(theta)^T A R(theta) gives minus the imaginary stress in harmonic two.
    c=np.ones(H.dim);s=np.zeros(H.dim);p=np.arange(H.dim);r=np.zeros(H.dim)
    h=exactroot(F(1,2))
    co=(1.,float(h.c),0.,-float(h.c),-1.,-float(h.c),0.,float(h.c))
    for k in range(1,H.K+1):
        i=component(H,k,0);j=component(H,k,1);p[i]=j;p[j]=i
        c[i]=c[j]=co[k%8];s[i]=co[(k-2)%8];s[j]=-s[i]
        if k%2: r[i]=r[j]=float(h.r)
    c=B(c,r);s=B(s,r)
    M=A*c[None,:]+A[:,p]*s[None,:]
    return (M*c[:,None]+M[p,:]*s[:,None]).sym()


def paired_budget(H,R,delta,lo,hi,radius,occupation,B_Re,stress,turned,sups,etas,ws,alphas,sigmas,shares,gaps,palpha):
    # In units |C_i|/sigma_i, charge three disjoint pairs. For each, one
    # common phase is free by translation. All second-mode phases remain.
    pairlist=((1,3),(2,4),(0,5)); n=0
    check(len(palpha)==3 and min(palpha)>=0, "pair multipliers")
    for (a,b),g,alpha in zip(pairlist,gaps,palpha):
        check(F(0)<=g<=min(min(shares[a]),min(shares[b])), 'gap domain')
        if not g: continue
        f=[x+y-g for x,y in zip(shares[a],shares[b])]
        check(min(f)>0)
        # Direct nonnegative multiplier for the pair, not tied to individual multipliers.
        base=rational(alpha)*occupation
        base.r=base.r.copy()
        for k in range(H.K+1):
            ix=H.ids[k]
            patch(base,ix,ix,rational(f[min(4,k)])*B_Re[np.ix_(ix,ix)])
        if a==0:
            # Translate harmonic 3 to choose its real stress; check both signs of the mean.
            test=base+rational(1/sigmas[b])*stress[b]
            cost=rational(1/sigmas[a])*sups[a]+rational(1/sigmas[b])*sups[b]
            for sign in (1,-1):
                row=test+rational(sign/sigmas[a])*stress[a]
                pd(close_tails_basin(H,R,row,3,cost,delta+alpha*lo/min(f),f))
                n+=1
            continue
        base=base+rational(1/sigmas[a])*stress[a]
        for x,y in circumscribed():
            row=base+rational(x/sigmas[b])*stress[b]+rational(y/sigmas[b])*turned[b]
            cost=rational(1/sigmas[a])*sups[a]+exactroot(x*x+y*y)*rational(1/sigmas[b])*sups[b]
            # p=2 charges both retained boundary blocks, harmlessly overcharging p=1.
            pd(close_tails_basin(H,R,row,2,cost,delta+alpha*lo/min(f),f))
            n+=1
    for j in range(5):
        for ends in itertools.product((0,1), repeat=3):
            q=[row[j] for row in shares]
            for ab,side,g in zip(pairlist,ends,gaps):q[ab[side]]-=g
            lhs=(R*radius)**2*hi*sum((eta*sigma*x)**2/w for eta,sigma,x,w in zip(etas,sigmas,q,ws))
            check(lhs<1,'joint harmonic budget')
    return n

def verify_basin(H, R_val, data):
    """Prove local decay at both endpoints with grouped cell-dependent equivariant stress identities."""
    modes = data["modes"]
    delta = F(data["delta"])
    radius = F(data["radius"])
    id_deg = int(data["id_deg"])
    check(
        radius > 0 and delta > 0 and [md["k"] for md in modes] == [0, 1, 1, 2, 2, 3, 3], "basin header"
    )
    mode_ks = [int(md["k"]) for md in modes]
    check(mode_ks == sorted(mode_ks) and all(0 <= k_m <= min(H.K, 3) for k_m in mode_ks), "mode k")
    m = len(modes)

    H_in = blank(H.dim)
    P_occ = blank(H.dim)
    B_Re = blank(H.dim)
    B_0 = blank(H.dim)
    for k in range(H.K + 1):
        ix = H.ids[k]
        patch(H_in, ix, ix, H.g[k])
        patch(B_Re, ix, ix, H.proj[k] + R_val * H.l[k].sym() - rational(delta) * H.g[k])
        patch(B_0, ix, ix, H.proj[k] - rational(delta) * H.g[k])

    moms = {}
    raw_stress = []
    sups = []
    etas = []
    ws = []
    for a, md in enumerate(modes):
        p = int(md["k"])
        eta = F(md["eta"])
        w_occ = F(md["w_occ"])
        check(-1 < eta < 0 and w_occ > 0, "mode eta/w_occ")
        etas.append(eta)
        ws.append(w_occ)
        ix = H.ids[p]
        G = H.g[p]
        if p == 0:
            co = vec(md["coeff"])
            check(len(co.c) <= (H.d - 1) // 2, "k0 deg")
            v = sparse(H.N, np.arange(1, 2 * len(co.c), 2), co)
            mom = G @ v
            moms[(a, 0)] = (ix, mom)
            patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
            patch(P_occ, ix, ix, rational(w_occ) * outer(mom, mom))
            t0 = H.diff[0] @ v
            dB = rational(eta) * outer(mom, t0).sym()
            patch(B_Re, ix, ix, dB)
            patch(B_0, ix, ix, dB)
            S0, sup0 = H.stress_k0(v)
            raw_stress.append(S0)
            sups.append(sup0)
        else:
            co = vec(md["coeff"])
            check(len(co.c) <= H.d - 4 and p <= H.K, "kp deg")
            for ph in (0, 1):
                v = sparse(len(ix), ph * (H.N - 1) + np.arange(len(co.c)), co)
                mom = G @ v
                moms[(a, ph)] = (ix, mom)
                patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
                patch(P_occ, ix, ix, rational(w_occ) * outer(mom, mom))
                tRe = H.diff[p] @ v + R_val * (H.l[p].H @ v)
                t0 = H.diff[p] @ v
                patch(B_Re, ix, ix, rational(eta) * outer(mom, tRe).sym())
                patch(B_0, ix, ix, rational(eta) * outer(mom, t0).sym())
            re_m, _, sup_p = H.stress(p, co)
            raw_stress.append(re_m[:-1, :-1])
            sups.append(sup_p)

    for k in range(min(H.K, 3) + 1):
        ix = H.ids[k]
        pd(H_in[np.ix_(ix, ix)] - P_occ[np.ix_(ix, ix)])

    pd(close_tails_basin(H, 0, B_0, 1, B(0.0), delta))
    pd(close_tails_basin(H, R_val, B_Re, 1, B(0.0), delta))

    specs = basin_identities_spec(modes, H.K, H.N, id_deg)
    thetas = data["thetas"]
    check(isinstance(thetas, list) and len(thetas) >= 1, "basin thetas")
    for th in thetas:
        check(len(th) == len(specs) and all(type(v) is int and abs(v) < 2**53 for v in th), "theta len/int")

    # Group cells by theta_idx to stream corrected stress matrices one group at a time (F7 memory hygiene)
    cells_by_g = {}
    low = F(0)
    cell_bounds = []
    for ci, cell in enumerate(data["cells"]):
        high = F(cell["high"])
        check(low < high <= 1, "cell ordering")
        g_idx = int(cell.get("theta_idx", 0))
        check(0 <= g_idx < len(thetas), "theta_idx range")
        cell_bounds.append((ci, low, high, g_idx, cell))
        cells_by_g.setdefault(g_idx, []).append((ci, low, high, cell))
        low = high
    check(low == 1, "occupation cover")

    n_checks = 0
    for g_idx, group_cells in cells_by_g.items():
        corr = [blank(H.dim) for _ in range(m)]
        for coeff_int, terms in zip(thetas[g_idx], specs):
            if coeff_int == 0:
                continue
            for target, sc_rat, mom_a, mom_ph, fk, fph, fj in terms:
                ix_m, mom_v = moms[(mom_a, mom_ph)]
                col_idx = H.ids[fk][fph * (H.N - 1) + fj] if fk >= 1 else H.ids[0][fj]
                val = mom_v * rational(sc_rat * F(coeff_int, ID_SCALE))
                patch(corr[target], ix_m, np.array([col_idx]), B(val.c[:, None], val.r[:, None]))
        stress_g = [(raw_stress[a] + corr[a].sym()).sym() for a in range(m)]
        del corr
        turned={i:quarter_turn_p2(H,stress_g[i]) for i in (3,4)}

        for _ci, lo_c, hi_c, cell in group_cells:
            alphas = [F(x) for x in cell["alpha"]]
            sigmas = [F(x) for x in cell["sigma"]]
            check(len(alphas) == m and len(sigmas) == m, "cell dims")
            check(all(a >= 0 for a in alphas) and all(s > 0 for s in sigmas), "cell signs")
            shares = [[F(d) for d in row] for row in cell["share"]]
            check(len(shares) == m and all(len(v) == 5 and min(v) > 0 for v in shares), "cell shares")
            occupation = rational(lo_c) * H_in - P_occ
            for a in range(m):
                p = mode_ks[a]
                al = alphas[a]
                inv = rational(1 / sigmas[a])
                factors = shares[a]
                base = rational(al) * occupation
                base.r = base.r.copy()
                for k in range(H.K + 1):
                    ix = H.ids[k]
                    patch(base, ix, ix, rational(factors[min(k, 4)]) * B_Re[np.ix_(ix, ix)])
                for sign in (1, -1) if p == 0 else (1,):
                    test = base + sign * inv * stress_g[a]
                    pd(
                        close_tails_basin(
                            H, R_val, test, p, inv * sups[a], delta + al * lo_c / min(factors), factors
                        )
                    )
                    n_checks += 1
            gaps=[F(s) for s in cell['gaps']]
            check(len(gaps)==3)
            n_checks+=paired_budget(H,R_val,delta,lo_c,hi_c,radius,occupation,B_Re,stress_g,turned,sups,etas,ws,alphas,sigmas,shares,gaps,[F(z) for z in cell["palpha"]])
        del stress_g
    return n_checks

# ====================================================================================================
# Rigorous floating Bernstein box check (this build).
# ====================================================================================================
class BoxChecker:
    """Exact tensor Bernstein sign test for a multilinear matrix times two affine factors."""
    def __init__(self,D):
        self.D=D
        self.corners=list(itertools.product((0,1),repeat=D))
        self.key=[sum(c*4**j for j,c in enumerate(v)) for v in self.corners]

    def check(self,lo,hi,div,Ys):
        P=np.array([[h if b else l for b,l,h in zip(bits,lo,hi)]+[div]
                    for bits in self.corners],dtype=object)
        # Products of three corner weights have multi-index u+v+w.
        # Dropped binomial factors and the common denominator are positive.
        coeff=[0]*(4**self.D)
        for kv,Y in zip(self.key,Ys):
            vals=(P@Y@P.T).tolist()
            for ku,row in zip(self.key,vals):
                for kw,val in zip(self.key,row):
                    coeff[ku+kv+kw]+=val
        return min(coeff)>0

PARS = {1: (1,), 3: (1, 3, 4), 5: (1, 3, 4, 6, 7)}
IDX = {1: 1, 2: 3, 3: 6}          # first moment index of harmonic k (k=1: 1 (2 = Im a1 is not a coordinate))


MARGINS_X = tuple(2.0 ** -e for e in range(22, 15, -1))    # 2^-22, 2^-21, ..., 2^-16: smallest first


class PrevSummaryX:
    """(b, v, norm, S=None) of stage j-2 needed to build stage j-1 (moment caps), incl. optional k=3."""

    def __init__(self, H, row, k3=None):
        b, _s, _w, u, v, _j, _l, _Fij = row
        self.b = scalar(b)
        self.v = {}; self.norm = {}; self.S = None
        N = H.N
        for k, co_raw in ((1, u), (2, v), (3, k3["coeff"] if k3 else None)):
            if co_raw is None: continue
            i = IDX[k]
            co = vec(co_raw)
            ix = H.ids[k]
            G = H.g[k]
            for ii in (0, 1):
                a = sparse(len(ix), ii * (N - 1) + np.arange(len(co.c)), co)
                self.v[i + ii] = a
                self.norm[i + ii] = a @ (G @ a)


class StageX:
    """Outer absorbing stage (526 Stage) with an optional k=3 profile k3 = {"coeff": [ints 2^-35], "m": int}."""

    def __init__(self, H, R_val, prev, row, k3=None):
        self.H = H
        self.R = R_val
        d = H.dim
        N = H.N
        b, s, w, u, v, j, l, Fij = row
        max_w = (H.d - 1) // 2
        max_uv = H.d - 4
        check(len(w) <= max_w and len(u) <= max_uv and len(v) <= max_uv and N >= 30 and H.K >= 6, "Stage deg")
        if k3 is not None:
            check(len(k3["coeff"]) <= max_uv and int(k3["m"]) > 0, "k3 spec")
        check(b > 2 ** 14 and s > 0, "Stage b,s")
        self.b = b = scalar(b)
        self.s = s = scalar(s)
        self.delta = B(0.0)
        self.w = w = sparse(N, np.arange(1, 2 * len(w), 2), vec(w))
        self.m = {1: scalar(j), 2: scalar(l), 3: scalar(int(k3["m"])) if k3 is not None else B(0.0)}
        self.v = {}
        self.norm = {}
        self.Wp = H.inj[:, 1: N + 1] @ w
        self.bound = {0: H.sup(B(np.eye(H.n)[:, 0]) - self.Wp), 1: B(0.0), 2: B(0.0), 3: B(0.0)}
        T = H.mult(self.Wp)
        z = B(np.eye(d + 1)[d])
        ell = {5: z}
        self.A = {k: blank(d + 1) for k in (1, 3, 4, 5, 6, 7)}
        self.E = blank(d + 1)
        self.S = blank(d + 1)
        prof = {1: u, 2: v, 3: k3["coeff"] if k3 is not None else []}
        for k, ix in H.ids.items():
            if k < 0:
                continue
            G = H.g[k]
            D = H.proj[k]
            L = H.l[k]
            A = D - (s * 0.5) * G
            C = L.sym()
            if k:
                X, Y = H.fields[k]
                C = C - (2 * (X.H @ (T @ Y)).re).sym()
            P = G
            if k in (1, 2, 3):
                i = IDX[k]
                co = vec(prof[k]) if len(prof[k]) else vec([0])
                m = self.m[k]
                active = bool(np.any(co.c))
                check((active and prev is not None and m.c > 0) or (not active and m.c == 0), "active/m")
                if k == 3 and not active:
                    patch(self.E, ix, ix, A); patch(self.A[5], ix, ix, A + R_val * C); patch(self.S, ix, ix, P * 0.5)
                    continue
                if active:
                    rt, it, self.bound[k] = H.stress(k, co)
                    self.A[i] = rt * (R_val * m)
                    if k >= 2:
                        self.A[i + 1] = it * (R_val * m)
                for ii in (0, 1):
                    a = sparse(len(ix), ii * (N - 1) + np.arange(len(co.c)), co)
                    self.v[i + ii] = a
                    h = G @ a
                    self.norm[i + ii] = a @ h
                    check(self.norm[i + ii].upper() < 1.0, "mode norm < 1")
                    if active:
                        ap = prev.v.get(i + ii)
                        e = a @ h
                        if ap is not None:
                            cross = h @ ap
                            e = e + cross * cross * (1 - prev.norm[i + ii]).reciprocal()
                        check((m * m - prev.b * prev.b * e).lower() > 0.0, "moment cap")
                        if i + ii != 2:
                            ell[i + ii] = scatter(h * m.reciprocal(), d + 1, ix)
                    A = A - outer(h, H.diff[k] @ a - s * 0.5 * h).sym()
                    C = C - outer(h, L.H @ a).sym()
                    if i + ii == 2:
                        A = A + PHASE * outer(h, h)
                    P = P - outer(h, h)
            patch(self.E, ix, ix, A)
            patch(self.A[5], ix, ix, A + R_val * C)
            patch(self.S, ix, ix, P * 0.5)
        gw = H.g[0] @ w
        ww = w @ gw
        hz = scatter(w - s * gw, d + 1, H.ids[0])
        goal = b - 2.0 ** -23
        shift = outer(z, hz).sym() + outer(z, z) * (s * 0.5 * (goal * goal - ww))
        self.E = self.E + shift
        self.A[5] = self.A[5] + shift
        self.S = self.S + outer(z, scatter(gw, d + 1, H.ids[0])).sym() + outer(z, z) * (0.5 * (ww - b * b))
        self.target = self.S + outer(z, z) * (0.5 * (b * b - goal * goal))
        self.prev = prev.S if prev is not None else None
        self.ell = ell
        for ij, terms in Fij.items():
            i, j_idx = map(int, ij)
            check(i in ell and j_idx in ell, "Fij keys")
            arr = np.zeros(d + 1)
            for k_code, t_vals in terms:
                if k_code == 99:
                    check(len(t_vals) == 1)
                    arr[d] = scalar(t_vals[0], scale_exp=30).c
                else:
                    ix = component(H, abs(k_code), int(k_code < 0))
                    check(len(t_vals) <= min(len(ix), 10) and abs(k_code) <= 4)
                    arr[ix[: len(t_vals)]] = vec(t_vals, scale_exp=30).c
            f = B(arr)
            self.A[i] = self.A[i] + outer(f, ell[j_idx]).sym()
            self.A[j_idx] = self.A[j_idx] - outer(f, ell[i]).sym()


def reduce_form_x(Q, M, r, rho):
    """Tail deduction for full-space checks without moment charges (stage 1 / diffusion endpoint)."""
    return reduce_form(Q, M, r, rho, B(0.0), B(0.0))


def certify_nodes_x(stage, prev, tier_nodes, bounds, D, mu=200.0):
    """Certify vertices of a D-dimensional moment grid on one truncation tier (generalised 526 certify_nodes_on_tier).
    For each node t: M_t(z) >= ell(z)^T Y_t ell(z) for all z, with ell = (t-coordinates, homogeneous)."""
    H = stage.H
    d = H.dim
    n = H.N
    k_max = H.K
    par = PARS[D]
    check(all(i in stage.ell for i in par), "moment rows for D")
    T_rows = [stage.ell[i] for i in par] + [stage.ell[5]]
    phase_ix=H.ids[1]
    phase_row=scatter((H.g[1] @ stage.v[2])*stage.m[1].reciprocal(),d+1,phase_ix)
    T_rows.append(phase_row)
    TT = B(np.stack([v.c for v in T_rows]), np.stack([v.r for v in T_rows]))
    scale = np.ones(d + 1)
    scale[-1] = 5.0
    TT = TT * B(scale)
    TTH = TT.H
    nd = D + 2
    mu_I = B(mu * np.eye(nd))
    mu_TtT = (TTH @ TT) * B(mu)
    g2 = B(scale[:, None] * scale[None, :])
    A5_s = (stage.A[5].sym() * g2 + mu_TtT).sym()
    Apar = [(stage.A[i].sym() * g2).sym() for i in par]
    Sp_s = (prev.S.sym() * g2).sym()
    G_s = (stage.target.sym() * g2).sym()

    def rowsums(M):
        r_sym = np.maximum(M.r, M.r.T)
        a_sym = np.abs(M.c)
        return M.c, np.sum(r_sym, axis=1), np.sum(a_sym, axis=1), np.sum(a_sym + r_sym, axis=1)

    A5_c, A5_rs, A5_as, _ = rowsums(A5_s)
    Ap = [rowsums(M) for M in Apar]
    Sp_c, Sp_rs, Sp_as, Sp_ars = rowsums(Sp_s)
    G_c, G_rs, G_as, G_ars = rowsums(G_s)

    j_sh = n + 1 - H.tail_shift
    tail_val = loss(H, n + 1)
    loss_j = loss(H, j_sh)
    tail_prod = tail_val * loss_j
    shell = np.where(np.r_[np.arange(1, n + 1), np.tile(np.arange(2, n + 1), 2 * k_max)] >= j_sh)[0]
    ixs = [H.ids[k_max - q] for q in range(3)]
    gks = [rowsums(H.g[k_max - q].sym()) for q in range(3)]
    h_cap = H.alpha * H.alpha * (k_max + 1) ** 2
    R_bnd0 = B(stage.R) * stage.bound[0]
    Rmb = {k: stage.R * stage.m[k] * stage.bound[k] for k in (1, 2, 3)}

    eps_cs = 2.0 ** -32
    eps_cs_b = B(1.0 + eps_cs)
    inv_eps_fac = 1.0 + 1.0 / eps_cs
    pad_row = (d + 1) * 16.0 * PAD
    K_c = np.empty_like(A5_c)

    for spec in tier_nodes:
        pt_str, rho_str, shift_str = spec[:3]
        t = tuple(F(s_) for s_ in pt_str)
        rho = F(rho_str)
        sh_f = F(shift_str)
        check(len(t) == D and t[0] >= 0 and rho >= 0 and sh_f <= 0 and t not in bounds, "node spec")
        tr = [rational(x) for x in t]
        r_b = rational(rho)
        extra = -rational(sh_f)
        s_v = stage.s - extra
        check(s_v.lower() > 0, "positive rate")
        diff_sr = s_v - r_b
        c0_h = (diff_sr + R_bnd0) * 0.5 + stage.delta
        c0_v = (diff_sr.abs_upper_ball() + R_bnd0) * 0.5 + stage.delta
        tt = dict(zip(par, t))
        c1 = Rmb[1] * rational(tt.get(1, F(0)))
        c2 = Rmb[2] * exactroot(tt.get(3, F(0)) ** 2 + tt.get(4, F(0)) ** 2) if D >= 3 else B(0.0)
        c3 = Rmb[3] * exactroot(tt.get(6, F(0)) ** 2 + tt.get(7, F(0)) ** 2) if D >= 5 else B(0.0)
        c_tot = c1 + c2 + c3
        check((h_cap - c0_h - 2 * c_tot).lower() > 0, "horiz tail")
        C_val = c0_v + 3 * c_tot
        p_val = C_val * C_val * tail_prod * (1 - C_val * tail_val).reciprocal()

        np.copyto(K_c, A5_c)
        K_rs = A5_rs.copy()
        abs_acc = A5_as.copy()
        for x, (Mc, Mrs, Mas, Mars) in zip(tr, Ap):
            xc = float(x.c)
            if xc != 0.0 or float(x.r) != 0.0:
                K_c += xc * Mc
                K_rs += abs(xc) * Mrs + float(x.r) * Mars
                abs_acc += abs(xc) * Mas
        rc = float(r_b.c)
        if rc != 0.0:
            K_c += rc * Sp_c
        ec = float(extra.c)
        if ec != 0.0:
            K_c += ec * G_c
        K_rs = (K_rs + abs(rc) * Sp_rs + float(r_b.r) * Sp_ars + abs(ec) * G_rs + float(extra.r) * G_ars
                + (12.0 * EPS) * (abs_acc + abs(rc) * Sp_as + abs(ec) * G_as)) * (1.0 + 16.0 * EPS) + pad_row

        charges = (c_tot, c2 + c3, c3)
        for q in range(3):
            cq = charges[q]
            cq_c, cq_r = float(cq.c), float(cq.r)
            if cq_c == 0.0 and cq_r == 0.0:
                continue
            ix = ixs[q]
            gc, grs, gas, gars = gks[q]
            K_c[np.ix_(ix, ix)] -= cq_c * gc
            K_rs[ix] += (cq_c * grs + cq_r * gars + (3.0 * EPS) * cq_c * gas) * (1.0 + 8.0 * EPS) + \
                EPS * np.sum(np.abs(K_c[ix]), axis=1)

        p_c, p_r = float(p_val.c), float(p_val.r)
        K_c[shell, shell] -= p_c
        K_rs[shell] += (p_r + EPS * (np.abs(K_c[shell, shell]) + abs(p_c))) * (1.0 + 4.0 * EPS) + PAD

        # margins are tried smallest first (each one valid on its own: K >= L L^T + gamma I with gamma > 0); a larger
        # one is used only if the factorisation, the a priori error bound or the Schur residual check fails
        done = False
        for i_m in range(len(MARGINS_X)):
            try:
                L, gamma = pd_factor_rowsum(K_c, K_rs, margins=MARGINS_X[i_m:i_m + 1])
                Z = solve_lower_blocked(L, TTH.c, bs=64)
                E_ball = TTH - B(L) @ B(Z)
                E_abs = np.abs(E_ball.c) + E_ball.r
                e_E_sq = float(np.sum(E_abs * E_abs)) * (1.0 + 1.0e-10) + 1.0e-100

                S_ball = B(Z).H @ B(Z)
                S_c = 0.5 * (S_ball.c + S_ball.c.T)
                W_cand = np.linalg.inv(S_c) * (1.0 / (1.0 + 4.0 * eps_cs))
                Y_cand = 0.5 * (W_cand + W_cand.T) - mu * np.eye(nd)
                Y_int = np.array([[round(float(val) * Y_SCALE) for val in row] for row in Y_cand], dtype=object)
                for i in range(nd):
                    for j_i in range(i + 1, nd):
                        Y_int[j_i, i] = Y_int[i, j_i]
                check(all(abs(v_) < 2 ** 53 for row in Y_int for v_ in row), "Y_int float64 exactness")

                W_ball = B(np.array(Y_int, dtype=float) * (2.0 ** -28)) + mu_I
                pd_factor(W_ball, margins=(2.0 ** -10, 2.0 ** -15, 2.0 ** -20, 2.0 ** -25))
                pd_factor(W_ball - eps_cs_b * (W_ball @ S_ball @ W_ball),
                          margins=(2.0 ** -24, 2.0 ** -28, 2.0 ** -32, 2.0 ** -36, 2.0 ** -40))
                W_abs = np.abs(W_ball.c) + W_ball.r
                W_fro_u = float(np.sqrt(np.sum(W_abs * W_abs))) * (1.0 + 1.0e-10)
                if not inv_eps_fac * e_E_sq * W_fro_u < gamma: continue
                bounds[t] = Y_int[:-1,:-1]; done = True; break

            except ArithmeticError:
                continue
        check(done, "node certification failed at every margin")


DOMAINS = {1: ([0], [1]), 3: ([0, -1, 0], [1, 1, 1]), 5: ([0, -1, 0, -1, -1], [1, 1, 1, 1, 1])}


def check_cover_tree(D, bounds, tree):
    """Moment cover of the D-dim domain (box DOMAINS[D] intersected with the closed unit ball) by the leaves of an
    explicit split tree. tree: string, DFS order over boxes meeting the ball: 'L' = leaf (Bernstein check),
    a digit q = split axis q into halves (lower half first). Boxes not meeting the ball are skipped (no token).
    Box: per-axis integer endpoints at per-axis dyadic depth. Returns the number of leaves."""
    lo0, hi0 = DOMAINS[D]
    bc = BoxChecker(D)
    pos = [0]
    leaves = [0]

    def meets_ball(lo, hi, dep):
        # nearest point of the box to the origin, exact rationals
        s = F(0)
        for l_, h_, d_ in zip(lo, hi, dep):
            q = max(0, l_, -h_)
            s += F(q * q, 4 ** d_)
        return s <= 1

    def visit(lo, hi, dep):
        if not meets_ball(lo, hi, dep):
            return
        check(pos[0] < len(tree), "cover tree truncated")
        tok = tree[pos[0]]; pos[0] += 1
        if tok == "L":
            dm = max(dep)
            div = 2 ** dm
            los = [l_ * 2 ** (dm - d_) for l_, d_ in zip(lo, dep)]
            his = [h_ * 2 ** (dm - d_) for h_, d_ in zip(hi, dep)]
            Ys = []
            for bits in bc.corners:
                v = tuple(F(h_ if b_ else l_, 2 ** d_) for b_, l_, h_, d_ in zip(bits, lo, hi, dep))
                check(v in bounds, "cover corner not certified")
                Ys.append(bounds[v])
            ok = bc.check(los, his, div, Ys)
            check(ok, "bernstein leaf failed")
            leaves[0] += 1
            return
        q = int(tok)
        check(0 <= q < D, "split axis")
        check(dep[q] < 40, "depth")
        lo2 = list(lo); hi2 = list(hi); dep2 = list(dep)
        lo2[q] *= 2; hi2[q] *= 2; dep2[q] += 1
        mid = lo2[q] + (hi2[q] - lo2[q]) // 2
        a_hi = list(hi2); a_hi[q] = mid
        b_lo = list(lo2); b_lo[q] = mid
        visit(lo2, a_hi, dep2)
        visit(b_lo, hi2, dep2)

    visit(list(lo0), list(hi0), [0] * D)
    check(pos[0] == len(tree), "cover tree has unused tokens")
    return leaves[0]


TIERS_X = TIERS


def verify_all_x(data, log=None):
    """Driver: inner basin (526 verify_basin), then each outer stage. Stage spec:
    {"row": [...], "D": 1|3|5 (default 3), "k3": optional, "nodes": [[pt, rho, shift, tier], ...], "tree": optional,
     "rhos": legacy 526 stage-2 endpoint form, "R_stage": optional integer R_j >= R at which the stage is certified}."""
    import sys, time
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    t0 = time.time()
    check(np.finfo(np.float64).eps == 2.0 ** -52)
    R = int(data["R"])
    check(R == 533, "R range")
    basin = data["basin"]
    H_basin = Forms(41, 9, 17)
    n_in = verify_basin(H_basin, R, basin)
    del H_basin
    log(f"Local region {basin['radius']} ({n_in} stress inequalities) {time.time() - t0:.2f}s")
    forms_tiers = [Forms(*spec) for spec in TIERS_X]
    chain = data["chain"]
    n_stages = len(chain)
    check(n_stages >= 4, "chain length")
    radius_f = F(basin["radius"])
    zero_b = B(0.0)
    count = 0
    k3_of = [spec.get("k3") for spec in chain]
    for idx, spec in enumerate(chain, 1):
        is_last = idx == n_stages
        prev_row = chain[idx - 2]["row"] if idx >= 2 else None
        # A stage may be certified at its own Reynolds number R_j >= R: its inequality then holds for every
        # r in (0, R_j], in particular for every r in (0, R] (README, "Evolution, functionals, and induction").
        R_j = int(spec.get("R_stage", R))
        check(R <= R_j <= 533, "stage Reynolds number out of range")
        if idx == 1:
            check(spec["row"][5:7] == [0, 0] and k3_of[0] is None, "stage 1 zero moments")
            H_use = forms_tiers[2]
            st = StageX(H_use, R_j, None, spec["row"])
            pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
            pd(reduce_form(st, st.A[5], B(R_j), zero_b, zero_b, zero_b))
            del st
            log(f"Stage 1 (no moments, R_j={R_j}): tail-reduced forms positive definite at r = 0 and r = R_j "
                f"({time.time() - t0:.2f}s)")
        elif "rhos" in spec:
            # legacy 526 stage-2 form: full PD at the endpoints x = 0, 1
            check(idx == 2 and spec["row"][6] == 0 and len(spec["rhos"]) == 2 and k3_of[1] is None, "stage 2 spec")
            H_use = forms_tiers[2]
            st_prev = StageX(H_use, R_j, None, prev_row)
            st = StageX(H_use, R_j, st_prev, spec["row"])
            pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
            for x, rho in zip((0, 1), spec["rhos"]):
                check(F(rho) >= 0)
                rb = rational(F(rho))
                mat = st.A[5] + st.A[1] * x + st_prev.S * rb
                charge = R_j * st.m[1] * st.bound[1] * x
                pd(reduce_form(st, mat, B(R_j), rb, charge, zero_b))
            del st, st_prev
        else:
            D = int(spec.get("D", 3))
            check(D in (1, 3, 5), "stage dimension")
            check((D == 5) == (k3_of[idx - 1] is not None), "k3 iff D=5")
            check(D != 1 or (spec["row"][6] == 0), "D=1 has no k=2 moment")
            by_tier = {0: [], 1: [], 2: []}
            for nd in spec["nodes"]:
                pt_s, rho_s, sh_s = nd[:3]
                t_id = nd[3] if len(nd) == 4 else 0
                check(t_id in (0, 1, 2), "tier id")
                by_tier[t_id].append((pt_s, rho_s, sh_s))
            bounds = {}
            diff_checked = False
            for t_id in (0, 1, 2):
                tnodes = by_tier[t_id]
                if not tnodes and (diff_checked or t_id < 2):
                    continue
                H_t = forms_tiers[t_id]
                light = PrevSummaryX(H_t, chain[idx - 3]["row"], k3_of[idx - 3]) if idx >= 3 else None
                st_prev = StageX(H_t, R_j, light, prev_row, k3=k3_of[idx - 2])
                st = StageX(H_t, R_j, st_prev, spec["row"], k3=k3_of[idx - 1])
                if is_last:
                    H_in_t = build_H_in(H_t, basin["modes"])
                    direct_entry(st, H_in_t, radius_f)
                    del H_in_t
                if not diff_checked:
                    pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
                    diff_checked = True
                if tnodes:
                    certify_nodes_x(st, st_prev, tnodes, bounds, D)
                del st, st_prev, light
            check(diff_checked, "diffusion check missing")
            if "tree" in spec:
                leaves = check_cover_tree(D, bounds, spec["tree"])
            else:
                raise ArithmeticError("explicit tree required")
            count += len(bounds)
            log(f"Stage {idx} ({'direct_entry' if is_last else 'absorb'}, D={D}, R_j={R_j}): {len(bounds)} nodes, {leaves} leaves, "
                f"tiers={[len(by_tier[k]) for k in (0, 1, 2)]} ({time.time() - t0:.2f}s)")
            del bounds
    log(f"Total {count} nodes verified in {time.time() - t0:.2f}s")
    return R

# ====================================================================================================
# Driver.
# ====================================================================================================
def main():
    data = json.loads(lzma.decompress(base64.b64decode(PAYLOAD)))
    R = verify_all_x(data)
    print(json.dumps({"interval": ["0", str(F(1, R))]}))

PAYLOAD = """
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
"""

if __name__ == "__main__":
    main()
