"""Candidate certified enclosure for 2-D Couette flow at L=1659/1000: [0,1/531].

Adapted under Apache-2.0 from laurilehtinen #383236, MarcinSiennicki #355265,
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


def paired_budget(H,R,delta,lo,hi,radius,occupation,B_Re,stress,turned,sups,etas,ws,alphas,sigmas,shares,gaps):
    # In units |C_i|/sigma_i, charge two disjoint pairs. For each, one
    # common phase is free by translation. All second-mode phases remain.
    pairlist=((1,3),(2,4)); n=0
    for (a,b),g in zip(pairlist,gaps):
        check(F(0)<=g<=min(min(shares[a]),min(shares[b])), 'gap domain')
        if not g: continue
        f=[x+y-g for x,y in zip(shares[a],shares[b])]
        check(min(f)>0)
        alpha=alphas[a]+alphas[b]
        base=rational(alpha)*occupation
        base.r=base.r.copy()
        for k in range(H.K+1):
            ix=H.ids[k]
            patch(base,ix,ix,rational(f[min(4,k)])*B_Re[np.ix_(ix,ix)])
        base=base+rational(1/sigmas[a])*stress[a]
        for x,y in circumscribed():
            row=base+rational(x/sigmas[b])*stress[b]+rational(y/sigmas[b])*turned[b]
            cost=rational(1/sigmas[a])*sups[a]+exactroot(x*x+y*y)*rational(1/sigmas[b])*sups[b]
            # p=2 charges both retained boundary blocks, harmlessly overcharging p=1.
            pd(close_tails_basin(H,R,row,2,cost,delta+alpha*lo/min(f),f))
            n+=1
    for j in range(5):
        for ends in itertools.product((0,1), repeat=2):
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
            check(len(gaps)==2)
            n_checks+=paired_budget(H,R_val,delta,lo_c,hi_c,radius,occupation,B_Re,stress_g,turned,sups,etas,ws,alphas,sigmas,shares,gaps)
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
    check(R == 531, "R range")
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
