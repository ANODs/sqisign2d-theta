#!/usr/bin/env python3
"""
Independent Python reference & cross-check oracle for `sqisign2d-theta`
(NIST SQIsign Round 2 p248_5 = 5*2^248 - 1 & Round 3 p324_3 = 3*2^324 - 1).

Verifies end-to-end DMPR (ASIACRYPT 2024) level-2 theta (2,2)-isogeny chains via Kani's Lemma:
  E0 x E3  --[zero-I gluing + (e-1) generic (2,2)-steps + D12 splitting]-->  E0 x E3
for e = 8, 16, 124 (NIST R2 L1) and e = 8, 16, 162 (NIST R3 L1).
"""
import time


class Fp2:
    __slots__ = ("re", "im")
    p = 0

    def __init__(self, re, im=0):
        p = Fp2.p
        self.re = re % p
        self.im = im % p

    def __add__(self, o):
        return Fp2(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return Fp2(self.re - o.re, self.im - o.im)

    def __neg__(self):
        return Fp2(-self.re, -self.im)

    def __mul__(self, o):
        return Fp2(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def sqr(self):
        return Fp2((self.re - self.im) * (self.re + self.im), 2 * self.re * self.im)

    def inv(self):
        p = Fp2.p
        n = (self.re * self.re + self.im * self.im) % p
        ni = pow(n, p - 2, p)
        return Fp2(self.re * ni, -self.im * ni)

    def __truediv__(self, o):
        return self * o.inv()

    def is_zero(self):
        return self.re == 0 and self.im == 0

    def __eq__(self, o):
        return self.re == o.re and self.im == o.im

    def sqrt(self):
        p = Fp2.p
        if self.is_zero():
            return Fp2(0, 0)
        n = (self.re * self.re + self.im * self.im) % p
        delta = pow(n, (p + 1) // 4, p)
        if (delta * delta) % p != n:
            return None
        inv2 = (p + 1) // 2
        t = ((self.re + delta) * inv2) % p
        if t == 0:
            t = ((self.re - delta) * inv2) % p
        s = pow(t, (p - 3) // 4, p)
        if (s * s * t) % p == 1:
            res = Fp2(t * s, (self.im * inv2) * s)
        else:
            res = Fp2((self.im * inv2) * s, -t * s)
        return res if res.sqr() == self else None


def ec_dbl(A, P):
    if P is None:
        return None
    x1, y1 = P
    if y1.is_zero():
        return None
    lam = (Fp2(3) * x1.sqr() + Fp2(2) * A * x1 + Fp2(1)) / (Fp2(2) * y1)
    x3 = lam.sqr() - A - Fp2(2) * x1
    y3 = lam * (x1 - x3) - y1
    return (x3, y3)


def ec_add(A, P, Q):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        return None if y1 == -y2 else ec_dbl(A, P)
    lam = (y2 - y1) / (x2 - x1)
    x3 = lam.sqr() - A - x1 - x2
    y3 = lam * (x1 - x3) - y1
    return (x3, y3)


def ec_neg(P):
    return None if P is None else (P[0], -P[1])


def ec_mul(A, k, P):
    if k < 0:
        return ec_mul(A, -k, ec_neg(P))
    R, Q = None, P
    while k > 0:
        if k & 1:
            R = ec_add(A, R, Q)
        Q = ec_dbl(A, Q)
        k >>= 1
    return R


def ec_j_inv(A):
    A2 = A.sqr()
    t = A2 - Fp2(3)
    return (Fp2(256) * t * t.sqr()) / (A2 - Fp2(4))


def find_3_isogeny_from_E0(p):
    s3 = Fp2(3).sqrt()
    x0_sq = (Fp2(-3) + Fp2(2) * s3) / Fp2(3)
    x0 = x0_sq.sqrt()
    if x0 is None:
        x0_sq = (Fp2(-3) - Fp2(2) * s3) / Fp2(3)
        x0 = x0_sq.sqrt()
    v = Fp2(6) * x0_sq + Fp2(2)
    u = Fp2(4) * (x0 * x0_sq + x0)
    A4 = Fp2(1) - Fp2(5) * v
    r = -v / x0 + u / x0_sq
    B_coeff = Fp2(3) * r.sqr() + A4
    s = B_coeff.sqrt()
    ss = s.sqrt()
    if ss is None:
        s = -s
        ss = s.sqrt()
    A3 = (Fp2(3) * r) / s
    s_inv = s.inv()
    s32_inv = (s * ss).inv()

    def tau3(P):
        if P is None:
            return None
        x, y = P
        dx = x - x0
        if dx.is_zero():
            return None
        dx_inv = dx.inv()
        dx_inv2 = dx_inv.sqr()
        X = x + v * dx_inv + u * dx_inv2
        Y = y * (Fp2(1) - v * dx_inv2 - Fp2(2) * u * dx_inv * dx_inv2)
        return ((X - r) * s_inv, Y * s32_inv)

    return A3, tau3


def find_2e_basis_E0(p, f, e):
    c = (p + 1) >> f
    cof = c * (1 << (f - e))
    A0 = Fp2(0)
    pts, t2_seen = [], set()
    x_re = 2
    while len(pts) < 2:
        for im in range(8):
            x = Fp2(x_re, im)
            y = (x * x.sqr() + x).sqrt()
            if y is None:
                continue
            P = ec_mul(A0, cof, (x, y))
            if P is None:
                continue
            T = P
            for _ in range(e - 1):
                T = ec_dbl(A0, T)
            if T is None:
                continue
            key = (T[0].re, T[0].im)
            if key not in t2_seen:
                t2_seen.add(key)
                pts.append(P)
                break
        x_re += 1
    return pts[0], pts[1]


def hadamard(P):
    x0, x1, x2, x3 = P
    t0, t1, t2, t3 = x0 + x1, x0 - x1, x2 + x3, x2 - x3
    return (t0 + t2, t1 + t3, t0 - t2, t1 - t3)


def squared(P):
    return (P[0].sqr(), P[1].sqr(), P[2].sqr(), P[3].sqr())


def to_squared_theta(P):
    return hadamard(squared(P))


def proj_inv4(v):
    a, b, c, d = v
    ab, cd = a * b, c * d
    return (b * cd, a * cd, d * ab, c * ab)


def mul4(u, v):
    return (u[0] * v[0], u[1] * v[1], u[2] * v[2], u[3] * v[3])


def theta_double_precomp(O):
    return (proj_inv4(O), proj_inv4(to_squared_theta(O)))


def theta_double(pre, P):
    null_inv, dual_inv = pre
    S = to_squared_theta(P)
    return mul4(hadamard(mul4(squared(S), dual_inv)), null_inv)


def theta_double_iter(pre, P, n):
    for _ in range(n):
        P = theta_double(pre, P)
    return P


def M_sign_glue(x):
    return (x[0] + x[3], x[0] - x[3], x[1] + x[2], x[2] - x[1])


def S1_swap(x):
    return (x[1], x[0], x[3], x[2])


def S2_swap(x):
    return (x[2], x[3], x[0], x[1])


def verify_kani_chain(name, p, f, e, a_int, b_int, c_int):
    t0 = time.time()
    Fp2.p = p
    I = Fp2(0, 1)
    A0 = Fp2(0)
    A3, tau3 = find_3_isogeny_from_E0(p)
    j0, j3 = ec_j_inv(A0), ec_j_inv(A3)

    def iota_E0(Pt):
        return None if Pt is None else (-Pt[0], I * Pt[1])

    def apply_alpha(Pt):
        return ec_add(A0, ec_mul(A0, a_int, Pt), ec_mul(A0, b_int, iota_E0(Pt)))

    def apply_beta(Pt):
        return ec_mul(A3, c_int, tau3(Pt))

    def prod_mul(k, Pt):
        return (ec_mul(A0, k, Pt[0]), ec_mul(A3, k, Pt[1]))

    def prod_add(Pt1, Pt2):
        return (ec_add(A0, Pt1[0], Pt2[0]), ec_add(A3, Pt1[1], Pt2[1]))

    P, Q = find_2e_basis_E0(p, f, e + 2)
    K1 = (apply_alpha(P), ec_neg(apply_beta(P)))
    K2 = (apply_alpha(Q), ec_neg(apply_beta(Q)))
    if prod_mul(1 << (e + 1), K1)[0][0].is_zero():
        K1, K2 = K2, K1
    elif not prod_mul(1 << (e + 1), K2)[0][0].is_zero():
        K2 = prod_add(K1, K2)

    K1_2 = prod_mul(1 << (e + 1), K1)
    a1 = ((K1_2[0][0] - Fp2(1)) / (K1_2[0][0] + Fp2(1))).sqrt()
    a2 = ((K1_2[1][0] - Fp2(1)) / (K1_2[1][0] + Fp2(1))).sqrt()

    def map1(Pt):
        return (a1, Fp2(1)) if Pt is None else (a1 * (Pt[0] + Fp2(1)), Pt[0] - Fp2(1))

    def map2(Pt):
        return (a2, Fp2(1)) if Pt is None else (a2 * (Pt[0] + Fp2(1)), Pt[0] - Fp2(1))

    def prod_theta(Pt):
        u0, u1 = map1(Pt[0])
        v0, v1 = map2(Pt[1])
        return (u0 * v0, u0 * v1, u1 * v0, u1 * v1)

    T1_8 = prod_mul(1 << (e - 1), K1)
    T2_8 = prod_mul(1 << (e - 1), K2)
    T1_4 = prod_mul(2, T1_8)
    A_0, B_0, C_0, D_0 = to_squared_theta(M_sign_glue(prod_theta((None, None))))
    assert D_0.is_zero()
    u = to_squared_theta(M_sign_glue(prod_theta(T1_8)))
    v = to_squared_theta(M_sign_glue(prod_theta(T2_8)))
    su = Fp2(1) if u[0].sqr() * B_0 == u[1].sqr() * A_0 else Fp2(-1)
    sv = Fp2(1) if v[0].sqr() * C_0 == v[2].sqr() * A_0 else Fp2(-1)
    Ag, Bg, Cg = u[0] * v[0], u[1] * v[0], u[0] * v[2]

    def eval_glue(Pt):
        q = to_squared_theta(M_sign_glue(prod_theta(Pt)))
        qb = to_squared_theta(M_sign_glue(prod_theta(prod_add(Pt, T1_4))))
        a0 = q[0] * Bg * Cg * qb[1]
        a1_c = su * q[1] * Ag * Cg * qb[1]
        a2_c = sv * q[2] * Ag * Bg * qb[1]
        a3 = (su * sv) * q[0] * Bg.sqr() * qb[2]
        return hadamard((a0, a1_c, a2_c, a3))

    O_cur = hadamard((Ag, Bg, Cg, Fp2(0)))
    stack = [(0, eval_glue(K1), eval_glue(K2))]
    for step in range(2, e + 1):
        target = e - step
        pre = theta_double_precomp(O_cur)
        while stack[-1][0] < target:
            pos, q1, q2 = stack[-1]
            d_cnt = (target - pos + 1) // 2
            stack.append((pos + d_cnt, theta_double_iter(pre, q1, d_cnt), theta_double_iter(pre, q2, d_cnt)))
        _, T1, T2 = stack.pop()
        uu, vv = to_squared_theta(T1), to_squared_theta(T2)
        Ac, Bc, Cc, Dc = to_squared_theta(O_cur)
        if uu[0].sqr() * Bc != uu[1].sqr() * Ac:
            O_cur = S1_swap(O_cur)
            stack = [(pos, S1_swap(q1), S1_swap(q2)) for pos, q1, q2 in stack]
            T1, T2 = S1_swap(T1), S1_swap(T2)
            uu, vv = to_squared_theta(T1), to_squared_theta(T2)
            Ac, Bc, Cc, Dc = to_squared_theta(O_cur)
        if vv[0].sqr() * Cc != vv[2].sqr() * Ac:
            O_cur = S2_swap(O_cur)
            stack = [(pos, S2_swap(q1), S2_swap(q2)) for pos, q1, q2 in stack]
            T1, T2 = S2_swap(T1), S2_swap(T2)
            uu, vv = to_squared_theta(T1), to_squared_theta(T2)
            Ac, Bc, Cc, Dc = to_squared_theta(O_cur)
        dn = (uu[0] * uu[2] * vv[0], uu[1] * uu[2] * vv[0], uu[0] * uu[2] * vv[2], uu[0] * uu[3] * vv[2])
        assert dn[0].sqr() * Bc == dn[1].sqr() * Ac
        assert dn[0].sqr() * Cc == dn[2].sqr() * Ac
        assert dn[0].sqr() * Dc == dn[3].sqr() * Ac
        inv_dn = proj_inv4(dn)
        O_cur = hadamard(dn)
        stack = [(pos, hadamard(mul4(to_squared_theta(q1), inv_dn)),
                       hadamard(mul4(to_squared_theta(q2), inv_dn))) for pos, q1, q2 in stack]

    Ot = (O_cur[0], O_cur[1], O_cur[2], -O_cur[3])  # D12
    assert (Ot[0] * Ot[3] - Ot[1] * Ot[2]).is_zero()
    r1, r2 = Ot[0] / Ot[2], Ot[0] / Ot[1]
    A1_f = Fp2(2) * (r1.sqr().sqr() + Fp2(1)) / (r1.sqr().sqr() - Fp2(1))
    A2_f = Fp2(2) * (r2.sqr().sqr() + Fp2(1)) / (r2.sqr().sqr() - Fp2(1))
    j1_f, j2_f = ec_j_inv(A1_f), ec_j_inv(A2_f)
    assert (j1_f == j0 and j2_f == j3) or (j1_f == j3 and j2_f == j0)
    print(f"  [PASS] Python oracle {name} e={e:3d} ({time.time() - t0:.2f}s) -> exact E0 x E3 split!")


if __name__ == "__main__":
    p248 = 5 * (1 << 248) - 1
    p324 = 3 * (1 << 324) - 1
    verify_kani_chain("p248_5 (NIST R2 L1)", p248, 248, 8, 15, 2, 3)
    verify_kani_chain("p248_5 (NIST R2 L1)", p248, 248, 16, 238, 93, 9)
    verify_kani_chain("p248_5 (NIST R2 L1)", p248, 248, 124, 4126901867800810990, 2058234414759609333, 97)
    verify_kani_chain("p324_3 (NIST R3 L1)", p324, 324, 8, 15, 2, 3)
    verify_kani_chain("p324_3 (NIST R3 L1)", p324, 324, 16, 238, 93, 9)
    verify_kani_chain("p324_3 (NIST R3 L1)", p324, 324, 162, 2281432240862395691922786, 800670643696394929648085, 31)
    print("ALL 6 PYTHON ORACLE CHECKS PASSED!")
