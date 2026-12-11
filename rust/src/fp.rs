//! Specialized constant-time prime-field arithmetic for NIST SQIsign primes p = c * 2^f - 1:
//!   - `Fp248`: NIST SQIsign Round 2 Level I, p = 5 * 2^248 - 1 (251-bit, 4 u64 limbs)
//!   - `Fp324`: NIST SQIsign Round 3 Level I (2026), p = 3 * 2^324 - 1 (326-bit, 6 u64 limbs)
//!
//! Key optimization: Because p = M_top * 2^(64*(N-1)) - 1, Montgomery reduction has p_inv = 1 mod 2^64
//! and all low N-1 limbs of p equal 0xFFFF_FFFF_FFFF_FFFF, eliminating N*(N-1) 64x64->128 multiplications!
//! Furthermore, since p = 3 mod 4, a single short addition chain computes x^((p-3)/4), powering both
//! branchless inversion-free Fp2::sqrt and branchless constant-time Fp::inv (via x^(p-2) = x^(4*((p-3)/4)+1)).

use crate::ct::{ct_is_zero_u64, ct_select_u64, Choice};

pub trait FpField: Copy + Clone + Eq + PartialEq + core::fmt::Debug {
    const NAME: &'static str;
    const PRIME_BITS: usize;
    const COFACTOR_C: u64;
    const TWO_ADICITY_F: usize;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_u64(v: u64) -> Self;
    fn from_i64(v: i64) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn neg(self) -> Self;
    fn dbl(self) -> Self;
    fn half(self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn sqr(self) -> Self;
    /// Constant-time x^((p - 3) / 4) via shortest addition chain.
    fn pow_pm3_div4(self) -> Self;
    /// Constant-time x^((p + 1) / 4) = x * x^((p - 3) / 4).
    #[inline(always)]
    fn pow_pp1_div4(self) -> Self {
        self.mul(self.pow_pm3_div4())
    }
    /// Constant-time Fermat inverse x^(p - 2) = (x^((p-3)/4))^4 * x (0 -> 0).
    #[inline(always)]
    fn inv(self) -> Self {
        let t = self.pow_pm3_div4();
        t.sqr().sqr().mul(self)
    }
    fn ct_is_zero(self) -> Choice;
    fn ct_eq(self, rhs: Self) -> Choice;
    fn ct_select(c: Choice, a: Self, b: Self) -> Self;
    fn ct_cneg(self, c: Choice) -> Self {
        Self::ct_select(c, self.neg(), self)
    }
    fn ct_cswap(c: Choice, a: &mut Self, b: &mut Self) {
        let na = Self::ct_select(c, *b, *a);
        let nb = Self::ct_select(c, *a, *b);
        *a = na;
        *b = nb;
    }
    fn is_zero(self) -> bool {
        self.ct_is_zero().is_true()
    }
    fn to_canonical_u64_low(self) -> u64;
}

// ============================================================================
// Fp248: NIST SQIsign Round 2 Level I — p = 5 * 2^248 - 1 (4 u64 limbs)
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fp248(pub [u64; 4]);

impl Fp248 {
    pub const P: [u64; 4] = [
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x04ff_ffff_ffff_ffff,
    ];
    /// p = M_TOP * 2^192 - 1
    const M_TOP: u64 = 0x0500_0000_0000_0000;
    /// R mod p = 2^256 mod p (Montgomery representation of 1)
    const R_MOD_P: [u64; 4] = [0x33, 0, 0, 0x0100_0000_0000_0000];
    /// R^2 mod p (for entering Montgomery domain)
    const R2_MOD_P: [u64; 4] = [
        0x3333_3333_3333_3d70,
        0x3333_3333_3333_3333,
        0x3333_3333_3333_3333,
        0x0333_3333_3333_3333,
    ];

    #[inline(always)]
    fn sub_p_if_ge(a: [u64; 4]) -> [u64; 4] {
        let (d0, b0) = a[0].overflowing_sub(Self::P[0]);
        let (d1, b1a) = a[1].overflowing_sub(Self::P[1]);
        let (d1, b1b) = d1.overflowing_sub(b0 as u64);
        let b1 = b1a | b1b;
        let (d2, b2a) = a[2].overflowing_sub(Self::P[2]);
        let (d2, b2b) = d2.overflowing_sub(b1 as u64);
        let b2 = b2a | b2b;
        let (d3, b3a) = a[3].overflowing_sub(Self::P[3]);
        let (d3, b3b) = d3.overflowing_sub(b2 as u64);
        let borrow = b3a | b3b;
        let use_sub = Choice::from_u8((!borrow) as u8);
        [
            ct_select_u64(use_sub, d0, a[0]),
            ct_select_u64(use_sub, d1, a[1]),
            ct_select_u64(use_sub, d2, a[2]),
            ct_select_u64(use_sub, d3, a[3]),
        ]
    }

    /// Specialized Montgomery reduction exploiting p = M_TOP * 2^192 - 1:
    /// Only 4 `q * M_TOP` products instead of 16 generic CIOS multiplies!
    #[inline]
    fn mont_reduce(mut t: [u64; 8]) -> Self {
        let mut carry_hi: u64 = 0;
        let mut i = 0;
        while i < 4 {
            let q = t[i] as u128;
            // Subtract q at limb i (cancels t[i] to 0) and add q * M_TOP at limb i+3
            let prod = q * (Self::M_TOP as u128);
            let lo = prod as u64;
            let hi = (prod >> 64) as u64;

            let (s0, c0) = t[i + 3].overflowing_add(lo);
            t[i + 3] = s0;
            let mut c = hi as u128 + c0 as u128;
            let mut j = i + 4;
            while j < 8 {
                let s = (t[j] as u128) + c;
                t[j] = s as u64;
                c = s >> 64;
                j += 1;
            }
            carry_hi = carry_hi.wrapping_add(c as u64);
            i += 1;
        }
        // Result is in t[4..8] with carry_hi in {0, 1}; since T < p^2 < R*p, t[4..8] < 2*p and carry_hi == 0.
        debug_assert!(carry_hi == 0);
        Self(Self::sub_p_if_ge([t[4], t[5], t[6], t[7]]))
    }

    #[inline]
    fn mul_wide(a: [u64; 4], b: [u64; 4]) -> [u64; 8] {
        let mut t = [0u64; 8];
        let mut i = 0;
        while i < 4 {
            let ai = a[i] as u128;
            let mut c: u128 = 0;
            let mut j = 0;
            while j < 4 {
                let p = ai * (b[j] as u128) + (t[i + j] as u128) + c;
                t[i + j] = p as u64;
                c = p >> 64;
                j += 1;
            }
            t[i + 4] = c as u64;
            i += 1;
        }
        t
    }

    #[inline(never)]
    fn sqr_n(mut self, n: usize) -> Self {
        let mut i = 0;
        while i < n {
            self = self.sqr();
            i += 1;
        }
        self
    }

    pub fn to_canonical(self) -> [u64; 4] {
        Self::mont_reduce([self.0[0], self.0[1], self.0[2], self.0[3], 0, 0, 0, 0]).0
    }
}

impl FpField for Fp248 {
    const NAME: &'static str = "p248_5 (NIST R2 L1, 5*2^248 - 1)";
    const PRIME_BITS: usize = 251;
    const COFACTOR_C: u64 = 5;
    const TWO_ADICITY_F: usize = 248;

    #[inline(always)]
    fn zero() -> Self {
        Self([0; 4])
    }

    #[inline(always)]
    fn one() -> Self {
        Self(Self::R_MOD_P)
    }

    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        Self::mont_reduce(Self::mul_wide([v, 0, 0, 0], Self::R2_MOD_P))
    }

    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        if v >= 0 {
            Self::from_u64(v as u64)
        } else {
            Self::from_u64(v.unsigned_abs()).neg()
        }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // Since p < 2^251, a + b < 2^252 < 2^256 (zero top overflow!).
        let (s0, c0) = self.0[0].overflowing_add(rhs.0[0]);
        let (s1, c1a) = self.0[1].overflowing_add(rhs.0[1]);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        let (s2, c2a) = self.0[2].overflowing_add(rhs.0[2]);
        let (s2, c2b) = s2.overflowing_add((c1a | c1b) as u64);
        let s3 = self.0[3].wrapping_add(rhs.0[3]).wrapping_add((c2a | c2b) as u64);
        Self(Self::sub_p_if_ge([s0, s1, s2, s3]))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let (d0, b0) = self.0[0].overflowing_sub(rhs.0[0]);
        let (d1, b1a) = self.0[1].overflowing_sub(rhs.0[1]);
        let (d1, b1b) = d1.overflowing_sub(b0 as u64);
        let (d2, b2a) = self.0[2].overflowing_sub(rhs.0[2]);
        let (d2, b2b) = d2.overflowing_sub((b1a | b1b) as u64);
        let (d3, b3a) = self.0[3].overflowing_sub(rhs.0[3]);
        let (d3, b3b) = d3.overflowing_sub((b2a | b2b) as u64);
        let mask = Choice::from_u8((b3a | b3b) as u8).0;
        let (s0, c0) = d0.overflowing_add(Self::P[0] & mask);
        let (s1, c1a) = d1.overflowing_add(Self::P[1] & mask);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        let (s2, c2a) = d2.overflowing_add(Self::P[2] & mask);
        let (s2, c2b) = s2.overflowing_add((c1a | c1b) as u64);
        let s3 = d3.wrapping_add(Self::P[3] & mask).wrapping_add((c2a | c2b) as u64);
        Self([s0, s1, s2, s3])
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self::zero().sub(self)
    }

    #[inline(always)]
    fn dbl(self) -> Self {
        self.add(self)
    }

    #[inline(always)]
    fn half(self) -> Self {
        // Constant-time division by 2: if odd, add p then shift right by 1.
        let odd = Choice::from_u8((self.0[0] & 1) as u8).0;
        let (s0, c0) = self.0[0].overflowing_add(Self::P[0] & odd);
        let (s1, c1a) = self.0[1].overflowing_add(Self::P[1] & odd);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        let (s2, c2a) = self.0[2].overflowing_add(Self::P[2] & odd);
        let (s2, c2b) = s2.overflowing_add((c1a | c1b) as u64);
        let s3 = self.0[3].wrapping_add(Self::P[3] & odd).wrapping_add((c2a | c2b) as u64);
        Self([
            (s0 >> 1) | (s1 << 63),
            (s1 >> 1) | (s2 << 63),
            (s2 >> 1) | (s3 << 63),
            s3 >> 1,
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mont_reduce(Self::mul_wide(self.0, rhs.0))
    }

    #[inline]
    fn sqr(self) -> Self {
        Self::mont_reduce(Self::mul_wide(self.0, self.0))
    }

    /// Optimal addition chain for (p248_5 - 3)/4 = 5*2^246 - 1 = 0x13 * 2^244 + (2^244 - 1).
    /// Total cost: 248 squarings + 12 multiplications (zero secret branches).
    fn pow_pm3_div4(self) -> Self {
        let x1 = self;
        let x2 = x1.sqr().mul(x1);       // 2^2 - 1 = 3
        let x4 = x2.sqr_n(2).mul(x2);    // 2^4 - 1 = 15
        let x8 = x4.sqr_n(4).mul(x4);    // 2^8 - 1
        let x16 = x8.sqr_n(8).mul(x8);   // 2^16 - 1
        let x32 = x16.sqr_n(16).mul(x16);// 2^32 - 1
        let x64 = x32.sqr_n(32).mul(x32);// 2^64 - 1
        let x128 = x64.sqr_n(64).mul(x64);// 2^128 - 1

        // Build x^(0x13) = x^19 = x^16 * x^3 = (x^1 -> 4 sqr) * x2
        let mut r = x1.sqr_n(4).mul(x2); // 19 = 0x13
        // Append 244 ones: 244 = 128 + 64 + 32 + 16 + 4
        r = r.sqr_n(128).mul(x128);
        r = r.sqr_n(64).mul(x64);
        r = r.sqr_n(32).mul(x32);
        r = r.sqr_n(16).mul(x16);
        r = r.sqr_n(4).mul(x4);
        r
    }

    #[inline(always)]
    fn ct_is_zero(self) -> Choice {
        ct_is_zero_u64(self.0[0] | self.0[1] | self.0[2] | self.0[3])
    }

    #[inline(always)]
    fn ct_eq(self, rhs: Self) -> Choice {
        ct_is_zero_u64(
            (self.0[0] ^ rhs.0[0])
                | (self.0[1] ^ rhs.0[1])
                | (self.0[2] ^ rhs.0[2])
                | (self.0[3] ^ rhs.0[3]),
        )
    }

    #[inline(always)]
    fn ct_select(c: Choice, a: Self, b: Self) -> Self {
        Self([
            ct_select_u64(c, a.0[0], b.0[0]),
            ct_select_u64(c, a.0[1], b.0[1]),
            ct_select_u64(c, a.0[2], b.0[2]),
            ct_select_u64(c, a.0[3], b.0[3]),
        ])
    }

    fn to_canonical_u64_low(self) -> u64 {
        self.to_canonical()[0]
    }
}

// ============================================================================
// Fp324: NIST SQIsign Round 3 Level I (2026) — p = 3 * 2^324 - 1 (6 u64 limbs)
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fp324(pub [u64; 6]);

impl Fp324 {
    pub const P: [u64; 6] = [
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x2f,
    ];
    /// p = 48 * 2^320 - 1 (tiny 6-bit M_TOP = 0x30!)
    const M_TOP: u64 = 0x30;
    const R_MOD_P: [u64; 6] = [0x0555_5555_5555_5555, 0, 0, 0, 0, 0x10];
    const R2_MOD_P: [u64; 6] = [
        0xc71c_71c7_1c71_c71c,
        0x5571_c71c_71c7_1c71,
        0x5555_5555_5555_5555,
        0x5555_5555_5555_5555,
        0x5555_5555_5555_5555,
        0x15,
    ];

    #[inline(always)]
    fn sub_p_if_ge(a: [u64; 6]) -> [u64; 6] {
        let mut d = [0u64; 6];
        let mut borrow = false;
        let mut i = 0;
        while i < 6 {
            let (di, b1) = a[i].overflowing_sub(Self::P[i]);
            let (di, b2) = di.overflowing_sub(borrow as u64);
            d[i] = di;
            borrow = b1 | b2;
            i += 1;
        }
        let use_sub = Choice::from_u8((!borrow) as u8);
        [
            ct_select_u64(use_sub, d[0], a[0]),
            ct_select_u64(use_sub, d[1], a[1]),
            ct_select_u64(use_sub, d[2], a[2]),
            ct_select_u64(use_sub, d[3], a[3]),
            ct_select_u64(use_sub, d[4], a[4]),
            ct_select_u64(use_sub, d[5], a[5]),
        ]
    }

    /// Ultra-fast specialized Montgomery reduction for p324_3 = 48 * 2^320 - 1:
    /// Only 6 tiny multiplies `q * 48` instead of 36 generic 64x64->128 multiplies!
    #[inline]
    fn mont_reduce(mut t: [u64; 12]) -> Self {
        let mut i = 0;
        while i < 6 {
            let q = t[i] as u128;
            let prod = q * (Self::M_TOP as u128);
            let lo = prod as u64;
            let hi = (prod >> 64) as u64;

            let (s0, c0) = t[i + 5].overflowing_add(lo);
            t[i + 5] = s0;
            let mut c = (hi as u128) + (c0 as u128);
            let mut j = i + 6;
            while j < 12 {
                let s = (t[j] as u128) + c;
                t[j] = s as u64;
                c = s >> 64;
                j += 1;
            }
            i += 1;
        }
        Self(Self::sub_p_if_ge([t[6], t[7], t[8], t[9], t[10], t[11]]))
    }

    #[inline]
    fn mul_wide(a: [u64; 6], b: [u64; 6]) -> [u64; 12] {
        let mut t = [0u64; 12];
        let mut i = 0;
        while i < 6 {
            let ai = a[i] as u128;
            let mut c: u128 = 0;
            let mut j = 0;
            while j < 6 {
                let p = ai * (b[j] as u128) + (t[i + j] as u128) + c;
                t[i + j] = p as u64;
                c = p >> 64;
                j += 1;
            }
            t[i + 6] = c as u64;
            i += 1;
        }
        t
    }

    #[inline(never)]
    fn sqr_n(mut self, n: usize) -> Self {
        let mut i = 0;
        while i < n {
            self = self.sqr();
            i += 1;
        }
        self
    }

    pub fn to_canonical(self) -> [u64; 6] {
        Self::mont_reduce([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], 0, 0, 0, 0, 0, 0,
        ])
        .0
    }
}

impl FpField for Fp324 {
    const NAME: &'static str = "p324_3 (NIST R3 L1, 3*2^324 - 1)";
    const PRIME_BITS: usize = 326;
    const COFACTOR_C: u64 = 3;
    const TWO_ADICITY_F: usize = 324;

    #[inline(always)]
    fn zero() -> Self {
        Self([0; 6])
    }

    #[inline(always)]
    fn one() -> Self {
        Self(Self::R_MOD_P)
    }

    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        Self::mont_reduce(Self::mul_wide([v, 0, 0, 0, 0, 0], Self::R2_MOD_P))
    }

    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        if v >= 0 {
            Self::from_u64(v as u64)
        } else {
            Self::from_u64(v.unsigned_abs()).neg()
        }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // Since p < 2^326, a + b < 2^327 << 2^384 (zero top overflow).
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(Self::sub_p_if_ge(s))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut d = [0u64; 6];
        let mut b = false;
        let mut i = 0;
        while i < 6 {
            let (di, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (di, b2) = di.overflowing_sub(b as u64);
            d[i] = di;
            b = b1 | b2;
            i += 1;
        }
        let mask = Choice::from_u8(b as u8).0;
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = d[i].overflowing_add(Self::P[i] & mask);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(s)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self::zero().sub(self)
    }

    #[inline(always)]
    fn dbl(self) -> Self {
        self.add(self)
    }

    #[inline(always)]
    fn half(self) -> Self {
        let odd = Choice::from_u8((self.0[0] & 1) as u8).0;
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = self.0[i].overflowing_add(Self::P[i] & odd);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self([
            (s[0] >> 1) | (s[1] << 63),
            (s[1] >> 1) | (s[2] << 63),
            (s[2] >> 1) | (s[3] << 63),
            (s[3] >> 1) | (s[4] << 63),
            (s[4] >> 1) | (s[5] << 63),
            s[5] >> 1,
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mont_reduce(Self::mul_wide(self.0, rhs.0))
    }

    #[inline]
    fn sqr(self) -> Self {
        Self::mont_reduce(Self::mul_wide(self.0, self.0))
    }

    /// Optimal addition chain for (p324_3 - 3)/4 = 3*2^322 - 1 = 0xb * 2^320 + (2^320 - 1).
    /// Total cost: 323 squarings + 11 multiplications (zero secret branches).
    fn pow_pm3_div4(self) -> Self {
        let x1 = self;
        let x2 = x1.sqr().mul(x1);        // 2^2 - 1 = 3
        let x4 = x2.sqr_n(2).mul(x2);     // 2^4 - 1 = 15
        let x8 = x4.sqr_n(4).mul(x4);     // 2^8 - 1
        let x16 = x8.sqr_n(8).mul(x8);    // 2^16 - 1
        let x32 = x16.sqr_n(16).mul(x16); // 2^32 - 1
        let x64 = x32.sqr_n(32).mul(x32); // 2^64 - 1
        let x128 = x64.sqr_n(64).mul(x64);// 2^128 - 1
        let x256 = x128.sqr_n(128).mul(x128); // 2^256 - 1

        // 0xb = 11 = 8 + 3 = x^8 * x^3
        let mut r = x1.sqr_n(3).mul(x2);
        // Append 320 ones: 320 = 256 + 64
        r = r.sqr_n(256).mul(x256);
        r = r.sqr_n(64).mul(x64);
        r
    }

    #[inline(always)]
    fn ct_is_zero(self) -> Choice {
        ct_is_zero_u64(
            self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4] | self.0[5],
        )
    }

    #[inline(always)]
    fn ct_eq(self, rhs: Self) -> Choice {
        ct_is_zero_u64(
            (self.0[0] ^ rhs.0[0])
                | (self.0[1] ^ rhs.0[1])
                | (self.0[2] ^ rhs.0[2])
                | (self.0[3] ^ rhs.0[3])
                | (self.0[4] ^ rhs.0[4])
                | (self.0[5] ^ rhs.0[5]),
        )
    }

    #[inline(always)]
    fn ct_select(c: Choice, a: Self, b: Self) -> Self {
        Self([
            ct_select_u64(c, a.0[0], b.0[0]),
            ct_select_u64(c, a.0[1], b.0[1]),
            ct_select_u64(c, a.0[2], b.0[2]),
            ct_select_u64(c, a.0[3], b.0[3]),
            ct_select_u64(c, a.0[4], b.0[4]),
            ct_select_u64(c, a.0[5], b.0[5]),
        ])
    }

    fn to_canonical_u64_low(self) -> u64 {
        self.to_canonical()[0]
    }
}


// ============================================================================
// Fp376: NIST SQIsign Level III — p = 65 * 2^376 - 1 (383-bit, 6 u64 limbs)
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fp376(pub [u64; 6]);

impl Fp376 {
    pub const P: [u64; 6] = [
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x40ff_ffff_ffff_ffff,
    ];
    /// p = 0x4100_0000_0000_0000 * 2^320 - 1 (only 6 muls for Montgomery reduction vs 36!)
    const M_TOP: u64 = 0x4100_0000_0000_0000;
    const R_MOD_P: [u64; 6] = [0x3, 0, 0, 0, 0, 0x3d00_0000_0000_0000];
    const R2_MOD_P: [u64; 6] = [
        0x3f03_f03f_03f0_3f13,
        0x03f0_3f03_f03f_03f0,
        0xf03f_03f0_3f03_f03f,
        0x3f03_f03f_03f0_3f03,
        0x03f0_3f03_f03f_03f0,
        0x1d3f_03f0_3f03_f03f,
    ];

    #[inline(always)]
    fn sub_p_if_ge(a: [u64; 6]) -> [u64; 6] {
        let mut d = [0u64; 6];
        let mut borrow = false;
        let mut i = 0;
        while i < 6 {
            let (di, b1) = a[i].overflowing_sub(Self::P[i]);
            let (di, b2) = di.overflowing_sub(borrow as u64);
            d[i] = di;
            borrow = b1 | b2;
            i += 1;
        }
        let use_sub = Choice::from_u8((!borrow) as u8);
        [
            ct_select_u64(use_sub, d[0], a[0]),
            ct_select_u64(use_sub, d[1], a[1]),
            ct_select_u64(use_sub, d[2], a[2]),
            ct_select_u64(use_sub, d[3], a[3]),
            ct_select_u64(use_sub, d[4], a[4]),
            ct_select_u64(use_sub, d[5], a[5]),
        ]
    }

    #[inline]
    fn mont_reduce(mut t: [u64; 12]) -> Self {
        let mut i = 0;
        while i < 6 {
            let q = t[i] as u128;
            let prod = q * (Self::M_TOP as u128);
            let lo = prod as u64;
            let hi = (prod >> 64) as u64;

            let (s0, c0) = t[i + 5].overflowing_add(lo);
            t[i + 5] = s0;
            let mut c = (hi as u128) + (c0 as u128);
            let mut j = i + 6;
            while j < 12 {
                let s = (t[j] as u128) + c;
                t[j] = s as u64;
                c = s >> 64;
                j += 1;
            }
            i += 1;
        }
        Self(Self::sub_p_if_ge([t[6], t[7], t[8], t[9], t[10], t[11]]))
    }

    #[inline]
    fn mul_wide(a: [u64; 6], b: [u64; 6]) -> [u64; 12] {
        let mut t = [0u64; 12];
        let mut i = 0;
        while i < 6 {
            let ai = a[i] as u128;
            let mut c: u128 = 0;
            let mut j = 0;
            while j < 6 {
                let p = ai * (b[j] as u128) + (t[i + j] as u128) + c;
                t[i + j] = p as u64;
                c = p >> 64;
                j += 1;
            }
            t[i + 6] = c as u64;
            i += 1;
        }
        t
    }

    #[inline(never)]
    fn sqr_n(mut self, n: usize) -> Self {
        let mut i = 0;
        while i < n {
            self = self.sqr();
            i += 1;
        }
        self
    }

    pub fn to_canonical(self) -> [u64; 6] {
        Self::mont_reduce([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], 0, 0, 0, 0, 0, 0,
        ])
        .0
    }
}

impl FpField for Fp376 {
    const NAME: &'static str = "p376_65 (NIST L3, 65*2^376 - 1)";
    const PRIME_BITS: usize = 383;
    const COFACTOR_C: u64 = 65;
    const TWO_ADICITY_F: usize = 376;

    #[inline(always)]
    fn zero() -> Self { Self([0; 6]) }
    #[inline(always)]
    fn one() -> Self { Self(Self::R_MOD_P) }
    #[inline(always)]
    fn from_u64(v: u64) -> Self { Self::mont_reduce(Self::mul_wide([v, 0, 0, 0, 0, 0], Self::R2_MOD_P)) }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        if v >= 0 { Self::from_u64(v as u64) } else { Self::from_u64(v.unsigned_abs()).neg() }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(Self::sub_p_if_ge(s))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut d = [0u64; 6];
        let mut b = false;
        let mut i = 0;
        while i < 6 {
            let (di, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (di, b2) = di.overflowing_sub(b as u64);
            d[i] = di;
            b = b1 | b2;
            i += 1;
        }
        let mask = Choice::from_u8(b as u8).0;
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = d[i].overflowing_add(Self::P[i] & mask);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(s)
    }

    #[inline(always)]
    fn neg(self) -> Self { Self::zero().sub(self) }
    #[inline(always)]
    fn dbl(self) -> Self { self.add(self) }

    #[inline(always)]
    fn half(self) -> Self {
        let odd = Choice::from_u8((self.0[0] & 1) as u8).0;
        let mut s = [0u64; 6];
        let mut c = false;
        let mut i = 0;
        while i < 6 {
            let (si, c1) = self.0[i].overflowing_add(Self::P[i] & odd);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self([
            (s[0] >> 1) | (s[1] << 63),
            (s[1] >> 1) | (s[2] << 63),
            (s[2] >> 1) | (s[3] << 63),
            (s[3] >> 1) | (s[4] << 63),
            (s[4] >> 1) | (s[5] << 63),
            s[5] >> 1,
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self { Self::mont_reduce(Self::mul_wide(self.0, rhs.0)) }
    #[inline]
    fn sqr(self) -> Self { Self::mont_reduce(Self::mul_wide(self.0, self.0)) }

    /// Optimal addition chain for (p376_65 - 3)/4 = 65*2^374 - 1 = 0x103 * 2^372 + (2^372 - 1).
    fn pow_pm3_div4(self) -> Self {
        let x1 = self;
        let x2 = x1.sqr().mul(x1);
        let x4 = x2.sqr_n(2).mul(x2);
        let x8 = x4.sqr_n(4).mul(x4);
        let x16 = x8.sqr_n(8).mul(x8);
        let x32 = x16.sqr_n(16).mul(x16);
        let x64 = x32.sqr_n(32).mul(x32);
        let x128 = x64.sqr_n(64).mul(x64);
        let x256 = x128.sqr_n(128).mul(x128);

        // 0x103 = 256 + 3 = x^(2^8) * x^3
        let mut r = x1.sqr_n(8).mul(x2);
        // Append 372 ones: 372 = 256 + 64 + 32 + 16 + 4
        r = r.sqr_n(256).mul(x256);
        r = r.sqr_n(64).mul(x64);
        r = r.sqr_n(32).mul(x32);
        r = r.sqr_n(16).mul(x16);
        r = r.sqr_n(4).mul(x4);
        r
    }

    #[inline(always)]
    fn ct_is_zero(self) -> Choice {
        ct_is_zero_u64(self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4] | self.0[5])
    }
    #[inline(always)]
    fn ct_eq(self, rhs: Self) -> Choice {
        ct_is_zero_u64(
            (self.0[0] ^ rhs.0[0]) | (self.0[1] ^ rhs.0[1]) | (self.0[2] ^ rhs.0[2])
            | (self.0[3] ^ rhs.0[3]) | (self.0[4] ^ rhs.0[4]) | (self.0[5] ^ rhs.0[5]),
        )
    }
    #[inline(always)]
    fn ct_select(c: Choice, a: Self, b: Self) -> Self {
        Self([
            ct_select_u64(c, a.0[0], b.0[0]), ct_select_u64(c, a.0[1], b.0[1]),
            ct_select_u64(c, a.0[2], b.0[2]), ct_select_u64(c, a.0[3], b.0[3]),
            ct_select_u64(c, a.0[4], b.0[4]), ct_select_u64(c, a.0[5], b.0[5]),
        ])
    }
    fn to_canonical_u64_low(self) -> u64 { self.to_canonical()[0] }
}

// ============================================================================
// Fp500: NIST SQIsign Level V — p = 27 * 2^500 - 1 (505-bit, 8 u64 limbs)
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fp500(pub [u64; 8]);

impl Fp500 {
    pub const P: [u64; 8] = [
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x01af_ffff_ffff_ffff,
    ];
    /// p = 0x01b0_0000_0000_0000 * 2^448 - 1 (only 8 muls for Montgomery reduction vs 64!)
    const M_TOP: u64 = 0x01b0_0000_0000_0000;
    const R_MOD_P: [u64; 8] = [0x97, 0, 0, 0, 0, 0, 0, 0x0130_0000_0000_0000];
    const R2_MOD_P: [u64; 8] = [
        0xed09_7b42_5ed0_f19a,
        0x097b_425e_d097_b425,
        0x7b42_5ed0_97b4_25ed,
        0x425e_d097_b425_ed09,
        0x5ed0_97b4_25ed_097b,
        0xd097_b425_ed09_7b42,
        0x97b4_25ed_097b_425e,
        0x0045_ed09_7b42_5ed0,
    ];

    #[inline(always)]
    fn sub_p_if_ge(a: [u64; 8]) -> [u64; 8] {
        let mut d = [0u64; 8];
        let mut borrow = false;
        let mut i = 0;
        while i < 8 {
            let (di, b1) = a[i].overflowing_sub(Self::P[i]);
            let (di, b2) = di.overflowing_sub(borrow as u64);
            d[i] = di;
            borrow = b1 | b2;
            i += 1;
        }
        let use_sub = Choice::from_u8((!borrow) as u8);
        let mut out = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = ct_select_u64(use_sub, d[i], a[i]);
            i += 1;
        }
        out
    }

    #[inline]
    fn mont_reduce(mut t: [u64; 16]) -> Self {
        let mut i = 0;
        while i < 8 {
            let q = t[i] as u128;
            let prod = q * (Self::M_TOP as u128);
            let lo = prod as u64;
            let hi = (prod >> 64) as u64;

            let (s0, c0) = t[i + 7].overflowing_add(lo);
            t[i + 7] = s0;
            let mut c = (hi as u128) + (c0 as u128);
            let mut j = i + 8;
            while j < 16 {
                let s = (t[j] as u128) + c;
                t[j] = s as u64;
                c = s >> 64;
                j += 1;
            }
            i += 1;
        }
        Self(Self::sub_p_if_ge([t[8], t[9], t[10], t[11], t[12], t[13], t[14], t[15]]))
    }

    #[inline]
    fn mul_wide(a: [u64; 8], b: [u64; 8]) -> [u64; 16] {
        let mut t = [0u64; 16];
        let mut i = 0;
        while i < 8 {
            let ai = a[i] as u128;
            let mut c: u128 = 0;
            let mut j = 0;
            while j < 8 {
                let p = ai * (b[j] as u128) + (t[i + j] as u128) + c;
                t[i + j] = p as u64;
                c = p >> 64;
                j += 1;
            }
            t[i + 8] = c as u64;
            i += 1;
        }
        t
    }

    #[inline(never)]
    fn sqr_n(mut self, n: usize) -> Self {
        let mut i = 0;
        while i < n {
            self = self.sqr();
            i += 1;
        }
        self
    }

    pub fn to_canonical(self) -> [u64; 8] {
        Self::mont_reduce([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
            0, 0, 0, 0, 0, 0, 0, 0,
        ])
        .0
    }
}

impl FpField for Fp500 {
    const NAME: &'static str = "p500_27 (NIST L5, 27*2^500 - 1)";
    const PRIME_BITS: usize = 505;
    const COFACTOR_C: u64 = 27;
    const TWO_ADICITY_F: usize = 500;

    #[inline(always)]
    fn zero() -> Self { Self([0; 8]) }
    #[inline(always)]
    fn one() -> Self { Self(Self::R_MOD_P) }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        Self::mont_reduce(Self::mul_wide([v, 0, 0, 0, 0, 0, 0, 0], Self::R2_MOD_P))
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        if v >= 0 { Self::from_u64(v as u64) } else { Self::from_u64(v.unsigned_abs()).neg() }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut s = [0u64; 8];
        let mut c = false;
        let mut i = 0;
        while i < 8 {
            let (si, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(Self::sub_p_if_ge(s))
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut d = [0u64; 8];
        let mut b = false;
        let mut i = 0;
        while i < 8 {
            let (di, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (di, b2) = di.overflowing_sub(b as u64);
            d[i] = di;
            b = b1 | b2;
            i += 1;
        }
        let mask = Choice::from_u8(b as u8).0;
        let mut s = [0u64; 8];
        let mut c = false;
        let mut i = 0;
        while i < 8 {
            let (si, c1) = d[i].overflowing_add(Self::P[i] & mask);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self(s)
    }

    #[inline(always)]
    fn neg(self) -> Self { Self::zero().sub(self) }
    #[inline(always)]
    fn dbl(self) -> Self { self.add(self) }

    #[inline(always)]
    fn half(self) -> Self {
        let odd = Choice::from_u8((self.0[0] & 1) as u8).0;
        let mut s = [0u64; 8];
        let mut c = false;
        let mut i = 0;
        while i < 8 {
            let (si, c1) = self.0[i].overflowing_add(Self::P[i] & odd);
            let (si, c2) = si.overflowing_add(c as u64);
            s[i] = si;
            c = c1 | c2;
            i += 1;
        }
        Self([
            (s[0] >> 1) | (s[1] << 63), (s[1] >> 1) | (s[2] << 63),
            (s[2] >> 1) | (s[3] << 63), (s[3] >> 1) | (s[4] << 63),
            (s[4] >> 1) | (s[5] << 63), (s[5] >> 1) | (s[6] << 63),
            (s[6] >> 1) | (s[7] << 63), s[7] >> 1,
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self { Self::mont_reduce(Self::mul_wide(self.0, rhs.0)) }
    #[inline]
    fn sqr(self) -> Self { Self::mont_reduce(Self::mul_wide(self.0, self.0)) }

    /// Optimal addition chain for (p500_27 - 3)/4 = 27*2^498 - 1 = 0x6b * 2^496 + (2^496 - 1).
    fn pow_pm3_div4(self) -> Self {
        let x1 = self;
        let x2 = x1.sqr().mul(x1);
        let x4 = x2.sqr_n(2).mul(x2);
        let x8 = x4.sqr_n(4).mul(x4);
        let x16 = x8.sqr_n(8).mul(x8);
        let x32 = x16.sqr_n(16).mul(x16);
        let x64 = x32.sqr_n(32).mul(x32);
        let x128 = x64.sqr_n(64).mul(x64);
        let x256 = x128.sqr_n(128).mul(x128);

        // 0x6b = 0b110_1011 = ((3 << 2) + 1) << 3 + 3? Check: 3*4+1=13, 13*8+3=107 = 0x6b!
        let mut r = x2.sqr_n(2).mul(x1);   // 13
        r = r.sqr_n(3).mul(x2);            // 107 = 0x6b
        // Append 496 ones: 496 = 256 + 128 + 64 + 32 + 16
        r = r.sqr_n(256).mul(x256);
        r = r.sqr_n(128).mul(x128);
        r = r.sqr_n(64).mul(x64);
        r = r.sqr_n(32).mul(x32);
        r = r.sqr_n(16).mul(x16);
        r
    }

    #[inline(always)]
    fn ct_is_zero(self) -> Choice {
        ct_is_zero_u64(
            self.0[0] | self.0[1] | self.0[2] | self.0[3]
            | self.0[4] | self.0[5] | self.0[6] | self.0[7],
        )
    }
    #[inline(always)]
    fn ct_eq(self, rhs: Self) -> Choice {
        ct_is_zero_u64(
            (self.0[0] ^ rhs.0[0]) | (self.0[1] ^ rhs.0[1]) | (self.0[2] ^ rhs.0[2]) | (self.0[3] ^ rhs.0[3])
            | (self.0[4] ^ rhs.0[4]) | (self.0[5] ^ rhs.0[5]) | (self.0[6] ^ rhs.0[6]) | (self.0[7] ^ rhs.0[7]),
        )
    }
    #[inline(always)]
    fn ct_select(c: Choice, a: Self, b: Self) -> Self {
        let mut out = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = ct_select_u64(c, a.0[i], b.0[i]);
            i += 1;
        }
        Self(out)
    }
    fn to_canonical_u64_low(self) -> u64 { self.to_canonical()[0] }
}
