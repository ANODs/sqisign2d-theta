//! Strictly constant-time bit-mask primitives (zero secret branches, zero secret lookups).

use core::hint::black_box;

/// Constant-time boolean mask: `0` (false) or `u64::MAX` (true).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Choice(pub u64);

impl Choice {
    pub const FALSE: Self = Self(0);
    pub const TRUE: Self = Self(u64::MAX);

    #[inline(always)]
    pub fn from_u8(b: u8) -> Self {
        let v = black_box(b as u64 & 1);
        Self(0u64.wrapping_sub(v))
    }

    #[inline(always)]
    pub fn is_true(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    pub fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    pub fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    pub fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    pub fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }
}

/// Returns `Choice::TRUE` iff `x == 0`, in constant time.
#[inline(always)]
pub fn ct_is_zero_u64(x: u64) -> Choice {
    let x = black_box(x);
    let nz = (x | x.wrapping_neg()) >> 63;
    Choice(nz.wrapping_sub(1))
}

/// Returns `Choice::TRUE` iff `a == b`, in constant time.
#[inline(always)]
pub fn ct_eq_u64(a: u64, b: u64) -> Choice {
    ct_is_zero_u64(a ^ b)
}

/// Returns `a` if `c` is TRUE, else `b`, in constant time.
#[inline(always)]
pub fn ct_select_u64(c: Choice, a: u64, b: u64) -> u64 {
    let m = black_box(c.0);
    b ^ (m & (a ^ b))
}

/// Conditionally swaps `a` and `b` if `c` is TRUE, in constant time.
#[inline(always)]
pub fn ct_cswap_u64(c: Choice, a: &mut u64, b: &mut u64) {
    let m = black_box(c.0);
    let t = m & (*a ^ *b);
    *a ^= t;
    *b ^= t;
}
