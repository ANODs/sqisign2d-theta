//! End-to-end verification & Apple Silicon benchmark suite for `sqisign2d-theta` (Milestone M1):
//!   - All 4 NIST SQIsign parameter primes:
//!       * Fp248: NIST R2 Level I  (5 * 2^248 - 1, 251-bit, 4 limbs)
//!       * Fp324: NIST R3 Level I  (3 * 2^324 - 1, 326-bit, 6 limbs)
//!       * Fp376: NIST    Level III(65 * 2^376 - 1, 383-bit, 6 limbs)
//!       * Fp500: NIST    Level V  (27 * 2^500 - 1, 505-bit, 8 limbs)
//!   - Inversion-free branchless `Fp2::sqrt_ct` (Lean 4 Theorem 28)
//!   - End-to-end Kani's Lemma 2D theta (2,2)-isogeny chains (e=124, 162, 188, 250)
//!   - Dimension-4 Level-2 Theta (2,2,2,2)-isogeny engine verification & benchmarks (SQIsignHD / R3)

use core::hint::black_box;
use sqisign2d_theta::ec::{AffinePoint, MontCurve, Velu3Isogeny};
use sqisign2d_theta::fp::{Fp248, Fp324, Fp376, Fp500, FpField};
use sqisign2d_theta::fp2::Fp2;
use sqisign2d_theta::theta22::{
    theta_chain_balanced_ct, theta_chain_naive_ct, theta_split_recover, GluingIsogeny, Theta1D,
    ThetaDoublePrecomp,
};
use sqisign2d_theta::theta4::{isog4_eval_dual, isog4_eval_primal, Theta16, Theta16DoublePrecomp};
use std::time::Instant;

fn find_2e_basis_e0<F: FpField>(e: usize) -> (AffinePoint<F>, AffinePoint<F>) {
    let e0 = MontCurve::<F>::new(Fp2::zero());
    let mut pts: Vec<AffinePoint<F>> = Vec::new();
    let mut t2_seen: Vec<Fp2<F>> = Vec::new();
    let shift = F::TWO_ADICITY_F - e;
    let mut x_re: u64 = 2;
    while pts.len() < 2 {
        for x_im in 0u64..8 {
            let x = Fp2::new(F::from_u64(x_re), F::from_u64(x_im));
            let rhs = x.sqr().mul(x).add(x);
            if let Some(y) = rhs.sqrt() {
                let p0 = AffinePoint::new(x, y);
                let mut p = e0.mul_affine_u128(F::COFACTOR_C as u128, p0);
                p = e0.mul_affine_pow2(p, shift);
                if p.inf {
                    continue;
                }
                let t2 = e0.mul_affine_pow2(p, e - 1);
                if t2.inf {
                    continue;
                }
                assert!(e0.dbl_affine(t2).inf);
                if !t2_seen.contains(&t2.x) {
                    t2_seen.push(t2.x);
                    pts.push(p);
                    break;
                }
            }
        }
        x_re += 1;
    }
    (pts[0], pts[1])
}

fn iota_e0<F: FpField>(p: AffinePoint<F>) -> AffinePoint<F> {
    if p.inf {
        p
    } else {
        AffinePoint::new(p.x.neg(), Fp2::imag_unit().mul(p.y))
    }
}

fn test_field_and_fp2<F: FpField>() {
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let edges = [
        Fp2::<F>::zero(),
        Fp2::one(),
        Fp2::one().neg(),
        Fp2::from_u64(2),
        Fp2::from_i64(-2),
        Fp2::from_u64(3),
        Fp2::from_i64(-3),
        Fp2::imag_unit(),
        Fp2::imag_unit().neg(),
    ];
    for &z in &edges {
        let (r, ok) = z.sqrt_ct();
        assert!(ok.is_true(), "Edge element should be square in Fp2");
        assert_eq!(r.sqr(), z, "sqrt_ct^2 != z on edge");
    }

    let mut sq_cnt = 0usize;
    for _ in 0..100 {
        let a = F::from_u64(next_u64()).mul(F::from_u64(next_u64())).add(F::from_u64(next_u64()));
        let b = F::from_u64(next_u64()).mul(F::from_u64(next_u64())).add(F::from_u64(next_u64()));
        let z = Fp2::new(a, b);
        assert_eq!(z.mul(z.inv()), Fp2::one(), "Fp2::inv failed");
        let z2 = z.sqr();
        let (rt, ok) = z2.sqrt_ct();
        assert!(ok.is_true(), "sqrt_ct failed on square");
        assert_eq!(rt.sqr(), z2, "sqrt_ct(z^2)^2 != z^2");
        let (r_any, ok_any) = z.sqrt_ct();
        if ok_any.is_true() {
            assert_eq!(r_any.sqr(), z);
            sq_cnt += 1;
        }
    }
    let e0 = MontCurve::<F>::new(Fp2::zero());
    let (p, _) = find_2e_basis_e0::<F>(16);
    let k: u64 = 0x1234_5678_9abc_def1;
    let p_aff = e0.mul_affine_u128(k as u128, p);
    let p_ct = e0.xmul_ct(p.to_xpoint(), &[k], 64);
    assert!(p_ct.proj_eq(p_aff.to_xpoint()), "xmul_ct mismatch");
    println!(
        "  [PASS] {} field + 109 Fp2::inv/sqrt_ct ({} rand sq) + CT xMUL",
        F::NAME,
        sq_cnt
    );
}

struct KaniSetup<F: FpField> {
    j0: Fp2<F>,
    j3: Fp2<F>,
    gluing: GluingIsogeny<F>,
    g1: sqisign2d_theta::theta22::ThetaPoint<F>,
    g2: sqisign2d_theta::theta22::ThetaPoint<F>,
}

fn setup_kani<F: FpField>(e: usize, a_int: u128, b_int: u128, c_int: u128) -> KaniSetup<F> {
    let e0 = MontCurve::<F>::new(Fp2::zero());
    let tau3 = Velu3Isogeny::<F>::from_e0();
    let e3 = tau3.codomain;
    let j0 = e0.j_invariant();
    let j3 = e3.j_invariant();

    let (p, q) = find_2e_basis_e0::<F>(e + 2);
    let apply_alpha = |pt: AffinePoint<F>| {
        e0.add_affine(
            e0.mul_affine_u128(a_int, pt),
            e0.mul_affine_u128(b_int, iota_e0(pt)),
        )
    };
    let apply_beta = |pt: AffinePoint<F>| e3.mul_affine_u128(c_int, tau3.eval(pt));

    let mut k1 = (apply_alpha(p), apply_beta(p).neg());
    let mut k2 = (apply_alpha(q), apply_beta(q).neg());

    let k1_2 = (e0.mul_affine_pow2(k1.0, e + 1), e3.mul_affine_pow2(k1.1, e + 1));
    let k2_2 = (e0.mul_affine_pow2(k2.0, e + 1), e3.mul_affine_pow2(k2.1, e + 1));
    if k1_2.0.x.is_zero() {
        core::mem::swap(&mut k1, &mut k2);
    } else if !k2_2.0.x.is_zero() {
        k2 = (e0.add_affine(k1.0, k2.0), e3.add_affine(k1.1, k2.1));
    }

    let k1_2 = (e0.mul_affine_pow2(k1.0, e + 1), e3.mul_affine_pow2(k1.1, e + 1));
    let k2_2 = (e0.mul_affine_pow2(k2.0, e + 1), e3.mul_affine_pow2(k2.1, e + 1));
    assert!(k2_2.0.x.is_zero() && k2_2.1.x.is_zero());

    let th1 = Theta1D::from_montgomery_root(k1_2.0.x).expect("th1");
    let th2 = Theta1D::from_montgomery_root(k1_2.1.x).expect("th2");

    let t1_8 = (e0.mul_affine_pow2(k1.0, e - 1), e3.mul_affine_pow2(k1.1, e - 1));
    let t2_8 = (e0.mul_affine_pow2(k2.0, e - 1), e3.mul_affine_pow2(k2.1, e - 1));

    let gluing = GluingIsogeny::compute(e0, e3, th1, th2, t1_8, t2_8);
    let g1 = gluing.eval(k1);
    let g2 = gluing.eval(k2);
    KaniSetup { j0, j3, gluing, g1, g2 }
}

fn verify_and_bench<F: FpField>(e: usize, a_int: u128, b_int: u128, c_int: u128, n_chain: usize) {
    println!("\n=== NIST Benchmark & End-to-End Kani Verification: {} ===", F::NAME);
    let mut x = F::from_u64(0x1234_5678_9abc_def1);
    let y = F::from_u64(0xfedc_ba98_7654_3211);
    let n_fp = 200_000usize;
    let t0 = Instant::now();
    for _ in 0..n_fp {
        x = black_box(x).mul(black_box(y));
    }
    let fp_mul_ns = t0.elapsed().as_nanos() as f64 / n_fp as f64;
    black_box(x);

    let mut z = Fp2::new(F::from_u64(17), F::from_u64(42));
    let w = Fp2::new(F::from_u64(99), F::from_u64(131));
    let n_fp2 = 100_000usize;
    let t0 = Instant::now();
    for _ in 0..n_fp2 {
        z = black_box(z).mul(black_box(w));
    }
    let fp2_mul_ns = t0.elapsed().as_nanos() as f64 / n_fp2 as f64;
    black_box(z);

    let n_inv = 3_000usize;
    let t0 = Instant::now();
    for _ in 0..n_inv {
        z = black_box(z).inv();
    }
    let fp2_inv_us = t0.elapsed().as_micros() as f64 / n_inv as f64;
    black_box(z);

    let z_sq = w.sqr();
    let t0 = Instant::now();
    let mut acc = Fp2::zero();
    for _ in 0..n_inv {
        let (rt, _) = black_box(z_sq).sqrt_ct();
        acc = acc.add(rt);
    }
    let fp2_sqrt_us = t0.elapsed().as_micros() as f64 / n_inv as f64;
    black_box(acc);

    let ks = setup_kani::<F>(e, a_int, b_int, c_int);
    let o_fin = theta_chain_balanced_ct(ks.gluing.codomain, ks.g1, ks.g2, e);
    let (c1, c2) = theta_split_recover(o_fin).expect("Expected exact split at step e!");
    let jf1 = c1.j_invariant();
    let jf2 = c2.j_invariant();
    assert!((jf1 == ks.j0 && jf2 == ks.j3) || (jf1 == ks.j3 && jf2 == ks.j0));
    println!(
        "  [PASS] Full Kani (2^{}, 2^{})-isogeny chain (gluing + {} DMPR steps + D12 split -> exact E0 x E3)",
        e, e, e - 1
    );

    let pre = ThetaDoublePrecomp::from_null(ks.gluing.codomain);
    let mut pt = ks.g1;
    let n_dbl = 20_000usize;
    let t0 = Instant::now();
    for _ in 0..n_dbl {
        pt = pre.double(black_box(pt));
    }
    let theta_dbl_ns = t0.elapsed().as_nanos() as f64 / n_dbl as f64;
    black_box(pt);

    let t0 = Instant::now();
    let mut last = ks.gluing.codomain;
    for _ in 0..n_chain {
        last = theta_chain_balanced_ct(
            black_box(ks.gluing.codomain),
            black_box(ks.g1),
            black_box(ks.g2),
            e,
        );
    }
    let bal_us = t0.elapsed().as_micros() as f64 / n_chain as f64;
    black_box(last);

    let n_naive = 5usize;
    let t0 = Instant::now();
    for _ in 0..n_naive {
        last = theta_chain_naive_ct(
            black_box(ks.gluing.codomain),
            black_box(ks.g1),
            black_box(ks.g2),
            e,
        );
    }
    let naive_us = t0.elapsed().as_micros() as f64 / n_naive as f64;
    black_box(last);

    println!("  Fp::mul (specialized c*2^f-1)      : {:7.2} ns", fp_mul_ns);
    println!("  Fp2::mul (Karatsuba 3M)            : {:7.2} ns", fp2_mul_ns);
    println!("  Fp2::inv (branchless add-chain)    : {:7.2} us", fp2_inv_us);
    println!("  Fp2::sqrt_ct (0I, branchless)      : {:7.2} us", fp2_sqrt_us);
    println!("  theta2_double (0I, level-2)        : {:7.2} ns", theta_dbl_ns);
    println!(
        "  Full {}-step 2D chain (BALANCED)   : {:7.2} us ({:.2} ms, {:.0} ch/s)",
        e,
        bal_us,
        bal_us / 1000.0,
        1_000_000.0 / bal_us
    );
    println!(
        "  Control naive O(e^2) chain         : {:7.2} us ({:.2} ms) -> {:.2}x speedup",
        naive_us,
        naive_us / 1000.0,
        naive_us / bal_us
    );

    // 4D Theta (2,2,2,2)-isogeny verification & benchmark (SQIsignHD / R3 core)
    let o4 = Theta16::from_tensor_2x2(ks.gluing.codomain, ks.gluing.codomain);
    let p4 = Theta16::from_tensor_2x2(ks.g1, ks.g2);
    // Check H_4(H_4(p4)) == 16 * p4
    let hh = p4.hadamard16().hadamard16();
    let s16 = Fp2::<F>::from_u64(16);
    for i in 0..16 {
        assert_eq!(hh.0[i], p4.0[i].mul(s16), "H4 involution failed");
    }
    // Check 4D null preservation & dual-isogeny factorization
    let pre4 = Theta16DoublePrecomp::from_null(o4);
    assert!(pre4.double(o4).ct_proj_eq(o4).is_true(), "4D null preservation failed");
    // Check 16-element kernel invariance under Z1..Z4
    let d_cod = o4.to_squared_theta16().proj_inv16();
    let img0 = isog4_eval_primal(d_cod, p4);
    for bit in 0..4 {
        let img_z = isog4_eval_primal(d_cod, p4.act_z(bit));
        assert_eq!(img0, img_z, "4D kernel invariance failed for Z_{}", bit);
    }
    // Check dual factorization phi4_hat(phi4(P)) == theta4_double(O, P) when D'^2 = H4(O^2)
    let dual_sq = o4.to_squared_theta16();
    let mut d_sqrt = [Fp2::<F>::zero(); 16];
    let mut all_sq = true;
    for i in 0..16 {
        if let Some(rt) = dual_sq.0[i].sqrt() {
            d_sqrt[i] = rt;
        } else {
            all_sq = false;
            break;
        }
    }
    if all_sq {
        let d_inv = Theta16(d_sqrt).proj_inv16();
        let z4 = isog4_eval_dual(d_inv, p4);
        let comp = z4.to_squared_theta16().mul(pre4.null_inv);
        assert!(comp.ct_proj_eq(pre4.double(p4)).is_true(), "4D dual factorization failed");
    }

    let n_4d = 5_000usize;
    let mut q4 = p4;
    let t0 = Instant::now();
    for _ in 0..n_4d {
        q4 = pre4.double(black_box(q4));
    }
    let dbl4_us = t0.elapsed().as_micros() as f64 / n_4d as f64;
    black_box(q4);

    let t0 = Instant::now();
    for _ in 0..n_4d {
        q4 = isog4_eval_primal(black_box(d_cod), black_box(q4));
    }
    let isog4_us = t0.elapsed().as_micros() as f64 / n_4d as f64;
    black_box(q4);

    println!(
        "  [PASS] 4D Theta (SQIsignHD): theta4_double = {:.2} us, isog4_eval = {:.2} us (0I, CT)",
        dbl4_us, isog4_us
    );
}

fn main() {
    println!("=============================================================================");
    println!("  sqisign2d-theta (M1): Verified Constant-Time no_std Rust (NIST L1/L3/L5 + 4D)");
    println!("=============================================================================");

    println!("\n--- 1. Field, Fp2::sqrt_ct, & Constant-Time Montgomery xMUL Checks ---");
    test_field_and_fp2::<Fp248>();
    test_field_and_fp2::<Fp324>();
    test_field_and_fp2::<Fp376>();
    test_field_and_fp2::<Fp500>();

    println!("\n--- 2. Full NIST Level I / III / V 2D Kani Chains & 4D Theta Benchmarks ---");
    verify_and_bench::<Fp248>(124, 4126901867800810990, 2058234414759609333, 97, 100);
    verify_and_bench::<Fp324>(162, 2281432240862395691922786, 800670643696394929648085, 31, 60);
    verify_and_bench::<Fp376>(188, 19574357648973533918493312633, 3027107710627233962596871498, 11, 40);
    verify_and_bench::<Fp500>(250, 42437744673020310868485638355891800743, 2879100797228499546603961910033157630, 165, 20);
}
