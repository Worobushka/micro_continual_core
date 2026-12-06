// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Layer 2 (`CayleyBackbone`): parameterized Structure-of-Arrays (SoA) recurrent backbone
//! operating purely on disjoint `&[f32]` / `&mut [f32]` slices carved from a flat arena.
//!
//! Features:
//! - Configurable `n_b0`, `n_b1_2d`, `n_b2_3d`, `n_nl_pairs` (no hardcoded `16/8/24` ceilings).
//! - Pure SoA storage (`b1_u_re/im`, `b2_ux/uy/uz`, `b2_ax/ay/az`, `b2_dx/dy/dz`) for clean
//!   autovectorization while keeping identical scalar ordering under `strict_deterministic`.
//! - Generalized cross-scale `P1 (J-XOR + Cross3D + 2ndMoment)` pairing `(i, i + half)` for any `n_b1 >= 4`.
//! - Optional `P2` geodesic per-bank rotor adapter (`SO(2)`/`SO(3)`), optional `P3` Finsler-Randers diode.
//! - Zero `v_*` optimizer buffers stored inside backbone parameter blocks (all `v_*` live in a single
//!   shared `BackboneOptScratchpad`).

use axiom_zero::{
    axiom_zero, sanitize_bounded_f32, sanitize_f32, total_div_f32, total_div_unit_shifted_f32,
    total_get_copy, total_rem_usize, total_set,
};

use crate::algebra::{
    cross_3d_pair, cross_3d_pair_backward, finsler_randers_contrast_2d,
    finsler_randers_contrast_3d, inv_sqrt_select, norm3, rational_sat_and_deriv,
    rmsnorm_band_backward, rmsnorm_band_into, rmsprop_step, rot2_cayley_apply,
    rot2_cayley_backward, rot3_apply, rot3_cayley_vec_apply, rot3_cayley_vec_backward,
    rot3_step_and_deriv, scrub_slice_seu, symplectic_j_xor_2d, symplectic_j_xor_2d_backward,
};
use crate::fractional_od::{frac_axis_gate_and_deriv, frac_plane_pair_at, frac_sat_theta_and_deriv};
use crate::math::{fast_dot, fast_scale, inv_sqrt_newton_2step_f32, inv_sqrt_newton_f32, rand_signed_f32, rational_pos_and_deriv, splitmix64};
use crate::modular::arena::{ArenaCursorMut, ArenaCursorRef};
use crate::modular::config::{BackboneConfig, MODULAR_FINSLER_MU0, MODULAR_NUM_BANDS, MODULAR_PT_SCALES};

// ============================================================================
// M3-A & M3-B Pure Algebraic Primitives (`step140`, 0% exp/sin/cos/powf/sqrt)
// ============================================================================

/// M3-A: Pole-free algebraic fractional Cayley powers `(R_1, R_1^2, R_1^3)` of `R_base = R_1^3`
/// (`step140_fractional_cayley_power_and_powerlaw_kernel`, 0% `sin`/`cos`/`cbrt`/`.sqrt()`).
/// Returns `([(c1, s1), (c2, s2), (c3, s3)], inv_d)` where `inv_d = 1 / (1 + t^2)`.
#[axiom_zero]
#[inline]
pub fn cayley_frac_powers_3(t: f32) -> ([(f32, f32); 3], f32) {
    let ts = sanitize_f32(t).clamp(-16.0, 16.0);
    let t2 = sanitize_f32(ts * ts);
    let inv_d = total_div_unit_shifted_f32(1.0, t2);
    let c1 = sanitize_f32((1.0 - t2) * inv_d);
    let s1 = sanitize_f32((2.0 * ts) * inv_d);
    let c2 = sanitize_f32(c1 * c1 - s1 * s1);
    let s2 = sanitize_f32(2.0 * c1 * s1);
    let c3 = sanitize_f32(c2 * c1 - s2 * s1);
    let s3 = sanitize_f32(s2 * c1 + c2 * s1);
    ([(c1, s1), (c2, s2), (c3, s3)], inv_d)
}

/// M3-B: Geometric scale grid `tau_m = 4^m` (`1..4096`) and BIBO-contractive `lam_m = tau_m / (1 + tau_m)`.
pub const PT_TAU: [f32; MODULAR_PT_SCALES] = [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0];
pub const PT_ONE_PLUS_TAU: [f32; MODULAR_PT_SCALES] = [2.0, 5.0, 17.0, 65.0, 257.0, 1025.0, 4097.0];
pub const PT_LAM: [f32; MODULAR_PT_SCALES] = [
    1.0 / 2.0,
    4.0 / 5.0,
    16.0 / 17.0,
    64.0 / 65.0,
    256.0 / 257.0,
    1024.0 / 1025.0,
    4096.0 / 4097.0,
];
pub const PT_ONE_MINUS_LAM: [f32; MODULAR_PT_SCALES] = [
    1.0 / 2.0,
    1.0 / 5.0,
    1.0 / 17.0,
    1.0 / 65.0,
    1.0 / 257.0,
    1.0 / 1025.0,
    1.0 / 4097.0,
];

/// M3-B: Smooth rational parameterization `u -> (beta, d_beta_du)` with `beta in (0.05, 1.45)`.
#[axiom_zero]
#[inline]
pub fn powerlaw_beta_and_deriv(u: f32, exact: bool) -> (f32, f32) {
    let (sat, dsat) = rational_sat_and_deriv(sanitize_f32(u).clamp(-12.0, 12.0), exact);
    let sig = sanitize_f32(0.5 * (1.0 + sat));
    let beta = sanitize_f32(0.05 + 1.40 * sig);
    let dbeta = sanitize_f32(0.70 * dsat);
    (beta, dbeta)
}

/// M3-B: Strictly positive Padé `[2/2]^2` rational base `q(beta) ≈ 4^{-beta}` and exact `dq/dbeta`
/// (`step140_fractional_cayley_power_and_powerlaw_kernel`, `< 0.04%` error on `[0, 1]`, 0% `exp`/`powf`).
#[axiom_zero]
#[inline]
pub fn powerlaw_q_and_deriv(beta: f32) -> (f32, f32) {
    const LN4: f32 = 1.386_294_4_f32;
    const HALF_LN4: f32 = core::f32::consts::LN_2;
    let b = sanitize_f32(beta).clamp(0.0, 1.5);
    let h = sanitize_f32(HALF_LN4 * b);
    let h2 = sanitize_f32(h * h);
    let num = sanitize_f32(12.0 - 6.0 * h + h2);
    let den = sanitize_f32(12.0 + 6.0 * h + h2);
    let inv_den = total_div_f32(1.0, den, 0.083_333_336_f32);
    let r = sanitize_f32(num * inv_den);
    let dr_dh = sanitize_f32(-12.0 * (12.0 - h2) * inv_den * inv_den);
    let q = sanitize_f32(r * r);
    let dq_dbeta = sanitize_f32(LN4 * r * dr_dh);
    (q, dq_dbeta)
}

/// M3-B: Division-free convex power-law scale weights `p_m(beta)` with exact geometric-tail closure:
///   - `p_m = (1 - q) * q^m` for `m < M - 1`, `p_{M-1} = q^{M-1}`, so `sum_m p_m == 1.0` identically!
///   - Step-survival tail `1 - S(t - 1) = sum_m p_m(beta) * lam_m^t` satisfies `K(0) == 1.0` and `K(t) ~ t^{-beta}`!
///   - Exact derivative wrt `beta`: `dp_m/dbeta = (dq/dbeta) * dp_m/dq`, with 0 divisions and 0 singularities!
/// Returns `(p_m, dp_m_dbeta)`.
#[axiom_zero]
#[inline]
pub fn powerlaw_weights_and_deriv(
    beta: f32,
) -> ([f32; MODULAR_PT_SCALES], [f32; MODULAR_PT_SCALES]) {
    let (q, dq_dbeta) = powerlaw_q_and_deriv(beta);
    let mut p = [0.0_f32; MODULAR_PT_SCALES];
    let mut dp = [0.0_f32; MODULAR_PT_SCALES];
    let last = MODULAR_PT_SCALES - 1;
    let mut q_prev = 0.0_f32; // q^{m-1}
    let mut q_pow = 1.0_f32;  // q^m
    for m in 0..MODULAR_PT_SCALES {
        let (pm, dpm_dq) = if m == last {
            (q_pow, sanitize_f32((m as f32) * q_prev))
        } else {
            let pm_v = sanitize_f32((1.0 - q) * q_pow);
            let d_v = if m == 0 {
                -1.0_f32
            } else {
                sanitize_f32((m as f32) * q_prev - ((m + 1) as f32) * q_pow)
            };
            (pm_v, d_v)
        };
        let _ = total_set(&mut p, m, pm);
        let _ = total_set(&mut dp, m, sanitize_f32(dpm_dq * dq_dbeta));
        q_prev = q_pow;
        q_pow = sanitize_f32(q_pow * q);
    }
    (p, dp)
}

// ============================================================================
// Band 0 (Optional Frozen 3D Multi-Scale Clock) — SoA Views
// ============================================================================

pub struct Band0WeightsMut<'a> {
    pub lam: &'a mut [f32],
    pub c1: &'a mut [f32],
    pub c2: &'a mut [f32],
    pub ax: &'a mut [f32],
    pub ay: &'a mut [f32],
    pub az: &'a mut [f32],
    pub dx: &'a mut [f32],
    pub dy: &'a mut [f32],
    pub dz: &'a mut [f32],
    pub proj_w: &'a mut [f32],
}

pub struct Band0WeightsRef<'a> {
    pub lam: &'a [f32],
    pub c1: &'a [f32],
    pub c2: &'a [f32],
    pub ax: &'a [f32],
    pub ay: &'a [f32],
    pub az: &'a [f32],
    pub dx: &'a [f32],
    pub dy: &'a [f32],
    pub dz: &'a [f32],
    pub proj_w: &'a [f32],
}

#[axiom_zero]
impl<'a> Band0WeightsMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let s = bb.active_b0_slots();
        Self {
            lam: cur.take(s),
            c1: cur.take(s),
            c2: cur.take(s),
            ax: cur.take(s),
            ay: cur.take(s),
            az: cur.take(s),
            dx: cur.take(s),
            dy: cur.take(s),
            dz: cur.take(s),
            proj_w: cur.take(s.saturating_mul(eff_in)),
        }
    }

    pub fn init(&mut self, eff_in: usize, seed: u64) {
        let secs = self.lam.len();
        if secs == 0 {
            return;
        }
        let mut rng = splitmix64(seed ^ 0xB0C1_0C40_55AA_1001);
        let inv_root_in = inv_sqrt_newton_f32(eff_in.max(1) as f32);
        let denom = secs.saturating_sub(1).max(1) as f32;
        for s in 0..secs {
            let frac = total_div_f32(s as f32, denom, 0.5);
            let alpha = 1.10 - 1.00 * frac;
            let lam = total_div_unit_shifted_f32(1.0, alpha * alpha);
            let _ = total_set(self.lam, s, lam);

            let sign = if (s & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            let omega = sign * (0.22 + 1.55 * frac);
            let g = 0.5 * omega;
            let inv_d = total_div_unit_shifted_f32(1.0, g * g);
            let _ = total_set(self.c1, s, 2.0 * g * inv_d);
            let _ = total_set(self.c2, s, 2.0 * g * g * inv_d);

            let (e0, e1, e2) = norm3(
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
            );
            let _ = total_set(self.ax, s, e0);
            let _ = total_set(self.ay, s, e1);
            let _ = total_set(self.az, s, e2);

            let (d0, d1, d2) = norm3(
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
            );
            let _ = total_set(self.dx, s, d0);
            let _ = total_set(self.dy, s, d1);
            let _ = total_set(self.dz, s, d2);

            let woff = s.saturating_mul(eff_in);
            for j in 0..eff_in {
                let r = rand_signed_f32(&mut rng) * inv_root_in;
                let _ = total_set(self.proj_w, woff + j, sanitize_f32(r));
            }
        }
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        for v in self.lam.iter_mut() {
            if !v.is_finite() || *v <= 0.0 || *v >= 1.0 {
                *v = 0.5;
                f = f.saturating_add(1);
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.c1, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.c2, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.ax, 2.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.ay, 2.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.az, 2.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.dx, 2.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.dy, 2.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.dz, 2.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.proj_w, 8.0, 0.0));
        f
    }

    /// Injects Bit-30 exponent SEU into Band 0 projection weights (if active).
    pub fn inject_bit30_seu(&mut self) {
        if let Some(v) = self.proj_w.get_mut(0) {
            let base = if !v.is_finite() || v.abs() < 1e-6 { 1.25_f32 } else { *v };
            *v = f32::from_bits(base.to_bits() ^ (1u32 << 30));
        }
    }

    #[inline]
    pub fn as_ref(&self) -> Band0WeightsRef<'_> {
        Band0WeightsRef {
            lam: self.lam,
            c1: self.c1,
            c2: self.c2,
            ax: self.ax,
            ay: self.ay,
            az: self.az,
            dx: self.dx,
            dy: self.dy,
            dz: self.dz,
            proj_w: self.proj_w,
        }
    }
}

#[axiom_zero]
impl<'a> Band0WeightsRef<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorRef<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let s = bb.active_b0_slots();
        Self {
            lam: cur.take(s),
            c1: cur.take(s),
            c2: cur.take(s),
            ax: cur.take(s),
            ay: cur.take(s),
            az: cur.take(s),
            dx: cur.take(s),
            dy: cur.take(s),
            dz: cur.take(s),
            proj_w: cur.take(s.saturating_mul(eff_in)),
        }
    }

    pub fn step_into_soa(
        &self,
        eff_in: usize,
        feat_x: &[f32],
        ux: &mut [f32],
        uy: &mut [f32],
        uz: &mut [f32],
    ) {
        let secs = self.lam.len();
        if secs == 0 {
            return;
        }
        for s in 0..secs {
            let lam = total_get_copy(self.lam, s, 0.8);
            let c1 = total_get_copy(self.c1, s, 0.0);
            let c2 = total_get_copy(self.c2, s, 0.0);
            let e = (
                total_get_copy(self.ax, s, 0.0),
                total_get_copy(self.ay, s, 0.0),
                total_get_copy(self.az, s, 1.0),
            );
            let u = (
                total_get_copy(ux, s, 0.0),
                total_get_copy(uy, s, 0.0),
                total_get_copy(uz, s, 0.0),
            );
            let r = rot3_apply(e, c1, c2, u);
            let woff = s.saturating_mul(eff_in);
            let mut m = 0.0_f32;
            if let Some(ws) = self.proj_w.get(woff..woff + eff_in) {
                m = fast_dot(ws, feat_x);
            }
            let drv = sanitize_f32(m * 0.5).clamp(-8.0, 8.0);
            let d0 = total_get_copy(self.dx, s, 1.0);
            let d1 = total_get_copy(self.dy, s, 0.0);
            let d2 = total_get_copy(self.dz, s, 0.0);
            let _ = total_set(ux, s, sanitize_f32(lam * r.0 + drv * d0).clamp(-64.0, 64.0));
            let _ = total_set(uy, s, sanitize_f32(lam * r.1 + drv * d1).clamp(-64.0, 64.0));
            let _ = total_set(uz, s, sanitize_f32(lam * r.2 + drv * d2).clamp(-64.0, 64.0));
        }
    }
}

// ============================================================================
// Learnable Backbone Parameters (Band 1 SoA + Band 2 SoA) — ZERO `v_*` Buffers!
// ============================================================================

pub struct BackboneParamsMut<'a> {
    // Band 1 (n_b1 x 2D)
    pub b1_alpha: &'a mut [f32],
    pub b1_omega: &'a mut [f32],
    pub b1_in_w: &'a mut [f32],
    pub b1_beta: &'a mut [f32],
    pub b1_bdelta: &'a mut [f32],
    pub b1_sel_w: &'a mut [f32],
    pub b1_qfb_re: &'a mut [f32],
    pub b1_qfb_im: &'a mut [f32],
    pub b1_vdr_re: &'a mut [f32],
    pub b1_vdr_im: &'a mut [f32],
    // Band 2 (n_b2 x 3D)
    pub b2_alpha: &'a mut [f32],
    pub b2_omega: &'a mut [f32],
    pub b2_ax: &'a mut [f32],
    pub b2_ay: &'a mut [f32],
    pub b2_az: &'a mut [f32],
    pub b2_dx: &'a mut [f32],
    pub b2_dy: &'a mut [f32],
    pub b2_dz: &'a mut [f32],
    pub b2_in_w: &'a mut [f32],
    pub b2_beta: &'a mut [f32],
    pub b2_bdelta: &'a mut [f32],
    pub b2_sel_w: &'a mut [f32],
    pub b2_qfb_x: &'a mut [f32],
    pub b2_qfb_y: &'a mut [f32],
    pub b2_qfb_z: &'a mut [f32],
    pub b2_vdr_x: &'a mut [f32],
    pub b2_vdr_y: &'a mut [f32],
    pub b2_vdr_z: &'a mut [f32],
    // Band F (optional M2-B n_frac_od_slots x 4D continuous fractional-d, 0 floats when disabled)
    pub bf_alpha: &'a mut [f32],
    pub bf_th: &'a mut [f32], // [nf * 6] SO(4) Givens plane generators
    pub bf_u2: &'a mut [f32], // [nf] continuous 3rd-axis gate u_2 in [0, 1]
    pub bf_u3: &'a mut [f32], // [nf] continuous 4th-axis gate u_3 in [0, 1]
    pub bf_d0: &'a mut [f32], // frozen unit 4D input drive direction
    pub bf_d1: &'a mut [f32],
    pub bf_d2: &'a mut [f32],
    pub bf_d3: &'a mut [f32],
    pub bf_in_w: &'a mut [f32], // [nf * eff_in]
    // M3-A optional Fractional Cayley Powers R^{1/3}, R^{2/3}, R^1 (0 floats when disabled)
    pub fp_alpha: &'a mut [f32], // [nfp]
    pub fp_omega: &'a mut [f32], // [nfp]
    pub fp_in_w: &'a mut [f32],  // [nfp * eff_in]
    // M3-B optional Power-Law Memory Tails t^{-beta} (0 floats when disabled)
    pub pt_beta_u: &'a mut [f32], // [npt]
    pub pt_in_w: &'a mut [f32],   // [npt * eff_in]
    // M2.1-A optional Closed-Loop Cross-Rotor Thought Step K=2 (0 floats when disabled)
    pub tl_w_down: &'a mut [f32], // [r * fdim]
    pub tl_u_b1: &'a mut [f32],   // [r * n1]
    pub tl_u_b2x: &'a mut [f32],  // [r * n2]
    pub tl_u_b2y: &'a mut [f32],  // [r * n2]
    pub tl_u_b2z: &'a mut [f32],  // [r * n2]
}

pub struct BackboneParamsRef<'a> {
    pub b1_alpha: &'a [f32],
    pub b1_omega: &'a [f32],
    pub b1_in_w: &'a [f32],
    pub b1_beta: &'a [f32],
    pub b1_bdelta: &'a [f32],
    pub b1_sel_w: &'a [f32],
    pub b1_qfb_re: &'a [f32],
    pub b1_qfb_im: &'a [f32],
    pub b1_vdr_re: &'a [f32],
    pub b1_vdr_im: &'a [f32],
    pub b2_alpha: &'a [f32],
    pub b2_omega: &'a [f32],
    pub b2_ax: &'a [f32],
    pub b2_ay: &'a [f32],
    pub b2_az: &'a [f32],
    pub b2_dx: &'a [f32],
    pub b2_dy: &'a [f32],
    pub b2_dz: &'a [f32],
    pub b2_in_w: &'a [f32],
    pub b2_beta: &'a [f32],
    pub b2_bdelta: &'a [f32],
    pub b2_sel_w: &'a [f32],
    pub b2_qfb_x: &'a [f32],
    pub b2_qfb_y: &'a [f32],
    pub b2_qfb_z: &'a [f32],
    pub b2_vdr_x: &'a [f32],
    pub b2_vdr_y: &'a [f32],
    pub b2_vdr_z: &'a [f32],
    pub bf_alpha: &'a [f32],
    pub bf_th: &'a [f32],
    pub bf_u2: &'a [f32],
    pub bf_u3: &'a [f32],
    pub bf_d0: &'a [f32],
    pub bf_d1: &'a [f32],
    pub bf_d2: &'a [f32],
    pub bf_d3: &'a [f32],
    pub bf_in_w: &'a [f32],
    pub fp_alpha: &'a [f32],
    pub fp_omega: &'a [f32],
    pub fp_in_w: &'a [f32],
    pub pt_beta_u: &'a [f32],
    pub pt_in_w: &'a [f32],
    pub tl_w_down: &'a [f32],
    pub tl_u_b1: &'a [f32],
    pub tl_u_b2x: &'a [f32],
    pub tl_u_b2y: &'a [f32],
    pub tl_u_b2z: &'a [f32],
}

#[axiom_zero]
impl<'a> BackboneParamsMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let n1 = bb.n_b1_2d;
        let n2 = bb.n_b2_3d;
        let nf = bb.active_bf_slots();
        let nfp = bb.active_fp_triads();
        let npt = bb.active_pt_channels();
        let tl_r = bb.active_thought_rank();
        let fdim = bb.feat_dim(eff_in);
        let sel1 = if bb.has_sel() { n1 } else { 0 };
        let sel2 = if bb.has_sel() { n2 } else { 0 };
        let fb1 = if bb.has_fb() { n1 } else { 0 };
        let fb2 = if bb.has_fb() { n2 } else { 0 };
        let dr1 = if bb.has_diode() { n1 } else { 0 };
        let dr2 = if bb.has_diode() { n2 } else { 0 };

        Self {
            b1_alpha: cur.take(n1),
            b1_omega: cur.take(n1),
            b1_in_w: cur.take(n1.saturating_mul(eff_in)),
            b1_beta: cur.take(sel1),
            b1_bdelta: cur.take(sel1),
            b1_sel_w: cur.take(sel1.saturating_mul(eff_in)),
            b1_qfb_re: cur.take(fb1),
            b1_qfb_im: cur.take(fb1),
            b1_vdr_re: cur.take(dr1),
            b1_vdr_im: cur.take(dr1),
            b2_alpha: cur.take(n2),
            b2_omega: cur.take(n2),
            b2_ax: cur.take(n2),
            b2_ay: cur.take(n2),
            b2_az: cur.take(n2),
            b2_dx: cur.take(n2),
            b2_dy: cur.take(n2),
            b2_dz: cur.take(n2),
            b2_in_w: cur.take(n2.saturating_mul(eff_in)),
            b2_beta: cur.take(sel2),
            b2_bdelta: cur.take(sel2),
            b2_sel_w: cur.take(sel2.saturating_mul(eff_in)),
            b2_qfb_x: cur.take(fb2),
            b2_qfb_y: cur.take(fb2),
            b2_qfb_z: cur.take(fb2),
            b2_vdr_x: cur.take(dr2),
            b2_vdr_y: cur.take(dr2),
            b2_vdr_z: cur.take(dr2),
            bf_alpha: cur.take(nf),
            bf_th: cur.take(nf.saturating_mul(6)),
            bf_u2: cur.take(nf),
            bf_u3: cur.take(nf),
            bf_d0: cur.take(nf),
            bf_d1: cur.take(nf),
            bf_d2: cur.take(nf),
            bf_d3: cur.take(nf),
            bf_in_w: cur.take(nf.saturating_mul(eff_in)),
            fp_alpha: cur.take(nfp),
            fp_omega: cur.take(nfp),
            fp_in_w: cur.take(nfp.saturating_mul(eff_in)),
            pt_beta_u: cur.take(npt),
            pt_in_w: cur.take(npt.saturating_mul(eff_in)),
            tl_w_down: cur.take(tl_r.saturating_mul(fdim)),
            tl_u_b1: cur.take(tl_r.saturating_mul(n1)),
            tl_u_b2x: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2y: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2z: cur.take(tl_r.saturating_mul(n2)),
        }
    }

    pub fn init(&mut self, bb: &BackboneConfig, eff_in: usize, seed: u64, copy_idx: usize) {
        let mut rng = splitmix64(
            seed ^ 0x5107_0000_0000_0001
                ^ ((copy_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let inv_root_in = inv_sqrt_newton_f32(eff_in.max(1) as f32);
        let has_sel = bb.has_sel();

        let n1 = bb.n_b1_2d;
        let den1 = n1.saturating_sub(1).max(1) as f32;
        for k in 0..n1 {
            let frac = total_div_f32(k as f32, den1, 0.5);
            let a0 = if bb.unitary_limit {
                0.0_f32
            } else {
                sanitize_f32(0.04 + 0.91 * frac * frac)
            };
            let sign = if (k & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            let w0 = sanitize_f32(sign * (0.28 + 2.00 * frac));
            let _ = total_set(self.b1_alpha, k, a0);
            let _ = total_set(self.b1_omega, k, w0);
            let woff = k.saturating_mul(eff_in);
            for j in 0..eff_in {
                let _ = total_set(
                    self.b1_in_w,
                    woff + j,
                    sanitize_f32(rand_signed_f32(&mut rng) * 0.45 * inv_root_in),
                );
                let r_sel = rand_signed_f32(&mut rng);
                if has_sel {
                    let _ = total_set(
                        self.b1_sel_w,
                        woff + j,
                        sanitize_f32(r_sel * 0.25 * inv_root_in),
                    );
                }
            }
        }
        self.b1_beta.fill(0.0);
        self.b1_bdelta.fill(0.0);
        self.b1_qfb_re.fill(0.0);
        self.b1_qfb_im.fill(0.0);
        self.b1_vdr_re.fill(0.0);
        self.b1_vdr_im.fill(0.0);

        let n2 = bb.n_b2_3d;
        let den2 = n2.saturating_sub(1).max(1) as f32;
        for s in 0..n2 {
            let frac = total_div_f32(s as f32, den2, 0.5);
            let a0 = if bb.unitary_limit {
                0.0_f32
            } else {
                sanitize_f32(0.04 + 0.72 * frac * frac)
            };
            let sign = if (s & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            let w0 = sanitize_f32(sign * (0.14 + 1.35 * frac));
            let _ = total_set(self.b2_alpha, s, a0);
            let _ = total_set(self.b2_omega, s, w0);

            let (e0, e1, e2) = norm3(
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
            );
            let _ = total_set(self.b2_ax, s, e0);
            let _ = total_set(self.b2_ay, s, e1);
            let _ = total_set(self.b2_az, s, e2);

            let (d0, d1, d2) = norm3(
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
            );
            let _ = total_set(self.b2_dx, s, d0);
            let _ = total_set(self.b2_dy, s, d1);
            let _ = total_set(self.b2_dz, s, d2);

            let woff = s.saturating_mul(eff_in);
            for j in 0..eff_in {
                let _ = total_set(
                    self.b2_in_w,
                    woff + j,
                    sanitize_f32(rand_signed_f32(&mut rng) * 0.45 * inv_root_in),
                );
                let r_sel = rand_signed_f32(&mut rng);
                if has_sel {
                    let _ = total_set(
                        self.b2_sel_w,
                        woff + j,
                        sanitize_f32(r_sel * 0.25 * inv_root_in),
                    );
                }
            }
        }
        self.b2_beta.fill(0.0);
        self.b2_bdelta.fill(0.0);
        self.b2_qfb_x.fill(0.0);
        self.b2_qfb_y.fill(0.0);
        self.b2_qfb_z.fill(0.0);
        self.b2_vdr_x.fill(0.0);
        self.b2_vdr_y.fill(0.0);
        self.b2_vdr_z.fill(0.0);

        let nf = bb.active_bf_slots();
        if nf > 0 {
            let [iu2, iu3] = bb.init_frac_u;
            let u2_0 = sanitize_f32(iu2).clamp(0.0, 1.0);
            let u3_0 = sanitize_f32(iu3).clamp(0.0, 1.0);
            let denf = nf.saturating_sub(1).max(1) as f32;
            for s in 0..nf {
                let frac = total_div_f32(s as f32, denf, 0.5);
                let a0 = if bb.unitary_limit {
                    0.0_f32
                } else {
                    sanitize_f32(0.04 + 0.72 * frac * frac)
                };
                let _ = total_set(self.bf_alpha, s, a0);
                let _ = total_set(self.bf_u2, s, u2_0);
                let _ = total_set(self.bf_u3, s, u3_0);

                let sign = if (s & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                let p_off = s.saturating_mul(6);
                let _ = total_set(self.bf_th, p_off, sanitize_f32(sign * (0.18 + 0.90 * frac)));
                for k in 1..6usize {
                    let mut v = rand_signed_f32(&mut rng) * 0.28;
                    if v.abs() < 0.08 {
                        v = if ((s + k) & 1) == 0 { 0.14 } else { -0.14 };
                    }
                    let _ = total_set(self.bf_th, p_off + k, sanitize_f32(v));
                }

                // Unit 4D drive direction with guaranteed non-zero projection in (0, 1) and higher axes
                let mut d0 = rand_signed_f32(&mut rng);
                let d1 = rand_signed_f32(&mut rng);
                let mut d2 = rand_signed_f32(&mut rng);
                let mut d3 = rand_signed_f32(&mut rng);
                if d0.abs() < 0.25 {
                    d0 = if (s & 1) == 0 { 0.55 } else { -0.55 };
                }
                if d2.abs() < 0.20 {
                    d2 = if (s & 1) == 0 { -0.40 } else { 0.40 };
                }
                if d3.abs() < 0.20 {
                    d3 = if ((s >> 1) & 1) == 0 { 0.40 } else { -0.40 };
                }
                let n2_d = sanitize_f32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3).max(1e-8);
                let inv_d = inv_sqrt_newton_f32(n2_d);
                let _ = total_set(self.bf_d0, s, sanitize_f32(d0 * inv_d));
                let _ = total_set(self.bf_d1, s, sanitize_f32(d1 * inv_d));
                let _ = total_set(self.bf_d2, s, sanitize_f32(d2 * inv_d));
                let _ = total_set(self.bf_d3, s, sanitize_f32(d3 * inv_d));

                let woff = s.saturating_mul(eff_in);
                for j in 0..eff_in {
                    let _ = total_set(
                        self.bf_in_w,
                        woff + j,
                        sanitize_f32(rand_signed_f32(&mut rng) * 0.45 * inv_root_in),
                    );
                }
            }
        }

        // M3-A optional Fractional Cayley Powers R^{1/3}, R^{2/3}, R^1 initialization
        let nfp = bb.active_fp_triads();
        if nfp > 0 {
            let den_fp = nfp.saturating_sub(1).max(1) as f32;
            for g in 0..nfp {
                let frac = total_div_f32(g as f32, den_fp, 0.5);
                let a0 = if bb.unitary_limit {
                    0.0_f32
                } else {
                    sanitize_f32(0.03 + 0.65 * frac * frac)
                };
                let sign = if (g & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                // Base micro-rotor omega so p=(1,2,3) spans complementary fractional harmonics
                let w0 = sanitize_f32(sign * (0.14 + 0.62 * frac));
                let _ = total_set(self.fp_alpha, g, a0);
                let _ = total_set(self.fp_omega, g, w0);
                let woff = g.saturating_mul(eff_in);
                for j in 0..eff_in {
                    let _ = total_set(
                        self.fp_in_w,
                        woff + j,
                        sanitize_f32(rand_signed_f32(&mut rng) * 0.45 * inv_root_in),
                    );
                }
            }
        }

        // M3-B optional Power-Law Memory Tails t^{-beta} initialization
        let npt = bb.active_pt_channels();
        if npt > 0 {
            let den_pt = npt.saturating_sub(1).max(1) as f32;
            for c in 0..npt {
                let frac = total_div_f32(c as f32, den_pt, 0.5);
                // Spread initial beta_u gently in [-0.6, +0.6] -> initial beta in [0.39, 1.11]
                let u0 = sanitize_f32(-0.6 + 1.2 * frac);
                let _ = total_set(self.pt_beta_u, c, u0);
                let woff = c.saturating_mul(eff_in);
                for j in 0..eff_in {
                    let _ = total_set(
                        self.pt_in_w,
                        woff + j,
                        sanitize_f32(rand_signed_f32(&mut rng) * 0.55 * inv_root_in),
                    );
                }
            }
        }

        // M2.1-A optional ThoughtLoop K=2 initialization (near-identity + anti-saddle non-zero seed)
        let tl_r = bb.active_thought_rank();
        if tl_r > 0 {
            let fdim = bb.feat_dim(eff_in).max(1);
            let inv_root_f = inv_sqrt_newton_f32(fdim as f32);
            for v in self.tl_w_down.iter_mut() {
                *v = sanitize_f32(rand_signed_f32(&mut rng) * 0.35 * inv_root_f);
            }
            for v in self.tl_u_b1.iter_mut() {
                *v = sanitize_f32(rand_signed_f32(&mut rng) * 0.04);
            }
            for v in self.tl_u_b2x.iter_mut() {
                *v = sanitize_f32(rand_signed_f32(&mut rng) * 0.04);
            }
            for v in self.tl_u_b2y.iter_mut() {
                *v = sanitize_f32(rand_signed_f32(&mut rng) * 0.04);
            }
            for v in self.tl_u_b2z.iter_mut() {
                *v = sanitize_f32(rand_signed_f32(&mut rng) * 0.04);
            }
        }
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(self.b1_alpha, 6.0, 0.25));
        f = f.saturating_add(scrub_slice_seu(self.b1_omega, 4.5, 0.30));
        f = f.saturating_add(scrub_slice_seu(self.b1_in_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_beta, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_bdelta, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_sel_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_qfb_re, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_qfb_im, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_vdr_re, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_vdr_im, 6.0, 0.0));

        f = f.saturating_add(scrub_slice_seu(self.b2_alpha, 6.0, 0.25));
        f = f.saturating_add(scrub_slice_seu(self.b2_omega, 4.5, 0.30));
        let f_ax = scrub_slice_seu(self.b2_ax, 2.0, 1.0)
            .saturating_add(scrub_slice_seu(self.b2_ay, 2.0, 0.0))
            .saturating_add(scrub_slice_seu(self.b2_az, 2.0, 0.0));
        f = f.saturating_add(f_ax);
        for s in 0..self.b2_ax.len().min(self.b2_ay.len()).min(self.b2_az.len()) {
            let x = total_get_copy(self.b2_ax, s, 1.0);
            let y = total_get_copy(self.b2_ay, s, 0.0);
            let z = total_get_copy(self.b2_az, s, 0.0);
            let n2 = sanitize_f32(x * x + y * y + z * z);
            if n2 <= 1e-12 {
                let _ = total_set(self.b2_ax, s, 1.0);
                let _ = total_set(self.b2_ay, s, 0.0);
                let _ = total_set(self.b2_az, s, 0.0);
                if f_ax == 0 { f = f.saturating_add(1); }
            } else if f_ax > 0 {
                let inv = inv_sqrt_newton_2step_f32(n2);
                let _ = total_set(self.b2_ax, s, sanitize_f32(x * inv));
                let _ = total_set(self.b2_ay, s, sanitize_f32(y * inv));
                let _ = total_set(self.b2_az, s, sanitize_f32(z * inv));
            }
        }
        let f_dx = scrub_slice_seu(self.b2_dx, 2.0, 1.0)
            .saturating_add(scrub_slice_seu(self.b2_dy, 2.0, 0.0))
            .saturating_add(scrub_slice_seu(self.b2_dz, 2.0, 0.0));
        f = f.saturating_add(f_dx);
        for s in 0..self.b2_dx.len().min(self.b2_dy.len()).min(self.b2_dz.len()) {
            let x = total_get_copy(self.b2_dx, s, 1.0);
            let y = total_get_copy(self.b2_dy, s, 0.0);
            let z = total_get_copy(self.b2_dz, s, 0.0);
            let n2 = sanitize_f32(x * x + y * y + z * z);
            if n2 <= 1e-12 {
                let _ = total_set(self.b2_dx, s, 1.0);
                let _ = total_set(self.b2_dy, s, 0.0);
                let _ = total_set(self.b2_dz, s, 0.0);
                if f_dx == 0 { f = f.saturating_add(1); }
            } else if f_dx > 0 {
                let inv = inv_sqrt_newton_2step_f32(n2);
                let _ = total_set(self.b2_dx, s, sanitize_f32(x * inv));
                let _ = total_set(self.b2_dy, s, sanitize_f32(y * inv));
                let _ = total_set(self.b2_dz, s, sanitize_f32(z * inv));
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.b2_in_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_beta, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_bdelta, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_sel_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_qfb_x, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_qfb_y, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_qfb_z, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_vdr_x, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_vdr_y, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_vdr_z, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_alpha, 6.0, 0.25));
        f = f.saturating_add(scrub_slice_seu(self.bf_th, 12.0, 0.0));
        for v in self.bf_u2.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 1.0 {
                *v = 0.25;
                f = f.saturating_add(1);
            }
        }
        for v in self.bf_u3.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 1.0 {
                *v = 0.25;
                f = f.saturating_add(1);
            }
        }
        let f_bfd = scrub_slice_seu(self.bf_d0, 2.0, 1.0)
            .saturating_add(scrub_slice_seu(self.bf_d1, 2.0, 0.0))
            .saturating_add(scrub_slice_seu(self.bf_d2, 2.0, 0.0))
            .saturating_add(scrub_slice_seu(self.bf_d3, 2.0, 0.0));
        f = f.saturating_add(f_bfd);
        for s in 0..self.bf_d0.len().min(self.bf_d1.len()).min(self.bf_d2.len()).min(self.bf_d3.len()) {
            let d0 = total_get_copy(self.bf_d0, s, 1.0);
            let d1 = total_get_copy(self.bf_d1, s, 0.0);
            let d2 = total_get_copy(self.bf_d2, s, 0.0);
            let d3 = total_get_copy(self.bf_d3, s, 0.0);
            let n2 = sanitize_f32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            if n2 <= 1e-12 {
                let _ = total_set(self.bf_d0, s, 1.0);
                let _ = total_set(self.bf_d1, s, 0.0);
                let _ = total_set(self.bf_d2, s, 0.0);
                let _ = total_set(self.bf_d3, s, 0.0);
                if f_bfd == 0 { f = f.saturating_add(1); }
            } else if f_bfd > 0 {
                let inv = inv_sqrt_newton_2step_f32(n2);
                let _ = total_set(self.bf_d0, s, sanitize_f32(d0 * inv));
                let _ = total_set(self.bf_d1, s, sanitize_f32(d1 * inv));
                let _ = total_set(self.bf_d2, s, sanitize_f32(d2 * inv));
                let _ = total_set(self.bf_d3, s, sanitize_f32(d3 * inv));
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.bf_in_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.fp_alpha, 6.0, 0.20));
        f = f.saturating_add(scrub_slice_seu(self.fp_omega, 4.5, 0.25));
        f = f.saturating_add(scrub_slice_seu(self.fp_in_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.pt_beta_u, 12.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.pt_in_w, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_w_down, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_u_b1, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_u_b2x, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_u_b2y, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_u_b2z, 4.0, 0.0));
        f
    }

    /// Injects genuine Bit-30 exponent SEU across ALL active backbone parameter bands (`C5` fix):
    /// Band 1, Band 2, Selectivity, Band F (M2-B), Band FP (M3-A), Band PT (M3-B), and ThoughtLoop (M2.1-A).
    pub fn inject_bit30_seu(&mut self) {
        let flip = |slice: &mut [f32]| {
            if let Some(v) = slice.get_mut(0) {
                let base = if !v.is_finite() || v.abs() < 1e-6 { 1.25_f32 } else { *v };
                *v = f32::from_bits(base.to_bits() ^ (1u32 << 30));
            }
        };
        flip(self.b1_alpha);
        flip(self.b2_in_w);
        flip(self.b1_beta);
        flip(self.b2_beta);
        flip(self.b1_qfb_re);
        flip(self.b2_qfb_x);
        flip(self.b1_vdr_re);
        flip(self.b2_vdr_x);
        flip(self.bf_u2);
        flip(self.bf_th);
        flip(self.bf_in_w);
        flip(self.fp_alpha);
        flip(self.fp_omega);
        flip(self.fp_in_w);
        flip(self.pt_beta_u);
        flip(self.pt_in_w);
        flip(self.tl_w_down);
        flip(self.tl_u_b1);
        flip(self.tl_u_b2x);
    }

    #[inline]
    pub fn as_ref(&self) -> BackboneParamsRef<'_> {
        BackboneParamsRef {
            b1_alpha: self.b1_alpha,
            b1_omega: self.b1_omega,
            b1_in_w: self.b1_in_w,
            b1_beta: self.b1_beta,
            b1_bdelta: self.b1_bdelta,
            b1_sel_w: self.b1_sel_w,
            b1_qfb_re: self.b1_qfb_re,
            b1_qfb_im: self.b1_qfb_im,
            b1_vdr_re: self.b1_vdr_re,
            b1_vdr_im: self.b1_vdr_im,
            b2_alpha: self.b2_alpha,
            b2_omega: self.b2_omega,
            b2_ax: self.b2_ax,
            b2_ay: self.b2_ay,
            b2_az: self.b2_az,
            b2_dx: self.b2_dx,
            b2_dy: self.b2_dy,
            b2_dz: self.b2_dz,
            b2_in_w: self.b2_in_w,
            b2_beta: self.b2_beta,
            b2_bdelta: self.b2_bdelta,
            b2_sel_w: self.b2_sel_w,
            b2_qfb_x: self.b2_qfb_x,
            b2_qfb_y: self.b2_qfb_y,
            b2_qfb_z: self.b2_qfb_z,
            b2_vdr_x: self.b2_vdr_x,
            b2_vdr_y: self.b2_vdr_y,
            b2_vdr_z: self.b2_vdr_z,
            bf_alpha: self.bf_alpha,
            bf_th: self.bf_th,
            bf_u2: self.bf_u2,
            bf_u3: self.bf_u3,
            bf_d0: self.bf_d0,
            bf_d1: self.bf_d1,
            bf_d2: self.bf_d2,
            bf_d3: self.bf_d3,
            bf_in_w: self.bf_in_w,
            fp_alpha: self.fp_alpha,
            fp_omega: self.fp_omega,
            fp_in_w: self.fp_in_w,
            pt_beta_u: self.pt_beta_u,
            pt_in_w: self.pt_in_w,
            tl_w_down: self.tl_w_down,
            tl_u_b1: self.tl_u_b1,
            tl_u_b2x: self.tl_u_b2x,
            tl_u_b2y: self.tl_u_b2y,
            tl_u_b2z: self.tl_u_b2z,
        }
    }
}

#[axiom_zero]
impl<'a> BackboneParamsRef<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorRef<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let n1 = bb.n_b1_2d;
        let n2 = bb.n_b2_3d;
        let nf = bb.active_bf_slots();
        let nfp = bb.active_fp_triads();
        let npt = bb.active_pt_channels();
        let tl_r = bb.active_thought_rank();
        let fdim = bb.feat_dim(eff_in);
        let sel1 = if bb.has_sel() { n1 } else { 0 };
        let sel2 = if bb.has_sel() { n2 } else { 0 };
        let fb1 = if bb.has_fb() { n1 } else { 0 };
        let fb2 = if bb.has_fb() { n2 } else { 0 };
        let dr1 = if bb.has_diode() { n1 } else { 0 };
        let dr2 = if bb.has_diode() { n2 } else { 0 };

        Self {
            b1_alpha: cur.take(n1),
            b1_omega: cur.take(n1),
            b1_in_w: cur.take(n1.saturating_mul(eff_in)),
            b1_beta: cur.take(sel1),
            b1_bdelta: cur.take(sel1),
            b1_sel_w: cur.take(sel1.saturating_mul(eff_in)),
            b1_qfb_re: cur.take(fb1),
            b1_qfb_im: cur.take(fb1),
            b1_vdr_re: cur.take(dr1),
            b1_vdr_im: cur.take(dr1),
            b2_alpha: cur.take(n2),
            b2_omega: cur.take(n2),
            b2_ax: cur.take(n2),
            b2_ay: cur.take(n2),
            b2_az: cur.take(n2),
            b2_dx: cur.take(n2),
            b2_dy: cur.take(n2),
            b2_dz: cur.take(n2),
            b2_in_w: cur.take(n2.saturating_mul(eff_in)),
            b2_beta: cur.take(sel2),
            b2_bdelta: cur.take(sel2),
            b2_sel_w: cur.take(sel2.saturating_mul(eff_in)),
            b2_qfb_x: cur.take(fb2),
            b2_qfb_y: cur.take(fb2),
            b2_qfb_z: cur.take(fb2),
            b2_vdr_x: cur.take(dr2),
            b2_vdr_y: cur.take(dr2),
            b2_vdr_z: cur.take(dr2),
            bf_alpha: cur.take(nf),
            bf_th: cur.take(nf.saturating_mul(6)),
            bf_u2: cur.take(nf),
            bf_u3: cur.take(nf),
            bf_d0: cur.take(nf),
            bf_d1: cur.take(nf),
            bf_d2: cur.take(nf),
            bf_d3: cur.take(nf),
            bf_in_w: cur.take(nf.saturating_mul(eff_in)),
            fp_alpha: cur.take(nfp),
            fp_omega: cur.take(nfp),
            fp_in_w: cur.take(nfp.saturating_mul(eff_in)),
            pt_beta_u: cur.take(npt),
            pt_in_w: cur.take(npt.saturating_mul(eff_in)),
            tl_w_down: cur.take(tl_r.saturating_mul(fdim)),
            tl_u_b1: cur.take(tl_r.saturating_mul(n1)),
            tl_u_b2x: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2y: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2z: cur.take(tl_r.saturating_mul(n2)),
        }
    }
}

// ============================================================================
// Backbone Gradients / Optimizer Scratchpad / Eligibility Traces (Identical Layout)
// ============================================================================

/// Shared SoA layout used for:
/// 1) Single shared backbone optimizer moments (`v_b1_*`, `v_b2_*`);
/// 2) Instant RTRL gradients (`g_b1_*`, `g_b2_*`);
/// 3) Optional RL eligibility traces (`e_b1_*`, `e_b2_*`).
pub struct BackboneGradViewMut<'a> {
    pub b1_alpha: &'a mut [f32],
    pub b1_omega: &'a mut [f32],
    pub b1_in_w: &'a mut [f32],
    pub b1_beta: &'a mut [f32],
    pub b1_bdelta: &'a mut [f32],
    pub b1_sel_w: &'a mut [f32],
    pub b1_qfb_re: &'a mut [f32],
    pub b1_qfb_im: &'a mut [f32],
    pub b1_vdr_re: &'a mut [f32],
    pub b1_vdr_im: &'a mut [f32],

    pub b2_alpha: &'a mut [f32],
    pub b2_omega: &'a mut [f32],
    pub b2_in_w: &'a mut [f32],
    pub b2_beta: &'a mut [f32],
    pub b2_bdelta: &'a mut [f32],
    pub b2_sel_w: &'a mut [f32],
    pub b2_qfb_x: &'a mut [f32],
    pub b2_qfb_y: &'a mut [f32],
    pub b2_qfb_z: &'a mut [f32],
    pub b2_vdr_x: &'a mut [f32],
    pub b2_vdr_y: &'a mut [f32],
    pub b2_vdr_z: &'a mut [f32],
    pub bf_alpha: &'a mut [f32],
    pub bf_th: &'a mut [f32],
    pub bf_u2: &'a mut [f32],
    pub bf_u3: &'a mut [f32],
    pub bf_in_w: &'a mut [f32],
    pub fp_alpha: &'a mut [f32],
    pub fp_omega: &'a mut [f32],
    pub fp_in_w: &'a mut [f32],
    pub pt_beta_u: &'a mut [f32],
    pub pt_in_w: &'a mut [f32],
    pub tl_w_down: &'a mut [f32],
    pub tl_u_b1: &'a mut [f32],
    pub tl_u_b2x: &'a mut [f32],
    pub tl_u_b2y: &'a mut [f32],
    pub tl_u_b2z: &'a mut [f32],
}

#[axiom_zero]
impl<'a> BackboneGradViewMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let n1 = bb.n_b1_2d;
        let n2 = bb.n_b2_3d;
        let nf = bb.active_bf_slots();
        let nfp = bb.active_fp_triads();
        let npt = bb.active_pt_channels();
        let tl_r = bb.active_thought_rank();
        let fdim = bb.feat_dim(eff_in);
        let sel1 = if bb.has_sel() { n1 } else { 0 };
        let sel2 = if bb.has_sel() { n2 } else { 0 };
        let fb1 = if bb.has_fb() { n1 } else { 0 };
        let fb2 = if bb.has_fb() { n2 } else { 0 };
        let dr1 = if bb.has_diode() { n1 } else { 0 };
        let dr2 = if bb.has_diode() { n2 } else { 0 };

        Self {
            b1_alpha: cur.take(n1),
            b1_omega: cur.take(n1),
            b1_in_w: cur.take(n1.saturating_mul(eff_in)),
            b1_beta: cur.take(sel1),
            b1_bdelta: cur.take(sel1),
            b1_sel_w: cur.take(sel1.saturating_mul(eff_in)),
            b1_qfb_re: cur.take(fb1),
            b1_qfb_im: cur.take(fb1),
            b1_vdr_re: cur.take(dr1),
            b1_vdr_im: cur.take(dr1),
            b2_alpha: cur.take(n2),
            b2_omega: cur.take(n2),
            b2_in_w: cur.take(n2.saturating_mul(eff_in)),
            b2_beta: cur.take(sel2),
            b2_bdelta: cur.take(sel2),
            b2_sel_w: cur.take(sel2.saturating_mul(eff_in)),
            b2_qfb_x: cur.take(fb2),
            b2_qfb_y: cur.take(fb2),
            b2_qfb_z: cur.take(fb2),
            b2_vdr_x: cur.take(dr2),
            b2_vdr_y: cur.take(dr2),
            b2_vdr_z: cur.take(dr2),
            bf_alpha: cur.take(nf),
            bf_th: cur.take(nf.saturating_mul(6)),
            bf_u2: cur.take(nf),
            bf_u3: cur.take(nf),
            bf_in_w: cur.take(nf.saturating_mul(eff_in)),
            fp_alpha: cur.take(nfp),
            fp_omega: cur.take(nfp),
            fp_in_w: cur.take(nfp.saturating_mul(eff_in)),
            pt_beta_u: cur.take(npt),
            pt_in_w: cur.take(npt.saturating_mul(eff_in)),
            tl_w_down: cur.take(tl_r.saturating_mul(fdim)),
            tl_u_b1: cur.take(tl_r.saturating_mul(n1)),
            tl_u_b2x: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2y: cur.take(tl_r.saturating_mul(n2)),
            tl_u_b2z: cur.take(tl_r.saturating_mul(n2)),
        }
    }

    pub fn fill(&mut self, val: f32) {
        self.b1_alpha.fill(val);
        self.b1_omega.fill(val);
        self.b1_in_w.fill(val);
        self.b1_beta.fill(val);
        self.b1_bdelta.fill(val);
        self.b1_sel_w.fill(val);
        self.b1_qfb_re.fill(val);
        self.b1_qfb_im.fill(val);
        self.b1_vdr_re.fill(val);
        self.b1_vdr_im.fill(val);
        self.b2_alpha.fill(val);
        self.b2_omega.fill(val);
        self.b2_in_w.fill(val);
        self.b2_beta.fill(val);
        self.b2_bdelta.fill(val);
        self.b2_sel_w.fill(val);
        self.b2_qfb_x.fill(val);
        self.b2_qfb_y.fill(val);
        self.b2_qfb_z.fill(val);
        self.b2_vdr_x.fill(val);
        self.b2_vdr_y.fill(val);
        self.b2_vdr_z.fill(val);
        self.bf_alpha.fill(val);
        self.bf_th.fill(val);
        self.bf_u2.fill(val);
        self.bf_u3.fill(val);
        self.bf_in_w.fill(val);
        self.fp_alpha.fill(val);
        self.fp_omega.fill(val);
        self.fp_in_w.fill(val);
        self.pt_beta_u.fill(val);
        self.pt_in_w.fill(val);
        self.tl_w_down.fill(val);
        self.tl_u_b1.fill(val);
        self.tl_u_b2x.fill(val);
        self.tl_u_b2y.fill(val);
        self.tl_u_b2z.fill(val);
    }

    pub fn scale(&mut self, decay: f32) {
        if decay <= 1e-6 {
            self.fill(0.0);
            return;
        }
        fast_scale(self.b1_alpha, decay);
        fast_scale(self.b1_omega, decay);
        fast_scale(self.b1_in_w, decay);
        fast_scale(self.b1_beta, decay);
        fast_scale(self.b1_bdelta, decay);
        fast_scale(self.b1_sel_w, decay);
        fast_scale(self.b1_qfb_re, decay);
        fast_scale(self.b1_qfb_im, decay);
        fast_scale(self.b1_vdr_re, decay);
        fast_scale(self.b1_vdr_im, decay);
        fast_scale(self.b2_alpha, decay);
        fast_scale(self.b2_omega, decay);
        fast_scale(self.b2_in_w, decay);
        fast_scale(self.b2_beta, decay);
        fast_scale(self.b2_bdelta, decay);
        fast_scale(self.b2_sel_w, decay);
        fast_scale(self.b2_qfb_x, decay);
        fast_scale(self.b2_qfb_y, decay);
        fast_scale(self.b2_qfb_z, decay);
        fast_scale(self.b2_vdr_x, decay);
        fast_scale(self.b2_vdr_y, decay);
        fast_scale(self.b2_vdr_z, decay);
        fast_scale(self.bf_alpha, decay);
        fast_scale(self.bf_th, decay);
        fast_scale(self.bf_u2, decay);
        fast_scale(self.bf_u3, decay);
        fast_scale(self.bf_in_w, decay);
        fast_scale(self.fp_alpha, decay);
        fast_scale(self.fp_omega, decay);
        fast_scale(self.fp_in_w, decay);
        fast_scale(self.pt_beta_u, decay);
        fast_scale(self.pt_in_w, decay);
        fast_scale(self.tl_w_down, decay);
        fast_scale(self.tl_u_b1, decay);
        fast_scale(self.tl_u_b2x, decay);
        fast_scale(self.tl_u_b2y, decay);
        fast_scale(self.tl_u_b2z, decay);
    }

    /// Scrubs ALL 37 slices of `BackboneGradViewMut` (used for `opt_bb`, `e_bb`, and `g_bb`, `C5` fix).
    /// When `non_negative == true`, also resets negative values (for RMSProp variance accumulators `opt_bb`).
    pub fn scrub_seu(&mut self, max_abs: f32, default_val: f32, non_negative: bool) -> u64 {
        let scrub = |slice: &mut [f32]| -> u64 {
            if !non_negative {
                return scrub_slice_seu(slice, max_abs, default_val);
            }
            let mut c = 0u64;
            for v in slice.iter_mut() {
                if !v.is_finite() || *v < 0.0 || *v > max_abs {
                    *v = default_val;
                    c = c.saturating_add(1);
                }
            }
            c
        };
        let mut f = 0u64;
        f = f.saturating_add(scrub(self.b1_alpha));
        f = f.saturating_add(scrub(self.b1_omega));
        f = f.saturating_add(scrub(self.b1_in_w));
        f = f.saturating_add(scrub(self.b1_beta));
        f = f.saturating_add(scrub(self.b1_bdelta));
        f = f.saturating_add(scrub(self.b1_sel_w));
        f = f.saturating_add(scrub(self.b1_qfb_re));
        f = f.saturating_add(scrub(self.b1_qfb_im));
        f = f.saturating_add(scrub(self.b1_vdr_re));
        f = f.saturating_add(scrub(self.b1_vdr_im));
        f = f.saturating_add(scrub(self.b2_alpha));
        f = f.saturating_add(scrub(self.b2_omega));
        f = f.saturating_add(scrub(self.b2_in_w));
        f = f.saturating_add(scrub(self.b2_beta));
        f = f.saturating_add(scrub(self.b2_bdelta));
        f = f.saturating_add(scrub(self.b2_sel_w));
        f = f.saturating_add(scrub(self.b2_qfb_x));
        f = f.saturating_add(scrub(self.b2_qfb_y));
        f = f.saturating_add(scrub(self.b2_qfb_z));
        f = f.saturating_add(scrub(self.b2_vdr_x));
        f = f.saturating_add(scrub(self.b2_vdr_y));
        f = f.saturating_add(scrub(self.b2_vdr_z));
        f = f.saturating_add(scrub(self.bf_alpha));
        f = f.saturating_add(scrub(self.bf_th));
        f = f.saturating_add(scrub(self.bf_u2));
        f = f.saturating_add(scrub(self.bf_u3));
        f = f.saturating_add(scrub(self.bf_in_w));
        f = f.saturating_add(scrub(self.fp_alpha));
        f = f.saturating_add(scrub(self.fp_omega));
        f = f.saturating_add(scrub(self.fp_in_w));
        f = f.saturating_add(scrub(self.pt_beta_u));
        f = f.saturating_add(scrub(self.pt_in_w));
        f = f.saturating_add(scrub(self.tl_w_down));
        f = f.saturating_add(scrub(self.tl_u_b1));
        f = f.saturating_add(scrub(self.tl_u_b2x));
        f = f.saturating_add(scrub(self.tl_u_b2y));
        f = f.saturating_add(scrub(self.tl_u_b2z));
        f
    }
}

// ============================================================================
// SoA RTRL Sensitivity Traces View
// ============================================================================

pub struct RtrlSensViewMut<'a> {
    // Band 1: (re, im) sensitivities
    pub s_b1_alpha_re: &'a mut [f32],
    pub s_b1_alpha_im: &'a mut [f32],
    pub s_b1_omega_re: &'a mut [f32],
    pub s_b1_omega_im: &'a mut [f32],
    pub s_b1_inw_re: &'a mut [f32],
    pub s_b1_inw_im: &'a mut [f32],
    pub s_b1_beta_re: &'a mut [f32],
    pub s_b1_beta_im: &'a mut [f32],
    pub s_b1_bdelta_re: &'a mut [f32],
    pub s_b1_bdelta_im: &'a mut [f32],
    pub s_b1_selw_re: &'a mut [f32],
    pub s_b1_selw_im: &'a mut [f32],
    pub s_b1_qfb_pr_re: &'a mut [f32],
    pub s_b1_qfb_pr_im: &'a mut [f32],
    pub s_b1_qfb_pi_re: &'a mut [f32],
    pub s_b1_qfb_pi_im: &'a mut [f32],
    pub s_b1_vdr_pr_re: &'a mut [f32],
    pub s_b1_vdr_pr_im: &'a mut [f32],
    pub s_b1_vdr_pi_re: &'a mut [f32],
    pub s_b1_vdr_pi_im: &'a mut [f32],
    // Band 2: (x, y, z) sensitivities
    pub s_b2_alpha_x: &'a mut [f32],
    pub s_b2_alpha_y: &'a mut [f32],
    pub s_b2_alpha_z: &'a mut [f32],
    pub s_b2_omega_x: &'a mut [f32],
    pub s_b2_omega_y: &'a mut [f32],
    pub s_b2_omega_z: &'a mut [f32],
    pub s_b2_inw_x: &'a mut [f32],
    pub s_b2_inw_y: &'a mut [f32],
    pub s_b2_inw_z: &'a mut [f32],
    pub s_b2_beta_x: &'a mut [f32],
    pub s_b2_beta_y: &'a mut [f32],
    pub s_b2_beta_z: &'a mut [f32],
    pub s_b2_bdelta_x: &'a mut [f32],
    pub s_b2_bdelta_y: &'a mut [f32],
    pub s_b2_bdelta_z: &'a mut [f32],
    pub s_b2_selw_x: &'a mut [f32],
    pub s_b2_selw_y: &'a mut [f32],
    pub s_b2_selw_z: &'a mut [f32],
    pub s_b2_qfb_px_x: &'a mut [f32],
    pub s_b2_qfb_px_y: &'a mut [f32],
    pub s_b2_qfb_px_z: &'a mut [f32],
    pub s_b2_qfb_py_x: &'a mut [f32],
    pub s_b2_qfb_py_y: &'a mut [f32],
    pub s_b2_qfb_py_z: &'a mut [f32],
    pub s_b2_qfb_pz_x: &'a mut [f32],
    pub s_b2_qfb_pz_y: &'a mut [f32],
    pub s_b2_qfb_pz_z: &'a mut [f32],
    pub s_b2_vdr_px_x: &'a mut [f32],
    pub s_b2_vdr_px_y: &'a mut [f32],
    pub s_b2_vdr_px_z: &'a mut [f32],
    pub s_b2_vdr_py_x: &'a mut [f32],
    pub s_b2_vdr_py_y: &'a mut [f32],
    pub s_b2_vdr_py_z: &'a mut [f32],
    pub s_b2_vdr_pz_x: &'a mut [f32],
    pub s_b2_vdr_pz_y: &'a mut [f32],
    pub s_b2_vdr_pz_z: &'a mut [f32],
    // Band F: (x0, x1, x2, x3) sensitivities (0 floats when disabled)
    pub s_bf_alpha_0: &'a mut [f32],
    pub s_bf_alpha_1: &'a mut [f32],
    pub s_bf_alpha_2: &'a mut [f32],
    pub s_bf_alpha_3: &'a mut [f32],
    pub s_bf_th_0: &'a mut [f32],
    pub s_bf_th_1: &'a mut [f32],
    pub s_bf_th_2: &'a mut [f32],
    pub s_bf_th_3: &'a mut [f32],
    pub s_bf_u2_0: &'a mut [f32],
    pub s_bf_u2_1: &'a mut [f32],
    pub s_bf_u2_2: &'a mut [f32],
    pub s_bf_u2_3: &'a mut [f32],
    pub s_bf_u3_0: &'a mut [f32],
    pub s_bf_u3_1: &'a mut [f32],
    pub s_bf_u3_2: &'a mut [f32],
    pub s_bf_u3_3: &'a mut [f32],
    pub s_bf_inw_0: &'a mut [f32],
    pub s_bf_inw_1: &'a mut [f32],
    pub s_bf_inw_2: &'a mut [f32],
    pub s_bf_inw_3: &'a mut [f32],
    // M3-A FracPowerBand: 3*G sub-rotors x (re, im) sensitivities (0 floats when disabled)
    pub s_fp_alpha_re: &'a mut [f32],
    pub s_fp_alpha_im: &'a mut [f32],
    pub s_fp_omega_re: &'a mut [f32],
    pub s_fp_omega_im: &'a mut [f32],
    pub s_fp_inw_re: &'a mut [f32],
    pub s_fp_inw_im: &'a mut [f32],
    // M3-B PowerLawTailBand: SINGLE shared filtered input [MODULAR_PT_SCALES * eff_in] (0 floats when disabled)
    pub s_pt_x_filt: &'a mut [f32],
}

#[axiom_zero]
impl<'a> RtrlSensViewMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, bb: &BackboneConfig, eff_in: usize) -> Self {
        let n1 = bb.n_b1_2d;
        let n2 = bb.n_b2_3d;
        let nf = bb.active_bf_slots();
        let nf6 = nf.saturating_mul(6);
        let nfe = nf.saturating_mul(eff_in);
        let fps = bb.fp_slots();
        let fpse = fps.saturating_mul(eff_in);
        let spt_len = if bb.active_pt_channels() > 0 {
            MODULAR_PT_SCALES.saturating_mul(eff_in)
        } else {
            0
        };
        let n1e = n1.saturating_mul(eff_in);
        let n2e = n2.saturating_mul(eff_in);
        let sel1 = if bb.has_sel() { n1 } else { 0 };
        let sel1e = if bb.has_sel() { n1e } else { 0 };
        let sel2 = if bb.has_sel() { n2 } else { 0 };
        let sel2e = if bb.has_sel() { n2e } else { 0 };
        let fb1 = if bb.has_fb() { n1 } else { 0 };
        let fb2 = if bb.has_fb() { n2 } else { 0 };
        let dr1 = if bb.has_diode() { n1 } else { 0 };
        let dr2 = if bb.has_diode() { n2 } else { 0 };

        Self {
            s_b1_alpha_re: cur.take(n1),
            s_b1_alpha_im: cur.take(n1),
            s_b1_omega_re: cur.take(n1),
            s_b1_omega_im: cur.take(n1),
            s_b1_inw_re: cur.take(n1e),
            s_b1_inw_im: cur.take(n1e),
            s_b1_beta_re: cur.take(sel1),
            s_b1_beta_im: cur.take(sel1),
            s_b1_bdelta_re: cur.take(sel1),
            s_b1_bdelta_im: cur.take(sel1),
            s_b1_selw_re: cur.take(sel1e),
            s_b1_selw_im: cur.take(sel1e),
            s_b1_qfb_pr_re: cur.take(fb1),
            s_b1_qfb_pr_im: cur.take(fb1),
            s_b1_qfb_pi_re: cur.take(fb1),
            s_b1_qfb_pi_im: cur.take(fb1),
            s_b1_vdr_pr_re: cur.take(dr1),
            s_b1_vdr_pr_im: cur.take(dr1),
            s_b1_vdr_pi_re: cur.take(dr1),
            s_b1_vdr_pi_im: cur.take(dr1),
            s_b2_alpha_x: cur.take(n2),
            s_b2_alpha_y: cur.take(n2),
            s_b2_alpha_z: cur.take(n2),
            s_b2_omega_x: cur.take(n2),
            s_b2_omega_y: cur.take(n2),
            s_b2_omega_z: cur.take(n2),
            s_b2_inw_x: cur.take(n2e),
            s_b2_inw_y: cur.take(n2e),
            s_b2_inw_z: cur.take(n2e),
            s_b2_beta_x: cur.take(sel2),
            s_b2_beta_y: cur.take(sel2),
            s_b2_beta_z: cur.take(sel2),
            s_b2_bdelta_x: cur.take(sel2),
            s_b2_bdelta_y: cur.take(sel2),
            s_b2_bdelta_z: cur.take(sel2),
            s_b2_selw_x: cur.take(sel2e),
            s_b2_selw_y: cur.take(sel2e),
            s_b2_selw_z: cur.take(sel2e),
            s_b2_qfb_px_x: cur.take(fb2),
            s_b2_qfb_px_y: cur.take(fb2),
            s_b2_qfb_px_z: cur.take(fb2),
            s_b2_qfb_py_x: cur.take(fb2),
            s_b2_qfb_py_y: cur.take(fb2),
            s_b2_qfb_py_z: cur.take(fb2),
            s_b2_qfb_pz_x: cur.take(fb2),
            s_b2_qfb_pz_y: cur.take(fb2),
            s_b2_qfb_pz_z: cur.take(fb2),
            s_b2_vdr_px_x: cur.take(dr2),
            s_b2_vdr_px_y: cur.take(dr2),
            s_b2_vdr_px_z: cur.take(dr2),
            s_b2_vdr_py_x: cur.take(dr2),
            s_b2_vdr_py_y: cur.take(dr2),
            s_b2_vdr_py_z: cur.take(dr2),
            s_b2_vdr_pz_x: cur.take(dr2),
            s_b2_vdr_pz_y: cur.take(dr2),
            s_b2_vdr_pz_z: cur.take(dr2),
            s_bf_alpha_0: cur.take(nf),
            s_bf_alpha_1: cur.take(nf),
            s_bf_alpha_2: cur.take(nf),
            s_bf_alpha_3: cur.take(nf),
            s_bf_th_0: cur.take(nf6),
            s_bf_th_1: cur.take(nf6),
            s_bf_th_2: cur.take(nf6),
            s_bf_th_3: cur.take(nf6),
            s_bf_u2_0: cur.take(nf),
            s_bf_u2_1: cur.take(nf),
            s_bf_u2_2: cur.take(nf),
            s_bf_u2_3: cur.take(nf),
            s_bf_u3_0: cur.take(nf),
            s_bf_u3_1: cur.take(nf),
            s_bf_u3_2: cur.take(nf),
            s_bf_u3_3: cur.take(nf),
            s_bf_inw_0: cur.take(nfe),
            s_bf_inw_1: cur.take(nfe),
            s_bf_inw_2: cur.take(nfe),
            s_bf_inw_3: cur.take(nfe),
            s_fp_alpha_re: cur.take(fps),
            s_fp_alpha_im: cur.take(fps),
            s_fp_omega_re: cur.take(fps),
            s_fp_omega_im: cur.take(fps),
            s_fp_inw_re: cur.take(fpse),
            s_fp_inw_im: cur.take(fpse),
            s_pt_x_filt: cur.take(spt_len),
        }
    }

    pub fn clear(&mut self) {
        self.s_b1_alpha_re.fill(0.0);
        self.s_b1_alpha_im.fill(0.0);
        self.s_b1_omega_re.fill(0.0);
        self.s_b1_omega_im.fill(0.0);
        self.s_b1_inw_re.fill(0.0);
        self.s_b1_inw_im.fill(0.0);
        self.s_b1_beta_re.fill(0.0);
        self.s_b1_beta_im.fill(0.0);
        self.s_b1_bdelta_re.fill(0.0);
        self.s_b1_bdelta_im.fill(0.0);
        self.s_b1_selw_re.fill(0.0);
        self.s_b1_selw_im.fill(0.0);
        self.s_b1_qfb_pr_re.fill(0.0);
        self.s_b1_qfb_pr_im.fill(0.0);
        self.s_b1_qfb_pi_re.fill(0.0);
        self.s_b1_qfb_pi_im.fill(0.0);
        self.s_b1_vdr_pr_re.fill(0.0);
        self.s_b1_vdr_pr_im.fill(0.0);
        self.s_b1_vdr_pi_re.fill(0.0);
        self.s_b1_vdr_pi_im.fill(0.0);

        self.s_b2_alpha_x.fill(0.0);
        self.s_b2_alpha_y.fill(0.0);
        self.s_b2_alpha_z.fill(0.0);
        self.s_b2_omega_x.fill(0.0);
        self.s_b2_omega_y.fill(0.0);
        self.s_b2_omega_z.fill(0.0);
        self.s_b2_inw_x.fill(0.0);
        self.s_b2_inw_y.fill(0.0);
        self.s_b2_inw_z.fill(0.0);
        self.s_b2_beta_x.fill(0.0);
        self.s_b2_beta_y.fill(0.0);
        self.s_b2_beta_z.fill(0.0);
        self.s_b2_bdelta_x.fill(0.0);
        self.s_b2_bdelta_y.fill(0.0);
        self.s_b2_bdelta_z.fill(0.0);
        self.s_b2_selw_x.fill(0.0);
        self.s_b2_selw_y.fill(0.0);
        self.s_b2_selw_z.fill(0.0);
        self.s_b2_qfb_px_x.fill(0.0);
        self.s_b2_qfb_px_y.fill(0.0);
        self.s_b2_qfb_px_z.fill(0.0);
        self.s_b2_qfb_py_x.fill(0.0);
        self.s_b2_qfb_py_y.fill(0.0);
        self.s_b2_qfb_py_z.fill(0.0);
        self.s_b2_qfb_pz_x.fill(0.0);
        self.s_b2_qfb_pz_y.fill(0.0);
        self.s_b2_qfb_pz_z.fill(0.0);
        self.s_b2_vdr_px_x.fill(0.0);
        self.s_b2_vdr_px_y.fill(0.0);
        self.s_b2_vdr_px_z.fill(0.0);
        self.s_b2_vdr_py_x.fill(0.0);
        self.s_b2_vdr_py_y.fill(0.0);
        self.s_b2_vdr_py_z.fill(0.0);
        self.s_b2_vdr_pz_x.fill(0.0);
        self.s_b2_vdr_pz_y.fill(0.0);
        self.s_b2_vdr_pz_z.fill(0.0);
        self.s_bf_alpha_0.fill(0.0);
        self.s_bf_alpha_1.fill(0.0);
        self.s_bf_alpha_2.fill(0.0);
        self.s_bf_alpha_3.fill(0.0);
        self.s_bf_th_0.fill(0.0);
        self.s_bf_th_1.fill(0.0);
        self.s_bf_th_2.fill(0.0);
        self.s_bf_th_3.fill(0.0);
        self.s_bf_u2_0.fill(0.0);
        self.s_bf_u2_1.fill(0.0);
        self.s_bf_u2_2.fill(0.0);
        self.s_bf_u2_3.fill(0.0);
        self.s_bf_u3_0.fill(0.0);
        self.s_bf_u3_1.fill(0.0);
        self.s_bf_u3_2.fill(0.0);
        self.s_bf_u3_3.fill(0.0);
        self.s_bf_inw_0.fill(0.0);
        self.s_bf_inw_1.fill(0.0);
        self.s_bf_inw_2.fill(0.0);
        self.s_bf_inw_3.fill(0.0);
        self.s_fp_alpha_re.fill(0.0);
        self.s_fp_alpha_im.fill(0.0);
        self.s_fp_omega_re.fill(0.0);
        self.s_fp_omega_im.fill(0.0);
        self.s_fp_inw_re.fill(0.0);
        self.s_fp_inw_im.fill(0.0);
        self.s_pt_x_filt.fill(0.0);
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(self.s_b1_alpha_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_alpha_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_omega_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_omega_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_inw_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_inw_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_beta_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_beta_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_bdelta_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_bdelta_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_selw_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_selw_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_qfb_pr_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_qfb_pr_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_qfb_pi_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_qfb_pi_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_vdr_pr_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_vdr_pr_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_vdr_pi_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b1_vdr_pi_im, 64.0, 0.0));

        f = f.saturating_add(scrub_slice_seu(self.s_b2_alpha_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_alpha_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_alpha_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_omega_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_omega_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_omega_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_inw_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_inw_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_inw_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_beta_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_beta_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_beta_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_bdelta_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_bdelta_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_bdelta_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_selw_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_selw_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_selw_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_px_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_px_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_px_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_py_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_py_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_py_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_pz_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_pz_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_qfb_pz_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_px_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_px_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_px_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_py_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_py_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_py_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_pz_x, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_pz_y, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_b2_vdr_pz_z, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_alpha_0, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_alpha_1, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_alpha_2, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_alpha_3, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_th_0, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_th_1, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_th_2, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_th_3, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u2_0, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u2_1, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u2_2, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u2_3, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u3_0, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u3_1, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u3_2, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_u3_3, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_inw_0, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_inw_1, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_inw_2, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_bf_inw_3, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_alpha_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_alpha_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_omega_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_omega_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_inw_re, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_fp_inw_im, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.s_pt_x_filt, 512.0, 0.0));
        f
    }
}

#[axiom_zero]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_soa4_into(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    dst0: &mut [f32],
    dst1: &mut [f32],
    dst2: &mut [f32],
    dst3: &mut [f32],
    eps_rms: f32,
    exact: bool,
) -> f32 {
    let n = x0.len().min(x1.len()).min(x2.len()).min(x3.len());
    if n == 0 {
        return 1.0;
    }
    let inv_4n = total_div_f32(1.0, (n.saturating_mul(4)) as f32, 1.0);
    let mut sum_sq = 0.0_f32;
    for i in 0..n {
        let s0 = sanitize_bounded_f32(total_get_copy(x0, i, 0.0), 1e6);
        let s1 = sanitize_bounded_f32(total_get_copy(x1, i, 0.0), 1e6);
        let s2 = sanitize_bounded_f32(total_get_copy(x2, i, 0.0), 1e6);
        let s3 = sanitize_bounded_f32(total_get_copy(x3, i, 0.0), 1e6);
        sum_sq = sanitize_f32(sum_sq + s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3);
    }
    let a = sanitize_f32(sum_sq * inv_4n + eps_rms).max(1e-8);
    let inv_rms = inv_sqrt_select(a, exact);
    for i in 0..n {
        let s0 = sanitize_bounded_f32(total_get_copy(x0, i, 0.0), 1e6);
        let s1 = sanitize_bounded_f32(total_get_copy(x1, i, 0.0), 1e6);
        let s2 = sanitize_bounded_f32(total_get_copy(x2, i, 0.0), 1e6);
        let s3 = sanitize_bounded_f32(total_get_copy(x3, i, 0.0), 1e6);
        let _ = total_set(dst0, i, sanitize_f32(s0 * inv_rms));
        let _ = total_set(dst1, i, sanitize_f32(s1 * inv_rms));
        let _ = total_set(dst2, i, sanitize_f32(s2 * inv_rms));
        let _ = total_set(dst3, i, sanitize_f32(s3 * inv_rms));
    }
    inv_rms
}

#[axiom_zero]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_soa4_backward(
    gn0: &[f32],
    gn1: &[f32],
    gn2: &[f32],
    gn3: &[f32],
    n0: &[f32],
    n1: &[f32],
    n2: &[f32],
    n3: &[f32],
    inv_rms: f32,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    let n = n0.len().min(n1.len()).min(n2.len()).min(n3.len());
    if n == 0 {
        return;
    }
    let inv_4n = total_div_f32(1.0, (n.saturating_mul(4)) as f32, 1.0);
    let mut dot = 0.0_f32;
    for i in 0..n {
        dot = sanitize_f32(
            dot + total_get_copy(gn0, i, 0.0) * total_get_copy(n0, i, 0.0)
                + total_get_copy(gn1, i, 0.0) * total_get_copy(n1, i, 0.0)
                + total_get_copy(gn2, i, 0.0) * total_get_copy(n2, i, 0.0)
                + total_get_copy(gn3, i, 0.0) * total_get_copy(n3, i, 0.0),
        );
    }
    let coeff = sanitize_f32(dot * inv_4n);
    for i in 0..n {
        let _ = total_set(out0, i, sanitize_f32(inv_rms * (total_get_copy(gn0, i, 0.0) - coeff * total_get_copy(n0, i, 0.0))));
        let _ = total_set(out1, i, sanitize_f32(inv_rms * (total_get_copy(gn1, i, 0.0) - coeff * total_get_copy(n1, i, 0.0))));
        let _ = total_set(out2, i, sanitize_f32(inv_rms * (total_get_copy(gn2, i, 0.0) - coeff * total_get_copy(n2, i, 0.0))));
        let _ = total_set(out3, i, sanitize_f32(inv_rms * (total_get_copy(gn3, i, 0.0) - coeff * total_get_copy(n3, i, 0.0))));
    }
}

// ============================================================================
// SoA RMSNorm Helpers (2D & 3D, 0% `.sqrt()`)
// ============================================================================

#[axiom_zero]
#[inline]
pub fn rmsnorm_soa2_into(
    re: &[f32],
    im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    eps_rms: f32,
    exact: bool,
) -> f32 {
    let n = re.len().min(im.len());
    if n == 0 {
        return 1.0;
    }
    let inv_2n = total_div_f32(1.0, (n.saturating_mul(2)) as f32, 1.0);
    let mut sum_sq = 0.0_f32;
    for (&r, &m) in re.iter().take(n).zip(im.iter().take(n)) {
        let sr = sanitize_bounded_f32(r, 1e6);
        let sm = sanitize_bounded_f32(m, 1e6);
        sum_sq = sanitize_f32(sum_sq + sr * sr + sm * sm);
    }
    let a = sanitize_f32(sum_sq * inv_2n + eps_rms).max(1e-8);
    let inv_rms = inv_sqrt_select(a, exact);
    for (d, &r) in dst_re.iter_mut().take(n).zip(re.iter().take(n)) {
        *d = sanitize_f32(sanitize_bounded_f32(r, 1e6) * inv_rms);
    }
    for (d, &m) in dst_im.iter_mut().take(n).zip(im.iter().take(n)) {
        *d = sanitize_f32(sanitize_bounded_f32(m, 1e6) * inv_rms);
    }
    inv_rms
}

#[axiom_zero]
#[inline]
pub fn rmsnorm_soa2_backward(
    gn_re: &[f32],
    gn_im: &[f32],
    n_re: &[f32],
    n_im: &[f32],
    inv_rms: f32,
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    let n = n_re.len().min(n_im.len()).min(gn_re.len()).min(gn_im.len());
    if n == 0 {
        return;
    }
    let inv_2n = total_div_f32(1.0, (n.saturating_mul(2)) as f32, 1.0);
    let mut dot = 0.0_f32;
    for i in 0..n {
        let gr = total_get_copy(gn_re, i, 0.0);
        let gi = total_get_copy(gn_im, i, 0.0);
        let hr = total_get_copy(n_re, i, 0.0);
        let hi = total_get_copy(n_im, i, 0.0);
        dot = sanitize_f32(dot + gr * hr + gi * hi);
    }
    let coeff = sanitize_f32(dot * inv_2n);
    for i in 0..n {
        let gr = total_get_copy(gn_re, i, 0.0);
        let gi = total_get_copy(gn_im, i, 0.0);
        let hr = total_get_copy(n_re, i, 0.0);
        let hi = total_get_copy(n_im, i, 0.0);
        let _ = total_set(out_re, i, sanitize_f32(inv_rms * (gr - coeff * hr)));
        let _ = total_set(out_im, i, sanitize_f32(inv_rms * (gi - coeff * hi)));
    }
}

#[axiom_zero]
#[inline]
pub fn rmsnorm_soa3_into(
    x: &[f32],
    y: &[f32],
    z: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    dst_z: &mut [f32],
    eps_rms: f32,
    exact: bool,
) -> f32 {
    let n = x.len().min(y.len()).min(z.len());
    if n == 0 {
        return 1.0;
    }
    let inv_3n = total_div_f32(1.0, (n.saturating_mul(3)) as f32, 1.0);
    let mut sum_sq = 0.0_f32;
    for i in 0..n {
        let sx = sanitize_bounded_f32(total_get_copy(x, i, 0.0), 1e6);
        let sy = sanitize_bounded_f32(total_get_copy(y, i, 0.0), 1e6);
        let sz = sanitize_bounded_f32(total_get_copy(z, i, 0.0), 1e6);
        sum_sq = sanitize_f32(sum_sq + sx * sx + sy * sy + sz * sz);
    }
    let a = sanitize_f32(sum_sq * inv_3n + eps_rms).max(1e-8);
    let inv_rms = inv_sqrt_select(a, exact);
    for (d, &v) in dst_x.iter_mut().take(n).zip(x.iter().take(n)) {
        *d = sanitize_f32(sanitize_bounded_f32(v, 1e6) * inv_rms);
    }
    for (d, &v) in dst_y.iter_mut().take(n).zip(y.iter().take(n)) {
        *d = sanitize_f32(sanitize_bounded_f32(v, 1e6) * inv_rms);
    }
    for (d, &v) in dst_z.iter_mut().take(n).zip(z.iter().take(n)) {
        *d = sanitize_f32(sanitize_bounded_f32(v, 1e6) * inv_rms);
    }
    inv_rms
}

#[axiom_zero]
#[inline]
pub fn rmsnorm_soa3_backward(
    gn_x: &[f32],
    gn_y: &[f32],
    gn_z: &[f32],
    n_x: &[f32],
    n_y: &[f32],
    n_z: &[f32],
    inv_rms: f32,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_z: &mut [f32],
) {
    let n = n_x.len().min(n_y.len()).min(n_z.len());
    if n == 0 {
        return;
    }
    let inv_3n = total_div_f32(1.0, (n.saturating_mul(3)) as f32, 1.0);
    let mut dot = 0.0_f32;
    for i in 0..n {
        let gx = total_get_copy(gn_x, i, 0.0);
        let gy = total_get_copy(gn_y, i, 0.0);
        let gz = total_get_copy(gn_z, i, 0.0);
        let hx = total_get_copy(n_x, i, 0.0);
        let hy = total_get_copy(n_y, i, 0.0);
        let hz = total_get_copy(n_z, i, 0.0);
        dot = sanitize_f32(dot + gx * hx + gy * hy + gz * hz);
    }
    let coeff = sanitize_f32(dot * inv_3n);
    for i in 0..n {
        let gx = total_get_copy(gn_x, i, 0.0);
        let gy = total_get_copy(gn_y, i, 0.0);
        let gz = total_get_copy(gn_z, i, 0.0);
        let hx = total_get_copy(n_x, i, 0.0);
        let hy = total_get_copy(n_y, i, 0.0);
        let hz = total_get_copy(n_z, i, 0.0);
        let _ = total_set(out_x, i, sanitize_f32(inv_rms * (gx - coeff * hx)));
        let _ = total_set(out_y, i, sanitize_f32(inv_rms * (gy - coeff * hy)));
        let _ = total_set(out_z, i, sanitize_f32(inv_rms * (gz - coeff * hz)));
    }
}

// ============================================================================
// Generalized Cross-Scale P1 Non-Linear Block (J-XOR + Cross3D + 2ndMoment)
// ============================================================================

/// Generalized P1 non-linear block operating on SoA Band 1 & Band 2 normalized features:
/// - Cross-scale `symplectic_j_xor_2d` pairs `(i, i + half)` (works for ANY `n_b1 >= 4`, `n_nl_pairs >= 0`,
///   and matches `v0.5.1` pairing identically when `n_b1 = 16, n_nl_pairs = 3`);
/// - Cross-scale `cross_3d_pair` on Band 2 (`0 × half2`, and `half2-1 × n2-1` when `n_b2 >= 4`);
/// - 4 unbiased 2nd-moment energy contrasts on Band 1 quarters + fastest 4 slots.
#[axiom_zero]
pub fn compute_nl_features_soa(
    bb: &BackboneConfig,
    b1n_re: &[f32],
    b1n_im: &[f32],
    b2n_x: &[f32],
    b2n_y: &[f32],
    b2n_z: &[f32],
    out_nl: &mut [f32],
) {
    let nl_dim = bb.nl_dim();
    if nl_dim == 0 || out_nl.len() < nl_dim {
        return;
    }
    let n1 = bb.n_b1_2d;
    let n2 = bb.n_b2_3d;
    let half1 = n1 >> 1;
    let exact = bb.exact_inv_sqrt;

    // 1. Cross-scale symplectic J-XOR pairs on Band 1
    for p in 0..bb.n_nl_pairs {
        let out_off = p.saturating_mul(2);
        let res = if p == 0 {
            symplectic_j_xor_2d(
                (total_get_copy(b1n_re, 0, 0.0), total_get_copy(b1n_re, 1, 0.0)),
                (total_get_copy(b1n_re, half1, 0.0), total_get_copy(b1n_re, half1 + 1, 0.0)),
                exact,
            )
        } else if p == 1 {
            let f0 = n1.saturating_sub(4);
            symplectic_j_xor_2d(
                (total_get_copy(b1n_re, f0, 0.0), total_get_copy(b1n_re, f0 + 1, 0.0)),
                (total_get_copy(b1n_re, f0 + 2, 0.0), total_get_copy(b1n_re, f0 + 3, 0.0)),
                exact,
            )
        } else {
            let s = total_rem_usize(p, half1, 0);
            let s2 = s.saturating_add(half1);
            symplectic_j_xor_2d(
                (total_get_copy(b1n_re, s, 0.0), total_get_copy(b1n_im, s, 0.0)),
                (total_get_copy(b1n_re, s2, 0.0), total_get_copy(b1n_im, s2, 0.0)),
                exact,
            )
        };
        let _ = total_set(out_nl, out_off, res.0);
        let _ = total_set(out_nl, out_off + 1, res.1);
    }

    // 2. Cross-scale 3D cross products on Band 2
    let off_c = bb.n_nl_pairs.saturating_mul(2);
    let c_pairs = bb.cross3d_pairs();
    let half2 = n2 >> 1;
    if c_pairs >= 1 {
        let c0 = cross_3d_pair(
            (total_get_copy(b2n_x, 0, 0.0), total_get_copy(b2n_y, 0, 0.0), total_get_copy(b2n_z, 0, 0.0)),
            (total_get_copy(b2n_x, half2, 0.0), total_get_copy(b2n_y, half2, 0.0), total_get_copy(b2n_z, half2, 0.0)),
        );
        let _ = total_set(out_nl, off_c, c0.0);
        let _ = total_set(out_nl, off_c + 1, c0.1);
        let _ = total_set(out_nl, off_c + 2, c0.2);
    }
    if c_pairs >= 2 {
        let a = half2.saturating_sub(1);
        let b = n2.saturating_sub(1);
        let c1 = cross_3d_pair(
            (total_get_copy(b2n_x, a, 0.0), total_get_copy(b2n_y, a, 0.0), total_get_copy(b2n_z, a, 0.0)),
            (total_get_copy(b2n_x, b, 0.0), total_get_copy(b2n_y, b, 0.0), total_get_copy(b2n_z, b, 0.0)),
        );
        let _ = total_set(out_nl, off_c + 3, c1.0);
        let _ = total_set(out_nl, off_c + 4, c1.1);
        let _ = total_set(out_nl, off_c + 5, c1.2);
    }

    // 3. 4 channels of unbiased 2nd-moment energy contrast on Band 1
    let off_m = off_c.saturating_add(c_pairs.saturating_mul(3));
    let q = (n1 >> 2).max(1);
    let sc_q = total_div_f32(1.0, (q.saturating_mul(2)) as f32, 0.125);
    let mut sq = [0.0_f32; 4];
    for qg in 0..4usize {
        let base = qg.saturating_mul(q);
        let mut s = 0.0_f32;
        for i in 0..q {
            let idx = base + i;
            let vr = total_get_copy(b1n_re, idx, 0.0);
            let vi = total_get_copy(b1n_im, idx, 0.0);
            s = sanitize_f32(s + vr * vr + vi * vi);
        }
        let _ = total_set(&mut sq, qg, s);
    }
    let _ = total_set(
        out_nl,
        off_m,
        sanitize_f32(sc_q * (total_get_copy(&sq, 0, 0.0) - total_get_copy(&sq, 2, 0.0))).clamp(-64.0, 64.0),
    );
    let _ = total_set(
        out_nl,
        off_m + 1,
        sanitize_f32(sc_q * (total_get_copy(&sq, 1, 0.0) - total_get_copy(&sq, 3, 0.0))).clamp(-64.0, 64.0),
    );

    let f0 = n1.saturating_sub(4);
    let slot_e = |idx: usize| -> f32 {
        let vr = total_get_copy(b1n_re, idx, 0.0);
        let vi = total_get_copy(b1n_im, idx, 0.0);
        sanitize_f32(vr * vr + vi * vi)
    };
    let e0 = slot_e(f0);
    let e1 = slot_e(f0 + 1);
    let e2 = slot_e(f0 + 2);
    let e3 = slot_e(f0 + 3);
    let _ = total_set(out_nl, off_m + 2, sanitize_f32(0.5 * (e0 - e1)).clamp(-64.0, 64.0));
    let _ = total_set(out_nl, off_m + 3, sanitize_f32(0.5 * (e2 - e3)).clamp(-64.0, 64.0));
}

/// Exact zero-alloc backward pass through `compute_nl_features_soa`:
/// accumulates gradients directly into `grad_b1n_re/im` and `grad_b2n_x/y/z`.
#[axiom_zero]
pub fn compute_nl_features_soa_backward(
    bb: &BackboneConfig,
    b1n_re: &[f32],
    b1n_im: &[f32],
    b2n_x: &[f32],
    b2n_y: &[f32],
    b2n_z: &[f32],
    g_nl: &[f32],
    grad_b1n_re: &mut [f32],
    grad_b1n_im: &mut [f32],
    grad_b2n_x: &mut [f32],
    grad_b2n_y: &mut [f32],
    grad_b2n_z: &mut [f32],
) {
    let nl_dim = bb.nl_dim();
    if nl_dim == 0 || g_nl.len() < nl_dim {
        return;
    }
    let n1 = bb.n_b1_2d;
    let n2 = bb.n_b2_3d;
    let half1 = n1 >> 1;
    let exact = bb.exact_inv_sqrt;

    let add_at = |buf: &mut [f32], idx: usize, delta: f32| {
        let cur = total_get_copy(buf, idx, 0.0);
        let _ = total_set(buf, idx, sanitize_f32(cur + delta));
    };

    // 1. Backward J-XOR pairs
    for p in 0..bb.n_nl_pairs {
        let out_off = p.saturating_mul(2);
        let g = (total_get_copy(g_nl, out_off, 0.0), total_get_copy(g_nl, out_off + 1, 0.0));
        if p == 0 {
            let (gu, gv) = symplectic_j_xor_2d_backward(
                (total_get_copy(b1n_re, 0, 0.0), total_get_copy(b1n_re, 1, 0.0)),
                (total_get_copy(b1n_re, half1, 0.0), total_get_copy(b1n_re, half1 + 1, 0.0)),
                g,
                exact,
            );
            add_at(grad_b1n_re, 0, gu.0);
            add_at(grad_b1n_re, 1, gu.1);
            add_at(grad_b1n_re, half1, gv.0);
            add_at(grad_b1n_re, half1 + 1, gv.1);
        } else if p == 1 {
            let f0 = n1.saturating_sub(4);
            let (gu, gv) = symplectic_j_xor_2d_backward(
                (total_get_copy(b1n_re, f0, 0.0), total_get_copy(b1n_re, f0 + 1, 0.0)),
                (total_get_copy(b1n_re, f0 + 2, 0.0), total_get_copy(b1n_re, f0 + 3, 0.0)),
                g,
                exact,
            );
            add_at(grad_b1n_re, f0, gu.0);
            add_at(grad_b1n_re, f0 + 1, gu.1);
            add_at(grad_b1n_re, f0 + 2, gv.0);
            add_at(grad_b1n_re, f0 + 3, gv.1);
        } else {
            let s = total_rem_usize(p, half1, 0);
            let s2 = s.saturating_add(half1);
            let (gu, gv) = symplectic_j_xor_2d_backward(
                (total_get_copy(b1n_re, s, 0.0), total_get_copy(b1n_im, s, 0.0)),
                (total_get_copy(b1n_re, s2, 0.0), total_get_copy(b1n_im, s2, 0.0)),
                g,
                exact,
            );
            add_at(grad_b1n_re, s, gu.0);
            add_at(grad_b1n_im, s, gu.1);
            add_at(grad_b1n_re, s2, gv.0);
            add_at(grad_b1n_im, s2, gv.1);
        }
    }

    // 2. Backward Cross3D pairs
    let off_c = bb.n_nl_pairs.saturating_mul(2);
    let c_pairs = bb.cross3d_pairs();
    let half2 = n2 >> 1;
    if c_pairs >= 1 {
        let (gu, gv) = cross_3d_pair_backward(
            (total_get_copy(b2n_x, 0, 0.0), total_get_copy(b2n_y, 0, 0.0), total_get_copy(b2n_z, 0, 0.0)),
            (total_get_copy(b2n_x, half2, 0.0), total_get_copy(b2n_y, half2, 0.0), total_get_copy(b2n_z, half2, 0.0)),
            (total_get_copy(g_nl, off_c, 0.0), total_get_copy(g_nl, off_c + 1, 0.0), total_get_copy(g_nl, off_c + 2, 0.0)),
        );
        add_at(grad_b2n_x, 0, gu.0);
        add_at(grad_b2n_y, 0, gu.1);
        add_at(grad_b2n_z, 0, gu.2);
        add_at(grad_b2n_x, half2, gv.0);
        add_at(grad_b2n_y, half2, gv.1);
        add_at(grad_b2n_z, half2, gv.2);
    }
    if c_pairs >= 2 {
        let a = half2.saturating_sub(1);
        let b = n2.saturating_sub(1);
        let (gu, gv) = cross_3d_pair_backward(
            (total_get_copy(b2n_x, a, 0.0), total_get_copy(b2n_y, a, 0.0), total_get_copy(b2n_z, a, 0.0)),
            (total_get_copy(b2n_x, b, 0.0), total_get_copy(b2n_y, b, 0.0), total_get_copy(b2n_z, b, 0.0)),
            (total_get_copy(g_nl, off_c + 3, 0.0), total_get_copy(g_nl, off_c + 4, 0.0), total_get_copy(g_nl, off_c + 5, 0.0)),
        );
        add_at(grad_b2n_x, a, gu.0);
        add_at(grad_b2n_y, a, gu.1);
        add_at(grad_b2n_z, a, gu.2);
        add_at(grad_b2n_x, b, gv.0);
        add_at(grad_b2n_y, b, gv.1);
        add_at(grad_b2n_z, b, gv.2);
    }

    // 3. Backward 2nd-moment contrasts
    let off_m = off_c.saturating_add(c_pairs.saturating_mul(3));
    let q = (n1 >> 2).max(1);
    let two_sc_q = total_div_f32(1.0, q as f32, 0.25);
    let gm0 = total_get_copy(g_nl, off_m, 0.0);
    let gm1 = total_get_copy(g_nl, off_m + 1, 0.0);
    let gm2 = total_get_copy(g_nl, off_m + 2, 0.0);
    let gm3 = total_get_copy(g_nl, off_m + 3, 0.0);
    for i in 0..q {
        let i0 = i;
        let i1 = q + i;
        let i2 = q * 2 + i;
        let i3 = q * 3 + i;
        add_at(grad_b1n_re, i0, two_sc_q * gm0 * total_get_copy(b1n_re, i0, 0.0));
        add_at(grad_b1n_im, i0, two_sc_q * gm0 * total_get_copy(b1n_im, i0, 0.0));
        add_at(grad_b1n_re, i2, -two_sc_q * gm0 * total_get_copy(b1n_re, i2, 0.0));
        add_at(grad_b1n_im, i2, -two_sc_q * gm0 * total_get_copy(b1n_im, i2, 0.0));
        add_at(grad_b1n_re, i1, two_sc_q * gm1 * total_get_copy(b1n_re, i1, 0.0));
        add_at(grad_b1n_im, i1, two_sc_q * gm1 * total_get_copy(b1n_im, i1, 0.0));
        add_at(grad_b1n_re, i3, -two_sc_q * gm1 * total_get_copy(b1n_re, i3, 0.0));
        add_at(grad_b1n_im, i3, -two_sc_q * gm1 * total_get_copy(b1n_im, i3, 0.0));
    }
    let f0 = n1.saturating_sub(4);
    add_at(grad_b1n_re, f0, gm2 * total_get_copy(b1n_re, f0, 0.0));
    add_at(grad_b1n_im, f0, gm2 * total_get_copy(b1n_im, f0, 0.0));
    add_at(grad_b1n_re, f0 + 1, -gm2 * total_get_copy(b1n_re, f0 + 1, 0.0));
    add_at(grad_b1n_im, f0 + 1, -gm2 * total_get_copy(b1n_im, f0 + 1, 0.0));
    add_at(grad_b1n_re, f0 + 2, gm3 * total_get_copy(b1n_re, f0 + 2, 0.0));
    add_at(grad_b1n_im, f0 + 2, gm3 * total_get_copy(b1n_im, f0 + 2, 0.0));
    add_at(grad_b1n_re, f0 + 3, -gm3 * total_get_copy(b1n_re, f0 + 3, 0.0));
    add_at(grad_b1n_im, f0 + 3, -gm3 * total_get_copy(b1n_im, f0 + 3, 0.0));
}

// ============================================================================
// Core SoA Forward + RTRL Sensitivity Step (Band 1 & Band 2)
// ============================================================================

#[axiom_zero]
#[inline(always)]
fn step_tr2_soa(
    re_arr: &mut [f32],
    im_arr: &mut [f32],
    idx: usize,
    j00: f32,
    j01: f32,
    j10: f32,
    j11: f32,
    add0: f32,
    add1: f32,
) {
    let p0 = total_get_copy(re_arr, idx, 0.0);
    let p1 = total_get_copy(im_arr, idx, 0.0);
    let n0 = sanitize_f32(j00 * p0 + j01 * p1 + add0).clamp(-64.0, 64.0);
    let n1 = sanitize_f32(j10 * p0 + j11 * p1 + add1).clamp(-64.0, 64.0);
    let _ = total_set(re_arr, idx, n0);
    let _ = total_set(im_arr, idx, n1);
}

#[axiom_zero]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_tr3_soa(
    x_arr: &mut [f32],
    y_arr: &mut [f32],
    z_arr: &mut [f32],
    idx: usize,
    e: (f32, f32, f32),
    c1: f32,
    c2: f32,
    lam: f32,
    fb_or_diode: bool,
    dg_du: (f32, f32, f32),
    d_u_ddel: (f32, f32, f32),
    add: (f32, f32, f32),
) {
    let p = (
        total_get_copy(x_arr, idx, 0.0),
        total_get_copy(y_arr, idx, 0.0),
        total_get_copy(z_arr, idx, 0.0),
    );
    let rp = rot3_apply(e, c1, c2, p);
    let fb_proj = if fb_or_diode {
        dg_du.0 * p.0 + dg_du.1 * p.1 + dg_du.2 * p.2
    } else {
        0.0
    };
    let _ = total_set(x_arr, idx, sanitize_f32(lam * rp.0 + d_u_ddel.0 * fb_proj + add.0).clamp(-64.0, 64.0));
    let _ = total_set(y_arr, idx, sanitize_f32(lam * rp.1 + d_u_ddel.1 * fb_proj + add.1).clamp(-64.0, 64.0));
    let _ = total_set(z_arr, idx, sanitize_f32(lam * rp.2 + d_u_ddel.2 * fb_proj + add.2).clamp(-64.0, 64.0));
}

/// Advances SoA Band 1 (2D), Band 2 (3D), and optional M2-B Band F (4D fractional-d) states
/// (and optionally exact RTRL sensitivities).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn step_backbone_recurrence_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    feat_x: &[f32],
    params: &BackboneParamsRef<'_>,
    b1_re: &mut [f32],
    b1_im: &mut [f32],
    b2_x: &mut [f32],
    b2_y: &mut [f32],
    b2_z: &mut [f32],
    bf_x0: &mut [f32],
    bf_x1: &mut [f32],
    bf_x2: &mut [f32],
    bf_x3: &mut [f32],
    fp_re: &mut [f32],
    fp_im: &mut [f32],
    pt_h: &mut [f32],
    pt_y: &mut [f32],
    mut sens: Option<&mut RtrlSensViewMut<'_>>,
) {
    let exact = bb_cfg.exact_inv_sqrt;
    let sel_on = bb_cfg.has_sel();
    let fb_on = bb_cfg.has_fb();
    let diode_on = bb_cfg.has_diode();
    let min_a2 = bb_cfg.min_alpha_sq;

    // ---------- BAND 1: n_b1 x 2D Master-Eq Cayley (SoA) ----------
    for k in 0..bb_cfg.n_b1_2d {
        let u0 = total_get_copy(b1_re, k, 0.0);
        let u1 = total_get_copy(b1_im, k, 0.0);
        let a_k = total_get_copy(params.b1_alpha, k, 0.2);
        let w_k = total_get_copy(params.b1_omega, k, 0.3);
        let woff = k.saturating_mul(eff_in);
        let mut m_in = 0.0_f32;
        if let Some(ws) = params.b1_in_w.get(woff..woff + eff_in) {
            m_in = sanitize_f32(fast_dot(ws, feat_x)).clamp(-32.0, 32.0);
        }

        let (delta, d_delta_darg, z_pre, beta_k, eff_q0, eff_q1, inv_r, inv_r3, uhat0, uhat1, dt_dm, dt_dv0, dt_dv1) =
            if sel_on {
                let beta_k = total_get_copy(params.b1_beta, k, 0.0);
                let b_d = total_get_copy(params.b1_bdelta, k, 0.0);
                let mut sel_in = 0.0_f32;
                if let Some(sw) = params.b1_sel_w.get(woff..woff + eff_in) {
                    sel_in = sanitize_f32(fast_dot(sw, feat_x)).clamp(-16.0, 16.0);
                }
                let (inv_r, inv_r3, uhat0, uhat1) = if fb_on || diode_on {
                    let r2 = sanitize_f32(u0 * u0 + u1 * u1 + 1.0);
                    let inv_r = inv_sqrt_select(r2, exact);
                    let inv_r3 = inv_r * inv_r * inv_r;
                    (inv_r, inv_r3, u0 * inv_r, u1 * inv_r)
                } else {
                    (1.0, 1.0, 0.0, 0.0)
                };
                let (q0, q1, fb_term) = if fb_on {
                    let q0 = total_get_copy(params.b1_qfb_re, k, 0.0);
                    let q1 = total_get_copy(params.b1_qfb_im, k, 0.0);
                    (q0, q1, q0 * uhat0 + q1 * uhat1)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let (diode_term, dt_dd0, dt_dd1, dt_dm, dt_dv0, dt_dv1) = if diode_on {
                    let v0 = total_get_copy(params.b1_vdr_re, k, 0.0);
                    let v1 = total_get_copy(params.b1_vdr_im, k, 0.0);
                    let (x_imp, dx_dm) = rational_sat_and_deriv(m_in, exact);
                    let (asym, da_dd, da_dv) = finsler_randers_contrast_2d(
                        (v0, v1),
                        (x_imp - uhat0, -uhat1),
                        MODULAR_FINSLER_MU0,
                        exact,
                    );
                    (
                        asym,
                        da_dd.0,
                        da_dd.1,
                        sanitize_f32(da_dd.0 * dx_dm),
                        da_dv.0,
                        da_dv.1,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let eff_q0 = sanitize_f32(q0 - dt_dd0);
                let eff_q1 = sanitize_f32(q1 - dt_dd1);
                let z = sanitize_f32(b_d + sel_in + fb_term + diode_term).clamp(-10.0, 10.0);
                let arg = sanitize_f32(beta_k * z).clamp(-10.0, 10.0);
                let (del, ddel) = rational_pos_and_deriv(arg);
                (del, ddel, z, beta_k, eff_q0, eff_q1, inv_r, inv_r3, uhat0, uhat1, dt_dm, dt_dv0, dt_dv1)
            } else {
                (1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        let eff_a2 = a_k * a_k + min_a2;
        let lam = total_div_unit_shifted_f32(1.0, delta * eff_a2);
        let g_in = total_div_unit_shifted_f32(delta, 0.5 * delta);
        let theta = sanitize_f32(delta * w_k).clamp(-16.0, 16.0);
        let t = 0.5 * theta;
        let inv_d = total_div_unit_shifted_f32(1.0, t * t);
        let c = (1.0 - t * t) * inv_d;
        let s = 2.0 * t * inv_d;

        let ru0 = sanitize_f32(c * u0 - s * u1);
        let ru1 = sanitize_f32(s * u0 + c * u1);
        let u_next0 = sanitize_f32(lam * ru0 + g_in * m_in).clamp(-128.0, 128.0);
        let u_next1 = sanitize_f32(lam * ru1).clamp(-128.0, 128.0);

        if let Some(ref mut tr) = sens {
            let d_lam_da = -2.0 * delta * a_k * lam * lam;
            let d_u_da0 = d_lam_da * ru0;
            let d_u_da1 = d_lam_da * ru1;

            let d_ru_dth0 = -ru1 * inv_d;
            let d_ru_dth1 = ru0 * inv_d;
            let d_u_dw0 = lam * delta * d_ru_dth0;
            let d_u_dw1 = lam * delta * d_ru_dth1;

            let mut j00 = lam * c;
            let mut j01 = -lam * s;
            let mut j10 = lam * s;
            let mut j11 = lam * c;
            let mut d_u_ddel0 = 0.0_f32;
            let mut d_u_ddel1 = 0.0_f32;

            if sel_on {
                let d_lam_ddel = -eff_a2 * lam * lam;
                let d_gin_ddel = total_div_f32(1.0, (1.0 + 0.5 * delta) * (1.0 + 0.5 * delta), 0.0);
                d_u_ddel0 = d_lam_ddel * ru0 + lam * w_k * d_ru_dth0 + d_gin_ddel * m_in;
                d_u_ddel1 = d_lam_ddel * ru1 + lam * w_k * d_ru_dth1;
                if fb_on || diode_on {
                    let scale_fb = d_delta_darg * beta_k;
                    let duh00 = inv_r - u0 * u0 * inv_r3;
                    let duh01 = -u0 * u1 * inv_r3;
                    let duh10 = -u1 * u0 * inv_r3;
                    let duh11 = inv_r - u1 * u1 * inv_r3;
                    let dg_du0 = scale_fb * (eff_q0 * duh00 + eff_q1 * duh10);
                    let dg_du1 = scale_fb * (eff_q0 * duh01 + eff_q1 * duh11);
                    j00 = sanitize_f32(j00 + d_u_ddel0 * dg_du0);
                    j01 = sanitize_f32(j01 + d_u_ddel0 * dg_du1);
                    j10 = sanitize_f32(j10 + d_u_ddel1 * dg_du0);
                    j11 = sanitize_f32(j11 + d_u_ddel1 * dg_du1);
                }
            }

            step_tr2_soa(tr.s_b1_alpha_re, tr.s_b1_alpha_im, k, j00, j01, j10, j11, d_u_da0, d_u_da1);
            step_tr2_soa(tr.s_b1_omega_re, tr.s_b1_omega_im, k, j00, j01, j10, j11, d_u_dw0, d_u_dw1);

            let ddel_dm = if diode_on { sanitize_f32(d_delta_darg * beta_k * dt_dm) } else { 0.0 };
            let add_in_re_scale = g_in + d_u_ddel0 * ddel_dm;
            let add_in_im_scale = d_u_ddel1 * ddel_dm;
            if let (Some(sr), Some(si), Some(fx)) = (
                tr.s_b1_inw_re.get_mut(woff..woff + eff_in),
                tr.s_b1_inw_im.get_mut(woff..woff + eff_in),
                feat_x.get(..eff_in),
            ) {
                for ((p0, p1), &xj) in sr.iter_mut().zip(si.iter_mut()).zip(fx.iter()) {
                    let old0 = *p0;
                    let old1 = *p1;
                    *p0 = sanitize_f32(j00 * old0 + j01 * old1 + add_in_re_scale * xj).clamp(-64.0, 64.0);
                    *p1 = sanitize_f32(j10 * old0 + j11 * old1 + add_in_im_scale * xj).clamp(-64.0, 64.0);
                }
            }
            if sel_on {
                let ddel_ds_base = d_delta_darg * beta_k;
                let add_s_re = d_u_ddel0 * ddel_ds_base;
                let add_s_im = d_u_ddel1 * ddel_ds_base;
                if let (Some(sr), Some(si), Some(fx)) = (
                    tr.s_b1_selw_re.get_mut(woff..woff + eff_in),
                    tr.s_b1_selw_im.get_mut(woff..woff + eff_in),
                    feat_x.get(..eff_in),
                ) {
                    for ((p0, p1), &xj) in sr.iter_mut().zip(si.iter_mut()).zip(fx.iter()) {
                        let old0 = *p0;
                        let old1 = *p1;
                        *p0 = sanitize_f32(j00 * old0 + j01 * old1 + add_s_re * xj).clamp(-64.0, 64.0);
                        *p1 = sanitize_f32(j10 * old0 + j11 * old1 + add_s_im * xj).clamp(-64.0, 64.0);
                    }
                }
            }

            if sel_on {
                let ddel_dbeta = d_delta_darg * z_pre;
                step_tr2_soa(tr.s_b1_beta_re, tr.s_b1_beta_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dbeta, d_u_ddel1 * ddel_dbeta);
                let ddel_dbd = d_delta_darg * beta_k;
                step_tr2_soa(tr.s_b1_bdelta_re, tr.s_b1_bdelta_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dbd, d_u_ddel1 * ddel_dbd);
                if fb_on {
                    let ddel_dq0 = d_delta_darg * beta_k * uhat0;
                    let ddel_dq1 = d_delta_darg * beta_k * uhat1;
                    step_tr2_soa(tr.s_b1_qfb_pr_re, tr.s_b1_qfb_pr_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dq0, d_u_ddel1 * ddel_dq0);
                    step_tr2_soa(tr.s_b1_qfb_pi_re, tr.s_b1_qfb_pi_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dq1, d_u_ddel1 * ddel_dq1);
                }
                if diode_on {
                    let ddel_dv0 = d_delta_darg * beta_k * dt_dv0;
                    let ddel_dv1 = d_delta_darg * beta_k * dt_dv1;
                    step_tr2_soa(tr.s_b1_vdr_pr_re, tr.s_b1_vdr_pr_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dv0, d_u_ddel1 * ddel_dv0);
                    step_tr2_soa(tr.s_b1_vdr_pi_re, tr.s_b1_vdr_pi_im, k, j00, j01, j10, j11, d_u_ddel0 * ddel_dv1, d_u_ddel1 * ddel_dv1);
                }
            }
        }

        let _ = total_set(b1_re, k, u_next0);
        let _ = total_set(b1_im, k, u_next1);
    }

    // ---------- BAND 2: n_b2 x 3D Non-Abelian Cayley SO(3) (SoA) ----------
    for s in 0..bb_cfg.n_b2_3d {
        let u = (
            total_get_copy(b2_x, s, 0.0),
            total_get_copy(b2_y, s, 0.0),
            total_get_copy(b2_z, s, 0.0),
        );
        let e = (
            total_get_copy(params.b2_ax, s, 1.0),
            total_get_copy(params.b2_ay, s, 0.0),
            total_get_copy(params.b2_az, s, 0.0),
        );
        let d_dir = (
            total_get_copy(params.b2_dx, s, 0.0),
            total_get_copy(params.b2_dy, s, 1.0),
            total_get_copy(params.b2_dz, s, 0.0),
        );
        let a_s = total_get_copy(params.b2_alpha, s, 0.2);
        let w_s = total_get_copy(params.b2_omega, s, 0.3);
        let woff = s.saturating_mul(eff_in);
        let mut m_in = 0.0_f32;
        if let Some(ws) = params.b2_in_w.get(woff..woff + eff_in) {
            m_in = sanitize_f32(fast_dot(ws, feat_x)).clamp(-32.0, 32.0);
        }

        let (delta, d_delta_darg, z_pre, beta_s, eff_q, inv_r, inv_r3, uhat, dt_dm, dt_dv) = if sel_on {
            let beta_s = total_get_copy(params.b2_beta, s, 0.0);
            let b_d = total_get_copy(params.b2_bdelta, s, 0.0);
            let mut sel_in = 0.0_f32;
            if let Some(sw) = params.b2_sel_w.get(woff..woff + eff_in) {
                sel_in = sanitize_f32(fast_dot(sw, feat_x)).clamp(-16.0, 16.0);
            }
            let (inv_r, inv_r3, uhat) = if fb_on || diode_on {
                let r2 = sanitize_f32(u.0 * u.0 + u.1 * u.1 + u.2 * u.2 + 1.0);
                let inv_r = inv_sqrt_select(r2, exact);
                let inv_r3 = inv_r * inv_r * inv_r;
                (inv_r, inv_r3, (u.0 * inv_r, u.1 * inv_r, u.2 * inv_r))
            } else {
                (1.0, 1.0, (0.0, 0.0, 0.0))
            };
            let (qfb, fb_term) = if fb_on {
                let qfb = (
                    total_get_copy(params.b2_qfb_x, s, 0.0),
                    total_get_copy(params.b2_qfb_y, s, 0.0),
                    total_get_copy(params.b2_qfb_z, s, 0.0),
                );
                (qfb, qfb.0 * uhat.0 + qfb.1 * uhat.1 + qfb.2 * uhat.2)
            } else {
                ((0.0, 0.0, 0.0), 0.0)
            };
            let (diode_term, dt_dd, dt_dm, dt_dv) = if diode_on {
                let vdr = (
                    total_get_copy(params.b2_vdr_x, s, 0.0),
                    total_get_copy(params.b2_vdr_y, s, 0.0),
                    total_get_copy(params.b2_vdr_z, s, 0.0),
                );
                let (x_imp, dx_dm) = rational_sat_and_deriv(m_in, exact);
                let innov = (
                    x_imp * d_dir.0 - uhat.0,
                    x_imp * d_dir.1 - uhat.1,
                    x_imp * d_dir.2 - uhat.2,
                );
                let (asym, da_dd, da_dv) = finsler_randers_contrast_3d(
                    vdr,
                    innov,
                    MODULAR_FINSLER_MU0,
                    exact,
                );
                let dt_dm_val = sanitize_f32(
                    (da_dd.0 * d_dir.0 + da_dd.1 * d_dir.1 + da_dd.2 * d_dir.2) * dx_dm,
                );
                (asym, da_dd, dt_dm_val, da_dv)
            } else {
                (0.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0))
            };
            let eff_q = (
                sanitize_f32(qfb.0 - dt_dd.0),
                sanitize_f32(qfb.1 - dt_dd.1),
                sanitize_f32(qfb.2 - dt_dd.2),
            );
            let z = sanitize_f32(b_d + sel_in + fb_term + diode_term).clamp(-10.0, 10.0);
            let arg = sanitize_f32(beta_s * z).clamp(-10.0, 10.0);
            let (del, ddel) = rational_pos_and_deriv(arg);
            (del, ddel, z, beta_s, eff_q, inv_r, inv_r3, uhat, dt_dm, dt_dv)
        } else {
            (1.0_f32, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0, 1.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0))
        };

        let eff_a2 = a_s * a_s + min_a2;
        let lam = total_div_unit_shifted_f32(1.0, delta * eff_a2);
        let g_in = total_div_unit_shifted_f32(delta, 0.5 * delta);
        let theta = sanitize_f32(delta * w_s).clamp(-16.0, 16.0);
        let (ru, dr_dth, c1, c2) = rot3_step_and_deriv(e, theta, u);

        let un0 = sanitize_f32(lam * ru.0 + g_in * m_in * d_dir.0).clamp(-128.0, 128.0);
        let un1 = sanitize_f32(lam * ru.1 + g_in * m_in * d_dir.1).clamp(-128.0, 128.0);
        let un2 = sanitize_f32(lam * ru.2 + g_in * m_in * d_dir.2).clamp(-128.0, 128.0);

        if let Some(ref mut tr) = sens {
            let d_lam_da = -2.0 * delta * a_s * lam * lam;
            let d_u_da = (d_lam_da * ru.0, d_lam_da * ru.1, d_lam_da * ru.2);
            let d_u_dw = (lam * delta * dr_dth.0, lam * delta * dr_dth.1, lam * delta * dr_dth.2);

            let mut d_u_ddel = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut dg_du = (0.0_f32, 0.0_f32, 0.0_f32);
            if sel_on {
                let d_lam_ddel = -eff_a2 * lam * lam;
                let d_gin_ddel = total_div_f32(1.0, (1.0 + 0.5 * delta) * (1.0 + 0.5 * delta), 0.0);
                d_u_ddel = (
                    d_lam_ddel * ru.0 + lam * w_s * dr_dth.0 + d_gin_ddel * m_in * d_dir.0,
                    d_lam_ddel * ru.1 + lam * w_s * dr_dth.1 + d_gin_ddel * m_in * d_dir.1,
                    d_lam_ddel * ru.2 + lam * w_s * dr_dth.2 + d_gin_ddel * m_in * d_dir.2,
                );
                if fb_on || diode_on {
                    let scale_fb = d_delta_darg * beta_s;
                    let qu = eff_q.0 * u.0 + eff_q.1 * u.1 + eff_q.2 * u.2;
                    dg_du = (
                        scale_fb * (eff_q.0 * inv_r - u.0 * qu * inv_r3),
                        scale_fb * (eff_q.1 * inv_r - u.1 * qu * inv_r3),
                        scale_fb * (eff_q.2 * inv_r - u.2 * qu * inv_r3),
                    );
                }
            }

            let fbd = fb_on || diode_on;
            step_tr3_soa(tr.s_b2_alpha_x, tr.s_b2_alpha_y, tr.s_b2_alpha_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, d_u_da);
            step_tr3_soa(tr.s_b2_omega_x, tr.s_b2_omega_y, tr.s_b2_omega_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, d_u_dw);

            let ddel_dm = if diode_on { sanitize_f32(d_delta_darg * beta_s * dt_dm) } else { 0.0 };
            let add_in_x = g_in * d_dir.0 + d_u_ddel.0 * ddel_dm;
            let add_in_y = g_in * d_dir.1 + d_u_ddel.1 * ddel_dm;
            let add_in_z = g_in * d_dir.2 + d_u_ddel.2 * ddel_dm;
            if let (Some(sx), Some(sy), Some(sz), Some(fx)) = (
                tr.s_b2_inw_x.get_mut(woff..woff + eff_in),
                tr.s_b2_inw_y.get_mut(woff..woff + eff_in),
                tr.s_b2_inw_z.get_mut(woff..woff + eff_in),
                feat_x.get(..eff_in),
            ) {
                for (((px, py), pz), &xj) in sx.iter_mut().zip(sy.iter_mut()).zip(sz.iter_mut()).zip(fx.iter()) {
                    let p = (*px, *py, *pz);
                    let rp = rot3_apply(e, c1, c2, p);
                    let fb_proj = if fbd {
                        dg_du.0 * p.0 + dg_du.1 * p.1 + dg_du.2 * p.2
                    } else {
                        0.0
                    };
                    *px = sanitize_f32(lam * rp.0 + d_u_ddel.0 * fb_proj + add_in_x * xj).clamp(-64.0, 64.0);
                    *py = sanitize_f32(lam * rp.1 + d_u_ddel.1 * fb_proj + add_in_y * xj).clamp(-64.0, 64.0);
                    *pz = sanitize_f32(lam * rp.2 + d_u_ddel.2 * fb_proj + add_in_z * xj).clamp(-64.0, 64.0);
                }
            }
            if sel_on {
                let dds_base = d_delta_darg * beta_s;
                let add_sx = d_u_ddel.0 * dds_base;
                let add_sy = d_u_ddel.1 * dds_base;
                let add_sz = d_u_ddel.2 * dds_base;
                if let (Some(sx), Some(sy), Some(sz), Some(fx)) = (
                    tr.s_b2_selw_x.get_mut(woff..woff + eff_in),
                    tr.s_b2_selw_y.get_mut(woff..woff + eff_in),
                    tr.s_b2_selw_z.get_mut(woff..woff + eff_in),
                    feat_x.get(..eff_in),
                ) {
                    for (((px, py), pz), &xj) in sx.iter_mut().zip(sy.iter_mut()).zip(sz.iter_mut()).zip(fx.iter()) {
                        let p = (*px, *py, *pz);
                        let rp = rot3_apply(e, c1, c2, p);
                        let fb_proj = if fbd {
                            dg_du.0 * p.0 + dg_du.1 * p.1 + dg_du.2 * p.2
                        } else {
                            0.0
                        };
                        *px = sanitize_f32(lam * rp.0 + d_u_ddel.0 * fb_proj + add_sx * xj).clamp(-64.0, 64.0);
                        *py = sanitize_f32(lam * rp.1 + d_u_ddel.1 * fb_proj + add_sy * xj).clamp(-64.0, 64.0);
                        *pz = sanitize_f32(lam * rp.2 + d_u_ddel.2 * fb_proj + add_sz * xj).clamp(-64.0, 64.0);
                    }
                }
            }

            if sel_on {
                let ddb = d_delta_darg * z_pre;
                step_tr3_soa(tr.s_b2_beta_x, tr.s_b2_beta_y, tr.s_b2_beta_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddb, d_u_ddel.1 * ddb, d_u_ddel.2 * ddb));
                let ddbd = d_delta_darg * beta_s;
                step_tr3_soa(tr.s_b2_bdelta_x, tr.s_b2_bdelta_y, tr.s_b2_bdelta_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddbd, d_u_ddel.1 * ddbd, d_u_ddel.2 * ddbd));
                if fb_on {
                    let ddq0 = d_delta_darg * beta_s * uhat.0;
                    step_tr3_soa(tr.s_b2_qfb_px_x, tr.s_b2_qfb_px_y, tr.s_b2_qfb_px_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddq0, d_u_ddel.1 * ddq0, d_u_ddel.2 * ddq0));
                    let ddq1 = d_delta_darg * beta_s * uhat.1;
                    step_tr3_soa(tr.s_b2_qfb_py_x, tr.s_b2_qfb_py_y, tr.s_b2_qfb_py_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddq1, d_u_ddel.1 * ddq1, d_u_ddel.2 * ddq1));
                    let ddq2 = d_delta_darg * beta_s * uhat.2;
                    step_tr3_soa(tr.s_b2_qfb_pz_x, tr.s_b2_qfb_pz_y, tr.s_b2_qfb_pz_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddq2, d_u_ddel.1 * ddq2, d_u_ddel.2 * ddq2));
                }
                if diode_on {
                    let ddv0 = d_delta_darg * beta_s * dt_dv.0;
                    step_tr3_soa(tr.s_b2_vdr_px_x, tr.s_b2_vdr_px_y, tr.s_b2_vdr_px_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddv0, d_u_ddel.1 * ddv0, d_u_ddel.2 * ddv0));
                    let ddv1 = d_delta_darg * beta_s * dt_dv.1;
                    step_tr3_soa(tr.s_b2_vdr_py_x, tr.s_b2_vdr_py_y, tr.s_b2_vdr_py_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddv1, d_u_ddel.1 * ddv1, d_u_ddel.2 * ddv1));
                    let ddv2 = d_delta_darg * beta_s * dt_dv.2;
                    step_tr3_soa(tr.s_b2_vdr_pz_x, tr.s_b2_vdr_pz_y, tr.s_b2_vdr_pz_z, s, e, c1, c2, lam, fbd, dg_du, d_u_ddel, (d_u_ddel.0 * ddv2, d_u_ddel.1 * ddv2, d_u_ddel.2 * ddv2));
                }
            }
        }

        let _ = total_set(b2_x, s, un0);
        let _ = total_set(b2_y, s, un1);
        let _ = total_set(b2_z, s, un2);
    }

    // ---------- BAND F: optional M2-B n_frac_od_slots x 4D continuous fractional-d (SoA) ----------
    let nf = bb_cfg.active_bf_slots();
    if nf > 0 {
        let u_lim = bb_cfg.unitary_limit;
        for s in 0..nf {
            let h_prev = [
                total_get_copy(bf_x0, s, 0.0),
                total_get_copy(bf_x1, s, 0.0),
                total_get_copy(bf_x2, s, 0.0),
                total_get_copy(bf_x3, s, 0.0),
            ];
            let a_s = total_get_copy(params.bf_alpha, s, 0.2);
            let lam = if u_lim {
                1.0_f32
            } else {
                total_div_unit_shifted_f32(1.0, sanitize_f32(a_s * a_s + min_a2))
            };
            let u2 = total_get_copy(params.bf_u2, s, 0.25).clamp(0.0, 1.0);
            let u3 = total_get_copy(params.bf_u3, s, 0.25).clamp(0.0, 1.0);
            let (a2, da2) = frac_axis_gate_and_deriv(u2);
            let (a3, da3) = frac_axis_gate_and_deriv(u3);
            let e2 = a2;
            let e3 = sanitize_f32(a2 * a3);
            let axis_w = [1.0_f32, 1.0_f32, e2, e3];

            let p_off = s.saturating_mul(6);
            let mut cs = [1.0_f32; 6];
            let mut ss = [0.0_f32; 6];
            let mut dcs = [0.0_f32; 6];
            let mut dss = [2.0_f32; 6];
            let mut psis = [0.0_f32; 6];
            let mut dpsis = [1.0_f32; 6];
            for k in 0..6usize {
                let (_p, q_ax) = frac_plane_pair_at(k);
                let aw = total_get_copy(&axis_w, q_ax, 0.0);
                let (psi, dpsi) = frac_sat_theta_and_deriv(total_get_copy(params.bf_th, p_off + k, 0.0));
                let _ = total_set(&mut psis, k, psi);
                let _ = total_set(&mut dpsis, k, dpsi);
                let t = sanitize_f32(aw * psi);
                let t2 = t * t;
                let den = total_div_unit_shifted_f32(1.0, t2);
                let den2 = den * den;
                let _ = total_set(&mut cs, k, sanitize_f32((1.0 - t2) * den));
                let _ = total_set(&mut ss, k, sanitize_f32((2.0 * t) * den));
                let _ = total_set(&mut dcs, k, sanitize_f32(-4.0 * t * den2));
                let _ = total_set(&mut dss, k, sanitize_f32(2.0 * (1.0 - t2) * den2));
            }

            let apply_givens_from4 = |v: [f32; 4], from_k: usize| -> [f32; 4] {
                let mut cur = v;
                for k in from_k..6usize {
                    let (p, q_ax) = frac_plane_pair_at(k);
                    let c = total_get_copy(&cs, k, 1.0);
                    let sn = total_get_copy(&ss, k, 0.0);
                    let xp = total_get_copy(&cur, p, 0.0);
                    let xq = total_get_copy(&cur, q_ax, 0.0);
                    let _ = total_set(&mut cur, p, sanitize_f32(c * xp - sn * xq));
                    let _ = total_set(&mut cur, q_ax, sanitize_f32(sn * xp + c * xq));
                }
                cur
            };

            let mut chain = [[0.0_f32; 4]; 7];
            let _ = total_set(&mut chain, 0, h_prev);
            for k in 0..6usize {
                let cur = total_get_copy(&chain, k, [0.0; 4]);
                let (p, q_ax) = frac_plane_pair_at(k);
                let c = total_get_copy(&cs, k, 1.0);
                let sn = total_get_copy(&ss, k, 0.0);
                let mut nx = cur;
                let xp = total_get_copy(&cur, p, 0.0);
                let xq = total_get_copy(&cur, q_ax, 0.0);
                let _ = total_set(&mut nx, p, sanitize_f32(c * xp - sn * xq));
                let _ = total_set(&mut nx, q_ax, sanitize_f32(sn * xp + c * xq));
                let _ = total_set(&mut chain, k + 1, nx);
            }
            let r = total_get_copy(&chain, 6, [0.0; 4]);

            let woff = s.saturating_mul(eff_in);
            let mut m_in = 0.0_f32;
            if let Some(ws) = params.bf_in_w.get(woff..woff + eff_in) {
                m_in = sanitize_f32(fast_dot(ws, feat_x)).clamp(-32.0, 32.0);
            }
            let d0 = total_get_copy(params.bf_d0, s, 1.0);
            let d1 = total_get_copy(params.bf_d1, s, 0.0);
            let d2 = total_get_copy(params.bf_d2, s, 0.0);
            let d3 = total_get_copy(params.bf_d3, s, 0.0);
            let de = [d0, d1, sanitize_f32(e2 * d2), sanitize_f32(e3 * d3)];
            let [r0, r1, r2, r3] = r;
            let [de0, de1, de2, de3] = de;

            if let Some(ref mut tr) = sens {
                // Build 4x4 orthogonal matrix `q4` once per slot so sensitivity transport is a tiny 4x4 matvec!
                let col0 = apply_givens_from4([1.0, 0.0, 0.0, 0.0], 0);
                let col1 = apply_givens_from4([0.0, 1.0, 0.0, 0.0], 0);
                let col2 = apply_givens_from4([0.0, 0.0, 1.0, 0.0], 0);
                let col3 = apply_givens_from4([0.0, 0.0, 0.0, 1.0], 0);
                let [c00, c10, c20, c30] = col0;
                let [c01, c11, c21, c31] = col1;
                let [c02, c12, c22, c32] = col2;
                let [c03, c13, c23, c33] = col3;
                let step4 = |s0: &mut [f32], s1: &mut [f32], s2: &mut [f32], s3: &mut [f32], idx: usize, add: [f32; 4]| {
                    let v0 = total_get_copy(s0, idx, 0.0);
                    let v1 = total_get_copy(s1, idx, 0.0);
                    let v2 = total_get_copy(s2, idx, 0.0);
                    let v3 = total_get_copy(s3, idx, 0.0);
                    let [ad0, ad1, ad2, ad3] = add;
                    let _ = total_set(s0, idx, sanitize_f32(lam * (c00 * v0 + c01 * v1 + c02 * v2 + c03 * v3) + ad0).clamp(-64.0, 64.0));
                    let _ = total_set(s1, idx, sanitize_f32(lam * (c10 * v0 + c11 * v1 + c12 * v2 + c13 * v3) + ad1).clamp(-64.0, 64.0));
                    let _ = total_set(s2, idx, sanitize_f32(lam * (c20 * v0 + c21 * v1 + c22 * v2 + c23 * v3) + ad2).clamp(-64.0, 64.0));
                    let _ = total_set(s3, idx, sanitize_f32(lam * (c30 * v0 + c31 * v1 + c32 * v2 + c33 * v3) + ad3).clamp(-64.0, 64.0));
                };

                // 1. alpha sensitivity
                let d_lam_da = if u_lim { 0.0 } else { sanitize_f32(-2.0 * a_s * lam * lam) };
                step4(
                    tr.s_bf_alpha_0,
                    tr.s_bf_alpha_1,
                    tr.s_bf_alpha_2,
                    tr.s_bf_alpha_3,
                    s,
                    [d_lam_da * r0, d_lam_da * r1, d_lam_da * r2, d_lam_da * r3],
                );

                // 2. 6 Givens plane sensitivities + accumulate exact local axis-gate sensitivities (e2, e3)
                let mut loc_e2 = [0.0_f32, 0.0, sanitize_f32(m_in * d2), 0.0];
                let mut loc_e3 = [0.0_f32, 0.0, 0.0, sanitize_f32(m_in * d3)];
                for k in 0..6usize {
                    let (p, q_ax) = frac_plane_pair_at(k);
                    let pre = total_get_copy(&chain, k, [0.0; 4]);
                    let xp = total_get_copy(&pre, p, 0.0);
                    let xq = total_get_copy(&pre, q_ax, 0.0);
                    let dc = total_get_copy(&dcs, k, 0.0);
                    let ds = total_get_copy(&dss, k, 2.0);
                    let mut dv = [0.0_f32; 4];
                    let _ = total_set(&mut dv, p, sanitize_f32(dc * xp - ds * xq));
                    let _ = total_set(&mut dv, q_ax, sanitize_f32(ds * xp + dc * xq));
                    let dr_dt = apply_givens_from4(dv, k + 1);
                    let [dt0, dt1, dt2, dt3] = dr_dt;

                    let aw = total_get_copy(&axis_w, q_ax, 0.0);
                    let dpsi = total_get_copy(&dpsis, k, 1.0);
                    let sc_th = sanitize_f32(lam * aw * dpsi);
                    step4(
                        tr.s_bf_th_0,
                        tr.s_bf_th_1,
                        tr.s_bf_th_2,
                        tr.s_bf_th_3,
                        p_off + k,
                        [sc_th * dt0, sc_th * dt1, sc_th * dt2, sc_th * dt3],
                    );

                    if q_ax == 2 {
                        let sc_a = sanitize_f32(lam * total_get_copy(&psis, k, 0.0));
                        let [l0, l1, l2, l3] = loc_e2;
                        loc_e2 = [l0 + sc_a * dt0, l1 + sc_a * dt1, l2 + sc_a * dt2, l3 + sc_a * dt3];
                    } else if q_ax == 3 {
                        let sc_a = sanitize_f32(lam * total_get_copy(&psis, k, 0.0));
                        let [l0, l1, l2, l3] = loc_e3;
                        loc_e3 = [l0 + sc_a * dt0, l1 + sc_a * dt1, l2 + sc_a * dt2, l3 + sc_a * dt3];
                    }
                }

                // 3. Monotonic cascade gate sensitivities (`e2 = a2, e3 = a2 * a3`)
                let [e20, e21, e22, e23] = loc_e2;
                let [e30, e31, e32, e33] = loc_e3;
                let loc_u2 = [
                    sanitize_f32(da2 * (e20 + a3 * e30)),
                    sanitize_f32(da2 * (e21 + a3 * e31)),
                    sanitize_f32(da2 * (e22 + a3 * e32)),
                    sanitize_f32(da2 * (e23 + a3 * e33)),
                ];
                let loc_u3 = [
                    sanitize_f32(da3 * a2 * e30),
                    sanitize_f32(da3 * a2 * e31),
                    sanitize_f32(da3 * a2 * e32),
                    sanitize_f32(da3 * a2 * e33),
                ];
                step4(tr.s_bf_u2_0, tr.s_bf_u2_1, tr.s_bf_u2_2, tr.s_bf_u2_3, s, loc_u2);
                step4(tr.s_bf_u3_0, tr.s_bf_u3_1, tr.s_bf_u3_2, tr.s_bf_u3_3, s, loc_u3);

                // 4. Input weights sensitivities
                for j in 0..eff_in {
                    let xj = total_get_copy(feat_x, j, 0.0);
                    step4(
                        tr.s_bf_inw_0,
                        tr.s_bf_inw_1,
                        tr.s_bf_inw_2,
                        tr.s_bf_inw_3,
                        woff + j,
                        [de0 * xj, de1 * xj, de2 * xj, de3 * xj],
                    );
                }
            }

            let _ = total_set(bf_x0, s, sanitize_f32(lam * r0 + m_in * de0).clamp(-128.0, 128.0));
            let _ = total_set(bf_x1, s, sanitize_f32(lam * r1 + m_in * de1).clamp(-128.0, 128.0));
            let _ = total_set(bf_x2, s, sanitize_f32(lam * r2 + m_in * de2).clamp(-128.0, 128.0));
            let _ = total_set(bf_x3, s, sanitize_f32(lam * r3 + m_in * de3).clamp(-128.0, 128.0));
        }
    }

    // ---------- BAND FP: optional M3-A Fractional Cayley Powers R^{1/3}, R^{2/3}, R^1 (SoA) ----------
    let nfp = bb_cfg.active_fp_triads();
    if nfp > 0 {
        let u_lim = bb_cfg.unitary_limit;
        let same_ctrl = bb_cfg.frac_power_same_power_ctrl;
        for g in 0..nfp {
            let a_g = total_get_copy(params.fp_alpha, g, 0.2);
            let w_g = total_get_copy(params.fp_omega, g, 0.25);
            let woff = g.saturating_mul(eff_in);
            let mut m_in = 0.0_f32;
            if let Some(wg) = params.fp_in_w.get(woff..woff + eff_in) {
                m_in = sanitize_f32(fast_dot(wg, feat_x)).clamp(-32.0, 32.0);
            }
            let lam = if u_lim {
                1.0_f32
            } else {
                total_div_unit_shifted_f32(1.0, sanitize_f32(a_g * a_g + min_a2))
            };
            let d_lam_da = if u_lim {
                0.0_f32
            } else {
                sanitize_f32(-2.0 * a_g * lam * lam)
            };
            let (powers, inv_d) = cayley_frac_powers_3(sanitize_f32(0.5 * w_g));
            for pi in 0..3usize {
                let slot = g.saturating_mul(3) + pi;
                let u0 = total_get_copy(fp_re, slot, 0.0);
                let u1 = total_get_copy(fp_im, slot, 0.0);
                let (cp, sp, p_mult) = if same_ctrl {
                    let (c0, s0) = total_get_copy(&powers, 0, (1.0, 0.0));
                    (c0, s0, 1.0_f32)
                } else {
                    let (c_i, s_i) = total_get_copy(&powers, pi, (1.0, 0.0));
                    (c_i, s_i, (pi + 1) as f32)
                };
                let ru0 = sanitize_f32(cp * u0 - sp * u1);
                let ru1 = sanitize_f32(sp * u0 + cp * u1);
                if let Some(ref mut tr) = sens {
                    let j00 = sanitize_f32(lam * cp);
                    let j01 = sanitize_f32(-lam * sp);
                    let j10 = sanitize_f32(lam * sp);
                    let j11 = sanitize_f32(lam * cp);
                    let d_u_da0 = sanitize_f32(d_lam_da * ru0);
                    let d_u_da1 = sanitize_f32(d_lam_da * ru1);
                    let d_u_dw0 = sanitize_f32(-lam * p_mult * inv_d * ru1);
                    let d_u_dw1 = sanitize_f32(lam * p_mult * inv_d * ru0);
                    step_tr2_soa(tr.s_fp_alpha_re, tr.s_fp_alpha_im, slot, j00, j01, j10, j11, d_u_da0, d_u_da1);
                    step_tr2_soa(tr.s_fp_omega_re, tr.s_fp_omega_im, slot, j00, j01, j10, j11, d_u_dw0, d_u_dw1);
                    let swoff = slot.saturating_mul(eff_in);
                    if let (Some(sr), Some(si), Some(fx)) = (
                        tr.s_fp_inw_re.get_mut(swoff..swoff + eff_in),
                        tr.s_fp_inw_im.get_mut(swoff..swoff + eff_in),
                        feat_x.get(..eff_in),
                    ) {
                        for ((p0, p1), &xj) in sr.iter_mut().zip(si.iter_mut()).zip(fx.iter()) {
                            let old0 = *p0;
                            let old1 = *p1;
                            *p0 = sanitize_f32(j00 * old0 + j01 * old1 + xj).clamp(-64.0, 64.0);
                            *p1 = sanitize_f32(j10 * old0 + j11 * old1).clamp(-64.0, 64.0);
                        }
                    }
                }
                let _ = total_set(fp_re, slot, sanitize_f32(lam * ru0 + m_in).clamp(-128.0, 128.0));
                let _ = total_set(fp_im, slot, sanitize_f32(lam * ru1).clamp(-128.0, 128.0));
            }
        }
    }

    // ---------- BAND PT: optional M3-B BIBO-Normalized Rational Diffusive Power-Law Memory Tails (`C2` fix) ----------
    // Exact unit-DC-gain recursion `h_{c,m}(t) = lam_m * h_{c,m}(t-1) + (1 - lam_m) * u_in`
    // guarantees `|h_{c,m}(t)| <= ||u_in||_inf <= 32.0` for all `m = 0..6` and all `t >= 0`
    // (0 sawtooth resets, exact RTRL sync `h_{c,m} = sum_j w_{c,j} s_{filt,m,j}` forever,
    // exact step-survival tail `1 - S(t) = sum_m p_m(beta) * lam_m^{t+1} ~ t^{-beta}`!).
    let npt = bb_cfg.active_pt_channels();
    if npt > 0 {
        // 1. Update single shared BIBO-normalized multi-scale integrator buffer for exact O(M*ein) RTRL
        if let Some(ref mut tr) = sens {
            for m in 0..MODULAR_PT_SCALES {
                let lam = total_get_copy(&PT_LAM, m, 0.5);
                let one_m_lam = total_get_copy(&PT_ONE_MINUS_LAM, m, 0.5);
                let moff = m.saturating_mul(eff_in);
                if let (Some(dst), Some(fx)) = (tr.s_pt_x_filt.get_mut(moff..moff + eff_in), feat_x.get(..eff_in)) {
                    for (d, &xj) in dst.iter_mut().zip(fx.iter()) {
                        *d = sanitize_f32(lam * (*d) + one_m_lam * xj).clamp(-64.0, 64.0);
                    }
                }
            }
        }
        // 2. Advance per-channel BIBO-normalized states h_{c,m} and combine via Padé [2/2]^2 weights p_m(beta_c)
        for c in 0..npt {
            let woff = c.saturating_mul(eff_in);
            let mut u_in = 0.0_f32;
            if let Some(wc) = params.pt_in_w.get(woff..woff + eff_in) {
                u_in = sanitize_f32(fast_dot(wc, feat_x)).clamp(-32.0, 32.0);
            }
            let (beta, _) = powerlaw_beta_and_deriv(total_get_copy(params.pt_beta_u, c, 0.0), exact);
            let (pm, _) = powerlaw_weights_and_deriv(beta);
            let hoff = c.saturating_mul(MODULAR_PT_SCALES);
            let mut y = 0.0_f32;
            for m in 0..MODULAR_PT_SCALES {
                let lam = total_get_copy(&PT_LAM, m, 0.5);
                let one_m_lam = total_get_copy(&PT_ONE_MINUS_LAM, m, 0.5);
                let old = total_get_copy(pt_h, hoff + m, 0.0);
                let nh = sanitize_f32(lam * old + one_m_lam * u_in).clamp(-64.0, 64.0);
                let _ = total_set(pt_h, hoff + m, nh);
                y = sanitize_f32(y + total_get_copy(&pm, m, 0.0) * nh);
            }
            let _ = total_set(pt_y, c, sanitize_f32(y).clamp(-64.0, 64.0));
        }
    }
}

/// Applies optional P2 per-bank rotor adapter, SoA RMSNorm across all 5 bands, optional P1 NL block,
/// and rational Band Gates to populate `feat_normed` and `feat_gated`.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn assemble_gated_features_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    feat_x: &[f32],
    b0_x: &[f32],
    b0_y: &[f32],
    b0_z: &[f32],
    b1_re: &[f32],
    b1_im: &[f32],
    b2_x: &[f32],
    b2_y: &[f32],
    b2_z: &[f32],
    bf_x0: &[f32],
    bf_x1: &[f32],
    bf_x2: &[f32],
    bf_x3: &[f32],
    fp_re: &[f32],
    fp_im: &[f32],
    pt_y: &[f32],
    adapter_b1_t: &[f32],
    adapter_b2_gx: &[f32],
    adapter_b2_gy: &[f32],
    adapter_b2_gz: &[f32],
    b1_eff_re: &mut [f32],
    b1_eff_im: &mut [f32],
    b2_eff_x: &mut [f32],
    b2_eff_y: &mut [f32],
    b2_eff_z: &mut [f32],
    nl_raw: &mut [f32],
    gate_logits: &[f32],
    norm_inv: &mut [f32],
    bf_norm_inv: &mut [f32],
    fp_norm_inv: &mut [f32],
    pt_norm_inv: &mut [f32],
    gate_val: &mut [f32],
    gate_deriv: &mut [f32],
    feat_normed: &mut [f32],
    feat_gated: &mut [f32],
) {
    let exact = bb_cfg.exact_inv_sqrt;
    let b0_s = bb_cfg.active_b0_slots();
    let b0_dim = bb_cfg.b0_dim();
    let npt = bb_cfg.active_pt_channels();
    let pt_dim = bb_cfg.pt_dim();
    let n1 = bb_cfg.n_b1_2d;
    let b1_dim = bb_cfg.b1_dim();
    let fps = bb_cfg.fp_slots();
    let fp_dim = bb_cfg.fp_dim();
    let n2 = bb_cfg.n_b2_3d;
    let b2_dim = bb_cfg.b2_dim();
    let nf = bb_cfg.active_bf_slots();
    let bf_dim = bb_cfg.bf_dim();
    let nl_dim = bb_cfg.nl_dim();

    let off_b0 = eff_in;
    let off_pt = off_b0 + b0_dim;
    let off_b1 = off_pt + pt_dim;
    let off_fp = off_b1 + b1_dim;
    let off_b2 = off_fp + fp_dim;
    let off_bf = off_b2 + b2_dim;
    let off_nl = off_bf + bf_dim;
    let fdim = off_nl + nl_dim;

    // Band Skip
    let n0 = rmsnorm_band_into(feat_x, feat_normed, 0, 0.5, exact);

    // Band 0 (SoA)
    let n1_inv = if b0_s > 0 {
        if let Some(b0_dst) = feat_normed.get_mut(off_b0..off_pt) {
            let mut c = ArenaCursorMut::new(b0_dst);
            let dx = c.take(b0_s);
            let dy = c.take(b0_s);
            let dz = c.take(b0_s);
            rmsnorm_soa3_into(b0_x, b0_y, b0_z, dx, dy, dz, 0.05, exact)
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Band PT (optional M3-B BIBO-normalized Power-Law Tails; eps=0.05 matches all other bands)
    if npt > 0 {
        let pt_inv = rmsnorm_band_into(pt_y, feat_normed, off_pt, 0.05, exact);
        let _ = total_set(pt_norm_inv, 0, pt_inv);
    }

    // Band 1 (+ optional P2 adapter)
    let has_ad = bb_cfg.enable_bank_rotor_adapter && adapter_b1_t.len() >= n1;
    let n2_inv = if n1 > 0 {
        if let Some(b1_dst) = feat_normed.get_mut(off_b1..off_fp) {
            let mut c = ArenaCursorMut::new(b1_dst);
            let dre = c.take(n1);
            let dim = c.take(n1);
            if has_ad && b1_eff_re.len() >= n1 && b1_eff_im.len() >= n1 {
                for k in 0..n1 {
                    let u = (total_get_copy(b1_re, k, 0.0), total_get_copy(b1_im, k, 0.0));
                    let r = rot2_cayley_apply(total_get_copy(adapter_b1_t, k, 0.0), u);
                    let _ = total_set(b1_eff_re, k, r.0);
                    let _ = total_set(b1_eff_im, k, r.1);
                }
                rmsnorm_soa2_into(b1_eff_re, b1_eff_im, dre, dim, 0.05, exact)
            } else {
                rmsnorm_soa2_into(b1_re, b1_im, dre, dim, 0.05, exact)
            }
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Band FP (optional M3-A Fractional Cayley Powers R^{1/3}, R^{2/3}, R^1, own RMSNorm sharing Gate 2)
    if fps > 0 {
        let fp_inv = if let Some(fp_dst) = feat_normed.get_mut(off_fp..off_b2) {
            let mut c = ArenaCursorMut::new(fp_dst);
            let dre = c.take(fps);
            let dim = c.take(fps);
            rmsnorm_soa2_into(fp_re, fp_im, dre, dim, 0.05, exact)
        } else {
            1.0
        };
        let _ = total_set(fp_norm_inv, 0, fp_inv);
    }

    // Band 2 (+ optional P2 adapter)
    let n3_inv = if n2 > 0 {
        if let Some(b2_dst) = feat_normed.get_mut(off_b2..off_bf) {
            let mut c = ArenaCursorMut::new(b2_dst);
            let dx = c.take(n2);
            let dy = c.take(n2);
            let dz = c.take(n2);
            if has_ad && adapter_b2_gx.len() >= n2 && b2_eff_x.len() >= n2 {
                for s in 0..n2 {
                    let u = (
                        total_get_copy(b2_x, s, 0.0),
                        total_get_copy(b2_y, s, 0.0),
                        total_get_copy(b2_z, s, 0.0),
                    );
                    let g = (
                        total_get_copy(adapter_b2_gx, s, 0.0),
                        total_get_copy(adapter_b2_gy, s, 0.0),
                        total_get_copy(adapter_b2_gz, s, 0.0),
                    );
                    let r = rot3_cayley_vec_apply(g, u);
                    let _ = total_set(b2_eff_x, s, r.0);
                    let _ = total_set(b2_eff_y, s, r.1);
                    let _ = total_set(b2_eff_z, s, r.2);
                }
                rmsnorm_soa3_into(b2_eff_x, b2_eff_y, b2_eff_z, dx, dy, dz, 0.05, exact)
            } else {
                rmsnorm_soa3_into(b2_x, b2_y, b2_z, dx, dy, dz, 0.05, exact)
            }
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Band F (optional M2-B 4D fractional-d band, own RMSNorm sharing Band 3 gate)
    if nf > 0 {
        let nf_inv = if let Some(bf_dst) = feat_normed.get_mut(off_bf..off_nl) {
            let mut c = ArenaCursorMut::new(bf_dst);
            let d0 = c.take(nf);
            let d1 = c.take(nf);
            let d2 = c.take(nf);
            let d3 = c.take(nf);
            rmsnorm_soa4_into(bf_x0, bf_x1, bf_x2, bf_x3, d0, d1, d2, d3, 0.05, exact)
        } else {
            1.0
        };
        let _ = total_set(bf_norm_inv, 0, nf_inv);
    }

    // Band 4 (NL: J-XOR + Cross3D + 2ndMoment)
    let n4_inv = if nl_dim > 0 {
        if let (Some(b1n), Some(b2n)) = (feat_normed.get(off_b1..off_fp), feat_normed.get(off_b2..off_bf)) {
            let mut c1 = ArenaCursorRef::new(b1n);
            let b1n_re = c1.take(n1);
            let b1n_im = c1.take(n1);
            let mut c2 = ArenaCursorRef::new(b2n);
            let b2n_x = c2.take(n2);
            let b2n_y = c2.take(n2);
            let b2n_z = c2.take(n2);
            compute_nl_features_soa(bb_cfg, b1n_re, b1n_im, b2n_x, b2n_y, b2n_z, nl_raw);
        }
        rmsnorm_band_into(nl_raw, feat_normed, off_nl, 0.05, exact)
    } else {
        1.0
    };

    let _ = total_set(norm_inv, 0, n0);
    let _ = total_set(norm_inv, 1, n1_inv);
    let _ = total_set(norm_inv, 2, n2_inv);
    let _ = total_set(norm_inv, 3, n3_inv);
    let _ = total_set(norm_inv, 4, n4_inv);

    for b in 0..MODULAR_NUM_BANDS {
        let gl = total_get_copy(gate_logits, b, 0.0);
        let (gp, dgp) = rational_pos_and_deriv(gl);
        let _ = total_set(gate_val, b, 0.5 * gp);
        let _ = total_set(gate_deriv, b, 0.5 * dgp);
    }

    let bounds = [
        (0usize, eff_in),
        (off_b0, off_b1),
        (off_b1, off_b2),
        (off_b2, off_nl),
        (off_nl, fdim),
    ];
    for b in 0..MODULAR_NUM_BANDS {
        let (lo, hi) = total_get_copy(&bounds, b, (0, 0));
        if hi <= lo {
            continue;
        }
        let gv = total_get_copy(gate_val, b, 0.5);
        if let (Some(dst), Some(src)) = (feat_gated.get_mut(lo..hi), feat_normed.get(lo..hi)) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = sanitize_f32(s * gv);
            }
        }
    }
}

/// M2.1-A: 2-pass stateless orthogonal cross-rotor readout refinement (`ThoughtLoop K=2`, `H3` fix):
/// computes compressed rational bottleneck `z = sat(W_down * feat_gated_1)` and applies strictly
/// orthogonal Cayley twists `R_2(t_i)` / `R_3(g_s)` to `(b1_src, b2_src)` -> `(tl_b1, tl_b2)` before
/// readout (feedforward orthogonal FiLM; does NOT overwrite recurrent states `b1`/`b2` for step `t+1`).
/// Clamp `[-4.5, 4.5]` matches `rot2_cayley_apply` / `rot3_cayley_vec_apply` identically!
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn thought_loop_twist_forward_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    tl_w_down: &[f32],
    tl_u_b1: &[f32],
    tl_u_b2x: &[f32],
    tl_u_b2y: &[f32],
    tl_u_b2z: &[f32],
    feat_gated_1: &[f32],
    b1_src_re: &[f32],
    b1_src_im: &[f32],
    b2_src_x: &[f32],
    b2_src_y: &[f32],
    b2_src_z: &[f32],
    tl_z: &mut [f32],
    tl_dz: &mut [f32],
    tl_t1: &mut [f32],
    tl_g2x: &mut [f32],
    tl_g2y: &mut [f32],
    tl_g2z: &mut [f32],
    tl_b1_re: &mut [f32],
    tl_b1_im: &mut [f32],
    tl_b2_x: &mut [f32],
    tl_b2_y: &mut [f32],
    tl_b2_z: &mut [f32],
) {
    let r = bb_cfg.active_thought_rank();
    if r == 0 {
        return;
    }
    let fdim = bb_cfg.feat_dim(eff_in);
    let n1 = bb_cfg.n_b1_2d;
    let n2 = bb_cfg.n_b2_3d;
    let exact = bb_cfg.exact_inv_sqrt;

    // 1. Bottleneck thought vector z in (-1, 1)^r
    let mut z_loc = [0.0_f32; 8];
    for k in 0..r {
        let off = k.saturating_mul(fdim);
        let a = if let (Some(wr), Some(fg)) = (tl_w_down.get(off..off + fdim), feat_gated_1.get(..fdim)) {
            fast_dot(wr, fg)
        } else {
            0.0
        };
        let (zk, dzk) = rational_sat_and_deriv(a, exact);
        let _ = total_set(&mut z_loc, k, zk);
        if k < tl_z.len() {
            let _ = total_set(tl_z, k, zk);
        }
        if k < tl_dz.len() {
            let _ = total_set(tl_dz, k, dzk);
        }
    }

    // 2. Purely orthogonal SO(2) cross-rotor twist on Band 1
    for i in 0..n1 {
        let mut ti = 0.0_f32;
        for k in 0..r {
            let uki = total_get_copy(tl_u_b1, k.saturating_mul(n1) + i, 0.0);
            ti = sanitize_f32(ti + uki * total_get_copy(&z_loc, k, 0.0));
        }
        let t_half = sanitize_f32(0.5 * ti).clamp(-4.5, 4.5);
        if i < tl_t1.len() {
            let _ = total_set(tl_t1, i, t_half);
        }
        let u = (total_get_copy(b1_src_re, i, 0.0), total_get_copy(b1_src_im, i, 0.0));
        let rot = rot2_cayley_apply(t_half, u);
        let _ = total_set(tl_b1_re, i, rot.0);
        let _ = total_set(tl_b1_im, i, rot.1);
    }

    // 3. Purely orthogonal SO(3) cross-rotor twist on Band 2
    for s in 0..n2 {
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        let mut gz = 0.0_f32;
        for k in 0..r {
            let zk = total_get_copy(&z_loc, k, 0.0);
            let idx = k.saturating_mul(n2) + s;
            gx = sanitize_f32(gx + total_get_copy(tl_u_b2x, idx, 0.0) * zk);
            gy = sanitize_f32(gy + total_get_copy(tl_u_b2y, idx, 0.0) * zk);
            gz = sanitize_f32(gz + total_get_copy(tl_u_b2z, idx, 0.0) * zk);
        }
        let g = (
            sanitize_f32(0.5 * gx).clamp(-4.5, 4.5),
            sanitize_f32(0.5 * gy).clamp(-4.5, 4.5),
            sanitize_f32(0.5 * gz).clamp(-4.5, 4.5),
        );
        if s < tl_g2x.len() {
            let _ = total_set(tl_g2x, s, g.0);
            let _ = total_set(tl_g2y, s, g.1);
            let _ = total_set(tl_g2z, s, g.2);
        }
        let u = (
            total_get_copy(b2_src_x, s, 0.0),
            total_get_copy(b2_src_y, s, 0.0),
            total_get_copy(b2_src_z, s, 0.0),
        );
        let rot = rot3_cayley_vec_apply(g, u);
        let _ = total_set(tl_b2_x, s, rot.0);
        let _ = total_set(tl_b2_y, s, rot.1);
        let _ = total_set(tl_b2_z, s, rot.2);
    }
}

/// Exact backward through Band Gates, P1 NL block, and Band 1/2/F RMSNorm ONLY (no adapter/RTRL yet).
/// When `accumulate == true`, adds into `g_gates`, `grad_b1_*`, `grad_b2_*`, `grad_bf_*` instead of overwriting.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn backward_features_only_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    norm_inv: &[f32],
    bf_norm_inv: &[f32],
    fp_norm_inv: &[f32],
    pt_norm_inv: &[f32],
    gate_val: &[f32],
    gate_deriv: &[f32],
    feat_normed: &[f32],
    grad_feat: &mut [f32],
    grad_nl_raw: &mut [f32],
    grad_b1_re: &mut [f32],
    grad_b1_im: &mut [f32],
    grad_b2_x: &mut [f32],
    grad_b2_y: &mut [f32],
    grad_b2_z: &mut [f32],
    grad_bf_x0: &mut [f32],
    grad_bf_x1: &mut [f32],
    grad_bf_x2: &mut [f32],
    grad_bf_x3: &mut [f32],
    grad_fp_re: &mut [f32],
    grad_fp_im: &mut [f32],
    grad_pt_y: &mut [f32],
    g_gates: &mut [f32],
    accumulate: bool,
) {
    let b0_dim = bb_cfg.b0_dim();
    let npt = bb_cfg.active_pt_channels();
    let pt_dim = bb_cfg.pt_dim();
    let n1 = bb_cfg.n_b1_2d;
    let b1_dim = bb_cfg.b1_dim();
    let fps = bb_cfg.fp_slots();
    let fp_dim = bb_cfg.fp_dim();
    let n2 = bb_cfg.n_b2_3d;
    let b2_dim = bb_cfg.b2_dim();
    let nf = bb_cfg.active_bf_slots();
    let bf_dim = bb_cfg.bf_dim();
    let nl_dim = bb_cfg.nl_dim();

    let off_b0 = eff_in;
    let off_pt = off_b0 + b0_dim;
    let off_b1 = off_pt + pt_dim;
    let off_fp = off_b1 + b1_dim;
    let off_b2 = off_fp + fp_dim;
    let off_bf = off_b2 + b2_dim;
    let off_nl = off_bf + bf_dim;
    let fdim = off_nl + nl_dim;

    let bounds = [
        (0usize, off_b0),
        (off_b0, off_b1),
        (off_b1, off_b2),
        (off_b2, off_nl),
        (off_nl, fdim),
    ];

    // 1. Band gates gradients & scaling grad_feat -> grad_feat_normed
    for b in 0..MODULAR_NUM_BANDS {
        let (lo, hi) = total_get_copy(&bounds, b, (0, 0));
        let dg = total_get_copy(gate_deriv, b, 0.0);
        let mut dot_g = 0.0_f32;
        for i in lo..hi {
            dot_g = sanitize_f32(
                dot_g + total_get_copy(grad_feat, i, 0.0) * total_get_copy(feat_normed, i, 0.0),
            );
        }
        let val = sanitize_f32(dg * dot_g);
        let prev = if accumulate { total_get_copy(g_gates, b, 0.0) } else { 0.0 };
        let _ = total_set(g_gates, b, sanitize_f32(prev + val));
    }
    for b in 0..MODULAR_NUM_BANDS {
        let (lo, hi) = total_get_copy(&bounds, b, (0, 0));
        let gv = total_get_copy(gate_val, b, 0.5);
        if let Some(sub) = grad_feat.get_mut(lo..hi) {
            for p in sub.iter_mut() {
                *p = sanitize_f32(*p * gv);
            }
        }
    }

    // 2. Optional P1 NL backward (directly accumulates into grad_feat[off_b1..off_fp] and [off_b2..off_bf])
    if nl_dim > 0 {
        if let (Some(gnl), Some(nnl)) = (grad_feat.get(off_nl..fdim), feat_normed.get(off_nl..fdim)) {
            rmsnorm_band_backward(gnl, nnl, total_get_copy(norm_inv, 4, 1.0), grad_nl_raw);
        }
        if let (Some(b1n), Some(b2n), Some(gf_b12)) = (
            feat_normed.get(off_b1..off_fp),
            feat_normed.get(off_b2..off_bf),
            grad_feat.get_mut(off_b1..off_bf),
        ) {
            let mut cr1 = ArenaCursorRef::new(b1n);
            let b1n_re = cr1.take(n1);
            let b1n_im = cr1.take(n1);
            let mut cr2 = ArenaCursorRef::new(b2n);
            let b2n_x = cr2.take(n2);
            let b2n_y = cr2.take(n2);
            let b2n_z = cr2.take(n2);

            let mut cw = ArenaCursorMut::new(gf_b12);
            let gb1_re = cw.take(n1);
            let gb1_im = cw.take(n1);
            cw.skip(fp_dim);
            let gb2_x = cw.take(n2);
            let gb2_y = cw.take(n2);
            let gb2_z = cw.take(n2);

            compute_nl_features_soa_backward(
                bb_cfg, b1n_re, b1n_im, b2n_x, b2n_y, b2n_z, grad_nl_raw, gb1_re, gb1_im, gb2_x, gb2_y, gb2_z,
            );
        }
    }

    // 3. RMSNorm backward for Band PT, Band 1, Band FP, Band 2, and optional M2-B Band F
    if !accumulate {
        if npt > 0 {
            if let (Some(gnp), Some(nps)) = (grad_feat.get(off_pt..off_b1), feat_normed.get(off_pt..off_b1)) {
                rmsnorm_band_backward(gnp, nps, total_get_copy(pt_norm_inv, 0, 1.0), grad_pt_y);
            }
        }
        if n1 > 0 {
            if let (Some(gn1), Some(n1s)) = (grad_feat.get(off_b1..off_fp), feat_normed.get(off_b1..off_fp)) {
                let mut cg = ArenaCursorRef::new(gn1);
                let gn_re = cg.take(n1);
                let gn_im = cg.take(n1);
                let mut cn = ArenaCursorRef::new(n1s);
                let n_re = cn.take(n1);
                let n_im = cn.take(n1);
                rmsnorm_soa2_backward(gn_re, gn_im, n_re, n_im, total_get_copy(norm_inv, 2, 1.0), grad_b1_re, grad_b1_im);
            }
        }
        if fps > 0 {
            if let (Some(gnfp), Some(nfps)) = (grad_feat.get(off_fp..off_b2), feat_normed.get(off_fp..off_b2)) {
                let mut cg = ArenaCursorRef::new(gnfp);
                let gn_re = cg.take(fps);
                let gn_im = cg.take(fps);
                let mut cn = ArenaCursorRef::new(nfps);
                let n_re = cn.take(fps);
                let n_im = cn.take(fps);
                rmsnorm_soa2_backward(gn_re, gn_im, n_re, n_im, total_get_copy(fp_norm_inv, 0, 1.0), grad_fp_re, grad_fp_im);
            }
        }
        if n2 > 0 {
            if let (Some(gn2), Some(n2s)) = (grad_feat.get(off_b2..off_bf), feat_normed.get(off_b2..off_bf)) {
                let mut cg = ArenaCursorRef::new(gn2);
                let gn_x = cg.take(n2);
                let gn_y = cg.take(n2);
                let gn_z = cg.take(n2);
                let mut cn = ArenaCursorRef::new(n2s);
                let n_x = cn.take(n2);
                let n_y = cn.take(n2);
                let n_z = cn.take(n2);
                rmsnorm_soa3_backward(gn_x, gn_y, gn_z, n_x, n_y, n_z, total_get_copy(norm_inv, 3, 1.0), grad_b2_x, grad_b2_y, grad_b2_z);
            }
        }
        if nf > 0 {
            if let (Some(gnf), Some(nfs)) = (grad_feat.get(off_bf..off_nl), feat_normed.get(off_bf..off_nl)) {
                let mut cg = ArenaCursorRef::new(gnf);
                let gn0 = cg.take(nf);
                let gn1 = cg.take(nf);
                let gn2 = cg.take(nf);
                let gn3 = cg.take(nf);
                let mut cn = ArenaCursorRef::new(nfs);
                let n0 = cn.take(nf);
                let n1s = cn.take(nf);
                let n2s = cn.take(nf);
                let n3s = cn.take(nf);
                rmsnorm_soa4_backward(
                    gn0, gn1, gn2, gn3, n0, n1s, n2s, n3s,
                    total_get_copy(bf_norm_inv, 0, 1.0),
                    grad_bf_x0, grad_bf_x1, grad_bf_x2, grad_bf_x3,
                );
            }
        }
    } else {
        // Accumulate into existing grad_pt/b1/fp/b2/bf (used for Pass 1 of ThoughtLoop K=2, 0 allocs!)
        if npt > 0 {
            if let (Some(gnp), Some(nps)) = (grad_feat.get(off_pt..off_b1), feat_normed.get(off_pt..off_b1)) {
                let inv_r = total_get_copy(pt_norm_inv, 0, 1.0);
                let inv_dim = total_div_f32(1.0, npt as f32, 0.0);
                let coeff = sanitize_f32(fast_dot(gnp, nps) * inv_dim);
                for c in 0..npt {
                    let dp = sanitize_f32(inv_r * (total_get_copy(gnp, c, 0.0) - coeff * total_get_copy(nps, c, 0.0)));
                    let _ = total_set(grad_pt_y, c, sanitize_f32(total_get_copy(grad_pt_y, c, 0.0) + dp));
                }
            }
        }
        if n1 > 0 {
            if let (Some(gn1), Some(n1s)) = (grad_feat.get(off_b1..off_fp), feat_normed.get(off_b1..off_fp)) {
                let mut cg = ArenaCursorRef::new(gn1);
                let gn_re = cg.take(n1);
                let gn_im = cg.take(n1);
                let mut cn = ArenaCursorRef::new(n1s);
                let n_re = cn.take(n1);
                let n_im = cn.take(n1);
                let inv_r = total_get_copy(norm_inv, 2, 1.0);
                let inv_dim = total_div_f32(1.0, (n1 * 2) as f32, 0.0);
                let dot = sanitize_f32(fast_dot(gn_re, n_re) + fast_dot(gn_im, n_im));
                let coeff = sanitize_f32(dot * inv_dim);
                for i in 0..n1 {
                    let dr = sanitize_f32(inv_r * (total_get_copy(gn_re, i, 0.0) - coeff * total_get_copy(n_re, i, 0.0)));
                    let di = sanitize_f32(inv_r * (total_get_copy(gn_im, i, 0.0) - coeff * total_get_copy(n_im, i, 0.0)));
                    let _ = total_set(grad_b1_re, i, sanitize_f32(total_get_copy(grad_b1_re, i, 0.0) + dr));
                    let _ = total_set(grad_b1_im, i, sanitize_f32(total_get_copy(grad_b1_im, i, 0.0) + di));
                }
            }
        }
        if fps > 0 {
            if let (Some(gnfp), Some(nfps)) = (grad_feat.get(off_fp..off_b2), feat_normed.get(off_fp..off_b2)) {
                let mut cg = ArenaCursorRef::new(gnfp);
                let gn_re = cg.take(fps);
                let gn_im = cg.take(fps);
                let mut cn = ArenaCursorRef::new(nfps);
                let n_re = cn.take(fps);
                let n_im = cn.take(fps);
                let inv_r = total_get_copy(fp_norm_inv, 0, 1.0);
                let inv_dim = total_div_f32(1.0, (fps * 2) as f32, 0.0);
                let dot = sanitize_f32(fast_dot(gn_re, n_re) + fast_dot(gn_im, n_im));
                let coeff = sanitize_f32(dot * inv_dim);
                for i in 0..fps {
                    let dr = sanitize_f32(inv_r * (total_get_copy(gn_re, i, 0.0) - coeff * total_get_copy(n_re, i, 0.0)));
                    let di = sanitize_f32(inv_r * (total_get_copy(gn_im, i, 0.0) - coeff * total_get_copy(n_im, i, 0.0)));
                    let _ = total_set(grad_fp_re, i, sanitize_f32(total_get_copy(grad_fp_re, i, 0.0) + dr));
                    let _ = total_set(grad_fp_im, i, sanitize_f32(total_get_copy(grad_fp_im, i, 0.0) + di));
                }
            }
        }
        if n2 > 0 {
            if let (Some(gn2), Some(n2s)) = (grad_feat.get(off_b2..off_bf), feat_normed.get(off_b2..off_bf)) {
                let mut cg = ArenaCursorRef::new(gn2);
                let gn_x = cg.take(n2);
                let gn_y = cg.take(n2);
                let gn_z = cg.take(n2);
                let mut cn = ArenaCursorRef::new(n2s);
                let n_x = cn.take(n2);
                let n_y = cn.take(n2);
                let n_z = cn.take(n2);
                let inv_r = total_get_copy(norm_inv, 3, 1.0);
                let inv_dim = total_div_f32(1.0, (n2 * 3) as f32, 0.0);
                let dot = sanitize_f32(fast_dot(gn_x, n_x) + fast_dot(gn_y, n_y) + fast_dot(gn_z, n_z));
                let coeff = sanitize_f32(dot * inv_dim);
                for s in 0..n2 {
                    let dx = sanitize_f32(inv_r * (total_get_copy(gn_x, s, 0.0) - coeff * total_get_copy(n_x, s, 0.0)));
                    let dy = sanitize_f32(inv_r * (total_get_copy(gn_y, s, 0.0) - coeff * total_get_copy(n_y, s, 0.0)));
                    let dz = sanitize_f32(inv_r * (total_get_copy(gn_z, s, 0.0) - coeff * total_get_copy(n_z, s, 0.0)));
                    let _ = total_set(grad_b2_x, s, sanitize_f32(total_get_copy(grad_b2_x, s, 0.0) + dx));
                    let _ = total_set(grad_b2_y, s, sanitize_f32(total_get_copy(grad_b2_y, s, 0.0) + dy));
                    let _ = total_set(grad_b2_z, s, sanitize_f32(total_get_copy(grad_b2_z, s, 0.0) + dz));
                }
            }
        }
        if nf > 0 {
            if let (Some(gnf), Some(nfs)) = (grad_feat.get(off_bf..off_nl), feat_normed.get(off_bf..off_nl)) {
                let mut cg = ArenaCursorRef::new(gnf);
                let gn0 = cg.take(nf);
                let gn1 = cg.take(nf);
                let gn2 = cg.take(nf);
                let gn3 = cg.take(nf);
                let mut cn = ArenaCursorRef::new(nfs);
                let n0 = cn.take(nf);
                let n1s = cn.take(nf);
                let n2s = cn.take(nf);
                let n3s = cn.take(nf);
                let inv_r = total_get_copy(bf_norm_inv, 0, 1.0);
                let inv_dim = total_div_f32(1.0, (nf * 4) as f32, 0.0);
                let dot = sanitize_f32(
                    fast_dot(gn0, n0) + fast_dot(gn1, n1s) + fast_dot(gn2, n2s) + fast_dot(gn3, n3s),
                );
                let coeff = sanitize_f32(dot * inv_dim);
                for s in 0..nf {
                    let d0 = sanitize_f32(inv_r * (total_get_copy(gn0, s, 0.0) - coeff * total_get_copy(n0, s, 0.0)));
                    let d1 = sanitize_f32(inv_r * (total_get_copy(gn1, s, 0.0) - coeff * total_get_copy(n1s, s, 0.0)));
                    let d2 = sanitize_f32(inv_r * (total_get_copy(gn2, s, 0.0) - coeff * total_get_copy(n2s, s, 0.0)));
                    let d3 = sanitize_f32(inv_r * (total_get_copy(gn3, s, 0.0) - coeff * total_get_copy(n3s, s, 0.0)));
                    let _ = total_set(grad_bf_x0, s, sanitize_f32(total_get_copy(grad_bf_x0, s, 0.0) + d0));
                    let _ = total_set(grad_bf_x1, s, sanitize_f32(total_get_copy(grad_bf_x1, s, 0.0) + d1));
                    let _ = total_set(grad_bf_x2, s, sanitize_f32(total_get_copy(grad_bf_x2, s, 0.0) + d2));
                    let _ = total_set(grad_bf_x3, s, sanitize_f32(total_get_copy(grad_bf_x3, s, 0.0) + d3));
                }
            }
        }
    }
}

/// M2.1-A: Exact backward through the orthogonal Cayley twist and rational thought bottleneck.
/// Writes direct rotor gradients `d_src` into `(tl_d_b1, tl_d_b2)`, Pass-1 feature gradient into `tl_grad_feat_1`,
/// and exact parameter gradients into `grads.tl_w_down`, `grads.tl_u_b1`, `grads.tl_u_b2x/y/z`.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn thought_loop_twist_backward_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    tl_w_down: &[f32],
    tl_u_b1: &[f32],
    tl_u_b2x: &[f32],
    tl_u_b2y: &[f32],
    tl_u_b2z: &[f32],
    feat_gated_1: &[f32],
    b1_src_re: &[f32],
    b1_src_im: &[f32],
    b2_src_x: &[f32],
    b2_src_y: &[f32],
    b2_src_z: &[f32],
    tl_z: &[f32],
    tl_dz: &[f32],
    tl_t1: &[f32],
    tl_g2x: &[f32],
    tl_g2y: &[f32],
    tl_g2z: &[f32],
    grad_tl_b1_re: &[f32],
    grad_tl_b1_im: &[f32],
    grad_tl_b2_x: &[f32],
    grad_tl_b2_y: &[f32],
    grad_tl_b2_z: &[f32],
    tl_d_b1_re: &mut [f32],
    tl_d_b1_im: &mut [f32],
    tl_d_b2_x: &mut [f32],
    tl_d_b2_y: &mut [f32],
    tl_d_b2_z: &mut [f32],
    tl_grad_feat_1: &mut [f32],
    g_tl_w_down: &mut [f32],
    g_tl_u_b1: &mut [f32],
    g_tl_u_b2x: &mut [f32],
    g_tl_u_b2y: &mut [f32],
    g_tl_u_b2z: &mut [f32],
) {
    let r = bb_cfg.active_thought_rank();
    if r == 0 {
        return;
    }
    let fdim = bb_cfg.feat_dim(eff_in);
    let n1 = bb_cfg.n_b1_2d;
    let n2 = bb_cfg.n_b2_3d;

    let mut dz_acc = [0.0_f32; 8];

    // 1. Backprop through Band 1 SO(2) twist
    for i in 0..n1 {
        let u = (total_get_copy(b1_src_re, i, 0.0), total_get_copy(b1_src_im, i, 0.0));
        let gr = (total_get_copy(grad_tl_b1_re, i, 0.0), total_get_copy(grad_tl_b1_im, i, 0.0));
        let (gu, dt) = rot2_cayley_backward(total_get_copy(tl_t1, i, 0.0), u, gr);
        let _ = total_set(tl_d_b1_re, i, gu.0);
        let _ = total_set(tl_d_b1_im, i, gu.1);
        let h_dt = sanitize_f32(0.5 * dt);
        for k in 0..r {
            let idx = k.saturating_mul(n1) + i;
            let zk = total_get_copy(tl_z, k, 0.0);
            let _ = total_set(g_tl_u_b1, idx, sanitize_f32(h_dt * zk));
            let uki = total_get_copy(tl_u_b1, idx, 0.0);
            let prev = total_get_copy(&dz_acc, k, 0.0);
            let _ = total_set(&mut dz_acc, k, sanitize_f32(prev + h_dt * uki));
        }
    }

    // 2. Backprop through Band 2 SO(3) twist
    for s in 0..n2 {
        let u = (
            total_get_copy(b2_src_x, s, 0.0),
            total_get_copy(b2_src_y, s, 0.0),
            total_get_copy(b2_src_z, s, 0.0),
        );
        let g = (
            total_get_copy(tl_g2x, s, 0.0),
            total_get_copy(tl_g2y, s, 0.0),
            total_get_copy(tl_g2z, s, 0.0),
        );
        let gr = (
            total_get_copy(grad_tl_b2_x, s, 0.0),
            total_get_copy(grad_tl_b2_y, s, 0.0),
            total_get_copy(grad_tl_b2_z, s, 0.0),
        );
        let (gu, gg) = rot3_cayley_vec_backward(g, u, gr);
        let _ = total_set(tl_d_b2_x, s, gu.0);
        let _ = total_set(tl_d_b2_y, s, gu.1);
        let _ = total_set(tl_d_b2_z, s, gu.2);
        let hx = sanitize_f32(0.5 * gg.0);
        let hy = sanitize_f32(0.5 * gg.1);
        let hz = sanitize_f32(0.5 * gg.2);
        for k in 0..r {
            let idx = k.saturating_mul(n2) + s;
            let zk = total_get_copy(tl_z, k, 0.0);
            let _ = total_set(g_tl_u_b2x, idx, sanitize_f32(hx * zk));
            let _ = total_set(g_tl_u_b2y, idx, sanitize_f32(hy * zk));
            let _ = total_set(g_tl_u_b2z, idx, sanitize_f32(hz * zk));
            let prev = total_get_copy(&dz_acc, k, 0.0);
            let contrib = sanitize_f32(
                hx * total_get_copy(tl_u_b2x, idx, 0.0)
                    + hy * total_get_copy(tl_u_b2y, idx, 0.0)
                    + hz * total_get_copy(tl_u_b2z, idx, 0.0),
            );
            let _ = total_set(&mut dz_acc, k, sanitize_f32(prev + contrib));
        }
    }

    // 3. Backprop through rational saturation bottleneck into W_down and Pass-1 feat_gated_1
    tl_grad_feat_1.fill(0.0);
    for k in 0..r {
        let da = sanitize_f32(total_get_copy(&dz_acc, k, 0.0) * total_get_copy(tl_dz, k, 0.0));
        let off = k.saturating_mul(fdim);
        if let (Some(gw), Some(fg)) = (g_tl_w_down.get_mut(off..off + fdim), feat_gated_1.get(..fdim)) {
            for (d, &f) in gw.iter_mut().zip(fg.iter()) {
                *d = sanitize_f32(da * f);
            }
        }
        if let (Some(gf), Some(w)) = (tl_grad_feat_1.get_mut(..fdim), tl_w_down.get(off..off + fdim)) {
            for (d, &wi) in gf.iter_mut().zip(w.iter()) {
                *d = sanitize_f32(*d + da * wi);
            }
        }
    }
}

/// Stage 4+5 of backbone backward: optional P2 bank rotor adapter backward + RTRL sensitivity projection.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn backward_adapter_and_rtrl_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    b1_re: &[f32],
    b1_im: &[f32],
    b2_x: &[f32],
    b2_y: &[f32],
    b2_z: &[f32],
    pt_beta_u: &[f32],
    pt_h: &[f32],
    adapter_b1_t: &[f32],
    adapter_b2_gx: &[f32],
    adapter_b2_gy: &[f32],
    adapter_b2_gz: &[f32],
    grad_b1_re: &mut [f32],
    grad_b1_im: &mut [f32],
    grad_b2_x: &mut [f32],
    grad_b2_y: &mut [f32],
    grad_b2_z: &mut [f32],
    grad_bf_x0: &[f32],
    grad_bf_x1: &[f32],
    grad_bf_x2: &[f32],
    grad_bf_x3: &[f32],
    grad_fp_re: &[f32],
    grad_fp_im: &[f32],
    grad_pt_y: &[f32],
    g_adapter_b1_t: &mut [f32],
    g_adapter_b2_gx: &mut [f32],
    g_adapter_b2_gy: &mut [f32],
    g_adapter_b2_gz: &mut [f32],
    sens: &RtrlSensViewMut<'_>,
    grads: &mut BackboneGradViewMut<'_>,
) {
    let n1 = bb_cfg.n_b1_2d;
    let n2 = bb_cfg.n_b2_3d;
    let nf = bb_cfg.active_bf_slots();

    // 4. Optional P2 bank rotor adapter backward
    if bb_cfg.enable_bank_rotor_adapter {
        if adapter_b1_t.len() >= n1 && adapter_b2_gx.len() >= n2 {
            for k in 0..n1 {
                let u = (total_get_copy(b1_re, k, 0.0), total_get_copy(b1_im, k, 0.0));
                let gr = (total_get_copy(grad_b1_re, k, 0.0), total_get_copy(grad_b1_im, k, 0.0));
                let (gu, gt) = rot2_cayley_backward(total_get_copy(adapter_b1_t, k, 0.0), u, gr);
                let _ = total_set(g_adapter_b1_t, k, gt);
                let _ = total_set(grad_b1_re, k, gu.0);
                let _ = total_set(grad_b1_im, k, gu.1);
            }
            for s in 0..n2 {
                let u = (
                    total_get_copy(b2_x, s, 0.0),
                    total_get_copy(b2_y, s, 0.0),
                    total_get_copy(b2_z, s, 0.0),
                );
                let g = (
                    total_get_copy(adapter_b2_gx, s, 0.0),
                    total_get_copy(adapter_b2_gy, s, 0.0),
                    total_get_copy(adapter_b2_gz, s, 0.0),
                );
                let gr = (
                    total_get_copy(grad_b2_x, s, 0.0),
                    total_get_copy(grad_b2_y, s, 0.0),
                    total_get_copy(grad_b2_z, s, 0.0),
                );
                let (gu, gg) = rot3_cayley_vec_backward(g, u, gr);
                let _ = total_set(g_adapter_b2_gx, s, gg.0);
                let _ = total_set(g_adapter_b2_gy, s, gg.1);
                let _ = total_set(g_adapter_b2_gz, s, gg.2);
                let _ = total_set(grad_b2_x, s, gu.0);
                let _ = total_set(grad_b2_y, s, gu.1);
                let _ = total_set(grad_b2_z, s, gu.2);
            }
        } else {
            g_adapter_b1_t.fill(0.0);
            g_adapter_b2_gx.fill(0.0);
            g_adapter_b2_gy.fill(0.0);
            g_adapter_b2_gz.fill(0.0);
        }
    }

    // 5. Project onto SoA RTRL sensitivities -> instant parameter gradients
    let sel_on = bb_cfg.has_sel();
    let fb_on = bb_cfg.has_fb();
    let diode_on = bb_cfg.has_diode();

    for k in 0..n1 {
        let gb0 = total_get_copy(grad_b1_re, k, 0.0);
        let gb1 = total_get_copy(grad_b1_im, k, 0.0);
        let _ = total_set(grads.b1_alpha, k, gb0 * total_get_copy(sens.s_b1_alpha_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_alpha_im, k, 0.0));
        let _ = total_set(grads.b1_omega, k, gb0 * total_get_copy(sens.s_b1_omega_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_omega_im, k, 0.0));
        let woff = k.saturating_mul(eff_in);
        if let (Some(dst), Some(sr), Some(si)) = (
            grads.b1_in_w.get_mut(woff..woff + eff_in),
            sens.s_b1_inw_re.get(woff..woff + eff_in),
            sens.s_b1_inw_im.get(woff..woff + eff_in),
        ) {
            for ((d, &r), &m) in dst.iter_mut().zip(sr.iter()).zip(si.iter()) {
                *d = gb0 * r + gb1 * m;
            }
        }
        if sel_on {
            if let (Some(dst), Some(sr), Some(si)) = (
                grads.b1_sel_w.get_mut(woff..woff + eff_in),
                sens.s_b1_selw_re.get(woff..woff + eff_in),
                sens.s_b1_selw_im.get(woff..woff + eff_in),
            ) {
                for ((d, &r), &m) in dst.iter_mut().zip(sr.iter()).zip(si.iter()) {
                    *d = gb0 * r + gb1 * m;
                }
            }
        }
        if sel_on {
            let _ = total_set(grads.b1_beta, k, gb0 * total_get_copy(sens.s_b1_beta_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_beta_im, k, 0.0));
            let _ = total_set(grads.b1_bdelta, k, gb0 * total_get_copy(sens.s_b1_bdelta_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_bdelta_im, k, 0.0));
            if fb_on {
                let _ = total_set(grads.b1_qfb_re, k, gb0 * total_get_copy(sens.s_b1_qfb_pr_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_qfb_pr_im, k, 0.0));
                let _ = total_set(grads.b1_qfb_im, k, gb0 * total_get_copy(sens.s_b1_qfb_pi_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_qfb_pi_im, k, 0.0));
            }
            if diode_on {
                let _ = total_set(grads.b1_vdr_re, k, gb0 * total_get_copy(sens.s_b1_vdr_pr_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_vdr_pr_im, k, 0.0));
                let _ = total_set(grads.b1_vdr_im, k, gb0 * total_get_copy(sens.s_b1_vdr_pi_re, k, 0.0) + gb1 * total_get_copy(sens.s_b1_vdr_pi_im, k, 0.0));
            }
        }
    }

    for s in 0..n2 {
        let gb0 = total_get_copy(grad_b2_x, s, 0.0);
        let gb1 = total_get_copy(grad_b2_y, s, 0.0);
        let gb2 = total_get_copy(grad_b2_z, s, 0.0);
        let dot3 = |ax: &[f32], ay: &[f32], az: &[f32], idx: usize| -> f32 {
            gb0 * total_get_copy(ax, idx, 0.0)
                + gb1 * total_get_copy(ay, idx, 0.0)
                + gb2 * total_get_copy(az, idx, 0.0)
        };
        let _ = total_set(grads.b2_alpha, s, dot3(sens.s_b2_alpha_x, sens.s_b2_alpha_y, sens.s_b2_alpha_z, s));
        let _ = total_set(grads.b2_omega, s, dot3(sens.s_b2_omega_x, sens.s_b2_omega_y, sens.s_b2_omega_z, s));
        let woff = s.saturating_mul(eff_in);
        if let (Some(dst), Some(sx), Some(sy), Some(sz)) = (
            grads.b2_in_w.get_mut(woff..woff + eff_in),
            sens.s_b2_inw_x.get(woff..woff + eff_in),
            sens.s_b2_inw_y.get(woff..woff + eff_in),
            sens.s_b2_inw_z.get(woff..woff + eff_in),
        ) {
            for (((d, &x), &y), &z) in dst.iter_mut().zip(sx.iter()).zip(sy.iter()).zip(sz.iter()) {
                *d = gb0 * x + gb1 * y + gb2 * z;
            }
        }
        if sel_on {
            if let (Some(dst), Some(sx), Some(sy), Some(sz)) = (
                grads.b2_sel_w.get_mut(woff..woff + eff_in),
                sens.s_b2_selw_x.get(woff..woff + eff_in),
                sens.s_b2_selw_y.get(woff..woff + eff_in),
                sens.s_b2_selw_z.get(woff..woff + eff_in),
            ) {
                for (((d, &x), &y), &z) in dst.iter_mut().zip(sx.iter()).zip(sy.iter()).zip(sz.iter()) {
                    *d = gb0 * x + gb1 * y + gb2 * z;
                }
            }
        }
        if sel_on {
            let _ = total_set(grads.b2_beta, s, dot3(sens.s_b2_beta_x, sens.s_b2_beta_y, sens.s_b2_beta_z, s));
            let _ = total_set(grads.b2_bdelta, s, dot3(sens.s_b2_bdelta_x, sens.s_b2_bdelta_y, sens.s_b2_bdelta_z, s));
            if fb_on {
                let _ = total_set(grads.b2_qfb_x, s, dot3(sens.s_b2_qfb_px_x, sens.s_b2_qfb_px_y, sens.s_b2_qfb_px_z, s));
                let _ = total_set(grads.b2_qfb_y, s, dot3(sens.s_b2_qfb_py_x, sens.s_b2_qfb_py_y, sens.s_b2_qfb_py_z, s));
                let _ = total_set(grads.b2_qfb_z, s, dot3(sens.s_b2_qfb_pz_x, sens.s_b2_qfb_pz_y, sens.s_b2_qfb_pz_z, s));
            }
            if diode_on {
                let _ = total_set(grads.b2_vdr_x, s, dot3(sens.s_b2_vdr_px_x, sens.s_b2_vdr_px_y, sens.s_b2_vdr_px_z, s));
                let _ = total_set(grads.b2_vdr_y, s, dot3(sens.s_b2_vdr_py_x, sens.s_b2_vdr_py_y, sens.s_b2_vdr_py_z, s));
                let _ = total_set(grads.b2_vdr_z, s, dot3(sens.s_b2_vdr_pz_x, sens.s_b2_vdr_pz_y, sens.s_b2_vdr_pz_z, s));
            }
        }
    }

    for s in 0..nf {
        let g0 = total_get_copy(grad_bf_x0, s, 0.0);
        let g1 = total_get_copy(grad_bf_x1, s, 0.0);
        let g2 = total_get_copy(grad_bf_x2, s, 0.0);
        let g3 = total_get_copy(grad_bf_x3, s, 0.0);
        let dot4 = |a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], idx: usize| -> f32 {
            sanitize_f32(
                g0 * total_get_copy(a0, idx, 0.0)
                    + g1 * total_get_copy(a1, idx, 0.0)
                    + g2 * total_get_copy(a2, idx, 0.0)
                    + g3 * total_get_copy(a3, idx, 0.0),
            )
        };
        let _ = total_set(grads.bf_alpha, s, dot4(sens.s_bf_alpha_0, sens.s_bf_alpha_1, sens.s_bf_alpha_2, sens.s_bf_alpha_3, s));
        let p_off = s.saturating_mul(6);
        for k in 0..6usize {
            let _ = total_set(grads.bf_th, p_off + k, dot4(sens.s_bf_th_0, sens.s_bf_th_1, sens.s_bf_th_2, sens.s_bf_th_3, p_off + k));
        }
        let _ = total_set(grads.bf_u2, s, dot4(sens.s_bf_u2_0, sens.s_bf_u2_1, sens.s_bf_u2_2, sens.s_bf_u2_3, s));
        let _ = total_set(grads.bf_u3, s, dot4(sens.s_bf_u3_0, sens.s_bf_u3_1, sens.s_bf_u3_2, sens.s_bf_u3_3, s));
        let woff = s.saturating_mul(eff_in);
        for j in 0..eff_in {
            let _ = total_set(grads.bf_in_w, woff + j, dot4(sens.s_bf_inw_0, sens.s_bf_inw_1, sens.s_bf_inw_2, sens.s_bf_inw_3, woff + j));
        }
    }

    // M3-A FracPowerBand RTRL projection: sum gradients from all 3 power sub-rotors (p=1,2,3) into shared triad params!
    let nfp = bb_cfg.active_fp_triads();
    for g in 0..nfp {
        let mut ga = 0.0_f32;
        let mut gw = 0.0_f32;
        let woff = g.saturating_mul(eff_in);
        if let Some(dst) = grads.fp_in_w.get_mut(woff..woff + eff_in) {
            dst.fill(0.0);
        }
        for pi in 0..3usize {
            let slot = g.saturating_mul(3) + pi;
            let gr = total_get_copy(grad_fp_re, slot, 0.0);
            let gi = total_get_copy(grad_fp_im, slot, 0.0);
            ga = sanitize_f32(
                ga + gr * total_get_copy(sens.s_fp_alpha_re, slot, 0.0)
                    + gi * total_get_copy(sens.s_fp_alpha_im, slot, 0.0),
            );
            gw = sanitize_f32(
                gw + gr * total_get_copy(sens.s_fp_omega_re, slot, 0.0)
                    + gi * total_get_copy(sens.s_fp_omega_im, slot, 0.0),
            );
            let swoff = slot.saturating_mul(eff_in);
            if let (Some(dst), Some(sr), Some(si)) = (
                grads.fp_in_w.get_mut(woff..woff + eff_in),
                sens.s_fp_inw_re.get(swoff..swoff + eff_in),
                sens.s_fp_inw_im.get(swoff..swoff + eff_in),
            ) {
                for ((d, &r), &m) in dst.iter_mut().zip(sr.iter()).zip(si.iter()) {
                    *d = sanitize_f32(*d + gr * r + gi * m);
                }
            }
        }
        let _ = total_set(grads.fp_alpha, g, ga);
        let _ = total_set(grads.fp_omega, g, gw);
    }

    // M3-B PowerLawTailBand exact RTRL projection: beta_u via exact division-free dp_m/dbeta & pt_in_w via shared s_pt_x_filt!
    let npt = bb_cfg.active_pt_channels();
    if npt > 0 {
        let exact = bb_cfg.exact_inv_sqrt;
        for c in 0..npt {
            let gy = total_get_copy(grad_pt_y, c, 0.0);
            let (beta, dbeta_du) = powerlaw_beta_and_deriv(total_get_copy(pt_beta_u, c, 0.0), exact);
            let (pm, dpm_dbeta) = powerlaw_weights_and_deriv(beta);
            let hoff = c.saturating_mul(MODULAR_PT_SCALES);
            let mut dy_dbeta = 0.0_f32;
            for m in 0..MODULAR_PT_SCALES {
                let hm = total_get_copy(pt_h, hoff + m, 0.0);
                dy_dbeta = sanitize_f32(dy_dbeta + total_get_copy(&dpm_dbeta, m, 0.0) * hm);
            }
            let _ = total_set(
                grads.pt_beta_u,
                c,
                sanitize_f32(gy * dbeta_du * dy_dbeta),
            );
            let woff = c.saturating_mul(eff_in);
            if let Some(dst) = grads.pt_in_w.get_mut(woff..woff + eff_in) {
                dst.fill(0.0);
                for m in 0..MODULAR_PT_SCALES {
                    let scale = sanitize_f32(gy * total_get_copy(&pm, m, 0.0));
                    let moff = m.saturating_mul(eff_in);
                    if let Some(xf) = sens.s_pt_x_filt.get(moff..moff + eff_in) {
                        for (d, &x) in dst.iter_mut().zip(xf.iter()) {
                            *d = sanitize_f32(*d + scale * x);
                        }
                    }
                }
            }
        }
    }
}

/// Exact backward pass from `grad_feat` (already filled with `dJ / d(feat_gated)`) through Band Gates,
/// optional NL J-XOR/Cross3D/2ndMoment, RMSNorm, optional P2 adapter, and RTRL sensitivity projection
/// into instant parameter gradients `g_gates`, `g_adapter_*`, and `grads` (`g_b1_*`, `g_b2_*`, `g_bf_*`, `g_fp_*`, `g_pt_*`).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn backward_backbone_soa(
    bb_cfg: &BackboneConfig,
    eff_in: usize,
    b1_re: &[f32],
    b1_im: &[f32],
    b2_x: &[f32],
    b2_y: &[f32],
    b2_z: &[f32],
    pt_beta_u: &[f32],
    pt_h: &[f32],
    adapter_b1_t: &[f32],
    adapter_b2_gx: &[f32],
    adapter_b2_gy: &[f32],
    adapter_b2_gz: &[f32],
    norm_inv: &[f32],
    bf_norm_inv: &[f32],
    fp_norm_inv: &[f32],
    pt_norm_inv: &[f32],
    gate_val: &[f32],
    gate_deriv: &[f32],
    feat_normed: &[f32],
    grad_feat: &mut [f32],
    grad_nl_raw: &mut [f32],
    grad_b1_re: &mut [f32],
    grad_b1_im: &mut [f32],
    grad_b2_x: &mut [f32],
    grad_b2_y: &mut [f32],
    grad_b2_z: &mut [f32],
    grad_bf_x0: &mut [f32],
    grad_bf_x1: &mut [f32],
    grad_bf_x2: &mut [f32],
    grad_bf_x3: &mut [f32],
    grad_fp_re: &mut [f32],
    grad_fp_im: &mut [f32],
    grad_pt_y: &mut [f32],
    g_gates: &mut [f32],
    g_adapter_b1_t: &mut [f32],
    g_adapter_b2_gx: &mut [f32],
    g_adapter_b2_gy: &mut [f32],
    g_adapter_b2_gz: &mut [f32],
    sens: &RtrlSensViewMut<'_>,
    grads: &mut BackboneGradViewMut<'_>,
) {
    backward_features_only_soa(
        bb_cfg, eff_in, norm_inv, bf_norm_inv, fp_norm_inv, pt_norm_inv, gate_val, gate_deriv, feat_normed,
        grad_feat, grad_nl_raw, grad_b1_re, grad_b1_im, grad_b2_x, grad_b2_y, grad_b2_z,
        grad_bf_x0, grad_bf_x1, grad_bf_x2, grad_bf_x3, grad_fp_re, grad_fp_im, grad_pt_y, g_gates, false,
    );
    backward_adapter_and_rtrl_soa(
        bb_cfg, eff_in, b1_re, b1_im, b2_x, b2_y, b2_z, pt_beta_u, pt_h,
        adapter_b1_t, adapter_b2_gx, adapter_b2_gy, adapter_b2_gz,
        grad_b1_re, grad_b1_im, grad_b2_x, grad_b2_y, grad_b2_z,
        grad_bf_x0, grad_bf_x1, grad_bf_x2, grad_bf_x3, grad_fp_re, grad_fp_im, grad_pt_y,
        g_adapter_b1_t, g_adapter_b2_gx, g_adapter_b2_gy, g_adapter_b2_gz,
        sens, grads,
    );
}

/// Applies RMSProp updates to `BackboneParamsMut` using the SINGLE shared `BackboneGradViewMut` scratchpad (`v_*`).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn apply_backbone_rmsprop_soa(
    bb_cfg: &BackboneConfig,
    _eff_in: usize,
    params: &mut BackboneParamsMut<'_>,
    v_opt: &mut BackboneGradViewMut<'_>,
    src_grads: &BackboneGradViewMut<'_>,
    grad_scale: f32,
    lr_eff: f32,
) {
    let wd = bb_cfg.weight_decay;
    let exact = bb_cfg.exact_inv_sqrt;
    let u_lim = bb_cfg.unitary_limit;
    let sel_on = bb_cfg.has_sel();
    let fb_on = bb_cfg.has_fb();
    let diode_on = bb_cfg.has_diode();

    // Contiguous SoA scans for dense weight matrices (zero per-element bounds checks!)
    for ((p, v), &g) in params.b1_in_w.iter_mut().zip(v_opt.b1_in_w.iter_mut()).zip(src_grads.b1_in_w.iter()) {
        rmsprop_step(p, v, g * grad_scale, lr_eff, wd, 4.0, exact);
    }
    if sel_on {
        for ((p, v), &g) in params.b1_sel_w.iter_mut().zip(v_opt.b1_sel_w.iter_mut()).zip(src_grads.b1_sel_w.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff * 0.85, wd * 2.0, 3.0, exact);
        }
    }
    for ((p, v), &g) in params.b2_in_w.iter_mut().zip(v_opt.b2_in_w.iter_mut()).zip(src_grads.b2_in_w.iter()) {
        rmsprop_step(p, v, g * grad_scale, lr_eff, wd, 4.0, exact);
    }
    if sel_on {
        for ((p, v), &g) in params.b2_sel_w.iter_mut().zip(v_opt.b2_sel_w.iter_mut()).zip(src_grads.b2_sel_w.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff * 0.85, wd * 2.0, 3.0, exact);
        }
    }

    for k in 0..bb_cfg.n_b1_2d {
        if !u_lim {
            let g = total_get_copy(src_grads.b1_alpha, k, 0.0);
            if let (Some(p), Some(v)) = (params.b1_alpha.get_mut(k), v_opt.b1_alpha.get_mut(k)) {
                rmsprop_step(p, v, g * grad_scale, lr_eff * 0.65, wd * 0.5, 4.0, exact);
            }
        }
        let gw = total_get_copy(src_grads.b1_omega, k, 0.0);
        if let (Some(p), Some(v)) = (params.b1_omega.get_mut(k), v_opt.b1_omega.get_mut(k)) {
            rmsprop_step(p, v, gw * grad_scale, lr_eff, 0.0, 3.5, exact);
        }
        if sel_on {
            let gbe = total_get_copy(src_grads.b1_beta, k, 0.0);
            if let (Some(p), Some(v)) = (params.b1_beta.get_mut(k), v_opt.b1_beta.get_mut(k)) {
                rmsprop_step(p, v, gbe * grad_scale, lr_eff * 1.25, wd * 2.0, 3.0, exact);
            }
            let gbd = total_get_copy(src_grads.b1_bdelta, k, 0.0);
            if let (Some(p), Some(v)) = (params.b1_bdelta.get_mut(k), v_opt.b1_bdelta.get_mut(k)) {
                rmsprop_step(p, v, gbd * grad_scale, lr_eff * 0.85, wd * 2.0, 3.0, exact);
            }
            if fb_on {
                let gqr = total_get_copy(src_grads.b1_qfb_re, k, 0.0);
                let gqi = total_get_copy(src_grads.b1_qfb_im, k, 0.0);
                if let (Some(p), Some(v)) = (params.b1_qfb_re.get_mut(k), v_opt.b1_qfb_re.get_mut(k)) {
                    rmsprop_step(p, v, gqr * grad_scale, lr_eff * 0.85, wd * 2.0, 2.5, exact);
                }
                if let (Some(p), Some(v)) = (params.b1_qfb_im.get_mut(k), v_opt.b1_qfb_im.get_mut(k)) {
                    rmsprop_step(p, v, gqi * grad_scale, lr_eff * 0.85, wd * 2.0, 2.5, exact);
                }
            }
            if diode_on {
                let gvr = total_get_copy(src_grads.b1_vdr_re, k, 0.0);
                let gvi = total_get_copy(src_grads.b1_vdr_im, k, 0.0);
                if let (Some(p), Some(v)) = (params.b1_vdr_re.get_mut(k), v_opt.b1_vdr_re.get_mut(k)) {
                    rmsprop_step(p, v, gvr * grad_scale, lr_eff * 0.85, wd * 2.0, 4.0, exact);
                }
                if let (Some(p), Some(v)) = (params.b1_vdr_im.get_mut(k), v_opt.b1_vdr_im.get_mut(k)) {
                    rmsprop_step(p, v, gvi * grad_scale, lr_eff * 0.85, wd * 2.0, 4.0, exact);
                }
            }
        }
    }

    for s in 0..bb_cfg.n_b2_3d {
        if !u_lim {
            let g = total_get_copy(src_grads.b2_alpha, s, 0.0);
            if let (Some(p), Some(v)) = (params.b2_alpha.get_mut(s), v_opt.b2_alpha.get_mut(s)) {
                rmsprop_step(p, v, g * grad_scale, lr_eff * 0.65, wd * 0.5, 4.0, exact);
            }
        }
        let gw = total_get_copy(src_grads.b2_omega, s, 0.0);
        if let (Some(p), Some(v)) = (params.b2_omega.get_mut(s), v_opt.b2_omega.get_mut(s)) {
            rmsprop_step(p, v, gw * grad_scale, lr_eff, 0.0, 3.5, exact);
        }
        if sel_on {
            let gbe = total_get_copy(src_grads.b2_beta, s, 0.0);
            if let (Some(p), Some(v)) = (params.b2_beta.get_mut(s), v_opt.b2_beta.get_mut(s)) {
                rmsprop_step(p, v, gbe * grad_scale, lr_eff * 1.25, wd * 2.0, 3.0, exact);
            }
            let gbd = total_get_copy(src_grads.b2_bdelta, s, 0.0);
            if let (Some(p), Some(v)) = (params.b2_bdelta.get_mut(s), v_opt.b2_bdelta.get_mut(s)) {
                rmsprop_step(p, v, gbd * grad_scale, lr_eff * 0.85, wd * 2.0, 3.0, exact);
            }
            if fb_on {
                let gqx = total_get_copy(src_grads.b2_qfb_x, s, 0.0);
                let gqy = total_get_copy(src_grads.b2_qfb_y, s, 0.0);
                let gqz = total_get_copy(src_grads.b2_qfb_z, s, 0.0);
                if let (Some(p), Some(v)) = (params.b2_qfb_x.get_mut(s), v_opt.b2_qfb_x.get_mut(s)) {
                    rmsprop_step(p, v, gqx * grad_scale, lr_eff * 0.85, wd * 2.0, 2.5, exact);
                }
                if let (Some(p), Some(v)) = (params.b2_qfb_y.get_mut(s), v_opt.b2_qfb_y.get_mut(s)) {
                    rmsprop_step(p, v, gqy * grad_scale, lr_eff * 0.85, wd * 2.0, 2.5, exact);
                }
                if let (Some(p), Some(v)) = (params.b2_qfb_z.get_mut(s), v_opt.b2_qfb_z.get_mut(s)) {
                    rmsprop_step(p, v, gqz * grad_scale, lr_eff * 0.85, wd * 2.0, 2.5, exact);
                }
            }
            if diode_on {
                let gvx = total_get_copy(src_grads.b2_vdr_x, s, 0.0);
                let gvy = total_get_copy(src_grads.b2_vdr_y, s, 0.0);
                let gvz = total_get_copy(src_grads.b2_vdr_z, s, 0.0);
                if let (Some(p), Some(v)) = (params.b2_vdr_x.get_mut(s), v_opt.b2_vdr_x.get_mut(s)) {
                    rmsprop_step(p, v, gvx * grad_scale, lr_eff * 0.85, wd * 2.0, 4.0, exact);
                }
                if let (Some(p), Some(v)) = (params.b2_vdr_y.get_mut(s), v_opt.b2_vdr_y.get_mut(s)) {
                    rmsprop_step(p, v, gvy * grad_scale, lr_eff * 0.85, wd * 2.0, 4.0, exact);
                }
                if let (Some(p), Some(v)) = (params.b2_vdr_z.get_mut(s), v_opt.b2_vdr_z.get_mut(s)) {
                    rmsprop_step(p, v, gvz * grad_scale, lr_eff * 0.85, wd * 2.0, 4.0, exact);
                }
            }
        }
    }

    let nf = bb_cfg.active_bf_slots();
    if nf > 0 {
        for ((p, v), &g) in params.bf_in_w.iter_mut().zip(v_opt.bf_in_w.iter_mut()).zip(src_grads.bf_in_w.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff, wd, 4.0, exact);
        }
        for ((p, v), &g) in params.bf_th.iter_mut().zip(v_opt.bf_th.iter_mut()).zip(src_grads.bf_th.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff, 0.0, 6.0, exact);
        }
        for s in 0..nf {
            if !u_lim {
                let g = total_get_copy(src_grads.bf_alpha, s, 0.0);
                if let (Some(p), Some(v)) = (params.bf_alpha.get_mut(s), v_opt.bf_alpha.get_mut(s)) {
                    rmsprop_step(p, v, g * grad_scale, lr_eff * 0.65, wd * 0.5, 4.0, exact);
                }
            }
            if !bb_cfg.freeze_frac_gates {
                let gu2 = total_get_copy(src_grads.bf_u2, s, 0.0) * grad_scale - 5e-4_f32;
                let gu3 = total_get_copy(src_grads.bf_u3, s, 0.0) * grad_scale - 7e-4_f32;
                if let (Some(p), Some(v)) = (params.bf_u2.get_mut(s), v_opt.bf_u2.get_mut(s)) {
                    rmsprop_step(p, v, gu2, lr_eff * 0.8, 0.0, 1.0, exact);
                    // Exact `[0.0, 1.0]` range (`H2` fix): rational gate `2u/(1+u)` has `alpha'(0^+) = 2 > 0`
                    // (no zero-derivative saddle!), permitting true pruning down to `d_eff = 2.00`.
                    *p = p.clamp(0.0, 1.0);
                }
                if let (Some(p), Some(v)) = (params.bf_u3.get_mut(s), v_opt.bf_u3.get_mut(s)) {
                    rmsprop_step(p, v, gu3, lr_eff * 0.8, 0.0, 1.0, exact);
                    *p = p.clamp(0.0, 1.0);
                }
            }
        }
    }

    // M3-A optional Fractional Cayley Powers RMSProp update
    let nfp = bb_cfg.active_fp_triads();
    if nfp > 0 {
        for ((p, v), &g) in params.fp_in_w.iter_mut().zip(v_opt.fp_in_w.iter_mut()).zip(src_grads.fp_in_w.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff, wd, 4.0, exact);
        }
        for g in 0..nfp {
            if !u_lim {
                let ga = total_get_copy(src_grads.fp_alpha, g, 0.0);
                if let (Some(p), Some(v)) = (params.fp_alpha.get_mut(g), v_opt.fp_alpha.get_mut(g)) {
                    rmsprop_step(p, v, ga * grad_scale, lr_eff * 0.65, wd * 0.5, 4.0, exact);
                }
            }
            let gw = total_get_copy(src_grads.fp_omega, g, 0.0);
            if let (Some(p), Some(v)) = (params.fp_omega.get_mut(g), v_opt.fp_omega.get_mut(g)) {
                rmsprop_step(p, v, gw * grad_scale, lr_eff, 0.0, 3.5, exact);
            }
        }
    }

    // M3-B optional Power-Law Memory Tails RMSProp update
    let npt = bb_cfg.active_pt_channels();
    if npt > 0 {
        for ((p, v), &g) in params.pt_in_w.iter_mut().zip(v_opt.pt_in_w.iter_mut()).zip(src_grads.pt_in_w.iter()) {
            rmsprop_step(p, v, g * grad_scale, lr_eff * 1.2, wd, 4.0, exact);
        }
        if !bb_cfg.freeze_powerlaw_beta {
            for c in 0..npt {
                let gb = total_get_copy(src_grads.pt_beta_u, c, 0.0);
                if let (Some(p), Some(v)) = (params.pt_beta_u.get_mut(c), v_opt.pt_beta_u.get_mut(c)) {
                    rmsprop_step(p, v, gb * grad_scale, lr_eff * 6.0, 0.0, 6.0, exact);
                }
            }
        }
    }

    // M2.1-A optional ThoughtLoop K=2 RMSProp update
    if bb_cfg.active_thought_rank() > 0 {
        let tl_lr = sanitize_f32(lr_eff * 1.25);
        for ((p, v), &g) in params.tl_w_down.iter_mut().zip(v_opt.tl_w_down.iter_mut()).zip(src_grads.tl_w_down.iter()) {
            rmsprop_step(p, v, g * grad_scale, tl_lr, wd * 2.0, 4.0, exact);
        }
        for ((p, v), &g) in params.tl_u_b1.iter_mut().zip(v_opt.tl_u_b1.iter_mut()).zip(src_grads.tl_u_b1.iter()) {
            rmsprop_step(p, v, g * grad_scale, tl_lr, wd * 2.0, 3.0, exact);
        }
        for ((p, v), &g) in params.tl_u_b2x.iter_mut().zip(v_opt.tl_u_b2x.iter_mut()).zip(src_grads.tl_u_b2x.iter()) {
            rmsprop_step(p, v, g * grad_scale, tl_lr, wd * 2.0, 3.0, exact);
        }
        for ((p, v), &g) in params.tl_u_b2y.iter_mut().zip(v_opt.tl_u_b2y.iter_mut()).zip(src_grads.tl_u_b2y.iter()) {
            rmsprop_step(p, v, g * grad_scale, tl_lr, wd * 2.0, 3.0, exact);
        }
        for ((p, v), &g) in params.tl_u_b2z.iter_mut().zip(v_opt.tl_u_b2z.iter_mut()).zip(src_grads.tl_u_b2z.iter()) {
            rmsprop_step(p, v, g * grad_scale, tl_lr, wd * 2.0, 3.0, exact);
        }
    }
}
