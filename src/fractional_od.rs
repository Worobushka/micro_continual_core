// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Continuous Fractional-Dimension Orthogonal RTRL (`FractionalOdCore`, `v0.6.0` Phase M2):
//! - Smooth, bidirectional effective dimension `d_eff = 2 + sum_{k=2}^{D_max-1} alpha_tilde_k in [2, 6]`
//!   via saddle-free rational axis gates `alpha_k(u_k) = clamp(2*max(0,u_k)/(1+max(0,u_k)), 0, 1)`
//!   (`alpha'(0^+) = 2 > 0`, exact 0 at `u_k <= 0`, exact 1 at `u_k >= 1`; Lean 4 `step139`);
//! - Anti-gauge-cheat bounded generators `t_{p,q} = alpha_tilde_q * theta / sqrt(1 + (theta / Theta_max)^2)`
//!   so `|t_{p,q}| <= alpha_tilde_q * Theta_max` (0% `.sqrt()`, 0% transcendentals, `#[axiom_zero]`);
//! - Independent rational spectral rank (Participation Ratio) `r_PR(C) = (tr C)^2 / tr(C^2)`
//!   on the 6x6 spatial orbit covariance matrix (0% SVD, rotation-invariant);
//! - Strictly separated ablation flags:
//!   1. `enable_cascade_gates`: monotonic axis cascade `alpha_tilde_k = prod_{j<=k} alpha_j`;
//!   2. `enable_cycle_consistency`: exact within-episode holonomy subword-BPTT over a contiguous
//!      32-step circular ring buffer (`y_t == y_tau => Q(g_{tau+1}..g_t) = I`), strictly valid ONLY
//!      under the faithful finite-group homomorphism assumption (disable for noisy/non-injective tasks!);
//!   3. `enable_proto_regen`: optional high-margin read-only prototype regeneration (strictly OFF by default);
//!   4. `enable_quat_retraction`: gauge-proof, discontinuity-free, pole-free factorized `SO(3)` retraction
//!      `q_eff = q_tilt(a2 * sat(v_xy)) * q_z(w_z, z_z)` (`|tau| < a2 * FRAC_TILT_MAX`, exact `180°` at finite
//!      `||v|| = 5/3` when `a2 = 1`, zero bypass at small `a2`; Lean 4 `step142`);
//!   5. `enable_plasticity_revival`: zero-oracle bounded Local Plasticity Revival against Geometric Subspace
//!      Lock-In (single soft relaxation per novel-class transition burst + error-spike recovery, local timers,
//!      unseen-channel parity protection, and hyperplane-saddle escape).
//! - Implements `FaultInjectable`, `XRayTelemetry`, `Q1.14` export, and 0 heap allocations on hot paths.

#[cfg(feature = "std")]
use axiom_zero::{sanitize_bounded_f32, total_rem_usize};
use axiom_zero::{
    axiom_zero, sanitize_f32, total_div_f32, total_div_unit_shifted_f32, total_get_copy, total_set,
};

#[cfg(feature = "std")]
use crate::algebra::{fill_p4_logprob_grads, scrub_slice_seu};
#[cfg(feature = "std")]
use crate::math::{rational_probs_p4_into, splitmix64};
use crate::math::{inv_sqrt_newton_2step_f32, inv_sqrt_newton_f32};

pub const FRAC_D_MAX: usize = 6;
pub const FRAC_STATE_DIM: usize = 7; // 6 spatial axes + 1 fixed parity axis
pub const FRAC_PARITY_AXIS: usize = 6;
pub const FRAC_MAX_COLS: usize = 5; // 4 spatial probe columns + 1 parity column
pub const FRAC_PARITY_COL: usize = 4;
pub const FRAC_MAX_PLANES: usize = 15; // 6 * 5 / 2
pub const FRAC_NUM_GATES: usize = 4; // axes k = 2, 3, 4, 5 (1-indexed: 3, 4, 5, 6)
pub const FRAC_MAX_FRAMES: usize = 8;
pub const FRAC_PARAMS_PER_CH: usize = FRAC_MAX_PLANES + FRAC_D_MAX + 1; // 15 + 6 + 1 = 22
pub const FRAC_COL_LOGIT_SCALE: f32 = 0.25;
pub const FRAC_THETA_MAX: f32 = 4.0;
/// Maximum saturated out-of-plane tilt radius (`1.25`, so exact `180°` tilt `||tau|| = 1` is reached
/// at finite `||v|| = 5/3` when `a2 = 1`, while `||tau|| < 1.25 * a2` strictly blocks any gauge bypass!).
pub const FRAC_TILT_MAX: f32 = 1.25;
pub const FRAC_TILT_INV_MAX_SQ: f32 = 0.64; // 1.0 / (1.25 * 1.25)
pub const FRAC_EP_HIST: usize = 32;

/// Canonical Givens plane index `(p, q)` (`0 <= p < q < 6`), ordered by upper axis `q = 1..6`.
#[inline(always)]
pub const fn frac_plane_pair_at(k: usize) -> (usize, usize) {
    match k {
        0 => (0, 1),   // d >= 2
        1 => (0, 2),   // d >= 3
        2 => (1, 2),
        3 => (0, 3),   // d >= 4
        4 => (1, 3),
        5 => (2, 3),
        6 => (0, 4),   // d >= 5
        7 => (1, 4),
        8 => (2, 4),
        9 => (3, 4),
        10 => (0, 5),  // d = 6
        11 => (1, 5),
        12 => (2, 5),
        13 => (3, 5),
        _ => (4, 5),
    }
}

/// Configuration with strictly separated ablation flags for every M2 primitive.
#[derive(Clone, Copy, Debug)]
pub struct FractionalOdConfig {
    pub max_dim: usize,
    /// Initial raw gate parameter `u_k` for axes `k = 2..max_dim` (`0.12` Bottom-up, `1.0` Top-down).
    pub init_u: f32,
    /// Monotonic cascade `alpha_tilde_k = prod_{j<=k} alpha_j` (prevents rank smearing).
    pub enable_cascade_gates: bool,
    /// Base L1 sparsity penalty on `u_k`, scaled by `(1 + 0.35 * j)` for `j in {0, 1, 2, 3}`.
    pub lambda_dim: f32,
    /// Learning rate multiplier for continuous axis gates `u_k` relative to `lr_rot`.
    pub lr_gate_mult: f32,
    /// Freeze axis gates `u_k` at `init_u` (for fixed-dimension or FD ablations).
    pub freeze_gates: bool,
    /// Within-episode exact holonomy subword-BPTT (`<= 32`-step ring buffer) under faithful finite-group
    /// homomorphism (`y_t == y_tau => Q(g_{tau+1}..g_t) = I`). Disable on non-injective/noisy/semigroup tasks.
    pub enable_cycle_consistency: bool,
    /// Weight of within-episode exact holonomy loop closure `tr(I - Q(word))`.
    pub lambda_cyc: f32,
    /// Weight of cross-episode orbit closure `||u_t - p_{target}||^2` (active across all dims incl. `d=2`).
    pub lambda_orb: f32,
    /// Optional high-margin read-only prototype regeneration during discrete-group eval (default `false`).
    pub enable_proto_regen: bool,
    /// Soft pull factor for `enable_proto_regen` when `top1_sim > 0.90 && margin > 0.15`.
    pub proto_regen_gamma: f32,
    /// Pole-free rational multiplicative `S^3` quaternion Cayley retraction for the `SO(3)` core (`step142`).
    pub enable_quat_retraction: bool,
    /// Zero-oracle Local Plasticity Revival against Geometric Subspace Lock-In on continual curricula.
    pub enable_plasticity_revival: bool,
    pub proto_scale: f32,
    pub lambda_par: f32,
    pub comm_w: f32,
    pub solo_w: f32,
    pub proto_rep_mu: f32,
    pub proto_rep_lr: f32,
}

impl Default for FractionalOdConfig {
    fn default() -> Self {
        Self::bottom_up()
    }
}

impl FractionalOdConfig {
    /// Default M2-A Bottom-up configuration (`d_eff^(0) ≈ 2.25`, zero-oracle cycle-consistency ON,
    /// `proto_regen` OFF, `quat_retraction` OFF — toggleable via single flags for LOO ablation).
    pub const fn bottom_up() -> Self {
        Self {
            max_dim: FRAC_D_MAX,
            init_u: 0.12,
            enable_cascade_gates: true,
            lambda_dim: 0.014,
            lr_gate_mult: 1.0,
            freeze_gates: false,
            enable_cycle_consistency: true,
            lambda_cyc: 1.20,
            lambda_orb: 1.10,
            enable_proto_regen: false,
            proto_regen_gamma: 0.08,
            enable_quat_retraction: false,
            enable_plasticity_revival: false,
            proto_scale: 12.0,
            lambda_par: 0.80,
            comm_w: 0.12,
            solo_w: 0.50,
            proto_rep_mu: 0.55,
            proto_rep_lr: 0.10,
        }
    }

    /// Top-down ("child model") A/B configuration: starts at full `max_dim` (`u_k = 1.0`) and prunes downward.
    pub const fn top_down() -> Self {
        let mut c = Self::bottom_up();
        c.init_u = 1.0;
        c
    }
}

// ============================================================================
// Pure Rational Math Helpers (0% `.sqrt()`, 0% Transcendentals, `#[axiom_zero]`)
// ============================================================================

/// Saddle-free rational axis gate `alpha(u) = clamp(2*max(0,u)/(1+max(0,u)), 0, 1)` (`step139`).
/// Returns `(alpha, d_alpha_du)` where `d_alpha_du = 2/(1 + clamp(u,0,1))^2` (exact on `(0,1)`,
/// right-derivative `2.0` at `u = 0`, left-derivative `0.5` at `u = 1` for reversible growth/pruning).
#[axiom_zero]
#[inline(always)]
pub fn frac_axis_gate_and_deriv(u: f32) -> (f32, f32) {
    let r = sanitize_f32(u).clamp(0.0, 1.0);
    let inv = total_div_unit_shifted_f32(1.0, r);
    let alpha = sanitize_f32(2.0 * r * inv).clamp(0.0, 1.0);
    let d_alpha = sanitize_f32(2.0 * inv * inv);
    (alpha, d_alpha)
}

/// Anti-gauge-cheat bounded generator `psi(theta) = theta / sqrt(1 + (theta / Theta_max)^2)` (`step139`).
/// Strictly bounded in `(-Theta_max, +Theta_max)` with unit slope at origin `psi'(0) = 1.0`
/// and exact derivative `psi'(theta) = (1 + (theta / Theta_max)^2)^(-3/2)` (0% `.sqrt()`).
#[axiom_zero]
#[inline(always)]
pub fn frac_sat_theta_and_deriv(theta: f32) -> (f32, f32) {
    let th = sanitize_f32(theta).clamp(-64.0, 64.0);
    let inv_tm = 0.25_f32; // 1.0 / FRAC_THETA_MAX (FRAC_THETA_MAX = 4.0)
    let scaled = th * inv_tm;
    let inv = inv_sqrt_newton_2step_f32(sanitize_f32(1.0 + scaled * scaled));
    let val = sanitize_f32(th * inv);
    let deriv = sanitize_f32(inv * inv * inv);
    (val, deriv)
}

/// Computes effective axis weights `a = [1, 1, alpha_tilde_2, alpha_tilde_3, alpha_tilde_4, alpha_tilde_5]`,
/// raw gate values `raw_a`, and gate derivatives `d_raw_a`.
#[axiom_zero]
#[inline]
pub fn eval_axis_gates(
    u: &[f32; FRAC_NUM_GATES],
    max_dim: usize,
    cascade: bool,
) -> ([f32; FRAC_D_MAX], [f32; FRAC_NUM_GATES], [f32; FRAC_NUM_GATES]) {
    let md = max_dim.clamp(2, FRAC_D_MAX);
    let mut raw_a = [0.0_f32; FRAC_NUM_GATES];
    let mut d_raw = [0.0_f32; FRAC_NUM_GATES];
    let mut eff = [0.0_f32; FRAC_D_MAX];
    let _ = total_set(&mut eff, 0, 1.0);
    let _ = total_set(&mut eff, 1, 1.0);
    let mut prod = 1.0_f32;
    for j in 0..FRAC_NUM_GATES {
        let ax = j + 2;
        if ax < md {
            let (a, da) = frac_axis_gate_and_deriv(total_get_copy(u, j, 0.0));
            let _ = total_set(&mut raw_a, j, a);
            let _ = total_set(&mut d_raw, j, da);
            if cascade {
                prod = sanitize_f32(prod * a);
                let _ = total_set(&mut eff, ax, prod);
            } else {
                let _ = total_set(&mut eff, ax, a);
            }
        }
    }
    (eff, raw_a, d_raw)
}

/// Exact division-free Jacobian transpose through the monotonic cascade `alpha_tilde_k = prod_{r<=k} alpha_r`.
#[axiom_zero]
#[inline]
pub fn cascade_backprop(
    raw_a: &[f32; FRAC_NUM_GATES],
    g_eff: &[f32; FRAC_NUM_GATES],
    max_dim: usize,
    cascade: bool,
) -> [f32; FRAC_NUM_GATES] {
    let md = max_dim.clamp(2, FRAC_D_MAX);
    let mut out = [0.0_f32; FRAC_NUM_GATES];
    if !cascade {
        for j in 0..FRAC_NUM_GATES {
            if j + 2 < md {
                let _ = total_set(&mut out, j, total_get_copy(g_eff, j, 0.0));
            }
        }
        return out;
    }
    for j in 0..FRAC_NUM_GATES {
        if j + 2 >= md {
            continue;
        }
        let mut s = 0.0_f32;
        for k in j..FRAC_NUM_GATES {
            if k + 2 >= md {
                break;
            }
            let mut prod = 1.0_f32;
            for r in 0..=k {
                if r != j {
                    prod = sanitize_f32(prod * total_get_copy(raw_a, r, 0.0));
                }
            }
            s = sanitize_f32(s + total_get_copy(g_eff, k, 0.0) * prod);
        }
        let _ = total_set(&mut out, j, s);
    }
    out
}

/// Rational parity rotation `R(p)^2` in `(v_h, PARITY_AXIS)`.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn parity_rot_params(p: f32) -> (f32, f32, f32) {
    let p2 = p * p;
    let d1 = total_div_unit_shifted_f32(1.0, p2);
    let c1 = (1.0 - p2) * d1;
    let s1 = (2.0 * p) * d1;
    let c_p = c1 * c1 - s1 * s1;
    let s_p = 2.0 * c1 * s1;
    (c_p, s_p, d1)
}

/// Rational Newton renormalization on `S^3` (0% `.sqrt()`, 3-step Newton to `f32` ULP precision).
#[axiom_zero]
#[inline(always)]
pub fn quat_renorm(q: [f32; 4]) -> [f32; 4] {
    let [w, x, y, z] = q;
    let n2 = sanitize_f32(w * w + x * x + y * y + z * z);
    if n2 <= 1e-18 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = inv_sqrt_newton_f32(n2);
    [
        sanitize_f32(w * inv),
        sanitize_f32(x * inv),
        sanitize_f32(y * inv),
        sanitize_f32(z * inv),
    ]
}

/// Renormalizes factorized `SO(3)` parameter `p = [w_z, z_z, v_x, v_y]`:
/// keeps `(w_z, z_z) in S^1` (`w_z^2 + z_z^2 = 1`, fallback `(1, 0)`) and bounds `(v_x, v_y)` in `[-16, 16]`.
#[axiom_zero]
#[inline(always)]
pub fn quat_factorized_renorm(p: [f32; 4]) -> [f32; 4] {
    let [wz, zz, vx, vy] = p;
    let n2 = sanitize_f32(wz * wz + zz * zz);
    let (nw, nz) = if n2 <= 1e-18 {
        (1.0_f32, 0.0_f32)
    } else {
        let inv = inv_sqrt_newton_f32(n2);
        (sanitize_f32(wz * inv), sanitize_f32(zz * inv))
    };
    [
        nw,
        nz,
        sanitize_f32(vx).clamp(-16.0, 16.0),
        sanitize_f32(vy).clamp(-16.0, 16.0),
    ]
}

/// Pole-free factorized retraction on `S^1 x R^2`:
/// `delta = [dv_x, dv_y, d_z]` updates `(v_x, v_y)` smoothly in `R^2` and applies
/// rational pole-free `S^1` Cayley multiplication to `(w_z, z_z)`.
#[axiom_zero]
#[inline(always)]
pub fn quat_factorized_retract(p: [f32; 4], delta: [f32; 3]) -> [f32; 4] {
    let [wz, zz, vx, vy] = p;
    let [dvx, dvy, dz] = delta;
    let d2 = sanitize_f32(dz * dz);
    let inv = total_div_unit_shifted_f32(1.0, d2);
    let c = sanitize_f32((1.0 - d2) * inv);
    let s = sanitize_f32(2.0 * dz * inv);
    let nw = sanitize_f32(c * wz - s * zz);
    let nz = sanitize_f32(s * wz + c * zz);
    quat_factorized_renorm([nw, nz, sanitize_f32(vx + dvx), sanitize_f32(vy + dvy)])
}

/// Gauge-proof, discontinuity-free, pole-free factorized quaternion gate (`C1` fix, Lean 4 `step142`):
/// Given factorized parameter `p = [w_z, z_z, v_x, v_y]` (`(w_z, z_z) in S^1`, `(v_x, v_y) in R^2`)
/// and fractional 3rd-axis gate `a2 in [0, 1]`:
///   1. Radial saturation: `v_tilde = v / sqrt(1 + (||v|| / FRAC_TILT_MAX)^2)` -> `||v_tilde|| < 1.25`;
///   2. Gated tilt: `tau = a2 * v_tilde` -> `||tau|| < 1.25 * a2` (strictly blocks ANY gauge bypass!);
///   3. Rational unit tilt quaternion: `q_tilt(tau) = (1 - ||tau||^2, 2*tau_x, 2*tau_y, 0) / (1 + ||tau||^2)`;
///   4. Factorized product: `q_eff = q_tilt(tau) * (w_z, 0, 0, z_z) in S^3` (exact unit norm!).
/// At `a2 = 0`: `q_eff = (w_z, 0, 0, z_z)` continuously with zero jump; at `a2 = 1` and finite `||v|| = 5/3`:
/// `||tau|| = 1`, giving an exact pole-free `180°` flip `q_eff = (0, cos phi, sin phi, 0)`.
#[axiom_zero]
#[inline(always)]
pub fn quat_gate_alpha2(p: [f32; 4], a2: f32) -> [f32; 4] {
    let [wz, zz, vx, vy] = quat_factorized_renorm(p);
    let a = sanitize_f32(a2).clamp(0.0, 1.0);
    let r2 = sanitize_f32(vx * vx + vy * vy);
    let s = inv_sqrt_newton_f32(sanitize_f32(1.0 + FRAC_TILT_INV_MAX_SQ * r2));
    let tx = sanitize_f32(a * vx * s);
    let ty = sanitize_f32(a * vy * s);
    let tau2 = sanitize_f32(tx * tx + ty * ty);
    let inv_d = total_div_unit_shifted_f32(1.0, tau2);
    let tw = sanitize_f32((1.0 - tau2) * inv_d);
    let tqx = sanitize_f32(2.0 * tx * inv_d);
    let tqy = sanitize_f32(2.0 * ty * inv_d);
    [
        sanitize_f32(tw * wz),
        sanitize_f32(tqx * wz + tqy * zz),
        sanitize_f32(tqy * wz - tqx * zz),
        sanitize_f32(tw * zz),
    ]
}

/// Computes `q_eff` together with exact analytical tangent derivatives:
/// `([dq/dv_x, dq/dv_y, dq/dd_z], dq/da2)` — completely smooth and bounded everywhere including `a2 = 0`!
#[axiom_zero]
#[inline(always)]
pub fn quat_factorized_tangents(p: [f32; 4], a2: f32) -> ([f32; 4], [[f32; 4]; 3], [f32; 4]) {
    let [wz, zz, vx, vy] = quat_factorized_renorm(p);
    let a = sanitize_f32(a2).clamp(0.0, 1.0);
    let r2 = sanitize_f32(vx * vx + vy * vy);
    let s = inv_sqrt_newton_f32(sanitize_f32(1.0 + FRAC_TILT_INV_MAX_SQ * r2));
    let s3 = sanitize_f32(s * s * s);
    let vtx = sanitize_f32(vx * s);
    let vty = sanitize_f32(vy * s);
    let tx = sanitize_f32(a * vtx);
    let ty = sanitize_f32(a * vty);
    let tau2 = sanitize_f32(tx * tx + ty * ty);
    let inv_d = total_div_unit_shifted_f32(1.0, tau2);
    let tw = sanitize_f32((1.0 - tau2) * inv_d);
    let tqx = sanitize_f32(2.0 * tx * inv_d);
    let tqy = sanitize_f32(2.0 * ty * inv_d);
    let q_eff = [
        sanitize_f32(tw * wz),
        sanitize_f32(tqx * wz + tqy * zz),
        sanitize_f32(tqy * wz - tqx * zz),
        sanitize_f32(tw * zz),
    ];

    let dq_from_dtau = |dtx: f32, dty: f32| -> [f32; 4] {
        let gam = sanitize_f32(tx * dtx + ty * dty);
        let dtw = sanitize_f32(-4.0 * inv_d * inv_d * gam);
        let dtqx = sanitize_f32(2.0 * inv_d * (dtx - gam * tqx));
        let dtqy = sanitize_f32(2.0 * inv_d * (dty - gam * tqy));
        [
            sanitize_f32(dtw * wz),
            sanitize_f32(dtqx * wz + dtqy * zz),
            sanitize_f32(dtqy * wz - dtqx * zz),
            sanitize_f32(dtw * zz),
        ]
    };

    let c_s3 = sanitize_f32(FRAC_TILT_INV_MAX_SQ * s3);
    let dvtx_dvx = sanitize_f32(s - c_s3 * vx * vx);
    let dvty_dvx = sanitize_f32(-c_s3 * vy * vx);
    let dvtx_dvy = dvty_dvx;
    let dvty_dvy = sanitize_f32(s - c_s3 * vy * vy);

    let dq_dvx = dq_from_dtau(sanitize_f32(a * dvtx_dvx), sanitize_f32(a * dvty_dvx));
    let dq_dvy = dq_from_dtau(sanitize_f32(a * dvtx_dvy), sanitize_f32(a * dvty_dvy));
    let [qew, qex, qey, qez] = q_eff;
    let dq_ddz = [
        sanitize_f32(-2.0 * qez),
        sanitize_f32(2.0 * qey),
        sanitize_f32(-2.0 * qex),
        sanitize_f32(2.0 * qew),
    ];
    let dq_da2 = dq_from_dtau(vtx, vty);
    (q_eff, [dq_dvx, dq_dvy, dq_ddz], dq_da2)
}

/// Rotates 3D vector `u` by unit quaternion `q = (w, v)`: `u' = u + w*(2 v x u) + v x (2 v x u)`.
#[axiom_zero]
#[inline(always)]
pub fn quat_rot3(q: [f32; 4], u: [f32; 3]) -> [f32; 3] {
    let [w, qx, qy, qz] = q;
    let [ux, uy, uz] = u;
    let tx = 2.0 * (qy * uz - qz * uy);
    let ty = 2.0 * (qz * ux - qx * uz);
    let tz = 2.0 * (qx * uy - qy * ux);
    [
        sanitize_f32(ux + w * tx + (qy * tz - qz * ty)),
        sanitize_f32(uy + w * ty + (qz * tx - qx * tz)),
        sanitize_f32(uz + w * tz + (qx * ty - qy * tx)),
    ]
}

/// Exact directional derivative `d(R(q) u)` along quaternion perturbation `dq`.
#[axiom_zero]
#[inline(always)]
pub fn quat_rot3_deriv(q: [f32; 4], dq: [f32; 4], u: [f32; 3]) -> [f32; 3] {
    let [w, qx, qy, qz] = q;
    let [dw, dqx, dqy, dqz] = dq;
    let [ux, uy, uz] = u;
    let tx = 2.0 * (qy * uz - qz * uy);
    let ty = 2.0 * (qz * ux - qx * uz);
    let tz = 2.0 * (qx * uy - qy * ux);
    let dtx = 2.0 * (dqy * uz - dqz * uy);
    let dty = 2.0 * (dqz * ux - dqx * uz);
    let dtz = 2.0 * (dqx * uy - dqy * ux);
    [
        sanitize_f32(dw * tx + w * dtx + (dqy * tz - dqz * ty) + (qy * dtz - qz * dty)),
        sanitize_f32(dw * ty + w * dty + (dqz * tx - dqx * tz) + (qz * dtx - qx * dtz)),
        sanitize_f32(dw * tz + w * dtz + (dqx * ty - dqy * tx) + (qx * dty - qy * dtx)),
    ]
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn dot7_plain(a: &[f32; FRAC_STATE_DIM], b: &[f32; FRAC_STATE_DIM]) -> f32 {
    let [a0, a1, a2, a3, a4, a5, ap] = *a;
    let [b0, b1, b2, b3, b4, b5, bp] = *b;
    sanitize_f32(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 + a4 * b4 + a5 * b5 + ap * bp)
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn norm7_sq(v: &[f32; FRAC_STATE_DIM]) -> f32 {
    dot7_plain(v, v)
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn normalize7_nonzero(v: &mut [f32; FRAC_STATE_DIM]) {
    let s2 = norm7_sq(v);
    if s2 <= 1e-18 {
        return;
    }
    let inv = inv_sqrt_newton_f32(s2);
    for x in v.iter_mut() {
        *x = sanitize_f32(*x * inv);
    }
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn init_basis_cols() -> [[f32; FRAC_STATE_DIM]; FRAC_MAX_COLS] {
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
}

/// Column readout weights `[1, 1, alpha_tilde_2, alpha_tilde_3, 1]`.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn col_weights(axis_w: &[f32; FRAC_D_MAX]) -> [f32; FRAC_MAX_COLS] {
    let [_, _, a2, a3, _, _] = *axis_w;
    [1.0, 1.0, a2, a3, 1.0]
}

/// Gated unit parity reflection vector `vh = (axis_w * hv) / sqrt(||axis_w * hv||^2 + eps)`.
/// Returns `(vh, inv_w_norm)`. When `axis_w[q] == 0`, `vh[q] == 0` identically!
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn gated_parity_vec(
    hv: &[f32; FRAC_D_MAX],
    axis_w: &[f32; FRAC_D_MAX],
) -> ([f32; FRAC_D_MAX], f32) {
    let mut w = [0.0_f32; FRAC_D_MAX];
    let mut s2 = 1e-8_f32;
    for i in 0..FRAC_D_MAX {
        let wi = sanitize_f32(total_get_copy(axis_w, i, 0.0) * total_get_copy(hv, i, 0.0));
        let _ = total_set(&mut w, i, wi);
        s2 = sanitize_f32(s2 + wi * wi);
    }
    let inv = inv_sqrt_newton_f32(s2);
    let mut vh = [0.0_f32; FRAC_D_MAX];
    for i in 0..FRAC_D_MAX {
        let _ = total_set(&mut vh, i, sanitize_f32(total_get_copy(&w, i, 0.0) * inv));
    }
    (vh, inv)
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn apply_unitary_parity(
    y: &[f32; FRAC_STATE_DIM],
    vh: &[f32; FRAC_D_MAX],
    c_p: f32,
    s_p: f32,
) -> [f32; FRAC_STATE_DIM] {
    let [y0, y1, y2, y3, y4, y5, yp] = *y;
    let [v0, v1, v2, v3, v4, v5] = *vh;
    let y_v = v0 * y0 + v1 * y1 + v2 * y2 + v3 * y3 + v4 * y4 + v5 * y5;
    let z_v = c_p * y_v - s_p * yp;
    let z_p = s_p * y_v + c_p * yp;
    let diff = z_v - y_v;
    [
        sanitize_f32(y0 + diff * v0),
        sanitize_f32(y1 + diff * v1),
        sanitize_f32(y2 + diff * v2),
        sanitize_f32(y3 + diff * v3),
        sanitize_f32(y4 + diff * v4),
        sanitize_f32(y5 + diff * v5),
        sanitize_f32(z_p),
    ]
}

/// Exact rational spectral rank (Participation Ratio) `r_PR(C) = (tr C)^2 / tr(C^2)` of a 6x6 covariance matrix.
/// 0% `.sqrt()`, 0% SVD, 100% rotation-invariant!
#[axiom_zero]
pub fn spectral_participation_ratio_6x6(cov: &[[f32; FRAC_D_MAX]; FRAC_D_MAX]) -> f32 {
    let mut tr = 0.0_f32;
    let mut tr2 = 0.0_f32;
    for i in 0..FRAC_D_MAX {
        if let Some(row) = cov.get(i) {
            tr = sanitize_f32(tr + total_get_copy(row, i, 0.0).max(0.0));
            for j in 0..FRAC_D_MAX {
                let c = total_get_copy(row, j, 0.0);
                tr2 = sanitize_f32(tr2 + c * c);
            }
        }
    }
    if tr2 <= 1e-18 || tr <= 1e-12 {
        return 1.0;
    }
    total_div_f32(tr * tr, tr2, 1.0).clamp(1.0, FRAC_D_MAX as f32)
}

// ============================================================================
// Precomputed Step Operator `Q_{g,m} in SO(7)` (`step133` + `step139` + `step142`)
// ============================================================================

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct FracStepOp {
    use_quat: bool,
    q_eff: [f32; 4],
    q_dq: [[f32; 4]; 3],
    q_dq_da2: [f32; 4],
    start_plane: usize, // 0 when Givens-only, 3 when factorized quat handles (0,1,2)
    end_plane: usize,   // planes_for_dim(active_d): skips closed higher planes!
    active_d: usize,
    cs: [f32; FRAC_MAX_PLANES],
    ss: [f32; FRAC_MAX_PLANES],
    dcs: [f32; FRAC_MAX_PLANES],
    dss: [f32; FRAC_MAX_PLANES],
    psi_vals: [f32; FRAC_MAX_PLANES],
    psi_derivs: [f32; FRAC_MAX_PLANES],
    q_mat: [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
}

#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn active_dim_from_weights(axis_w: &[f32; FRAC_D_MAX]) -> usize {
    let mut d = 2usize;
    for ax in 2..FRAC_D_MAX {
        if total_get_copy(axis_w, ax, 0.0) > 1e-6 {
            d = ax + 1;
        }
    }
    d
}

#[cfg(feature = "std")]
#[axiom_zero]
impl FracStepOp {
    #[inline]
    fn build(
        planes: &[f32; FRAC_MAX_PLANES],
        quat: [f32; 4],
        axis_w: &[f32; FRAC_D_MAX],
        use_quat: bool,
        need_derivs: bool,
    ) -> Self {
        let active_d = active_dim_from_weights(axis_w);
        let end_plane = (active_d * (active_d - 1)) >> 1;
        let start_plane = if use_quat { 3 } else { 0 };
        let [_, _, a2, _, _, _] = *axis_w;
        let (q_eff, q_dq, q_dq_da2) = if use_quat {
            if need_derivs {
                quat_factorized_tangents(quat, a2)
            } else {
                (quat_gate_alpha2(quat, a2), [[0.0; 4]; 3], [0.0; 4])
            }
        } else {
            ([1.0, 0.0, 0.0, 0.0], [[0.0; 4]; 3], [0.0; 4])
        };
        let mut cs = [1.0_f32; FRAC_MAX_PLANES];
        let mut ss = [0.0_f32; FRAC_MAX_PLANES];
        let mut dcs = [0.0_f32; FRAC_MAX_PLANES];
        let mut dss = [2.0_f32; FRAC_MAX_PLANES];
        let mut psi_vals = [0.0_f32; FRAC_MAX_PLANES];
        let mut psi_derivs = [1.0_f32; FRAC_MAX_PLANES];

        // Compute psi for active planes plus 1 frontier shell (for reversible opening from u=0)
        let frontier_d = (active_d + 1).min(FRAC_D_MAX);
        let frontier_plane = (frontier_d * (frontier_d - 1)) >> 1;
        let max_k = if need_derivs { frontier_plane } else { end_plane };
        for k in start_plane..max_k {
            let (_p, q_ax) = frac_plane_pair_at(k);
            let a_q = total_get_copy(axis_w, q_ax, 0.0);
            let (psi, dpsi) = frac_sat_theta_and_deriv(total_get_copy(planes, k, 0.0));
            let _ = total_set(&mut psi_vals, k, psi);
            let _ = total_set(&mut psi_derivs, k, dpsi);
            if k < end_plane && a_q > 1e-6 {
                let t = sanitize_f32(a_q * psi);
                let t2 = t * t;
                let den = total_div_unit_shifted_f32(1.0, t2);
                let _ = total_set(&mut cs, k, sanitize_f32((1.0 - t2) * den));
                let _ = total_set(&mut ss, k, sanitize_f32((2.0 * t) * den));
                if need_derivs {
                    let den2 = den * den;
                    let _ = total_set(&mut dcs, k, sanitize_f32(-4.0 * t * den2));
                    let _ = total_set(&mut dss, k, sanitize_f32(2.0 * (1.0 - t2) * den2));
                }
            }
        }

        Self {
            use_quat,
            q_eff,
            q_dq,
            q_dq_da2,
            start_plane,
            end_plane,
            active_d,
            cs,
            ss,
            dcs,
            dss,
            psi_vals,
            psi_derivs,
            q_mat: [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
        }
    }

    #[inline(always)]
    fn apply_givens_from(&self, x: &[f32; FRAC_STATE_DIM], from_k: usize) -> [f32; FRAC_STATE_DIM] {
        let mut cur = *x;
        let stop = self.end_plane;
        for k in from_k..stop {
            let (p, q) = frac_plane_pair_at(k);
            let c = total_get_copy(&self.cs, k, 1.0);
            let s = total_get_copy(&self.ss, k, 0.0);
            let xp = total_get_copy(&cur, p, 0.0);
            let xq = total_get_copy(&cur, q, 0.0);
            let _ = total_set(&mut cur, p, sanitize_f32(c * xp - s * xq));
            let _ = total_set(&mut cur, q, sanitize_f32(s * xp + c * xq));
        }
        cur
    }

    #[inline(always)]
    fn apply_spatial(&self, x: &[f32; FRAC_STATE_DIM]) -> [f32; FRAC_STATE_DIM] {
        let mut cur = *x;
        if self.use_quat {
            let [c0, c1, c2, c3, c4, c5, cp] = cur;
            let [r0, r1, r2] = quat_rot3(self.q_eff, [c0, c1, c2]);
            cur = [r0, r1, r2, c3, c4, c5, cp];
        }
        self.apply_givens_from(&cur, self.start_plane)
    }

    #[inline]
    fn build_q_mat(&mut self, vh: &[f32; FRAC_D_MAX], c_p: f32, s_p: f32) {
        let mut q_mat = [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM];
        for j in 0..FRAC_STATE_DIM {
            let mut basis = [0.0_f32; FRAC_STATE_DIM];
            let _ = total_set(&mut basis, j, 1.0);
            let y = self.apply_spatial(&basis);
            let z = apply_unitary_parity(&y, vh, c_p, s_p);
            for row in 0..FRAC_STATE_DIM {
                if let Some(rm) = q_mat.get_mut(row) {
                    let _ = total_set(rm, j, total_get_copy(&z, row, 0.0));
                }
            }
        }
        self.q_mat = q_mat;
    }

    #[inline(always)]
    fn apply_q(&self, x: &[f32; FRAC_STATE_DIM]) -> [f32; FRAC_STATE_DIM] {
        let [x0, x1, x2, x3, x4, x5, xp] = *x;
        let [r0, r1, r2, r3, r4, r5, rp] = self.q_mat;
        let dot = |r: [f32; FRAC_STATE_DIM]| -> f32 {
            let [a0, a1, a2, a3, a4, a5, ap] = r;
            sanitize_f32(a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3 + a4 * x4 + a5 * x5 + ap * xp)
        };
        [dot(r0), dot(r1), dot(r2), dot(r3), dot(r4), dot(r5), dot(rp)]
    }
}

/// 7x7 identity matrix.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline(always)]
fn mat7_eye() -> [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM] {
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
}

/// 7x7 matrix multiplication `A * B`.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn mat7_mul(
    a: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
    b: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
) -> [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM] {
    let mut out = [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM];
    for i in 0..FRAC_STATE_DIM {
        let ra = total_get_copy(a, i, [0.0; FRAC_STATE_DIM]);
        let mut ro = [0.0_f32; FRAC_STATE_DIM];
        for k in 0..FRAC_STATE_DIM {
            let aik = total_get_copy(&ra, k, 0.0);
            if aik == 0.0 {
                continue;
            }
            let rb = total_get_copy(b, k, [0.0; FRAC_STATE_DIM]);
            for j in 0..FRAC_STATE_DIM {
                let prev = total_get_copy(&ro, j, 0.0);
                let _ = total_set(&mut ro, j, sanitize_f32(prev + aik * total_get_copy(&rb, j, 0.0)));
            }
        }
        let _ = total_set(&mut out, i, ro);
    }
    out
}

/// 7x7 orthogonal conjugation `Q * M * Q^T`.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn mat7_conj(
    q: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
    m: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
) -> [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM] {
    let qm = mat7_mul(q, m);
    let mut out = [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM];
    for i in 0..FRAC_STATE_DIM {
        let r_qm = total_get_copy(&qm, i, [0.0; FRAC_STATE_DIM]);
        let mut ro = [0.0_f32; FRAC_STATE_DIM];
        for j in 0..FRAC_STATE_DIM {
            let r_q = total_get_copy(q, j, [0.0; FRAC_STATE_DIM]);
            let _ = total_set(&mut ro, j, dot7_plain(&r_qm, &r_q));
        }
        let _ = total_set(&mut out, i, ro);
    }
    out
}

/// Left-multiplies `M` by `P^T` (`apply_unitary_parity` with `-s_p` on each column).
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn mat7_left_parity_t(
    m: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
    vh: &[f32; FRAC_D_MAX],
    c_p: f32,
    s_p: f32,
) -> [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM] {
    let mut out = [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM];
    for j in 0..FRAC_STATE_DIM {
        let mut col = [0.0_f32; FRAC_STATE_DIM];
        for i in 0..FRAC_STATE_DIM {
            let ri = total_get_copy(m, i, [0.0; FRAC_STATE_DIM]);
            let _ = total_set(&mut col, i, total_get_copy(&ri, j, 0.0));
        }
        let c_out = apply_unitary_parity(&col, vh, c_p, -s_p);
        for i in 0..FRAC_STATE_DIM {
            if let Some(ro) = out.get_mut(i) {
                let _ = total_set(ro, j, total_get_copy(&c_out, i, 0.0));
            }
        }
    }
    out
}

/// Right-multiplies `M` by `P` (`apply_unitary_parity` with `-s_p` on each row).
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn mat7_right_parity(
    m: &[[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
    vh: &[f32; FRAC_D_MAX],
    c_p: f32,
    s_p: f32,
) -> [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM] {
    let mut out = [[0.0_f32; FRAC_STATE_DIM]; FRAC_STATE_DIM];
    for i in 0..FRAC_STATE_DIM {
        let ri = total_get_copy(m, i, [0.0; FRAC_STATE_DIM]);
        let _ = total_set(&mut out, i, apply_unitary_parity(&ri, vh, c_p, -s_p));
    }
    out
}

/// In-place Givens peel `X <- G^T * X * G` in plane `(p, q)` with `(c, s)`.
#[cfg(feature = "std")]
#[axiom_zero]
#[inline]
fn mat7_peel_givens_in_place(
    x: &mut [[f32; FRAC_STATE_DIM]; FRAC_STATE_DIM],
    p: usize,
    q: usize,
    c: f32,
    s: f32,
) {
    // Left multiply by G^T on rows (p, q)
    let rp = total_get_copy(x, p, [0.0; FRAC_STATE_DIM]);
    let rq = total_get_copy(x, q, [0.0; FRAC_STATE_DIM]);
    let mut np = [0.0_f32; FRAC_STATE_DIM];
    let mut nq = [0.0_f32; FRAC_STATE_DIM];
    for j in 0..FRAC_STATE_DIM {
        let vp = total_get_copy(&rp, j, 0.0);
        let vq = total_get_copy(&rq, j, 0.0);
        let _ = total_set(&mut np, j, sanitize_f32(c * vp + s * vq));
        let _ = total_set(&mut nq, j, sanitize_f32(-s * vp + c * vq));
    }
    let _ = total_set(x, p, np);
    let _ = total_set(x, q, nq);

    // Right multiply by G on cols (p, q)
    for i in 0..FRAC_STATE_DIM {
        let mut ri = total_get_copy(x, i, [0.0; FRAC_STATE_DIM]);
        let vp = total_get_copy(&ri, p, 0.0);
        let vq = total_get_copy(&ri, q, 0.0);
        let _ = total_set(&mut ri, p, sanitize_f32(c * vp + s * vq));
        let _ = total_set(&mut ri, q, sanitize_f32(-s * vp + c * vq));
        let _ = total_set(x, i, ri);
    }
}

// ============================================================================
// Main Fractional-Dimension Orthogonal RTRL Core (`FractionalOdCore`)
// ============================================================================

#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct FractionalOdCore {
    pub cfg: FractionalOdConfig,
    pub frames: usize,
    pub num_inputs: usize,
    pub num_classes: usize,

    // Multi-column orthonormal frame state: [frame][col] in S^6
    pub state: Vec<[[f32; FRAC_STATE_DIM]; FRAC_MAX_COLS]>,
    pub prev_state: Vec<[[f32; FRAC_STATE_DIM]; FRAC_MAX_COLS]>,

    // Per-frame continuous axis gates `u_k` (`k = 2..6`): [frame][4]
    pub gate_u: Vec<[f32; FRAC_NUM_GATES]>,
    pub m_gate_u: Vec<[f32; FRAC_NUM_GATES]>,
    pub rms_gate_u: Vec<[f32; FRAC_NUM_GATES]>,

    // Per-channel generator parameters: [frame * num_inputs + g]
    pub planes: Vec<[f32; FRAC_MAX_PLANES]>,
    /// Factorized `SO(3)` parameters `[w_z, z_z, v_x, v_y]` (`0 B` when `enable_quat_retraction == false`).
    pub quats: Vec<[f32; 4]>,
    pub h_vec: Vec<[f32; FRAC_D_MAX]>,
    pub betas: Vec<f32>, // parity angle p_rot (0 -> +I, 0.4142 -> watershed, 1 -> -I_v)

    // Exact online RTRL sensitivities:
    // - channel params: [((frame * FRAC_MAX_COLS + col) * num_inputs + g) * FRAC_PARAMS_PER_CH + p_idx]
    // - axis gates:     [(frame * FRAC_MAX_COLS + col) * FRAC_NUM_GATES + j]
    pub sens: Vec<[f32; FRAC_STATE_DIM]>,
    pub sens_alpha: Vec<[f32; FRAC_STATE_DIM]>,
    pub m_theta: Vec<f32>,
    pub rms_theta: Vec<f32>,

    // Hyperspherical multi-column prototypes: [(frame * num_classes + c) * FRAC_MAX_COLS + col]
    pub proto: Vec<[f32; FRAC_STATE_DIM]>,
    pub proto_visits: Vec<f32>, // [frame * num_classes]
    pub frame_acc_ema: Vec<f32>,
    // Lightweight per-frame hyperplane-saddle escape state (H1 fix, 24 bytes/frame)
    pub frame_peak_acc: Vec<f32>,
    pub saddle_cooldown: Vec<usize>,
    pub saddle_probes: Vec<usize>,

    // Zero-alloc working buffers
    pub frame_logits: Vec<f32>,
    pub frame_probs: Vec<f32>,
    pub frame_psi: Vec<f32>,
    pub lerrs: Vec<f32>,
    pub comb_logits: Vec<f32>,

    // Within-episode 32-step circular ring buffer for exact holonomy subword-BPTT (`C6` fix, 0 hot allocs!)
    pub ep_len: usize,
    pub ep_targets: [usize; FRAC_EP_HIST],
    pub ep_gens: [usize; FRAC_EP_HIST],
    /// Reusable holonomy gradient scratch buffer (`0 B` when `enable_cycle_consistency == false`).
    pub hol_grads: Vec<f32>,

    // Online spatial covariance EMA (`6x6` per frame) for independent spectral rank `r_PR(C)`
    pub cov_ema: Vec<[[f32; FRAC_D_MAX]; FRAC_D_MAX]>,

    // Optional Local Plasticity Revival state (0 heap bytes when `enable_plasticity_revival == false`)
    pub local_eps: Vec<usize>,
    pub quiet_eps: Vec<usize>,
    pub revival_window_eps: Vec<usize>,
    pub window_novel_count: Vec<usize>,
    pub peak_acc_ema: Vec<f32>,
    pub seen_class_count: Vec<usize>,
    /// Arbitrary-length seen-generator flags (`0 B` when `enable_plasticity_revival == false`; no `u64` mod-64 alias!).
    pub seen_gens: Vec<u8>,
    pub plasticity_revivals: u64,

    pub total_eps: usize,
    pub total_steps: usize,
    pub seu_faults_scrubbed: u64,
}

#[cfg(feature = "std")]
#[axiom_zero]
impl FractionalOdCore {
    pub fn new(
        frames: usize,
        num_inputs: usize,
        num_classes: usize,
        seed: u64,
        cfg: FractionalOdConfig,
    ) -> Self {
        let f = frames.clamp(1, FRAC_MAX_FRAMES);
        let ni = num_inputs.max(1);
        let nc = num_classes.max(2);
        let mut rng = splitmix64(seed ^ 0xF4AC_0D60_0001_55AA);
        let mut next_signed = |scale: f32| -> f32 {
            rng = splitmix64(rng);
            let u = ((rng >> 40) as f32) * 5.960_464_5e-8_f32;
            (2.0 * u - 1.0) * scale
        };

        let init_cols = init_basis_cols();
        let state = vec![init_cols; f];
        let prev_state = vec![init_cols; f];

        let init_u_clamped = sanitize_f32(cfg.init_u).clamp(0.0, 1.0);
        let mut gate_u = vec![[0.0_f32; FRAC_NUM_GATES]; f];
        let md = cfg.max_dim.clamp(2, FRAC_D_MAX);
        for m in 0..f {
            let mut gu = [0.0_f32; FRAC_NUM_GATES];
            for j in 0..FRAC_NUM_GATES {
                if j + 2 < md {
                    let _ = total_set(&mut gu, j, init_u_clamped);
                }
            }
            let _ = total_set(&mut gate_u, m, gu);
        }

        let mut planes = vec![[0.0_f32; FRAC_MAX_PLANES]; f * ni];
        let mut quats = if cfg.enable_quat_retraction {
            vec![[1.0_f32, 0.0, 0.0, 0.0]; f * ni]
        } else {
            Vec::new()
        };
        let mut h_vec = vec![[0.0_f32; FRAC_D_MAX]; f * ni];
        let mut betas = vec![0.41421356_f32; f * ni];

        for m in 0..f {
            for g in 0..ni {
                let ch = m * ni + g;
                let mut pl = [0.0_f32; FRAC_MAX_PLANES];
                // Base 2D plane `(0,1)` gets full spread; higher planes get small non-zero orthogonal seed
                // so `d(t_{p,q})/d(alpha_tilde_q) = psi(theta) != 0` from step 1 (anti-saddle)!
                let base_sign = if (g & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                let _ = total_set(&mut pl, 0, base_sign * 0.20 + next_signed(0.18));
                let higher_scale = if init_u_clamped > 0.5 { 0.22 } else { 0.14 };
                for k in 1..FRAC_MAX_PLANES {
                    let mut v = next_signed(higher_scale);
                    if v.abs() < 0.04 {
                        v = if ((ch + k) & 1) == 0 { 0.07 } else { -0.07 };
                    }
                    let _ = total_set(&mut pl, k, v);
                }
                let _ = total_set(&mut planes, ch, pl);

                // Factorized SO(3) seed `[w_z, z_z, v_x, v_y]` (`(w_z, z_z) in S^1`, small non-zero `(v_x, v_y)`)
                let mut vx = next_signed(if init_u_clamped > 0.5 { 0.25 } else { 0.16 });
                let mut vy = next_signed(if init_u_clamped > 0.5 { 0.25 } else { 0.16 });
                let dz0 = base_sign * 0.22 + next_signed(0.18);
                if vx.abs() < 0.06 {
                    vx = if (ch & 1) == 0 { 0.10 } else { -0.10 };
                }
                if vy.abs() < 0.06 {
                    vy = if ((ch >> 1) & 1) == 0 { -0.10 } else { 0.10 };
                }
                if cfg.enable_quat_retraction {
                    let p0 = quat_factorized_retract([1.0, 0.0, vx, vy], [0.0, 0.0, dz0]);
                    let _ = total_set(&mut quats, ch, p0);
                }

                let mut hv = [0.0_f32; FRAC_D_MAX];
                let _ = total_set(&mut hv, 0, 0.8 + next_signed(0.3));
                let _ = total_set(&mut hv, 1, next_signed(0.6));
                for ax in 2..FRAC_D_MAX {
                    let _ = total_set(&mut hv, ax, next_signed(0.25));
                }
                // Normalize hv over all FRAC_D_MAX axes
                let mut n2 = 0.0_f32;
                for ax in 0..FRAC_D_MAX {
                    let x = total_get_copy(&hv, ax, 0.0);
                    n2 += x * x;
                }
                if n2 > 1e-12 {
                    let inv = inv_sqrt_newton_2step_f32(n2);
                    for ax in 0..FRAC_D_MAX {
                        let x = total_get_copy(&hv, ax, 0.0);
                        let _ = total_set(&mut hv, ax, x * inv);
                    }
                } else {
                    let _ = total_set(&mut hv, 0, 1.0);
                }
                let _ = total_set(&mut h_vec, ch, hv);
                let _ = total_set(&mut betas, ch, 0.41421356 + next_signed(0.03));
            }
        }

        let sens = vec![[0.0_f32; FRAC_STATE_DIM]; f * FRAC_MAX_COLS * ni * FRAC_PARAMS_PER_CH];
        let sens_alpha = vec![[0.0_f32; FRAC_STATE_DIM]; f * FRAC_MAX_COLS * FRAC_NUM_GATES];
        let m_theta = vec![0.0_f32; f * ni * FRAC_PARAMS_PER_CH];
        let rms_theta = vec![0.04_f32; f * ni * FRAC_PARAMS_PER_CH];

        let proto = vec![[0.0_f32; FRAC_STATE_DIM]; f * nc * FRAC_MAX_COLS];
        let proto_visits = vec![0.0_f32; f * nc];
        let frame_acc_ema = vec![total_div_f32(1.0, nc as f32, 0.05); f];

        let cov_init = [
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];

        let (
            local_eps,
            quiet_eps,
            revival_window_eps,
            window_novel_count,
            peak_acc_ema,
            seen_class_count,
            seen_gens,
        ) = if cfg.enable_plasticity_revival {
            (
                vec![0usize; f],
                vec![0usize; f],
                vec![0usize; f],
                vec![0usize; f],
                vec![0.0_f32; f],
                vec![0usize; f],
                vec![0u8; ni],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let hol_grads = if cfg.enable_cycle_consistency {
            vec![0.0_f32; ni * FRAC_PARAMS_PER_CH]
        } else {
            Vec::new()
        };

        Self {
            cfg,
            frames: f,
            num_inputs: ni,
            num_classes: nc,
            state,
            prev_state,
            gate_u,
            m_gate_u: vec![[0.0_f32; FRAC_NUM_GATES]; f],
            rms_gate_u: vec![[0.04_f32; FRAC_NUM_GATES]; f],
            planes,
            quats,
            h_vec,
            betas,
            sens,
            sens_alpha,
            m_theta,
            rms_theta,
            proto,
            proto_visits,
            frame_acc_ema,
            frame_peak_acc: vec![0.0_f32; f],
            saddle_cooldown: vec![0usize; f],
            saddle_probes: vec![0usize; f],
            frame_logits: vec![0.0_f32; nc],
            frame_probs: vec![0.0_f32; nc],
            frame_psi: vec![0.0_f32; nc],
            lerrs: vec![0.0_f32; nc],
            comb_logits: vec![0.0_f32; nc],
            ep_len: 0,
            ep_targets: [usize::MAX; FRAC_EP_HIST],
            ep_gens: [0usize; FRAC_EP_HIST],
            hol_grads,
            cov_ema: vec![cov_init; f],
            local_eps,
            quiet_eps,
            revival_window_eps,
            window_novel_count,
            peak_acc_ema,
            seen_class_count,
            seen_gens,
            plasticity_revivals: 0,
            total_eps: 0,
            total_steps: 0,
            seu_faults_scrubbed: 0,
        }
    }

    /// Exact heap + struct memory footprint in bytes (unconditionally counts EVERY allocated `Vec`, `M5` fix).
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut bytes = core::mem::size_of::<Self>();
        bytes += self.state.len() * core::mem::size_of::<[[f32; FRAC_STATE_DIM]; FRAC_MAX_COLS]>();
        bytes += self.prev_state.len() * core::mem::size_of::<[[f32; FRAC_STATE_DIM]; FRAC_MAX_COLS]>();
        bytes += (self.gate_u.len() + self.m_gate_u.len() + self.rms_gate_u.len()) * FRAC_NUM_GATES * 4;
        bytes += self.planes.len() * FRAC_MAX_PLANES * 4;
        bytes += self.quats.len() * 16;
        bytes += self.h_vec.len() * FRAC_D_MAX * 4;
        bytes += self.betas.len() * 4;
        bytes += self.sens.len() * FRAC_STATE_DIM * 4;
        bytes += self.sens_alpha.len() * FRAC_STATE_DIM * 4;
        bytes += (self.m_theta.len() + self.rms_theta.len()) * 4;
        bytes += self.proto.len() * FRAC_STATE_DIM * 4;
        bytes += (self.proto_visits.len() + self.frame_acc_ema.len() + self.frame_peak_acc.len()) * 4;
        bytes += (self.saddle_cooldown.len() + self.saddle_probes.len()) * core::mem::size_of::<usize>();
        bytes += (self.frame_logits.len()
            + self.frame_probs.len()
            + self.frame_psi.len()
            + self.lerrs.len()
            + self.comb_logits.len())
            * 4;
        bytes += self.hol_grads.len() * 4;
        bytes += self.cov_ema.len() * FRAC_D_MAX * FRAC_D_MAX * 4;
        bytes += (self.local_eps.len()
            + self.quiet_eps.len()
            + self.revival_window_eps.len()
            + self.window_novel_count.len()
            + self.seen_class_count.len())
            * core::mem::size_of::<usize>();
        bytes += self.peak_acc_ema.len() * 4;
        bytes += self.seen_gens.len();
        bytes
    }

    pub fn reset(&mut self) {
        let init_cols = init_basis_cols();
        for m in 0..self.frames {
            let _ = total_set(&mut self.state, m, init_cols);
            let _ = total_set(&mut self.prev_state, m, init_cols);
        }
        self.sens.fill([0.0_f32; FRAC_STATE_DIM]);
        self.sens_alpha.fill([0.0_f32; FRAC_STATE_DIM]);
        self.ep_len = 0;
        self.ep_targets.fill(usize::MAX);
        self.ep_gens.fill(0);
    }

    /// Marks completion of a training episode (for telemetry/warmup tracking).
    #[inline]
    pub fn end_episode(&mut self) {
        self.total_eps = self.total_eps.saturating_add(1);
        for m in 0..self.frames {
            let sc = total_get_copy(&self.saddle_cooldown, m, 0);
            if sc > 0 {
                let _ = total_set(&mut self.saddle_cooldown, m, sc - 1);
            }
        }
        if self.cfg.enable_plasticity_revival {
            for m in 0..self.frames {
                let cur = total_get_copy(&self.local_eps, m, 0);
                let _ = total_set(&mut self.local_eps, m, cur.saturating_add(1));
                let q = total_get_copy(&self.quiet_eps, m, 0);
                let _ = total_set(&mut self.quiet_eps, m, q.saturating_add(1));
                let w = total_get_copy(&self.revival_window_eps, m, 0);
                if w > 0 {
                    let nw = w - 1;
                    let _ = total_set(&mut self.revival_window_eps, m, nw);
                    if nw == 0 {
                        let _ = total_set(&mut self.window_novel_count, m, 0);
                    }
                }
            }
        }
    }

    /// Zero-oracle Local Plasticity Revival for frame `m`: softly relaxes ossified RMSProp
    /// accumulators (`rms_theta`, `rms_gate_u`), momentum (`m_theta`, `m_gate_u`), and
    /// prototype visit counts (`proto_visits`) while preserving learned weights and prototypes;
    /// optionally micro-re-seeds collapsed frontier gates (`u_k -> 0`) or all-even parity saddles
    /// (`max_g beta_g < 0.25`) so a newly arriving higher-dimensional/non-even group can escape
    /// orthogonal hyperplane symmetry without erasing prior subgroup representations.
    fn apply_frame_plasticity_revival(
        &mut self,
        m: usize,
        keep_opt: f32,
        keep_vis: f32,
        skip_class: usize,
        reseed_saddles: bool,
    ) {
        let ko = sanitize_f32(keep_opt).clamp(0.1, 1.0);
        let ro = sanitize_f32(1.0 - ko);
        let kv = sanitize_f32(keep_vis).clamp(0.1, 1.0);
        let md = self.cfg.max_dim.clamp(2, FRAC_D_MAX);

        // 1. Soften channel RMSProp moments & momentum toward fresh defaults
        for gx in 0..self.num_inputs {
            let base = (m * self.num_inputs + gx) * FRAC_PARAMS_PER_CH;
            for p_idx in 0..FRAC_PARAMS_PER_CH {
                let old_r = total_get_copy(&self.rms_theta, base + p_idx, 0.04);
                let new_r = sanitize_f32(ko * old_r + ro * 0.04);
                let _ = total_set(&mut self.rms_theta, base + p_idx, new_r);
                let old_m = total_get_copy(&self.m_theta, base + p_idx, 0.0);
                let _ = total_set(&mut self.m_theta, base + p_idx, sanitize_f32(ko * old_m));
            }
        }

        // 2. Soften axis-gate RMSProp moments & momentum
        let mut mu_cur = total_get_copy(&self.m_gate_u, m, [0.0; FRAC_NUM_GATES]);
        let mut ru_cur = total_get_copy(&self.rms_gate_u, m, [0.04; FRAC_NUM_GATES]);
        for j in 0..FRAC_NUM_GATES {
            let old_r = total_get_copy(&ru_cur, j, 0.04);
            let _ = total_set(&mut ru_cur, j, sanitize_f32(ko * old_r + ro * 0.04));
            let old_m = total_get_copy(&mu_cur, j, 0.0);
            let _ = total_set(&mut mu_cur, j, sanitize_f32(ko * old_m));
        }
        let _ = total_set(&mut self.m_gate_u, m, mu_cur);
        let _ = total_set(&mut self.rms_gate_u, m, ru_cur);

        // 3. Un-ossify prototype visit counts so old-subgroup prototypes glide smoothly into higher-d
        let base_m = m * self.num_classes;
        for c in 0..self.num_classes {
            if c == skip_class {
                continue;
            }
            let v = total_get_copy(&self.proto_visits, base_m + c, 0.0);
            if v > 4.0 {
                let _ = total_set(&mut self.proto_visits, base_m + c, sanitize_f32((kv * v).max(4.0)));
            }
        }

        // 4. Orthogonal-subspace saddle escape (only after an established subgroup >= 4 classes)
        let seen_cnt = total_get_copy(&self.seen_class_count, m, 0);
        if reseed_saddles && seen_cnt >= 4 {
            // 4a. Frontier axis gate micro-re-seed: breaks `proto[c][k] == 0` hyperplane symmetry
            if !self.cfg.freeze_gates {
                let mut gu_cur = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
                let (aw, _, _) = eval_axis_gates(&gu_cur, md, self.cfg.enable_cascade_gates);
                let active_d = active_dim_from_weights(&aw);
                let max_j = active_d.saturating_sub(2).min(FRAC_NUM_GATES.saturating_sub(1));
                let seed_target = sanitize_f32(self.cfg.init_u).clamp(0.08, 0.20);
                for j in 0..=max_j {
                    if j + 2 >= md {
                        break;
                    }
                    let cur_u = total_get_copy(&gu_cur, j, 0.0);
                    if cur_u < seed_target {
                        let new_u = sanitize_f32(cur_u + ro * (seed_target - cur_u)).clamp(0.0, 1.0);
                        let _ = total_set(&mut gu_cur, j, new_u);
                    }
                }
                let _ = total_set(&mut self.gate_u, m, gu_cur);
            }

            // 4b. Parity saddle escape: ONLY when ALL generators are stuck in even well (`det=+1` decoupled)
            let mut max_beta = 0.0_f32;
            for gx in 0..self.num_inputs {
                let b = total_get_copy(&self.betas, m * self.num_inputs + gx, 0.41421356);
                if b > max_beta {
                    max_beta = b;
                }
            }
            if max_beta < 0.25 {
                let pull = sanitize_f32(0.5 * ro);
                for gx in 0..self.num_inputs {
                    let ch = m * self.num_inputs + gx;
                    let b = total_get_copy(&self.betas, ch, 0.41421356);
                    let nb = sanitize_f32(b + pull * (0.41421356 - b)).clamp(-0.08, 1.08);
                    let _ = total_set(&mut self.betas, ch, nb);
                }
            }
        }
    }

    /// Mean continuous effective dimension `d_eff = 2 + sum_{k=2}^{D_max-1} alpha_tilde_k` across frames.
    pub fn effective_dim(&self) -> f32 {
        let mut sum_d = 0.0_f32;
        for m in 0..self.frames {
            let u = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
            let (eff, _, _) = eval_axis_gates(&u, self.cfg.max_dim, self.cfg.enable_cascade_gates);
            let [_, _, e2, e3, e4, e5] = eff;
            let dm = 2.0 + e2 + e3 + e4 + e5;
            sum_d = sanitize_f32(sum_d + dm);
        }
        total_div_f32(sum_d, self.frames.max(1) as f32, 2.0)
    }

    /// Per-frame effective dimension `d_eff^(m)`.
    pub fn frame_effective_dim(&self, m: usize) -> f32 {
        let u = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
        let (eff, _, _) = eval_axis_gates(&u, self.cfg.max_dim, self.cfg.enable_cascade_gates);
        let [_, _, e2, e3, e4, e5] = eff;
        sanitize_f32(2.0 + e2 + e3 + e4 + e5)
    }

    /// Mean online spectral rank (Participation Ratio `r_PR(C)`) across frames (0% SVD, 0% `.sqrt()`).
    pub fn spectral_rank_pr(&self) -> f32 {
        let mut s = 0.0_f32;
        for m in 0..self.frames {
            if let Some(c) = self.cov_ema.get(m) {
                s = sanitize_f32(s + spectral_participation_ratio_6x6(c));
            }
        }
        total_div_f32(s, self.frames.max(1) as f32, 1.0)
    }

    /// Computes exact read-only orbit Participation Ratio `r_PR(C)` over a batch of input sequences
    /// without mutating `&self` (ideal for auditing the rotated-subspace trap!).
    pub fn measure_orbit_r_pr_readonly(&self, seqs: &[&[&[f32]]]) -> f32 {
        if seqs.is_empty() {
            return self.spectral_rank_pr();
        }
        let n_frames = self.frames.min(FRAC_MAX_FRAMES);
        let mut covs = [[[0.0_f32; FRAC_D_MAX]; FRAC_D_MAX]; FRAC_MAX_FRAMES];
        let mut count = 0.0_f32;
        let [init_col0, _, _, _, _] = init_basis_cols();

        for &seq in seqs.iter() {
            let mut cur = [init_col0; FRAC_MAX_FRAMES];
            for &x_slice in seq.iter() {
                let g = self.channel_index_from_input(x_slice);
                for m in 0..n_frames {
                    let ch = m * self.num_inputs + g;
                    let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
                    let (axis_w, _, _) =
                        eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
                    let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
                    let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
                    let hv = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
                    let (vh, _) = gated_parity_vec(&hv, &axis_w);
                    let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
                    let (c_p, s_p, _) = parity_rot_params(p_rot);
                    let op = FracStepOp::build(&pl, q, &axis_w, self.cfg.enable_quat_retraction, false);
                    let u_prev = total_get_copy(&cur, m, init_col0);
                    let y = op.apply_spatial(&u_prev);
                    let mut z = apply_unitary_parity(&y, &vh, c_p, s_p);
                    normalize7_nonzero(&mut z);
                    let _ = total_set(&mut cur, m, z);
                    if let Some(cm) = covs.get_mut(m) {
                        for i in 0..FRAC_D_MAX {
                            let zi = total_get_copy(&z, i, 0.0);
                            if let Some(row) = cm.get_mut(i) {
                                for j in 0..FRAC_D_MAX {
                                    let zj = total_get_copy(&z, j, 0.0);
                                    let prev = total_get_copy(row, j, 0.0);
                                    let _ = total_set(row, j, sanitize_f32(prev + zi * zj));
                                }
                            }
                        }
                    }
                }
                count += 1.0;
            }
        }
        if count <= 0.0 {
            return 1.0;
        }
        let mut sum_pr = 0.0_f32;
        for m in 0..n_frames {
            if let Some(cm) = covs.get(m) {
                sum_pr = sanitize_f32(sum_pr + spectral_participation_ratio_6x6(cm));
            }
        }
        total_div_f32(sum_pr, n_frames as f32, 1.0)
    }

    #[inline]
    pub fn channel_index_from_input(&self, x: &[f32]) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for g in 0..self.num_inputs {
            let v = total_get_copy(x, g, 0.0);
            if g == 0 || v > best_val {
                best_val = v;
                best_idx = g;
            }
        }
        best_idx
    }

    /// Computes exact per-frame multi-column logits `proto_scale * FRAC_COL_LOGIT_SCALE * sum c_col * <u, p>`
    /// into `out_logits` (zero gradient for uninformative columns since `sum_c lerrs_c = 0`, zero false
    /// barrier when opening higher axes `u_2, u_3`).
    pub fn compute_frame_logits_readonly(&self, m: usize, out_logits: &mut [f32]) {
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let u_cols = total_get_copy(&self.state, m, zero_cols);
        let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
        let (axis_w, _, _) = eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
        let cw = col_weights(&axis_w);
        let eff_scale = sanitize_f32(self.cfg.proto_scale * FRAC_COL_LOGIT_SCALE);
        let base_m = m * self.num_classes;
        for c in 0..self.num_classes {
            let p_off = (base_m + c) * FRAC_MAX_COLS;
            let mut sum_dot = 0.0_f32;
            for col in 0..FRAC_MAX_COLS {
                let c_w = total_get_copy(&cw, col, 0.0);
                if c_w <= 0.0 {
                    continue;
                }
                let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                sum_dot = sanitize_f32(sum_dot + c_w * dot7_plain(&u, &pr));
            }
            let _ = total_set(out_logits, c, sanitize_f32(eff_scale * sum_dot));
        }
    }

    /// Pure `&self` k-ahead read-only inference (0 heap allocs; optionally applies high-margin
    /// `enable_proto_regen` strictly for discrete-group evaluation when enabled).
    pub fn predict_k_ahead_readonly(&self, inputs: &[&[f32]]) -> usize {
        let init_cols = init_basis_cols();
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let n_frames = self.frames.min(FRAC_MAX_FRAMES);
        let mut cur = [init_cols; FRAC_MAX_FRAMES];

        let mut frame_axis_w = [[0.0_f32; FRAC_D_MAX]; FRAC_MAX_FRAMES];
        let mut frame_col_w = [[0.0_f32; FRAC_MAX_COLS]; FRAC_MAX_FRAMES];
        for m in 0..n_frames {
            let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
            let (aw, _, _) = eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
            let _ = total_set(&mut frame_axis_w, m, aw);
            let _ = total_set(&mut frame_col_w, m, col_weights(&aw));
        }

        for &x_slice in inputs.iter() {
            let g = self.channel_index_from_input(x_slice);
            for m in 0..n_frames {
                let ch = m * self.num_inputs + g;
                let u_prev_cols = total_get_copy(&cur, m, zero_cols);
                let axis_w = total_get_copy(&frame_axis_w, m, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
                let cw = total_get_copy(&frame_col_w, m, [1.0, 1.0, 0.0, 0.0, 1.0]);
                let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
                let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
                let hv = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
                let (vh, _) = gated_parity_vec(&hv, &axis_w);
                let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
                let (c_p, s_p, _) = parity_rot_params(p_rot);
                let op = FracStepOp::build(&pl, q, &axis_w, self.cfg.enable_quat_retraction, false);

                let mut next_cols = zero_cols;
                for col in 0..FRAC_MAX_COLS {
                    let u_prev = total_get_copy(&u_prev_cols, col, [0.0; FRAC_STATE_DIM]);
                    if total_get_copy(&cw, col, 0.0) <= 0.0 {
                        let _ = total_set(&mut next_cols, col, u_prev);
                        continue;
                    }
                    let y = op.apply_spatial(&u_prev);
                    let mut z = apply_unitary_parity(&y, &vh, c_p, s_p);
                    normalize7_nonzero(&mut z);
                    let _ = total_set(&mut next_cols, col, z);
                }

                // Optional strictly high-margin discrete-group prototype regeneration (separate ablation flag)
                if self.cfg.enable_proto_regen {
                    let [cw0, cw1, cw2, cw3, cw4] = cw;
                    let sum_cw = cw0 + cw1 + cw2 + cw3 + cw4;
                    let inv_cw = total_div_f32(1.0, sum_cw, 0.25);
                    let base_m = m * self.num_classes;
                    let mut best_c = 0usize;
                    let mut best_s = -2.0_f32;
                    let mut sec_s = -2.0_f32;
                    for c in 0..self.num_classes {
                        if total_get_copy(&self.proto_visits, base_m + c, 0.0) <= 0.0 {
                            continue;
                        }
                        let p_off = (base_m + c) * FRAC_MAX_COLS;
                        let mut sd = 0.0_f32;
                        for col in 0..FRAC_MAX_COLS {
                            let c_w = total_get_copy(&cw, col, 0.0);
                            if c_w <= 0.0 {
                                continue;
                            }
                            let u = total_get_copy(&next_cols, col, [0.0; FRAC_STATE_DIM]);
                            let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                            sd += c_w * dot7_plain(&u, &pr);
                        }
                        let sim = sd * inv_cw;
                        if sim > best_s {
                            sec_s = best_s;
                            best_s = sim;
                            best_c = c;
                        } else if sim > sec_s {
                            sec_s = sim;
                        }
                    }
                    if best_s > 0.90 && (best_s - sec_s) > 0.15 {
                        let gam = sanitize_f32(self.cfg.proto_regen_gamma).clamp(0.0, 0.25);
                        let p_off = (base_m + best_c) * FRAC_MAX_COLS;
                        for col in 0..FRAC_MAX_COLS {
                            if total_get_copy(&cw, col, 0.0) <= 0.0 {
                                continue;
                            }
                            let mut u = total_get_copy(&next_cols, col, [0.0; FRAC_STATE_DIM]);
                            let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let ui = total_get_copy(&u, i, 0.0);
                                let pi = total_get_copy(&pr, i, 0.0);
                                let _ = total_set(&mut u, i, sanitize_f32(ui + gam * (pi - ui)));
                            }
                            normalize7_nonzero(&mut u);
                            let _ = total_set(&mut next_cols, col, u);
                        }
                    }
                }

                let _ = total_set(&mut cur, m, next_cols);
            }
        }

        let eff_scale = sanitize_f32(self.cfg.proto_scale * FRAC_COL_LOGIT_SCALE);
        let mut best_c = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for c in 0..self.num_classes {
            let mut sum_l = 0.0_f32;
            for m in 0..n_frames {
                let u_cols = total_get_copy(&cur, m, zero_cols);
                let cw = total_get_copy(&frame_col_w, m, [1.0, 1.0, 0.0, 0.0, 1.0]);
                let fa = total_get_copy(&self.frame_acc_ema, m, 0.05);
                let ex = (fa - 0.30).max(0.0);
                let ex2 = ex * ex;
                let wm = 0.02 + ex2 * ex2;
                let p_off = (m * self.num_classes + c) * FRAC_MAX_COLS;
                let mut sum_dot = 0.0_f32;
                for col in 0..FRAC_MAX_COLS {
                    let c_w = total_get_copy(&cw, col, 0.0);
                    if c_w <= 0.0 {
                        continue;
                    }
                    let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                    let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                    sum_dot += c_w * dot7_plain(&u, &pr);
                }
                sum_l += wm * eff_scale * sum_dot;
            }
            if c == 0 || sum_l > best_l {
                best_l = sum_l;
                best_c = c;
            }
        }
        best_c
    }

    /// Forward step + exact RTRL sensitivity update (does NOT mutate weights or prototypes;
    /// exposed for exact Finite-Difference gradient verification!).
    pub fn step_forward_and_rtrl(&mut self, x: &[f32], compute_sens: bool) {
        let g = self.channel_index_from_input(x);
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let use_quat = self.cfg.enable_quat_retraction;

        for m in 0..self.frames {
            let ch = m * self.num_inputs + g;
            let u_prev_cols = total_get_copy(&self.state, m, zero_cols);
            let _ = total_set(&mut self.prev_state, m, u_prev_cols);

            let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
            let (axis_w, _, _) = eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
            let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
            let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
            let hv_raw = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
            let (vh, inv_wn) = gated_parity_vec(&hv_raw, &axis_w);
            let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
            let (c_p, s_p, d1_p) = parity_rot_params(p_rot);

            let mut op = FracStepOp::build(&pl, q, &axis_w, use_quat, compute_sens);
            if compute_sens {
                op.build_q_mat(&vh, c_p, s_p);
            }
            let cw = col_weights(&axis_w);
            let active_d = op.active_d;
            let n_act_pl = op.end_plane;
            let frontier_d = (active_d + 1).min(self.cfg.max_dim.clamp(2, FRAC_D_MAX));
            let frontier_pl = (frontier_d * (frontier_d - 1)) >> 1;
            let n_act_gates = (frontier_d.saturating_sub(2)).min(FRAC_NUM_GATES);

            let mut next_cols = zero_cols;
            for col in 0..FRAC_MAX_COLS {
                let u_prev = total_get_copy(&u_prev_cols, col, [0.0; FRAC_STATE_DIM]);
                if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                    let _ = total_set(&mut next_cols, col, u_prev);
                    continue;
                }

                // Apply SO(3) core (either S^3 quaternion or Givens planes 0..3) and active Givens planes
                let mut chain = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_PLANES + 1];
                let [up0, up1, up2, up3, up4, up5, upp] = u_prev;
                let u_after_q = if use_quat {
                    let [r0, r1, r2] = quat_rot3(op.q_eff, [up0, up1, up2]);
                    [r0, r1, r2, up3, up4, up5, upp]
                } else {
                    u_prev
                };
                let _ = total_set(&mut chain, op.start_plane, u_after_q);
                for k in op.start_plane..n_act_pl {
                    let cur = total_get_copy(&chain, k, [0.0; FRAC_STATE_DIM]);
                    let (p, q_ax) = frac_plane_pair_at(k);
                    let c = total_get_copy(&op.cs, k, 1.0);
                    let s = total_get_copy(&op.ss, k, 0.0);
                    let mut nx = cur;
                    let xp = total_get_copy(&cur, p, 0.0);
                    let xq = total_get_copy(&cur, q_ax, 0.0);
                    let _ = total_set(&mut nx, p, sanitize_f32(c * xp - s * xq));
                    let _ = total_set(&mut nx, q_ax, sanitize_f32(s * xp + c * xq));
                    let _ = total_set(&mut chain, k + 1, nx);
                }

                let y_idx = if n_act_pl > op.start_plane { n_act_pl } else { op.start_plane };
                let y = total_get_copy(&chain, y_idx, u_after_q);
                for k in y_idx..FRAC_MAX_PLANES {
                    let _ = total_set(&mut chain, k + 1, y);
                }
                let mut z = apply_unitary_parity(&y, &vh, c_p, s_p);
                let r2 = norm7_sq(&z);
                let inv_r = if r2 > 1e-18 { inv_sqrt_newton_2step_f32(r2) } else { 1.0 };
                normalize7_nonzero(&mut z);
                let _ = total_set(&mut next_cols, col, z);

                // Update online 6x6 spatial covariance EMA on col 0 (for independent spectral rank r_PR)
                if col == 0 {
                    if let Some(cm) = self.cov_ema.get_mut(m) {
                        for i in 0..FRAC_D_MAX {
                            let zi = total_get_copy(&z, i, 0.0);
                            if let Some(row) = cm.get_mut(i) {
                                for j in 0..FRAC_D_MAX {
                                    let zj = total_get_copy(&z, j, 0.0);
                                    let prev = total_get_copy(row, j, 0.0);
                                    let _ = total_set(row, j, sanitize_f32(0.996 * prev + 0.004 * zi * zj));
                                }
                            }
                        }
                    }
                }

                if compute_sens {
                    let mut y_v = 0.0_f32;
                    for i in 0..active_d {
                        y_v += total_get_copy(&vh, i, 0.0) * total_get_copy(&y, i, 0.0);
                    }
                    let y_p = total_get_copy(&y, FRAC_PARITY_AXIS, 0.0);
                    let z_v = c_p * y_v - s_p * y_p;
                    let z_p = s_p * y_v + c_p * y_p;

                    // A. Transport ONLY active channel sensitivities by Q_{g,m} (`step133`, 0 divisions!)
                    let max_spatial_p = if use_quat { n_act_pl.max(3) } else { n_act_pl };
                    for gx in 0..self.num_inputs {
                        let base = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx) * FRAC_PARAMS_PER_CH;
                        for p_idx in 0..FRAC_PARAMS_PER_CH {
                            let is_active_p = p_idx < max_spatial_p
                                || (p_idx >= FRAC_MAX_PLANES && p_idx < FRAC_MAX_PLANES + active_d)
                                || (p_idx == FRAC_MAX_PLANES + FRAC_D_MAX);
                            if !is_active_p {
                                continue;
                            }
                            let raw_s = total_get_copy(&self.sens, base + p_idx, [0.0; FRAC_STATE_DIM]);
                            let mut vec_s = op.apply_q(&raw_s);
                            for i in 0..FRAC_STATE_DIM {
                                let v = total_get_copy(&vec_s, i, 0.0);
                                let _ = total_set(&mut vec_s, i, (v * inv_r).clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens, base + p_idx, vec_s);
                        }
                    }

                    // A2. Transport active + frontier continuous axis-gate sensitivities by Q_{g,m}
                    let sa_base = (m * FRAC_MAX_COLS + col) * FRAC_NUM_GATES;
                    for j in 0..n_act_gates {
                        let raw_s = total_get_copy(&self.sens_alpha, sa_base + j, [0.0; FRAC_STATE_DIM]);
                        let mut vec_s = op.apply_q(&raw_s);
                        for i in 0..FRAC_STATE_DIM {
                            let v = total_get_copy(&vec_s, i, 0.0);
                            let _ = total_set(&mut vec_s, i, (v * inv_r).clamp(-8.0, 8.0));
                        }
                        let _ = total_set(&mut self.sens_alpha, sa_base + j, vec_s);
                    }

                    let ch_base = ((m * FRAC_MAX_COLS + col) * self.num_inputs + g) * FRAC_PARAMS_PER_CH;

                    // B1. Local derivatives for factorized `SO(3)` retraction (`p_idx = 0, 1, 2`) + `d(q_eff)/d(alpha_tilde_2)`
                    if use_quat {
                        let u3 = [up0, up1, up2];
                        for a in 0..3usize {
                            let dq_eff = total_get_copy(&op.q_dq, a, [0.0; 4]);
                            let [dr0, dr1, dr2] = quat_rot3_deriv(op.q_eff, dq_eff, u3);
                            let mut dv = [dr0, dr1, dr2, 0.0, 0.0, 0.0, 0.0];
                            dv = op.apply_givens_from(&dv, 3);
                            dv = apply_unitary_parity(&dv, &vh, c_p, s_p);
                            let mut cur_s = total_get_copy(&self.sens, ch_base + a, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let nv = total_get_copy(&cur_s, i, 0.0) + total_get_copy(&dv, i, 0.0) * inv_r;
                                let _ = total_set(&mut cur_s, i, nv.clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens, ch_base + a, cur_s);
                        }
                        let [dr0, dr1, dr2] = quat_rot3_deriv(op.q_eff, op.q_dq_da2, u3);
                        let mut dv = [dr0, dr1, dr2, 0.0, 0.0, 0.0, 0.0];
                        dv = op.apply_givens_from(&dv, 3);
                        dv = apply_unitary_parity(&dv, &vh, c_p, s_p);
                        let mut cur_sa = total_get_copy(&self.sens_alpha, sa_base, [0.0; FRAC_STATE_DIM]);
                        for i in 0..FRAC_STATE_DIM {
                            let nv = total_get_copy(&cur_sa, i, 0.0) + total_get_copy(&dv, i, 0.0) * inv_r;
                            let _ = total_set(&mut cur_sa, i, nv.clamp(-8.0, 8.0));
                        }
                        let _ = total_set(&mut self.sens_alpha, sa_base, cur_sa);
                    }

                    // B2. Local derivatives for active + frontier Givens planes
                    for k in op.start_plane..frontier_pl {
                        let (p, q_ax) = frac_plane_pair_at(k);
                        let a_q = total_get_copy(&axis_w, q_ax, 0.0);
                        let psi = total_get_copy(&op.psi_vals, k, 0.0);
                        let dpsi = total_get_copy(&op.psi_derivs, k, 1.0);
                        let dc = total_get_copy(&op.dcs, k, 0.0);
                        let ds = total_get_copy(&op.dss, k, 2.0);
                        let pre = total_get_copy(&chain, k, y);
                        let xp = total_get_copy(&pre, p, 0.0);
                        let xq = total_get_copy(&pre, q_ax, 0.0);
                        let mut dz_dt = [0.0_f32; FRAC_STATE_DIM];
                        let _ = total_set(&mut dz_dt, p, sanitize_f32(dc * xp - ds * xq));
                        let _ = total_set(&mut dz_dt, q_ax, sanitize_f32(ds * xp + dc * xq));
                        dz_dt = op.apply_givens_from(&dz_dt, k + 1);
                        dz_dt = apply_unitary_parity(&dz_dt, &vh, c_p, s_p);

                        // Channel plane sensitivity: dt/dtheta = a_q * dpsi (only when active)
                        if a_q > 1e-6 {
                            let dt_dth = sanitize_f32(a_q * dpsi * inv_r);
                            let mut cur_s = total_get_copy(&self.sens, ch_base + k, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let nv = total_get_copy(&cur_s, i, 0.0) + total_get_copy(&dz_dt, i, 0.0) * dt_dth;
                                let _ = total_set(&mut cur_s, i, nv.clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens, ch_base + k, cur_s);
                        }

                        // Axis gate sensitivity (for q_ax >= 2): dt/d(alpha_tilde_{q_ax}) = psi
                        if q_ax >= 2 {
                            let j = q_ax - 2;
                            let dt_da = sanitize_f32(psi * inv_r);
                            let mut cur_sa = total_get_copy(&self.sens_alpha, sa_base + j, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let nv = total_get_copy(&cur_sa, i, 0.0) + total_get_copy(&dz_dt, i, 0.0) * dt_da;
                                let _ = total_set(&mut cur_sa, i, nv.clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens_alpha, sa_base + j, cur_sa);
                        }
                    }

                    // B3. Local derivatives for gated parity vector `w_a = axis_w[a] * h_a`
                    for a in 0..frontier_d {
                        let a_w = total_get_copy(&axis_w, a, 0.0);
                        let h_a = total_get_copy(&hv_raw, a, 0.0);
                        let need_h = a_w > 1e-6;
                        let need_alpha = a >= 2 && h_a.abs() > 1e-12;
                        if !need_h && !need_alpha {
                            continue;
                        }
                        let vha = total_get_copy(&vh, a, 0.0);
                        let mut d_vh_dw = [0.0_f32; FRAC_D_MAX];
                        let mut d_yv_dw = 0.0_f32;
                        for i in 0..frontier_d {
                            let vhi = total_get_copy(&vh, i, 0.0);
                            let kron = if i == a { 1.0_f32 } else { 0.0_f32 };
                            let dvi = sanitize_f32((kron - vhi * vha) * inv_wn);
                            let _ = total_set(&mut d_vh_dw, i, dvi);
                            d_yv_dw += dvi * total_get_copy(&y, i, 0.0);
                        }
                        let mut dz_dw = [0.0_f32; FRAC_STATE_DIM];
                        for i in 0..frontier_d {
                            let vhi = total_get_copy(&vh, i, 0.0);
                            let dvi = total_get_copy(&d_vh_dw, i, 0.0);
                            let _ = total_set(&mut dz_dw, i, sanitize_f32((c_p - 1.0) * d_yv_dw * vhi + (z_v - y_v) * dvi));
                        }
                        let _ = total_set(&mut dz_dw, FRAC_PARITY_AXIS, sanitize_f32(s_p * d_yv_dw));

                        if need_h {
                            let sc_h = sanitize_f32(a_w * inv_r);
                            let mut cur_s = total_get_copy(
                                &self.sens,
                                ch_base + FRAC_MAX_PLANES + a,
                                [0.0; FRAC_STATE_DIM],
                            );
                            for i in 0..FRAC_STATE_DIM {
                                let nv = total_get_copy(&cur_s, i, 0.0) + total_get_copy(&dz_dw, i, 0.0) * sc_h;
                                let _ = total_set(&mut cur_s, i, nv.clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens, ch_base + FRAC_MAX_PLANES + a, cur_s);
                        }
                        if need_alpha {
                            let j = a - 2;
                            let sc_a = sanitize_f32(h_a * inv_r);
                            let mut cur_sa = total_get_copy(&self.sens_alpha, sa_base + j, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let nv = total_get_copy(&cur_sa, i, 0.0) + total_get_copy(&dz_dw, i, 0.0) * sc_a;
                                let _ = total_set(&mut cur_sa, i, nv.clamp(-8.0, 8.0));
                            }
                            let _ = total_set(&mut self.sens_alpha, sa_base + j, cur_sa);
                        }
                    }

                    // B4. Local derivative for parity rotation parameter `p_rot` (`betas[ch]`)
                    let b_idx = FRAC_MAX_PLANES + FRAC_D_MAX;
                    let mut cur_sb = total_get_copy(&self.sens, ch_base + b_idx, [0.0; FRAC_STATE_DIM]);
                    let dz_v_dp = -4.0 * d1_p * z_p;
                    let dz_p_dp = 4.0 * d1_p * z_v;
                    for i in 0..active_d {
                        let dz = dz_v_dp * total_get_copy(&vh, i, 0.0);
                        let nv = total_get_copy(&cur_sb, i, 0.0) + dz * inv_r;
                        let _ = total_set(&mut cur_sb, i, nv.clamp(-8.0, 8.0));
                    }
                    let nvp = total_get_copy(&cur_sb, FRAC_PARITY_AXIS, 0.0) + dz_p_dp * inv_r;
                    let _ = total_set(&mut cur_sb, FRAC_PARITY_AXIS, nvp.clamp(-8.0, 8.0));
                    let _ = total_set(&mut self.sens, ch_base + b_idx, cur_sb);
                }
            }

            let _ = total_set(&mut self.state, m, next_cols);
        }
    }

    /// Computes exact analytical single-frame gradients of `ln P_target` w.r.t. `(planes/quat, h_vec, beta, u_k)`
    /// for FD verification without modifying parameters.
    pub fn compute_frame_logprob_grads_readonly(
        &mut self,
        m: usize,
        target: usize,
        out_ch_grads: &mut [f32],
        out_u_grads: &mut [f32; FRAC_NUM_GATES],
    ) {
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let u_cols = total_get_copy(&self.state, m, zero_cols);
        let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
        let (axis_w, raw_a, d_raw) =
            eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
        let cw = col_weights(&axis_w);
        let eff_scale = sanitize_f32(self.cfg.proto_scale * FRAC_COL_LOGIT_SCALE);
        let base_m = m * self.num_classes;

        for c in 0..self.num_classes {
            let p_off = (base_m + c) * FRAC_MAX_COLS;
            let mut sum_dot = 0.0_f32;
            for col in 0..FRAC_MAX_COLS {
                let c_w = total_get_copy(&cw, col, 0.0);
                if c_w <= 0.0 {
                    continue;
                }
                let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                sum_dot += c_w * dot7_plain(&u, &pr);
            }
            let _ = total_set(&mut self.frame_logits, c, eff_scale * sum_dot);
        }
        rational_probs_p4_into(&self.frame_logits, &mut self.frame_probs, &mut self.frame_psi);
        fill_p4_logprob_grads(
            &self.frame_logits,
            &self.frame_probs,
            &self.frame_psi,
            target,
            &mut self.lerrs,
        );

        let mut grad_cols = zero_cols;
        let mut g_alpha_eff = [0.0_f32; FRAC_NUM_GATES];
        for c in 0..self.num_classes {
            let ec = total_get_copy(&self.lerrs, c, 0.0);
            let w_ec = eff_scale * ec;
            let p_off = (base_m + c) * FRAC_MAX_COLS;
            for col in 0..FRAC_MAX_COLS {
                let c_w = total_get_copy(&cw, col, 0.0);
                let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);

                // Exact direct derivative through column readout weights (`col = 2, 3`)
                if col == 2 || col == 3 {
                    let j = col - 2;
                    let cur_ga = total_get_copy(&g_alpha_eff, j, 0.0);
                    let _ = total_set(&mut g_alpha_eff, j, cur_ga + w_ec * dot7_plain(&u, &pr));
                }

                if c_w <= 0.0 {
                    continue;
                }
                let wc_ec = w_ec * c_w;
                let mut gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                for i in 0..FRAC_STATE_DIM {
                    let g0 = total_get_copy(&gu, i, 0.0);
                    let _ = total_set(&mut gu, i, g0 + wc_ec * total_get_copy(&pr, i, 0.0));
                }
                let _ = total_set(&mut grad_cols, col, gu);
            }
        }

        // Trajectory RTRL gradients for all channel params
        for gx in 0..self.num_inputs {
            for p_idx in 0..FRAC_PARAMS_PER_CH {
                let mut gp = 0.0_f32;
                for col in 0..FRAC_MAX_COLS {
                    let sb = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx) * FRAC_PARAMS_PER_CH;
                    let sv = total_get_copy(&self.sens, sb + p_idx, [0.0; FRAC_STATE_DIM]);
                    let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                    gp += dot7_plain(&gu, &sv);
                }
                let _ = total_set(out_ch_grads, gx * FRAC_PARAMS_PER_CH + p_idx, gp);
            }
        }

        // Trajectory RTRL gradients for continuous axis gates `alpha_tilde_j`
        for j in 0..FRAC_NUM_GATES {
            let mut ga = total_get_copy(&g_alpha_eff, j, 0.0);
            for col in 0..FRAC_MAX_COLS {
                let sa_idx = (m * FRAC_MAX_COLS + col) * FRAC_NUM_GATES + j;
                let sv = total_get_copy(&self.sens_alpha, sa_idx, [0.0; FRAC_STATE_DIM]);
                let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                ga += dot7_plain(&gu, &sv);
            }
            let _ = total_set(&mut g_alpha_eff, j, ga);
        }

        let g_raw = cascade_backprop(&raw_a, &g_alpha_eff, self.cfg.max_dim, self.cfg.enable_cascade_gates);
        for j in 0..FRAC_NUM_GATES {
            let _ = total_set(
                out_u_grads,
                j,
                sanitize_f32(total_get_copy(&g_raw, j, 0.0) * total_get_copy(&d_raw, j, 0.0)),
            );
        }
    }

    /// Computes exact trace `tr(Q(word))` and exact analytical gradients `d tr(Q(word)) / d theta`
    /// for all active channel parameters (`planes/quat`, `h_vec`, `beta`) along a closed zero-oracle
    /// group relation word `word` (0% stop-gradient bias, 0% prototype lag, 0 heap allocs).
    /// Accumulates `scale * d tr(Q(word)) / d theta` into `out_grads` (`[num_inputs * FRAC_PARAMS_PER_CH]`).
    pub fn accumulate_holonomy_loop_grads(
        &self,
        m: usize,
        word: &[usize],
        scale: f32,
        out_grads: &mut [f32],
    ) -> f32 {
        let lw = word.len();
        if lw == 0 {
            return FRAC_STATE_DIM as f32;
        }
        let md = self.cfg.max_dim.clamp(2, FRAC_D_MAX);
        let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
        let (axis_w, _, _) = eval_axis_gates(&u_g, md, self.cfg.enable_cascade_gates);
        let use_quat = self.cfg.enable_quat_retraction;

        // Forward holonomy matrix `M = Q(w_{L-1}) * ... * Q(w_0)`
        let mut m_cur = mat7_eye();
        for s in 0..lw {
            let gs = total_get_copy(word, s, 0);
            let ch = m * self.num_inputs + gs;
            let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
            let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
            let hv_raw = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
            let (vh, _) = gated_parity_vec(&hv_raw, &axis_w);
            let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
            let (c_p, s_p, _) = parity_rot_params(p_rot);
            let mut op = FracStepOp::build(&pl, q, &axis_w, use_quat, false);
            op.build_q_mat(&vh, c_p, s_p);
            m_cur = mat7_mul(&op.q_mat, &m_cur);
        }

        let mut tr = 0.0_f32;
        for i in 0..FRAC_STATE_DIM {
            let ri = total_get_copy(&m_cur, i, [0.0; FRAC_STATE_DIM]);
            tr = sanitize_f32(tr + total_get_copy(&ri, i, 0.0));
        }
        if scale == 0.0 || (FRAC_STATE_DIM as f32 - tr).abs() <= 1e-7 {
            return tr;
        }

        // Exact Lie-algebra trace gradient along every step `s = 0..lw` of the closed loop
        for s in 0..lw {
            let gs = total_get_copy(word, s, 0);
            let ch = m * self.num_inputs + gs;
            let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
            let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
            let hv_raw = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
            let (vh, inv_wn) = gated_parity_vec(&hv_raw, &axis_w);
            let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
            let (c_p, s_p, d1_p) = parity_rot_params(p_rot);
            let mut op = FracStepOp::build(&pl, q, &axis_w, use_quat, true);
            op.build_q_mat(&vh, c_p, s_p);
            let active_d = op.active_d;

            // M_next = Q_s * M_cur * Q_s^T = Q_s * A_s = P_s * S_s * A_s
            let m_next = mat7_conj(&op.q_mat, &m_cur);
            let g_base = gs * FRAC_PARAMS_PER_CH;

            // 1. Exact parity angle `beta` gradient: 4 * d1_p * sum_i vh[i] * (M_next[i][6] - M_next[6][i])
            let row6 = total_get_copy(&m_next, FRAC_PARITY_AXIS, [0.0; FRAC_STATE_DIM]);
            let mut par_sum = 0.0_f32;
            for i in 0..active_d {
                let ri = total_get_copy(&m_next, i, [0.0; FRAC_STATE_DIM]);
                let m_i6 = total_get_copy(&ri, FRAC_PARITY_AXIS, 0.0);
                let m_6i = total_get_copy(&row6, i, 0.0);
                par_sum = sanitize_f32(par_sum + total_get_copy(&vh, i, 0.0) * (m_i6 - m_6i));
            }
            let gb = sanitize_f32(scale * 4.0 * d1_p * par_sum);
            let b_idx = g_base + FRAC_MAX_PLANES + FRAC_D_MAX;
            let _ = total_set(out_grads, b_idx, sanitize_f32(total_get_copy(out_grads, b_idx, 0.0) + gb));

            // 2. Exact parity reflection vector `h_vec` gradient via `B_p = P_s^T * M_next = S_s * A_s`
            let b_p = mat7_left_parity_t(&m_next, &vh, c_p, s_p);
            let bp_row6 = total_get_copy(&b_p, FRAC_PARITY_AXIS, [0.0; FRAC_STATE_DIM]);
            let mut g_vh = [0.0_f32; FRAC_D_MAX];
            let mut dot_vh_g = 0.0_f32;
            for i in 0..active_d {
                let ri = total_get_copy(&b_p, i, [0.0; FRAC_STATE_DIM]);
                let mut sym_v = 0.0_f32;
                for j in 0..active_d {
                    let rj = total_get_copy(&b_p, j, [0.0; FRAC_STATE_DIM]);
                    let bij = total_get_copy(&ri, j, 0.0);
                    let bji = total_get_copy(&rj, i, 0.0);
                    sym_v = sanitize_f32(sym_v + (bij + bji) * total_get_copy(&vh, j, 0.0));
                }
                let b_i6 = total_get_copy(&ri, FRAC_PARITY_AXIS, 0.0);
                let b_6i = total_get_copy(&bp_row6, i, 0.0);
                let gi = sanitize_f32((c_p - 1.0) * sym_v + s_p * (b_i6 - b_6i));
                let _ = total_set(&mut g_vh, i, gi);
                dot_vh_g = sanitize_f32(dot_vh_g + total_get_copy(&vh, i, 0.0) * gi);
            }
            for a in 0..active_d {
                let a_w = total_get_copy(&axis_w, a, 0.0);
                if a_w <= 1e-6 {
                    continue;
                }
                let ga = sanitize_f32(
                    scale * a_w * inv_wn * (total_get_copy(&g_vh, a, 0.0) - total_get_copy(&vh, a, 0.0) * dot_vh_g),
                );
                let h_idx = g_base + FRAC_MAX_PLANES + a;
                let _ = total_set(out_grads, h_idx, sanitize_f32(total_get_copy(out_grads, h_idx, 0.0) + ga));
            }

            // 3. Peel parity right: `X = B_p * P_s = G_{end-1} ... G_start R_quat (A_s P_s)`
            let mut x_mat = mat7_right_parity(&b_p, &vh, c_p, s_p);

            // 4. Peel active Givens planes `k = end_plane - 1` down to `start_plane`
            let mut k = op.end_plane;
            while k > op.start_plane {
                k -= 1;
                let (p, q_ax) = frac_plane_pair_at(k);
                let a_q = total_get_copy(&axis_w, q_ax, 0.0);
                let c_k = total_get_copy(&op.cs, k, 1.0);
                let s_k = total_get_copy(&op.ss, k, 0.0);
                if a_q > 1e-6 {
                    let rp = total_get_copy(&x_mat, p, [0.0; FRAC_STATE_DIM]);
                    let rq = total_get_copy(&x_mat, q_ax, [0.0; FRAC_STATE_DIM]);
                    let x_pq = total_get_copy(&rp, q_ax, 0.0);
                    let x_qp = total_get_copy(&rq, p, 0.0);
                    let dpsi = total_get_copy(&op.psi_derivs, k, 1.0);
                    // Exact identity: 2 / (1 + t^2) == 1 + c_k (0 divisions!)
                    let g_th = sanitize_f32(scale * (1.0 + c_k) * (x_pq - x_qp) * a_q * dpsi);
                    let p_idx = g_base + k;
                    let _ = total_set(out_grads, p_idx, sanitize_f32(total_get_copy(out_grads, p_idx, 0.0) + g_th));
                }
                mat7_peel_givens_in_place(&mut x_mat, p, q_ax, c_k, s_k);
            }

            // 5. Exact factorized quaternion retraction gradient (`a in 0..3`) on residual `X = R(q_eff) * B_q`
            if use_quat {
                let [qew, qex, qey, qez] = op.q_eff;
                let q_conj = [qew, -qex, -qey, -qez];
                let [xr0, xr1, xr2, _, _, _, _] = x_mat;
                let [x00, x01, x02, _, _, _, _] = xr0;
                let [x10, x11, x12, _, _, _, _] = xr1;
                let [x20, x21, x22, _, _, _, _] = xr2;
                // B_q = R(q_eff)^T * X_{0..3, 0..3}
                let [b00, b10, b20] = quat_rot3(q_conj, [x00, x10, x20]);
                let [b01, b11, b21] = quat_rot3(q_conj, [x01, x11, x21]);
                let [b02, b12, b22] = quat_rot3(q_conj, [x02, x12, x22]);
                let b_rows = [
                    [b00, b01, b02],
                    [b10, b11, b12],
                    [b20, b21, b22],
                ];
                let basis3 = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for a in 0..3usize {
                    let dq_eff = total_get_copy(&op.q_dq, a, [0.0; 4]);
                    let mut g_qa = 0.0_f32;
                    for j in 0..3usize {
                        let ej = total_get_copy(&basis3, j, [1.0, 0.0, 0.0]);
                        let [dr0, dr1, dr2] = quat_rot3_deriv(op.q_eff, dq_eff, ej);
                        let [br0, br1, br2] = total_get_copy(&b_rows, j, [0.0, 0.0, 0.0]);
                        g_qa = sanitize_f32(g_qa + dr0 * br0 + dr1 * br1 + dr2 * br2);
                    }
                    let q_idx = g_base + a;
                    let _ = total_set(
                        out_grads,
                        q_idx,
                        sanitize_f32(total_get_copy(out_grads, q_idx, 0.0) + scale * g_qa),
                    );
                }
            }

            m_cur = m_next;
        }
        tr
    }

    /// Full online supervised step (0 heap allocations).
    pub fn step_supervised(
        &mut self,
        x: &[f32],
        has_target: bool,
        target: usize,
        lr_rot: f32,
        lr_head: f32,
    ) -> usize {
        self.total_steps = self.total_steps.saturating_add(1);
        let g = self.channel_index_from_input(x);
        if self.cfg.enable_plasticity_revival {
            let _ = total_set(&mut self.seen_gens, g, 1u8);
        }
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let use_quat = self.cfg.enable_quat_retraction;

        // 1. Forward + exact RTRL sensitivity step
        self.step_forward_and_rtrl(x, has_target);

        // Locate earliest & latest matching target inside the exact contiguous 32-step ring buffer (`C6` fix)
        let mut cyc_first: usize = usize::MAX;
        let mut cyc_last: usize = usize::MAX;
        if self.cfg.enable_cycle_consistency && has_target && target < self.num_classes {
            let win_start = self.ep_len.saturating_sub(FRAC_EP_HIST);
            for tau in win_start..self.ep_len {
                let slot = tau & (FRAC_EP_HIST - 1);
                if total_get_copy(&self.ep_targets, slot, usize::MAX) == target {
                    if cyc_first == usize::MAX {
                        cyc_first = tau;
                    }
                    cyc_last = tau;
                }
            }
        }

        // 2. Readout, prototype updates, cycle-consistency, and RTRL parameter + gate updates
        self.comb_logits.fill(0.0);
        let solo_mix = self.cfg.solo_w;
        let comb_mix = 1.0 - solo_mix;
        let md = self.cfg.max_dim.clamp(2, FRAC_D_MAX);

        for m in 0..self.frames {
            let u_cols = total_get_copy(&self.state, m, zero_cols);
            let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
            let (axis_w, raw_a, d_raw) =
                eval_axis_gates(&u_g, md, self.cfg.enable_cascade_gates);
            let cw = col_weights(&axis_w);
            let eff_scale = sanitize_f32(self.cfg.proto_scale * FRAC_COL_LOGIT_SCALE);
            let [_, _, aw2, aw3, aw4, aw5] = axis_w;
            let dm = 2.0 + aw2 + aw3 + aw4 + aw5;

            let fa = total_get_copy(&self.frame_acc_ema, m, 0.05);
            let wm = 0.25 + fa * fa;
            let base_m = m * self.num_classes;

            // Smooth parity regularizer warmup (v0.5.1 Mine #2 fix: locks exact O(2) parity once
            // pruned to d_eff <= 2.15, stays gentle while d_eff > 2.15 so spatial planes crystallize first;
            // uses per-frame local timer `local_eps[m]` when `enable_plasticity_revival` is active)
            let ep_age = if self.cfg.enable_plasticity_revival {
                total_get_copy(&self.local_eps, m, self.total_eps)
            } else {
                self.total_eps
            };
            let par_warmup = if dm <= 2.15 {
                if ep_age >= 200 {
                    1.0_f32
                } else {
                    total_div_f32(ep_age as f32, 200.0, 0.0)
                }
            } else if fa > 0.85 || ep_age > 3000 {
                0.085_f32
            } else {
                0.015_f32
            };

            let mut best_fm_c = 0usize;
            let mut best_fm_l = f32::NEG_INFINITY;
            for c in 0..self.num_classes {
                let p_off = (base_m + c) * FRAC_MAX_COLS;
                let mut sum_dot = 0.0_f32;
                for col in 0..FRAC_MAX_COLS {
                    let c_w = total_get_copy(&cw, col, 0.0);
                    if c_w <= 0.0 {
                        continue;
                    }
                    let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                    let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                    sum_dot += c_w * dot7_plain(&u, &pr);
                }
                let l_val = eff_scale * sum_dot;
                let _ = total_set(&mut self.frame_logits, c, l_val);
                let cur_comb = total_get_copy(&self.comb_logits, c, 0.0);
                let _ = total_set(&mut self.comb_logits, c, cur_comb + wm * l_val);
                if c == 0 || l_val > best_fm_l {
                    best_fm_l = l_val;
                    best_fm_c = c;
                }
            }

            if has_target && target < self.num_classes {
                let hit_f = if best_fm_c == target { 1.0_f32 } else { 0.0_f32 };
                let _ = total_set(&mut self.frame_acc_ema, m, fa + 0.02 * (hit_f - fa));

                let vis = total_get_copy(&self.proto_visits, base_m + target, 0.0);
                let tgt_off = (base_m + target) * FRAC_MAX_COLS;

                // Lazy prototype initialization on first observation of class (0 oracles)
                if vis == 0.0 && (lr_head > 0.0 || lr_rot > 0.0) {
                    let _ = total_set(&mut self.proto_visits, base_m + target, 1.0);
                    for col in 0..FRAC_MAX_COLS {
                        let mut uc = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                        normalize7_nonzero(&mut uc);
                        let _ = total_set(&mut self.proto, tgt_off + col, uc);
                    }
                    if self.cfg.enable_plasticity_revival {
                        let sc = total_get_copy(&self.seen_class_count, m, 0).saturating_add(1);
                        let _ = total_set(&mut self.seen_class_count, m, sc);
                        let q_ep = total_get_copy(&self.quiet_eps, m, 0);
                        let _ = total_set(&mut self.quiet_eps, m, 0);
                        let mut win = total_get_copy(&self.revival_window_eps, m, 0);
                        let mut wn = total_get_copy(&self.window_novel_count, m, 0);
                        // Arm a zero-oracle continual-shift revival window ONLY after a genuine quiet
                        // consolidation plateau (`>= 150` quiet eps with 0 unseen classes), and fire
                        // a SINGLE bounded soft relaxation (`keep_opt = 0.50`, `keep_vis = 0.55`) per
                        // transition burst (`wn == 2`, `H6` fix — never compounding `0.85^59` wipes!).
                        if win == 0 && q_ep >= 150 {
                            win = 100;
                            wn = 1;
                            let _ = total_set(&mut self.revival_window_eps, m, win);
                            let _ = total_set(&mut self.window_novel_count, m, wn);
                        } else if win > 0 {
                            win = 100; // keep refractory window alive while rest of burst streams in
                            wn = wn.saturating_add(1);
                            let _ = total_set(&mut self.revival_window_eps, m, win);
                            let _ = total_set(&mut self.window_novel_count, m, wn);
                            if wn == 2 {
                                let le = total_get_copy(&self.local_eps, m, 0);
                                let _ = total_set(&mut self.local_eps, m, le >> 2);
                                let fa_now =
                                    sanitize_f32(total_get_copy(&self.frame_acc_ema, m, 0.05) * 0.90);
                                let _ = total_set(&mut self.frame_acc_ema, m, fa_now);
                                let old_pk = total_get_copy(&self.peak_acc_ema, m, 0.0);
                                let _ = total_set(&mut self.peak_acc_ema, m, old_pk.min(fa_now));
                                self.apply_frame_plasticity_revival(m, 0.50, 0.55, target, true);
                                self.plasticity_revivals = self.plasticity_revivals.saturating_add(1);
                            }
                        }
                    }
                    continue;
                }

                // Error-spike Local Plasticity Revival (handles genuine rule collapse on reused class IDs)
                if self.cfg.enable_plasticity_revival && lr_rot > 0.0 {
                    let fa_now = total_get_copy(&self.frame_acc_ema, m, 0.05);
                    let old_pk = total_get_copy(&self.peak_acc_ema, m, 0.0);
                    let new_pk = if fa_now > old_pk {
                        sanitize_f32(old_pk + 0.02 * (fa_now - old_pk))
                    } else {
                        sanitize_f32(old_pk * 0.9999)
                    };
                    let _ = total_set(&mut self.peak_acc_ema, m, new_pk);
                    let cur_le = total_get_copy(&self.local_eps, m, 0);
                    if new_pk > 0.88 && fa_now + 0.55 < new_pk && cur_le >= 150 {
                        let _ = total_set(&mut self.local_eps, m, 0);
                        let _ = total_set(&mut self.peak_acc_ema, m, fa_now);
                        self.apply_frame_plasticity_revival(m, 0.50, 0.50, usize::MAX, true);
                        self.plasticity_revivals = self.plasticity_revivals.saturating_add(1);
                    }
                }

                rational_probs_p4_into(&self.frame_logits, &mut self.frame_probs, &mut self.frame_psi);
                fill_p4_logprob_grads(
                    &self.frame_logits,
                    &self.frame_probs,
                    &self.frame_psi,
                    target,
                    &mut self.lerrs,
                );

                let mut grad_cols_ce = zero_cols;
                let mut g_alpha_eff = [0.0_f32; FRAC_NUM_GATES];
                let mod_w = (solo_mix + comb_mix * wm).max(0.25);

                // A. Pure Cross-Entropy gradients (used for BOTH rotation generators AND continuous gates u_k!)
                for c in 0..self.num_classes {
                    let ec = total_get_copy(&self.lerrs, c, 0.0);
                    if ec.abs() < 1.0e-4 && c != target {
                        continue;
                    }
                    let p_off = (base_m + c) * FRAC_MAX_COLS;
                    let w_ec = mod_w * eff_scale * ec;
                    for col in 0..FRAC_MAX_COLS {
                        let c_w = total_get_copy(&cw, col, 0.0);
                        let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                        let pr = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);

                        // Exact direct derivative through column readout weights (`col = 2, 3`)
                        if col == 2 || col == 3 {
                            let j = col - 2;
                            let cur_ga = total_get_copy(&g_alpha_eff, j, 0.0);
                            let _ = total_set(
                                &mut g_alpha_eff,
                                j,
                                cur_ga + w_ec * dot7_plain(&u, &pr),
                            );
                        }
                        if c_w <= 0.0 {
                            continue;
                        }
                        let wc_ec = w_ec * c_w;
                        let mut gu = total_get_copy(&grad_cols_ce, col, [0.0; FRAC_STATE_DIM]);
                        for i in 0..FRAC_STATE_DIM {
                            let g0 = total_get_copy(&gu, i, 0.0);
                            let _ = total_set(&mut gu, i, g0 + wc_ec * total_get_copy(&pr, i, 0.0));
                        }
                        let _ = total_set(&mut grad_cols_ce, col, gu);
                    }
                }

                // Generator gradient starts from CE + base higher-d hyperspherical prototype center pull
                // (`lambda_orb`, matching v0.5.1 `proto_center_beta`, smoothly faded to 0 for `d_eff <= 2.15`
                // so 2D cyclic/dihedral groups have ZERO lagging prototype drag on L=500 angles!).
                // Kept strictly separate from `grad_cols_ce` so continuous gates `u_k` see ONLY pure CE!
                let mut grad_cols = grad_cols_ce;
                let orb_dim_gate = ((dm - 2.15) * 2.5).clamp(0.0, 1.0);
                if lr_rot > 0.0 && self.cfg.lambda_orb > 0.0 && orb_dim_gate > 0.0 && vis >= 3.0 && fa > 0.25 {
                    let vis_gate = total_div_f32(vis, vis + 6.0, 0.0);
                    let acc_gate = ((fa - 0.25) * 2.0).clamp(0.0, 1.0);
                    let c_eff = sanitize_f32(self.cfg.lambda_orb * orb_dim_gate * vis_gate * acc_gate * mod_w);
                    for col in 0..FRAC_MAX_COLS {
                        let c_w = total_get_copy(&cw, col, 0.0);
                        if c_w <= 0.0 {
                            continue;
                        }
                        let tp = total_get_copy(&self.proto, tgt_off + col, [0.0; FRAC_STATE_DIM]);
                        if norm7_sq(&tp) <= 0.25 {
                            continue;
                        }
                        let uc = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                        let mut gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                        let sc = c_eff * c_w;
                        for i in 0..FRAC_STATE_DIM {
                            let diff = total_get_copy(&tp, i, 0.0) - total_get_copy(&uc, i, 0.0);
                            let g0 = total_get_copy(&gu, i, 0.0);
                            let _ = total_set(&mut gu, i, sanitize_f32(g0 + sc * diff));
                        }
                        let _ = total_set(&mut grad_cols, col, gu);
                    }
                }

                // B. Exact Within-Episode Holonomy Subword-BPTT (`enable_cycle_consistency`, `C6` fix):
                //    Under the faithful finite-group homomorphism assumption, `y_t == y_tau => Q(g_{tau+1}..g_t) = I`.
                //    Uses the exact contiguous 32-step circular ring buffer (never drops intermediate steps at `ep_len > 32`!).
                //    Gated by `fa > 0.55` so it NEVER fires on Label-Shuffle (`fa ~ 0.01`) or before CE separates classes.
                if !self.hol_grads.is_empty() {
                    self.hol_grads.fill(0.0);
                }
                if self.cfg.enable_cycle_consistency
                    && lr_rot > 0.0
                    && self.cfg.lambda_cyc > 0.0
                    && fa > 0.55
                    && cyc_last != usize::MAX
                {
                    let acc_gate = ((fa - 0.55) * 3.0).clamp(0.0, 1.0);
                    let taus = [cyc_last, cyc_first];
                    let n_taus = if cyc_first != cyc_last && cyc_first != usize::MAX {
                        2usize
                    } else {
                        1usize
                    };
                    let base_w = sanitize_f32(
                        self.cfg.lambda_cyc * acc_gate * mod_w * total_div_f32(1.0, n_taus as f32, 1.0),
                    );
                    let mut loop_word = [0usize; FRAC_EP_HIST + 1];
                    for ti in 0..n_taus {
                        let tau = total_get_copy(&taus, ti, 0);
                        let mut lw = 0usize;
                        let mut idx = tau.saturating_add(1);
                        while idx < self.ep_len && lw < FRAC_EP_HIST {
                            let slot = idx & (FRAC_EP_HIST - 1);
                            let _ = total_set(&mut loop_word, lw, total_get_copy(&self.ep_gens, slot, 0));
                            lw += 1;
                            idx += 1;
                        }
                        if lw < FRAC_EP_HIST + 1 {
                            let _ = total_set(&mut loop_word, lw, g);
                            lw += 1;
                        }
                        if lw > 0 {
                            let sc_w = sanitize_f32(base_w * total_div_f32(1.0, lw as f32, 1.0));
                            if let Some(w_slice) = loop_word.get(0..lw) {
                                let mut hol_tmp = core::mem::take(&mut self.hol_grads);
                                let _ = self.accumulate_holonomy_loop_grads(m, w_slice, sc_w, &mut hol_tmp);
                                self.hol_grads = hol_tmp;
                            }
                        }
                    }
                }

                // C. Cross-entropy prototype separation + target EMA pull + nearest-neighbor repulsion
                if lr_head > 0.0 {
                    for c in 0..self.num_classes {
                        let ec = total_get_copy(&self.lerrs, c, 0.0);
                        if ec.abs() < 1.0e-4 && c != target {
                            continue;
                        }
                        if c != target && total_get_copy(&self.proto_visits, base_m + c, 0.0) == 0.0 {
                            continue;
                        }
                        let st_ce = (lr_head * eff_scale * ec).clamp(-0.25, 0.25);
                        if st_ce.abs() <= 1.0e-6 {
                            continue;
                        }
                        let p_off = (base_m + c) * FRAC_MAX_COLS;
                        for col in 0..FRAC_MAX_COLS {
                            let mut pr_vec = total_get_copy(&self.proto, p_off + col, [0.0; FRAC_STATE_DIM]);
                            if norm7_sq(&pr_vec) <= 1.0e-6 {
                                continue;
                            }
                            let uc = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                            for i in 0..FRAC_STATE_DIM {
                                let pv = total_get_copy(&pr_vec, i, 0.0);
                                let uv = total_get_copy(&uc, i, 0.0);
                                let _ = total_set(&mut pr_vec, i, pv + st_ce * uv);
                            }
                            normalize7_nonzero(&mut pr_vec);
                            let _ = total_set(&mut self.proto, p_off + col, pr_vec);
                        }
                    }
                }

                let _ = total_set(&mut self.proto_visits, base_m + target, vis + 1.0);
                let alpha_vis = total_div_unit_shifted_f32(0.32, 0.02 * vis).max(0.004);
                for col in 0..FRAC_MAX_COLS {
                    let mut tp = total_get_copy(&self.proto, tgt_off + col, [0.0; FRAC_STATE_DIM]);
                    let uc = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                    for i in 0..FRAC_STATE_DIM {
                        let pv = total_get_copy(&tp, i, 0.0);
                        let uv = total_get_copy(&uc, i, 0.0);
                        let _ = total_set(&mut tp, i, pv + alpha_vis * (uv - pv));
                    }
                    normalize7_nonzero(&mut tp);
                    let _ = total_set(&mut self.proto, tgt_off + col, tp);
                }

                // Nearest-neighbor prototype repulsion
                let [cw0, cw1, cw2, cw3, cw4] = cw;
                let sum_cw = (cw0 + cw1 + cw2 + cw3 + cw4).max(1.0);
                let inv_cw = total_div_f32(1.0, sum_cw, 0.25);
                let mut best_sim = -2.0_f32;
                let mut best_c = target;
                let mut found_other = false;
                for c in 0..self.num_classes {
                    if c == target || total_get_copy(&self.proto_visits, base_m + c, 0.0) == 0.0 {
                        continue;
                    }
                    let c_off = (base_m + c) * FRAC_MAX_COLS;
                    let mut s_dot = 0.0_f32;
                    for col in 0..FRAC_MAX_COLS {
                        let c_w = total_get_copy(&cw, col, 0.0);
                        if c_w <= 0.0 {
                            continue;
                        }
                        let pt = total_get_copy(&self.proto, tgt_off + col, [0.0; FRAC_STATE_DIM]);
                        let pc = total_get_copy(&self.proto, c_off + col, [0.0; FRAC_STATE_DIM]);
                        s_dot += c_w * dot7_plain(&pt, &pc);
                    }
                    let sim = s_dot * inv_cw;
                    if !found_other || sim > best_sim {
                        best_sim = sim;
                        best_c = c;
                        found_other = true;
                    }
                }
                if found_other && best_sim > self.cfg.proto_rep_mu && lr_head > 0.0 {
                    let excess =
                        total_div_f32(best_sim - self.cfg.proto_rep_mu, 1.0 - self.cfg.proto_rep_mu, 0.0);
                    let step_rep = (self.cfg.proto_rep_lr * lr_head * 20.0 * excess).clamp(0.0, 0.08);
                    let c_off = (base_m + best_c) * FRAC_MAX_COLS;
                    for col in 0..FRAC_MAX_COLS {
                        let mut pt = total_get_copy(&self.proto, tgt_off + col, [0.0; FRAC_STATE_DIM]);
                        let mut pc = total_get_copy(&self.proto, c_off + col, [0.0; FRAC_STATE_DIM]);
                        for i in 0..FRAC_STATE_DIM {
                            let wti = total_get_copy(&pt, i, 0.0);
                            let wci = total_get_copy(&pc, i, 0.0);
                            let _ = total_set(&mut pt, i, wti - step_rep * wci);
                            let _ = total_set(&mut pc, i, wci - step_rep * wti);
                        }
                        normalize7_nonzero(&mut pt);
                        normalize7_nonzero(&mut pc);
                        let _ = total_set(&mut self.proto, tgt_off + col, pt);
                        let _ = total_set(&mut self.proto, c_off + col, pc);
                    }
                }

                // D. Update channel generators (`S^3` quat retraction + Givens planes + parity vector + beta)
                if lr_rot > 0.0 {
                    let active_d = active_dim_from_weights(&axis_w);
                    let n_act_pl = (active_d * (active_d - 1)) >> 1;
                    for gx in 0..self.num_inputs {
                        let ch_x = m * self.num_inputs + gx;
                        let rms_base = ch_x * FRAC_PARAMS_PER_CH;
                        let hol_base = gx * FRAC_PARAMS_PER_CH;

                        // D1. Gauge-proof factorized SO(3) retraction `[w_z, z_z, v_x, v_y]` (when enabled)
                        if use_quat {
                            let mut delta_step = [0.0_f32; 3];
                            for a in 0..3usize {
                                let mut gp = total_get_copy(&self.hol_grads, hol_base + a, 0.0);
                                for col in 0..FRAC_MAX_COLS {
                                    if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                                        continue;
                                    }
                                    let sb = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx)
                                        * FRAC_PARAMS_PER_CH;
                                    let sv = total_get_copy(&self.sens, sb + a, [0.0; FRAC_STATE_DIM]);
                                    let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                                    gp += dot7_plain(&gu, &sv);
                                }
                                gp = gp.clamp(-4.0, 4.0);
                                let old_m = total_get_copy(&self.m_theta, rms_base + a, 0.0);
                                let new_m = 0.80 * old_m + 0.20 * gp;
                                let _ = total_set(&mut self.m_theta, rms_base + a, new_m);
                                let old_rms = total_get_copy(&self.rms_theta, rms_base + a, 0.04);
                                let new_rms = 0.99 * old_rms + 0.01 * gp * gp;
                                let _ = total_set(&mut self.rms_theta, rms_base + a, new_rms);
                                // Half-step scale `0.5 * lr_rot` matches Givens `2*t` vs Quat `4*delta` angular speed!
                                let lr_q = 0.5 * lr_rot;
                                let mut st = (lr_q * new_m * inv_sqrt_newton_2step_f32(new_rms + 0.006))
                                    .clamp(-2.0 * lr_q, 2.0 * lr_q);
                                if a < 2 && aw2 <= 1e-6 {
                                    st = 0.0;
                                }
                                let _ = total_set(&mut delta_step, a, st);
                            }
                            let p_old = total_get_copy(&self.quats, ch_x, [1.0, 0.0, 0.0, 0.0]);
                            let p_new = quat_factorized_retract(p_old, delta_step);
                            let _ = total_set(&mut self.quats, ch_x, p_new);
                        }

                        // D2. Active Givens planes `start_plane..n_act_pl`
                        let start_pl = if use_quat { 3usize } else { 0usize };
                        let mut pl = total_get_copy(&self.planes, ch_x, [0.0; FRAC_MAX_PLANES]);
                        for k in start_pl..n_act_pl {
                            let (_p, q_ax) = frac_plane_pair_at(k);
                            let a_q = total_get_copy(&axis_w, q_ax, 0.0);
                            if a_q <= 1e-6 {
                                continue;
                            }
                            let mut gp = total_get_copy(&self.hol_grads, hol_base + k, 0.0);
                            for col in 0..FRAC_MAX_COLS {
                                if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                                    continue;
                                }
                                let sb = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx)
                                    * FRAC_PARAMS_PER_CH;
                                let sv = total_get_copy(&self.sens, sb + k, [0.0; FRAC_STATE_DIM]);
                                let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                                gp += dot7_plain(&gu, &sv);
                            }
                            gp = gp.clamp(-4.0, 4.0);
                            let old_m = total_get_copy(&self.m_theta, rms_base + k, 0.0);
                            let new_m = 0.80 * old_m + 0.20 * gp;
                            let _ = total_set(&mut self.m_theta, rms_base + k, new_m);
                            let old_rms = total_get_copy(&self.rms_theta, rms_base + k, 0.04);
                            let new_rms = 0.99 * old_rms + 0.01 * gp * gp;
                            let _ = total_set(&mut self.rms_theta, rms_base + k, new_rms);
                            let raw_step = lr_rot * new_m * inv_sqrt_newton_2step_f32(new_rms + 0.006);
                            let step = raw_step.clamp(-2.5 * lr_rot, 2.5 * lr_rot);
                            let cur_t = total_get_copy(&pl, k, 0.0);
                            let _ = total_set(&mut pl, k, (cur_t + step).clamp(-12.0, 12.0));
                        }
                        let _ = total_set(&mut self.planes, ch_x, pl);

                        // D3. Parity reflection axis vector `h_vec`
                        let mut hv = total_get_copy(&self.h_vec, ch_x, [0.0; FRAC_D_MAX]);
                        for a in 0..active_d {
                            if total_get_copy(&axis_w, a, 0.0) <= 1e-6 {
                                continue;
                            }
                            let p_idx = FRAC_MAX_PLANES + a;
                            let mut gp = total_get_copy(&self.hol_grads, hol_base + p_idx, 0.0);
                            for col in 0..FRAC_MAX_COLS {
                                if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                                    continue;
                                }
                                let sb = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx)
                                    * FRAC_PARAMS_PER_CH;
                                let sv = total_get_copy(&self.sens, sb + p_idx, [0.0; FRAC_STATE_DIM]);
                                let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                                gp += dot7_plain(&gu, &sv);
                            }
                            gp = gp.clamp(-4.0, 4.0);
                            let old_m = total_get_copy(&self.m_theta, rms_base + p_idx, 0.0);
                            let new_m = 0.80 * old_m + 0.20 * gp;
                            let _ = total_set(&mut self.m_theta, rms_base + p_idx, new_m);
                            let old_rms = total_get_copy(&self.rms_theta, rms_base + p_idx, 0.04);
                            let new_rms = 0.99 * old_rms + 0.01 * gp * gp;
                            let _ = total_set(&mut self.rms_theta, rms_base + p_idx, new_rms);
                            let cur_v = total_get_copy(&hv, a, 0.0);
                            let step = (lr_rot * new_m * inv_sqrt_newton_2step_f32(new_rms + 0.01))
                                .clamp(-2.5 * lr_rot, 2.5 * lr_rot);
                            let _ = total_set(&mut hv, a, (cur_v + step).clamp(-2.0, 2.0));
                        }
                        let mut h_n2 = 0.0_f32;
                        for a in 0..FRAC_D_MAX {
                            let v = total_get_copy(&hv, a, 0.0);
                            h_n2 += v * v;
                        }
                        if h_n2 > 1e-12 {
                            let inv_h = inv_sqrt_newton_2step_f32(h_n2);
                            for a in 0..FRAC_D_MAX {
                                let v = total_get_copy(&hv, a, 0.0);
                                let _ = total_set(&mut hv, a, v * inv_h);
                            }
                        }
                        let _ = total_set(&mut self.h_vec, ch_x, hv);

                        // D4. Parity angle `beta` (`0.25 * lr_rot` + double-well `lambda_par`)
                        let b_idx = FRAC_MAX_PLANES + FRAC_D_MAX;
                        let mut gb = total_get_copy(&self.hol_grads, hol_base + b_idx, 0.0);
                        for col in 0..FRAC_MAX_COLS {
                            if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                                continue;
                            }
                            let sb = ((m * FRAC_MAX_COLS + col) * self.num_inputs + gx)
                                * FRAC_PARAMS_PER_CH;
                            let sv = total_get_copy(&self.sens, sb + b_idx, [0.0; FRAC_STATE_DIM]);
                            let gu = total_get_copy(&grad_cols, col, [0.0; FRAC_STATE_DIM]);
                            gb += dot7_plain(&gu, &sv);
                        }
                        let cur_p = total_get_copy(&self.betas, ch_x, 0.41421356);
                        let (cp_x, sp_x, d1_x) = parity_rot_params(cur_p);
                        let apply_par_reg = !self.cfg.enable_plasticity_revival
                            || (total_get_copy(&self.seen_gens, gx, 0u8) != 0);
                        let reg_grad = if apply_par_reg {
                            -8.0 * self.cfg.lambda_par * par_warmup * sp_x * cp_x * d1_x
                        } else {
                            0.0
                        };
                        let tot_gb = (gb + reg_grad).clamp(-4.0, 4.0);
                        let old_mb = total_get_copy(&self.m_theta, rms_base + b_idx, 0.0);
                        let new_mb = 0.80 * old_mb + 0.20 * tot_gb;
                        let _ = total_set(&mut self.m_theta, rms_base + b_idx, new_mb);
                        let old_rms = total_get_copy(&self.rms_theta, rms_base + b_idx, 0.04);
                        let new_rms = 0.99 * old_rms + 0.01 * tot_gb * tot_gb;
                        let _ = total_set(&mut self.rms_theta, rms_base + b_idx, new_rms);
                        let lr_par = 0.25 * lr_rot;
                        let step_b = (lr_par * new_mb * inv_sqrt_newton_2step_f32(new_rms + 0.01))
                            .clamp(-2.5 * lr_par, 2.5 * lr_par);
                        let _ = total_set(&mut self.betas, ch_x, (cur_p + step_b).clamp(-0.08, 1.08));
                    }

                    // D5. Continuous bidirectional axis-gate update `u_k` (`d_eff ↑` and `d_eff ↓`)
                    // Uses strictly PURE Cross-Entropy `grad_cols_ce` (NEVER collapsed by cycle-consistency!)
                    if !self.cfg.freeze_gates {
                        for j in 0..FRAC_NUM_GATES {
                            let mut ga = total_get_copy(&g_alpha_eff, j, 0.0);
                            for col in 0..FRAC_MAX_COLS {
                                if total_get_copy(&cw, col, 0.0) <= 1e-6 {
                                    continue;
                                }
                                let sa_idx = (m * FRAC_MAX_COLS + col) * FRAC_NUM_GATES + j;
                                let sv = total_get_copy(&self.sens_alpha, sa_idx, [0.0; FRAC_STATE_DIM]);
                                let gu = total_get_copy(&grad_cols_ce, col, [0.0; FRAC_STATE_DIM]);
                                ga += dot7_plain(&gu, &sv);
                            }
                            let _ = total_set(&mut g_alpha_eff, j, ga);
                        }
                        let g_raw = cascade_backprop(
                            &raw_a,
                            &g_alpha_eff,
                            md,
                            self.cfg.enable_cascade_gates,
                        );
                        let mut gu_cur = u_g;
                        let mut mu_cur = total_get_copy(&self.m_gate_u, m, [0.0; FRAC_NUM_GATES]);
                        let mut ru_cur = total_get_copy(&self.rms_gate_u, m, [0.04; FRAC_NUM_GATES]);
                        let lr_u = sanitize_f32(lr_rot * self.cfg.lr_gate_mult);
                        // Gentle L1 warmup over first 80 local episodes so prototypes bootstrap before pruning bites
                        let l1_warm = total_div_f32(ep_age as f32, 80.0, 1.0).min(1.0);

                        for j in 0..FRAC_NUM_GATES {
                            if j + 2 >= md {
                                let _ = total_set(&mut gu_cur, j, 0.0);
                                continue;
                            }
                            // Redescending outlier rejection (`|g| > 4.0 -> 0.0`) for the robust SNR gate
                            // location estimator `new_m` (prevents rare random-label alignment spikes from
                            // falsely opening axes on Label-Shuffle).
                            let g_task = sanitize_bounded_f32(
                                total_get_copy(&g_raw, j, 0.0) * total_get_copy(&d_raw, j, 0.0),
                                4.0,
                            );
                            let old_m = total_get_copy(&mu_cur, j, 0.0);
                            let new_m = sanitize_f32(0.96 * old_m + 0.04 * g_task);
                            let _ = total_set(&mut mu_cur, j, new_m);
                            let old_r = total_get_copy(&ru_cur, j, 0.04);
                            let new_r = sanitize_f32(0.99 * old_r + 0.01 * g_task * g_task);
                            let _ = total_set(&mut ru_cur, j, new_r);

                            // Balanced noise-floor-damped SNR (`+ 0.02`): suppresses converged-2D noise
                            // while preserving full growth signal on higher-d groups (`A_4, S_4, A_5, S_5, Q_8`).
                            let norm_signal = new_m * inv_sqrt_newton_2step_f32(new_r + 0.02);
                            let l1_pen = sanitize_f32(self.cfg.lambda_dim * l1_warm * (1.0 + 0.35 * (j as f32)));
                            let step_u = sanitize_f32(lr_u * (norm_signal - l1_pen))
                                .clamp(-1.5 * lr_u, 1.5 * lr_u);
                            let old_u = total_get_copy(&gu_cur, j, 0.0);
                            let _ = total_set(&mut gu_cur, j, sanitize_f32(old_u + step_u).clamp(0.0, 1.0));
                        }

                        // H1 Fix: Zero-oracle hyperplane saddle-escape micro-probe when a converged lower-d
                        // frame drops in accuracy or stalls at partial subspace capacity with frontier u_j == 0.
                        // Never fires on converged C_5 (`fa >= 0.82`) or Label-Shuffle (`fa ~ 1/nc`, `peak <= 0.70`).
                        let old_pk_f = total_get_copy(&self.frame_peak_acc, m, 0.0);
                        let new_pk_f = if fa > old_pk_f {
                            sanitize_f32(old_pk_f + 0.05 * (fa - old_pk_f))
                        } else {
                            old_pk_f
                        };
                        let _ = total_set(&mut self.frame_peak_acc, m, new_pk_f);
                        let cool_m = total_get_copy(&self.saddle_cooldown, m, 0);
                        if cool_m == 0 && ep_age >= 15 {
                            let chance = total_div_f32(1.0, self.num_classes as f32, 0.05);
                            let post_plateau_drop = new_pk_f > 0.75 && fa < new_pk_f - 0.18 && fa < 0.72;
                            let stalled_partial_cap = ep_age >= 120 && fa > (2.5 * chance).min(0.60).max(0.18) && fa < 0.80;
                            if post_plateau_drop || stalled_partial_cap {
                                for j in 0..FRAC_NUM_GATES {
                                    if j + 2 >= md {
                                        break;
                                    }
                                    let prev_open = j == 0 || total_get_copy(&raw_a, j - 1, 0.0) >= 0.85;
                                    let cur_u = total_get_copy(&gu_cur, j, 0.0);
                                    let cur_r = total_get_copy(&ru_cur, j, 0.04);
                                    if prev_open && cur_u < 1e-4 && (post_plateau_drop || cur_r < 0.06) {
                                        let _ = total_set(&mut gu_cur, j, 0.14_f32);
                                        let _ = total_set(&mut mu_cur, j, 0.0_f32);
                                        let _ = total_set(&mut ru_cur, j, 0.04_f32);
                                        let probes = total_get_copy(&self.saddle_probes, m, 0).saturating_add(1);
                                        let _ = total_set(&mut self.saddle_probes, m, probes);
                                        let sh = probes.min(5);
                                        let next_cool = (32usize << sh).min(1024);
                                        let _ = total_set(&mut self.saddle_cooldown, m, next_cool);
                                        let _ = total_set(&mut self.frame_peak_acc, m, fa);
                                        break;
                                    }
                                }
                            }
                        }

                        let _ = total_set(&mut self.gate_u, m, gu_cur);
                        let _ = total_set(&mut self.m_gate_u, m, mu_cur);
                        let _ = total_set(&mut self.rms_gate_u, m, ru_cur);
                    }

                    // D6. Non-Abelian commutator symmetry-breaking nudge (for both Givens & Factorized Quat!)
                    if self.num_inputs >= 2 && self.cfg.comm_w > 0.0 {
                        let nxt = if g + 1 < self.num_inputs { g + 1 } else { 0 };
                        let ch_a = m * self.num_inputs + g;
                        let ch_b = m * self.num_inputs + nxt;
                        if use_quat {
                            let pa = total_get_copy(&self.quats, ch_a, [1.0, 0.0, 0.0, 0.0]);
                            let pb = total_get_copy(&self.quats, ch_b, [1.0, 0.0, 0.0, 0.0]);
                            let [aw, ax, ay, az] = quat_gate_alpha2(pa, aw2);
                            let [bw, bx, by, bz] = quat_gate_alpha2(pb, aw2);
                            let dot_q = (aw * bw + ax * bx + ay * by + az * bz).abs();
                            if dot_q > 0.985 {
                                let sgn = if (g & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                                let nud = sgn * lr_rot * self.cfg.comm_w * 0.5;
                                let d_nud = if aw2 > 0.05 { [nud, 0.0, nud] } else { [0.0, 0.0, nud] };
                                let p_new = quat_factorized_retract(pa, d_nud);
                                let _ = total_set(&mut self.quats, ch_a, p_new);
                            }
                        } else {
                            let pla = total_get_copy(&self.planes, ch_a, [0.0; FRAC_MAX_PLANES]);
                            let plb = total_get_copy(&self.planes, ch_b, [0.0; FRAC_MAX_PLANES]);
                            let mut sum_sq_diff = 0.0_f32;
                            for k in 0..FRAC_MAX_PLANES {
                                let (_p, q_ax) = frac_plane_pair_at(k);
                                if total_get_copy(&axis_w, q_ax, 0.0) <= 0.05 {
                                    continue;
                                }
                                let diff = total_get_copy(&pla, k, 0.0) - total_get_copy(&plb, k, 0.0);
                                sum_sq_diff += diff * diff;
                            }
                            if sum_sq_diff < 0.04 {
                                let mut pla_mod = pla;
                                let k0 = total_rem_usize(g, 3, 0);
                                let v0 = total_get_copy(&pla_mod, k0, 0.0);
                                let nudge = if v0 >= 0.0 {
                                    lr_rot * self.cfg.comm_w
                                } else {
                                    -lr_rot * self.cfg.comm_w
                                };
                                let _ = total_set(&mut pla_mod, k0, (v0 + nudge).clamp(-12.0, 12.0));
                                let _ = total_set(&mut self.planes, ch_a, pla_mod);
                            }
                        }
                    }
                }
            }
        }

        // Record current step in exact 32-step circular ring buffer (AFTER loop-closure check, `C6` fix)
        if self.cfg.enable_cycle_consistency {
            let slot = self.ep_len & (FRAC_EP_HIST - 1);
            let rec_t = if has_target && target < self.num_classes {
                target
            } else {
                usize::MAX
            };
            let _ = total_set(&mut self.ep_targets, slot, rec_t);
            let _ = total_set(&mut self.ep_gens, slot, g);
            self.ep_len = self.ep_len.saturating_add(1);
        }

        let mut pred = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for c in 0..self.num_classes {
            let l = total_get_copy(&self.comb_logits, c, 0.0);
            if c == 0 || l > best_l {
                best_l = l;
                pred = c;
            }
        }
        pred
    }

    /// Exports hyperspherical prototypes to compact `Q1.14` (`[i16; 7]`, 2x RAM compression, Lean 4 `step132`).
    pub fn export_proto_q14(&self) -> Vec<[i16; FRAC_STATE_DIM]> {
        let mut out = vec![[0i16; FRAC_STATE_DIM]; self.proto.len()];
        for (idx, p) in self.proto.iter().enumerate() {
            let mut qv = [0i16; FRAC_STATE_DIM];
            for i in 0..FRAC_STATE_DIM {
                let v = total_get_copy(p, i, 0.0).clamp(-1.0, 1.0);
                let q = (v * 16384.0_f32).round().clamp(-16384.0, 16384.0) as i16;
                let _ = total_set(&mut qv, i, q);
            }
            let _ = total_set(&mut out, idx, qv);
        }
        out
    }

    /// Pure `&self` k-ahead read-only inference on `Q1.14` prototypes (0 heap allocs).
    pub fn predict_k_ahead_q14_readonly(
        &self,
        inputs: &[&[f32]],
        proto_q14: &[[i16; FRAC_STATE_DIM]],
    ) -> usize {
        let init_cols = init_basis_cols();
        let zero_cols = [[0.0_f32; FRAC_STATE_DIM]; FRAC_MAX_COLS];
        let n_frames = self.frames.min(FRAC_MAX_FRAMES);
        let mut cur = [init_cols; FRAC_MAX_FRAMES];

        let mut frame_axis_w = [[0.0_f32; FRAC_D_MAX]; FRAC_MAX_FRAMES];
        let mut frame_col_w = [[0.0_f32; FRAC_MAX_COLS]; FRAC_MAX_FRAMES];
        for m in 0..n_frames {
            let u_g = total_get_copy(&self.gate_u, m, [0.0; FRAC_NUM_GATES]);
            let (aw, _, _) = eval_axis_gates(&u_g, self.cfg.max_dim, self.cfg.enable_cascade_gates);
            let _ = total_set(&mut frame_axis_w, m, aw);
            let _ = total_set(&mut frame_col_w, m, col_weights(&aw));
        }

        for &x_slice in inputs.iter() {
            let g = self.channel_index_from_input(x_slice);
            for m in 0..n_frames {
                let ch = m * self.num_inputs + g;
                let u_prev_cols = total_get_copy(&cur, m, zero_cols);
                let axis_w = total_get_copy(&frame_axis_w, m, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
                let cw = total_get_copy(&frame_col_w, m, [1.0, 1.0, 0.0, 0.0, 1.0]);
                let pl = total_get_copy(&self.planes, ch, [0.0; FRAC_MAX_PLANES]);
                let q = total_get_copy(&self.quats, ch, [1.0, 0.0, 0.0, 0.0]);
                let hv = total_get_copy(&self.h_vec, ch, [0.0; FRAC_D_MAX]);
                let (vh, _) = gated_parity_vec(&hv, &axis_w);
                let p_rot = total_get_copy(&self.betas, ch, 0.41421356);
                let (c_p, s_p, _) = parity_rot_params(p_rot);
                let op = FracStepOp::build(&pl, q, &axis_w, self.cfg.enable_quat_retraction, false);

                let mut next_cols = zero_cols;
                for col in 0..FRAC_MAX_COLS {
                    let u_prev = total_get_copy(&u_prev_cols, col, [0.0; FRAC_STATE_DIM]);
                    if total_get_copy(&cw, col, 0.0) <= 0.0 {
                        let _ = total_set(&mut next_cols, col, u_prev);
                        continue;
                    }
                    let y = op.apply_spatial(&u_prev);
                    let mut z = apply_unitary_parity(&y, &vh, c_p, s_p);
                    normalize7_nonzero(&mut z);
                    let _ = total_set(&mut next_cols, col, z);
                }
                let _ = total_set(&mut cur, m, next_cols);
            }
        }

        let inv_q14 = 6.103515625e-5_f32;
        // Exact scale parity with `predict_k_ahead_readonly` (`M7` fix)
        let eff_scale = sanitize_f32(self.cfg.proto_scale * FRAC_COL_LOGIT_SCALE * inv_q14);
        let mut best_c = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for c in 0..self.num_classes {
            let mut sum_l = 0.0_f32;
            for m in 0..n_frames {
                let u_cols = total_get_copy(&cur, m, zero_cols);
                let cw = total_get_copy(&frame_col_w, m, [1.0, 1.0, 0.0, 0.0, 1.0]);
                let fa = total_get_copy(&self.frame_acc_ema, m, 0.05);
                let ex = (fa - 0.30).max(0.0);
                let ex2 = ex * ex;
                let wm = 0.02 + ex2 * ex2;
                let p_off = (m * self.num_classes + c) * FRAC_MAX_COLS;
                let mut sum_dot = 0.0_f32;
                for col in 0..FRAC_MAX_COLS {
                    let c_w = total_get_copy(&cw, col, 0.0);
                    if c_w <= 0.0 {
                        continue;
                    }
                    let u = total_get_copy(&u_cols, col, [0.0; FRAC_STATE_DIM]);
                    let [q0, q1, q2, q3, q4, q5, qp] = total_get_copy(proto_q14, p_off + col, [0i16; FRAC_STATE_DIM]);
                    let pr_f = [
                        q0 as f32,
                        q1 as f32,
                        q2 as f32,
                        q3 as f32,
                        q4 as f32,
                        q5 as f32,
                        qp as f32,
                    ];
                    sum_dot += c_w * dot7_plain(&u, &pr_f);
                }
                sum_l += wm * eff_scale * sum_dot;
            }
            if c == 0 || sum_l > best_l {
                best_l = sum_l;
                best_c = c;
            }
        }
        best_c
    }
}

// ============================================================================
// Orthogonal Static Traits: `FaultInjectable` and `XRayTelemetry`
// ============================================================================

#[cfg(feature = "std")]
#[axiom_zero]
impl crate::modular::FaultInjectable for FractionalOdCore {
    fn inject_bit30_seu(&mut self, target: crate::modular::SeuTarget) {
        let flip = |v: &mut f32| {
            // Ensure zero/subnormal values still produce a genuine NaN/huge exponent spike on bit-30 flip
            let base = if !v.is_finite() || v.abs() < 1e-6 { 1.25_f32 } else { *v };
            *v = f32::from_bits(base.to_bits() ^ (1u32 << 30));
        };
        match target {
            crate::modular::SeuTarget::State { slot_idx } => {
                let m = slot_idx.min(self.state.len().saturating_sub(1));
                if let Some(frame) = self.state.get_mut(m) {
                    if let Some(col0) = frame.get_mut(0) {
                        if let Some(v) = col0.get_mut(0) {
                            flip(v);
                        }
                    }
                }
                if let Some(pframe) = self.prev_state.get_mut(m) {
                    if let Some(col0) = pframe.get_mut(0) {
                        if let Some(v) = col0.get_mut(0) {
                            flip(v);
                        }
                    }
                }
                if let Some(cm) = self.cov_ema.get_mut(m) {
                    if let Some(row) = cm.get_mut(0) {
                        if let Some(v) = row.get_mut(0) {
                            flip(v);
                        }
                    }
                }
            }
            crate::modular::SeuTarget::Weights { bank_idx } => {
                let ch = bank_idx.min(self.planes.len().saturating_sub(1));
                if let Some(pl) = self.planes.get_mut(ch) {
                    if let Some(v) = pl.get_mut(0) {
                        flip(v);
                    }
                }
                if let Some(q) = self.quats.get_mut(ch) {
                    if let Some(v) = q.get_mut(0) {
                        flip(v);
                    }
                }
                if let Some(hv) = self.h_vec.get_mut(ch) {
                    if let Some(v) = hv.get_mut(0) {
                        flip(v);
                    }
                }
                if let Some(gu) = self.gate_u.get_mut(0) {
                    if let Some(v) = gu.get_mut(0) {
                        flip(v);
                    }
                }
                if let Some(b) = self.betas.get_mut(ch) {
                    flip(b);
                }
                if let Some(pr) = self.proto.get_mut(0) {
                    if let Some(v) = pr.get_mut(0) {
                        flip(v);
                    }
                }
            }
            crate::modular::SeuTarget::StateAndWeights { bank_idx, slot_idx } => {
                self.inject_bit30_seu(crate::modular::SeuTarget::State { slot_idx });
                self.inject_bit30_seu(crate::modular::SeuTarget::Weights { bank_idx });
            }
        }
    }

    fn scrub_all_seu(&mut self) -> u64 {
        let mut faults = 0u64;
        let init_cols = init_basis_cols();
        for frame in self.state.iter_mut() {
            for (c_idx, col) in frame.iter_mut().enumerate() {
                let f_c = scrub_slice_seu(col, 4.0, 0.0);
                if f_c > 0 {
                    faults = faults.saturating_add(f_c);
                }
                if norm7_sq(col) <= 1e-18 {
                    *col = total_get_copy(&init_cols, c_idx, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                    if f_c == 0 {
                        faults = faults.saturating_add(1);
                    }
                } else if f_c > 0 {
                    normalize7_nonzero(col);
                }
            }
        }
        for frame in self.prev_state.iter_mut() {
            for (c_idx, col) in frame.iter_mut().enumerate() {
                let f_c = scrub_slice_seu(col, 4.0, 0.0);
                if f_c > 0 {
                    faults = faults.saturating_add(f_c);
                }
                if norm7_sq(col) <= 1e-18 {
                    *col = total_get_copy(&init_cols, c_idx, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                    if f_c == 0 {
                        faults = faults.saturating_add(1);
                    }
                } else if f_c > 0 {
                    normalize7_nonzero(col);
                }
            }
        }
        for gu in self.gate_u.iter_mut() {
            for v in gu.iter_mut() {
                if !v.is_finite() || *v < 0.0 || *v > 1.0 {
                    *v = 0.025;
                    faults = faults.saturating_add(1);
                }
            }
        }
        for mg in self.m_gate_u.iter_mut() {
            faults = faults.saturating_add(scrub_slice_seu(mg, 16.0, 0.0));
        }
        for rg in self.rms_gate_u.iter_mut() {
            for v in rg.iter_mut() {
                if !v.is_finite() || *v < 0.0 || *v > 64.0 {
                    *v = 0.04;
                    faults = faults.saturating_add(1);
                }
            }
        }
        for pl in self.planes.iter_mut() {
            faults = faults.saturating_add(scrub_slice_seu(pl, 12.0, 0.0));
        }
        for q in self.quats.iter_mut() {
            let f_q = scrub_slice_seu(q, 16.0, 0.0);
            let q0 = total_get_copy(q, 0, 0.0);
            let q1 = total_get_copy(q, 1, 0.0);
            let n2 = sanitize_f32(q0 * q0 + q1 * q1);
            if f_q > 0 || n2 <= 1e-18 {
                faults = faults.saturating_add(if f_q > 0 { f_q } else { 1 });
                *q = quat_factorized_renorm(*q);
            }
        }
        for hv in self.h_vec.iter_mut() {
            let f_h = scrub_slice_seu(hv, 4.0, 0.0);
            if f_h > 0 {
                faults = faults.saturating_add(f_h);
            }
            let mut n2 = 0.0_f32;
            for &x in hv.iter() {
                n2 = sanitize_f32(n2 + x * x);
            }
            if n2 <= 1e-18 {
                *hv = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                if f_h == 0 {
                    faults = faults.saturating_add(1);
                }
            } else if f_h > 0 {
                let inv = inv_sqrt_newton_2step_f32(n2);
                for x in hv.iter_mut() {
                    *x = sanitize_f32(*x * inv);
                }
            }
        }
        faults = faults.saturating_add(scrub_slice_seu(&mut self.betas, 4.0, 0.41421356));
        for pr in self.proto.iter_mut() {
            let f_p = scrub_slice_seu(pr, 4.0, 0.0);
            if f_p > 0 {
                faults = faults.saturating_add(f_p);
                if norm7_sq(pr) <= 1e-18 {
                    *pr = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                } else {
                    normalize7_nonzero(pr);
                }
            }
        }
        for v in self.proto_visits.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 1e9 {
                *v = 0.0;
                faults = faults.saturating_add(1);
            }
        }
        for v in self.frame_acc_ema.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 2.0 {
                *v = 0.05;
                faults = faults.saturating_add(1);
            }
        }
        for v in self.frame_peak_acc.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 2.0 {
                *v = 0.0;
                faults = faults.saturating_add(1);
            }
        }
        for s in self.sens.iter_mut() {
            faults = faults.saturating_add(scrub_slice_seu(s, 64.0, 0.0));
        }
        for s in self.sens_alpha.iter_mut() {
            faults = faults.saturating_add(scrub_slice_seu(s, 64.0, 0.0));
        }
        faults = faults.saturating_add(scrub_slice_seu(&mut self.m_theta, 16.0, 0.0));
        for v in self.rms_theta.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 64.0 {
                *v = 0.04;
                faults = faults.saturating_add(1);
            }
        }
        faults = faults.saturating_add(scrub_slice_seu(&mut self.frame_logits, 1024.0, 0.0));
        faults = faults.saturating_add(scrub_slice_seu(&mut self.frame_probs, 2.0, 0.0));
        faults = faults.saturating_add(scrub_slice_seu(&mut self.frame_psi, 64.0, 0.0));
        faults = faults.saturating_add(scrub_slice_seu(&mut self.lerrs, 64.0, 0.0));
        faults = faults.saturating_add(scrub_slice_seu(&mut self.comb_logits, 1024.0, 0.0));
        faults = faults.saturating_add(scrub_slice_seu(&mut self.hol_grads, 1024.0, 0.0));
        for cm in self.cov_ema.iter_mut() {
            for row in cm.iter_mut() {
                faults = faults.saturating_add(scrub_slice_seu(row, 4.0, 0.0));
            }
        }
        for v in self.peak_acc_ema.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 2.0 {
                *v = 0.0;
                faults = faults.saturating_add(1);
            }
        }
        self.seu_faults_scrubbed = self.seu_faults_scrubbed.saturating_add(faults);
        faults
    }

    #[inline]
    fn total_seu_faults(&self) -> u64 {
        self.seu_faults_scrubbed
    }
}

#[cfg(feature = "std")]
#[axiom_zero]
impl crate::modular::XRayTelemetry for FractionalOdCore {
    fn xray_snapshot(&self) -> crate::modular::XRaySnapshot {
        let d_eff = self.effective_dim();
        let r_pr = self.spectral_rank_pr();
        let mut band_e = [0.0_f32; 5];
        if let Some(c0) = self.cov_ema.first() {
            for i in 0..5usize {
                if let Some(row) = c0.get(i) {
                    let _ = total_set(&mut band_e, i, total_get_copy(row, i, 0.0).max(0.0));
                }
            }
        }
        let mut band_g = [1.0_f32; 5];
        if let Some(ug0) = self.gate_u.first() {
            let (aw, _, _) = eval_axis_gates(ug0, self.cfg.max_dim, self.cfg.enable_cascade_gates);
            let [a0, a1, a2, a3, a4, _] = aw;
            let _ = total_set(&mut band_g, 0, a0);
            let _ = total_set(&mut band_g, 1, a1);
            let _ = total_set(&mut band_g, 2, a2);
            let _ = total_set(&mut band_g, 3, a3);
            let _ = total_set(&mut band_g, 4, a4);
        }
        crate::modular::XRaySnapshot {
            active_bank: 0,
            num_banks: 1,
            bank_switches: 0,
            total_episodes: self.total_eps,
            seu_faults_total: self.seu_faults_scrubbed,
            effective_dim: d_eff,
            participation_ratio: r_pr,
            band_energies: band_e,
            band_gates: band_g,
            ph_cusum: 0.0,
            ph_threshold: 0.0,
            lyap_err_ema: 0.0,
            lk_s: [0.5; 3],
            memory_bytes: self.memory_footprint_bytes(),
        }
    }
}
