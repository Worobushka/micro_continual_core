// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Orthogonal static traits and data contracts for `MicroContinualCore v0.6.0` (M1):
//! - `FaultInjectable`: unified Bit-30 State/Weight SEU injection and coercive scrubbing.
//! - `XRayTelemetry` + `XRaySnapshot`: unified read-only telemetry without touching hot steps.
//! - `StepFeedback`: clean separation of `err_sq` (for P4 Lyapunov/LK) and `quality_01` (for Bartlett PH).
//! - `CustomLoss`: zero-alloc rational custom loss contract (`MseLoss`, `HuberLoss`, `AsymmetricScoreLoss`,
//!   `RationalBceLoss`, plus arbitrary user implementations).

use axiom_zero::{axiom_zero, sanitize_f32, total_clamp_f32, total_div_f32, total_get_copy, total_set};

use crate::algebra::rational_sat_and_deriv;

/// Target domain for deterministic Bit-30 Single-Event Upset (SEU) injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeuTarget {
    /// Flip Bit 30 in recurrent state registers (`slot_idx` selects band/slot).
    State { slot_idx: usize },
    /// Flip Bit 30 in weights (backbone + readout head + bank adapters of `bank_idx`).
    Weights { bank_idx: usize },
    /// Flip Bit 30 in both state and weights simultaneously.
    StateAndWeights { bank_idx: usize, slot_idx: usize },
}

/// Unified static contract for deterministic Bit-30 SEU injection and coercive scrubbing
/// across modular `CayleyEngine`, `FractionalOdCore`, and `FixedCayleyCore`.
pub trait FaultInjectable {
    /// Injects a deterministic Bit-30 exponent/magnitude upset in the requested domain.
    fn inject_bit30_seu(&mut self, target: SeuTarget);

    /// Scrubs all states, weights, adapters, heads, and control registers; returns total scrubbed faults.
    fn scrub_all_seu(&mut self) -> u64;

    /// Cumulative number of SEU faults scrubbed since initialization.
    fn total_seu_faults(&self) -> u64;
}

/// Read-only architecture X-Ray telemetry snapshot (unifies `export_arch_xray` and `export_s5_arch_xray`).
#[derive(Clone, Copy, Debug)]
pub struct XRaySnapshot {
    pub active_bank: usize,
    pub num_banks: usize,
    pub bank_switches: usize,
    pub total_episodes: usize,
    pub seu_faults_total: u64,
    /// Effective active dimension (`d_eff` for Adaptive/Fractional O(d); active recurrent rotor dim for CayleyEngine).
    pub effective_dim: f32,
    /// Spectral / band participation ratio `r_PR = (sum e_i)^2 / sum (e_i^2)` (0% `.sqrt()`, 0% SVD).
    pub participation_ratio: f32,
    /// Instantaneous mean-square energies of bands `[skip, B0, B1, B2, NL]`.
    pub band_energies: [f32; 5],
    /// Current rational band gate values `[skip, B0, B1, B2, NL]`.
    pub band_gates: [f32; 5],
    /// Current Bartlett Page-Hinkley CUSUM accumulator of the active bank.
    pub ph_cusum: f32,
    /// Active Bartlett Page-Hinkley drift threshold.
    pub ph_threshold: f32,
    /// P4 Lyapunov error EMA of the active bank.
    pub lyap_err_ema: f32,
    /// P4 Libel-Körner scale state `[actor, critic/reg, rtrl]`.
    pub lk_s: [f32; 3],
    /// Total memory footprint in bytes.
    pub memory_bytes: usize,
}

impl Default for XRaySnapshot {
    fn default() -> Self {
        Self {
            active_bank: 0,
            num_banks: 1,
            bank_switches: 0,
            total_episodes: 0,
            seu_faults_total: 0,
            effective_dim: 0.0,
            participation_ratio: 0.0,
            band_energies: [0.0; 5],
            band_gates: [0.5; 5],
            ph_cusum: 0.0,
            ph_threshold: 0.0,
            lyap_err_ema: 0.25,
            lk_s: [0.5; 3],
            memory_bytes: 0,
        }
    }
}

/// Unified read-only telemetry interface (zero cost on the hot step).
pub trait XRayTelemetry {
    fn xray_snapshot(&self) -> XRaySnapshot;

    #[inline]
    fn xray_band_energies(&self) -> [f32; 5] {
        self.xray_snapshot().band_energies
    }

    #[inline]
    fn xray_effective_dim(&self) -> f32 {
        self.xray_snapshot().effective_dim
    }

    #[inline]
    fn xray_participation_ratio(&self) -> f32 {
        self.xray_snapshot().participation_ratio
    }
}

/// Clean separation of feedback signals passed into `step_backward`:
/// - `err_sq >= 0`: instantaneous squared error / loss magnitude for P4 Lyapunov gate & LK balance.
/// - `quality_01 in [0, 1]`: optional quality score for Bartlett Page-Hinkley drift monitoring (never mixed with error sign!).
/// - `rtrl_lr_scale`: optional multiplier for backbone RTRL step (default `1.0`; e.g. `0.15` for regression).
#[derive(Clone, Copy, Debug)]
pub struct StepFeedback {
    pub err_sq: Option<f32>,
    pub quality_01: Option<f32>,
    pub rtrl_lr_scale: f32,
}

impl Default for StepFeedback {
    fn default() -> Self {
        Self {
            err_sq: None,
            quality_01: None,
            rtrl_lr_scale: 1.0,
        }
    }
}

impl StepFeedback {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            err_sq: None,
            quality_01: None,
            rtrl_lr_scale: 1.0,
        }
    }

    #[inline]
    pub const fn loss_sq(err_sq: f32) -> Self {
        Self {
            err_sq: Some(err_sq),
            quality_01: None,
            rtrl_lr_scale: 1.0,
        }
    }

    #[inline]
    pub const fn with_quality(err_sq: f32, quality_01: f32) -> Self {
        Self {
            err_sq: Some(err_sq),
            quality_01: Some(quality_01),
            rtrl_lr_scale: 1.0,
        }
    }

    #[inline]
    pub const fn with_rtrl_scale(mut self, scale: f32) -> Self {
        self.rtrl_lr_scale = scale;
        self
    }
}

/// Zero-alloc custom loss contract for regression / multi-output / custom objectives.
///
/// Sign convention:
/// - Returns scalar non-negative loss `L(pred, target) >= 0`.
/// - Writes `d_loss_d_pred[k] = dL / d(pred[k])` into `d_loss_d_pred`.
/// - The engine applies gradient DESCENT (`theta <- theta - lr * dL/dtheta`).
pub trait CustomLoss {
    fn loss_and_grad(&self, pred: &[f32], target: &[f32], d_loss_d_pred: &mut [f32]) -> f32;
}

/// Standard Mean Squared Error: `L = 0.5 / K * sum (pred_k - target_k)^2`, `dL/dpred_k = (pred_k - target_k)` (clipped to `[-grad_clip, grad_clip]`).
#[derive(Clone, Copy, Debug)]
pub struct MseLoss {
    pub grad_clip: f32,
}

impl Default for MseLoss {
    fn default() -> Self {
        Self { grad_clip: 2.0 }
    }
}

#[axiom_zero]
impl CustomLoss for MseLoss {
    fn loss_and_grad(&self, pred: &[f32], target: &[f32], d_loss_d_pred: &mut [f32]) -> f32 {
        let k_len = pred.len().min(target.len()).min(d_loss_d_pred.len());
        if k_len == 0 {
            return 0.0;
        }
        let inv_k = total_div_f32(1.0, k_len as f32, 1.0);
        let clip = sanitize_f32(self.grad_clip).clamp(0.1, 64.0);
        let mut sum_sq = 0.0_f32;
        for k in 0..k_len {
            let p = sanitize_f32(total_get_copy(pred, k, 0.0)).clamp(-64.0, 64.0);
            let y = sanitize_f32(total_get_copy(target, k, 0.0)).clamp(-64.0, 64.0);
            let r = total_clamp_f32(p - y, -clip, clip);
            let _ = total_set(d_loss_d_pred, k, sanitize_f32(r * inv_k));
            sum_sq = sanitize_f32(sum_sq + r * r);
        }
        sanitize_f32(0.5 * sum_sq * inv_k)
    }
}

/// Robust Huber loss (100% rational, `#[axiom_zero]`): quadratic for `|r| <= delta`, linear outside.
#[derive(Clone, Copy, Debug)]
pub struct HuberLoss {
    pub delta: f32,
}

impl Default for HuberLoss {
    fn default() -> Self {
        Self { delta: 0.5 }
    }
}

#[axiom_zero]
impl CustomLoss for HuberLoss {
    fn loss_and_grad(&self, pred: &[f32], target: &[f32], d_loss_d_pred: &mut [f32]) -> f32 {
        let k_len = pred.len().min(target.len()).min(d_loss_d_pred.len());
        if k_len == 0 {
            return 0.0;
        }
        let inv_k = total_div_f32(1.0, k_len as f32, 1.0);
        let d = sanitize_f32(self.delta).clamp(1e-3, 32.0);
        let mut total_loss = 0.0_f32;
        for k in 0..k_len {
            let p = sanitize_f32(total_get_copy(pred, k, 0.0)).clamp(-64.0, 64.0);
            let y = sanitize_f32(total_get_copy(target, k, 0.0)).clamp(-64.0, 64.0);
            let r = sanitize_f32(p - y).clamp(-64.0, 64.0);
            let ar = r.abs();
            let (lk, gk) = if ar <= d {
                (0.5 * r * r, r)
            } else {
                let sgn = if r >= 0.0 { d } else { -d };
                (d * (ar - 0.5 * d), sgn)
            };
            let _ = total_set(d_loss_d_pred, k, sanitize_f32(gk * inv_k));
            total_loss = sanitize_f32(total_loss + lk);
        }
        sanitize_f32(total_loss * inv_k)
    }
}

/// Rational Asymmetric Prognostics S-Score Loss (NASA C-MAPSS / PHM08 surrogate, 0% `exp`):
/// Late predictions (`r = pred - target > 0`) incur stronger penalty `w_late * (0.5 r^2 + c_late * 0.25 r^4)`
/// than early predictions (`r < 0`), bounded and strictly convex (`C^2`, 100% `#[axiom_zero]`).
#[derive(Clone, Copy, Debug)]
pub struct AsymmetricScoreLoss {
    pub early_weight: f32,
    pub late_weight: f32,
    pub quartic_boost: f32,
    pub grad_clip: f32,
}

impl Default for AsymmetricScoreLoss {
    fn default() -> Self {
        Self {
            early_weight: 0.8,
            late_weight: 2.0,
            quartic_boost: 0.5,
            grad_clip: 4.0,
        }
    }
}

#[axiom_zero]
impl CustomLoss for AsymmetricScoreLoss {
    fn loss_and_grad(&self, pred: &[f32], target: &[f32], d_loss_d_pred: &mut [f32]) -> f32 {
        let k_len = pred.len().min(target.len()).min(d_loss_d_pred.len());
        if k_len == 0 {
            return 0.0;
        }
        let inv_k = total_div_f32(1.0, k_len as f32, 1.0);
        let w_e = sanitize_f32(self.early_weight).clamp(0.05, 16.0);
        let w_l = sanitize_f32(self.late_weight).clamp(0.05, 16.0);
        let qb = sanitize_f32(self.quartic_boost).clamp(0.0, 8.0);
        let clip = sanitize_f32(self.grad_clip).clamp(0.1, 32.0);
        let mut total_loss = 0.0_f32;
        for k in 0..k_len {
            let p = sanitize_f32(total_get_copy(pred, k, 0.0)).clamp(-64.0, 64.0);
            let y = sanitize_f32(total_get_copy(target, k, 0.0)).clamp(-64.0, 64.0);
            let r = sanitize_f32(p - y).clamp(-4.0, 4.0);
            let r2 = r * r;
            let (lk, gk) = if r >= 0.0 {
                // Late prediction (over-estimating RUL) — penalized strictly harder
                let l = w_l * (0.5 * r2 + 0.25 * qb * r2 * r2);
                let g = w_l * (r + qb * r * r2);
                (l, g)
            } else {
                // Early prediction
                let l = w_e * (0.5 * r2);
                let g = w_e * r;
                (l, g)
            };
            let _ = total_set(d_loss_d_pred, k, total_clamp_f32(gk, -clip, clip) * inv_k);
            total_loss = sanitize_f32(total_loss + lk);
        }
        sanitize_f32(total_loss * inv_k)
    }
}

/// Rational Multi-Label Binary Classification Loss (0% `exp`/`ln`/`.sqrt()`):
/// Maps logit `z` to probability `p = 0.5 * (1 + z / sqrt(1 + z^2))` via Newton `inv_sqrt`,
/// with Brier / quadratic loss `L = 0.5 * (p - y)^2` and exact derivative `dL/dz = (p - y) * dp/dz`.
#[derive(Clone, Copy, Debug)]
pub struct RationalMultiLabelLoss {
    pub exact_inv_sqrt: bool,
}

impl Default for RationalMultiLabelLoss {
    fn default() -> Self {
        Self { exact_inv_sqrt: false }
    }
}

#[axiom_zero]
impl RationalMultiLabelLoss {
    #[inline(always)]
    pub fn prob_and_deriv(z: f32, exact: bool) -> (f32, f32) {
        let (s, ds) = rational_sat_and_deriv(z, exact);
        (sanitize_f32(0.5 * (1.0 + s)).clamp(0.0, 1.0), sanitize_f32(0.5 * ds))
    }
}

#[axiom_zero]
impl CustomLoss for RationalMultiLabelLoss {
    fn loss_and_grad(&self, pred: &[f32], target: &[f32], d_loss_d_pred: &mut [f32]) -> f32 {
        let k_len = pred.len().min(target.len()).min(d_loss_d_pred.len());
        if k_len == 0 {
            return 0.0;
        }
        let inv_k = total_div_f32(1.0, k_len as f32, 1.0);
        let mut total_loss = 0.0_f32;
        for k in 0..k_len {
            let z = sanitize_f32(total_get_copy(pred, k, 0.0)).clamp(-32.0, 32.0);
            let y = sanitize_f32(total_get_copy(target, k, 0.0)).clamp(0.0, 1.0);
            let (p, dp) = Self::prob_and_deriv(z, self.exact_inv_sqrt);
            let diff = sanitize_f32(p - y);
            let _ = total_set(d_loss_d_pred, k, sanitize_f32(diff * dp).clamp(-4.0, 4.0) * inv_k);
            total_loss = sanitize_f32(total_loss + 0.5 * diff * diff);
        }
        sanitize_f32(total_loss * inv_k)
    }
}

/// Helper: computes Participation Ratio `r_PR = (sum e_i)^2 / sum (e_i^2)` over non-negative slice `energies` (0% `.sqrt()`).
#[axiom_zero]
#[inline]
pub fn participation_ratio_from_energies(energies: &[f32]) -> f32 {
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    for &e in energies.iter() {
        let v = sanitize_f32(e).max(0.0);
        sum1 = sanitize_f32(sum1 + v);
        sum2 = sanitize_f32(sum2 + v * v);
    }
    if sum2 <= 1e-12 {
        return 0.0;
    }
    total_div_f32(sanitize_f32(sum1 * sum1), sum2, 0.0)
}
