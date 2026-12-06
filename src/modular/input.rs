// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Layer 1 (`InputStage`): strictly causal Welford conditioning (`var + 1` or smooth sub-unit floor)
//! + rational-compressed velocity channel `dx_t` + optional `O(d_in)` deterministic 2-hash `Count-Sketch`
//! projection for arbitrary input dimensionality (`raw_in_dim = 1..4096+`, 0 heap allocs on step).

use axiom_zero::{
    axiom_zero, sanitize_bounded_f32, sanitize_f32, total_clamp_f32, total_div_f32,
    total_div_unit_shifted_f32, total_get_copy, total_rem_usize, total_set,
};

use crate::algebra::scrub_slice_seu;
use crate::math::{inv_sqrt_newton_2step_f32, inv_sqrt_newton_f32, splitmix64};
use crate::modular::arena::{ArenaCursorMut, ArenaCursorRef};
use crate::modular::config::InputConfig;

/// Flat 1-`match` input stage kind (0 heap, `#![no_std]`-ready).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputStageKind {
    /// Direct causal Welford conditioning (+ optional `dx_t`) on all `raw_in_dim` channels.
    Direct,
    /// Deterministic `O(d_in)` 2-hash `Count-Sketch` (`raw_in_dim -> proj_dim`) followed by causal Welford (+ optional `dx_t`).
    CountSketch,
}

/// Scalar metadata for `InputStage` (stored inline, 0 heap).
#[derive(Clone, Copy, Debug)]
pub struct InputMeta {
    pub kind: InputStageKind,
    pub count: u64,
    pub has_prev: bool,
    pub sketch_seed: u64,
    pub inv_sketch_norm: f32,
    pub delta_scale: f32,
    pub seu_faults: u64,
}

#[axiom_zero]
impl InputMeta {
    pub fn new(cfg: &InputConfig, seed: u64) -> Self {
        let raw_d = cfg.sanitized_raw_in();
        let cd = cfg.cond_dim();
        let kind = if cfg.sketch_active() {
            InputStageKind::CountSketch
        } else {
            InputStageKind::Direct
        };
        // Variance-preserving 2-hash Count-Sketch normalization: 1 / sqrt(2 * raw_d / cd)
        let ratio = total_div_f32((raw_d.saturating_mul(2)) as f32, cd as f32, 1.0).max(1e-6);
        let inv_sketch_norm = inv_sqrt_newton_f32(ratio);
        Self {
            kind,
            count: 0,
            has_prev: false,
            sketch_seed: splitmix64(seed ^ 0x4A_9900_0000_0001),
            inv_sketch_norm,
            delta_scale: sanitize_f32(cfg.delta_scale).clamp(0.1, 12.0),
            seu_faults: 0,
        }
    }

    /// Scrubs all mutable `f32` metadata fields (`inv_sketch_norm`, `delta_scale`, `C5` fix).
    pub fn scrub_seu(&mut self, cfg: &InputConfig) -> u64 {
        let mut f = 0u64;
        if !self.inv_sketch_norm.is_finite() || self.inv_sketch_norm <= 0.0 || self.inv_sketch_norm > 16.0 {
            let raw_d = cfg.sanitized_raw_in();
            let cd = cfg.cond_dim();
            let ratio = total_div_f32((raw_d.saturating_mul(2)) as f32, cd as f32, 1.0).max(1e-6);
            self.inv_sketch_norm = inv_sqrt_newton_f32(ratio);
            f = f.saturating_add(1);
        }
        if !self.delta_scale.is_finite() || self.delta_scale < 0.1 || self.delta_scale > 12.0 {
            self.delta_scale = sanitize_f32(cfg.delta_scale).clamp(0.1, 12.0);
            f = f.saturating_add(1);
        }
        f
    }
}

/// Disjoint mutable view into the `InputStage` region of the flat arena.
pub struct InputViewMut<'a> {
    pub mean: &'a mut [f32],
    pub m2: &'a mut [f32],
    pub prev_norm: &'a mut [f32],
    pub out_feat: &'a mut [f32],
    pub sketch_buf: &'a mut [f32],
}

/// Read-only view into the `InputStage` region of the flat arena.
pub struct InputViewRef<'a> {
    pub mean: &'a [f32],
    pub m2: &'a [f32],
    pub prev_norm: &'a [f32],
    pub out_feat: &'a [f32],
    pub sketch_buf: &'a [f32],
}

#[axiom_zero]
impl<'a> InputViewMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, cfg: &InputConfig) -> Self {
        let cd = cfg.cond_dim();
        let ein = cfg.eff_in_dim();
        let sk = if cfg.sketch_active() { cd } else { 0 };
        Self {
            mean: cur.take(cd),
            m2: cur.take(cd),
            prev_norm: cur.take(cd),
            out_feat: cur.take(ein),
            sketch_buf: cur.take(sk),
        }
    }

    pub fn reset_episode_delta(&mut self, meta: &mut InputMeta) {
        self.prev_norm.fill(0.0);
        meta.has_prev = false;
    }

    pub fn hard_reset(&mut self, meta: &mut InputMeta) {
        meta.count = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
        self.prev_norm.fill(0.0);
        self.out_feat.fill(0.0);
        self.sketch_buf.fill(0.0);
        meta.has_prev = false;
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(self.mean, 1e12, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.m2, 1e24, 0.0));
        for v in self.m2.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
                f = f.saturating_add(1);
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.prev_norm, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.out_feat, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.sketch_buf, 1e12, 0.0));
        f
    }

    /// Runs causal input conditioning (with optional `Count-Sketch` and velocity `dx_t`), updating
    /// Welford statistics strictly AFTER transforming the current sample (100% causal).
    pub fn step_transform(&mut self, cfg: &InputConfig, meta: &mut InputMeta, raw_x: &[f32], learn_stats: bool) {
        let cd = cfg.cond_dim();
        let raw_d = cfg.sanitized_raw_in();
        let use_sketch = matches!(meta.kind, InputStageKind::CountSketch) && self.sketch_buf.len() >= cd;
        if use_sketch {
            let sk_faults = count_sketch_project(raw_x, raw_d, cd, meta.sketch_seed, meta.inv_sketch_norm, self.sketch_buf);
            meta.seu_faults = meta.seu_faults.saturating_add(sk_faults);
        }

        let inv_n_prev = if meta.count > 1 {
            total_div_f32(1.0, (meta.count - 1) as f32, 0.0)
        } else {
            0.0
        };
        let next_cnt = meta.count.saturating_add(1);
        let inv_n_next = total_div_f32(1.0, next_cnt as f32, 1.0);

        for i in 0..cd {
            let raw_val = if use_sketch {
                total_get_copy(self.sketch_buf, i, 0.0)
            } else {
                total_get_copy(raw_x, i, 0.0)
            };
            if !raw_val.is_finite() || raw_val.abs() > 1e12 {
                meta.seu_faults = meta.seu_faults.saturating_add(1);
            }
            let x = sanitize_bounded_f32(raw_val, 1e12);
            let mu = total_get_copy(self.mean, i, 0.0);
            let m2i = total_get_copy(self.m2, i, 0.0);
            let var = if meta.count >= 2 {
                sanitize_f32(m2i * inv_n_prev).max(0.0)
            } else {
                0.0
            };
            let (inv_sd, xn_lim) = compute_channel_inv_sd(cfg.enable_smooth_var_norm, meta.count, var);
            let xn = total_clamp_f32((x - mu) * inv_sd, -xn_lim, xn_lim);
            let _ = total_set(self.out_feat, i, xn);

            if cfg.use_delta_channel {
                let prev = total_get_copy(self.prev_norm, i, 0.0);
                let dx_raw = if meta.has_prev {
                    sanitize_f32((xn - prev) * meta.delta_scale).clamp(-32.0, 32.0)
                } else {
                    0.0
                };
                let dx_sq = sanitize_f32(dx_raw * dx_raw);
                let dx_comp = sanitize_f32(dx_raw * inv_sqrt_newton_2step_f32(dx_sq + 1.0));
                let _ = total_set(self.out_feat, cd + i, dx_comp);
                let _ = total_set(self.prev_norm, i, xn);
            }

            if learn_stats {
                let d1 = sanitize_bounded_f32(x - mu, 1e12);
                let new_mu = sanitize_bounded_f32(mu + d1 * inv_n_next, 1e12);
                let d2 = sanitize_bounded_f32(x - new_mu, 1e12);
                let new_m2 = sanitize_f32(m2i + d1 * d2).clamp(0.0, 1e24);
                let _ = total_set(self.mean, i, new_mu);
                let _ = total_set(self.m2, i, new_m2);
            }
        }
        meta.has_prev = true;
        if learn_stats {
            meta.count = next_cnt;
        }
    }
}

#[axiom_zero]
impl<'a> InputViewRef<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorRef<'a>, cfg: &InputConfig) -> Self {
        let cd = cfg.cond_dim();
        let ein = cfg.eff_in_dim();
        let sk = if cfg.sketch_active() { cd } else { 0 };
        Self {
            mean: cur.take(cd),
            m2: cur.take(cd),
            prev_norm: cur.take(cd),
            out_feat: cur.take(ein),
            sketch_buf: cur.take(sk),
        }
    }

    /// Pure `&self` input transform for MPC / read-only rollouts:
    /// reads frozen Welford `mean`/`m2`/`count` from `self`, updates ONLY `ro_prev_norm`/`ro_has_prev`,
    /// and writes conditioned features (+ honest `dx_t`) into `ro_eff_x`.
    pub fn step_transform_readonly(
        &self,
        cfg: &InputConfig,
        meta: &InputMeta,
        raw_x: &[f32],
        ro_prev_norm: &mut [f32],
        ro_has_prev: &mut bool,
        ro_sketch_buf: &mut [f32],
        ro_eff_x: &mut [f32],
    ) {
        let cd = cfg.cond_dim();
        let raw_d = cfg.sanitized_raw_in();
        let use_sketch = matches!(meta.kind, InputStageKind::CountSketch) && ro_sketch_buf.len() >= cd;
        if use_sketch {
            let _ = count_sketch_project(raw_x, raw_d, cd, meta.sketch_seed, meta.inv_sketch_norm, ro_sketch_buf);
        }

        let inv_n_prev = if meta.count > 1 {
            total_div_f32(1.0, (meta.count - 1) as f32, 0.0)
        } else {
            0.0
        };

        for i in 0..cd {
            let x = if use_sketch {
                sanitize_bounded_f32(total_get_copy(ro_sketch_buf, i, 0.0), 1e12)
            } else {
                sanitize_bounded_f32(total_get_copy(raw_x, i, 0.0), 1e12)
            };
            let mu = total_get_copy(self.mean, i, 0.0);
            let m2i = total_get_copy(self.m2, i, 0.0);
            let var = if meta.count >= 2 {
                sanitize_f32(m2i * inv_n_prev).max(0.0)
            } else {
                0.0
            };
            let (inv_sd, xn_lim) = compute_channel_inv_sd(cfg.enable_smooth_var_norm, meta.count, var);
            let xn = total_clamp_f32((x - mu) * inv_sd, -xn_lim, xn_lim);
            let _ = total_set(ro_eff_x, i, xn);

            if cfg.use_delta_channel {
                let prev = total_get_copy(ro_prev_norm, i, 0.0);
                let dx_raw = if *ro_has_prev {
                    sanitize_f32((xn - prev) * meta.delta_scale).clamp(-32.0, 32.0)
                } else {
                    0.0
                };
                let dx_sq = sanitize_f32(dx_raw * dx_raw);
                let dx_comp = sanitize_f32(dx_raw * inv_sqrt_newton_2step_f32(dx_sq + 1.0));
                let _ = total_set(ro_eff_x, cd + i, dx_comp);
                let _ = total_set(ro_prev_norm, i, xn);
            }
        }
        *ro_has_prev = true;
    }
}

/// Exact `v0.5.1` channel inverse std-dev with optional smooth sub-unit variance floor (`count >= 32`).
#[axiom_zero]
#[inline(always)]
pub fn compute_channel_inv_sd(adaptive: bool, count: u64, var: f32) -> (f32, f32) {
    if !adaptive || count < 32 {
        return (inv_sqrt_newton_2step_f32(sanitize_f32(var + 1.0)), 12.0_f32);
    }
    let v = sanitize_f32(var).max(0.0);
    let base_inv = inv_sqrt_newton_2step_f32(sanitize_f32(v + 0.0035));
    let smooth = total_div_unit_shifted_f32(sanitize_f32(v + 0.55), v);
    (sanitize_f32(base_inv * smooth), 8.0_f32)
}

/// Deterministic `O(d_in)` 2-hash `Count-Sketch` projection (`raw_in_dim -> proj_dim`, 0 B hash table, 0% `.sqrt()`).
#[axiom_zero]
#[inline]
pub fn count_sketch_project(
    raw_x: &[f32],
    raw_dim: usize,
    proj_dim: usize,
    sketch_seed: u64,
    inv_norm: f32,
    out_buf: &mut [f32],
) -> u64 {
    let pd = proj_dim.min(out_buf.len());
    if pd == 0 {
        return 0;
    }
    if let Some(sub) = out_buf.get_mut(..pd) {
        sub.fill(0.0);
    }
    let mut faults = 0u64;
    let n_in = raw_dim.min(raw_x.len());
    for i in 0..n_in {
        let raw_v = total_get_copy(raw_x, i, 0.0);
        if !raw_v.is_finite() || raw_v.abs() > 1e12 {
            faults = faults.saturating_add(1);
        }
        let v = sanitize_bounded_f32(raw_v, 1e12);
        if v == 0.0 {
            continue;
        }
        let h = splitmix64(sketch_seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let b1 = total_rem_usize((h >> 8) as usize, pd, 0);
        let s1 = if ((h >> 24) & 1) == 0 { inv_norm } else { -inv_norm };
        let cur1 = total_get_copy(out_buf, b1, 0.0);
        let _ = total_set(out_buf, b1, sanitize_bounded_f32(cur1 + s1 * v, 1e12));

        if pd > 1 {
            let step = 1usize.saturating_add(total_rem_usize((h >> 16) as usize, pd - 1, 0));
            let b2 = total_rem_usize(b1.saturating_add(step), pd, 0);
            let s2 = if ((h >> 25) & 1) == 0 { inv_norm } else { -inv_norm };
            let cur2 = total_get_copy(out_buf, b2, 0.0);
            let _ = total_set(out_buf, b2, sanitize_bounded_f32(cur2 + s2 * v, 1e12));
        }
    }
    faults
}
