// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Layer 3 (`ReadoutHead`): swappable zero-alloc readout heads with zero ceilings on `num_classes`
//! and `reg_dim`, zero optimizer state (`v_*`) stored in sleeping banks, optional `action_mask`,
//! and flat 1-`match` enum dispatch (`HeadKind`).
//!
//! Supported heads:
//! - `ClassifierHead`: arbitrary `num_classes`, rational `p=4` softmax + `action_mask`, 5-band IDBD, shared `v_*` scratchpad.
//! - `MultiRegHead`: vector regression `R^K` (`K >= 1`), multi-label binary classification, arbitrary `CustomLoss`, NLMS + IDBD.
//! - `ProtoMetricHead`: hyperspherical prototypes on `S^{D-1}` (unified bridge to non-abelian groups + `Q1.14` export).
//! - `DualActorCriticHead`: combined `Classifier` + `MultiReg`/Critic (default for universal `One-Config`).

use axiom_zero::{
    axiom_zero, sanitize_bounded_f32, sanitize_f32, total_clamp_f32, total_div_f32,
    total_div_unit_shifted_f32, total_div_usize, total_get_copy, total_rem_usize, total_set,
};

use crate::algebra::{inv_sqrt_select, nlms_step, rational_sat_and_deriv, rmsprop_step, scrub_slice_seu};
use crate::math::{
    fast_dot, fast_saxpy, fast_scale, inv_sqrt_newton_f32, rand_signed_f32, rational_pos_and_deriv,
    splitmix64, sqrt_newton_f32,
};
use crate::modular::arena::{ArenaCursorMut, ArenaCursorRef};
use crate::modular::config::{EngineConfig, HeadConfig, HeadKind, MODULAR_NUM_BANDS};

// ============================================================================
// Rational `p=4` Softmax & Log-Prob Gradient WITH Action Masking (0% `exp`)
// ============================================================================

#[axiom_zero]
#[inline(always)]
fn mask_allows(mask: Option<&[bool]>, idx: usize) -> bool {
    if let Some(m) = mask {
        m.get(idx).copied().unwrap_or(true)
    } else {
        true
    }
}

/// Rational `p=4` softmax (`q(z) = 1 - z/2 + z^2/8`, `w = 1/q^4`, `psi = (2 - z)/q`)
/// with optional `action_mask: Option<&[bool]>`.
/// - Illegal actions (`mask[c] == false`) receive exact `prob = 0.0`, `psi = 0.0`.
/// - If all mask entries are `false`, safely falls back to unmasked softmax (Axiom-Zero totality).
/// - When `mask` is absent, bit-identical to `rational_probs_p4_into`.
#[axiom_zero]
pub fn rational_probs_p4_masked_into(
    logits: &[f32],
    mask: Option<&[bool]>,
    out_probs: &mut [f32],
    out_psi: &mut [f32],
) {
    let n = logits.len().min(out_probs.len());
    if n == 0 {
        return;
    }

    // Check whether any action is allowed by the mask (fallback to unmasked if mask is all-false).
    let mut allowed_cnt = 0usize;
    if mask.is_some() {
        for i in 0..n {
            if mask_allows(mask, i) {
                allowed_cnt = allowed_cnt.saturating_add(1);
            }
        }
    }
    let use_mask = mask.is_some() && allowed_cnt > 0;

    let mut max_l = -1e30_f32;
    let mut has_fin = false;
    for i in 0..n {
        if use_mask && !mask_allows(mask, i) {
            continue;
        }
        let raw = total_get_copy(logits, i, 0.0);
        if raw.is_finite() {
            let l = sanitize_f32(raw).clamp(-64.0, 64.0);
            if !has_fin || l > max_l {
                max_l = l;
                has_fin = true;
            }
        }
    }

    let denom_n = if use_mask { allowed_cnt } else { n };
    let inv_n = total_div_f32(1.0, denom_n as f32, 0.5);
    if !has_fin {
        for i in 0..n {
            let ok = !use_mask || mask_allows(mask, i);
            let _ = total_set(out_probs, i, if ok { inv_n } else { 0.0 });
            if i < out_psi.len() {
                let _ = total_set(out_psi, i, if ok { 1.0 } else { 0.0 });
            }
        }
        return;
    }

    let mut sum_w = 0.0_f32;
    for i in 0..n {
        if use_mask && !mask_allows(mask, i) {
            let _ = total_set(out_probs, i, 0.0);
            if i < out_psi.len() {
                let _ = total_set(out_psi, i, 0.0);
            }
            continue;
        }
        let raw = total_get_copy(logits, i, 0.0);
        if !raw.is_finite() {
            let _ = total_set(out_probs, i, 0.0);
            if i < out_psi.len() {
                let _ = total_set(out_psi, i, 0.0);
            }
            continue;
        }
        let l = sanitize_f32(raw).clamp(-64.0, 64.0);
        let z_raw = sanitize_f32(l - max_l);
        let z = z_raw.clamp(-20.0, 0.0);
        let q = sanitize_f32(1.0 - 0.5 * z + 0.125 * z * z).max(0.5);
        let q2 = sanitize_f32(q * q);
        let w = total_div_f32(1.0, sanitize_f32(q2 * q2), 0.0);
        let _ = total_set(out_probs, i, w);
        if i < out_psi.len() {
            // Exact derivative of clamp(-20, 0): 0.0 when saturated below -20 (`M9` fix)
            let psi = if z_raw > -20.0 {
                total_div_f32(sanitize_f32(2.0 - z), q, 0.0)
            } else {
                0.0
            };
            let _ = total_set(out_psi, i, psi);
        }
        sum_w = sanitize_f32(sum_w + w);
    }

    if sum_w <= 1e-12 || !sum_w.is_finite() {
        for i in 0..n {
            let ok = !use_mask || mask_allows(mask, i);
            let _ = total_set(out_probs, i, if ok { inv_n } else { 0.0 });
        }
        return;
    }

    for i in 0..n {
        if use_mask && !mask_allows(mask, i) {
            let _ = total_set(out_probs, i, 0.0);
        } else {
            let w = total_get_copy(out_probs, i, 0.0);
            let _ = total_set(out_probs, i, total_div_f32(w, sum_w, inv_n));
        }
    }
}

/// Exact gradient `d(log p_target) / d(logits)` for masked rational `p=4` softmax.
/// Illegal actions receive exact `0.0` gradient; accounts for shift invariance on `max_l = logits[win]`.
#[axiom_zero]
pub fn fill_p4_logprob_grads_masked(
    logits: &[f32],
    probs: &[f32],
    psis: &[f32],
    mask: Option<&[bool]>,
    target: usize,
    out: &mut [f32],
) {
    let na = logits.len().min(probs.len()).min(psis.len()).min(out.len());
    if na == 0 {
        return;
    }
    let mut allowed_cnt = 0usize;
    if mask.is_some() {
        for c in 0..na {
            if mask_allows(mask, c) {
                allowed_cnt = allowed_cnt.saturating_add(1);
            }
        }
    }
    let use_mask = mask.is_some() && allowed_cnt > 0;
    if target >= na || (use_mask && !mask_allows(mask, target)) {
        if let Some(sub) = out.get_mut(..na) {
            sub.fill(0.0);
        }
        return;
    }

    let mut win = 0usize;
    let mut has_win = false;
    let mut max_l = -1e30_f32;
    for c in 0..na {
        if use_mask && !mask_allows(mask, c) {
            continue;
        }
        let raw = total_get_copy(logits, c, 0.0);
        if !raw.is_finite() {
            continue;
        }
        let l = sanitize_f32(raw).clamp(-64.0, 64.0);
        if !has_win || l > max_l {
            max_l = l;
            win = c;
            has_win = true;
        }
    }
    if !has_win {
        if let Some(sub) = out.get_mut(..na) {
            sub.fill(0.0);
        }
        return;
    }

    let mut sum_other = 0.0_f32;
    for c in 0..na {
        if use_mask && !mask_allows(mask, c) {
            let _ = total_set(out, c, 0.0);
            continue;
        }
        if c == win {
            continue;
        }
        let psi = total_get_copy(psis, c, 0.0);
        let pr = total_get_copy(probs, c, 0.0);
        let tgt = if c == target { 1.0_f32 } else { 0.0_f32 };
        let ec = sanitize_f32(psi * (tgt - pr)).clamp(-4.0, 4.0);
        let _ = total_set(out, c, ec);
        sum_other = sanitize_f32(sum_other + ec);
    }
    // Preserve exact zero-sum gradient `sum_c out[c] == 0.0` even under extreme clamp (`M9` fix)
    if sum_other.abs() > 4.0 {
        let scale = total_div_f32(4.0, sum_other.abs(), 1.0);
        let mut rescaled_sum = 0.0_f32;
        for c in 0..na {
            if c == win || (use_mask && !mask_allows(mask, c)) {
                continue;
            }
            let v = sanitize_f32(total_get_copy(out, c, 0.0) * scale);
            let _ = total_set(out, c, v);
            rescaled_sum = sanitize_f32(rescaled_sum + v);
        }
        let _ = total_set(out, win, sanitize_f32(-rescaled_sum).clamp(-4.0, 4.0));
    } else {
        let _ = total_set(out, win, sanitize_f32(-sum_other));
    }
}

/// Masked argmax over `logits` (falls back to global argmax if mask is all-false).
#[axiom_zero]
#[inline]
pub fn masked_argmax(logits: &[f32], mask: Option<&[bool]>) -> usize {
    let na = logits.len();
    if na == 0 {
        return 0;
    }
    let mut allowed_cnt = 0usize;
    if mask.is_some() {
        for c in 0..na {
            if mask_allows(mask, c) {
                allowed_cnt = allowed_cnt.saturating_add(1);
            }
        }
    }
    let use_mask = mask.is_some() && allowed_cnt > 0;
    let mut first_allowed = 0usize;
    let mut has_allowed = false;
    let mut pred = 0usize;
    let mut has_best = false;
    let mut best_l = -1e30_f32;
    for c in 0..na {
        if use_mask && !mask_allows(mask, c) {
            continue;
        }
        if !has_allowed {
            first_allowed = c;
            has_allowed = true;
        }
        let lg = total_get_copy(logits, c, 0.0);
        if !lg.is_finite() {
            continue;
        }
        if !has_best || lg > best_l {
            best_l = lg;
            pred = c;
            has_best = true;
        }
    }
    if has_best { pred } else { first_allowed }
}

// ============================================================================
// Per-Bank Weights Views (ZERO `v_*` Optimizer Buffers Inside Sleeping Banks!)
// ============================================================================

/// Mutable view into ONE regime bank's parameters (weights, gates, optional P2 adapter, band IDBD).
/// Stores **0 bytes** of RMSProp moments `v_*` and **0 bytes** of RTRL/RL traces.
pub struct BankWeightsMut<'a> {
    pub gate_logits: &'a mut [f32], // [5]
    pub adapter_b1_t: &'a mut [f32],
    pub adapter_b2_gx: &'a mut [f32],
    pub adapter_b2_gy: &'a mut [f32],
    pub adapter_b2_gz: &'a mut [f32],
    // Classifier / Actor weights (empty for MultiReg / ProtoMetric)
    pub actor_w: &'a mut [f32],
    pub actor_b: &'a mut [f32],
    // Multi-Output Regression / Critic weights (empty for Classifier / ProtoMetric)
    pub reg_w: &'a mut [f32],
    pub reg_b: &'a mut [f32],
    // Hyperspherical Prototype weights (empty unless HeadKind::ProtoMetric)
    pub proto: &'a mut [f32],
    pub proto_visits: &'a mut [f32],
    // Compact 5-band IDBD meta-step state
    pub idbd_beta_actor: &'a mut [f32], // [5]
    pub idbd_h_actor: &'a mut [f32],    // [5]
    pub idbd_beta_reg: &'a mut [f32],   // [5]
    pub idbd_h_reg: &'a mut [f32],      // [5]
    // M2.1-B optional Cross-Bank Soft Blending / Resonance parameters (0 floats when disabled)
    pub blend_actor_u: &'a mut [f32],   // [max_banks] when has_actor_linear
    pub blend_reg_u: &'a mut [f32],     // [max_banks] when has_reg
    // M4-A optional ContinuousActorCritic scale parameters (empty unless ContinuousActorCritic)
    pub cont_log_sigma: &'a mut [f32],  // [action_dim]
}

/// Read-only view into ONE regime bank's parameters.
pub struct BankWeightsRef<'a> {
    pub gate_logits: &'a [f32],
    pub adapter_b1_t: &'a [f32],
    pub adapter_b2_gx: &'a [f32],
    pub adapter_b2_gy: &'a [f32],
    pub adapter_b2_gz: &'a [f32],
    pub actor_w: &'a [f32],
    pub actor_b: &'a [f32],
    pub reg_w: &'a [f32],
    pub reg_b: &'a [f32],
    pub proto: &'a [f32],
    pub proto_visits: &'a [f32],
    pub idbd_beta_actor: &'a [f32],
    pub idbd_h_actor: &'a [f32],
    pub idbd_beta_reg: &'a [f32],
    pub idbd_h_reg: &'a [f32],
    pub blend_actor_u: &'a [f32],
    pub blend_reg_u: &'a [f32],
    pub cont_log_sigma: &'a [f32],
}

#[axiom_zero]
impl<'a> BankWeightsMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, cfg: &EngineConfig, bank_idx: usize) -> Self {
        let fdim = cfg.feat_dim();
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        let has_ad = cfg.bank_has_adapter(bank_idx);
        let ad1 = if has_ad { cfg.backbone.n_b1_2d } else { 0 };
        let ad2 = if has_ad { cfg.backbone.n_b2_3d } else { 0 };

        let gate_logits = cur.take(MODULAR_NUM_BANDS);
        let adapter_b1_t = cur.take(ad1);
        let adapter_b2_gx = cur.take(ad2);
        let adapter_b2_gy = cur.take(ad2);
        let adapter_b2_gz = cur.take(ad2);

        let (actor_w, actor_b, cont_log_sigma, reg_w, reg_b, proto, proto_visits) = match cfg.head.kind {
            HeadKind::Classifier => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::MultiReg => (
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::ProtoMetric => (
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
            ),
            HeadKind::DualActorCritic => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(0),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::ContinuousActorCritic => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(na),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
        };

        let bb_n = cfg.active_blend_banks();
        let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };

        Self {
            gate_logits,
            adapter_b1_t,
            adapter_b2_gx,
            adapter_b2_gy,
            adapter_b2_gz,
            actor_w,
            actor_b,
            reg_w,
            reg_b,
            proto,
            proto_visits,
            idbd_beta_actor: cur.take(MODULAR_NUM_BANDS),
            idbd_h_actor: cur.take(MODULAR_NUM_BANDS),
            idbd_beta_reg: cur.take(MODULAR_NUM_BANDS),
            idbd_h_reg: cur.take(MODULAR_NUM_BANDS),
            blend_actor_u: cur.take(ba),
            blend_reg_u: cur.take(br),
            cont_log_sigma,
        }
    }

    pub fn init(&mut self, cfg: &EngineConfig, bank_idx: usize) {
        let mut rng = splitmix64(
            cfg.seed
                ^ 0x5107_B400_0000_0001
                ^ ((bank_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let init_gates = [-0.25_f32, -0.25, 0.25, 0.25, 0.0];
        for b in 0..MODULAR_NUM_BANDS {
            let _ = total_set(self.gate_logits, b, total_get_copy(&init_gates, b, 0.0));
        }
        self.adapter_b1_t.fill(0.0);
        self.adapter_b2_gx.fill(0.0);
        self.adapter_b2_gy.fill(0.0);
        self.adapter_b2_gz.fill(0.0);

        let fdim = cfg.feat_dim().max(1);
        let inv_root_f = inv_sqrt_newton_f32(fdim as f32);
        for w in self.actor_w.iter_mut() {
            *w = sanitize_f32(rand_signed_f32(&mut rng) * 0.08 * inv_root_f);
        }
        self.actor_b.fill(0.0);
        self.reg_w.fill(0.0);
        self.reg_b.fill(0.0);

        // Initialize unit-sphere prototypes for ProtoMetricHead
        let na = cfg.head.sanitized_classes();
        if !self.proto.is_empty() && na > 0 {
            for c in 0..na {
                let off = c.saturating_mul(fdim);
                if let Some(pc) = self.proto.get_mut(off..off + fdim) {
                    let mut nsq = 0.0_f32;
                    for v in pc.iter_mut() {
                        let r = sanitize_f32(rand_signed_f32(&mut rng));
                        *v = r;
                        nsq = sanitize_f32(nsq + r * r);
                    }
                    if nsq > 1e-12 {
                        let inv = inv_sqrt_newton_f32(nsq);
                        fast_scale(pc, inv);
                    } else if let Some(first) = pc.first_mut() {
                        *first = 1.0;
                    }
                }
            }
            self.proto_visits.fill(0.0);
        }

        self.idbd_beta_actor.fill(0.0);
        self.idbd_h_actor.fill(0.0);
        self.idbd_beta_reg.fill(0.0);
        self.idbd_h_reg.fill(0.0);
        self.blend_actor_u.fill(0.0);
        self.blend_reg_u.fill(0.0);
        self.cont_log_sigma.fill(0.0);
    }

    /// Completely resets ALL per-bank head weights, prototypes, gates, adapters, IDBD, and blending on LRU eviction
    /// (`M4` + `M-3` fix: restores fresh `init()` invariants including unit-norm `ProtoMetric` prototypes and default gates).
    pub fn reset_on_lru_evict(&mut self, cfg: &EngineConfig, bank_idx: usize) {
        self.init(cfg, bank_idx);
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(self.gate_logits, 6.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.adapter_b1_t, 4.5, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.adapter_b2_gx, 4.5, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.adapter_b2_gy, 4.5, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.adapter_b2_gz, 4.5, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.actor_w, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.actor_b, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.reg_w, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.reg_b, 8.0, 0.0));
        let na_p = self.proto_visits.len();
        if !self.proto.is_empty() && na_p > 0 {
            let fdim = total_div_usize(self.proto.len(), na_p, 0);
            if fdim > 0 {
                for c in 0..na_p {
                    let off = c.saturating_mul(fdim);
                    if let Some(pc) = self.proto.get_mut(off..off + fdim) {
                        let fp = scrub_slice_seu(pc, 4.0, 0.0);
                        if fp > 0 {
                            f = f.saturating_add(fp);
                        }
                        let mut nsq = 0.0_f32;
                        for &v in pc.iter() {
                            nsq = sanitize_f32(nsq + v * v);
                        }
                        if nsq <= 1e-12 {
                            pc.fill(0.0);
                            let _ = total_set(pc, total_rem_usize(c, fdim, 0), 1.0);
                            if fp == 0 {
                                f = f.saturating_add(1);
                            }
                        } else if fp > 0 {
                            let inv = inv_sqrt_newton_f32(nsq);
                            fast_scale(pc, inv);
                        }
                    }
                }
            }
        } else {
            f = f.saturating_add(scrub_slice_seu(self.proto, 4.0, 0.0));
        }
        for v in self.proto_visits.iter_mut() {
            if !v.is_finite() || *v < 0.0 || *v > 1e9 {
                *v = 0.0;
                f = f.saturating_add(1);
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.idbd_beta_actor, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.idbd_h_actor, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.idbd_beta_reg, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.idbd_h_reg, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.blend_actor_u, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.blend_reg_u, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.cont_log_sigma, 6.0, 0.0));
        f
    }

    /// Injects genuine Bit-30 exponent SEU across ALL active per-bank head parameters (`C5` fix):
    /// `gate_logits`, `actor_w`, `reg_w`, `proto`, `adapter_*`, `idbd_*`, and `blend_*`.
    pub fn inject_bit30_seu(&mut self) {
        let flip = |slice: &mut [f32]| {
            if let Some(v) = slice.get_mut(0) {
                let base = if !v.is_finite() || v.abs() < 1e-6 { 1.25_f32 } else { *v };
                *v = f32::from_bits(base.to_bits() ^ (1u32 << 30));
            }
        };
        flip(self.gate_logits);
        flip(self.actor_w);
        flip(self.reg_w);
        flip(self.proto);
        flip(self.adapter_b1_t);
        flip(self.adapter_b2_gx);
        flip(self.idbd_beta_actor);
        flip(self.idbd_beta_reg);
        flip(self.blend_actor_u);
        flip(self.blend_reg_u);
        flip(self.cont_log_sigma);
    }

    #[inline]
    pub fn as_ref(&self) -> BankWeightsRef<'_> {
        BankWeightsRef {
            gate_logits: self.gate_logits,
            adapter_b1_t: self.adapter_b1_t,
            adapter_b2_gx: self.adapter_b2_gx,
            adapter_b2_gy: self.adapter_b2_gy,
            adapter_b2_gz: self.adapter_b2_gz,
            actor_w: self.actor_w,
            actor_b: self.actor_b,
            reg_w: self.reg_w,
            reg_b: self.reg_b,
            proto: self.proto,
            proto_visits: self.proto_visits,
            idbd_beta_actor: self.idbd_beta_actor,
            idbd_h_actor: self.idbd_h_actor,
            idbd_beta_reg: self.idbd_beta_reg,
            idbd_h_reg: self.idbd_h_reg,
            blend_actor_u: self.blend_actor_u,
            blend_reg_u: self.blend_reg_u,
            cont_log_sigma: self.cont_log_sigma,
        }
    }
}

#[axiom_zero]
impl<'a> BankWeightsRef<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorRef<'a>, cfg: &EngineConfig, bank_idx: usize) -> Self {
        let fdim = cfg.feat_dim();
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        let has_ad = cfg.bank_has_adapter(bank_idx);
        let ad1 = if has_ad { cfg.backbone.n_b1_2d } else { 0 };
        let ad2 = if has_ad { cfg.backbone.n_b2_3d } else { 0 };

        let gate_logits = cur.take(MODULAR_NUM_BANDS);
        let adapter_b1_t = cur.take(ad1);
        let adapter_b2_gx = cur.take(ad2);
        let adapter_b2_gy = cur.take(ad2);
        let adapter_b2_gz = cur.take(ad2);

        let (actor_w, actor_b, cont_log_sigma, reg_w, reg_b, proto, proto_visits) = match cfg.head.kind {
            HeadKind::Classifier => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::MultiReg => (
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::ProtoMetric => (
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(0),
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
            ),
            HeadKind::DualActorCritic => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(0),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
            HeadKind::ContinuousActorCritic => (
                cur.take(na.saturating_mul(fdim)),
                cur.take(na),
                cur.take(na),
                cur.take(k_reg.saturating_mul(fdim)),
                cur.take(k_reg),
                cur.take(0),
                cur.take(0),
            ),
        };

        let bb_n = cfg.active_blend_banks();
        let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };

        Self {
            gate_logits,
            adapter_b1_t,
            adapter_b2_gx,
            adapter_b2_gy,
            adapter_b2_gz,
            actor_w,
            actor_b,
            reg_w,
            reg_b,
            proto,
            proto_visits,
            idbd_beta_actor: cur.take(MODULAR_NUM_BANDS),
            idbd_h_actor: cur.take(MODULAR_NUM_BANDS),
            idbd_beta_reg: cur.take(MODULAR_NUM_BANDS),
            idbd_h_reg: cur.take(MODULAR_NUM_BANDS),
            blend_actor_u: cur.take(ba),
            blend_reg_u: cur.take(br),
            cont_log_sigma,
        }
    }

    /// Exports `ProtoMetricHead` unit prototypes quantized to `Q1.14` (`i16`, 2× memory reduction).
    #[cfg(feature = "std")]
    pub fn export_proto_q14(&self) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.proto.len());
        for &v in self.proto.iter() {
            let scaled = sanitize_f32(v * 16384.0).clamp(-32767.0, 32767.0);
            out.push(scaled as i16);
        }
        out
    }
}

// ============================================================================
// Shared Head Optimizer Scratchpad (ONE Copy for Entire Engine -> 0 B in Sleeping Banks!)
// ============================================================================

pub struct HeadOptScratchMut<'a> {
    pub v_gates: &'a mut [f32],
    pub v_adapter_b1_t: &'a mut [f32],
    pub v_adapter_b2_gx: &'a mut [f32],
    pub v_adapter_b2_gy: &'a mut [f32],
    pub v_adapter_b2_gz: &'a mut [f32],
    pub v_actor_w: &'a mut [f32],
    pub v_actor_b: &'a mut [f32],
    pub v_blend_actor_u: &'a mut [f32],
    pub v_blend_reg_u: &'a mut [f32],
    pub v_cont_log_sigma: &'a mut [f32],
}

#[axiom_zero]
impl<'a> HeadOptScratchMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, cfg: &EngineConfig) -> Self {
        let fdim = cfg.feat_dim();
        let na = cfg.head.sanitized_classes();
        let ad1 = if cfg.backbone.enable_bank_rotor_adapter { cfg.backbone.n_b1_2d } else { 0 };
        let ad2 = if cfg.backbone.enable_bank_rotor_adapter { cfg.backbone.n_b2_3d } else { 0 };
        let bb_n = cfg.active_blend_banks();
        let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };
        let (vw, vb) = if cfg.head.kind.has_actor_linear() {
            let vw_len = if cfg.head.enable_shared_actor_rms { fdim } else { na.saturating_mul(fdim) };
            (cur.take(vw_len), cur.take(na))
        } else {
            (cur.take(0), cur.take(0))
        };
        let vsig = if cfg.head.kind.has_continuous_actor() { cur.take(na) } else { cur.take(0) };
        Self {
            v_gates: cur.take(MODULAR_NUM_BANDS),
            v_adapter_b1_t: cur.take(ad1),
            v_adapter_b2_gx: cur.take(ad2),
            v_adapter_b2_gy: cur.take(ad2),
            v_adapter_b2_gz: cur.take(ad2),
            v_actor_w: vw,
            v_actor_b: vb,
            v_blend_actor_u: cur.take(ba),
            v_blend_reg_u: cur.take(br),
            v_cont_log_sigma: vsig,
        }
    }

    pub fn reset_default(&mut self) {
        self.v_gates.fill(0.04);
        self.v_adapter_b1_t.fill(0.04);
        self.v_adapter_b2_gx.fill(0.04);
        self.v_adapter_b2_gy.fill(0.04);
        self.v_adapter_b2_gz.fill(0.04);
        self.v_actor_w.fill(0.04);
        self.v_actor_b.fill(0.04);
        self.v_blend_actor_u.fill(0.04);
        self.v_blend_reg_u.fill(0.04);
        self.v_cont_log_sigma.fill(0.04);
    }

    /// Scrubs ALL RMSProp variance scratchpad slices (`C5` fix).
    pub fn scrub_seu(&mut self) -> u64 {
        let scrub = |slice: &mut [f32]| -> u64 {
            let mut c = 0u64;
            for v in slice.iter_mut() {
                if !v.is_finite() || *v < 0.0 || *v > 1e6 {
                    *v = 0.04;
                    c = c.saturating_add(1);
                }
            }
            c
        };
        let mut f = 0u64;
        f = f.saturating_add(scrub(self.v_gates));
        f = f.saturating_add(scrub(self.v_adapter_b1_t));
        f = f.saturating_add(scrub(self.v_adapter_b2_gx));
        f = f.saturating_add(scrub(self.v_adapter_b2_gy));
        f = f.saturating_add(scrub(self.v_adapter_b2_gz));
        f = f.saturating_add(scrub(self.v_actor_w));
        f = f.saturating_add(scrub(self.v_actor_b));
        f = f.saturating_add(scrub(self.v_blend_actor_u));
        f = f.saturating_add(scrub(self.v_blend_reg_u));
        f = f.saturating_add(scrub(self.v_cont_log_sigma));
        f
    }
}

// ============================================================================
// Flat 1-`match` Readout Forward / Backward / Update Functions (Zero `dyn`)
// ============================================================================

/// Forward evaluation of the configured `HeadKind` on `feat_gated` (0 heap allocs).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn head_forward_into(
    hcfg: &HeadConfig,
    fdim: usize,
    exact: bool,
    bank: &BankWeightsRef<'_>,
    feat_gated: &[f32],
    mask: Option<&[bool]>,
    logits: &mut [f32],
    probs: &mut [f32],
    psis: &mut [f32],
    reg_pred: &mut [f32],
) {
    let na = hcfg.sanitized_classes();
    let k_reg = hcfg.sanitized_reg_dim();

    match hcfg.kind {
        HeadKind::Classifier => {
            for c in 0..na {
                let off = c.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wc) = bank.actor_w.get(off..off + fdim) {
                    dot = fast_dot(wc, feat_gated);
                }
                let lg = sanitize_f32(total_get_copy(bank.actor_b, c, 0.0) + dot).clamp(-64.0, 64.0);
                let _ = total_set(logits, c, lg);
            }
            rational_probs_p4_masked_into(logits, mask, probs, psis);
        }
        HeadKind::MultiReg => {
            for k in 0..k_reg {
                let off = k.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wk) = bank.reg_w.get(off..off + fdim) {
                    dot = fast_dot(wk, feat_gated);
                }
                let y = sanitize_f32(total_get_copy(bank.reg_b, k, 0.0) + dot).clamp(-1e5, 1e5);
                let _ = total_set(reg_pred, k, y);
            }
        }
        HeadKind::ProtoMetric => {
            let nsq = sanitize_f32(fast_dot(feat_gated, feat_gated) + 1e-6);
            let inv_r = inv_sqrt_select(nsq, exact);
            let sc = sanitize_f32(hcfg.proto_scale).clamp(0.5, 64.0);
            for c in 0..na {
                let off = c.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(pc) = bank.proto.get(off..off + fdim) {
                    dot = fast_dot(pc, feat_gated);
                }
                let lg = sanitize_f32(sc * dot * inv_r).clamp(-64.0, 64.0);
                let _ = total_set(logits, c, lg);
            }
            rational_probs_p4_masked_into(logits, mask, probs, psis);
        }
        HeadKind::DualActorCritic => {
            for c in 0..na {
                let off = c.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wc) = bank.actor_w.get(off..off + fdim) {
                    dot = fast_dot(wc, feat_gated);
                }
                let lg = sanitize_f32(total_get_copy(bank.actor_b, c, 0.0) + dot).clamp(-64.0, 64.0);
                let _ = total_set(logits, c, lg);
            }
            rational_probs_p4_masked_into(logits, mask, probs, psis);
            for k in 0..k_reg {
                let off = k.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wk) = bank.reg_w.get(off..off + fdim) {
                    dot = fast_dot(wk, feat_gated);
                }
                let y = sanitize_f32(total_get_copy(bank.reg_b, k, 0.0) + dot).clamp(-1e5, 1e5);
                let _ = total_set(reg_pred, k, y);
            }
        }
        HeadKind::ContinuousActorCritic => {
            for j in 0..na {
                let off = j.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wj) = bank.actor_w.get(off..off + fdim) {
                    dot = fast_dot(wj, feat_gated);
                }
                let z = sanitize_f32(total_get_copy(bank.actor_b, j, 0.0) + dot).clamp(-64.0, 64.0);
                let _ = total_set(logits, j, z);
                let (mu, dmu_dz) = rational_sat_and_deriv(z, exact);
                let _ = total_set(probs, j, mu);
                let _ = total_set(psis, j, dmu_dz);
            }
            for k in 0..k_reg {
                let off = k.saturating_mul(fdim);
                let mut dot = 0.0_f32;
                if let Some(wk) = bank.reg_w.get(off..off + fdim) {
                    dot = fast_dot(wk, feat_gated);
                }
                let y = sanitize_f32(total_get_copy(bank.reg_b, k, 0.0) + dot).clamp(-1e5, 1e5);
                let _ = total_set(reg_pred, k, y);
            }
        }
    }
}

/// Computes `d_feat = dJ / d(feat_gated)` from `logit_errs` and/or `reg_errs` (ascent direction).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn head_backward_to_feat(
    hcfg: &HeadConfig,
    fdim: usize,
    exact: bool,
    bank: &BankWeightsRef<'_>,
    feat_gated: &[f32],
    logit_errs: &[f32],
    reg_errs: &[f32],
    grad_feat: &mut [f32],
) {
    grad_feat.fill(0.0);
    let na = hcfg.sanitized_classes();
    let k_reg = hcfg.sanitized_reg_dim();

    match hcfg.kind {
        HeadKind::Classifier => {
            for c in 0..na {
                let ec = sanitize_f32(total_get_copy(logit_errs, c, 0.0)).clamp(-8.0, 8.0);
                if ec.abs() > 1e-12 {
                    let off = c.saturating_mul(fdim);
                    if let Some(wc) = bank.actor_w.get(off..off + fdim) {
                        fast_saxpy(grad_feat, wc, ec);
                    }
                }
            }
        }
        HeadKind::MultiReg => {
            for k in 0..k_reg {
                let ek = sanitize_f32(total_get_copy(reg_errs, k, 0.0)).clamp(-8.0, 8.0);
                if ek.abs() > 1e-12 {
                    let off = k.saturating_mul(fdim);
                    if let Some(wk) = bank.reg_w.get(off..off + fdim) {
                        fast_saxpy(grad_feat, wk, ek);
                    }
                }
            }
        }
        HeadKind::ProtoMetric => {
            // u = feat_gated / sqrt(||f||^2 + eps); logits_c = sc * <p_c, u>
            // dJ/df = inv_r * (g_u - <g_u, u> * u), where g_u = sc * sum_c lerr_c * p_c
            let nsq = sanitize_f32(fast_dot(feat_gated, feat_gated) + 1e-6);
            let inv_r = inv_sqrt_select(nsq, exact);
            let sc = sanitize_f32(hcfg.proto_scale).clamp(0.5, 64.0);
            for c in 0..na {
                let ec = sanitize_f32(total_get_copy(logit_errs, c, 0.0)).clamp(-8.0, 8.0);
                if ec.abs() > 1e-12 {
                    let off = c.saturating_mul(fdim);
                    if let Some(pc) = bank.proto.get(off..off + fdim) {
                        fast_saxpy(grad_feat, pc, sanitize_f32(sc * ec));
                    }
                }
            }
            // Project tangent to sphere: grad_feat = inv_r * (g_u - (inv_r^2 * <g_u, f>) * f)
            let dot_gf = fast_dot(grad_feat, feat_gated);
            let proj_coeff = sanitize_f32(dot_gf * inv_r * inv_r);
            for i in 0..fdim {
                let gu = total_get_copy(grad_feat, i, 0.0);
                let fi = total_get_copy(feat_gated, i, 0.0);
                let _ = total_set(grad_feat, i, sanitize_f32(inv_r * (gu - proj_coeff * fi)));
            }
        }
        HeadKind::DualActorCritic | HeadKind::ContinuousActorCritic => {
            for c in 0..na {
                let ec = sanitize_f32(total_get_copy(logit_errs, c, 0.0)).clamp(-8.0, 8.0);
                if ec.abs() > 1e-12 {
                    let off = c.saturating_mul(fdim);
                    if let Some(wc) = bank.actor_w.get(off..off + fdim) {
                        fast_saxpy(grad_feat, wc, ec);
                    }
                }
            }
            for k in 0..k_reg {
                let ek = sanitize_f32(total_get_copy(reg_errs, k, 0.0)).clamp(-8.0, 8.0);
                if ek.abs() > 1e-12 {
                    let off = k.saturating_mul(fdim);
                    if let Some(wk) = bank.reg_w.get(off..off + fdim) {
                        fast_saxpy(grad_feat, wk, ek);
                    }
                }
            }
        }
    }
}

/// Updates 5-band rational IDBD meta-step (`step131`, 0% `exp`).
#[axiom_zero]
#[inline]
pub fn update_band_idbd_slice(
    beta_arr: &mut [f32],
    h_arr: &mut [f32],
    band: usize,
    mean_u: f32,
    mean_f2: f32,
    base_lr: f32,
    idbd_lr: f32,
) {
    let b_old = total_get_copy(beta_arr, band, 0.0);
    let h_old = total_get_copy(h_arr, band, 0.0);
    let (gp, _) = rational_pos_and_deriv(b_old);
    let step_v = sanitize_f32(base_lr * gp);
    let new_b = sanitize_f32(b_old + idbd_lr * mean_u * h_old).clamp(-3.5, 1.5);
    let keep_h = sanitize_f32(1.0 - step_v * mean_f2).clamp(0.0, 1.0);
    let new_h = sanitize_f32(h_old * keep_h + step_v * mean_u).clamp(-2.0, 2.0);
    let _ = total_set(beta_arr, band, new_b);
    let _ = total_set(h_arr, band, new_h);
}

/// Updates `ClassifierHead` / `DualActorCritic` actor weights using the shared `HeadOptScratchMut` (`v_actor_w`, `v_actor_b`)
/// and 5-band rational IDBD.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn update_classifier_head(
    hcfg: &HeadConfig,
    wd: f32,
    exact: bool,
    fdim: usize,
    bounds: &[(usize, usize); MODULAR_NUM_BANDS],
    feat_gated: &[f32],
    logit_errs: &[f32],
    w_actor_scale: f32,
    bank: &mut BankWeightsMut<'_>,
    hopt: &mut HeadOptScratchMut<'_>,
) {
    let na = hcfg.sanitized_classes();
    if na == 0 || bank.actor_w.is_empty() {
        return;
    }
    let ro_lr = sanitize_f32(hcfg.ro_lr * w_actor_scale);
    let use_idbd = hcfg.enable_idbd;
    let idbd_lr = hcfg.idbd_lr;

    let mut band_gains = [1.0_f32; MODULAR_NUM_BANDS];
    if use_idbd {
        for b in 0..MODULAR_NUM_BANDS {
            let (gp, _) = rational_pos_and_deriv(total_get_copy(bank.idbd_beta_actor, b, 0.0));
            let _ = total_set(&mut band_gains, b, gp);
        }
    }
    let mut band_u = [0.0_f32; MODULAR_NUM_BANDS];
    let mut band_f2 = [0.0_f32; MODULAR_NUM_BANDS];
    let mut band_cnt = [0usize; MODULAR_NUM_BANDS];

    let shared_v = hcfg.enable_shared_actor_rms && hopt.v_actor_w.len() == fdim;
    if shared_v {
        let mut mean_e2 = 0.0_f32;
        for c in 0..na {
            let ec = total_get_copy(logit_errs, c, 0.0);
            mean_e2 = sanitize_f32(mean_e2 + ec * ec);
        }
        mean_e2 = sanitize_f32(mean_e2 * total_div_f32(1.0, na.max(1) as f32, 0.5));
        for i in 0..fdim {
            let f_i = total_get_copy(feat_gated, i, 0.0);
            let g2 = sanitize_f32(mean_e2 * f_i * f_i);
            if let Some(vw) = hopt.v_actor_w.get_mut(i) {
                *vw = sanitize_f32(0.98 * (*vw) + 0.02 * g2).clamp(0.0, 64.0);
            }
        }
    }

    for c in 0..na {
        let ec = total_get_copy(logit_errs, c, 0.0);
        let off = c.saturating_mul(fdim);
        let track_idbd = use_idbd && (!hcfg.enable_idbd_binary_fix || c == 0);
        for b in 0..MODULAR_NUM_BANDS {
            let (lo, hi) = total_get_copy(bounds, b, (0, 0));
            if hi <= lo {
                continue;
            }
            let eff_lr = sanitize_f32(ro_lr * total_get_copy(&band_gains, b, 1.0));
            let mut acc_u = 0.0_f32;
            let mut acc_f2 = 0.0_f32;
            if shared_v {
                if let (Some(aw), Some(vw), Some(fg)) = (
                    bank.actor_w.get_mut(off + lo..off + hi),
                    hopt.v_actor_w.get(lo..hi),
                    feat_gated.get(lo..hi),
                ) {
                    for ((pw, &v_cur), &f_i) in aw.iter_mut().zip(vw.iter()).zip(fg.iter()) {
                        let g = ec * f_i;
                        let u_i = sanitize_f32(g * inv_sqrt_select(v_cur + 0.04, exact)).clamp(-3.0, 3.0);
                        if track_idbd {
                            acc_u += u_i;
                            acc_f2 += f_i * f_i;
                        }
                        nlms_step(pw, u_i, eff_lr, wd, 8.0);
                    }
                }
            } else if let (Some(aw), Some(vw), Some(fg)) = (
                bank.actor_w.get_mut(off + lo..off + hi),
                hopt.v_actor_w.get_mut(off + lo..off + hi),
                feat_gated.get(lo..hi),
            ) {
                for ((pw, v_slot), &f_i) in aw.iter_mut().zip(vw.iter_mut()).zip(fg.iter()) {
                    let g = ec * f_i;
                    if track_idbd {
                        let u_i = sanitize_f32(g * inv_sqrt_select(*v_slot + 0.04, exact)).clamp(-3.0, 3.0);
                        acc_u += u_i;
                        acc_f2 += f_i * f_i;
                    }
                    rmsprop_step(pw, v_slot, g, eff_lr, wd, 8.0, exact);
                }
            }
            if track_idbd {
                let prev_u = total_get_copy(&band_u, b, 0.0);
                let prev_f2 = total_get_copy(&band_f2, b, 0.0);
                let prev_cnt = total_get_copy(&band_cnt, b, 0);
                let _ = total_set(&mut band_u, b, prev_u + acc_u);
                let _ = total_set(&mut band_f2, b, prev_f2 + acc_f2);
                let _ = total_set(&mut band_cnt, b, prev_cnt.saturating_add(hi - lo));
            }
        }
        if let (Some(pb), Some(vb)) = (bank.actor_b.get_mut(c), hopt.v_actor_b.get_mut(c)) {
            rmsprop_step(pb, vb, ec, 0.35 * ro_lr, 0.0, 4.0, exact);
        }
    }

    if use_idbd {
        for b in 0..MODULAR_NUM_BANDS {
            let cnt = total_get_copy(&band_cnt, b, 0);
            if cnt > 0 {
                let inv_c = total_div_f32(1.0, cnt as f32, 0.0);
                update_band_idbd_slice(
                    bank.idbd_beta_actor,
                    bank.idbd_h_actor,
                    b,
                    total_get_copy(&band_u, b, 0.0) * inv_c,
                    total_get_copy(&band_f2, b, 0.0) * inv_c,
                    ro_lr,
                    idbd_lr,
                );
            }
        }
    }
}

/// Updates `ProtoMetricHead` unit-sphere prototypes online (EMA pull onto `u = f / ||f||` + `S^{D-1}` renorm).
#[axiom_zero]
pub fn update_proto_metric_head(
    hcfg: &HeadConfig,
    fdim: usize,
    exact: bool,
    feat_gated: &[f32],
    target_class: usize,
    bank: &mut BankWeightsMut<'_>,
) {
    let na = hcfg.sanitized_classes();
    if target_class >= na || bank.proto.is_empty() {
        return;
    }
    let nsq = sanitize_f32(fast_dot(feat_gated, feat_gated) + 1e-6);
    let inv_r = inv_sqrt_select(nsq, exact);
    let visits = total_get_copy(bank.proto_visits, target_class, 0.0);
    let _ = total_set(bank.proto_visits, target_class, sanitize_f32(visits + 1.0));

    let base_lr = sanitize_f32(hcfg.proto_ema_lr).clamp(0.01, 0.5);
    let lr = total_div_unit_shifted_f32(base_lr, 0.02 * visits).clamp(0.02, 0.5);
    let keep = sanitize_f32(1.0 - lr);

    let off = target_class.saturating_mul(fdim);
    if let Some(pc) = bank.proto.get_mut(off..off + fdim) {
        let mut p_nsq = 0.0_f32;
        for (p, &fi) in pc.iter_mut().zip(feat_gated.iter()) {
            let ui = sanitize_f32(fi * inv_r);
            let nv = sanitize_f32(keep * (*p) + lr * ui);
            *p = nv;
            p_nsq = sanitize_f32(p_nsq + nv * nv);
        }
        if p_nsq > 1e-12 {
            let inv_p = inv_sqrt_select(p_nsq, exact);
            fast_scale(pc, inv_p);
        }
    }
}

/// Updates `MultiRegHead` / `DualActorCritic` regressor weights (`R^K`, `K >= 1`) with NLMS + 5-band IDBD.
/// `reg_errs[k]` is in ASCENT direction (`-dL / d(pred[k])`), scaled cleanly for arbitrary `K >= 1`.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn update_multi_reg_head(
    hcfg: &HeadConfig,
    wd: f32,
    lk_on: bool,
    fdim: usize,
    bounds: &[(usize, usize); MODULAR_NUM_BANDS],
    feat_gated: &[f32],
    reg_errs: &[f32],
    w_crit_scale: f32,
    bank: &mut BankWeightsMut<'_>,
) {
    let k_reg = hcfg.sanitized_reg_dim();
    if k_reg == 0 || bank.reg_w.is_empty() {
        return;
    }
    let feat_norm_sq = sanitize_f32(fast_dot(feat_gated, feat_gated));
    let inv_nlms = total_div_unit_shifted_f32(1.0, feat_norm_sq);
    let base_reg_lr = if lk_on {
        sanitize_f32(0.16 * hcfg.critic_lr * inv_nlms * w_crit_scale)
    } else {
        sanitize_f32(0.15 * hcfg.critic_lr * inv_nlms)
    };
    // Compensate 1/K loss averaging on per-output weights so convergence speed is K-invariant (for K=1, scale == 1.0!)
    let per_out_lr = sanitize_f32(base_reg_lr * (k_reg as f32));
    let use_idbd = hcfg.enable_idbd;
    let idbd_lr = hcfg.idbd_lr;

    let mut band_u = [0.0_f32; MODULAR_NUM_BANDS];
    let mut band_f2 = [0.0_f32; MODULAR_NUM_BANDS];
    let mut band_cnt = [0usize; MODULAR_NUM_BANDS];

    for k in 0..k_reg {
        let ek = sanitize_f32(total_get_copy(reg_errs, k, 0.0)).clamp(-4.0, 4.0);
        let off = k.saturating_mul(fdim);
        for b in 0..MODULAR_NUM_BANDS {
            let (lo, hi) = total_get_copy(bounds, b, (0, 0));
            if hi <= lo {
                continue;
            }
            let raw_gain = if use_idbd {
                rational_pos_and_deriv(total_get_copy(bank.idbd_beta_reg, b, 0.0)).0
            } else {
                1.0
            };
            let gain = if lk_on { raw_gain.clamp(0.70, 1.20) } else { raw_gain };
            let step_lr = sanitize_f32(per_out_lr * gain);
            let wd_b = wd * 0.5;
            let track_idbd = use_idbd && k == 0;
            let mut acc_u = 0.0_f32;
            let mut acc_f2 = 0.0_f32;
            if let (Some(rw), Some(fg)) = (bank.reg_w.get_mut(off + lo..off + hi), feat_gated.get(lo..hi)) {
                for (pw, &f_i) in rw.iter_mut().zip(fg.iter()) {
                    let g = ek * f_i;
                    if track_idbd {
                        acc_u += sanitize_f32(g * 3.5).clamp(-3.0, 3.0);
                        acc_f2 += f_i * f_i;
                    }
                    nlms_step(pw, g, step_lr, wd_b, 8.0);
                }
            }
            if track_idbd {
                let prev_u = total_get_copy(&band_u, b, 0.0);
                let prev_f2 = total_get_copy(&band_f2, b, 0.0);
                let prev_cnt = total_get_copy(&band_cnt, b, 0);
                let _ = total_set(&mut band_u, b, prev_u + acc_u);
                let _ = total_set(&mut band_f2, b, prev_f2 + acc_f2);
                let _ = total_set(&mut band_cnt, b, prev_cnt.saturating_add(hi - lo));
            }
        }
        if let Some(pb) = bank.reg_b.get_mut(k) {
            nlms_step(pb, ek, 0.5 * per_out_lr, 0.0, 4.0);
        }
    }

    if use_idbd {
        for b in 0..MODULAR_NUM_BANDS {
            let cnt = total_get_copy(&band_cnt, b, 0);
            if cnt > 0 {
                let inv_c = total_div_f32(1.0, cnt as f32, 0.0);
                update_band_idbd_slice(
                    bank.idbd_beta_reg,
                    bank.idbd_h_reg,
                    b,
                    total_get_copy(&band_u, b, 0.0) * inv_c,
                    total_get_copy(&band_f2, b, 0.0) * inv_c,
                    base_reg_lr,
                    idbd_lr,
                );
            }
        }
    }
}

// ============================================================================
// M2.1-B: Cross-Bank Soft Blending / Resonance (Read-Only on Sleeping Banks!)
// ============================================================================

/// Smooth bounded resonance gain `alpha(u) = 2 * sat(0.5 * u) in (-2, 2)` with
/// exact derivative `alpha'(u) = sat'(0.5 * u)`: `alpha(0) = 0`, `alpha'(0) = 1.0`,
/// and exact `±1.0` transfer / sign-inversion lies inside the high-slope zone (`u ≈ ±1.155`).
#[axiom_zero]
#[inline]
pub fn blend_alpha_and_deriv(u: f32, exact: bool) -> (f32, f32) {
    let (s, ds) = rational_sat_and_deriv(sanitize_f32(0.5 * u), exact);
    (sanitize_f32(2.0 * s), ds)
}

/// Evaluates sleeping bank `other` on the basis-compatible prefix `feat_gated[..blend_dim]` (`H4` fix),
/// caches its raw outputs into `other_logits_out` / `other_reg_out`, and adds
/// `alpha(u_actor) * L_other` / `alpha(u_reg) * Y_other` into `logits` / `reg_pred`.
/// Sleeping bank weights are strictly read-only!
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn head_blend_accumulate_other_bank(
    hcfg: &HeadConfig,
    fdim: usize,
    blend_dim: usize,
    exact: bool,
    allow_actor: bool,
    allow_reg: bool,
    other: &BankWeightsRef<'_>,
    u_actor: f32,
    u_reg: f32,
    feat_gated: &[f32],
    other_logits_out: &mut [f32],
    other_reg_out: &mut [f32],
    logits: &mut [f32],
    reg_pred: &mut [f32],
) {
    let na = hcfg.sanitized_classes();
    let k_reg = hcfg.sanitized_reg_dim();
    let bdim = blend_dim.min(fdim).min(feat_gated.len());
    let fg_sub = feat_gated.get(..bdim).unwrap_or(&[]);

    if allow_actor && hcfg.kind.has_actor_linear() && na > 0 && !other.actor_w.is_empty() {
        let (alpha_a, _) = blend_alpha_and_deriv(u_actor, exact);
        for c in 0..na {
            let off = c.saturating_mul(fdim);
            let mut dot = 0.0_f32;
            if let Some(wc) = other.actor_w.get(off..off + bdim) {
                dot = fast_dot(wc, fg_sub);
            }
            let lb = sanitize_f32(total_get_copy(other.actor_b, c, 0.0) + dot).clamp(-64.0, 64.0);
            if c < other_logits_out.len() {
                let _ = total_set(other_logits_out, c, lb);
            }
            let prev = total_get_copy(logits, c, 0.0);
            let _ = total_set(logits, c, sanitize_f32(prev + alpha_a * lb).clamp(-64.0, 64.0));
        }
    }

    if allow_reg && hcfg.kind.has_reg() && k_reg > 0 && !other.reg_w.is_empty() {
        let (alpha_r, _) = blend_alpha_and_deriv(u_reg, exact);
        for k in 0..k_reg {
            let off = k.saturating_mul(fdim);
            let mut dot = 0.0_f32;
            if let Some(wk) = other.reg_w.get(off..off + bdim) {
                dot = fast_dot(wk, fg_sub);
            }
            let yb = sanitize_f32(total_get_copy(other.reg_b, k, 0.0) + dot).clamp(-1e5, 1e5);
            if k < other_reg_out.len() {
                let _ = total_set(other_reg_out, k, yb);
            }
            let prev = total_get_copy(reg_pred, k, 0.0);
            let _ = total_set(reg_pred, k, sanitize_f32(prev + alpha_r * yb).clamp(-1e5, 1e5));
        }
    }
}

/// Exact backward through a single sleeping bank `other` in Cross-Bank Soft Blending:
/// returns `(g_blend_actor_u, g_blend_reg_u)` and accumulates `alpha * W_other[..blend_dim]^T * err` into `grad_feat[..blend_dim]`.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn head_blend_backward_other_bank(
    hcfg: &HeadConfig,
    fdim: usize,
    blend_dim: usize,
    exact: bool,
    allow_actor: bool,
    allow_reg: bool,
    other: &BankWeightsRef<'_>,
    u_actor: f32,
    u_reg: f32,
    other_logits: &[f32],
    other_reg: &[f32],
    logit_errs: &[f32],
    reg_errs: &[f32],
    grad_feat: &mut [f32],
) -> (f32, f32) {
    let na = hcfg.sanitized_classes();
    let k_reg = hcfg.sanitized_reg_dim();
    let bdim = blend_dim.min(fdim).min(grad_feat.len());
    let mut g_ua = 0.0_f32;
    let mut g_ur = 0.0_f32;

    if allow_actor && hcfg.kind.has_actor_linear() && na > 0 && !logit_errs.is_empty() && !other.actor_w.is_empty() {
        let (alpha_a, d_alpha_a) = blend_alpha_and_deriv(u_actor, exact);
        let mut dot_l = 0.0_f32;
        for c in 0..na {
            let ec = sanitize_f32(total_get_copy(logit_errs, c, 0.0)).clamp(-8.0, 8.0);
            let lb = total_get_copy(other_logits, c, 0.0);
            dot_l = sanitize_f32(dot_l + ec * lb);
            let sc = sanitize_f32(alpha_a * ec);
            if sc.abs() > 1e-12 {
                let off = c.saturating_mul(fdim);
                if let (Some(gf), Some(wc)) = (grad_feat.get_mut(..bdim), other.actor_w.get(off..off + bdim)) {
                    fast_saxpy(gf, wc, sc);
                }
            }
        }
        g_ua = sanitize_f32(d_alpha_a * dot_l).clamp(-8.0, 8.0);
    }

    if allow_reg && hcfg.kind.has_reg() && k_reg > 0 && !reg_errs.is_empty() && !other.reg_w.is_empty() {
        let (alpha_r, d_alpha_r) = blend_alpha_and_deriv(u_reg, exact);
        let mut dot_r = 0.0_f32;
        for k in 0..k_reg {
            let ek = sanitize_f32(total_get_copy(reg_errs, k, 0.0)).clamp(-8.0, 8.0);
            let yb = total_get_copy(other_reg, k, 0.0);
            dot_r = sanitize_f32(dot_r + ek * yb);
            let sc = sanitize_f32(alpha_r * ek);
            if sc.abs() > 1e-12 {
                let off = k.saturating_mul(fdim);
                if let (Some(gf), Some(wk)) = (grad_feat.get_mut(..bdim), other.reg_w.get(off..off + bdim)) {
                    fast_saxpy(gf, wk, sc);
                }
            }
        }
        g_ur = sanitize_f32(d_alpha_r * dot_r).clamp(-8.0, 8.0);
    }

    (g_ua, g_ur)
}

/// Modality eligibility predicate for M2.1-B Cross-Bank Soft Blending (`M3.1` modal isolation).
#[axiom_zero]
#[inline]
pub fn bank_blend_eligible(
    meta: &crate::modular::regime::BankMeta,
    domain: crate::modular::regime::FeedbackDomain,
    is_actor: bool,
) -> bool {
    if meta.train_steps == 0 {
        return false;
    }
    match domain {
        crate::modular::regime::FeedbackDomain::Reinforcement => meta.rl_steps > 0,
        crate::modular::regime::FeedbackDomain::Classification
        | crate::modular::regime::FeedbackDomain::Regression
        | crate::modular::regime::FeedbackDomain::Custom => {
            if is_actor {
                meta.cls_steps > 0
            } else {
                meta.reg_steps > 0
            }
        }
    }
}

/// RMSProp update for active bank's Cross-Bank Soft Blending scalars (`blend_actor_u` / `blend_reg_u`).
/// Uses exact `&[BankMeta]` lookup (works for arbitrary `max_banks > 64`, `M2` fix) and modal isolation (`M3.1`).
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn update_bank_blending_rmsprop(
    active: usize,
    banks: &[crate::modular::regime::BankMeta],
    domain: crate::modular::regime::FeedbackDomain,
    is_actor: bool,
    u_slice: &mut [f32],
    v_slice: &mut [f32],
    g_slice: &[f32],
    grad_scale: f32,
    lr: f32,
    wd: f32,
    exact: bool,
) {
    let nb = u_slice.len().min(v_slice.len()).min(g_slice.len());
    for b in 0..nb {
        let populated = banks
            .get(b)
            .map(|m| bank_blend_eligible(m, domain, is_actor))
            .unwrap_or(false);
        if b == active || !populated {
            continue;
        }
        let g = sanitize_f32(total_get_copy(g_slice, b, 0.0) * grad_scale);
        if let (Some(p), Some(v)) = (u_slice.get_mut(b), v_slice.get_mut(b)) {
            rmsprop_step(p, v, g, lr, wd, 6.0, exact);
        }
    }
}

// ============================================================================
// M4-A: ContinuousActorCritic (Rational Cauchy Policy + Conditional OU Process)
// ============================================================================

/// Algebraic zero-trig `Cauchy(0, 1)` sampler via uniform unit-disk ratio `u2 / u1` (`0% tan`).
#[axiom_zero]
#[inline]
pub fn cauchy_sample_unit(rng: &mut u64) -> f32 {
    for _ in 0..8 {
        let u1 = rand_signed_f32(rng);
        let u2 = rand_signed_f32(rng);
        let r2 = sanitize_f32(u1 * u1 + u2 * u2);
        if r2 > 1e-6 && r2 <= 1.0 && u1.abs() > 1e-4 {
            return total_clamp_f32(total_div_f32(u2, u1, 0.0), -12.0, 12.0);
        }
    }
    let u = total_clamp_f32(rand_signed_f32(rng), -0.95, 0.95);
    let den = (1.0 - u * u).max(0.05);
    total_clamp_f32(total_div_f32(2.0 * u, den, 0.0), -12.0, 12.0)
}

/// Pure analytical Cauchy/Gaussian score & kernel evaluator for `(z, s, prev_ou, a_raw)`.
/// Returns `(kernel, mu_cond, sig_innov, dlogk_dz, dlogk_ds, sig_j, dsig_ds)`.
#[axiom_zero]
#[inline]
pub fn eval_continuous_cauchy_kernel_and_grads(
    z: f32,
    s: f32,
    prev_ou: f32,
    a_raw: f32,
    rho_raw: f32,
    exact: bool,
    use_gaussian_score_ctrl: bool,
) -> (f32, f32, f32, f32, f32, f32, f32) {
    let (mu, dmu_dz) = rational_sat_and_deriv(z, exact);
    let (rp, drp_ds) = rational_pos_and_deriv(s);
    let raw_sig = sanitize_f32(0.5 * rp);
    let sig_j = total_clamp_f32(raw_sig, 0.05, 1.0);
    let dsig_ds = if raw_sig > 0.05 && raw_sig < 1.0 {
        sanitize_f32(0.5 * drp_ds)
    } else {
        0.0
    };
    let rho = total_clamp_f32(rho_raw, 0.0, 0.95);
    let kappa = if rho > 1e-6 {
        sqrt_newton_f32((1.0 - rho * rho).max(0.05))
    } else {
        1.0
    };
    let sig_innov = sanitize_f32(kappa * sig_j).max(0.02);
    let mu_cond = sanitize_f32(mu + rho * sanitize_f32(prev_ou));
    let delta = sanitize_bounded_f32(sanitize_f32(a_raw) - mu_cond, 1e15);
    let sig2 = sanitize_f32(sig_innov * sig_innov);
    let d2 = sanitize_f32(delta * delta);
    let den = sanitize_f32(sig2 + d2);
    let kernel = total_div_f32(sig_innov, den, 0.0);

    let (score_mu, score_sig_innov) = if !use_gaussian_score_ctrl {
        let sm = total_div_f32(2.0 * delta, den, 0.0);
        let ss = total_div_f32(d2 - sig2, sanitize_f32(sig_innov * den), 0.0);
        (sm, ss)
    } else {
        let sm = total_clamp_f32(total_div_f32(delta, sig2, 0.0), -25.0, 25.0);
        let ss = total_clamp_f32(
            total_div_f32(d2 - sig2, sanitize_f32(sig2 * sig_innov), 0.0),
            -25.0,
            25.0,
        );
        (sm, ss)
    };

    let dlogk_dz = sanitize_f32(score_mu * dmu_dz);
    let d_sig_innov_ds = if kappa * sig_j > 0.02 {
        sanitize_f32(kappa * dsig_ds)
    } else {
        0.0
    };
    let dlogk_ds = sanitize_f32(score_sig_innov * d_sig_innov_ds);
    (kernel, mu_cond, sig_innov, dlogk_dz, dlogk_ds, sig_j, dsig_ds)
}

/// Samples or evaluates continuous actions `a_exec in [-1, 1]^{action_dim}` via Cauchy + OU,
/// updates `cont_ou_state`, writes `cont_act_raw`, `cont_act_exec`, `logit_errs`, and
/// accumulates `d log pi / ds_j` into `e_cont_log_sigma` when `train && enable_rl_traces`.
#[axiom_zero]
#[allow(clippy::too_many_arguments)]
pub fn continuous_cauchy_step(
    hcfg: &HeadConfig,
    exact: bool,
    train: bool,
    rng: &mut u64,
    logits: &[f32],
    cont_log_sigma: &[f32],
    cont_ou_state: &mut [f32],
    cont_act_raw: &mut [f32],
    cont_act_exec: &mut [f32],
    logit_errs: &mut [f32],
    e_cont_log_sigma: &mut [f32],
) {
    let na = hcfg.sanitized_action_dim();
    let rho = total_clamp_f32(hcfg.ou_rho, 0.0, 0.95);
    for j in 0..na {
        let z = total_get_copy(logits, j, 0.0);
        let s = total_get_copy(cont_log_sigma, j, 0.0);
        let prev_ou = total_get_copy(cont_ou_state, j, 0.0);
        let (mu, _) = rational_sat_and_deriv(z, exact);
        let (rp, _) = rational_pos_and_deriv(s);
        let sig_j = total_clamp_f32(0.5 * rp, 0.05, 1.0);
        let kappa = if rho > 1e-6 {
            sqrt_newton_f32((1.0 - rho * rho).max(0.05))
        } else {
            1.0
        };
        let sig_innov = sanitize_f32(kappa * sig_j).max(0.02);
        let (a_raw, next_ou) = if train {
            let c = cauchy_sample_unit(rng);
            let innov = sanitize_f32(sig_innov * c);
            let mu_cond = sanitize_f32(mu + rho * sanitize_f32(prev_ou));
            (
                sanitize_f32(mu_cond + innov),
                total_clamp_f32(rho * sanitize_f32(prev_ou) + innov, -2.0, 2.0),
            )
        } else {
            (mu, 0.0)
        };
        let a_exec = total_clamp_f32(a_raw, -1.0, 1.0);
        let _ = total_set(cont_ou_state, j, next_ou);
        let _ = total_set(cont_act_raw, j, a_raw);
        let _ = total_set(cont_act_exec, j, a_exec);

        if train {
            let (_, _, _, dlogk_dz, dlogk_ds, _, _) = eval_continuous_cauchy_kernel_and_grads(
                z,
                s,
                prev_ou,
                a_raw,
                rho,
                exact,
                hcfg.use_gaussian_score_ctrl,
            );
            let _ = total_set(logit_errs, j, total_clamp_f32(dlogk_dz, -16.0, 16.0));
            let old_e = total_get_copy(e_cont_log_sigma, j, 0.0);
            let _ = total_set(
                e_cont_log_sigma,
                j,
                total_clamp_f32(old_e + dlogk_ds, -16.0, 16.0),
            );
        } else {
            let _ = total_set(logit_errs, j, 0.0);
        }
    }
}
