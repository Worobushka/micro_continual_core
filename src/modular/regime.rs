// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Layer 4 (`RegimeController`): independent continual-learning regime controller
//! managing Bartlett Page-Hinkley drift detection, frozen Probe-Before-Allocate switching,
//! parallel read-only `Par6` candidate evaluation, P4 Lyapunov backbone gating,
//! Libel-Körner (LK) rational step-size balancing, and Surprise-RL modulation.
//!
//! Stores ONLY lightweight per-bank metadata (`BankMeta`, ~88 bytes/bank) — **0 bytes** of
//! optimizer state (`v_*`) and **0 bytes** of RTRL/RL traces in sleeping banks!

use axiom_zero::{axiom_zero, sanitize_f32, total_div_f32, total_rem_usize};

use crate::algebra::{lyapunov_backbone_gate, rational_lk_balance_step};
use crate::math::inv_sqrt_newton_2step_f32;
use crate::modular::config::RegimeConfig;

/// Variance-frozen Page-Hinkley drift detector with Bartlett autocorrelation correction (`#[axiom_zero]`, 0% `.sqrt()`).
#[derive(Clone, Debug)]
pub struct BartlettPageHinkley {
    pub mu_bank: f32,
    pub var_bank: f32,
    pub cov1_bank: f32,
    pub prev_err: f32,
    pub has_prev_err: bool,
    pub cusum: f32,
    pub delta: f32,
    pub threshold: f32,
    pub min_warmup: usize,
    pub episodes_seen: usize,
}

#[axiom_zero]
impl BartlettPageHinkley {
    pub fn new(delta: f32, threshold: f32, min_warmup: usize) -> Self {
        Self {
            mu_bank: 0.0,
            var_bank: 0.04,
            cov1_bank: 0.0,
            prev_err: 0.0,
            has_prev_err: false,
            cusum: 0.0,
            delta: sanitize_f32(delta).clamp(0.02, 0.45),
            threshold: sanitize_f32(threshold).clamp(0.5, 1e6),
            min_warmup: min_warmup.max(6),
            episodes_seen: 0,
        }
    }

    pub fn reset_cusum(&mut self) {
        self.cusum = 0.0;
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        if !self.mu_bank.is_finite() || self.mu_bank < -2.0 || self.mu_bank > 2.0 {
            self.mu_bank = 0.5;
            f = f.saturating_add(1);
        }
        if !self.var_bank.is_finite() || self.var_bank < 0.0 || self.var_bank > 16.0 {
            self.var_bank = 0.04;
            f = f.saturating_add(1);
        }
        if !self.cov1_bank.is_finite() || self.cov1_bank.abs() > 16.0 {
            self.cov1_bank = 0.0;
            f = f.saturating_add(1);
        }
        if !self.prev_err.is_finite() || self.prev_err.abs() > 16.0 {
            self.prev_err = 0.0;
            self.has_prev_err = false;
            f = f.saturating_add(1);
        }
        if !self.cusum.is_finite() || self.cusum < 0.0 || self.cusum > 1e6 {
            self.cusum = 0.0;
            f = f.saturating_add(1);
        }
        if !self.delta.is_finite() || self.delta < 0.02 || self.delta > 0.45 {
            self.delta = 0.14;
            f = f.saturating_add(1);
        }
        if !self.threshold.is_finite() || self.threshold < 0.5 || self.threshold > 1e6 {
            self.threshold = 2.2;
            f = f.saturating_add(1);
        }
        f
    }

    pub fn observe(&mut self, r_norm: f32, use_bartlett: bool) -> bool {
        let r = sanitize_f32(r_norm).clamp(0.0, 1.0);
        self.episodes_seen = self.episodes_seen.saturating_add(1);

        if self.episodes_seen == 1 {
            self.mu_bank = r;
            self.var_bank = 0.04;
            self.cov1_bank = 0.0;
            self.prev_err = 0.0;
            self.has_prev_err = false;
            self.cusum = 0.0;
            return false;
        }

        if self.episodes_seen <= self.min_warmup {
            let inv_n = total_div_f32(1.0, self.episodes_seen as f32, 0.1);
            let e = r - self.mu_bank;
            self.mu_bank = sanitize_f32(self.mu_bank + inv_n * e);
            let d = r - self.mu_bank;
            if self.has_prev_err {
                self.cov1_bank = sanitize_f32(0.92 * self.cov1_bank + 0.08 * e * self.prev_err);
            }
            self.var_bank = sanitize_f32(0.92 * self.var_bank + 0.08 * d * d).clamp(0.0025, 0.5);
            self.prev_err = e;
            self.has_prev_err = true;
            self.cusum = 0.0;
            return false;
        }

        if self.mu_bank < 0.42 {
            let e = r - self.mu_bank;
            self.mu_bank = sanitize_f32(self.mu_bank + 0.08 * e);
            self.prev_err = e;
            self.has_prev_err = true;
            self.cusum = 0.0;
            return false;
        }

        let drop_raw = sanitize_f32(self.mu_bank - r - self.delta);
        if use_bartlett {
            let rho_raw = total_div_f32(self.cov1_bank, self.var_bank.max(1e-4), 0.0);
            let rho = sanitize_f32(rho_raw).clamp(-0.8, 0.8);
            let kappa_bart = total_div_f32(1.0 + rho, (1.0 - rho).max(0.2), 1.0).clamp(0.111, 9.0);
            let lrv = sanitize_f32(self.var_bank * kappa_bart).clamp(0.025, 4.5);
            let inv_sigma_eff = inv_sqrt_newton_2step_f32(lrv);
            let z_drop = sanitize_f32(drop_raw * inv_sigma_eff * 0.25);
            self.cusum = sanitize_f32(self.cusum + z_drop).max(0.0);
        } else {
            self.cusum = sanitize_f32(self.cusum + drop_raw).max(0.0);
        }

        if self.cusum <= 1e-6 {
            let e = r - self.mu_bank;
            self.mu_bank = sanitize_f32(self.mu_bank + 0.06 * e);
            if self.has_prev_err {
                self.cov1_bank = sanitize_f32(0.95 * self.cov1_bank + 0.05 * e * self.prev_err);
            }
            self.var_bank = sanitize_f32(0.95 * self.var_bank + 0.05 * e * e).clamp(0.0025, 0.5);
            self.prev_err = e;
            self.has_prev_err = true;
        }

        self.cusum >= self.threshold
    }
}

/// Lightweight per-bank control & statistical metadata (0 bytes of weights, `v_*`, or traces).
#[derive(Clone, Debug)]
pub struct BankMeta {
    pub ph: BartlettPageHinkley,
    pub ret_ema: f32,
    pub td_var_ema: f32,
    pub lyap_err_ema: f32,
    pub lk_s: [f32; 3], // [actor, critic/reg, rtrl]
    pub age_eps: usize,
    pub cooldown_until: usize,
    pub last_used_ep: usize,
    pub train_steps: u64,
    pub cls_steps: u64,
    pub reg_steps: u64,
    pub rl_steps: u64,
}

#[axiom_zero]
impl BankMeta {
    pub fn new(cfg: &RegimeConfig) -> Self {
        Self {
            ph: BartlettPageHinkley::new(cfg.ph_delta, cfg.ph_threshold, cfg.ph_warmup),
            ret_ema: 0.5,
            td_var_ema: 0.25,
            lyap_err_ema: 0.25,
            lk_s: [0.5_f32; 3],
            age_eps: 0,
            cooldown_until: 0,
            last_used_ep: 0,
            train_steps: 0,
            cls_steps: 0,
            reg_steps: 0,
            rl_steps: 0,
        }
    }

    #[inline]
    pub fn has_domain(&self, domain: FeedbackDomain) -> bool {
        match domain {
            FeedbackDomain::Classification => self.cls_steps > 0,
            FeedbackDomain::Regression | FeedbackDomain::Custom => self.reg_steps > 0,
            FeedbackDomain::Reinforcement => self.rl_steps > 0,
        }
    }

    pub fn reset_evicted(&mut self, cfg: &RegimeConfig, current_ep: usize) {
        self.ph = BartlettPageHinkley::new(cfg.ph_delta, cfg.ph_threshold, cfg.ph_warmup);
        self.age_eps = 0;
        self.ret_ema = 0.5;
        self.td_var_ema = 0.25;
        self.lyap_err_ema = 0.25;
        self.lk_s = [0.5_f32; 3];
        self.cooldown_until = current_ep.saturating_add(20);
        self.last_used_ep = current_ep;
        self.train_steps = 0;
        self.cls_steps = 0;
        self.reg_steps = 0;
        self.rl_steps = 0;
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = self.ph.scrub_seu();
        if !self.lyap_err_ema.is_finite() || self.lyap_err_ema < 0.0 || self.lyap_err_ema > 16.0 {
            self.lyap_err_ema = 0.25;
            f = f.saturating_add(1);
        }
        if !self.td_var_ema.is_finite() || self.td_var_ema < 0.0 || self.td_var_ema > 16.0 {
            self.td_var_ema = 0.25;
            f = f.saturating_add(1);
        }
        if !self.ret_ema.is_finite() || self.ret_ema < 0.0 || self.ret_ema > 2.0 {
            self.ret_ema = 0.5;
            f = f.saturating_add(1);
        }
        for v in self.lk_s.iter_mut() {
            if !v.is_finite() || *v <= 0.0 || *v > 4.0 {
                *v = 0.5;
                f = f.saturating_add(1);
            }
        }
        f
    }
}

/// Abstract storage for `BankMeta` (enables 0-heap `StaticBanks<N>` and arbitrary-size `DynamicBanks`).
pub trait BankMetaStore {
    fn as_slice(&self) -> &[BankMeta];
    fn as_mut_slice(&mut self) -> &mut [BankMeta];
}

impl BankMetaStore for &mut [BankMeta] {
    #[inline(always)]
    fn as_slice(&self) -> &[BankMeta] {
        self
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [BankMeta] {
        self
    }
}

/// Stack-allocated fixed-capacity bank metadata store (0 heap allocs even in constructor!).
#[derive(Clone, Debug)]
pub struct StaticBanks<const B: usize> {
    banks: [BankMeta; B],
    len: usize,
}

#[axiom_zero]
impl<const B: usize> StaticBanks<B> {
    pub fn new(cfg: &RegimeConfig) -> Self {
        let used = cfg.sanitized_banks().min(B);
        let banks = core::array::from_fn(|_| BankMeta::new(cfg));
        Self { banks, len: used }
    }
}

impl<const B: usize> BankMetaStore for StaticBanks<B> {
    #[inline(always)]
    fn as_slice(&self) -> &[BankMeta] {
        self.banks.get(..self.len).unwrap_or(&[])
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [BankMeta] {
        let l = self.len;
        self.banks.get_mut(..l).unwrap_or(&mut [])
    }
}

/// Heap-backed bank metadata store supporting arbitrary `max_banks` (`1..1024+`).
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct DynamicBanks {
    banks: Vec<BankMeta>,
}

#[cfg(feature = "std")]
#[axiom_zero]
impl DynamicBanks {
    pub fn new(cfg: &RegimeConfig) -> Self {
        let nb = cfg.sanitized_banks();
        let mut banks = Vec::with_capacity(nb);
        for _ in 0..nb {
            banks.push(BankMeta::new(cfg));
        }
        Self { banks }
    }
}

#[cfg(feature = "std")]
impl BankMetaStore for DynamicBanks {
    #[inline(always)]
    fn as_slice(&self) -> &[BankMeta] {
        &self.banks
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [BankMeta] {
        &mut self.banks
    }
}

/// Action returned by `RegimeController` when active bank changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSwitchOutcome {
    pub drift_detected: bool,
    pub switched: bool,
    pub new_bank: usize,
    pub evicted_lru: bool,
}

/// Task domain for P4 Lyapunov/LK gating parameters (matching verified `v0.5.1` constants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackDomain {
    Classification,
    Regression,
    Reinforcement,
    Custom,
}

/// Independent continual regime controller (works over `DynamicBanks`, `StaticBanks<B>`, or `&mut [BankMeta]`).
#[derive(Clone, Debug)]
pub struct RegimeController<B: BankMetaStore> {
    pub banks: B,
    pub active_bank: usize,
    pub total_episodes: usize,
    pub bank_switches: usize,
    pub probe_eps_left: usize,
    pub probe_score_sum: f32,
    pub probe_score_cnt: usize,
    pub probe_origin_slot: usize,
    pub last_surp: f32,
    pub last_domain: FeedbackDomain,
}

#[axiom_zero]
impl<B: BankMetaStore> RegimeController<B> {
    pub fn new(banks: B) -> Self {
        Self {
            banks,
            active_bank: 0,
            total_episodes: 0,
            bank_switches: 0,
            probe_eps_left: 0,
            probe_score_sum: 0.0,
            probe_score_cnt: 0,
            probe_origin_slot: 0,
            last_surp: 1.0,
            last_domain: FeedbackDomain::Classification,
        }
    }

    #[inline(always)]
    pub fn num_banks(&self) -> usize {
        self.banks.as_slice().len()
    }

    #[inline(always)]
    pub fn active_idx(&self) -> usize {
        self.active_bank.min(self.num_banks().saturating_sub(1))
    }

    #[inline(always)]
    pub fn is_probing(&self) -> bool {
        self.probe_eps_left > 0
    }

    #[inline]
    pub fn active_meta(&self) -> Option<&BankMeta> {
        let idx = self.active_idx();
        self.banks.as_slice().get(idx)
    }

    #[inline]
    pub fn active_meta_mut(&mut self) -> Option<&mut BankMeta> {
        let idx = self.active_idx();
        self.banks.as_mut_slice().get_mut(idx)
    }

    /// Updates the current active task modality without incrementing bank training steps.
    #[inline]
    pub fn set_active_domain(&mut self, domain: FeedbackDomain) {
        self.last_domain = domain;
    }

    /// Marks one domain-specific online training update on the active bank (`M3.1` Thalamus isolation).
    #[inline]
    pub fn record_domain_train_step(&mut self, domain: FeedbackDomain) {
        self.last_domain = domain;
        if let Some(m) = self.active_meta_mut() {
            m.train_steps = m.train_steps.saturating_add(1);
            match domain {
                FeedbackDomain::Classification => {
                    m.cls_steps = m.cls_steps.saturating_add(1);
                }
                FeedbackDomain::Regression | FeedbackDomain::Custom => {
                    m.reg_steps = m.reg_steps.saturating_add(1);
                }
                FeedbackDomain::Reinforcement => {
                    m.rl_steps = m.rl_steps.saturating_add(1);
                }
            }
        }
    }

    /// Marks one online training update on the active bank (used by M2.1-B Cross-Bank Blending).
    #[inline]
    pub fn record_active_train_step(&mut self) {
        self.record_domain_train_step(self.last_domain);
    }

    /// Returns true iff bank `b` has performed at least one online training update (works for ANY `max_banks > 64`, `M2` fix).
    #[inline]
    pub fn is_bank_populated(&self, b: usize) -> bool {
        self.banks
            .as_slice()
            .get(b)
            .map(|m| m.train_steps > 0)
            .unwrap_or(false)
    }

    /// Read-only slice of all bank metadata entries (used for ceiling-free Cross-Bank Blending).
    #[inline]
    pub fn banks_slice(&self) -> &[BankMeta] {
        self.banks.as_slice()
    }

    /// Bitmask of banks `0..64` that have performed at least one training update (legacy convenience helper;
    /// internal blending uses `is_bank_populated` / `banks_slice` with no 64-bank ceiling!).
    #[inline]
    pub fn populated_bank_mask(&self) -> u64 {
        let mut mask = 0u64;
        for (bi, bm) in self.banks.as_slice().iter().enumerate() {
            if bi < 64 && bm.train_steps > 0 {
                mask |= 1u64 << bi;
            }
        }
        mask
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        for b in self.banks.as_mut_slice().iter_mut() {
            f = f.saturating_add(b.scrub_seu());
        }
        if !self.probe_score_sum.is_finite() || self.probe_score_sum.abs() > 1e6 {
            self.probe_score_sum = 0.0;
            f = f.saturating_add(1);
        }
        if !self.last_surp.is_finite() || self.last_surp < 0.0 || self.last_surp > 1e6 {
            self.last_surp = 1.0;
            f = f.saturating_add(1);
        }
        f
    }

    /// Computes P4 Lyapunov backbone gate `g_lyap` and Libel-Körner head/RTRL scales `(g_lyap, w_head, w_rtrl)`.
    pub fn p4_step_gates(&mut self, cfg: &RegimeConfig, err_sq: f32, domain: FeedbackDomain) -> (f32, f32, f32) {
        if !cfg.enable_lyap_lk {
            return (1.0, 1.0, 1.0);
        }
        let e2 = sanitize_f32(err_sq).max(0.0);
        let Some(meta) = self.active_meta_mut() else {
            return (1.0, 1.0, 1.0);
        };
        match domain {
            FeedbackDomain::Classification => {
                let g_lyap = lyapunov_backbone_gate(e2, meta.lyap_err_ema, 0.80, 2.5, 0.05);
                meta.lyap_err_ema = sanitize_f32(0.98 * meta.lyap_err_ema + 0.02 * e2).clamp(0.02, 2.0);
                let mut w_head = 1.0_f32;
                let mut w_rtrl = 1.0_f32;
                if let Some(sa) = meta.lk_s.get_mut(0) {
                    w_head = rational_lk_balance_step(sa, e2, 0.015, 0.35, 0.70, 1.40);
                }
                if let Some(sr) = meta.lk_s.get_mut(2) {
                    w_rtrl = rational_lk_balance_step(sr, e2, 0.015, 0.35, 0.65, 1.35);
                }
                (g_lyap, w_head, w_rtrl)
            }
            FeedbackDomain::Regression | FeedbackDomain::Custom => {
                let g_lyap = lyapunov_backbone_gate(e2, meta.lyap_err_ema, 0.60, 3.0, 0.05);
                meta.lyap_err_ema = sanitize_f32(0.98 * meta.lyap_err_ema + 0.02 * e2).clamp(0.01, 2.0);
                let mut w_head = 1.0_f32;
                let mut w_rtrl = 1.0_f32;
                if let Some(sc) = meta.lk_s.get_mut(1) {
                    w_head = rational_lk_balance_step(sc, e2, 0.015, 0.08, 0.65, 1.10);
                }
                if let Some(sr) = meta.lk_s.get_mut(2) {
                    w_rtrl = rational_lk_balance_step(sr, e2, 0.015, 0.08, 0.65, 1.15);
                }
                (g_lyap, w_head, w_rtrl)
            }
            FeedbackDomain::Reinforcement => {
                let g_lyap = lyapunov_backbone_gate(e2, meta.lyap_err_ema, 0.50, 3.0, 0.25);
                meta.lyap_err_ema = sanitize_f32(0.98 * meta.lyap_err_ema + 0.02 * e2).clamp(0.15, 4.0);
                let mut w_head = 1.0_f32;
                let mut w_rtrl = 1.0_f32;
                if let Some(sa) = meta.lk_s.get_mut(0) {
                    w_head = rational_lk_balance_step(sa, e2, 0.015, 0.45, 0.45, 1.25);
                }
                if let Some(sr) = meta.lk_s.get_mut(2) {
                    w_rtrl = rational_lk_balance_step(sr, e2, 0.015, 0.45, 0.45, 1.20);
                }
                (g_lyap, w_head, w_rtrl)
            }
        }
    }

    /// Computes Surprise-RL multiplier in `[1.0, 2.0]` (0% `exp`).
    pub fn surprise_rl_step(&mut self, cfg: &RegimeConfig, td_sq: f32) -> f32 {
        let mut surp = 1.0_f32;
        if cfg.enable_surprise_rl {
            if let Some(meta) = self.active_meta_mut() {
                let st = total_div_f32(td_sq, meta.td_var_ema + 0.05, 1.0);
                surp = total_div_f32(1.0 + 1.5 * st, 1.0 + 0.75 * st, 1.0).clamp(1.0, 2.0);
                meta.td_var_ema = sanitize_f32(0.98 * meta.td_var_ema + 0.02 * td_sq).clamp(0.01, 4.0);
            }
        }
        self.last_surp = surp;
        surp
    }

    fn select_next_or_probe_slot(
        &mut self,
        cfg: &RegimeConfig,
        avoid_slot: usize,
        domain: FeedbackDomain,
    ) -> (usize, bool) {
        let nb = self.num_banks();
        if nb <= 1 {
            return (self.active_idx(), false);
        }
        let ep = self.total_episodes;
        let probe_len = cfg.probe_episodes.max(1);

        // 1. Try mature candidate bank of the SAME task modality via frozen probe (M3.1 Thalamus fix)
        for bi in 0..nb {
            if bi != avoid_slot {
                if let Some(s) = self.banks.as_mut_slice().get_mut(bi) {
                    if s.age_eps > 0 && s.has_domain(domain) && ep >= s.cooldown_until {
                        s.ph.reset_cusum();
                        self.active_bank = bi;
                        self.probe_eps_left = probe_len;
                        self.probe_score_sum = 0.0;
                        self.probe_score_cnt = 0;
                        self.bank_switches = self.bank_switches.saturating_add(1);
                        return (bi, false);
                    }
                }
            }
        }

        // 2. Allocate fresh untouched bank
        for bi in 0..nb {
            if bi != avoid_slot {
                if let Some(s) = self.banks.as_mut_slice().get_mut(bi) {
                    if s.age_eps == 0 && ep >= s.cooldown_until {
                        s.ph.reset_cusum();
                        s.cooldown_until = ep.saturating_add(20);
                        s.last_used_ep = ep;
                        self.active_bank = bi;
                        self.probe_eps_left = 0;
                        self.bank_switches = self.bank_switches.saturating_add(1);
                        return (bi, false);
                    }
                }
            }
        }

        // 3. Evict LRU bank
        let mut lru_bi = total_rem_usize(avoid_slot.saturating_add(1), nb, 0);
        let mut oldest = usize::MAX;
        for (bi, s) in self.banks.as_slice().iter().enumerate() {
            if bi != avoid_slot && s.last_used_ep < oldest {
                oldest = s.last_used_ep;
                lru_bi = bi;
            }
        }
        self.active_bank = lru_bi;
        self.probe_eps_left = 0;
        self.bank_switches = self.bank_switches.saturating_add(1);
        if let Some(ns) = self.banks.as_mut_slice().get_mut(lru_bi) {
            ns.reset_evicted(cfg, ep);
        }
        (lru_bi, true)
    }

    /// Observes end-of-episode quality score `score_01 in [0, 1]`, runs Bartlett PH + domain-isolated Probe-Before-Allocate.
    #[inline]
    pub fn end_episode_score(&mut self, cfg: &RegimeConfig, score_01: f32, train: bool) -> BankSwitchOutcome {
        self.end_episode_score_domain(cfg, score_01, self.last_domain, train)
    }

    /// Domain-explicit variant of `end_episode_score` (never probes banks from foreign modalities).
    pub fn end_episode_score_domain(
        &mut self,
        cfg: &RegimeConfig,
        score_01: f32,
        domain: FeedbackDomain,
        train: bool,
    ) -> BankSwitchOutcome {
        self.total_episodes = self.total_episodes.saturating_add(1);
        let sc = sanitize_f32(score_01).clamp(0.0, 1.0);
        let use_bart = cfg.enable_bartlett_ph;
        let bank_sw = cfg.enable_bank_switching && self.num_banks() > 1;
        let prev_bank = self.active_idx();

        let nb = self.num_banks();
        let probe_len = cfg.probe_episodes.max(1);
        let probe_cool = 24usize.max(nb.saturating_mul(probe_len).saturating_add(8));

        if train && bank_sw && self.probe_eps_left > 0 {
            self.probe_score_sum = sanitize_f32(self.probe_score_sum + sc);
            self.probe_score_cnt = self.probe_score_cnt.saturating_add(1);
            self.probe_eps_left = self.probe_eps_left.saturating_sub(1);

            if self.probe_eps_left == 0 {
                let mean_p = total_div_f32(self.probe_score_sum, self.probe_score_cnt.max(1) as f32, 0.0);
                let accept = if let Some(s) = self.banks.as_mut_slice().get_mut(prev_bank) {
                    let ok = s.has_domain(domain)
                        && (mean_p >= 0.55 || (s.ret_ema >= 0.35 && mean_p >= 0.72 * s.ret_ema));
                    s.ph.reset_cusum();
                    s.cooldown_until = self.total_episodes.saturating_add(probe_cool);
                    if ok {
                        s.last_used_ep = self.total_episodes;
                        s.ret_ema = sanitize_f32(0.85 * s.ret_ema + 0.15 * mean_p);
                    }
                    ok
                } else {
                    false
                };
                if !accept {
                    let orig = self.probe_origin_slot;
                    let (nb, ev) = self.select_next_or_probe_slot(cfg, orig, domain);
                    return BankSwitchOutcome {
                        drift_detected: false,
                        switched: nb != prev_bank,
                        new_bank: nb,
                        evicted_lru: ev,
                    };
                }
            }
            return BankSwitchOutcome {
                drift_detected: false,
                switched: false,
                new_bank: prev_bank,
                evicted_lru: false,
            };
        }

        let mut drift = false;
        if let Some(slot) = self.banks.as_mut_slice().get_mut(prev_bank) {
            slot.age_eps = slot.age_eps.saturating_add(1);
            slot.last_used_ep = self.total_episodes;
            slot.ret_ema = sanitize_f32(0.90 * slot.ret_ema + 0.10 * sc);
            if train && bank_sw {
                let raw_drift = slot.ph.observe(sc, use_bart);
                if self.total_episodes >= slot.cooldown_until {
                    drift = raw_drift;
                } else {
                    slot.ph.reset_cusum();
                }
            }
        }

        if drift && bank_sw {
            if let Some(cur) = self.banks.as_mut_slice().get_mut(prev_bank) {
                cur.ph.reset_cusum();
                cur.cooldown_until = self.total_episodes.saturating_add(probe_cool);
            }
            self.probe_origin_slot = prev_bank;
            let (nb, ev) = self.select_next_or_probe_slot(cfg, prev_bank, domain);
            return BankSwitchOutcome {
                drift_detected: true,
                switched: nb != prev_bank,
                new_bank: nb,
                evicted_lru: ev,
            };
        }

        BankSwitchOutcome {
            drift_detected: false,
            switched: false,
            new_bank: prev_bank,
            evicted_lru: false,
        }
    }

    /// Parallel Read-Only Probe (`Par6`, `M6` fix): given read-only evaluation scores across all banks
    /// `scores[0..num_banks]`, immediately selects the highest-scoring mature bank if its score exceeds
    /// `min_accept` OR (`ret_ema >= 0.35 && score >= 0.72 * ret_ema`).
    #[inline]
    pub fn apply_parallel_probe_scores(&mut self, scores: &[f32], min_accept: f32) -> BankSwitchOutcome {
        self.apply_parallel_probe_scores_domain(scores, min_accept, Option::default())
    }

    /// Domain-filtered variant of `apply_parallel_probe_scores` (`M3.1` Thalamus isolation).
    pub fn apply_parallel_probe_scores_domain(
        &mut self,
        scores: &[f32],
        min_accept: f32,
        domain: Option<FeedbackDomain>,
    ) -> BankSwitchOutcome {
        let nb = self.num_banks().min(scores.len());
        let prev = self.active_idx();
        let mut best_bi = prev;
        let mut best_sc = -1.0_f32;
        let mut found = false;

        for bi in 0..nb {
            if let Some(meta) = self.banks.as_slice().get(bi) {
                if meta.age_eps == 0 {
                    continue;
                }
                if let Some(dom) = domain {
                    if !meta.has_domain(dom) {
                        continue;
                    }
                }
                let sc = sanitize_f32(scores.get(bi).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
                let ok = sc >= min_accept || (meta.ret_ema >= 0.35 && sc >= 0.72 * meta.ret_ema);
                if ok && (!found || sc > best_sc) {
                    best_sc = sc;
                    best_bi = bi;
                    found = true;
                }
            }
        }

        if found {
            self.commit_parallel_probe_winner(best_bi, best_sc)
        } else {
            BankSwitchOutcome {
                drift_detected: false,
                switched: false,
                new_bank: prev,
                evicted_lru: false,
            }
        }
    }

    /// Commits a ceiling-free parallel probe winner (`M1` + `M6` fix: works for ANY `max_banks`,
    /// uses adaptive `probe_cool = (2 * num_banks).clamp(8, 24)`).
    pub fn commit_parallel_probe_winner(&mut self, best_bi: usize, best_sc: f32) -> BankSwitchOutcome {
        let prev = self.active_idx();
        let sc = sanitize_f32(best_sc).clamp(0.0, 1.0);
        if best_bi < self.num_banks() && best_bi != prev {
            let probe_cool = self.num_banks().saturating_mul(2).clamp(8, 24);
            self.active_bank = best_bi;
            self.probe_eps_left = 0;
            self.bank_switches = self.bank_switches.saturating_add(1);
            if let Some(m) = self.banks.as_mut_slice().get_mut(best_bi) {
                m.ph.reset_cusum();
                m.last_used_ep = self.total_episodes;
                m.cooldown_until = self.total_episodes.saturating_add(probe_cool);
                m.ret_ema = sanitize_f32(0.85 * m.ret_ema + 0.15 * sc);
            }
            BankSwitchOutcome {
                drift_detected: false,
                switched: true,
                new_bank: best_bi,
                evicted_lru: false,
            }
        } else {
            BankSwitchOutcome {
                drift_detected: false,
                switched: false,
                new_bank: prev,
                evicted_lru: false,
            }
        }
    }
}
