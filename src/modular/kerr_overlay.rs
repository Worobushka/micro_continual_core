// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Phase M4-B: `KerrEpisodicOverlay` — modular episodic Kerr-W1 (`p=4`) kernel overlay
//! with `CayleyBeliefState`, `SpinorEncoder` (unlabeled cloze), and `EligibilityTraceRing`.
//!
//! Wraps a configured `DynamicEngine` (`EngineProfile::EpisodicKerr`) while performing **0**
//! heap allocations on `start_episode`, `decide_text`, `decide_vec`, `observe_step_reward`,
//! and `end_episode_with_solved`. Synchronizes regime switches and LRU evictions with per-bank
//! `KerrKernelBank` instances and implements `FaultInjectable` + `XRayTelemetry`.

use axiom_zero::{
    axiom_zero, sanitize_bounded_f32, sanitize_f32, total_div_f32, total_div_usize,
    total_get_copy, total_set,
};

use crate::algebra::{inv_sqrt_select, rational_sat_and_deriv, scrub_slice_seu};
use crate::math::{
    cayley_rotate_sectors, fast_dot, fast_saxpy, inv_sqrt_newton_f32, rand_signed_f32,
    sanitize_and_normalize_unit, splitmix64, sqrt_newton_f32, su2_lie_bracket, SpinorEncoder,
};
use crate::memory::KerrKernelBank;
use crate::modular::config::{EngineConfig, HeadKind};
use crate::modular::engine::DynamicEngine;
use crate::modular::regime::FeedbackDomain;
use crate::modular::traits::{FaultInjectable, SeuTarget, XRaySnapshot, XRayTelemetry};

// ============================================================================
// 1. CayleyBeliefState (`dim`-dimensional SO(3)-sector recurrent belief)
// ============================================================================

#[derive(Clone)]
pub struct CayleyBeliefState {
    pub dim: usize,
    pub half_dim: usize,
    pub lambda: f32,
    pub gamma: f32,
    pub rotor_gauge: Vec<f32>,
    pub state: Vec<f32>,
    pub obs_ema: Vec<f32>,
    pub obs_count: u64,
    pub rot_buf: Vec<f32>,
    pub comm_buf: Vec<f32>,
    pub initialized: bool,
    pub novelty_gate: f32,
}

#[axiom_zero]
impl CayleyBeliefState {
    pub fn new(
        dim: usize,
        half_dim: usize,
        lambda: f32,
        gamma: f32,
        rotor_angle_norm: f32,
        seed: u64,
    ) -> Self {
        if dim == 0 {
            return Self {
                dim: 0,
                half_dim: 0,
                lambda: sanitize_f32(lambda).clamp(0.2, 0.98),
                gamma: sanitize_f32(gamma).clamp(0.0, 1.5),
                rotor_gauge: Vec::new(),
                state: Vec::new(),
                obs_ema: Vec::new(),
                obs_count: 0,
                rot_buf: Vec::new(),
                comm_buf: Vec::new(),
                initialized: false,
                novelty_gate: 0.28,
            };
        }
        let d = dim.max(3);
        let mut rotor_gauge = vec![0.0_f32; d];
        let mut rng = splitmix64(seed ^ 0xCA71_E7B0_0001_55AA);
        let target_norm = sanitize_f32(rotor_angle_norm).clamp(0.03, 0.65);
        let num_sec = total_div_usize(d, 3, 1).max(1);
        let mut sec = 0usize;
        while sec + 3 <= d {
            let sec_idx = total_div_usize(sec, 3, 0);
            let frac = total_div_f32(sec_idx as f32, num_sec as f32, 0.5);
            let sec_norm = sanitize_f32(target_norm * (0.25 + 1.65 * frac)).clamp(0.03, 1.45);
            let x = rand_signed_f32(&mut rng);
            let y = rand_signed_f32(&mut rng);
            let z = rand_signed_f32(&mut rng);
            let sc = sanitize_f32(sec_norm * inv_sqrt_newton_f32((x * x + y * y + z * z).max(1e-12)));
            let _ = total_set(&mut rotor_gauge, sec, sanitize_f32(x * sc));
            let _ = total_set(&mut rotor_gauge, sec + 1, sanitize_f32(y * sc));
            let _ = total_set(&mut rotor_gauge, sec + 2, sanitize_f32(z * sc));
            sec += 3;
        }
        Self {
            dim: d,
            half_dim: half_dim.min(d),
            lambda: sanitize_f32(lambda).clamp(0.2, 0.98),
            gamma: sanitize_f32(gamma).clamp(0.0, 1.5),
            rotor_gauge,
            state: vec![0.0_f32; d],
            obs_ema: vec![0.0_f32; d],
            obs_count: 0,
            rot_buf: vec![0.0_f32; d],
            comm_buf: vec![0.0_f32; d],
            initialized: false,
            novelty_gate: 0.28,
        }
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        (self.rotor_gauge.len()
            + self.state.len()
            + self.obs_ema.len()
            + self.rot_buf.len()
            + self.comm_buf.len())
        .saturating_mul(4)
    }

    #[inline]
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.initialized = false;
    }

    pub fn scrub_seu(&mut self) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(&mut self.rotor_gauge, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.state, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.obs_ema, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.rot_buf, 8.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.comm_buf, 8.0, 0.0));
        f
    }

    fn measure_novelty_step(obs_vec: &[f32], obs_ema: &mut [f32], obs_count: &mut u64) -> f32 {
        *obs_count = obs_count.saturating_add(1);
        let ema_sq = fast_dot(obs_ema, obs_ema);
        let familiarity = if ema_sq > 1e-8 && *obs_count > 8 {
            sanitize_f32(fast_dot(obs_vec, obs_ema) * inv_sqrt_newton_f32(ema_sq)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let alpha = if *obs_count < 32 { 0.08_f32 } else { 0.025_f32 };
        let keep = 1.0 - alpha;
        for (e, &x) in obs_ema.iter_mut().zip(obs_vec.iter()) {
            *e = sanitize_f32(*e * keep + alpha * x);
        }
        sanitize_f32(1.0 - familiarity).clamp(0.0, 1.0)
    }

    pub fn update(&mut self, obs_vec: &[f32]) -> f32 {
        if self.dim == 0 || obs_vec.is_empty() {
            return 0.0;
        }
        let state_bad = self.state.iter().any(|&v| !v.is_finite() || v.abs() > 8.0);
        if state_bad {
            sanitize_and_normalize_unit(&mut self.state, 8.0);
        }
        let novelty = Self::measure_novelty_step(obs_vec, &mut self.obs_ema, &mut self.obs_count);

        if !self.initialized {
            let n = self.dim.min(obs_vec.len());
            self.state.fill(0.0);
            for i in 0..n {
                let _ = total_set(&mut self.state, i, total_get_copy(obs_vec, i, 0.0));
            }
            sanitize_and_normalize_unit(&mut self.state, 8.0);
            self.initialized = true;
            return novelty;
        }

        if self.novelty_gate > 0.0 && novelty < self.novelty_gate {
            return novelty;
        }
        let eff_nov = if self.novelty_gate <= 0.0 { 1.0_f32 } else { novelty };
        let w_x = if self.novelty_gate <= 0.0 {
            sanitize_f32(sqrt_newton_f32((1.0 - self.lambda * self.lambda).max(0.04)))
                .clamp(0.18, 0.85)
        } else {
            sanitize_f32(eff_nov * eff_nov * 0.72).clamp(0.15, 0.85)
        };
        cayley_rotate_sectors(&self.rotor_gauge, &self.state, &mut self.rot_buf);
        su2_lie_bracket(&self.state, obs_vec, &mut self.comm_buf);
        sanitize_and_normalize_unit(&mut self.comm_buf, 8.0);

        self.state.fill(0.0);
        fast_saxpy(&mut self.state, &self.rot_buf, self.lambda);
        fast_saxpy(&mut self.state, obs_vec, w_x);
        if self.gamma > 0.0 {
            fast_saxpy(&mut self.state, &self.comm_buf, self.gamma * eff_nov);
        }
        sanitize_and_normalize_unit(&mut self.state, 8.0);
        novelty
    }
}

// ============================================================================
// 2. EligibilityTraceRing (Fixed-Capacity Zero-Alloc Episodic Ring Buffer)
// ============================================================================

#[derive(Clone)]
pub struct EligibilityTraceRing {
    pub dim: usize,
    pub capacity: usize,
    pub len: usize,
    pub beliefs: Vec<f32>,
    pub actions: Vec<usize>,
    pub rewards: Vec<f32>,
    pub novelties: Vec<f32>,
    pub next_values: Vec<f32>,
}

#[axiom_zero]
impl EligibilityTraceRing {
    pub fn new(dim: usize, capacity: usize) -> Self {
        if capacity == 0 || dim == 0 {
            return Self {
                dim: 0,
                capacity: 0,
                len: 0,
                beliefs: Vec::new(),
                actions: Vec::new(),
                rewards: Vec::new(),
                novelties: Vec::new(),
                next_values: Vec::new(),
            };
        }
        let d = dim.max(3);
        let cap = capacity.clamp(4, 256);
        Self {
            dim: d,
            capacity: cap,
            len: 0,
            beliefs: vec![0.0_f32; cap.saturating_mul(d)],
            actions: vec![0usize; cap],
            rewards: vec![0.0_f32; cap],
            novelties: vec![0.0_f32; cap],
            next_values: vec![0.0_f32; cap],
        }
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        self.beliefs.len().saturating_mul(4)
            + self.actions.len().saturating_mul(core::mem::size_of::<usize>())
            + (self.rewards.len() + self.novelties.len() + self.next_values.len()).saturating_mul(4)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push(&mut self, belief: &[f32], action: usize, novelty: f32) {
        if self.capacity == 0 {
            return;
        }
        let idx = if self.len < self.capacity {
            let i = self.len;
            self.len += 1;
            i
        } else {
            let d = self.dim;
            for k in 1..self.capacity {
                let dst_off = (k - 1).saturating_mul(d);
                let src_off = k.saturating_mul(d);
                for j in 0..d {
                    let v = total_get_copy(&self.beliefs, src_off + j, 0.0);
                    let _ = total_set(&mut self.beliefs, dst_off + j, v);
                }
                let a = total_get_copy(&self.actions, k, 0);
                let r = total_get_copy(&self.rewards, k, 0.0);
                let nov = total_get_copy(&self.novelties, k, 0.0);
                let nv = total_get_copy(&self.next_values, k, 0.0);
                let _ = total_set(&mut self.actions, k - 1, a);
                let _ = total_set(&mut self.rewards, k - 1, r);
                let _ = total_set(&mut self.novelties, k - 1, nov);
                let _ = total_set(&mut self.next_values, k - 1, nv);
            }
            self.capacity - 1
        };
        let off = idx.saturating_mul(self.dim);
        for j in 0..self.dim {
            let _ = total_set(&mut self.beliefs, off + j, total_get_copy(belief, j, 0.0));
        }
        let _ = total_set(&mut self.actions, idx, action);
        let _ = total_set(&mut self.rewards, idx, 0.0);
        let _ = total_set(&mut self.novelties, idx, novelty);
        let _ = total_set(&mut self.next_values, idx, 0.0);
    }

    #[inline]
    pub fn set_prev_next_value(&mut self, next_v: f32) {
        if self.len > 0 {
            let idx = self.len - 1;
            let _ = total_set(&mut self.next_values, idx, next_v);
        }
    }

    #[inline]
    pub fn observe_reward(&mut self, r: f32) {
        if self.len > 0 {
            let idx = self.len - 1;
            let _ = total_set(&mut self.rewards, idx, sanitize_f32(r));
        }
    }

    #[inline]
    pub fn belief_at(&self, t: usize) -> &[f32] {
        let off = t.saturating_mul(self.dim);
        self.beliefs.get(off..off + self.dim).unwrap_or(&[])
    }
}

// ============================================================================
// 3. KerrEpisodicOverlay (Modular v0.6.0 Hook wrapping DynamicEngine)
// ============================================================================

/// Episodic non-parametric Kerr-W1 (`p=4`) kernel overlay wrapping `DynamicEngine`
/// (`EngineProfile::EpisodicKerr`). Zero hot-path heap allocations.
pub struct KerrEpisodicOverlay {
    pub engine: DynamicEngine,
    pub encoder: SpinorEncoder,
    pub belief: CayleyBeliefState,
    pub trace: EligibilityTraceRing,
    pub obs_banks: Vec<KerrKernelBank>,
    pub belief_banks: Vec<KerrKernelBank>,
    pub ret_emas: Vec<f32>,
    pub use_semantic_fallback: bool,
    pub lin_mix: f32,
    pub explore_ucb: f32,
    pub belief_tau: f32,
    pub gamma: f32,
    pub intrinsic_curiosity: f32,
    pub rng_state: u64,
    pub seu_faults_overlay: u64,
    // Pre-allocated scratch buffers (0 heap allocations on step/episode!)
    obs_vec: Vec<f32>,
    tmp_sem: Vec<f32>,
    tmp_key: Vec<f32>,
    obs_trace: Vec<f32>,
    ep_slots_unused: Vec<(usize, f32)>,
    sims: Vec<f32>,
    weights: Vec<f32>,
    q_obs: Vec<f32>,
    v_obs: Vec<f32>,
    q_bel: Vec<f32>,
    v_bel: Vec<f32>,
    intra_ep_fatigue: Vec<f32>,
    targets: Vec<f32>,
    last_action: usize,
}

#[axiom_zero]
impl KerrEpisodicOverlay {
    pub fn new(num_actions: usize, max_banks: usize, seed: u64) -> Self {
        let na = num_actions.max(2);
        let nb = max_banks.clamp(1, 64);
        let encoder = SpinorEncoder::new(8, 9); // dim = 48 (16 sectors x 3), half_dim = 24, 512 slots
        let d = encoder.dim;
        let hd = encoder.half_dim;

        let mut cfg = EngineConfig::episodic_kerr(na, d, seed);
        cfg.backbone.enable_kerr_overlay = true;
        cfg.head.kind = HeadKind::Classifier;
        cfg.head.reg_dim = 0;
        cfg.head.enable_rl_traces = false;
        cfg.regime.max_banks = nb;
        cfg.regime.enable_bank_switching = nb > 1;
        cfg.regime.enable_bartlett_ph = nb > 1;
        cfg.regime.ph_delta = 0.14;
        cfg.regime.ph_threshold = 1.8;
        cfg.regime.ph_warmup = 22;
        cfg.regime.probe_episodes = 2;
        let engine = DynamicEngine::new(cfg);

        let mut belief = CayleyBeliefState::new(d, hd, 0.78, 0.35, 0.22, seed ^ 0xBE11_EF01);
        belief.novelty_gate = 0.26;
        let trace_cap = 48usize;
        let trace = EligibilityTraceRing::new(d, trace_cap);

        let obs_cap = 32usize;
        let bel_cap = 64usize;
        let mut obs_banks = Vec::with_capacity(nb);
        let mut belief_banks = Vec::with_capacity(nb);
        for _ in 0..nb {
            obs_banks.push(KerrKernelBank::new(d, hd, na, obs_cap, 0.96));
            belief_banks.push(KerrKernelBank::new(d, hd, na, bel_cap, 0.90));
        }

        let buf_cap = bel_cap.max(obs_cap);
        Self {
            engine,
            encoder,
            belief,
            trace,
            obs_banks,
            belief_banks,
            ret_emas: vec![0.0_f32; nb],
            use_semantic_fallback: true,
            lin_mix: 0.15,
            explore_ucb: 0.36,
            belief_tau: 0.38,
            gamma: 0.92,
            intrinsic_curiosity: 0.08,
            rng_state: splitmix64(seed ^ 0x5EED_4B4B),
            seu_faults_overlay: 0,
            obs_vec: vec![0.0_f32; d],
            tmp_sem: vec![0.0_f32; hd],
            tmp_key: vec![0.0_f32; d],
            obs_trace: vec![0.0_f32; trace_cap.saturating_mul(d)],
            ep_slots_unused: Vec::with_capacity(256),
            sims: vec![0.0_f32; buf_cap],
            weights: vec![0.0_f32; buf_cap],
            q_obs: vec![0.0_f32; na],
            v_obs: vec![0.0_f32; na],
            q_bel: vec![0.0_f32; na],
            v_bel: vec![0.0_f32; na],
            intra_ep_fatigue: vec![0.0_f32; na],
            targets: vec![0.0_f32; trace_cap],
            last_action: 0,
        }
    }

    pub fn adapt_unlabeled_cloze(&mut self, logs: &[String], epochs: usize) {
        self.encoder.adapt_unlabeled_cloze(logs, epochs);
        self.encoder.freeze_to_i8();
    }

    pub fn freeze_encoder(&mut self) {
        self.encoder.freeze_to_i8();
    }

    pub fn start_episode(&mut self) {
        self.engine.start_episode();
        self.belief.reset();
        self.trace.clear();
        self.intra_ep_fatigue.fill(0.0);
        self.last_action = 0;
    }

    /// Evaluates one text observation through `SpinorEncoder -> CayleyBeliefState -> DynamicEngine + KerrKernelBank` (`0` hot heap allocs).
    pub fn decide_text(&mut self, obs_text: &str, train: bool, inject_seu: bool, seu_guard: bool) -> (usize, f32) {
        self.encoder.encode_text_into(
            obs_text,
            &mut self.obs_vec,
            &mut self.ep_slots_unused,
            &mut self.tmp_sem,
        );
        self.decide_encoded(train, inject_seu, seu_guard)
    }

    /// Evaluates a raw numeric vector observation (`0` hot heap allocs).
    pub fn decide_vec(&mut self, obs_raw: &[f32], train: bool, inject_seu: bool, seu_guard: bool) -> (usize, f32) {
        self.encoder.encode_vec_into(obs_raw, &mut self.obs_vec);
        self.decide_encoded(train, inject_seu, seu_guard)
    }

    fn decide_encoded(&mut self, train: bool, inject_seu: bool, seu_guard: bool) -> (usize, f32) {
        if train {
            self.engine.regime.set_active_domain(FeedbackDomain::Reinforcement);
        }
        let active = self.engine.regime.active_idx();
        let in_probe = self.engine.regime.is_probing();

        if inject_seu {
            self.inject_bit30_seu(SeuTarget::StateAndWeights {
                bank_idx: active,
                slot_idx: 0,
            });
        }
        if seu_guard {
            let _ = self.scrub_all_seu();
        }

        if self.obs_vec.iter().any(|&v| !v.is_finite() || v.abs() > 16.0) {
            self.seu_faults_overlay = self.seu_faults_overlay.saturating_add(1);
        }
        sanitize_and_normalize_unit(&mut self.obs_vec, 8.0);
        if self.belief.state.iter().any(|&v| !v.is_finite() || v.abs() > 8.0) {
            self.seu_faults_overlay = self.seu_faults_overlay.saturating_add(1);
        }
        let novelty = self.belief.update(&self.obs_vec);
        let eff_train = train && !in_probe;
        let _ = self.engine.step_forward(&self.belief.state, eff_train, false);

        let na = self.engine.cfg.head.sanitized_classes().max(1);
        let use_sem = self.use_semantic_fallback;
        let obs_b = self.obs_banks.get(active);
        let bel_b = self.belief_banks.get(active);

        let sim_obs = if let Some(b) = obs_b {
            if b.active_count > 0 {
                b.query_obs_gated_into(
                    &self.obs_vec,
                    4,
                    0.35,
                    use_sem,
                    &mut self.sims,
                    &mut self.weights,
                    &mut self.q_obs,
                    &mut self.v_obs,
                )
            } else {
                self.q_obs.fill(0.0);
                self.v_obs.fill(0.0);
                0.0
            }
        } else {
            self.q_obs.fill(0.0);
            self.v_obs.fill(0.0);
            0.0
        };

        let sim_bel = if let Some(b) = bel_b {
            if b.active_count > 0 {
                b.query_into(
                    &self.belief.state,
                    4,
                    self.belief_tau,
                    use_sem,
                    &mut self.sims,
                    &mut self.weights,
                    &mut self.q_bel,
                    &mut self.v_bel,
                )
            } else {
                self.q_bel.fill(0.0);
                self.v_bel.fill(0.0);
                0.0
            }
        } else {
            self.q_bel.fill(0.0);
            self.v_bel.fill(0.0);
            0.0
        };

        let engine_logits = self.engine.logits();
        let lmix = sanitize_f32(self.lin_mix).clamp(0.0, 0.5);
        let mut max_q_cur = -1e9_f32;
        for a in 0..na {
            let qo = total_get_copy(&self.q_obs, a, 0.0);
            let qb = total_get_copy(&self.q_bel, a, 0.0);
            let vb = total_get_copy(&self.v_bel, a, 0.0);
            let q_k = if vb >= 0.7 {
                sanitize_f32(0.85 * qb + 0.15 * qo)
            } else {
                sanitize_f32(qb + qo)
            };
            let lg = total_get_copy(engine_logits, a, 0.0);
            let (q_l, _) = rational_sat_and_deriv(sanitize_f32(0.5 * lg), false);
            let q_eff = sanitize_f32((1.0 - lmix) * q_k + lmix * q_l);
            if q_eff > max_q_cur {
                max_q_cur = q_eff;
            }
        }
        if sim_obs.max(sim_bel) < 0.35 || max_q_cur <= -1e8 {
            max_q_cur = 0.0;
        }
        self.trace.set_prev_next_value(max_q_cur);

        let fat_decay = if novelty > 0.55 { 0.15_f32 } else { 0.65_f32 };
        for f in self.intra_ep_fatigue.iter_mut() {
            *f = sanitize_f32(*f * fat_decay);
        }

        let ucb_c = if eff_train { self.explore_ucb } else { 0.0 };
        let mut best_a = 0usize;
        let mut best_s = -1e9_f32;
        let mut second_s = -1e9_f32;

        for a in 0..na {
            let qo = total_get_copy(&self.q_obs, a, 0.0);
            let qb = total_get_copy(&self.q_bel, a, 0.0);
            let vo = total_get_copy(&self.v_obs, a, 0.0).max(0.0);
            let vb = total_get_copy(&self.v_bel, a, 0.0).max(0.0);

            let q_k = if vb >= 0.7 {
                sanitize_f32(0.85 * qb + 0.15 * qo)
            } else if (qo < -0.10 && vo >= 2.0) || (qo > 0.12 && vo >= 1.0) {
                qo
            } else {
                qb
            };
            let lg = total_get_copy(engine_logits, a, 0.0);
            let (q_l, _) = rational_sat_and_deriv(sanitize_f32(0.5 * lg), false);
            let q_est = sanitize_f32((1.0 - lmix) * q_k + lmix * q_l);

            let ucb_scale = if qo < -0.10 && vo >= 2.0 && vb < 0.7 { 0.10_f32 } else { 1.0_f32 };
            let bonus = if ucb_c > 0.0 {
                sanitize_f32(ucb_c * ucb_scale * inv_sqrt_newton_f32(1.0 + vb))
            } else {
                0.0
            };
            let fat = if eff_train && ucb_c > 0.0 {
                total_get_copy(&self.intra_ep_fatigue, a, 0.0)
            } else {
                0.0
            };
            let jitter = if eff_train {
                rand_signed_f32(&mut self.rng_state) * 0.03
            } else {
                0.0
            };

            let sc = sanitize_f32(q_est + bonus - 0.16 * fat + jitter);
            if sc > best_s {
                second_s = best_s;
                best_s = sc;
                best_a = a;
            } else if sc > second_s {
                second_s = sc;
            }
        }

        let prev_fat = total_get_copy(&self.intra_ep_fatigue, best_a, 0.0);
        let _ = total_set(&mut self.intra_ep_fatigue, best_a, (prev_fat + 0.55).min(2.0));

        let step_slot = if self.trace.len < self.trace.capacity {
            self.trace.len
        } else {
            let d = self.encoder.dim;
            for k in 1..self.trace.capacity {
                let dst_off = (k - 1).saturating_mul(d);
                let src_off = k.saturating_mul(d);
                for j in 0..d {
                    let v = total_get_copy(&self.obs_trace, src_off + j, 0.0);
                    let _ = total_set(&mut self.obs_trace, dst_off + j, v);
                }
            }
            self.trace.capacity.saturating_sub(1)
        };
        let d = self.encoder.dim;
        let dst_off = step_slot.saturating_mul(d);
        for j in 0..d {
            let _ = total_set(&mut self.obs_trace, dst_off + j, total_get_copy(&self.obs_vec, j, 0.0));
        }

        self.trace.push(&self.belief.state, best_a, novelty);
        self.last_action = best_a;

        let margin = sanitize_f32(best_s - second_s).clamp(0.0, 4.0);
        let conf = total_div_f32(margin, 1.0 + margin, 0.5).clamp(0.0, 1.0);
        (best_a, conf)
    }

    #[inline]
    pub fn observe_step_reward(&mut self, reward: f32) {
        self.trace.observe_reward(reward);
    }

    /// Updates active bank's `KerrKernelBank`s with episodic MC/TD targets and synchronizes
    /// Bartlett Page-Hinkley bank switching + LRU eviction (`0` hot heap allocs).
    pub fn end_episode_with_solved(&mut self, final_return: f32, solved: bool, train: bool) -> bool {
        if !train {
            return false;
        }
        self.engine.regime.set_active_domain(FeedbackDomain::Reinforcement);
        let active = self.engine.regime.active_idx();
        let in_probe = self.engine.regime.is_probing();
        let ret = sanitize_bounded_f32(final_return, 10.0);
        let t_len = self.trace.len.min(self.targets.len());

        let suspected_drift = self.engine.regime.num_banks() > 1
            && self
                .engine
                .regime
                .banks_slice()
                .get(active)
                .map(|m| m.ph.cusum > m.ph.threshold * 0.55 && m.ph.mu_bank >= 0.55)
                .unwrap_or(false);

        if !in_probe && !suspected_drift && t_len > 0 {
            let gamma = self.gamma.clamp(0.5, 0.99);
            let mut has_intermediate_r = false;
            if t_len > 1 {
                for t in 0..(t_len - 1) {
                    if total_get_copy(&self.trace.rewards, t, 0.0).abs() > 1e-6 {
                        has_intermediate_r = true;
                        break;
                    }
                }
            }

            if has_intermediate_r {
                let mut g_next = 0.0_f32;
                let mut t = t_len;
                while t > 0 {
                    t -= 1;
                    let r_t = total_get_copy(&self.trace.rewards, t, 0.0);
                    let v_next = if t + 1 < t_len {
                        total_get_copy(&self.trace.next_values, t, 0.0)
                    } else {
                        0.0
                    };
                    let td_1 = sanitize_f32(r_t + gamma * v_next);
                    let mc_t = sanitize_f32(r_t + gamma * g_next);
                    let blended = if r_t >= 0.25 {
                        sanitize_f32(r_t + gamma * v_next.max(0.0).max(g_next.max(0.0)))
                    } else {
                        sanitize_f32(0.55 * td_1 + 0.45 * mc_t)
                    };
                    let _ = total_set(&mut self.targets, t, blended);
                    g_next = blended;
                }
            } else {
                let cur_w = self.intrinsic_curiosity.clamp(0.0, 0.4);
                let mut running = ret;
                let mut t = t_len;
                while t > 0 {
                    t -= 1;
                    let is_last = t + 1 == t_len;
                    let v_next = if !is_last {
                        total_get_copy(&self.trace.next_values, t, 0.0)
                    } else {
                        0.0
                    };
                    let r_int = if !is_last && cur_w > 0.0 {
                        let next_nov = total_get_copy(&self.trace.novelties, t + 1, 0.5);
                        sanitize_f32(cur_w * (next_nov - 0.50))
                    } else {
                        0.0
                    };
                    let r_step = if is_last { ret } else { r_int };
                    let mc_val = if is_last { ret } else { sanitize_f32(r_int + gamma * running) };
                    let td_val = sanitize_f32(r_step + gamma * v_next);
                    let tgt = if ret > 0.0 {
                        mc_val
                    } else {
                        sanitize_f32(0.55 * td_val + 0.45 * mc_val)
                    };
                    let _ = total_set(&mut self.targets, t, tgt);
                    running = tgt;
                }
            }

            let d = self.encoder.dim;
            let mut trace_w = 1.0_f32;
            let old_ema = total_get_copy(&self.ret_emas, active, 0.0);
            let _ = total_set(&mut self.ret_emas, active, sanitize_f32(old_ema + 0.08 * (ret - old_ema)));
            let mut t = t_len;
            while t > 0 {
                t -= 1;
                let tgt = total_get_copy(&self.targets, t, 0.0);
                let act = total_get_copy(&self.trace.actions, t, 0);
                let off = t.saturating_mul(d);
                if let (Some(ob), Some(ovec)) = (self.obs_banks.get_mut(active), self.obs_trace.get(off..off + d)) {
                    let obs_tgt = if solved { tgt } else { sanitize_bounded_f32(tgt * 0.85, 1.5) };
                    let obs_w = if solved { trace_w } else { trace_w * 0.90 };
                    ob.update_action_value(ovec, act, obs_tgt, obs_w, &mut self.tmp_key);
                }
                if let (Some(bb), Some(bvec)) = (self.belief_banks.get_mut(active), self.trace.beliefs.get(off..off + d)) {
                    bb.update_action_value(bvec, act, tgt, trace_w, &mut self.tmp_key);
                }
                trace_w = sanitize_f32(trace_w * 0.90).max(0.25);
            }
            self.engine.regime.record_domain_train_step(FeedbackDomain::Reinforcement);
        }

        let score01 = if solved { 1.0_f32 } else { 0.0_f32 };
        let outcome = self
            .engine
            .end_episode_score_domain_outcome(score01, FeedbackDomain::Reinforcement, train);
        if outcome.evicted_lru {
            if let Some(ob) = self.obs_banks.get_mut(outcome.new_bank) {
                ob.clear();
            }
            if let Some(bb) = self.belief_banks.get_mut(outcome.new_bank) {
                bb.clear();
            }
            let _ = total_set(&mut self.ret_emas, outcome.new_bank, 0.0);
        }
        outcome.drift_detected
    }

    #[inline]
    pub fn memory_footprint_bytes(&self) -> usize {
        let kb: usize = self.obs_banks.iter().map(|b| b.memory_footprint_bytes()).sum::<usize>()
            + self.belief_banks.iter().map(|b| b.memory_footprint_bytes()).sum::<usize>();
        self.engine.memory_footprint_bytes()
            + self.encoder.memory_footprint_bytes()
            + self.belief.memory_footprint_bytes()
            + self.trace.memory_footprint_bytes()
            + kb
            + (self.obs_vec.len()
                + self.tmp_sem.len()
                + self.tmp_key.len()
                + self.obs_trace.len()
                + self.sims.len()
                + self.weights.len()
                + self.q_obs.len()
                + self.v_obs.len()
                + self.q_bel.len()
                + self.v_bel.len()
                + self.intra_ep_fatigue.len()
                + self.targets.len()
                + self.ret_emas.len())
                .saturating_mul(4)
            + self.ep_slots_unused.capacity().saturating_mul(core::mem::size_of::<(usize, f32)>())
    }
}

#[axiom_zero]
impl FaultInjectable for KerrEpisodicOverlay {
    fn total_seu_faults(&self) -> u64 {
        self.engine
            .total_seu_faults()
            .saturating_add(self.seu_faults_overlay)
    }

    fn inject_bit30_seu(&mut self, target: SeuTarget) {
        self.engine.inject_bit30_seu(target);
        let flip = |slice: &mut [f32], idx: usize| {
            if slice.is_empty() {
                return;
            }
            let i = idx.min(slice.len().saturating_sub(1));
            if let Some(v) = slice.get_mut(i) {
                let base = if !v.is_finite() || v.abs() < 1e-6 { 1.25_f32 } else { *v };
                *v = f32::from_bits(base.to_bits() ^ (1u32 << 30));
            }
        };
        match target {
            SeuTarget::State { slot_idx } => {
                flip(&mut self.belief.state, slot_idx);
                flip(&mut self.obs_vec, slot_idx);
            }
            SeuTarget::Weights { bank_idx } => {
                if let Some(ob) = self.obs_banks.get_mut(bank_idx) {
                    flip(&mut ob.q_vals, 0);
                }
                if let Some(bb) = self.belief_banks.get_mut(bank_idx) {
                    flip(&mut bb.q_vals, 0);
                }
            }
            SeuTarget::StateAndWeights { bank_idx, slot_idx } => {
                self.inject_bit30_seu(SeuTarget::State { slot_idx });
                self.inject_bit30_seu(SeuTarget::Weights { bank_idx });
            }
        }
    }

    fn scrub_all_seu(&mut self) -> u64 {
        let mut f = self.engine.scrub_all_seu();
        f = f.saturating_add(self.belief.scrub_seu());
        f = f.saturating_add(scrub_slice_seu(&mut self.obs_vec, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.tmp_sem, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.tmp_key, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.obs_trace, 16.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.q_obs, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.v_obs, 1e6, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.q_bel, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.v_bel, 1e6, 0.0));
        f = f.saturating_add(scrub_slice_seu(&mut self.ret_emas, 32.0, 0.0));
        for kb in self.obs_banks.iter_mut().chain(self.belief_banks.iter_mut()) {
            f = f.saturating_add(scrub_slice_seu(&mut kb.q_vals, 64.0, 0.0));
            f = f.saturating_add(scrub_slice_seu(&mut kb.q_max, 64.0, 0.0));
            f = f.saturating_add(scrub_slice_seu(&mut kb.key_scales, 1e6, 1.0));
            f = f.saturating_add(scrub_slice_seu(&mut kb.key_sem_norms, 1e6, 1.0));
            f = f.saturating_add(scrub_slice_seu(&mut kb.q_visits, 1e9, 0.0));
            f = f.saturating_add(scrub_slice_seu(&mut kb.key_masses, 1e6, 1.0));
        }
        self.seu_faults_overlay = self.seu_faults_overlay.saturating_add(f);
        f
    }
}

#[axiom_zero]
impl XRayTelemetry for KerrEpisodicOverlay {
    fn xray_snapshot(&self) -> XRaySnapshot {
        let mut s = self.engine.xray_snapshot();
        s.memory_bytes = self.memory_footprint_bytes();
        s.seu_faults_total = FaultInjectable::total_seu_faults(self);
        s
    }
}

// Keep `inv_sqrt_select` imported cleanly inside `axiom_zero` module scope
#[axiom_zero]
#[inline]
#[allow(dead_code)]
fn _kerr_norm_helper(x: f32) -> f32 {
    inv_sqrt_select(x.max(1e-6), false)
}
