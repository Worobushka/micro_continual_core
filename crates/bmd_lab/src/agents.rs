// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Three Strictly Isolated Littlecore Agents Connected Only via `&[u8]` Channels:
//! 1. `BlindReader`   (Language Cortex): reads ONLY `&str` text -> emits `Channel A (&[u8])`.
//! 2. `MuteNavigator` (Associative/Spatial Cortex): sees ONLY `&MapObs` + `Channel A` -> emits `Channel B (&[u8])`.
//! 3. `BlindExecutor` (Motor Cortex): feels ONLY `&ProprioObs` + `Channel B` -> emits continuous `[thrust, turn]`.
//!
//! Zero shared memory, zero cross-agent gradients (zero BPTT), zero hardcoded dictionaries.

use axiom_zero::sanitize_f32;
use micro_continual_core::math::{rand_signed_f32, rational_probs_p4_into, splitmix64};
use micro_continual_core::modular::{
    spatial_d4_project, CayleyBeliefState, DynamicEngine, DynamicRolloutState, EngineConfig,
    FaultInjectable, HeadKind, SeuTarget,
};
use micro_continual_core::serde_bin::fnv1a64_bytes;
use micro_continual_core::{BankQuant, FractionalOdConfig, FractionalOdCore, SerdeError};

use crate::world::{MapObs, ProprioObs};

pub const CHAN_A_VOCAB: usize = 256;
pub const CHAN_A_BYTES_PER_WORD: usize = 2;
pub const CHAN_B_VOCAB: usize = 3;
pub const CHAN_B_LEN: usize = 3;
pub const CHAN_B_PERMS: [[u8; CHAN_B_LEN]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentRole {
    Reader,
    Navigator,
    Executor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchOutcome {
    Good,
    AvoidHit,
    WrongObj,
}

/// Pure character-level n-gram hashing of one UTF-8 word into `48` continuous slots.
/// ZERO vocabulary lists, ZERO language rules, deterministic across platforms.
pub fn encode_word_chars(word: &str, out: &mut [f32; 48]) {
    out.fill(0.0);
    let chars: Vec<u32> = word.chars().map(|c| c as u32).collect();
    if chars.is_empty() {
        return;
    }
    let mix = |seed: u64, w: f32, out: &mut [f32; 48]| {
        let h = splitmix64(seed);
        let b1 = (h % 48) as usize;
        let s1 = if ((h >> 17) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        out[b1] += w * s1;
        let b2 = ((h >> 8) % 48) as usize;
        let s2 = if ((h >> 29) & 1) == 0 { 0.85_f32 } else { -0.85_f32 };
        out[b2] += w * s2;
    };
    let mut fnv: u64 = 0xCBF2_9CE4_8422_2325;
    for &cp in &chars {
        fnv ^= cp as u64;
        fnv = fnv.wrapping_mul(0x0100_0000_01B3);
    }
    for k in 0..6_u64 {
        mix(fnv ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15), 1.4, out);
    }
    mix(0x517C_0001 ^ (chars.len() as u64), 0.7, out);
    for (i, &cp) in chars.iter().enumerate() {
        mix(0xA100_0001 ^ ((cp as u64) << 8) ^ (i.min(7) as u64), 0.9, out);
    }
    for i in 0..chars.len().saturating_sub(1) {
        let bg = ((chars[i] as u64) << 21) ^ (chars[i + 1] as u64);
        mix(0xB200_0002 ^ bg, 1.0, out);
    }
    for i in 0..chars.len().saturating_sub(2) {
        let tg = ((chars[i] as u64) << 42) ^ ((chars[i + 1] as u64) << 21) ^ (chars[i + 2] as u64);
        mix(0xC300_0003 ^ tg, 1.0, out);
    }
    let mut norm_sq = 0.0_f32;
    for &v in out.iter() {
        norm_sq += v * v;
    }
    if norm_sq > 1e-6 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in out.iter_mut() {
            *v = sanitize_f32(*v * inv * 2.4).clamp(-3.0, 3.0);
        }
    }
}

/// Tokenizes text cleanly into normalized UTF-8 words (lowercase + strips punctuation).
pub fn split_words_clean(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect();
        if !cleaned.is_empty() {
            words.push(cleaned);
        }
    }
    words
}

// ============================================================================
// AGENT 1: Blind Reader (Language Cortex)
// ============================================================================

pub struct BlindReader {
    pub eng: DynamicEngine,
    pub last_words: Vec<String>,
    pub last_chan_a: Vec<[u8; 2]>,
    pub last_bits: Vec<[f32; 16]>,
    pub reward_ema: f32,
    pub rng: u64,
}

fn blind_reader_antipodal_update(
    eng: &mut DynamicEngine,
    feat: &[f32; 48],
    tgt: &[f32; 16],
    seu_guard: bool,
) {
    let mut neg_feat = [0.0_f32; 48];
    let mut neg_tgt = [0.0_f32; 16];
    for (dst, &src) in neg_feat.iter_mut().zip(feat.iter()) {
        *dst = -src;
    }
    for (dst, &src) in neg_tgt.iter_mut().zip(tgt.iter()) {
        *dst = -src;
    }
    let mut tmp = [0.0_f32; 16];
    eng.start_episode();
    let _ = eng.step_supervised_multi_reg(feat, tgt, true, true, seu_guard, &mut tmp);
    eng.start_episode();
    let _ = eng.step_supervised_multi_reg(&neg_feat, &neg_tgt, true, true, seu_guard, &mut tmp);
}

impl BlindReader {
    pub fn reset_episode(&mut self) {
        self.eng.start_episode();
        self.last_words.clear();
        self.last_chan_a.clear();
        self.last_bits.clear();
    }
    pub fn new(seed: u64) -> Self {
        let mut cfg = EngineConfig::one_config(1, 48, seed ^ 0x1111_AAAA_0001);
        cfg.input.use_delta_channel = false;
        cfg.input.learn_norm = false;
        cfg.input.use_count_sketch = false;
        cfg.backbone.use_band0 = false;
        cfg.backbone.n_b0 = 0;
        cfg.backbone.n_b1_2d = 12;
        cfg.backbone.n_b2_3d = 6;
        cfg.backbone.n_nl_pairs = 3;
        cfg.backbone.rtrl_lr = 0.0;
        cfg.backbone.weight_decay = 0.0;
        cfg.head.kind = HeadKind::MultiReg;
        cfg.head.num_classes = 1;
        cfg.head.reg_dim = 16;
        cfg.head.enable_rl_traces = false;
        cfg.head.enable_idbd = false;
        cfg.head.critic_lr = 1.0;
        cfg.regime.enable_lyap_lk = false;
        cfg.regime.max_banks = 1;
        cfg.regime.enable_bank_switching = false;
        cfg.regime.enable_bartlett_ph = false;
        let mut eng = DynamicEngine::new(cfg);

        // Seeded antipodal random weight initialization (ZERO words/dictionaries, exact zero bias, 65,536 states)
        let mut init_rng = splitmix64(seed ^ 0x7A7A_0001_5EED);
        let mut rx = [0.0_f32; 48];
        let mut ry = [0.0_f32; 16];
        for _ in 0..32 {
            let mut nsq = 0.0_f32;
            for v in &mut rx {
                init_rng = splitmix64(init_rng);
                let s = rand_signed_f32(&mut init_rng);
                *v = s;
                nsq += s * s;
            }
            let inv = if nsq > 1e-6 { 2.4 / nsq.sqrt() } else { 1.0 };
            for v in &mut rx {
                *v *= inv;
            }
            for t in &mut ry {
                init_rng = splitmix64(init_rng);
                *t = if ((init_rng >> 40) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            }
            blind_reader_antipodal_update(&mut eng, &rx, &ry, false);
        }
        eng.cfg.head.critic_lr = 0.004;
        eng.start_episode();

        Self {
            eng,
            last_words: Vec::new(),
            last_chan_a: Vec::new(),
            last_bits: Vec::new(),
            reward_ema: 0.0,
            rng: splitmix64(seed ^ 0x9988_7766_0001),
        }
    }

    /// Reads ONLY `text: &str` and emits 2 bytes/word `[b0, b1]` into flat `&[u8]` `Channel A`.
    pub fn emit_channel_a(
        &mut self,
        text: &str,
        _train: bool,
        seu_guard: bool,
        out_chan_a: &mut Vec<u8>,
    ) {
        if seu_guard {
            let _ = self.eng.scrub_all_seu();
        }
        out_chan_a.clear();
        let words = split_words_clean(text);
        self.last_words.clear();
        self.last_chan_a.clear();
        self.last_bits.clear();

        let mut feat = [0.0_f32; 48];
        let mut bits16 = [0.0_f32; 16];
        for w in &words {
            self.eng.start_episode();
            encode_word_chars(w, &mut feat);
            let _ = self
                .eng
                .step_supervised_multi_reg(&feat, &[0.0; 16], false, false, seu_guard, &mut bits16);
            let mut b0 = 0u8;
            let mut b1 = 0u8;
            for bit in 0..8 {
                if bits16[bit] >= 0.0 {
                    b0 |= 1u8 << bit;
                }
                if bits16[8 + bit] >= 0.0 {
                    b1 |= 1u8 << bit;
                }
            }
            self.last_words.push(w.clone());
            self.last_chan_a.push([b0, b1]);
            self.last_bits.push(bits16);
            out_chan_a.push(b0);
            out_chan_a.push(b1);
        }
        if out_chan_a.is_empty() {
            out_chan_a.push(0);
            out_chan_a.push(0);
        }
    }

    pub fn observe_episode_outcome(&mut self, reward: f32, train: bool, seu_guard: bool) {
        if !train {
            return;
        }
        let reward = sanitize_f32(reward).clamp(-4.0, 4.0);
        let n = self
            .last_words
            .len()
            .min(self.last_chan_a.len())
            .min(self.last_bits.len());
        let cur_ema = sanitize_f32(self.reward_ema).clamp(-4.0, 4.0);
        let adv = reward - cur_ema;
        self.reward_ema = sanitize_f32(0.97 * cur_ema + 0.03 * reward).clamp(-4.0, 4.0);
        if adv > 0.15 || reward > 0.5 {
            let mut feat = [0.0_f32; 48];
            let mut tgt = [0.0_f32; 16];
            for i in 0..n {
                let min_abs = self.last_bits[i]
                    .iter()
                    .map(|&v| sanitize_f32(v).abs())
                    .fold(f32::INFINITY, f32::min);
                if min_abs < 0.18 {
                    let [b0, b1] = self.last_chan_a[i];
                    for bit in 0..8 {
                        tgt[bit] = if ((b0 >> bit) & 1) != 0 { 0.65 } else { -0.65 };
                        tgt[8 + bit] = if ((b1 >> bit) & 1) != 0 { 0.65 } else { -0.65 };
                    }
                    encode_word_chars(&self.last_words[i], &mut feat);
                    blind_reader_antipodal_update(&mut self.eng, &feat, &tgt, seu_guard);
                }
            }
        }
        let score_01 = sanitize_f32((reward + 1.0) * 0.5).clamp(0.0, 1.0);
        let _ = self.eng.end_episode_score(score_01, true);
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.eng.memory_footprint_bytes()
            + self.last_words.capacity() * std::mem::size_of::<String>()
            + self.last_words.iter().map(|s| s.capacity()).sum::<usize>()
            + self.last_chan_a.capacity() * 2
            + self.last_bits.capacity() * 64
    }
}

// ============================================================================
// AGENT 2: Mute Navigator (Associative / Spatial Cortex)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct NavDecision {
    pub chosen_target: usize,
    pub chosen_avoid: Option<usize>,
    pub stage1_oracle_used: bool,
}

pub struct MuteNavigator {
    pub ventral_eng: DynamicEngine,
    pub syntax_core: FractionalOdCore,
    pub dorsal_eng: DynamicEngine,
    pub belief: CayleyBeliefState,
    pub belief_seu_faults: u64,
    pub rng: u64,
    nav_touch_count: usize,
    last_chan_a: Vec<u8>,
    last_belief_step: usize,
    last_clauses: Vec<Vec<usize>>,
    last_clause_vecs: Vec<[f32; 10]>,
    last_is_attr: Vec<bool>,
    last_tok_norms: Vec<f32>,
    last_max_norm: f32,
    last_active_clause: Option<usize>,
    last_avoid_clause: Option<usize>,
    last_syntax_seq: Vec<u8>,
    last_syntax_class: usize,
    last_all_sum: [f32; 10],
    d4_buf: [f32; 16],
}

impl MuteNavigator {
    pub fn new(seed: u64) -> Self {
        // Hemisphere 1 (Ventral Associative Perceptual Prototype Decoder):
        // Additive 1-word grounding W_t -> g(W_t) in R^{10} from 8-of-256 orthogonal quadrant hash
        // (cuts unseen function-word collision leakage by 4x compared to 2-of-128).
        let mut v_cfg = EngineConfig::one_config(1, 256, seed ^ 0x2222_BBBB_0002);
        v_cfg.input.use_count_sketch = false;
        v_cfg.input.use_delta_channel = false;
        v_cfg.input.learn_norm = false;
        v_cfg.head.kind = HeadKind::MultiReg;
        v_cfg.head.num_classes = 1;
        v_cfg.head.reg_dim = 10;
        v_cfg.head.enable_rl_traces = false;
        v_cfg.head.enable_idbd = false;
        v_cfg.head.critic_lr = 0.65;
        v_cfg.head.idbd_lr = 0.0;
        v_cfg.regime.enable_lyap_lk = false;
        v_cfg.regime.max_banks = 1;
        v_cfg.regime.enable_bank_switching = false;
        v_cfg.regime.enable_bartlett_ph = false;
        v_cfg.backbone.use_band0 = false;
        v_cfg.backbone.n_b0 = 0;
        v_cfg.backbone.n_b1_2d = 8;
        v_cfg.backbone.n_b2_3d = 4;
        v_cfg.backbone.n_nl_pairs = 2;
        v_cfg.backbone.enable_j_xor = false;
        v_cfg.backbone.enable_powerlaw_tail = false;
        v_cfg.backbone.rtrl_lr = 0.0;
        v_cfg.backbone.weight_decay = 0.0;

        // Hemisphere 2 (Ventral Non-Abelian Syntax Core):
        // Separates OrderedSeq (class 0) vs AvoidFirst (class 1) over emergent [0, lo_nibble=1..16, hi_nibble=17..32] stream.
        let mut s_cfg = FractionalOdConfig::bottom_up();
        s_cfg.max_dim = 4;
        s_cfg.enable_quat_retraction = true;
        s_cfg.enable_plasticity_revival = true;
        s_cfg.enable_cycle_consistency = false;
        s_cfg.init_u = 0.85;
        let syntax_core = FractionalOdCore::new(2, 33, 2, seed ^ 0x4545_AAAA_0004, s_cfg);

        // Dorsal Spatial Cortex: SpatialD4 map + egocentric offset + belief_state[0..4] (30D) -> S_3 Channel B perm index (0..6)
        let mut d_cfg = EngineConfig::one_config(6, 30, seed ^ 0x3333_CCCC_0003);
        d_cfg.backbone.n_b0 = 2;
        d_cfg.backbone.n_b1_2d = 10;
        d_cfg.backbone.n_b2_3d = 4;
        d_cfg.backbone.n_nl_pairs = 3;
        d_cfg.backbone.rtrl_lr = 0.014;
        d_cfg.head.ro_lr = 0.055;
        d_cfg.head.critic_lr = 0.12;
        d_cfg.head.entropy_beta = 0.025;
        d_cfg.head.gamma = 0.90;
        d_cfg.head.trace_lambda = 0.65;
        d_cfg.regime.max_banks = 1;
        d_cfg.regime.enable_bank_switching = false;
        d_cfg.regime.enable_bartlett_ph = false;

        let belief = CayleyBeliefState::new(12, 6, 0.85, 0.25, 0.30, seed ^ 0x4444_DDDD_0004);
        Self {
            ventral_eng: DynamicEngine::new(v_cfg),
            syntax_core,
            dorsal_eng: DynamicEngine::new(d_cfg),
            belief,
            belief_seu_faults: 0,
            rng: splitmix64(seed ^ 0x5555_EEEE_0005),
            nav_touch_count: 0,
            last_chan_a: Vec::new(),
            last_belief_step: 0,
            last_clauses: Vec::new(),
            last_clause_vecs: Vec::new(),
            last_is_attr: Vec::new(),
            last_tok_norms: Vec::new(),
            last_max_norm: 0.0,
            last_active_clause: None,
            last_avoid_clause: None,
            last_syntax_seq: Vec::new(),
            last_syntax_class: 0,
            last_all_sum: [0.0; 10],
            d4_buf: [0.0; 16],
        }
    }

    pub fn reset_episode(&mut self) {
        self.belief.reset();
        self.dorsal_eng.start_episode();
        self.syntax_core.reset();
        self.nav_touch_count = 0;
        self.last_chan_a.clear();
        self.last_belief_step = 0;
        self.last_clauses.clear();
        self.last_clause_vecs.clear();
        self.last_is_attr.clear();
        self.last_tok_norms.clear();
        self.last_max_norm = 0.0;
        self.last_active_clause = None;
        self.last_avoid_clause = None;
        self.last_syntax_seq.clear();
        self.last_syntax_class = 0;
        self.last_all_sum = [0.0; 10];
    }

    pub fn observe_touch(&mut self, obj_idx: usize, map: &MapObs, seu_guard: bool) {
        if seu_guard {
            self.belief_seu_faults = self.belief_seu_faults.saturating_add(self.belief.scrub_seu());
        }
        if let Some(obj) = map.objects.get(obj_idx) {
            let mut bv = [0.0_f32; 12];
            for (slot, &p) in bv.iter_mut().take(10).zip(obj.perceptual.iter()) {
                *slot = sanitize_f32(p).clamp(-3.0, 3.0);
            }
            bv[10] = 1.0;
            bv[11] = ((self.nav_touch_count as f32) * 0.25).clamp(0.0, 1.0);
            let _ = self.belief.update(&bv);
        }
        self.nav_touch_count = self.nav_touch_count.saturating_add(1);
    }

    pub fn build_ventral_token_feat(b0: u8, b1: u8, out: &mut [f32; 256]) {
        out.fill(0.0);
        // 8-of-256 orthogonal antipodal quadrant code (8 x 32 slots; low collision on unseen words).
        let tok = ((b0 as u64) << 8) | (b1 as u64);
        let mut s = 0x1357_9BDF_2468_ACE0 ^ tok;
        for q in 0..8usize {
            s = splitmix64(s ^ ((q as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let slot = q * 32 + ((s as usize) % 32);
            out[slot] = if ((s >> 19) & 1) == 0 { 0.883_883_5_f32 } else { -0.883_883_5_f32 };
        }
    }

    /// Raw causal `&self` single-token rollout readout (`W_t -> g_raw(W_t) in R^10`).
    pub fn eval_token_raw(&self, b0: u8, b1: u8) -> [f32; 10] {
        let mut ro = DynamicRolloutState::new(self.ventral_eng.cfg);
        let active_v = self.ventral_eng.regime.active_idx();
        self.ventral_eng.begin_fresh_rollout(&mut ro);
        let mut feat = [0.0_f32; 256];
        Self::build_ventral_token_feat(b0, b1, &mut feat);
        let fg_len = self.ventral_eng.step_rollout(&mut ro, &feat).len();
        let mut out = [0.0_f32; 10];
        if fg_len > 0 {
            self.ventral_eng
                .readout_reg_from_features(active_v, &ro.feat_gated()[..fg_len], &mut out);
        }
        for v in &mut out {
            *v = sanitize_f32(*v);
        }
        out
    }

    /// Zero-input rollout readout capturing global `reg_b` / dataset-mean bias.
    pub fn eval_zero_bias(&self) -> [f32; 10] {
        let mut ro = DynamicRolloutState::new(self.ventral_eng.cfg);
        let active_v = self.ventral_eng.regime.active_idx();
        self.ventral_eng.begin_fresh_rollout(&mut ro);
        let feat = [0.0_f32; 256];
        let fg_len = self.ventral_eng.step_rollout(&mut ro, &feat).len();
        let mut out = [0.0_f32; 10];
        if fg_len > 0 {
            self.ventral_eng
                .readout_reg_from_features(active_v, &ro.feat_gated()[..fg_len], &mut out);
        }
        for v in &mut out {
            *v = sanitize_f32(*v);
        }
        out
    }

    /// Zero-centered single-token perceptual embedding `g(W_t) = eval_token_raw - eval_zero_bias`.
    pub fn eval_token_percept(&self, b0: u8, b1: u8) -> [f32; 10] {
        let raw = self.eval_token_raw(b0, b1);
        let zb = self.eval_zero_bias();
        let mut out = [0.0_f32; 10];
        for k in 0..10 {
            out[k] = sanitize_f32(raw[k] - zb[k]);
        }
        out
    }

    /// Two-Hemisphere Ventral Grounding:
    /// 1) Per-token additive perceptual embeddings `g(W_t) in R^10` + emergent norm gate (`ZERO` keywords).
    /// 2) Non-Abelian `FractionalOdCore` (`syntax_core`) over emergent `[ATTR_CLAUSE=0, NIBBLE=1..16]` stream.
    pub fn ground_target(
        &mut self,
        map: &MapObs,
        chan_a: &[u8],
        explore: bool,
        seu_guard: bool,
    ) -> NavDecision {
        if seu_guard {
            let _ = self.ventral_eng.scrub_all_seu();
            let _ = self.syntax_core.scrub_all_seu();
            self.belief_seu_faults = self.belief_seu_faults.saturating_add(self.belief.scrub_seu());
        }
        if let Some(hi) = map.oracle_stage1_highlight_idx {
            let clamped = hi.min(map.objects.len().saturating_sub(1));
            return NavDecision {
                chosen_target: clamped,
                chosen_avoid: None,
                stage1_oracle_used: true,
            };
        }

        let belief_step = self.nav_touch_count;
        let n_obj = map.objects.len();
        if n_obj == 0 {
            return NavDecision {
                chosen_target: 0,
                chosen_avoid: None,
                stage1_oracle_used: false,
            };
        }

        let mut tokens: Vec<(u8, u8)> = Vec::new();
        for ch in chan_a.chunks(CHAN_A_BYTES_PER_WORD) {
            tokens.push((ch[0], ch.get(1).copied().unwrap_or(0)));
        }

        let zero_bias = self.eval_zero_bias();
        let mut tok_vecs: Vec<[f32; 10]> = Vec::with_capacity(tokens.len());
        let mut tok_norms: Vec<f32> = Vec::with_capacity(tokens.len());
        let mut all_sum = [0.0_f32; 10];
        for &(b0, b1) in &tokens {
            let raw = self.eval_token_raw(b0, b1);
            let mut v = [0.0_f32; 10];
            for k in 0..10 {
                v[k] = sanitize_f32(raw[k] - zero_bias[k]);
            }
            let nsq: f32 = v.iter().map(|&x| x * x).sum();
            tok_norms.push(nsq.sqrt());
            for k in 0..10 {
                all_sum[k] = sanitize_f32(all_sum[k] + v[k]);
            }
            tok_vecs.push(v);
        }

        let max_norm = tok_norms.iter().copied().fold(0.0_f32, f32::max);
        let thresh = (0.26 * max_norm).max(0.28);
        let is_attr: Vec<bool> = if max_norm < 0.58 {
            vec![true; tokens.len()]
        } else {
            tok_norms.iter().map(|&n| n >= thresh).collect()
        };

        let mut clauses: Vec<Vec<usize>> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        for (i, &attr) in is_attr.iter().enumerate() {
            if attr {
                cur.push(i);
            } else if !cur.is_empty() {
                clauses.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            clauses.push(cur);
        }
        if clauses.is_empty() && !tokens.is_empty() {
            let mut best_t = 0usize;
            let mut best_n = -1.0_f32;
            for (i, &n) in tok_norms.iter().enumerate() {
                if n > best_n {
                    best_n = n;
                    best_t = i;
                }
            }
            clauses.push(vec![best_t]);
        }

        let mut clause_vecs = vec![[0.0_f32; 10]; clauses.len()];
        for (ci, cl) in clauses.iter().enumerate() {
            for &ti in cl {
                for k in 0..10 {
                    clause_vecs[ci][k] = sanitize_f32(clause_vecs[ci][k] + tok_vecs[ti][k]);
                }
            }
        }

        // Collapse each contiguous attribute span into `0`, and encode non-attr function tokens into
        // positional [lo_nibble=1..16, hi_nibble=17..32] (256 buckets, 2 steps/word, ~5% hash collision),
        // scanning through trailing postpositions after clause[1].
        let mut syntax_seq: Vec<u8> = Vec::new();
        if clauses.len() >= 2 {
            let end_tok = clauses
                .get(2)
                .and_then(|c| c.first().copied())
                .unwrap_or(tokens.len());
            let mut in_clause = false;
            for t_idx in 0..end_tok.min(tokens.len()) {
                if is_attr[t_idx] {
                    if !in_clause {
                        syntax_seq.push(0u8);
                        in_clause = true;
                    }
                } else {
                    in_clause = false;
                    let tok = ((tokens[t_idx].0 as u64) << 8) | (tokens[t_idx].1 as u64);
                    let h8 = (splitmix64(0x9E37_79B9_7F4A_7C15 ^ tok) & 0xFF) as u8;
                    syntax_seq.push(1u8 + (h8 & 0xF));
                    syntax_seq.push(17u8 + ((h8 >> 4) & 0xF));
                }
            }
        }

        let syntax_class = if clauses.len() >= 2 && !syntax_seq.is_empty() {
            if belief_step == 0 || self.last_chan_a != chan_a {
                self.syntax_core.reset();
                let mut onehot = [0.0_f32; 33];
                for &sym in &syntax_seq {
                    onehot.fill(0.0);
                    onehot[(sym as usize) % 33] = 1.0;
                    let _ = self.syntax_core.step_supervised(&onehot, false, 0, 0.0, 0.0);
                }
                let l0 = sanitize_f32(self.syntax_core.comb_logits.first().copied().unwrap_or(0.0));
                let l1 = sanitize_f32(self.syntax_core.comb_logits.get(1).copied().unwrap_or(0.0));
                if explore {
                    let mut probs = [0.0_f32; 2];
                    let mut psis = [0.0_f32; 2];
                    let scaled = [l0 * 0.6, l1 * 0.6];
                    rational_probs_p4_into(&scaled, &mut probs, &mut psis);
                    let p0 = 0.09 + 0.82 * probs[0];
                    self.rng = splitmix64(self.rng);
                    let u = ((self.rng >> 40) as f32) * 5.960_464_5e-8_f32;
                    if u <= p0 { 0 } else { 1 }
                } else if l1 > l0 {
                    1
                } else {
                    0
                }
            } else {
                self.last_syntax_class
            }
        } else {
            0
        };

        let (target_clause_idx, avoid_clause_idx) = if clauses.len() >= 2 && syntax_class == 1 {
            let av = Some(0usize);
            let tg = (1 + belief_step).min(clauses.len() - 1);
            (Some(tg), av)
        } else if !clauses.is_empty() {
            let tg = belief_step.min(clauses.len() - 1);
            (Some(tg), None)
        } else {
            (None, None)
        };

        let p_tgt = target_clause_idx.map(|ci| clause_vecs[ci]).unwrap_or([0.0; 10]);
        let p_av = avoid_clause_idx.map(|ci| clause_vecs[ci]).unwrap_or([0.0; 10]);

        let mut target_scores = vec![0.0_f32; n_obj];
        let mut avoid_scores = vec![0.0_f32; n_obj];
        for (oi, obj) in map.objects.iter().enumerate() {
            let mut dot_t = 0.0_f32;
            let mut dot_a = 0.0_f32;
            for k in 0..10 {
                dot_t += p_tgt[k] * sanitize_f32(obj.perceptual[k]);
                dot_a += p_av[k] * sanitize_f32(obj.perceptual[k]);
            }
            let touched_pen = if obj.touched { 6.0_f32 } else { 0.0_f32 };
            target_scores[oi] =
                sanitize_f32(dot_t - 0.85 * dot_a.max(0.0) - touched_pen).clamp(-12.0, 12.0);
            avoid_scores[oi] = sanitize_f32(dot_a).clamp(-12.0, 12.0);
        }

        let chosen_target = if explore {
            let mut probs = vec![0.0_f32; n_obj];
            let mut psis = vec![0.0_f32; n_obj];
            let scaled: Vec<f32> = target_scores.iter().map(|&s| s * 2.5).collect();
            rational_probs_p4_into(&scaled, &mut probs, &mut psis);
            self.rng = splitmix64(self.rng);
            let u = ((self.rng >> 40) as f32) * 5.960_464_5e-8_f32;
            let mut cdf = 0.0_f32;
            let mut picked = n_obj - 1;
            for (i, &p) in probs.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    picked = i;
                    break;
                }
            }
            picked
        } else {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in target_scores.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            best
        };

        let mut chosen_avoid = None;
        if avoid_clause_idx.is_some() {
            let mut best_av = 0.55_f32;
            for (i, &av) in avoid_scores.iter().enumerate() {
                if i != chosen_target && av > best_av {
                    best_av = av;
                    chosen_avoid = Some(i);
                }
            }
        }

        self.last_chan_a.clear();
        self.last_chan_a.extend_from_slice(chan_a);
        self.last_belief_step = belief_step;
        self.last_clauses = clauses;
        self.last_clause_vecs = clause_vecs;
        self.last_is_attr = is_attr;
        self.last_tok_norms = tok_norms;
        self.last_max_norm = max_norm;
        self.last_active_clause = target_clause_idx;
        self.last_avoid_clause = avoid_clause_idx;
        self.last_syntax_seq = syntax_seq;
        self.last_syntax_class = syntax_class;
        self.last_all_sum = all_sum;

        NavDecision {
            chosen_target,
            chosen_avoid,
            stage1_oracle_used: false,
        }
    }

    fn train_syntax_seq(&mut self, tgt_cls: usize) {
        if self.last_syntax_seq.is_empty() {
            return;
        }
        let mut onehot = [0.0_f32; 33];
        for _ in 0..2 {
            self.syntax_core.reset();
            for (idx, &sym) in self.last_syntax_seq.iter().enumerate() {
                onehot.fill(0.0);
                onehot[(sym as usize) % 33] = 1.0;
                let is_last = idx + 1 == self.last_syntax_seq.len();
                let _ = self
                    .syntax_core
                    .step_supervised(&onehot, is_last, tgt_cls, 0.09, 0.09);
            }
        }
    }

    /// Two-Hemisphere credit assignment: residual delta rule on active clause's lexical tokens +
    /// causal syntax reinforcement (`AvoidFirst` vs `OrderedSeq`) without cross-contamination.
    pub fn learn_ventral_from_outcome(
        &mut self,
        touched_obj_percept: [f32; 10],
        outcome: TouchOutcome,
        seu_guard: bool,
    ) {
        if seu_guard {
            let _ = self.ventral_eng.scrub_all_seu();
            let _ = self.syntax_core.scrub_all_seu();
            self.belief_seu_faults = self.belief_seu_faults.saturating_add(self.belief.scrub_seu());
        }
        if self.last_chan_a.is_empty() {
            return;
        }

        let mut touched = [0.0_f32; 10];
        for k in 0..10 {
            touched[k] = sanitize_f32(touched_obj_percept[k]).clamp(-3.0, 3.0);
        }

        let (dot0, dot1, cos1, dot_active): (f32, f32, f32, f32) = if self.last_clause_vecs.len() >= 2 {
            let c0 = self.last_clause_vecs[0];
            let c1 = self.last_clause_vecs[1];
            let d0: f32 = c0.iter().zip(touched.iter()).map(|(&a, &b)| a * b).sum();
            let d1: f32 = c1.iter().zip(touched.iter()).map(|(&a, &b)| a * b).sum();
            let c1_sq: f32 = c1.iter().map(|&a| a * a).sum();
            let t_sq: f32 = touched.iter().map(|&b| b * b).sum();
            let cos = d1 / ((c1_sq * t_sq).sqrt() + 1e-6);
            let d_act = if self.last_active_clause == Some(1) { d1 } else { d0 };
            (d0, d1, cos, d_act)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };
        let is_seq_misroute = matches!(outcome, TouchOutcome::WrongObj)
            && self.last_clauses.len() >= 2
            && self.last_belief_step == 0
            && self.last_syntax_class == 1
            && cos1 >= 0.65
            && dot1 > dot0 + 0.35;

        // 1) Syntax role supervision (only reinforce current class on Good when touched object matches active clause!)
        if self.last_clauses.len() >= 2 && !self.last_syntax_seq.is_empty() {
            match outcome {
                TouchOutcome::Good => {
                    if dot_active >= 0.45 {
                        self.train_syntax_seq(self.last_syntax_class);
                    }
                }
                TouchOutcome::AvoidHit => {
                    self.train_syntax_seq(1);
                }
                TouchOutcome::WrongObj => {
                    if is_seq_misroute {
                        self.train_syntax_seq(0);
                    }
                }
            }
        }

        // 2) Additive lexical grounding supervision (guard pure syntax misroutes!)
        let syntax_misroute_avoid = matches!(outcome, TouchOutcome::AvoidHit)
            && self.last_clauses.len() >= 2
            && self.last_syntax_class == 0;
        if syntax_misroute_avoid || is_seq_misroute {
            return;
        }

        let n_words = self.last_chan_a.len().div_ceil(CHAN_A_BYTES_PER_WORD);
        let (tokens_to_update, delta): (Vec<usize>, [f32; 10]) =
            if self.last_clauses.len() == 1 && matches!(outcome, TouchOutcome::Good) {
                let mut indices: Vec<usize> = (0..n_words)
                    .filter(|&ti| {
                        self.last_max_norm < 0.58
                            || self.last_is_attr.get(ti).copied().unwrap_or(true)
                            || self.last_tok_norms.get(ti).copied().unwrap_or(0.0) < 0.22
                    })
                    .collect();
                if indices.is_empty() {
                    indices = (0..n_words).collect();
                }
                let cur_sum: [f32; 10] = if indices.len() == n_words {
                    self.last_all_sum
                } else {
                    self.last_clause_vecs.first().copied().unwrap_or(self.last_all_sum)
                };
                let k_len = (indices.len() as f32).max(1.0);
                let mut d = [0.0_f32; 10];
                for k in 0..10 {
                    d[k] = ((touched[k] - cur_sum[k]) / k_len).clamp(-1.5, 1.5);
                }
                (indices, d)
            } else {
                let Some(ci) = self.last_active_clause else {
                    return;
                };
                let Some(cl) = self.last_clauses.get(ci).cloned() else {
                    return;
                };
                if cl.is_empty() {
                    return;
                }
                let clause_sum = self.last_clause_vecs.get(ci).copied().unwrap_or([0.0; 10]);
                let k_len = (cl.len() as f32).max(1.0);
                let d = match outcome {
                    TouchOutcome::Good => {
                        let mut d = [0.0_f32; 10];
                        for k in 0..10 {
                            d[k] = ((touched[k] - clause_sum[k]) / k_len).clamp(-1.5, 1.5);
                        }
                        d
                    }
                    TouchOutcome::AvoidHit => {
                        let mut d = [0.0_f32; 10];
                        for k in 0..10 {
                            d[k] = (-0.25 * touched[k] / k_len).clamp(-1.0, 1.0);
                        }
                        d
                    }
                    TouchOutcome::WrongObj => {
                        let dot_wrong: f32 = clause_sum
                            .iter()
                            .zip(touched.iter())
                            .map(|(&a, &b)| a * b)
                            .sum();
                        if dot_wrong <= 0.08 {
                            return;
                        }
                        let mut d = [0.0_f32; 10];
                        for k in 0..10 {
                            d[k] = (-0.22 * touched[k] / k_len).clamp(-1.0, 1.0);
                        }
                        d
                    }
                };
                (cl, d)
            };

        let zero_bias = self.eval_zero_bias();
        let is_single_good = self.last_clauses.len() == 1 && matches!(outcome, TouchOutcome::Good);
        let decay = if is_single_good { 0.08_f32 } else { 0.0_f32 };
        let mut feat = [0.0_f32; 256];
        let mut pred_out = [0.0_f32; 10];
        let mut tok_tgt = [0.0_f32; 10];
        for ti in tokens_to_update {
            if ti >= n_words {
                continue;
            }
            let base = ti * CHAN_A_BYTES_PER_WORD;
            let b0 = self.last_chan_a[base];
            let b1 = self.last_chan_a.get(base + 1).copied().unwrap_or(0);
            let cur_raw = self.eval_token_raw(b0, b1);
            for k in 0..10 {
                let centered = cur_raw[k] - zero_bias[k];
                tok_tgt[k] = sanitize_f32(cur_raw[k] + delta[k] - decay * centered).clamp(-2.5, 2.5);
            }
            Self::build_ventral_token_feat(b0, b1, &mut feat);
            self.ventral_eng.start_episode();
            let _ = self
                .ventral_eng
                .step_supervised_multi_reg(&feat, &tok_tgt, true, true, seu_guard, &mut pred_out);
        }
        // Keep unmerged non-attribute tokens (function words) cleanly decayed toward zero
        // so high-frequency command words never drift above the emergent norm threshold.
        if matches!(outcome, TouchOutcome::Good) && self.last_max_norm >= 0.58 {
            for ti in 0..n_words {
                if !self.last_is_attr.get(ti).copied().unwrap_or(true) {
                    let base = ti * CHAN_A_BYTES_PER_WORD;
                    let b0 = self.last_chan_a[base];
                    let b1 = self.last_chan_a.get(base + 1).copied().unwrap_or(0);
                    let cur_raw = self.eval_token_raw(b0, b1);
                    for k in 0..10 {
                        let centered = cur_raw[k] - zero_bias[k];
                        tok_tgt[k] = sanitize_f32(cur_raw[k] - 0.12 * centered).clamp(-2.5, 2.5);
                    }
                    Self::build_ventral_token_feat(b0, b1, &mut feat);
                    self.ventral_eng.start_episode();
                    let _ = self
                        .ventral_eng
                        .step_supervised_multi_reg(&feat, &tok_tgt, true, true, seu_guard, &mut pred_out);
                }
            }
        }
    }

    /// Dorsal spatial planner: projects `grid_5x5` through `SpatialD4`, combines egocentric target/avoid
    /// geometry and `CayleyBeliefState`, makes ONE RL decision over `CHAN_B_PERMS` (`0..6`), and emits `&[u8; 3]` `S_3` packet.
    pub fn emit_channel_b(
        &mut self,
        map: &MapObs,
        dec: &NavDecision,
        train: bool,
        seu_guard: bool,
        out_chan_b: &mut [u8; CHAN_B_LEN],
    ) {
        if seu_guard {
            self.belief_seu_faults = self.belief_seu_faults.saturating_add(self.belief.scrub_seu());
        }
        let _ = spatial_d4_project(&map.grid_5x5, 5, &mut self.d4_buf);
        let ex = sanitize_f32(map.executor_pose[0]).clamp(-1.0, 1.0);
        let ey = sanitize_f32(map.executor_pose[1]).clamp(-1.0, 1.0);
        let cos_h = sanitize_f32(map.executor_pose[2]).clamp(-1.0, 1.0);
        let sin_h = sanitize_f32(map.executor_pose[3]).clamp(-1.0, 1.0);

        let (dx_ego, dy_ego, dist, phys) = if let Some(tgt) = map.objects.get(dec.chosen_target) {
            let wx = sanitize_f32(tgt.x).clamp(-1.0, 1.0) - ex;
            let wy = sanitize_f32(tgt.y).clamp(-1.0, 1.0) - ey;
            let dxe = sanitize_f32(wx * cos_h + wy * sin_h);
            let dye = sanitize_f32(-wx * sin_h + wy * cos_h);
            let d = sanitize_f32((wx * wx + wy * wy).sqrt()).clamp(0.0, 2.5);
            let p = [
                sanitize_f32(tgt.perceptual[5]).clamp(-2.0, 2.0),
                sanitize_f32(tgt.perceptual[6]).clamp(-2.0, 2.0),
                sanitize_f32(tgt.perceptual[7]).clamp(-2.0, 2.0),
                sanitize_f32(tgt.perceptual[8]).clamp(-2.0, 2.0),
            ];
            (dxe, dye, d, p)
        } else {
            (0.0, 0.0, 0.0, [0.0; 4])
        };

        let (has_av, av_dxe, av_dye) = if let Some(avi) = dec.chosen_avoid {
            if let Some(av) = map.objects.get(avi) {
                let wx = sanitize_f32(av.x).clamp(-1.0, 1.0) - ex;
                let wy = sanitize_f32(av.y).clamp(-1.0, 1.0) - ey;
                (
                    1.0_f32,
                    sanitize_f32(wx * cos_h + wy * sin_h),
                    sanitize_f32(-wx * sin_h + wy * cos_h),
                )
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut feat = [0.0_f32; 30];
        for (slot, &d4) in feat.iter_mut().take(16).zip(self.d4_buf.iter()) {
            *slot = sanitize_f32(d4).clamp(-4.0, 4.0);
        }
        feat[16] = dx_ego.clamp(-2.0, 2.0);
        feat[17] = dy_ego.clamp(-2.0, 2.0);
        feat[18] = dist;
        feat[19] = phys[0];
        feat[20] = phys[1];
        feat[21] = phys[2];
        feat[22] = phys[3];
        feat[23] = has_av;
        feat[24] = av_dxe.clamp(-2.0, 2.0);
        feat[25] = av_dye.clamp(-2.0, 2.0);
        for bi in 0..4 {
            feat[26 + bi] = sanitize_f32(self.belief.state.get(bi).copied().unwrap_or(0.0)).clamp(-2.0, 2.0);
        }

        let (sym, _prob) = self.dorsal_eng.decide_rl(&feat, train, false, seu_guard);
        *out_chan_b = CHAN_B_PERMS[sym % CHAN_B_PERMS.len()];
    }

    pub fn observe_dorsal_reward(&mut self, reward: f32, done: bool, train: bool) {
        if !train {
            return;
        }
        self.dorsal_eng
            .observe_rl_reward(sanitize_f32(reward).clamp(-8.0, 8.0), &[], done, true);
    }

    pub fn end_dorsal_episode(&mut self, score_01: f32, train: bool) {
        if train {
            let _ = self
                .dorsal_eng
                .end_episode_score(sanitize_f32(score_01).clamp(0.0, 1.0), true);
        }
    }

    pub fn inject_bit30_seu(&mut self) {
        let vb = self.ventral_eng.regime.active_idx();
        let db = self.dorsal_eng.regime.active_idx();
        self.ventral_eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: vb, slot_idx: 0 });
        self.dorsal_eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: db, slot_idx: 0 });
        self.syntax_core.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        if let Some(first) = self.belief.state.first_mut() {
            let base = if !first.is_finite() || first.abs() < 1e-6 || first.abs() >= 2.0 { 1.25_f32 } else { *first };
            *first = f32::from_bits(base.to_bits() ^ (1u32 << 30));
        }
        if let Some(rg0) = self.belief.rotor_gauge.first_mut() {
            let base = if !rg0.is_finite() || rg0.abs() < 1e-6 || rg0.abs() >= 2.0 { 1.25_f32 } else { *rg0 };
            *rg0 = f32::from_bits(base.to_bits() ^ (1u32 << 30));
        }
    }

    #[inline]
    pub fn total_seu_faults(&self) -> u64 {
        self.ventral_eng.total_seu_faults()
            + self.dorsal_eng.total_seu_faults()
            + self.syntax_core.total_seu_faults()
            + self.belief_seu_faults
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.ventral_eng.memory_footprint_bytes()
            + self.dorsal_eng.memory_footprint_bytes()
            + self.syntax_core.memory_footprint_bytes()
            + self.belief.memory_footprint_bytes()
            + self.last_chan_a.capacity()
            + self.last_clauses.capacity() * std::mem::size_of::<Vec<usize>>()
            + self.last_clauses.iter().map(|v| v.capacity() * std::mem::size_of::<usize>()).sum::<usize>()
            + self.last_clause_vecs.capacity() * std::mem::size_of::<[f32; 10]>()
            + self.last_is_attr.capacity()
            + self.last_tok_norms.capacity() * 4
            + self.last_syntax_seq.capacity()
            + std::mem::size_of_val(&self.d4_buf)
    }
}

// ============================================================================
// AGENT 3: Blind Executor (Motor Cortex)
// ============================================================================

pub struct BlindExecutor {
    pub seq_core: FractionalOdCore,
    pub motor_eng: DynamicEngine,
    seq_feat_buf: [f32; 8],
}

impl BlindExecutor {
    pub fn new(seed: u64) -> Self {
        let mut f_cfg = FractionalOdConfig::bottom_up();
        f_cfg.max_dim = 4;
        f_cfg.enable_quat_retraction = false;
        f_cfg.enable_plasticity_revival = false;
        f_cfg.enable_cycle_consistency = false;
        f_cfg.init_u = 1.0;
        let mut seq_core = FractionalOdCore::new(2, CHAN_B_VOCAB, 6, seed ^ 0x6666_FFFF_0006, f_cfg);
        // Widen seeded random non-Abelian O(4) Givens angles + parity angles per generator (ZERO codebook!)
        // so ordered S_3 packets separate cleanly in 3D/4D + parity space without supervised labels.
        let mut s_rng = splitmix64(seed ^ 0x6666_AAAA_0006);
        for pl in &mut seq_core.planes {
            for slot in pl.iter_mut().take(6) {
                s_rng = splitmix64(s_rng);
                *slot = rand_signed_f32(&mut s_rng) * 1.45;
            }
        }
        for b in &mut seq_core.betas {
            s_rng = splitmix64(s_rng);
            *b = 0.45 + rand_signed_f32(&mut s_rng) * 0.25;
        }

        let mut m_cfg = EngineConfig::continuous_rl(2, 16, 1, seed ^ 0x7777_1111_0007);
        m_cfg.backbone.n_b0 = 2;
        m_cfg.backbone.n_b1_2d = 10;
        m_cfg.backbone.n_b2_3d = 4;
        m_cfg.backbone.n_nl_pairs = 3;
        m_cfg.backbone.enable_fractional_od_band = true;
        m_cfg.backbone.n_frac_od_slots = 2;
        m_cfg.backbone.rtrl_lr = 0.015;
        m_cfg.head.ro_lr = 0.045;
        m_cfg.head.critic_lr = 0.080;
        m_cfg.head.entropy_beta = 0.020;
        m_cfg.head.gamma = 0.90;
        m_cfg.head.trace_lambda = 0.65;
        m_cfg.regime.max_banks = 1;
        m_cfg.regime.enable_bank_switching = false;
        m_cfg.regime.enable_bartlett_ph = false;
        let mut motor_eng = DynamicEngine::new(m_cfg);
        motor_eng.start_episode();

        Self {
            seq_core,
            motor_eng,
            seq_feat_buf: [0.0; 8],
        }
    }

    pub fn reset_episode(&mut self) {
        self.seq_core.reset();
        self.motor_eng.start_episode();
        self.seq_feat_buf.fill(0.0);
    }

    /// Decodes strictly ordered `chan_b` bytes via pure non-Abelian `FractionalOdCore` kinematics
    /// (`0` text, `0` map, `0` codebook lookup!).
    pub fn decode_channel_b(&mut self, chan_b: &[u8], _train: bool, seu_guard: bool) -> [f32; 8] {
        if seu_guard {
            let _ = self.seq_core.scrub_all_seu();
        }
        self.seq_core.reset();
        if chan_b.is_empty() {
            self.seq_feat_buf.fill(0.0);
            return self.seq_feat_buf;
        }
        let mut onehot = [0.0_f32; CHAN_B_VOCAB];
        for &raw_b in chan_b {
            let b = (raw_b as usize) % CHAN_B_VOCAB;
            onehot.fill(0.0);
            onehot[b] = 1.0;
            self.seq_core.step_forward_and_rtrl(&onehot, false);
        }
        let u0 = self.seq_core.state.first().map(|f| f[0]).unwrap_or([0.0; 7]);
        let u1 = self.seq_core.state.get(1).map(|f| f[0]).unwrap_or([0.0; 7]);
        self.seq_feat_buf = [
            sanitize_f32(u0[0]).clamp(-2.0, 2.0),
            sanitize_f32(u0[1]).clamp(-2.0, 2.0),
            sanitize_f32(u0[2]).clamp(-2.0, 2.0),
            sanitize_f32(u0[6]).clamp(-2.0, 2.0),
            sanitize_f32(u1[0]).clamp(-2.0, 2.0),
            sanitize_f32(u1[1]).clamp(-2.0, 2.0),
            sanitize_f32(u1[2]).clamp(-2.0, 2.0),
            sanitize_f32(u1[6]).clamp(-2.0, 2.0),
        ];
        self.seq_feat_buf
    }

    /// Executes ONE continuous motor command per macro-step from `[decoded_chan_b(8), proprio(8)]`.
    pub fn step_motor(
        &mut self,
        proprio: &ProprioObs,
        train: bool,
        seu_guard: bool,
    ) -> [f32; 2] {
        let mut x = [0.0_f32; 16];
        for i in 0..8 {
            x[i] = sanitize_f32(self.seq_feat_buf[i] * 2.5).clamp(-4.0, 4.0);
            x[8 + i] = sanitize_f32(proprio.vec[i]).clamp(-4.0, 4.0);
        }
        let mut act = [0.0_f32; 2];
        let _ = self
            .motor_eng
            .decide_continuous_rl(&x, &mut act, train, false, seu_guard);
        [
            sanitize_f32(act[0]).clamp(-1.0, 1.0),
            sanitize_f32(act[1]).clamp(-1.0, 1.0),
        ]
    }

    pub fn observe_reward(&mut self, reward: f32, done: bool, train: bool) {
        if !train {
            return;
        }
        self.motor_eng
            .observe_rl_reward(sanitize_f32(reward).clamp(-8.0, 8.0), &[], done, true);
    }

    pub fn end_episode(&mut self, score_01: f32, train: bool) {
        if train {
            let _ = self
                .motor_eng
                .end_episode_score(sanitize_f32(score_01).clamp(0.0, 1.0), true);
        }
    }

    pub fn inject_bit30_seu(&mut self) {
        self.seq_core.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        let mb = self.motor_eng.regime.active_idx();
        self.motor_eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: mb, slot_idx: 0 });
    }

    #[inline]
    pub fn total_seu_faults(&self) -> u64 {
        self.seq_core.total_seu_faults() + self.motor_eng.total_seu_faults()
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.seq_core.memory_footprint_bytes()
            + self.motor_eng.memory_footprint_bytes()
            + std::mem::size_of_val(&self.seq_feat_buf)
    }
}

// ============================================================================
// Crew Wrapper + M5 MCC6 / MCB6 + FODQ / CBLQ Q14 Capsules
// ============================================================================

const FODQ_MAGIC: [u8; 4] = *b"FODQ";
const CBLQ_MAGIC: [u8; 4] = *b"CBLQ";

fn push_f32_block_q14(buf: &mut Vec<u8>, vals: &[f32]) {
    let mut max_abs = 1e-6_f32;
    for &v in vals {
        let av = sanitize_f32(v).abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    let scale = max_abs.min(1024.0);
    buf.extend_from_slice(&scale.to_le_bytes());
    let inv = 16384.0_f32 / scale;
    for &v in vals {
        let q = (sanitize_f32(v) * inv).round().clamp(-32767.0, 32767.0) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
}

fn read_f32_block_q14(src: &[u8], pos: &mut usize, count: usize) -> Result<Vec<f32>, SerdeError> {
    let need = 4usize.checked_add(count.saturating_mul(2)).ok_or(SerdeError::Truncated)?;
    let end = pos.checked_add(need).ok_or(SerdeError::Truncated)?;
    if end > src.len() {
        return Err(SerdeError::Truncated);
    }
    let scale = f32::from_le_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
    if !scale.is_finite() || scale <= 0.0 || scale > 2048.0 {
        return Err(SerdeError::ConfigMismatch);
    }
    *pos += 4;
    let mut out = Vec::with_capacity(count);
    let q_scale = scale / 16384.0_f32;
    for _ in 0..count {
        let q = i16::from_le_bytes([src[*pos], src[*pos + 1]]);
        *pos += 2;
        out.push((q as f32) * q_scale);
    }
    Ok(out)
}

fn verify_magic_and_fnv(bytes: &[u8], magic: &[u8; 4], min_len: usize) -> Result<usize, SerdeError> {
    if bytes.len() < min_len {
        return Err(SerdeError::Truncated);
    }
    if bytes[..4] != *magic {
        return Err(SerdeError::BadMagic);
    }
    let payload_end = bytes.len() - 8;
    let stored = u64::from_le_bytes([
        bytes[payload_end],
        bytes[payload_end + 1],
        bytes[payload_end + 2],
        bytes[payload_end + 3],
        bytes[payload_end + 4],
        bytes[payload_end + 5],
        bytes[payload_end + 6],
        bytes[payload_end + 7],
    ]);
    if fnv1a64_bytes(&bytes[..payload_end]) != stored {
        return Err(SerdeError::ChecksumMismatch);
    }
    Ok(payload_end)
}

pub fn serialize_frac_od_q14(core: &FractionalOdCore) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&FODQ_MAGIC);
    buf.push(2u8);
    buf.push(core.frames as u8);
    buf.extend_from_slice(&(core.num_inputs as u16).to_le_bytes());
    buf.extend_from_slice(&(core.num_classes as u16).to_le_bytes());
    buf.push(if core.quats.is_empty() { 0u8 } else { 1u8 });
    buf.push(core.cfg.max_dim as u8);

    let gu_flat: Vec<f32> = core.gate_u.iter().flat_map(|r| r.iter().copied()).collect();
    let pl_flat: Vec<f32> = core.planes.iter().flat_map(|r| r.iter().copied()).collect();
    let q_flat: Vec<f32> = core.quats.iter().flat_map(|r| r.iter().copied()).collect();
    let hv_flat: Vec<f32> = core.h_vec.iter().flat_map(|r| r.iter().copied()).collect();
    let pr_flat: Vec<f32> = core.proto.iter().flat_map(|r| r.iter().copied()).collect();

    push_f32_block_q14(&mut buf, &gu_flat);
    push_f32_block_q14(&mut buf, &pl_flat);
    push_f32_block_q14(&mut buf, &q_flat);
    push_f32_block_q14(&mut buf, &hv_flat);
    push_f32_block_q14(&mut buf, &core.betas);
    push_f32_block_q14(&mut buf, &pr_flat);
    push_f32_block_q14(&mut buf, &core.frame_acc_ema);

    let chk = fnv1a64_bytes(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    buf
}

pub fn deserialize_frac_od_q14(core: &mut FractionalOdCore, bytes: &[u8]) -> Result<(), SerdeError> {
    let payload_end = verify_magic_and_fnv(bytes, &FODQ_MAGIC, 12 + 8)?;
    if bytes[4] != 2u8 {
        return Err(SerdeError::UnsupportedVersion);
    }
    let frames = bytes[5] as usize;
    let num_inputs = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    let num_classes = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let has_quats = bytes[10] != 0;
    let max_dim = bytes[11] as usize;
    if frames != core.frames
        || num_inputs != core.num_inputs
        || num_classes != core.num_classes
        || has_quats != !core.quats.is_empty()
        || max_dim != core.cfg.max_dim
    {
        return Err(SerdeError::ConfigMismatch);
    }

    let payload = &bytes[..payload_end];
    let mut pos = 12usize;
    let gu_cnt = core.gate_u.len() * core.gate_u.first().map(|r| r.len()).unwrap_or(0);
    let pl_cnt = core.planes.len() * core.planes.first().map(|r| r.len()).unwrap_or(0);
    let q_cnt = core.quats.len() * 4;
    let hv_cnt = core.h_vec.len() * core.h_vec.first().map(|r| r.len()).unwrap_or(0);
    let b_cnt = core.betas.len();
    let pr_cnt = core.proto.len() * core.proto.first().map(|r| r.len()).unwrap_or(0);
    let acc_cnt = core.frame_acc_ema.len();

    let gu_v = read_f32_block_q14(payload, &mut pos, gu_cnt)?;
    let pl_v = read_f32_block_q14(payload, &mut pos, pl_cnt)?;
    let q_v = read_f32_block_q14(payload, &mut pos, q_cnt)?;
    let hv_v = read_f32_block_q14(payload, &mut pos, hv_cnt)?;
    let b_v = read_f32_block_q14(payload, &mut pos, b_cnt)?;
    let pr_v = read_f32_block_q14(payload, &mut pos, pr_cnt)?;
    let acc_v = read_f32_block_q14(payload, &mut pos, acc_cnt)?;
    if pos != payload_end {
        return Err(SerdeError::Truncated);
    }

    // All validation passed cleanly -> commit atomically into core
    let mut idx = 0;
    for r in &mut core.gate_u {
        for v in r.iter_mut() {
            *v = gu_v[idx].clamp(-4.0, 4.0);
            idx += 1;
        }
    }
    idx = 0;
    for r in &mut core.planes {
        for v in r.iter_mut() {
            *v = pl_v[idx];
            idx += 1;
        }
    }
    idx = 0;
    for r in &mut core.quats {
        for v in r.iter_mut() {
            *v = q_v[idx];
            idx += 1;
        }
    }
    idx = 0;
    for r in &mut core.h_vec {
        for v in r.iter_mut() {
            *v = hv_v[idx];
            idx += 1;
        }
    }
    core.betas.copy_from_slice(&b_v);
    idx = 0;
    for r in &mut core.proto {
        for v in r.iter_mut() {
            *v = pr_v[idx];
            idx += 1;
        }
    }
    core.frame_acc_ema.copy_from_slice(&acc_v);
    core.sens.fill([0.0; 7]);
    core.sens_alpha.fill([0.0; 7]);
    core.cov_ema.fill([[0.0; 6]; 6]);
    core.reset();
    Ok(())
}

pub fn serialize_belief_q14(belief: &CayleyBeliefState) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&CBLQ_MAGIC);
    buf.push(1u8);
    buf.extend_from_slice(&(belief.dim as u16).to_le_bytes());
    push_f32_block_q14(&mut buf, &belief.rotor_gauge);
    let chk = fnv1a64_bytes(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    buf
}

pub fn deserialize_belief_q14(belief: &mut CayleyBeliefState, bytes: &[u8]) -> Result<(), SerdeError> {
    let payload_end = verify_magic_and_fnv(bytes, &CBLQ_MAGIC, 7 + 8)?;
    if bytes[4] != 1u8 {
        return Err(SerdeError::UnsupportedVersion);
    }
    let dim = u16::from_le_bytes([bytes[5], bytes[6]]) as usize;
    if dim != belief.dim {
        return Err(SerdeError::ConfigMismatch);
    }
    let payload = &bytes[..payload_end];
    let mut pos = 7usize;
    let rg = read_f32_block_q14(payload, &mut pos, belief.rotor_gauge.len())?;
    if pos != payload_end {
        return Err(SerdeError::Truncated);
    }
    belief.rotor_gauge.copy_from_slice(&rg);
    belief.reset();
    Ok(())
}

#[derive(Clone, Debug)]
pub struct CrewCapsules {
    pub reader_ckpt: Vec<u8>,
    pub ventral_ckpt: Vec<u8>,
    pub dorsal_ckpt: Vec<u8>,
    pub motor_ckpt: Vec<u8>,
    pub reader_q14_bank0: Vec<u8>,
    pub ventral_q14_bank0: Vec<u8>,
    pub dorsal_q14_bank0: Vec<u8>,
    pub motor_q14_bank0: Vec<u8>,
    pub exec_seq_q14: Vec<u8>,
    pub nav_syntax_q14: Vec<u8>,
    pub nav_belief_q14: Vec<u8>,
}

impl CrewCapsules {
    /// Total Q14 quantized weight payloads (4 `MCB6` Q14 Bank0 + 2 `FODQ` Q14 + 1 `CBLQ` Q14).
    pub fn q14_weights_bytes(&self) -> usize {
        self.reader_q14_bank0.len()
            + self.ventral_q14_bank0.len()
            + self.dorsal_q14_bank0.len()
            + self.motor_q14_bank0.len()
            + self.exec_seq_q14.len()
            + self.nav_syntax_q14.len()
            + self.nav_belief_q14.len()
    }

    /// Complete portable wire package (4 `MCC6` F32 engine/backbone/normalizer checkpoints + all 7 Q14 quantized weight payloads).
    pub fn full_wire_capsule_bytes(&self) -> usize {
        self.q14_weights_bytes()
            + self.reader_ckpt.len()
            + self.ventral_ckpt.len()
            + self.dorsal_ckpt.len()
            + self.motor_ckpt.len()
    }

    /// Writes all 11 portable capsule blobs (`4 MCC6 + 4 MCB6 Q14 + 2 FODQ Q14 + 1 CBLQ Q14`) to `dir`.
    pub fn write_to_dir(&self, dir: &std::path::Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("reader_ckpt.mcc6"), &self.reader_ckpt)?;
        std::fs::write(dir.join("ventral_ckpt.mcc6"), &self.ventral_ckpt)?;
        std::fs::write(dir.join("dorsal_ckpt.mcc6"), &self.dorsal_ckpt)?;
        std::fs::write(dir.join("motor_ckpt.mcc6"), &self.motor_ckpt)?;
        std::fs::write(dir.join("reader_bank0_q14.mcb6"), &self.reader_q14_bank0)?;
        std::fs::write(dir.join("ventral_bank0_q14.mcb6"), &self.ventral_q14_bank0)?;
        std::fs::write(dir.join("dorsal_bank0_q14.mcb6"), &self.dorsal_q14_bank0)?;
        std::fs::write(dir.join("motor_bank0_q14.mcb6"), &self.motor_q14_bank0)?;
        std::fs::write(dir.join("exec_seq_q14.fodq"), &self.exec_seq_q14)?;
        std::fs::write(dir.join("nav_syntax_q14.fodq"), &self.nav_syntax_q14)?;
        std::fs::write(dir.join("nav_belief_q14.cblq"), &self.nav_belief_q14)?;
        Ok(())
    }

    /// Reads all 11 portable capsule blobs back from `dir`.
    pub fn read_from_dir(dir: &std::path::Path) -> std::io::Result<Self> {
        Ok(Self {
            reader_ckpt: std::fs::read(dir.join("reader_ckpt.mcc6"))?,
            ventral_ckpt: std::fs::read(dir.join("ventral_ckpt.mcc6"))?,
            dorsal_ckpt: std::fs::read(dir.join("dorsal_ckpt.mcc6"))?,
            motor_ckpt: std::fs::read(dir.join("motor_ckpt.mcc6"))?,
            reader_q14_bank0: std::fs::read(dir.join("reader_bank0_q14.mcb6"))?,
            ventral_q14_bank0: std::fs::read(dir.join("ventral_bank0_q14.mcb6"))?,
            dorsal_q14_bank0: std::fs::read(dir.join("dorsal_bank0_q14.mcb6"))?,
            motor_q14_bank0: std::fs::read(dir.join("motor_bank0_q14.mcb6"))?,
            exec_seq_q14: std::fs::read(dir.join("exec_seq_q14.fodq"))?,
            nav_syntax_q14: std::fs::read(dir.join("nav_syntax_q14.fodq"))?,
            nav_belief_q14: std::fs::read(dir.join("nav_belief_q14.cblq"))?,
        })
    }
}

pub struct BmdCrew {
    pub reader: BlindReader,
    pub navigator: MuteNavigator,
    pub executor: BlindExecutor,
}

impl BmdCrew {
    pub fn new(seed: u64) -> Self {
        Self {
            reader: BlindReader::new(seed),
            navigator: MuteNavigator::new(seed),
            executor: BlindExecutor::new(seed),
        }
    }

    pub fn reset_episode(&mut self) {
        self.reader.reset_episode();
        self.navigator.reset_episode();
        self.executor.reset_episode();
    }

    pub fn inject_bit30_seu(&mut self, role: AgentRole) {
        match role {
            AgentRole::Reader => {
                let rb = self.reader.eng.regime.active_idx();
                self.reader
                    .eng
                    .inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: rb, slot_idx: 0 });
            }
            AgentRole::Navigator => self.navigator.inject_bit30_seu(),
            AgentRole::Executor => self.executor.inject_bit30_seu(),
        }
    }

    pub fn total_seu_faults(&self) -> u64 {
        self.reader.eng.total_seu_faults()
            + self.navigator.total_seu_faults()
            + self.executor.total_seu_faults()
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.reader.memory_bytes() + self.navigator.memory_bytes() + self.executor.memory_bytes()
    }

    pub fn export_capsules_q14(&self) -> Result<CrewCapsules, SerdeError> {
        Ok(CrewCapsules {
            reader_ckpt: self.reader.eng.to_checkpoint_bytes(),
            ventral_ckpt: self.navigator.ventral_eng.to_checkpoint_bytes(),
            dorsal_ckpt: self.navigator.dorsal_eng.to_checkpoint_bytes(),
            motor_ckpt: self.executor.motor_eng.to_checkpoint_bytes(),
            reader_q14_bank0: self.reader.eng.export_bank_bytes(0, BankQuant::Q14)?,
            ventral_q14_bank0: self.navigator.ventral_eng.export_bank_bytes(0, BankQuant::Q14)?,
            dorsal_q14_bank0: self.navigator.dorsal_eng.export_bank_bytes(0, BankQuant::Q14)?,
            motor_q14_bank0: self.executor.motor_eng.export_bank_bytes(0, BankQuant::Q14)?,
            exec_seq_q14: serialize_frac_od_q14(&self.executor.seq_core),
            nav_syntax_q14: serialize_frac_od_q14(&self.navigator.syntax_core),
            nav_belief_q14: serialize_belief_q14(&self.navigator.belief),
        })
    }

    pub fn import_capsules_q14(&mut self, caps: &CrewCapsules) -> Result<(), SerdeError> {
        let mut staged = BmdCrew::new(0);
        staged.reader.rng = self.reader.rng;
        staged.navigator.rng = self.navigator.rng;
        staged.reader.eng.load_checkpoint_in_place(&caps.reader_ckpt)?;
        staged.navigator.ventral_eng.load_checkpoint_in_place(&caps.ventral_ckpt)?;
        staged.navigator.dorsal_eng.load_checkpoint_in_place(&caps.dorsal_ckpt)?;
        staged.executor.motor_eng.load_checkpoint_in_place(&caps.motor_ckpt)?;
        staged.reader.eng.import_bank_from_slice(0, &caps.reader_q14_bank0)?;
        staged.navigator.ventral_eng.import_bank_from_slice(0, &caps.ventral_q14_bank0)?;
        staged.navigator.dorsal_eng.import_bank_from_slice(0, &caps.dorsal_q14_bank0)?;
        staged.executor.motor_eng.import_bank_from_slice(0, &caps.motor_q14_bank0)?;
        deserialize_frac_od_q14(&mut staged.executor.seq_core, &caps.exec_seq_q14)?;
        deserialize_frac_od_q14(&mut staged.navigator.syntax_core, &caps.nav_syntax_q14)?;
        deserialize_belief_q14(&mut staged.navigator.belief, &caps.nav_belief_q14)?;
        staged.reader.reward_ema = 0.0;
        staged.navigator.d4_buf = [0.0; 16];
        staged.reset_episode();
        *self = staged;
        Ok(())
    }
}
