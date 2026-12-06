// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! MicroContinualCore v0.6.0 — 16-Stage "Simple-to-Boss" Lifelong Continual Curriculum Benchmark
//!
//! Tests the FULL v0.6.0 stack with ALL compatible architectural mechanisms enabled simultaneously
//! on ONE SINGLE unbroken engine instance (ZERO memory reset, ZERO weight wipe, ZERO task-ID oracle)
//! progressing from elementary linear rules to non-abelian group theory, fractional power-law memory,
//! compositional multi-task regression, working-memory RL, physical control, and a live Bit-30 SEU Boss!
//!
//! Active mechanisms in `v0.6.0 ALL-ON`:
//!   - Input (M1):        16-ch universal sensory bus, delta velocity channel `dx_t`, smooth Welford norm
//!   - Backbone (v0.5.1): Band0(4) + Band1(12x2D) + Band2(8x3D) + Selectivity + Local Feedback
//!   - P1/P2/P3/P4:       J-XOR + Cross3D + 2ndMoment, Per-Bank SO(2)/SO(3) Rotor Adapter,
//!                        Finsler-Randers Directional Diode, Lyapunov/LK Plasticity Gating
//!   - M2-B:              Continuous Fractional Dimension Band (`4x4D`, adaptive `d_eff in [2, 4]`)
//!   - M2.1-A & M2.1-B:   Stateless 2-Pass ThoughtLoop (`K=2, rank=4`) + Cross-Bank Soft Blending ("Imagination")
//!   - M3-A & M3-B:       Fractional Cayley Powers (`4 triads = 12 sub-rotors`) + Power-Law Tails (`8 ch, adaptive beta`)
//!   - Head & Regime:     DualActorCritic (`8 classes + 1 reg`, action masking, IDBD, RL traces,
//!                        20 banks with 0 B sleeping-bank optimizer RAM, Bartlett PH + Probe-Before-Allocate)
//!
//! Five-way scientific comparison (5 seeds each, exact same data streams per seed, equalized `learn_norm = true`):
//!   1. `ALL-ON SharedBB LL`  (ALL mechanisms ON, `shared_backbone = true`, 20 banks, ZERO reset)
//!   2. `ALL-ON IndepBB LL`   (ALL mechanisms ON, `shared_backbone = false`, 20 banks, ZERO reset)
//!   3. `OneConfig LL`        (canonical baseline, 20 banks, ZERO reset)
//!   4. `1-Bank LL`           (ALL mechanisms ON, 1 bank, no switching/blending, ZERO reset)
//!   5. `Scratch`             (brand-new `ALL-ON` engine per stage -> exact forward-transfer control!)
//!
//! Run:
//!   cargo run --release --bin bench_v060_lifelong_curriculum

use std::thread;
use std::time::Instant;

use micro_continual_core::math::{rand_signed_f32, rand_unit_f32, splitmix64};
use micro_continual_core::{
    DynamicEngine, DynamicRolloutState, EngineConfig, FaultInjectable, SeuTarget, XRayTelemetry,
};

const RAW_IN: usize = 16;
const NUM_CLASSES: usize = 8;
const MAX_BANKS: usize = 20;
const NUM_STAGES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StageKind {
    Cls { valid_classes: usize },
    Reg,
    RlAcc { valid_actions: usize },
    RlCartPole,
}

#[derive(Clone, Copy)]
struct StageSpec {
    id: &'static str,
    name: &'static str,
    kind: StageKind,
    episodes: usize,
    eval_tail_eps: usize,
}

const STAGES: [StageSpec; NUM_STAGES] = [
    StageSpec { id: "S01", name: "Linear Sign (2c)",        kind: StageKind::Cls { valid_classes: 2 }, episodes: 120, eval_tail_eps: 30 },
    StageSpec { id: "S02", name: "Spatial XOR (2c)",        kind: StageKind::Cls { valid_classes: 2 }, episodes: 160, eval_tail_eps: 30 },
    StageSpec { id: "S03", name: "Temp Delay-4 (2c)",       kind: StageKind::Cls { valid_classes: 2 }, episodes: 160, eval_tail_eps: 30 },
    StageSpec { id: "S04", name: "Temp XOR-6 (2c)",         kind: StageKind::Cls { valid_classes: 2 }, episodes: 200, eval_tail_eps: 35 },
    StageSpec { id: "S05", name: "Mod-3 Counter (3c)",      kind: StageKind::Cls { valid_classes: 3 }, episodes: 180, eval_tail_eps: 35 },
    StageSpec { id: "S06", name: "Harmonic Waves (4c)",     kind: StageKind::Cls { valid_classes: 4 }, episodes: 180, eval_tail_eps: 35 },
    StageSpec { id: "S07", name: "Cyclic Group C5 (5c)",    kind: StageKind::Cls { valid_classes: 5 }, episodes: 200, eval_tail_eps: 35 },
    StageSpec { id: "S08", name: "Dihedral D4 (8c,NA)",     kind: StageKind::Cls { valid_classes: 8 }, episodes: 260, eval_tail_eps: 40 },
    StageSpec { id: "S09", name: "Quaternion Q8 (8c,NA)",   kind: StageKind::Cls { valid_classes: 8 }, episodes: 260, eval_tail_eps: 40 },
    StageSpec { id: "S10", name: "Dyck-2 Depth (4c)",       kind: StageKind::Cls { valid_classes: 4 }, episodes: 220, eval_tail_eps: 35 },
    StageSpec { id: "S11", name: "AR(2) Osc Reg",           kind: StageKind::Reg,                      episodes: 160, eval_tail_eps: 30 },
    StageSpec { id: "S12", name: "PowerLaw ARFI Reg",       kind: StageKind::Reg,                      episodes: 200, eval_tail_eps: 35 },
    StageSpec { id: "S13", name: "Compositional Reg",       kind: StageKind::Reg,                      episodes: 200, eval_tail_eps: 35 },
    StageSpec { id: "S14", name: "RepeatPrev-8 RL (4a)",    kind: StageKind::RlAcc { valid_actions: 4 }, episodes: 260, eval_tail_eps: 40 },
    StageSpec { id: "S15", name: "CartPole-v1 RL (2a)",     kind: StageKind::RlCartPole,               episodes: 240, eval_tail_eps: 40 },
    StageSpec { id: "S16", name: "BOSS FlipWind+SEU",       kind: StageKind::RlCartPole,               episodes: 260, eval_tail_eps: 40 },
];

fn make_all_on_cfg(seed: u64, multi_bank: bool) -> EngineConfig {
    let mut cfg = EngineConfig::one_config(NUM_CLASSES, RAW_IN, seed);
    // Backbone: ALL v0.5.1 + M2 + M2.1 + M3 mechanisms enabled simultaneously!
    cfg.backbone.use_band0 = true;
    cfg.backbone.n_b0 = 4;
    cfg.backbone.n_b1_2d = 12;
    cfg.backbone.n_b2_3d = 8;
    cfg.backbone.n_nl_pairs = 3;
    cfg.backbone.shared_backbone = true;
    cfg.backbone.enable_selectivity = true;
    cfg.backbone.enable_local_feedback = true;
    cfg.backbone.enable_j_xor = true;                   // P1
    cfg.backbone.enable_bank_rotor_adapter = multi_bank; // P2
    cfg.backbone.enable_finsler_diode = true;           // P3
    cfg.backbone.enable_fractional_od_band = true;      // M2-B
    cfg.backbone.n_frac_od_slots = 4;
    cfg.backbone.freeze_frac_gates = false;
    cfg.backbone.init_frac_u = [0.25, 0.25];
    cfg.backbone.enable_thought_loop = true;            // M2.1-A
    cfg.backbone.thought_loop_rank = 4;
    cfg.backbone.enable_frac_cayley_powers = true;      // M3-A
    cfg.backbone.n_frac_power_triads = 4;
    cfg.backbone.frac_power_same_power_ctrl = false;
    cfg.backbone.enable_powerlaw_tail = true;           // M3-B
    cfg.backbone.n_powerlaw_channels = 8;
    cfg.backbone.freeze_powerlaw_beta = false;
    cfg.backbone.exact_inv_sqrt = true;

    // Head: DualActorCritic + IDBD + RL traces + M2.1-B Cross-Bank Soft Blending
    cfg.head.enable_idbd = true;
    cfg.head.enable_idbd_binary_fix = true;
    cfg.head.enable_rl_traces = true;
    cfg.head.enable_bank_blending = multi_bank;         // M2.1-B

    // Regime: Bartlett PH + Probe-Before-Allocate + Surprise RL + P4 Lyap/LK
    cfg.regime.max_banks = if multi_bank { MAX_BANKS } else { 1 };
    cfg.regime.enable_bank_switching = multi_bank;
    cfg.regime.enable_bartlett_ph = multi_bank;
    cfg.regime.enable_surprise_rl = true;
    cfg.regime.enable_lyap_lk = true;                   // P4
    cfg.regime.probe_episodes = 2;
    cfg
}

fn make_all_on_indep_cfg(seed: u64) -> EngineConfig {
    let mut cfg = make_all_on_cfg(seed, true);
    cfg.backbone.shared_backbone = false;
    // C4 fix: keep `cfg.input.learn_norm` identical to SharedBB / OneConfig / 1-Bank / Scratch
    // (no hidden preprocessing confounder between compared variants!).
    cfg
}

fn make_one_config_lifelong(seed: u64) -> EngineConfig {
    let mut cfg = EngineConfig::one_config(NUM_CLASSES, RAW_IN, seed);
    cfg.regime.max_banks = MAX_BANKS;
    cfg.regime.probe_episodes = 2;
    cfg
}

fn make_cortical_columns_lifelong(seed: u64) -> EngineConfig {
    EngineConfig::cortical_columns(NUM_CLASSES, RAW_IN, MAX_BANKS, seed)
}

// ============================================================================
// Exact Group Algebra Helpers (Zero-Oracle)
// ============================================================================

#[inline]
fn d4_step(state: usize, op: usize) -> usize {
    // D4 order 8: state = r + 4*f (r in 0..4, f in 0..2)
    // op 0: R (rot +90), op 1: R^-1 (rot -90), op 2: S (reflection: (4-r)%4, f^1)
    let r = state & 3;
    let f = (state >> 2) & 1;
    match op {
        0 => ((r + 1) & 3) | (f << 2),
        1 => ((r + 3) & 3) | (f << 2),
        _ => ((4 - r) & 3) | ((f ^ 1) << 2),
    }
}

#[inline]
fn q8_step(state: usize, op: usize) -> usize {
    // Q8 order 8: state = 2*basis + sign (basis: 0=1, 1=i, 2=j, 3=k; sign: 0=+, 1=-)
    // Left multiplication by op 0=i, 1=j, 2=k
    let b = state >> 1;
    let s = state & 1;
    let (nb, flip) = match (op, b) {
        (0, 0) => (1, 0), // i*1 = +i
        (0, 1) => (0, 1), // i*i = -1
        (0, 2) => (3, 0), // i*j = +k
        (0, 3) => (2, 1), // i*k = -j
        (1, 0) => (2, 0), // j*1 = +j
        (1, 1) => (3, 1), // j*i = -k
        (1, 2) => (0, 1), // j*j = -1
        (1, 3) => (1, 0), // j*k = +i
        (_, 0) => (3, 0), // k*1 = +k
        (_, 1) => (2, 0), // k*i = +j
        (_, 2) => (1, 1), // k*j = -i
        (_, _) => (0, 1), // k*k = -1
    };
    (nb << 1) | (s ^ flip)
}

fn make_mask(valid: usize) -> [bool; NUM_CLASSES] {
    let mut m = [false; NUM_CLASSES];
    for c in 0..valid.min(NUM_CLASSES) {
        m[c] = true;
    }
    m
}

// ============================================================================
// CartPole-v1 (+ Boss Flipped-Polarity Cross-Wind Variant)
// ============================================================================

struct CartPoleEnv {
    x: f64,
    xd: f64,
    th: f64,
    thd: f64,
    steps: usize,
    rng: u64,
    flipped_polarity: bool,
    wind_amp: f64,
}

impl CartPoleEnv {
    fn new(seed: u64, flipped_polarity: bool, wind_amp: f64) -> Self {
        let mut e = Self {
            x: 0.0,
            xd: 0.0,
            th: 0.0,
            thd: 0.0,
            steps: 0,
            rng: splitmix64(seed),
            flipped_polarity,
            wind_amp,
        };
        e.reset();
        e
    }

    fn reset(&mut self) -> [f32; RAW_IN] {
        self.x = (rand_signed_f32(&mut self.rng) as f64) * 0.05;
        self.xd = (rand_signed_f32(&mut self.rng) as f64) * 0.05;
        self.th = (rand_signed_f32(&mut self.rng) as f64) * 0.05;
        self.thd = (rand_signed_f32(&mut self.rng) as f64) * 0.05;
        self.steps = 0;
        self.obs()
    }

    fn obs(&self) -> [f32; RAW_IN] {
        let mut out = [0.0_f32; RAW_IN];
        out[0] = (self.x / 2.4) as f32;
        out[1] = (self.xd / 3.0) as f32;
        out[2] = (self.th / 0.21) as f32;
        out[3] = (self.thd / 3.0) as f32;
        out
    }

    fn step(&mut self, action: usize) -> ([f32; RAW_IN], f32, bool) {
        let eff_right = if self.flipped_polarity { action == 0 } else { action == 1 };
        let base_force = if eff_right { 10.0 } else { -10.0 };
        let wind = if self.wind_amp > 0.0 {
            self.wind_amp * ((self.steps as f64) * 0.08).sin()
        } else {
            0.0
        };
        let force = base_force + wind;
        let g = 9.8;
        let mc = 1.0;
        let mp = 0.1;
        let tm = mc + mp;
        let l = 0.5;
        let mpl = mp * l;
        let cos_t = self.th.cos();
        let sin_t = self.th.sin();
        let temp = (force + mpl * self.thd * self.thd * sin_t) / tm;
        let th_acc = (g * sin_t - cos_t * temp) / (l * (4.0 / 3.0 - mp * cos_t * cos_t / tm));
        let x_acc = temp - mpl * th_acc * cos_t / tm;
        let dt = 0.02;
        self.x += dt * self.xd;
        self.xd += dt * x_acc;
        self.th += dt * self.thd;
        self.thd += dt * th_acc;
        self.steps += 1;
        let failed = self.x.abs() > 2.4 || self.th.abs() > 0.2095;
        let done = failed || self.steps >= 200;
        let reward = if failed { -1.0 } else { 0.1 };
        (self.obs(), reward, done)
    }
}

// ============================================================================
// Power-Law ARFI Kernel Builder (L=48, beta=0.35)
// ============================================================================

fn build_arfi_kernel() -> [f32; 48] {
    let mut k = [0.0_f32; 48];
    let mut l2 = 0.0_f32;
    for i in 0..48 {
        let w = ((i + 1) as f32).powf(-0.35);
        k[i] = w;
        l2 += w * w;
    }
    let inv = 1.0 / l2.sqrt();
    for w in &mut k {
        *w *= inv;
    }
    k
}

// ============================================================================
// Episode Data Generator for Supervised Stages (S01..S13)
// ============================================================================

struct SupEpisode {
    xs: Vec<[f32; RAW_IN]>,
    cls_targets: Vec<Option<usize>>,
    reg_targets: Vec<Option<f32>>,
}

fn gen_sup_episode(stage_idx: usize, seed: u64, ep: usize, arfi_k: &[f32; 48]) -> SupEpisode {
    let mut rng = splitmix64(
        seed ^ ((stage_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((ep as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
    );
    let mut xs = Vec::new();
    let mut cls_targets = Vec::new();
    let mut reg_targets = Vec::new();

    match stage_idx {
        // S01: Linear Sign
        0 => {
            for _ in 0..24 {
                let mut x = [0.0_f32; RAW_IN];
                for j in 0..4 {
                    x[j] = rand_signed_f32(&mut rng);
                }
                let s = x[0] - 0.7 * x[1] + 0.5 * x[2];
                xs.push(x);
                cls_targets.push(Some(if s > 0.0 { 1 } else { 0 }));
            }
        }
        // S02: Spatial XOR
        1 => {
            for _ in 0..24 {
                let mut x = [0.0_f32; RAW_IN];
                let mut a = rand_signed_f32(&mut rng);
                let mut b = rand_signed_f32(&mut rng);
                if a.abs() < 0.2 { a = if a >= 0.0 { 0.45 } else { -0.45 }; }
                if b.abs() < 0.2 { b = if b >= 0.0 { 0.45 } else { -0.45 }; }
                x[0] = a;
                x[1] = b;
                x[2] = rand_signed_f32(&mut rng) * 0.5;
                x[3] = rand_signed_f32(&mut rng) * 0.5;
                xs.push(x);
                cls_targets.push(Some(if a * b > 0.0 { 1 } else { 0 }));
            }
        }
        // S03: Temporal Delay-4
        2 => {
            let len = 28usize;
            let mut buf = [0.0_f32; 28];
            for t in 0..len {
                let mut x = [0.0_f32; RAW_IN];
                let mut v = rand_signed_f32(&mut rng);
                if v.abs() < 0.2 { v = if v >= 0.0 { 0.5 } else { -0.5 }; }
                buf[t] = v;
                x[0] = v;
                x[1] = rand_signed_f32(&mut rng);
                x[2] = rand_signed_f32(&mut rng) * 0.5;
                xs.push(x);
                cls_targets.push(if t >= 4 { Some(if buf[t - 4] > 0.0 { 1 } else { 0 }) } else { None });
            }
        }
        // S04: Temporal XOR-6 (composes S02 + S03!)
        3 => {
            let len = 28usize;
            let mut b1 = [0.0_f32; 28];
            for t in 0..len {
                let mut x = [0.0_f32; RAW_IN];
                let mut a = rand_signed_f32(&mut rng);
                let mut b = rand_signed_f32(&mut rng);
                if a.abs() < 0.2 { a = if a >= 0.0 { 0.5 } else { -0.5 }; }
                if b.abs() < 0.2 { b = if b >= 0.0 { 0.5 } else { -0.5 }; }
                b1[t] = b;
                x[0] = a;
                x[1] = b;
                x[2] = rand_signed_f32(&mut rng) * 0.4;
                xs.push(x);
                cls_targets.push(if t >= 6 { Some(if a * b1[t - 6] > 0.0 { 1 } else { 0 }) } else { None });
            }
        }
        // S05: Mod-3 Counter (causal running sum mod 3)
        4 => {
            let mut acc = 0usize;
            for t in 0..24 {
                let inc = if rand_unit_f32(&mut rng) < 0.55 { 1usize } else { 0usize };
                acc = (acc + inc) % 3;
                let mut x = [0.0_f32; RAW_IN];
                x[inc] = 1.0;
                xs.push(x);
                cls_targets.push(if t >= 6 { Some(acc) } else { None });
            }
        }
        // S06: Harmonic Waves (4 wave classes: sine, chirp, square-3rd, triangle)
        5 => {
            let cls = (ep + (rng as usize)) % 4;
            let phi0 = rand_unit_f32(&mut rng) * std::f32::consts::TAU;
            let w0 = 0.28 + 0.22 * rand_unit_f32(&mut rng);
            for t in 0..28 {
                let tf = t as f32;
                let ph = phi0 + w0 * tf;
                let s = match cls {
                    0 => ph.sin(),
                    1 => (phi0 + w0 * tf + 0.015 * tf * tf).sin(),
                    2 => 0.85 * ph.sin() + 0.35 * (3.0 * ph).sin() + 0.18 * (5.0 * ph).sin(),
                    _ => 0.90 * ph.sin() - 0.18 * (3.0 * ph).sin() + 0.08 * (5.0 * ph).sin(),
                };
                let mut x = [0.0_f32; RAW_IN];
                x[0] = s + 0.06 * rand_signed_f32(&mut rng);
                x[1] = (s * s - 0.5) * 1.4;
                x[2] = 0.5 * (ph * 0.5).cos();
                xs.push(x);
                cls_targets.push(if t >= 8 { Some(cls) } else { None });
            }
        }
        // S07: Cyclic Group C5 (order 5, generators 0, +1, -1)
        6 => {
            let mut g = 0usize;
            for t in 0..24 {
                let op = ((splitmix64(rng) >> 16) as usize) % 3;
                rng = splitmix64(rng);
                g = match op {
                    0 => g,
                    1 => (g + 1) % 5,
                    _ => (g + 4) % 5,
                };
                let mut x = [0.0_f32; RAW_IN];
                x[op] = 1.0;
                xs.push(x);
                cls_targets.push(if t >= 6 { Some(g) } else { None });
            }
        }
        // S08: Non-Abelian Dihedral Group D4 (order 8)
        7 => {
            let mut g = 0usize;
            for t in 0..20 {
                let op = ((splitmix64(rng) >> 16) as usize) % 3;
                rng = splitmix64(rng);
                g = d4_step(g, op);
                let mut x = [0.0_f32; RAW_IN];
                x[op] = 1.0;
                xs.push(x);
                cls_targets.push(if t >= 5 { Some(g) } else { None });
            }
        }
        // S09: Non-Abelian Quaternion Group Q8 (order 8)
        8 => {
            let mut g = 0usize;
            for t in 0..20 {
                let op = ((splitmix64(rng) >> 16) as usize) % 3;
                rng = splitmix64(rng);
                g = q8_step(g, op);
                let mut x = [0.0_f32; RAW_IN];
                x[op] = 1.0;
                xs.push(x);
                cls_targets.push(if t >= 5 { Some(g) } else { None });
            }
        }
        // S10: Dyck-2 Bracket Stack Depth (4 classes: 0, 1, 2, 3+)
        9 => {
            let mut stack: Vec<u8> = Vec::with_capacity(8);
            for t in 0..24 {
                let tok = if stack.is_empty() {
                    if rand_unit_f32(&mut rng) < 0.5 { 0usize } else { 2usize }
                } else if stack.len() >= 4 {
                    if *stack.last().unwrap() == 0 { 1usize } else { 3usize }
                } else if rand_unit_f32(&mut rng) < 0.52 {
                    if rand_unit_f32(&mut rng) < 0.5 { 0usize } else { 2usize }
                } else if *stack.last().unwrap() == 0 {
                    1usize
                } else {
                    3usize
                };
                match tok {
                    0 => stack.push(0),
                    2 => stack.push(1),
                    _ => { let _ = stack.pop(); }
                }
                let mut x = [0.0_f32; RAW_IN];
                x[tok] = 1.0;
                xs.push(x);
                cls_targets.push(if t >= 5 { Some(stack.len().min(3)) } else { None });
            }
        }
        // S11: AR(2) Oscillator Regression
        10 => {
            let mut y1 = 0.0_f32;
            let mut y2 = 0.0_f32;
            for t in 0..36 {
                let mut x = [0.0_f32; RAW_IN];
                for j in 0..4 {
                    x[j] = rand_signed_f32(&mut rng);
                }
                let y = 0.65 * y1 - 0.35 * y2 + 0.70 * x[0] - 0.45 * x[1];
                y2 = y1;
                y1 = y;
                xs.push(x);
                reg_targets.push(if t >= 6 { Some(y) } else { None });
            }
        }
        // S12: Power-Law ARFI Regression (t^{-0.35} over L=48)
        11 => {
            let len = 48usize;
            let mut x0 = [0.0_f32; 48];
            let mut x1 = [0.0_f32; 48];
            for t in 0..len {
                let mut x = [0.0_f32; RAW_IN];
                for j in 0..4 {
                    x[j] = rand_signed_f32(&mut rng);
                }
                x0[t] = x[0];
                x1[t] = x[1];
                let mut c0 = 0.0_f32;
                let mut c1 = 0.0_f32;
                for k in 0..=t {
                    c0 += arfi_k[k] * x0[t - k];
                    c1 += arfi_k[k] * x1[t - k];
                }
                let y = 0.85 * c0 - 0.65 * c1;
                xs.push(x);
                reg_targets.push(if t >= 12 { Some(y) } else { None });
            }
        }
        // S13: Compositional Drift Regression (composes S11 AR(2) + S12 ARFI + S02 nonlinear XOR!)
        _ => {
            let len = 48usize;
            let mut x0 = [0.0_f32; 48];
            let mut x1 = [0.0_f32; 48];
            let mut y1 = 0.0_f32;
            let mut y2 = 0.0_f32;
            for t in 0..len {
                let mut x = [0.0_f32; RAW_IN];
                for j in 0..4 {
                    x[j] = rand_signed_f32(&mut rng);
                }
                x0[t] = x[0];
                x1[t] = x[1];
                let y_ar2 = 0.65 * y1 - 0.35 * y2 + 0.70 * x[0] - 0.45 * x[1];
                y2 = y1;
                y1 = y_ar2;
                let mut c0 = 0.0_f32;
                let mut c1 = 0.0_f32;
                for k in 0..=t {
                    c0 += arfi_k[k] * x0[t - k];
                    c1 += arfi_k[k] * x1[t - k];
                }
                let y_arfi = 0.85 * c0 - 0.65 * c1;
                let prod = x[0] * x[1];
                let y_xor = prod / (1.0 + prod * prod).sqrt();
                let y = 0.65 * y_ar2 + 0.75 * y_arfi + 0.55 * y_xor;
                xs.push(x);
                reg_targets.push(if t >= 12 { Some(y) } else { None });
            }
        }
    }

    SupEpisode { xs, cls_targets, reg_targets }
}

// ============================================================================
// Stage Runner (Online Training — Zero Reset, Zero Oracle!)
// ============================================================================

#[derive(Clone, Copy, Default)]
struct StageMetrics {
    score: f64,        // Acc% for Cls/RlAcc, RMSE for Reg, Return for CartPole
    active_bank: usize,
    total_switches: usize,
    d_eff: f64,
    beta: f64,
    max_blend_alpha: f64,
    steps_taken: u64,
}

fn max_blend_alpha(core: &DynamicEngine, bank_idx: usize) -> f64 {
    let mut m = 0.0_f64;
    for &u in core.bank_blend_actor_u(bank_idx) {
        let a = (u / (1.0 + 0.25 * u * u).sqrt()).abs() as f64;
        if a > m { m = a; }
    }
    for &u in core.bank_blend_reg_u(bank_idx) {
        let a = (u / (1.0 + 0.25 * u * u).sqrt()).abs() as f64;
        if a > m { m = a; }
    }
    m
}

fn run_stage(
    core: &mut DynamicEngine,
    stage_idx: usize,
    seed: u64,
    arfi_k: &[f32; 48],
    inject_boss_seu: bool,
    any_nan: &mut bool,
) -> StageMetrics {
    let spec = STAGES[stage_idx];
    let tail_start = spec.episodes.saturating_sub(spec.eval_tail_eps);
    let mut tail_sum = 0.0_f64;
    let mut tail_cnt = 0usize;
    let mut steps_taken = 0u64;

    match spec.kind {
        StageKind::Cls { valid_classes } => {
            let mask = make_mask(valid_classes);
            for ep in 0..spec.episodes {
                let data = gen_sup_episode(stage_idx, seed, ep, arfi_k);
                core.start_episode();
                let mut ep_ok = 0usize;
                let mut ep_tot = 0usize;
                for (t, x) in data.xs.iter().enumerate() {
                    let tgt_opt = data.cls_targets[t];
                    let (pred, conf) = core.step_supervised_class_masked(
                        x,
                        tgt_opt.unwrap_or(0),
                        tgt_opt.is_some(),
                        Some(&mask),
                        true,
                        true,
                    );
                    steps_taken += 1;
                    if !conf.is_finite() { *any_nan = true; }
                    if let Some(y) = tgt_opt {
                        ep_tot += 1;
                        if pred == y { ep_ok += 1; }
                    }
                }
                let ep_acc = if ep_tot > 0 { ep_ok as f64 / ep_tot as f64 } else { 0.5 };
                let _ = core.end_episode_score(ep_acc as f32, true);
                if ep >= tail_start {
                    tail_sum += ep_acc * 100.0;
                    tail_cnt += 1;
                }
            }
        }
        StageKind::Reg => {
            for ep in 0..spec.episodes {
                let data = gen_sup_episode(stage_idx, seed, ep, arfi_k);
                core.start_episode();
                let mut se = 0.0_f64;
                let mut cnt = 0usize;
                for (t, x) in data.xs.iter().enumerate() {
                    let tgt_opt = data.reg_targets[t];
                    let pred = core.step_supervised_reg(
                        x,
                        tgt_opt.unwrap_or(0.0),
                        tgt_opt.is_some(),
                        true,
                        true,
                    );
                    steps_taken += 1;
                    if !pred.is_finite() { *any_nan = true; }
                    if let Some(y) = tgt_opt {
                        let d = (pred - y) as f64;
                        se += d * d;
                        cnt += 1;
                    }
                }
                let ep_rmse = (se / cnt.max(1) as f64).sqrt();
                let score_01 = (1.0 / (1.0 + ep_rmse)) as f32;
                let _ = core.end_episode_score(score_01, true);
                if ep >= tail_start {
                    tail_sum += ep_rmse;
                    tail_cnt += 1;
                }
            }
        }
        StageKind::RlAcc { valid_actions } => {
            let mask = make_mask(valid_actions);
            let mut rng = splitmix64(seed ^ 0x514_0001_55AA);
            let delay = 8usize;
            for ep in 0..spec.episodes {
                core.start_episode();
                let mut hist = [0usize; 24];
                let mut ep_ok = 0usize;
                let mut ep_tot = 0usize;
                for t in 0..24 {
                    let sym = ((splitmix64(rng) >> 16) as usize) % valid_actions;
                    rng = splitmix64(rng);
                    hist[t] = sym;
                    let mut x = [0.0_f32; RAW_IN];
                    x[sym] = 1.0;
                    let (act, prob) = core.decide_rl_masked(&x, Some(&mask), true, false, true);
                    steps_taken += 1;
                    if !prob.is_finite() { *any_nan = true; }
                    let rew = if t >= delay {
                        ep_tot += 1;
                        if act == hist[t - delay] {
                            ep_ok += 1;
                            1.0_f32
                        } else {
                            -1.0_f32
                        }
                    } else {
                        0.0_f32
                    };
                    core.observe_rl_reward(rew, &x, t == 23, true);
                }
                let ep_acc = if ep_tot > 0 { ep_ok as f64 / ep_tot as f64 } else { 0.25 };
                let _ = core.end_episode_score(ep_acc as f32, true);
                if ep >= tail_start {
                    tail_sum += ep_acc * 100.0;
                    tail_cnt += 1;
                }
            }
        }
        StageKind::RlCartPole => {
            let is_boss = stage_idx == 15;
            let mask = make_mask(2);
            let mut env = CartPoleEnv::new(
                seed ^ if is_boss { 0xB055_F119 } else { 0xCA27_901E },
                is_boss,
                if is_boss { 2.5 } else { 0.0 },
            );
            for ep in 0..spec.episodes {
                let mut obs = env.reset();
                core.start_episode();
                let mut ep_steps = 0usize;
                loop {
                    // C4/C5 fix: inject live mid-episode Bit-30 State+Weights SEU hits on the
                    // ACTUAL active bank during S16 Boss episodes (instead of a single pre-episode hit).
                    if inject_boss_seu && is_boss && (ep % 20 == 5) && ep_steps == 10 {
                        let bi = core.regime.active_bank;
                        core.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: bi, slot_idx: 0 });
                    }
                    let (act, prob) = core.decide_rl_masked(&obs, Some(&mask), true, false, true);
                    steps_taken += 1;
                    if !prob.is_finite() { *any_nan = true; }
                    let (next_obs, rew, done) = env.step(act);
                    core.observe_rl_reward(rew, &next_obs, done, true);
                    obs = next_obs;
                    ep_steps += 1;
                    if done {
                        break;
                    }
                }
                let _ = core.end_episode_score((ep_steps as f32 / 200.0).clamp(0.0, 1.0), true);
                if ep >= tail_start {
                    tail_sum += ep_steps as f64;
                    tail_cnt += 1;
                }
            }
        }
    }

    let snap = core.xray_snapshot();
    StageMetrics {
        score: tail_sum / tail_cnt.max(1) as f64,
        active_bank: snap.active_bank,
        total_switches: snap.bank_switches,
        d_eff: core.fractional_band_mean_d_eff() as f64,
        beta: core.powerlaw_mean_beta() as f64,
        max_blend_alpha: max_blend_alpha(core, snap.active_bank),
        steps_taken,
    }
}

// ============================================================================
// Pure Read-Only (`&self RolloutState`) Post-Mortem Retention Audit
// ============================================================================

fn eval_stage_readonly_bank(
    core: &DynamicEngine,
    bank_idx: usize,
    stage_idx: usize,
    seed: u64,
    arfi_k: &[f32; 48],
) -> f64 {
    eval_stage_readonly_bank_n(core, bank_idx, stage_idx, seed ^ 0xDEAD_BEEF_1234, 24, arfi_k)
}

fn eval_stage_readonly_bank_n(
    core: &DynamicEngine,
    bank_idx: usize,
    stage_idx: usize,
    eval_seed: u64,
    eval_eps: usize,
    arfi_k: &[f32; 48],
) -> f64 {
    let spec = STAGES[stage_idx];
    let mut ro = DynamicRolloutState::new(core.cfg);

    match spec.kind {
        StageKind::Cls { valid_classes } => {
            let mask = make_mask(valid_classes);
            let mut ok = 0usize;
            let mut tot = 0usize;
            for ep in 0..eval_eps {
                let data = gen_sup_episode(stage_idx, eval_seed, ep, arfi_k);
                core.begin_fresh_rollout(&mut ro);
                for (t, x) in data.xs.iter().enumerate() {
                    let fg = core.step_rollout_bank(bank_idx, &mut ro, x);
                    if let Some(y) = data.cls_targets[t] {
                        let pred = core.readout_class_from_features(bank_idx, fg, Some(&mask));
                        tot += 1;
                        if pred == y { ok += 1; }
                    }
                }
            }
            if tot > 0 { 100.0 * ok as f64 / tot as f64 } else { 0.0 }
        }
        StageKind::Reg => {
            let mut se = 0.0_f64;
            let mut cnt = 0usize;
            let mut out = [0.0_f32; 1];
            for ep in 0..eval_eps {
                let data = gen_sup_episode(stage_idx, eval_seed, ep, arfi_k);
                core.begin_fresh_rollout(&mut ro);
                for (t, x) in data.xs.iter().enumerate() {
                    let fg = core.step_rollout_bank(bank_idx, &mut ro, x);
                    if let Some(y) = data.reg_targets[t] {
                        core.readout_reg_from_features(bank_idx, fg, &mut out);
                        let d = (out[0] - y) as f64;
                        se += d * d;
                        cnt += 1;
                    }
                }
            }
            (se / cnt.max(1) as f64).sqrt()
        }
        StageKind::RlAcc { valid_actions } => {
            let mask = make_mask(valid_actions);
            let mut rng = splitmix64(eval_seed ^ 0x514_9999);
            let mut ok = 0usize;
            let mut tot = 0usize;
            for _ in 0..eval_eps {
                core.begin_fresh_rollout(&mut ro);
                let mut hist = [0usize; 24];
                for t in 0..24 {
                    let sym = ((splitmix64(rng) >> 16) as usize) % valid_actions;
                    rng = splitmix64(rng);
                    hist[t] = sym;
                    let mut x = [0.0_f32; RAW_IN];
                    x[sym] = 1.0;
                    let fg = core.step_rollout_bank(bank_idx, &mut ro, &x);
                    if t >= 8 {
                        let act = core.readout_class_from_features(bank_idx, fg, Some(&mask));
                        tot += 1;
                        if act == hist[t - 8] { ok += 1; }
                    }
                }
            }
            if tot > 0 { 100.0 * ok as f64 / tot as f64 } else { 0.0 }
        }
        StageKind::RlCartPole => {
            let is_boss = stage_idx == 15;
            let mask = make_mask(2);
            let mut env = CartPoleEnv::new(
                eval_seed ^ if is_boss { 0xB055_7777 } else { 0xCA27_7777 },
                is_boss,
                if is_boss { 2.5 } else { 0.0 },
            );
            let mut ret_sum = 0.0_f64;
            for _ in 0..eval_eps {
                let mut obs = env.reset();
                core.begin_fresh_rollout(&mut ro);
                let mut steps = 0usize;
                loop {
                    let fg = core.step_rollout_bank(bank_idx, &mut ro, &obs);
                    let act = core.readout_class_from_features(bank_idx, fg, Some(&mask));
                    let (nobs, _, done) = env.step(act);
                    obs = nobs;
                    steps += 1;
                    if done { break; }
                }
                ret_sum += steps as f64;
            }
            ret_sum / eval_eps as f64
        }
    }
}

/// Disjoint zero-oracle Auto-Route retention: selects the best frozen populated bank using ONLY
/// a disjoint 3-episode probe prefix (`probe_seed != eval_seed`, ZERO test-set labels peeked!),
/// then evaluates that single chosen bank frozen (`train=false`) on 24 unseen test episodes.
fn eval_autoroute_retention(
    core: &DynamicEngine,
    stage_idx: usize,
    seed: u64,
    arfi_k: &[f32; 48],
) -> f64 {
    let spec = STAGES[stage_idx];
    let probe_seed = seed ^ 0x50BE_CAFE_4321; // Strictly disjoint from eval_seed = seed ^ 0xDEAD_BEEF_1234
    let nb = core.cfg.regime.sanitized_banks();
    let lower_is_better = matches!(spec.kind, StageKind::Reg);
    let mut best_b = core.regime.active_bank;
    let mut best_sc = if lower_is_better { f64::INFINITY } else { f64::NEG_INFINITY };
    let mut found = false;
    for bi in 0..nb {
        if core.bank_train_steps(bi) == 0 && bi != 0 {
            continue;
        }
        let sc = eval_stage_readonly_bank_n(core, bi, stage_idx, probe_seed, 3, arfi_k);
        if !found || (lower_is_better && sc < best_sc) || (!lower_is_better && sc > best_sc) {
            best_sc = sc;
            best_b = bi;
            found = true;
        }
    }
    eval_stage_readonly_bank(core, best_b, stage_idx, seed, arfi_k)
}

/// Oracle-Bank Upper Bound (Diagnostic Only — peeks at test-set metric across all populated banks).
fn eval_oracle_bank_upper_bound(
    core: &DynamicEngine,
    stage_idx: usize,
    seed: u64,
    arfi_k: &[f32; 48],
) -> f64 {
    let nb = core.cfg.regime.sanitized_banks();
    let lower_is_better = matches!(STAGES[stage_idx].kind, StageKind::Reg);
    let mut best = if lower_is_better { f64::INFINITY } else { f64::NEG_INFINITY };
    let mut found = false;
    for bi in 0..nb {
        if core.bank_train_steps(bi) == 0 && bi != 0 {
            continue;
        }
        let sc = eval_stage_readonly_bank(core, bi, stage_idx, seed, arfi_k);
        if !found || (lower_is_better && sc < best) || (!lower_is_better && sc > best) {
            best = sc;
            found = true;
        }
    }
    best
}

// ============================================================================
// Full Seed Run & Summary Aggregator
// ============================================================================

struct RunOutput {
    stage_metrics: [StageMetrics; NUM_STAGES],
    autoroute_retention: [f64; NUM_STAGES],
    oracle_ub_retention: [f64; NUM_STAGES],
    ram_kb: f64,
    us_per_step: f64,
    total_steps: u64,
    seu_scrubbed: u64,
    any_nan: bool,
    populated_banks: usize,
}

fn run_lifelong_chain(cfg_fn: fn(u64) -> EngineConfig, seed: u64, arfi_k: &[f32; 48]) -> RunOutput {
    let mut core = DynamicEngine::new(cfg_fn(seed));
    let mut stage_metrics = [StageMetrics::default(); NUM_STAGES];
    let mut any_nan = false;
    let mut total_steps = 0u64;

    let t0 = Instant::now();
    for s in 0..NUM_STAGES {
        let m = run_stage(&mut core, s, seed, arfi_k, true, &mut any_nan);
        total_steps += m.steps_taken;
        stage_metrics[s] = m;
    }
    let dt_us = t0.elapsed().as_secs_f64() * 1e6;

    let mut autoroute_retention = [0.0_f64; NUM_STAGES];
    let mut oracle_ub_retention = [0.0_f64; NUM_STAGES];
    for s in 0..NUM_STAGES {
        autoroute_retention[s] = eval_autoroute_retention(&core, s, seed, arfi_k);
        oracle_ub_retention[s] = eval_oracle_bank_upper_bound(&core, s, seed, arfi_k);
    }

    let snap = core.xray_snapshot();
    let nb = core.cfg.regime.sanitized_banks();
    let populated_banks = (0..nb).filter(|&b| core.bank_train_steps(b) > 0).count();

    RunOutput {
        stage_metrics,
        autoroute_retention,
        oracle_ub_retention,
        ram_kb: snap.memory_bytes as f64 / 1024.0,
        us_per_step: dt_us / total_steps.max(1) as f64,
        total_steps,
        seu_scrubbed: core.total_seu_faults(),
        any_nan,
        populated_banks,
    }
}

fn run_fresh_scratch_all(seed: u64, arfi_k: &[f32; 48]) -> [StageMetrics; NUM_STAGES] {
    let mut out = [StageMetrics::default(); NUM_STAGES];
    let mut any_nan = false;
    for s in 0..NUM_STAGES {
        let mut core = DynamicEngine::new(make_all_on_cfg(seed, true));
        out[s] = run_stage(&mut core, s, seed, arfi_k, true, &mut any_nan);
    }
    out
}

fn mean(vals: &[f64]) -> f64 {
    vals.iter().sum::<f64>() / vals.len().max(1) as f64
}

fn main() {
    let t_global = Instant::now();
    let seeds = [101u64, 202, 303, 404, 505];
    let arfi_k = build_arfi_kernel();

    println!("===========================================================================================================================");
    println!("  MicroContinualCore v0.6.0 — 16-STAGE LIFELONG CONTINUAL CURRICULUM (Simple -> Hard -> Boss, ZERO Reset, 0% Oracle)");
    println!("  5 seeds x 16 stages (~110k steps/chain) | ALL-ON vs OneConfig v0.5.1 vs Single-Bank vs Fresh-Scratch");
    println!("===========================================================================================================================");

    let (all_on_runs, indep_runs, cort_runs, one_cfg_runs, single_runs, scratch_runs) = thread::scope(|scope| {
        let h_all: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_lifelong_chain(|s| make_all_on_cfg(s, true), sd, &arfi_k))
        }).collect();
        let h_ind: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_lifelong_chain(make_all_on_indep_cfg, sd, &arfi_k))
        }).collect();
        let h_cort: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_lifelong_chain(make_cortical_columns_lifelong, sd, &arfi_k))
        }).collect();
        let h_one: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_lifelong_chain(make_one_config_lifelong, sd, &arfi_k))
        }).collect();
        let h_sng: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_lifelong_chain(|s| make_all_on_cfg(s, false), sd, &arfi_k))
        }).collect();
        let h_scr: Vec<_> = seeds.iter().map(|&sd| {
            scope.spawn(move || run_fresh_scratch_all(sd, &arfi_k))
        }).collect();

        (
            h_all.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            h_ind.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            h_cort.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            h_one.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            h_sng.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            h_scr.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
        )
    });

    println!("\n--- PART 1: Online Continual Learning Progression (16 Stages, ZERO Memory Reset, Mean of 5 Seeds) ---");
    println!(
        "{:<4} {:<24} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>6} | {:>4} | {:>5} | {:>5} | {:>5}",
        "ID", "Stage (Metric)", "ALL-ON LL", "IndepBB LL", "OneCfg LL", "1-Bank LL", "Scratch", "FwdΔ", "Bk", "d_eff", "beta", "Blend"
    );
    println!("{}", "-".repeat(142));

    let mut fwd_wins = 0usize;
    let mut all_vs_one_wins = 0usize;
    let mut all_vs_sng_wins = 0usize;

    for s in 0..NUM_STAGES {
        let a_vals: Vec<f64> = all_on_runs.iter().map(|r| r.stage_metrics[s].score).collect();
        let i_vals: Vec<f64> = indep_runs.iter().map(|r| r.stage_metrics[s].score).collect();
        let o_vals: Vec<f64> = one_cfg_runs.iter().map(|r| r.stage_metrics[s].score).collect();
        let g_vals: Vec<f64> = single_runs.iter().map(|r| r.stage_metrics[s].score).collect();
        let f_vals: Vec<f64> = scratch_runs.iter().map(|r| r[s].score).collect();

        let ma = mean(&a_vals);
        let mi = mean(&i_vals);
        let mo = mean(&o_vals);
        let mg = mean(&g_vals);
        let mf = mean(&f_vals);

        let bk = mean(&all_on_runs.iter().map(|r| r.stage_metrics[s].active_bank as f64).collect::<Vec<_>>());
        let deff = mean(&all_on_runs.iter().map(|r| r.stage_metrics[s].d_eff).collect::<Vec<_>>());
        let beta = mean(&all_on_runs.iter().map(|r| r.stage_metrics[s].beta).collect::<Vec<_>>());
        let blnd = mean(&all_on_runs.iter().map(|r| r.stage_metrics[s].max_blend_alpha).collect::<Vec<_>>());

        let is_reg = matches!(STAGES[s].kind, StageKind::Reg);
        let fwd_delta = if is_reg { mf - ma } else { ma - mf }; // positive = Lifelong beats Fresh Scratch!
        if fwd_delta > 0.0 { fwd_wins += 1; }
        if (is_reg && ma < mo) || (!is_reg && ma > mo) { all_vs_one_wins += 1; }
        if (is_reg && ma < mg) || (!is_reg && ma > mg) { all_vs_sng_wins += 1; }

        if is_reg {
            println!(
                "{:<4} {:<24} | {:>10.4} | {:>10.4} | {:>10.4} | {:>10.4} | {:>10.4} | {:>+6.3} | {:>4.1} | {:>5.2} | {:>5.2} | {:>5.2}",
                STAGES[s].id, STAGES[s].name, ma, mi, mo, mg, mf, fwd_delta, bk, deff, beta, blnd
            );
        } else if matches!(STAGES[s].kind, StageKind::RlCartPole) {
            println!(
                "{:<4} {:<24} | {:>10.1} | {:>10.1} | {:>10.1} | {:>10.1} | {:>10.1} | {:>+6.1} | {:>4.1} | {:>5.2} | {:>5.2} | {:>5.2}",
                STAGES[s].id, STAGES[s].name, ma, mi, mo, mg, mf, fwd_delta, bk, deff, beta, blnd
            );
        } else {
            println!(
                "{:<4} {:<24} | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>+6.2} | {:>4.1} | {:>5.2} | {:>5.2} | {:>5.2}",
                STAGES[s].id, STAGES[s].name, ma, mi, mo, mg, mf, fwd_delta, bk, deff, beta, blnd
            );
        }
    }

    println!("\n--- PART 2a: Post-Mortem ZERO-ORACLE Auto-Route Retention AFTER S16 (Disjoint 3-ep Probe -> Frozen 24-ep Test, 5 Seeds) ---");
    println!(
        "{:<4} {:<24} | {:>11} | {:>11} | {:>11} | {:>11} | {:>11} | {:>16}",
        "ID", "Stage", "ALL-ON Peak", "Shared Auto", "Indep Auto", "OneCfg Auto", "1-Bank Auto", "ORACLE-Shared UB*"
    );
    println!("{}", "-".repeat(115));

    let mut cls_peak_sum = 0.0_f64;
    let mut cls_ret_all = 0.0_f64;
    let mut cls_ret_ind = 0.0_f64;
    let mut cls_ret_cort = 0.0_f64;
    let mut cls_ret_one = 0.0_f64;
    let mut cls_ret_sng = 0.0_f64;
    let mut cls_ub_all = 0.0_f64;
    let mut cls_ub_ind = 0.0_f64;
    let mut cls_ub_one = 0.0_f64;
    let mut cls_n = 0usize;

    let mut reg_ret_all = 0.0_f64;
    let mut reg_ret_ind = 0.0_f64;
    let mut reg_ret_cort = 0.0_f64;
    let mut reg_ret_one = 0.0_f64;
    let mut reg_ret_sng = 0.0_f64;
    let mut reg_ub_all = 0.0_f64;
    let mut reg_ub_ind = 0.0_f64;
    let mut reg_ub_one = 0.0_f64;
    let mut reg_n = 0usize;

    for s in 0..NUM_STAGES {
        let pk = mean(&all_on_runs.iter().map(|r| r.stage_metrics[s].score).collect::<Vec<_>>());
        let ra = mean(&all_on_runs.iter().map(|r| r.autoroute_retention[s]).collect::<Vec<_>>());
        let ri = mean(&indep_runs.iter().map(|r| r.autoroute_retention[s]).collect::<Vec<_>>());
        let rc = mean(&cort_runs.iter().map(|r| r.autoroute_retention[s]).collect::<Vec<_>>());
        let ro = mean(&one_cfg_runs.iter().map(|r| r.autoroute_retention[s]).collect::<Vec<_>>());
        let rg = mean(&single_runs.iter().map(|r| r.autoroute_retention[s]).collect::<Vec<_>>());
        let ua = mean(&all_on_runs.iter().map(|r| r.oracle_ub_retention[s]).collect::<Vec<_>>());
        let ui = mean(&indep_runs.iter().map(|r| r.oracle_ub_retention[s]).collect::<Vec<_>>());
        let uo = mean(&one_cfg_runs.iter().map(|r| r.oracle_ub_retention[s]).collect::<Vec<_>>());

        let is_reg = matches!(STAGES[s].kind, StageKind::Reg);
        if is_reg {
            reg_ret_all += ra; reg_ret_ind += ri; reg_ret_cort += rc; reg_ret_one += ro; reg_ret_sng += rg;
            reg_ub_all += ua; reg_ub_ind += ui; reg_ub_one += uo;
            reg_n += 1;
            println!("{:<4} {:<24} | {:>11.4} | {:>11.4} | {:>11.4} | {:>11.4} | {:>11.4} | {:>12.4}", STAGES[s].id, STAGES[s].name, pk, ra, ri, ro, rg, ua);
        } else if matches!(STAGES[s].kind, StageKind::RlCartPole) {
            println!("{:<4} {:<24} | {:>11.1} | {:>11.1} | {:>11.1} | {:>11.1} | {:>11.1} | {:>12.1}", STAGES[s].id, STAGES[s].name, pk, ra, ri, ro, rg, ua);
        } else {
            cls_peak_sum += pk; cls_ret_all += ra; cls_ret_ind += ri; cls_ret_cort += rc; cls_ret_one += ro; cls_ret_sng += rg;
            cls_ub_all += ua; cls_ub_ind += ui; cls_ub_one += uo;
            cls_n += 1;
            println!("{:<4} {:<24} | {:>10.2}% | {:>10.2}% | {:>10.2}% | {:>10.2}% | {:>10.2}% | {:>11.2}%", STAGES[s].id, STAGES[s].name, pk, ra, ri, ro, rg, ua);
        }
    }
    println!("  (*Shared UB = Oracle-Bank Upper Bound diagnostic over test set; Auto columns use 0% test-set leakage!)");

    println!("\n--- PART 3: Lifelong System Telemetry & Hardware Budget (5 Seeds) ---");
    for (label, runs) in [
        ("v0.6.0 ALL-ON SharedBB (20B)", &all_on_runs),
        ("v0.6.0 ALL-ON IndepBB  (20B)", &indep_runs),
        ("v0.6.0 CorticalCols    (20B)", &cort_runs),
        ("v0.6.0 OneConfig LL    (20B)", &one_cfg_runs),
        ("v0.6.0 ALL-ON 1-Bank    (1B)", &single_runs),
    ] {
        let ram = mean(&runs.iter().map(|r| r.ram_kb).collect::<Vec<_>>());
        let us = mean(&runs.iter().map(|r| r.us_per_step).collect::<Vec<_>>());
        let sw = mean(&runs.iter().map(|r| r.stage_metrics[NUM_STAGES - 1].total_switches as f64).collect::<Vec<_>>());
        let pop = mean(&runs.iter().map(|r| r.populated_banks as f64).collect::<Vec<_>>());
        let steps = mean(&runs.iter().map(|r| r.total_steps as f64).collect::<Vec<_>>());
        let seu = mean(&runs.iter().map(|r| r.seu_scrubbed as f64).collect::<Vec<_>>());
        let any_nan = runs.iter().any(|r| r.any_nan);
        println!(
            "  {:<28} | RAM={:6.1}KB | {:6.2}us/step | Steps={:8.0} | PopBanks={:4.1} | PH_Sw={:5.1} | SEU_Fix={:4.1} | any_nan={}",
            label, ram, us, steps, pop, sw, seu, any_nan
        );
    }

    println!("\n--- SUMMARY SCORECARD ---");
    println!(
        "  Online Wins: ALL-ON LL vs OneConfig LL = {}/16 | vs 1-Bank LL = {}/16 | Positive Forward Transfer vs Scratch = {}/16",
        all_vs_one_wins, all_vs_sng_wins, fwd_wins
    );
    println!(
        "  Zero-Oracle Auto-Route Cls+RL Retention (11 stages): Peak={:.2}% -> SharedBB={:.2}% | IndepBB={:.2}% | CortCols={:.2}% | OneCfg={:.2}% | 1-Bank={:.2}%",
        cls_peak_sum / cls_n as f64,
        cls_ret_all / cls_n as f64,
        cls_ret_ind / cls_n as f64,
        cls_ret_cort / cls_n as f64,
        cls_ret_one / cls_n as f64,
        cls_ret_sng / cls_n as f64,
    );
    println!(
        "  Oracle-Bank UB (Diag) Cls+RL Retention (11 stages):                 SharedBB={:.2}% | IndepBB={:.2}% | OneCfg={:.2}%",
        cls_ub_all / cls_n as f64,
        cls_ub_ind / cls_n as f64,
        cls_ub_one / cls_n as f64,
    );
    println!(
        "  Zero-Oracle Auto-Route Reg RMSE Ret (3 stages):      SharedBB={:.4} | IndepBB={:.4} | CortCols={:.4} | OneCfg={:.4} | 1-Bank={:.4} (Oracle UB: {:.4}/{:.4}/{:.4})",
        reg_ret_all / reg_n as f64,
        reg_ret_ind / reg_n as f64,
        reg_ret_cort / reg_n as f64,
        reg_ret_one / reg_n as f64,
        reg_ret_sng / reg_n as f64,
        reg_ub_all / reg_n as f64,
        reg_ub_ind / reg_n as f64,
        reg_ub_one / reg_n as f64,
    );
    println!("  Completed 16-stage lifelong benchmark in {:.2}s.", t_global.elapsed().as_secs_f64());
}
