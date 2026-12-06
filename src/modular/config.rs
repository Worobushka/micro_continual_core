// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Modular configuration, named profiles, and exact `const fn` flat-arena layout calculators
//! for `MicroContinualCore v0.6.0` (M1).
//!
//! All previously hardcoded ceilings (`UNIFIED_MAX_RAW_IN = 24`, `num_actions <= 32`,
//! fixed `16x2D + 8x3D` slots) are removed and parameterized here.

pub const MODULAR_NUM_BANDS: usize = 5; // [skip, B0+PT, B1+FP, B2+BF, NL(J-XOR+Cross3D+2ndMoment)]
pub const MODULAR_FINSLER_MU0: f32 = 0.25;
/// Number of geometric time scales `tau_m = 4^m` (`1, 4, 16, 64, 256, 1024, 4096`) in M3-B Power-Law Tail band.
pub const MODULAR_PT_SCALES: usize = 7;

/// Readout head kind (used both for static generic dispatch and flat 1-`match` enum facade).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKind {
    /// Classification / discrete policy head (arbitrary `num_classes`, rational `p=4` softmax, action masking).
    Classifier,
    /// Vector regression (`R^K`, `K >= 1`) and multi-label binary classification with `CustomLoss` support.
    MultiReg,
    /// Hyperspherical prototype metric head on `S^{D-1}` (unified bridge to non-abelian groups + Q1.14 export).
    ProtoMetric,
    /// Combined Classifier/Actor + Multi-Output Critic/Regressor (canonical `One-Config` universal head).
    DualActorCritic,
    /// Continuous-action Cauchy + OU actor (`a in [-1, 1]^A` via rational saturation `z / sqrt(1 + z^2)`) + value critic.
    ContinuousActorCritic,
}

impl HeadKind {
    #[inline]
    pub const fn has_classifier(self) -> bool {
        matches!(self, Self::Classifier | Self::DualActorCritic)
    }

    #[inline]
    pub const fn has_continuous_actor(self) -> bool {
        matches!(self, Self::ContinuousActorCritic)
    }

    #[inline]
    pub const fn has_actor_linear(self) -> bool {
        matches!(self, Self::Classifier | Self::DualActorCritic | Self::ContinuousActorCritic)
    }

    #[inline]
    pub const fn has_proto(self) -> bool {
        matches!(self, Self::ProtoMetric)
    }

    #[inline]
    pub const fn has_logits(self) -> bool {
        matches!(
            self,
            Self::Classifier | Self::ProtoMetric | Self::DualActorCritic | Self::ContinuousActorCritic
        )
    }

    #[inline]
    pub const fn has_reg(self) -> bool {
        matches!(self, Self::MultiReg | Self::DualActorCritic | Self::ContinuousActorCritic)
    }
}

/// Named architectural profile tag (does NOT replace honest `One-Config` in cross-domain benchmarks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineProfile {
    /// Canonical `v0.5.1 / v0.6.0` universal `One-Config` (mandatory cross-domain reference).
    OneConfig,
    /// Historical `v0.5.0` `One-Config` (all `v0.5.1` additions disabled) for exact ablation.
    OneConfigV050,
    /// Reversible delay/memory profile (`P1 J-XOR` ON, `P3` OFF, high-Q rotors for `RepeatPrev`/`Dyck-2`).
    ReversibleMemory,
    /// Directional / causal arithmetic profile (`P1 J-XOR` + `P3 Finsler-Randers diode` + `P4 Lyap/LK`).
    CausalArithmetic,
    /// Multi-regime / episodic profile (Band0 + `P2` bank rotor adapter + reserved `KerrEpisodicOverlay` hook).
    EpisodicKerr,
    /// Multi-output vector regression / multi-label profile (`MultiRegHead`, RL traces off).
    MultiRegression,
    /// High-dimensional streaming profile with deterministic `O(d_in)` Count-Sketch projection.
    HighDimSketch,
    /// Track 2 Unitary Limit (`min_alpha_sq = 0`, `lambda = 1.0`, exact 3-step Newton `inv_sqrt`).
    UnitaryLimit,
    /// Compact "Cortical Columns" lifelong profile (`IndepBB` + `Cross-Bank Blending`, no heavy `ALL-ON` bands).
    CorticalColumns,
    /// Continuous-action RL control (`ContinuousActorCritic`: rational Cauchy policy + conditional OU noise).
    ContinuousControl,
}

/// Input conditioning and optional deterministic `Count-Sketch` projection configuration.
#[derive(Clone, Copy, Debug)]
pub struct InputConfig {
    /// Arbitrary raw input dimensionality (`1..4096+`, no ceiling!).
    pub raw_in_dim: usize,
    /// Optional target projection dimension for `Count-Sketch` (`0` disables projection).
    pub proj_dim: usize,
    /// Enables `O(d_in)` deterministic 2-hash `Count-Sketch` when `proj_dim > 0 && raw_in_dim > proj_dim`.
    pub use_count_sketch: bool,
    /// Optional 2D grid side `S >= 2` for $D_4$-equivariant `SpatialD4` projection (`0` = disabled = `0 B` overhead).
    pub spatial_side: usize,
    /// Appends rational-compressed causal velocity channel `dx_t` (`eff_in = 2 * cond_dim`).
    pub use_delta_channel: bool,
    /// Velocity amplification before rational compression `dx / sqrt(1 + dx^2)`.
    pub delta_scale: f32,
    /// Smooth sub-unit Welford variance floor (`var + 0.0035` transition after `count >= 32`).
    pub enable_smooth_var_norm: bool,
    /// Updates causal Welford mean/variance statistics during training steps.
    pub learn_norm: bool,
}

impl InputConfig {
    #[inline]
    pub const fn sanitized_raw_in(&self) -> usize {
        if self.raw_in_dim == 0 { 1 } else { self.raw_in_dim }
    }

    #[inline]
    pub const fn spatial_active(&self) -> bool {
        self.spatial_side >= 2 && self.sanitized_raw_in() >= self.spatial_side * self.spatial_side
    }

    #[inline]
    pub const fn sketch_active(&self) -> bool {
        !self.spatial_active() && self.use_count_sketch && self.proj_dim > 0 && self.sanitized_raw_in() > self.proj_dim
    }

    /// Dimensionality after optional SpatialD4 or Count-Sketch (before delta channel).
    #[inline]
    pub const fn cond_dim(&self) -> usize {
        if self.spatial_active() {
            16
        } else if self.sketch_active() {
            self.proj_dim
        } else {
            self.sanitized_raw_in()
        }
    }

    /// Effective feature dimensionality fed into the backbone (`cond_dim` or `2 * cond_dim`).
    #[inline]
    pub const fn eff_in_dim(&self) -> usize {
        let c = self.cond_dim();
        if self.use_delta_channel {
            c * 2
        } else {
            c
        }
    }
}

/// Parameterized SoA `CayleyBackbone` configuration (all slot counts configurable, no `pub const` ceilings).
#[derive(Clone, Copy, Debug)]
pub struct BackboneConfig {
    pub use_band0: bool,
    pub n_b0: usize,
    pub n_b1_2d: usize,
    pub n_b2_3d: usize,
    pub n_nl_pairs: usize,
    pub shared_backbone: bool,
    // Strictly decoupled algebraic mechanism flags:
    pub enable_selectivity: bool,
    pub enable_local_feedback: bool,
    pub enable_j_xor: bool,              // P1: Cross-scale symplectic J-XOR + Cross3D + 2ndMoment
    pub enable_bank_rotor_adapter: bool, // P2: Geodesic per-bank SO(2)/SO(3) rotor adapter
    pub enable_finsler_diode: bool,      // P3: Finsler-Randers directional contrast diode
    pub enable_kerr_overlay: bool,       // Reserved M4 hook (0 bytes RAM when false)
    // M2-B optional continuous fractional-dimension 4D band (strictly OFF by default; 0 bytes when false):
    pub enable_fractional_od_band: bool,
    pub n_frac_od_slots: usize,
    pub freeze_frac_gates: bool,
    pub init_frac_u: [f32; 2],
    // M2.1-A optional 2-pass stateless orthogonal cross-rotor readout refinement K=2 (feedforward orthogonal FiLM; 0 bytes when false):
    pub enable_thought_loop: bool,
    pub thought_loop_rank: usize,
    // M3-A optional Fractional Cayley Powers R^{1/3}, R^{2/3}, R^1 (strictly OFF by default; 0 bytes when false):
    pub enable_frac_cayley_powers: bool,
    pub n_frac_power_triads: usize,
    /// Ablation control: if true, all 3 sub-rotors of a triad share p=1 instead of p=(1,2,3).
    pub frac_power_same_power_ctrl: bool,
    // M3-B optional Rational Diffusive Power-Law Memory Tails t^{-beta} (strictly OFF by default; 0 bytes when false):
    pub enable_powerlaw_tail: bool,
    pub n_powerlaw_channels: usize,
    /// Ablation control: if true, freezes beta_c at init values instead of learning them via RTRL.
    pub freeze_powerlaw_beta: bool,
    // Dynamics & precision:
    pub min_alpha_sq: f32,
    pub unitary_limit: bool,
    pub exact_inv_sqrt: bool,
    pub rtrl_lr: f32,
    pub weight_decay: f32,
}

impl BackboneConfig {
    #[inline]
    pub const fn active_b0_slots(&self) -> usize {
        if self.use_band0 { self.n_b0 } else { 0 }
    }

    #[inline]
    pub const fn b0_dim(&self) -> usize {
        self.active_b0_slots() * 3
    }

    #[inline]
    pub const fn b1_dim(&self) -> usize {
        self.n_b1_2d * 2
    }

    #[inline]
    pub const fn b2_dim(&self) -> usize {
        self.n_b2_3d * 3
    }

    #[inline]
    pub const fn active_bf_slots(&self) -> usize {
        if self.enable_fractional_od_band {
            self.n_frac_od_slots
        } else {
            0
        }
    }

    #[inline]
    pub const fn bf_dim(&self) -> usize {
        self.active_bf_slots() * 4
    }

    #[inline]
    pub const fn active_fp_triads(&self) -> usize {
        if self.enable_frac_cayley_powers {
            self.n_frac_power_triads
        } else {
            0
        }
    }

    #[inline]
    pub const fn fp_slots(&self) -> usize {
        self.active_fp_triads() * 3
    }

    #[inline]
    pub const fn fp_dim(&self) -> usize {
        self.fp_slots() * 2
    }

    #[inline]
    pub const fn active_pt_channels(&self) -> usize {
        if self.enable_powerlaw_tail {
            self.n_powerlaw_channels
        } else {
            0
        }
    }

    #[inline]
    pub const fn pt_dim(&self) -> usize {
        self.active_pt_channels()
    }

    #[inline]
    pub const fn cross3d_pairs(&self) -> usize {
        if self.n_b2_3d >= 4 {
            2
        } else if self.n_b2_3d >= 2 {
            1
        } else {
            0
        }
    }

    #[inline]
    pub const fn nl_dim(&self) -> usize {
        if self.enable_j_xor && self.n_b1_2d >= 4 {
            self.n_nl_pairs * 2 + self.cross3d_pairs() * 3 + 4
        } else {
            0
        }
    }

    #[inline]
    pub const fn feat_dim(&self, eff_in: usize) -> usize {
        eff_in
            + self.b0_dim()
            + self.pt_dim()
            + self.b1_dim()
            + self.fp_dim()
            + self.b2_dim()
            + self.bf_dim()
            + self.nl_dim()
    }

    #[inline]
    pub const fn has_sel(&self) -> bool {
        self.enable_selectivity
    }

    #[inline]
    pub const fn has_fb(&self) -> bool {
        self.enable_selectivity && self.enable_local_feedback
    }

    #[inline]
    pub const fn has_diode(&self) -> bool {
        self.enable_selectivity && self.enable_finsler_diode
    }

    #[inline]
    pub const fn active_thought_rank(&self) -> usize {
        if self.enable_thought_loop {
            if self.thought_loop_rank == 0 {
                4
            } else if self.thought_loop_rank > 8 {
                8
            } else {
                self.thought_loop_rank
            }
        } else {
            0
        }
    }
}

/// Readout head & learning configuration (arbitrary `num_classes` and `reg_dim`).
#[derive(Clone, Copy, Debug)]
pub struct HeadConfig {
    pub kind: HeadKind,
    /// Number of discrete classes / actions (`>= 1`, no ceiling!).
    pub num_classes: usize,
    /// Output dimensionality for regression / multi-label / critic (`>= 1`, no ceiling!).
    pub reg_dim: usize,
    pub enable_idbd: bool,
    pub enable_idbd_binary_fix: bool,
    pub enable_shared_actor_rms: bool,
    pub enable_rl_traces: bool,
    // M2.1-B optional Cross-Bank Soft Blending / Resonance (strictly OFF by default; 0 bytes when false):
    pub enable_bank_blending: bool,
    pub ro_lr: f32,
    pub critic_lr: f32,
    pub idbd_lr: f32,
    pub gamma: f32,
    pub trace_lambda: f32,
    pub entropy_beta: f32,
    pub proto_scale: f32,
    pub proto_center_beta: f32,
    pub proto_ema_lr: f32,
    pub ou_rho: f32,
    pub use_gaussian_score_ctrl: bool,
}

impl HeadConfig {
    #[inline]
    pub const fn sanitized_classes(&self) -> usize {
        if self.kind.has_logits() {
            if self.num_classes == 0 { 1 } else { self.num_classes }
        } else {
            0
        }
    }

    #[inline]
    pub const fn sanitized_action_dim(&self) -> usize {
        if self.kind.has_continuous_actor() {
            self.sanitized_classes()
        } else {
            0
        }
    }

    #[inline]
    pub const fn sanitized_reg_dim(&self) -> usize {
        if self.kind.has_reg() {
            if self.reg_dim == 0 { 1 } else { self.reg_dim }
        } else {
            0
        }
    }
}

/// Regime controller (Bartlett PH, bank switching, parallel probe `Par6`, P4 Lyapunov/LK, Surprise RL).
#[derive(Clone, Copy, Debug)]
pub struct RegimeConfig {
    pub max_banks: usize,
    pub enable_bank_switching: bool,
    pub enable_bartlett_ph: bool,
    pub enable_surprise_rl: bool,
    pub enable_lyap_lk: bool,
    pub ph_delta: f32,
    pub ph_threshold: f32,
    pub ph_warmup: usize,
    pub probe_episodes: usize,
}

impl RegimeConfig {
    #[inline]
    pub const fn sanitized_banks(&self) -> usize {
        if self.max_banks == 0 { 1 } else { self.max_banks }
    }
}

/// Complete configuration for modular `CayleyEngine` (`DynamicEngine` / `StaticEngine` / `ArenaEngine`).
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    pub profile: EngineProfile,
    pub seed: u64,
    pub input: InputConfig,
    pub backbone: BackboneConfig,
    pub head: HeadConfig,
    pub regime: RegimeConfig,
}

impl EngineConfig {
    /// Canonical `v0.5.1 / v0.6.0` universal `One-Config` preset (mandatory cross-domain reference):
    /// `Band0(4) + 16x2D + 8x3D + smooth_var_norm + idbd_binary_fix + P1 J-XOR + P4 Lyap/LK`; `P2/P3 OFF`.
    /// Removes hard ceilings on `raw_in_dim` and `num_classes` while preserving exact `v0.5.1` geometry.
    pub const fn one_config(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        Self {
            profile: EngineProfile::OneConfig,
            seed,
            input: InputConfig {
                raw_in_dim: if raw_in_dim == 0 { 1 } else { raw_in_dim },
                proj_dim: 0,
                use_count_sketch: false,
                spatial_side: 0,
                use_delta_channel: true,
                delta_scale: 2.0,
                enable_smooth_var_norm: true,
                learn_norm: true,
            },
            backbone: BackboneConfig {
                use_band0: true,
                n_b0: 4,
                n_b1_2d: 16,
                n_b2_3d: 8,
                n_nl_pairs: 3,
                shared_backbone: true,
                enable_selectivity: true,
                enable_local_feedback: true,
                enable_j_xor: true,
                enable_bank_rotor_adapter: false,
                enable_finsler_diode: false,
                enable_kerr_overlay: false,
                enable_fractional_od_band: false,
                n_frac_od_slots: 0,
                freeze_frac_gates: false,
                init_frac_u: [0.25, 0.25],
                enable_thought_loop: false,
                thought_loop_rank: 4,
                enable_frac_cayley_powers: false,
                n_frac_power_triads: 4,
                frac_power_same_power_ctrl: false,
                enable_powerlaw_tail: false,
                n_powerlaw_channels: 8,
                freeze_powerlaw_beta: false,
                min_alpha_sq: 1e-4,
                unitary_limit: false,
                exact_inv_sqrt: false,
                rtrl_lr: 0.006,
                weight_decay: 0.0001,
            },
            head: HeadConfig {
                kind: HeadKind::DualActorCritic,
                num_classes: if num_classes == 0 { 1 } else { num_classes },
                reg_dim: 1,
                enable_idbd: true,
                enable_idbd_binary_fix: true,
                enable_shared_actor_rms: false,
                enable_rl_traces: true,
                enable_bank_blending: false,
                ro_lr: 0.032,
                critic_lr: 0.08,
                idbd_lr: 0.025,
                gamma: 0.90,
                trace_lambda: 0.65,
                entropy_beta: 0.006,
                proto_scale: 10.0,
                proto_center_beta: 0.15,
                proto_ema_lr: 0.12,
                ou_rho: 0.0,
                use_gaussian_score_ctrl: false,
            },
            regime: RegimeConfig {
                max_banks: 4,
                enable_bank_switching: true,
                enable_bartlett_ph: true,
                enable_surprise_rl: true,
                enable_lyap_lk: true,
                ph_delta: 0.14,
                ph_threshold: 2.2,
                ph_warmup: 28,
                probe_episodes: 4,
            },
        }
    }

    /// Historical `v0.5.0` `One-Config` preset (all `v0.5.1` additions disabled) for ablation baselines.
    pub const fn one_config_v050(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::OneConfigV050;
        c.input.enable_smooth_var_norm = false;
        c.backbone.use_band0 = false;
        c.backbone.n_b0 = 0;
        c.backbone.enable_j_xor = false;
        c.head.enable_idbd_binary_fix = false;
        c.regime.enable_lyap_lk = false;
        c
    }

    /// Named applied profile: reversible delay/memory (`RepeatPrev`, `Dyck-2`, long-horizon recall).
    /// Explicitly keeps `P3` Finsler diode OFF (per Table 6.1A geometry conflict audit) and `P1 J-XOR` ON.
    pub const fn reversible_memory(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::ReversibleMemory;
        c.backbone.enable_j_xor = true;
        c.backbone.enable_finsler_diode = false;
        c.backbone.min_alpha_sq = 1e-4;
        c
    }

    /// Named applied profile: directional / causal arithmetic (`P1 J-XOR` + `P3 Finsler-Randers diode` + `P4 Lyap/LK`).
    pub const fn causal_arithmetic(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::CausalArithmetic;
        c.backbone.enable_j_xor = true;
        c.backbone.enable_finsler_diode = true;
        c.regime.enable_lyap_lk = true;
        c
    }

    /// Named applied profile: multi-regime episodic profile (`Band0 + P2 rotor adapter + M4 Kerr overlay hook`).
    pub const fn episodic_kerr(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::EpisodicKerr;
        c.backbone.use_band0 = true;
        c.backbone.n_b0 = 8;
        c.backbone.enable_bank_rotor_adapter = true;
        c.backbone.enable_kerr_overlay = false; // Activated when M4 KerrEpisodicOverlay attaches
        c
    }

    /// Named applied profile: multi-output vector regression (`R^K`) / multi-label classification.
    /// Disables RL eligibility traces to keep RAM ultra-compact and uses responsive NLMS step size.
    pub const fn multi_reg(out_dim: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(1, raw_in_dim, seed);
        c.profile = EngineProfile::MultiRegression;
        c.head.kind = HeadKind::MultiReg;
        c.head.num_classes = 0;
        c.head.reg_dim = if out_dim == 0 { 1 } else { out_dim };
        c.head.enable_rl_traces = false;
        c.head.critic_lr = 0.45;
        c
    }

    /// Named applied profile: high-dimensional streaming (`raw_in_dim = 64..4096+`) via deterministic `Count-Sketch`.
    pub const fn high_dim_sketch(num_classes: usize, raw_in_dim: usize, proj_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::HighDimSketch;
        c.input.proj_dim = if proj_dim == 0 { 16 } else { proj_dim };
        c.input.use_count_sketch = true;
        c
    }

    /// Preset for 2D `side x side` spatial inputs with $D_4$-equivariant front-end projection (`16` features).
    pub const fn spatial_d4(num_classes: usize, side: usize, seed: u64) -> Self {
        let s = if side < 2 { 2 } else { side };
        let mut c = Self::one_config(num_classes, s * s, seed);
        c.input.spatial_side = s;
        c
    }

    /// Track 2 Unitary Limit (`min_alpha_sq = 0`, `lambda = 1.0`, exact 3-step Newton `inv_sqrt`).
    pub const fn unitary_limit(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self {
        let mut c = Self::one_config_v050(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::UnitaryLimit;
        c.input.use_delta_channel = false;
        c.input.learn_norm = false;
        c.backbone.enable_selectivity = false;
        c.backbone.enable_local_feedback = false;
        c.backbone.min_alpha_sq = 0.0;
        c.backbone.unitary_limit = true;
        c.backbone.exact_inv_sqrt = true;
        c.backbone.rtrl_lr = 0.01;
        c.head.ro_lr = 0.05;
        c.head.enable_idbd = false;
        c.head.idbd_lr = 0.0;
        c.regime.max_banks = 1;
        c.regime.enable_bank_switching = false;
        c.regime.enable_bartlett_ph = false;
        c.regime.enable_surprise_rl = false;
        c
    }

    /// Compact "Cortical Columns" lifelong profile (`IndepBB` + `Cross-Bank Blending` on `One-Config` backbone).
    /// Avoids the heavy `ALL-ON` combine overhead while retaining independent column bases + positive transfer.
    pub const fn cortical_columns(num_classes: usize, raw_in_dim: usize, max_banks: usize, seed: u64) -> Self {
        let mut c = Self::one_config(num_classes, raw_in_dim, seed);
        c.profile = EngineProfile::CorticalColumns;
        c.backbone.shared_backbone = false;
        c.head.enable_bank_blending = true;
        c.regime.max_banks = if max_banks == 0 { 8 } else { max_banks };
        c.regime.probe_episodes = 2;
        c
    }

    /// Continuous-action RL preset (`ContinuousActorCritic`: Cauchy policy + OU temporal noise + Critic).
    pub const fn continuous_rl(action_dim: usize, raw_in_dim: usize, max_banks: usize, seed: u64) -> Self {
        let ad = if action_dim == 0 { 1 } else { action_dim };
        let nb = if max_banks == 0 { 1 } else { max_banks };
        let mut c = Self::one_config(ad, raw_in_dim, seed);
        c.profile = EngineProfile::ContinuousControl;
        c.backbone.shared_backbone = nb <= 1;
        c.head.kind = HeadKind::ContinuousActorCritic;
        c.head.num_classes = ad;
        c.head.reg_dim = 1;
        c.head.enable_rl_traces = true;
        c.head.enable_bank_blending = nb > 1;
        c.head.ou_rho = 0.0;
        c.head.use_gaussian_score_ctrl = false;
        c.head.ro_lr = 0.012;
        c.head.critic_lr = 0.018;
        c.head.gamma = 0.98;
        c.head.trace_lambda = 0.80;
        c.head.entropy_beta = 0.01;
        c.regime.max_banks = nb;
        c.regime.enable_bank_switching = nb > 1;
        c.regime.enable_bartlett_ph = nb > 1;
        c.regime.enable_surprise_rl = true;
        c.regime.enable_lyap_lk = true;
        c.regime.probe_episodes = 2;
        c
    }

    #[inline]
    pub const fn feat_dim(&self) -> usize {
        self.backbone.feat_dim(self.input.eff_in_dim())
    }

    /// Coordinate-basis-compatible feature prefix length for Cross-Bank Soft Blending (`H4` fix):
    /// - Under `shared_backbone == true`: all bands share the exact same basis (`0..feat_dim()`).
    /// - Under `shared_backbone == false` (`IndepBB`): ONLY `Skip + Band 0` share a common basis
    ///   across banks (`0..eff_in_dim() + b0_dim()`); private bands `B1/B2/F/FP/PT/NL` have
    ///   unrelated random bases per bank and are never cross-multiplied!
    #[inline]
    pub const fn blend_feat_dim(&self) -> usize {
        if self.backbone.shared_backbone {
            self.feat_dim()
        } else {
            self.input.eff_in_dim() + self.backbone.b0_dim()
        }
    }

    #[inline]
    pub const fn backbone_copies(&self) -> usize {
        if self.backbone.shared_backbone {
            1
        } else {
            self.regime.sanitized_banks()
        }
    }

    #[inline]
    pub const fn bank_has_adapter(&self, bank_idx: usize) -> bool {
        self.backbone.enable_bank_rotor_adapter && (!self.backbone.shared_backbone || bank_idx > 0)
    }

    #[inline]
    pub const fn active_blend_banks(&self) -> usize {
        if self.head.enable_bank_blending {
            self.regime.sanitized_banks()
        } else {
            0
        }
    }
}

// ============================================================================
// Exact `const fn` Flat-Arena Layout Calculators (Stable Rust 2024 + no_std)
// ============================================================================

/// Floats required by `InputStage` (`mean`, `m2`, `prev_norm`, `out_feat`, optional `sketch_buf`).
pub const fn required_input_floats(cfg: &InputConfig) -> usize {
    let cd = cfg.cond_dim();
    let ein = cfg.eff_in_dim();
    let sk = if cfg.sketch_active() || cfg.spatial_active() { cd } else { 0 };
    cd * 3 + ein + sk
}

/// Floats required by frozen `Band0` clock weights (0 if disabled).
pub const fn required_band0_weights_floats(bb: &BackboneConfig, eff_in: usize) -> usize {
    let b0 = bb.active_b0_slots();
    if b0 == 0 {
        0
    } else {
        b0 * (9 + eff_in)
    }
}

/// Floats required by ONE learnable `BackboneParams` block (weights ONLY; 0 floats of `v_*`).
pub const fn required_backbone_params_floats(bb: &BackboneConfig, eff_in: usize) -> usize {
    let n1 = bb.n_b1_2d;
    let n2 = bb.n_b2_3d;
    let sel = bb.has_sel();
    let fb = bb.has_fb();
    let diode = bb.has_diode();

    let mut b1 = n1 * (2 + eff_in);
    if sel {
        b1 += n1 * (2 + eff_in);
    }
    if fb {
        b1 += n1 * 2;
    }
    if diode {
        b1 += n1 * 2;
    }

    let mut b2 = n2 * (8 + eff_in);
    if sel {
        b2 += n2 * (2 + eff_in);
    }
    if fb {
        b2 += n2 * 3;
    }
    if diode {
        b2 += n2 * 3;
    }

    let nf = bb.active_bf_slots();
    // Fractional 4D band: alpha(1) + 6 Givens planes + 2 gates (u2,u3) + 4 frozen drive dir + eff_in weights
    let bf = nf * (13 + eff_in);

    // M3-A optional Fractional Cayley Powers: g triads x (alpha + omega + eff_in weights)
    let nfp = bb.active_fp_triads();
    let fp = nfp * (2 + eff_in);

    // M3-B optional Power-Law Tail band: c channels x (beta_u + eff_in weights)
    let npt = bb.active_pt_channels();
    let pt = npt * (1 + eff_in);

    // M2.1-A optional Closed-Loop Cross-Rotor Thought Step K=2 (0 floats when disabled)
    let tl_r = bb.active_thought_rank();
    let tl = if tl_r > 0 {
        tl_r * (bb.feat_dim(eff_in) + n1 + n2 * 3)
    } else {
        0
    };

    b1 + b2 + bf + fp + pt + tl
}

/// Floats required by the SINGLE shared backbone optimizer scratchpad (`v_b1_*`, `v_b2_*`, `v_bf_*`, `v_fp_*`, `v_pt_*`, `v_tl_*`)
/// and equivalently by instant backbone gradients (`g_b1_*`, `g_b2_*`, `g_bf_*`, `g_fp_*`, `g_pt_*`, `g_tl_*`) and RL traces.
pub const fn required_backbone_grad_floats(bb: &BackboneConfig, eff_in: usize) -> usize {
    let n1 = bb.n_b1_2d;
    let n2 = bb.n_b2_3d;
    let sel = bb.has_sel();
    let fb = bb.has_fb();
    let diode = bb.has_diode();

    let mut b1 = n1 * (2 + eff_in);
    if sel {
        b1 += n1 * (2 + eff_in);
    }
    if fb {
        b1 += n1 * 2;
    }
    if diode {
        b1 += n1 * 2;
    }

    // Band 2 learnable params exclude frozen unit vectors (axis 3*n2 + in_dir 3*n2)
    let mut b2 = n2 * (2 + eff_in);
    if sel {
        b2 += n2 * (2 + eff_in);
    }
    if fb {
        b2 += n2 * 3;
    }
    if diode {
        b2 += n2 * 3;
    }

    // Band F learnable params exclude frozen 4D drive direction
    let nf = bb.active_bf_slots();
    let bf = nf * (9 + eff_in);

    // M3-A Fractional Cayley Powers learnable params
    let nfp = bb.active_fp_triads();
    let fp = nfp * (2 + eff_in);

    // M3-B Power-Law Tail learnable params
    let npt = bb.active_pt_channels();
    let pt = npt * (1 + eff_in);

    // M2.1-A optional ThoughtLoop gradients (0 floats when disabled)
    let tl_r = bb.active_thought_rank();
    let tl = if tl_r > 0 {
        tl_r * (bb.feat_dim(eff_in) + n1 + n2 * 3)
    } else {
        0
    };

    b1 + b2 + bf + fp + pt + tl
}

/// Floats required by RTRL sensitivities (`s_b1_*`, `s_b2_*`, `s_bf_*`, `s_fp_*`, `s_pt_*`) in SoA layout.
pub const fn required_rtrl_sens_floats(bb: &BackboneConfig, eff_in: usize) -> usize {
    let n1 = bb.n_b1_2d;
    let n2 = bb.n_b2_3d;
    let sel = bb.has_sel();
    let fb = bb.has_fb();
    let diode = bb.has_diode();

    // Band 1: each scalar param has 2 sensitivity coords (re, im)
    let mut s1 = n1 * (2 + eff_in) * 2;
    if sel {
        s1 += n1 * (2 + eff_in) * 2;
    }
    if fb {
        s1 += n1 * 4; // 2 params (qfb_re, qfb_im) * 2 state coords
    }
    if diode {
        s1 += n1 * 4;
    }

    // Band 2: each scalar param has 3 sensitivity coords (x, y, z)
    let mut s2 = n2 * (2 + eff_in) * 3;
    if sel {
        s2 += n2 * (2 + eff_in) * 3;
    }
    if fb {
        s2 += n2 * 9; // 3 params (qfb_x,y,z) * 3 state coords
    }
    if diode {
        s2 += n2 * 9;
    }

    // Band F: each scalar param has 4 sensitivity coords (x0, x1, x2, x3)
    let nf = bb.active_bf_slots();
    let sf = nf * (9 + eff_in) * 4;

    // M3-A FracPowerBand: 3*G sub-rotors x (alpha + omega + eff_in) x 2 coords (re, im)
    let fp_s = bb.fp_slots();
    let sfp = fp_s * (2 + eff_in) * 2;

    // M3-B PowerLawTailBand: SINGLE shared filtered input buffer [MODULAR_PT_SCALES * eff_in] across ALL channels!
    let spt = if bb.active_pt_channels() > 0 {
        MODULAR_PT_SCALES * eff_in
    } else {
        0
    };

    s1 + s2 + sf + sfp + spt
}

/// Floats required by ONE regime bank (`bank_idx`).
/// Notice: **ZERO floats of optimizer state (`v_*`) and ZERO floats of RTRL/RL traces!**
pub const fn required_bank_weights_floats(cfg: &EngineConfig, bank_idx: usize) -> usize {
    let fdim = cfg.feat_dim();
    let na = cfg.head.sanitized_classes();
    let k_reg = cfg.head.sanitized_reg_dim();

    let gates = MODULAR_NUM_BANDS;
    let adapter = if cfg.bank_has_adapter(bank_idx) {
        cfg.backbone.n_b1_2d + cfg.backbone.n_b2_3d * 3
    } else {
        0
    };
    let head_w = match cfg.head.kind {
        HeadKind::Classifier => na * fdim + na,
        HeadKind::MultiReg => k_reg * fdim + k_reg,
        HeadKind::ProtoMetric => na * fdim + na, // proto + proto_visits
        HeadKind::DualActorCritic => na * fdim + na + k_reg * fdim + k_reg,
        HeadKind::ContinuousActorCritic => na * fdim + na + na + k_reg * fdim + k_reg,
    };
    let idbd = MODULAR_NUM_BANDS * 4; // beta_actor, h_actor, beta_reg, h_reg
    let bb_n = cfg.active_blend_banks();
    let blend = if bb_n > 0 {
        let ba = if cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if cfg.head.kind.has_reg() { bb_n } else { 0 };
        ba + br
    } else {
        0
    };

    gates + adapter + head_w + idbd + blend
}

/// Total floats across ALL banks (`0..max_banks`).
pub const fn required_all_banks_floats(cfg: &EngineConfig) -> usize {
    let nb = cfg.regime.sanitized_banks();
    let mut sum = 0usize;
    let mut bi = 0usize;
    while bi < nb {
        sum += required_bank_weights_floats(cfg, bi);
        bi += 1;
    }
    sum
}

/// Floats required by the SINGLE shared optimizer scratchpad (`v_gates`, `v_adapter_*`, `v_actor_*`, `v_blend_*`, `v_b1_*`, `v_b2_*`).
/// Shared across ALL banks -> sleeping banks hold **0 bytes** of optimizer state!
pub const fn required_optimizer_scratchpad_floats(cfg: &EngineConfig) -> usize {
    let ein = cfg.input.eff_in_dim();
    let fdim = cfg.feat_dim();
    let na = cfg.head.sanitized_classes();

    let v_bb = required_backbone_grad_floats(&cfg.backbone, ein);
    let v_gates = MODULAR_NUM_BANDS;
    let v_adapter = if cfg.backbone.enable_bank_rotor_adapter {
        cfg.backbone.n_b1_2d + cfg.backbone.n_b2_3d * 3
    } else {
        0
    };
    let v_head = {
        let base = if cfg.head.kind.has_actor_linear() {
            let vw = if cfg.head.enable_shared_actor_rms { fdim } else { na * fdim };
            vw + na
        } else {
            0
        };
        let extra_sig = if cfg.head.kind.has_continuous_actor() { na } else { 0 };
        base + extra_sig
    };
    let bb_n = cfg.active_blend_banks();
    let v_blend = if bb_n > 0 {
        let ba = if cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if cfg.head.kind.has_reg() { bb_n } else { 0 };
        ba + br
    } else {
        0
    };
    v_bb + v_gates + v_adapter + v_head + v_blend
}

/// Floats required by the SINGLE shared live workspace (states, features, RTRL traces, instant grads, optional RL traces).
pub const fn required_workspace_floats(cfg: &EngineConfig) -> usize {
    let ein = cfg.input.eff_in_dim();
    let fdim = cfg.feat_dim();
    let b0_dim = cfg.backbone.b0_dim();
    let n1 = cfg.backbone.n_b1_2d;
    let b1_dim = cfg.backbone.b1_dim();
    let n2 = cfg.backbone.n_b2_3d;
    let b2_dim = cfg.backbone.b2_dim();
    let bf_dim = cfg.backbone.bf_dim();
    let bf_norm_f = if bf_dim > 0 { 1 } else { 0 };
    let fp_dim = cfg.backbone.fp_dim();
    let fp_norm_f = if fp_dim > 0 { 1 } else { 0 };
    let pt_c = cfg.backbone.active_pt_channels();
    let pt_h_dim = pt_c * MODULAR_PT_SCALES;
    let pt_norm_f = if pt_c > 0 { 1 } else { 0 };
    let nl_dim = cfg.backbone.nl_dim();
    let na = cfg.head.sanitized_classes();
    let k_reg = cfg.head.sanitized_reg_dim();
    let tl_r = cfg.backbone.active_thought_rank();
    let bb_n = cfg.active_blend_banks();
    let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
    let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };

    let adapter_dim = if cfg.backbone.enable_bank_rotor_adapter {
        n1 + n2 * 3
    } else {
        0
    };
    let adapter_eff = if cfg.backbone.enable_bank_rotor_adapter {
        b1_dim + b2_dim
    } else {
        0
    };

    // Optional M2.1-A ThoughtLoop K=2 workspace (0 floats when disabled)
    let tl_ws = if tl_r > 0 {
        MODULAR_NUM_BANDS
            + bf_norm_f
            + fp_norm_f
            + pt_norm_f
            + nl_dim
            + fdim * 3
            + tl_r * 2
            + n1 * 5
            + n2 * 9
    } else {
        0
    };

    // Optional M2.1-B Cross-Bank Soft Blending workspace (0 floats when disabled)
    let blend_ws = if bb_n > 0 {
        let oth_l = if cfg.head.kind.has_actor_linear() { bb_n * na } else { 0 };
        let oth_r = if cfg.head.kind.has_reg() { bb_n * k_reg } else { 0 };
        oth_l + oth_r + ba + br
    } else {
        0
    };

    // Live states + normed/gated feats + scratch grads
    let live_states = b0_dim
        + b1_dim
        + b2_dim
        + bf_dim
        + fp_dim              // fp_re, fp_im
        + pt_h_dim            // pt_h [pt_c * MODULAR_PT_SCALES]
        + pt_c                // pt_y [pt_c]
        + adapter_eff
        + nl_dim * 2          // nl_raw + grad_nl_raw
        + MODULAR_NUM_BANDS * 3 // norm_inv + gate_val + gate_deriv
        + bf_norm_f           // optional 1-float bf_norm_inv (0 floats when disabled)
        + fp_norm_f           // optional 1-float fp_norm_inv (0 floats when disabled)
        + pt_norm_f           // optional 1-float pt_norm_inv (0 floats when disabled)
        + fdim * 3            // feat_normed + feat_gated + grad_feat
        + b1_dim              // grad_b1_re/im
        + b2_dim              // grad_b2_x/y/z
        + bf_dim              // grad_bf_x0..x3
        + fp_dim              // grad_fp_re/im
        + pt_c                // grad_pt_y
        + MODULAR_NUM_BANDS   // g_gates
        + adapter_dim         // g_adapter_*
        + tl_ws
        + blend_ws;

    // Head outputs & error buffers (no 32-class limit!) + optional continuous OU/action buffers (0 when disabled)
    let cont_ws = if cfg.head.kind.has_continuous_actor() { na * 3 } else { 0 };
    let head_io = na * 4 + k_reg * 2 + cont_ws; // logits, probs, psis, logit_errs + reg_pred, reg_errs + cont_ou/raw/exec

    // RTRL sensitivities + instant backbone parameter grads
    let rtrl = required_rtrl_sens_floats(&cfg.backbone, ein)
        + required_backbone_grad_floats(&cfg.backbone, ein);

    // Optional RL eligibility traces (0 floats when disabled)
    let elig = if cfg.head.enable_rl_traces {
        let e_actor = if cfg.head.kind.has_actor_linear() { na * fdim + na } else { 0 };
        let e_cont_sig = if cfg.head.kind.has_continuous_actor() { na } else { 0 };
        let e_reg = if cfg.head.kind.has_reg() { k_reg * fdim + k_reg } else { 0 };
        MODULAR_NUM_BANDS
            + adapter_dim
            + required_backbone_grad_floats(&cfg.backbone, ein)
            + e_actor
            + e_cont_sig
            + e_reg
            + ba
            + br
    } else {
        0
    };

    live_states + head_io + rtrl + elig
}

/// Total flat `f32` elements required by `CayleyEngine` (`StaticArena<CAP>` or `DynamicArena`).
pub const fn required_floats(cfg: &EngineConfig) -> usize {
    let ein = cfg.input.eff_in_dim();
    let inp = required_input_floats(&cfg.input);
    let b0 = required_band0_weights_floats(&cfg.backbone, ein);
    let bb = cfg.backbone_copies() * required_backbone_params_floats(&cfg.backbone, ein);
    let banks = required_all_banks_floats(cfg);
    let opt = required_optimizer_scratchpad_floats(cfg);
    let ws = required_workspace_floats(cfg);
    inp + b0 + bb + banks + opt + ws
}

/// Total flat `f32` elements required by a standalone read-only `RolloutState` (`&self` MPC / eval).
pub const fn required_rollout_floats(cfg: &EngineConfig) -> usize {
    let cd = cfg.input.cond_dim();
    let ein = cfg.input.eff_in_dim();
    let sk = if cfg.input.sketch_active() || cfg.input.spatial_active() { cd } else { 0 };
    let b0 = cfg.backbone.b0_dim();
    let b1 = cfg.backbone.b1_dim();
    let b2 = cfg.backbone.b2_dim();
    let bf = cfg.backbone.bf_dim();
    let fp = cfg.backbone.fp_dim();
    let pt_c = cfg.backbone.active_pt_channels();
    let pt = pt_c * MODULAR_PT_SCALES + pt_c;
    let ad_eff = if cfg.backbone.enable_bank_rotor_adapter { b1 + b2 } else { 0 };
    let nl = cfg.backbone.nl_dim();
    let fdim = cfg.feat_dim();
    let tl_ro = if cfg.backbone.active_thought_rank() > 0 {
        b1 + b2 + fdim * 2
    } else {
        0
    };
    cd + sk + ein + b0 + b1 + b2 + bf + fp + pt + ad_eff + nl + tl_ro + fdim * 2
}
