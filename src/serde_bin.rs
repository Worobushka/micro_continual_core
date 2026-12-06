// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Phase M5: Deterministic Binary Serialization (`MCC6` Checkpoints & `MCB6` Bank Capsules).
//!
//! - Zero external `serde`/`bincode` dependencies, 100% `#![no_std]` and `#[axiom_zero]` clean!
//! - Zero heap allocations in slice APIs (`write_checkpoint_into`, `load_checkpoint_in_place`,
//!   `export_bank_into`, `import_bank_from_slice`).
//! - Trailing 64-bit FNV-1a checksum, geometry verification, and sanity caps checked BEFORE any mutation.
//! - Supports `MCB6` `Q1.14` (`i16`) 2× compressed bank capsules with automatic dynamic range scaling.

use axiom_zero::{axiom_zero, sanitize_f32, total_clamp_f32, total_div_f32};

use crate::modular::arena::{ArenaCursorMut, FloatArena};
use crate::modular::config::{
    required_backbone_params_floats, required_band0_weights_floats, required_bank_weights_floats,
    required_floats, required_input_floats, BackboneConfig, EngineConfig, EngineProfile,
    HeadConfig, HeadKind, InputConfig, RegimeConfig,
};
use crate::modular::engine::CayleyEngine;
use crate::modular::input::{InputMeta, InputStageKind};
use crate::modular::regime::{BankMeta, BankMetaStore, BartlettPageHinkley, FeedbackDomain};

#[cfg(feature = "std")]
use crate::modular::engine::DynamicEngine;

pub const MCC6_MAGIC: [u8; 4] = *b"MCC6";
pub const MCB6_MAGIC: [u8; 4] = *b"MCB6";
pub const BIN_FORMAT_VERSION: u16 = 1;

const MAX_BANKS_CAP: usize = 4096;
const MAX_ARENA_FLOATS_CAP: usize = 16_777_216;
const MAX_RAW_DIM_CAP: usize = 1_048_576;
const MAX_CLASSES_CAP: usize = 1_048_576;
const MAX_REG_DIM_CAP: usize = 65_536;

/// Quantization mode for `MCB6` transferable bank capsules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BankQuant {
    F32 = 0,
    Q14 = 1,
}

/// Typed non-panicking binary serialization / validation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SerdeError {
    BufferTooSmall,
    Truncated,
    BadMagic,
    UnsupportedVersion,
    ChecksumMismatch,
    InvalidEnumTag,
    ConfigMismatch,
    CapacityExceeded,
}

/// Canonical 64-bit FNV-1a checksum (`#[axiom_zero]`, no_std).
#[axiom_zero]
#[inline]
pub fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

struct BinWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

#[axiom_zero]
impl<'a> BinWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn write_bytes(&mut self, src: &[u8]) -> Result<(), SerdeError> {
        let end = self.pos.checked_add(src.len()).ok_or(SerdeError::BufferTooSmall)?;
        let dst = self.buf.get_mut(self.pos..end).ok_or(SerdeError::BufferTooSmall)?;
        dst.copy_from_slice(src);
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn write_u8(&mut self, v: u8) -> Result<(), SerdeError> {
        self.write_bytes(&[v])
    }

    #[inline]
    fn write_bool(&mut self, v: bool) -> Result<(), SerdeError> {
        self.write_u8(if v { 1 } else { 0 })
    }

    #[inline]
    fn write_u16(&mut self, v: u16) -> Result<(), SerdeError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_i16(&mut self, v: i16) -> Result<(), SerdeError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_u32(&mut self, v: u32) -> Result<(), SerdeError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, v: u64) -> Result<(), SerdeError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_f32(&mut self, v: f32) -> Result<(), SerdeError> {
        self.write_u32(v.to_bits())
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[axiom_zero]
impl<'a> BinReader<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], SerdeError> {
        let end = self.pos.checked_add(N).ok_or(SerdeError::Truncated)?;
        let src = self.buf.get(self.pos..end).ok_or(SerdeError::Truncated)?;
        let mut out = [0u8; N];
        out.copy_from_slice(src);
        self.pos = end;
        Ok(out)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, SerdeError> {
        let [b] = self.read_exact::<1>()?;
        Ok(b)
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, SerdeError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SerdeError::InvalidEnumTag),
        }
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, SerdeError> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16, SerdeError> {
        Ok(i16::from_le_bytes(self.read_exact::<2>()?))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, SerdeError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, SerdeError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, SerdeError> {
        Ok(f32::from_bits(self.read_u32()?))
    }
}

#[axiom_zero]
#[inline]
fn profile_to_u8(p: EngineProfile) -> u8 {
    match p {
        EngineProfile::OneConfig => 0,
        EngineProfile::OneConfigV050 => 1,
        EngineProfile::ReversibleMemory => 2,
        EngineProfile::CausalArithmetic => 3,
        EngineProfile::EpisodicKerr => 4,
        EngineProfile::MultiRegression => 5,
        EngineProfile::HighDimSketch => 6,
        EngineProfile::UnitaryLimit => 7,
        EngineProfile::CorticalColumns => 8,
        EngineProfile::ContinuousControl => 9,
    }
}

#[axiom_zero]
#[inline]
fn profile_from_u8(t: u8) -> Result<EngineProfile, SerdeError> {
    match t {
        0 => Ok(EngineProfile::OneConfig),
        1 => Ok(EngineProfile::OneConfigV050),
        2 => Ok(EngineProfile::ReversibleMemory),
        3 => Ok(EngineProfile::CausalArithmetic),
        4 => Ok(EngineProfile::EpisodicKerr),
        5 => Ok(EngineProfile::MultiRegression),
        6 => Ok(EngineProfile::HighDimSketch),
        7 => Ok(EngineProfile::UnitaryLimit),
        8 => Ok(EngineProfile::CorticalColumns),
        9 => Ok(EngineProfile::ContinuousControl),
        _ => Err(SerdeError::InvalidEnumTag),
    }
}

#[axiom_zero]
#[inline]
fn head_kind_to_u8(k: HeadKind) -> u8 {
    match k {
        HeadKind::Classifier => 0,
        HeadKind::MultiReg => 1,
        HeadKind::ProtoMetric => 2,
        HeadKind::DualActorCritic => 3,
        HeadKind::ContinuousActorCritic => 4,
    }
}

#[axiom_zero]
#[inline]
fn head_kind_from_u8(t: u8) -> Result<HeadKind, SerdeError> {
    match t {
        0 => Ok(HeadKind::Classifier),
        1 => Ok(HeadKind::MultiReg),
        2 => Ok(HeadKind::ProtoMetric),
        3 => Ok(HeadKind::DualActorCritic),
        4 => Ok(HeadKind::ContinuousActorCritic),
        _ => Err(SerdeError::InvalidEnumTag),
    }
}

#[axiom_zero]
#[inline]
fn input_kind_to_u8(k: InputStageKind) -> u8 {
    match k {
        InputStageKind::Direct => 0,
        InputStageKind::CountSketch => 1,
        InputStageKind::SpatialD4 => 2,
    }
}

#[axiom_zero]
#[inline]
fn input_kind_from_u8(t: u8) -> Result<InputStageKind, SerdeError> {
    match t {
        0 => Ok(InputStageKind::Direct),
        1 => Ok(InputStageKind::CountSketch),
        2 => Ok(InputStageKind::SpatialD4),
        _ => Err(SerdeError::InvalidEnumTag),
    }
}

#[axiom_zero]
#[inline]
fn domain_to_u8(d: FeedbackDomain) -> u8 {
    match d {
        FeedbackDomain::Classification => 0,
        FeedbackDomain::Regression => 1,
        FeedbackDomain::Reinforcement => 2,
        FeedbackDomain::Custom => 3,
    }
}

#[axiom_zero]
#[inline]
fn domain_from_u8(t: u8) -> Result<FeedbackDomain, SerdeError> {
    match t {
        0 => Ok(FeedbackDomain::Classification),
        1 => Ok(FeedbackDomain::Regression),
        2 => Ok(FeedbackDomain::Reinforcement),
        3 => Ok(FeedbackDomain::Custom),
        _ => Err(SerdeError::InvalidEnumTag),
    }
}

const CFG_BYTES: usize = 177;
const INPUT_META_BYTES: usize = 34;
const BANK_META_BYTES: usize = 105;
const REGIME_HDR_BYTES: usize = 37;
const ENGINE_SCALAR_BYTES: usize = 30;
const MCC6_HEADER_AND_META_BASE: usize =
    8 + CFG_BYTES + INPUT_META_BYTES + REGIME_HDR_BYTES + ENGINE_SCALAR_BYTES + 4; // + nb * BANK_META_BYTES + arena * 4 + 8
const MCB6_HEADER_BYTES: usize = 8 + 8 + 4 + 4 + BANK_META_BYTES; // 129 B

#[axiom_zero]
fn write_engine_cfg(w: &mut BinWriter<'_>, cfg: &EngineConfig) -> Result<(), SerdeError> {
    w.write_u8(profile_to_u8(cfg.profile))?;
    w.write_u64(cfg.seed)?;

    w.write_u32(cfg.input.raw_in_dim as u32)?;
    w.write_u32(cfg.input.proj_dim as u32)?;
    w.write_bool(cfg.input.use_count_sketch)?;
    w.write_u32(cfg.input.spatial_side as u32)?;
    w.write_bool(cfg.input.use_delta_channel)?;
    w.write_f32(cfg.input.delta_scale)?;
    w.write_bool(cfg.input.enable_smooth_var_norm)?;
    w.write_bool(cfg.input.learn_norm)?;

    w.write_bool(cfg.backbone.use_band0)?;
    w.write_u32(cfg.backbone.n_b0 as u32)?;
    w.write_u32(cfg.backbone.n_b1_2d as u32)?;
    w.write_u32(cfg.backbone.n_b2_3d as u32)?;
    w.write_u32(cfg.backbone.n_nl_pairs as u32)?;
    w.write_bool(cfg.backbone.shared_backbone)?;
    w.write_bool(cfg.backbone.enable_selectivity)?;
    w.write_bool(cfg.backbone.enable_local_feedback)?;
    w.write_bool(cfg.backbone.enable_j_xor)?;
    w.write_bool(cfg.backbone.enable_bank_rotor_adapter)?;
    w.write_bool(cfg.backbone.enable_finsler_diode)?;
    w.write_bool(cfg.backbone.enable_kerr_overlay)?;
    w.write_bool(cfg.backbone.enable_fractional_od_band)?;
    w.write_u32(cfg.backbone.n_frac_od_slots as u32)?;
    w.write_bool(cfg.backbone.freeze_frac_gates)?;
    let [fu0, fu1] = cfg.backbone.init_frac_u;
    w.write_f32(fu0)?;
    w.write_f32(fu1)?;
    w.write_bool(cfg.backbone.enable_thought_loop)?;
    w.write_u32(cfg.backbone.thought_loop_rank as u32)?;
    w.write_bool(cfg.backbone.enable_frac_cayley_powers)?;
    w.write_u32(cfg.backbone.n_frac_power_triads as u32)?;
    w.write_bool(cfg.backbone.frac_power_same_power_ctrl)?;
    w.write_bool(cfg.backbone.enable_powerlaw_tail)?;
    w.write_u32(cfg.backbone.n_powerlaw_channels as u32)?;
    w.write_bool(cfg.backbone.freeze_powerlaw_beta)?;
    w.write_f32(cfg.backbone.min_alpha_sq)?;
    w.write_bool(cfg.backbone.unitary_limit)?;
    w.write_bool(cfg.backbone.exact_inv_sqrt)?;
    w.write_f32(cfg.backbone.rtrl_lr)?;
    w.write_f32(cfg.backbone.weight_decay)?;

    w.write_u8(head_kind_to_u8(cfg.head.kind))?;
    w.write_u32(cfg.head.num_classes as u32)?;
    w.write_u32(cfg.head.reg_dim as u32)?;
    w.write_bool(cfg.head.enable_idbd)?;
    w.write_bool(cfg.head.enable_idbd_binary_fix)?;
    w.write_bool(cfg.head.enable_shared_actor_rms)?;
    w.write_bool(cfg.head.enable_rl_traces)?;
    w.write_bool(cfg.head.enable_bank_blending)?;
    w.write_f32(cfg.head.ro_lr)?;
    w.write_f32(cfg.head.critic_lr)?;
    w.write_f32(cfg.head.idbd_lr)?;
    w.write_f32(cfg.head.gamma)?;
    w.write_f32(cfg.head.trace_lambda)?;
    w.write_f32(cfg.head.entropy_beta)?;
    w.write_f32(cfg.head.proto_scale)?;
    w.write_f32(cfg.head.proto_center_beta)?;
    w.write_f32(cfg.head.proto_ema_lr)?;
    w.write_f32(cfg.head.ou_rho)?;
    w.write_bool(cfg.head.use_gaussian_score_ctrl)?;

    w.write_u32(cfg.regime.max_banks as u32)?;
    w.write_bool(cfg.regime.enable_bank_switching)?;
    w.write_bool(cfg.regime.enable_bartlett_ph)?;
    w.write_bool(cfg.regime.enable_surprise_rl)?;
    w.write_bool(cfg.regime.enable_lyap_lk)?;
    w.write_f32(cfg.regime.ph_delta)?;
    w.write_f32(cfg.regime.ph_threshold)?;
    w.write_u32(cfg.regime.ph_warmup as u32)?;
    w.write_u32(cfg.regime.probe_episodes as u32)?;
    Ok(())
}

#[axiom_zero]
fn read_engine_cfg(r: &mut BinReader<'_>) -> Result<EngineConfig, SerdeError> {
    let profile = profile_from_u8(r.read_u8()?)?;
    let seed = r.read_u64()?;

    let raw_in_dim = r.read_u32()? as usize;
    let proj_dim = r.read_u32()? as usize;
    let use_count_sketch = r.read_bool()?;
    let spatial_side = r.read_u32()? as usize;
    let use_delta_channel = r.read_bool()?;
    let delta_scale = r.read_f32()?;
    let enable_smooth_var_norm = r.read_bool()?;
    let learn_norm = r.read_bool()?;

    let use_band0 = r.read_bool()?;
    let n_b0 = r.read_u32()? as usize;
    let n_b1_2d = r.read_u32()? as usize;
    let n_b2_3d = r.read_u32()? as usize;
    let n_nl_pairs = r.read_u32()? as usize;
    let shared_backbone = r.read_bool()?;
    let enable_selectivity = r.read_bool()?;
    let enable_local_feedback = r.read_bool()?;
    let enable_j_xor = r.read_bool()?;
    let enable_bank_rotor_adapter = r.read_bool()?;
    let enable_finsler_diode = r.read_bool()?;
    let enable_kerr_overlay = r.read_bool()?;
    let enable_fractional_od_band = r.read_bool()?;
    let n_frac_od_slots = r.read_u32()? as usize;
    let freeze_frac_gates = r.read_bool()?;
    let init_frac_u = [r.read_f32()?, r.read_f32()?];
    let enable_thought_loop = r.read_bool()?;
    let thought_loop_rank = r.read_u32()? as usize;
    let enable_frac_cayley_powers = r.read_bool()?;
    let n_frac_power_triads = r.read_u32()? as usize;
    let frac_power_same_power_ctrl = r.read_bool()?;
    let enable_powerlaw_tail = r.read_bool()?;
    let n_powerlaw_channels = r.read_u32()? as usize;
    let freeze_powerlaw_beta = r.read_bool()?;
    let min_alpha_sq = r.read_f32()?;
    let unitary_limit = r.read_bool()?;
    let exact_inv_sqrt = r.read_bool()?;
    let rtrl_lr = r.read_f32()?;
    let weight_decay = r.read_f32()?;

    let kind = head_kind_from_u8(r.read_u8()?)?;
    let num_classes = r.read_u32()? as usize;
    let reg_dim = r.read_u32()? as usize;
    let enable_idbd = r.read_bool()?;
    let enable_idbd_binary_fix = r.read_bool()?;
    let enable_shared_actor_rms = r.read_bool()?;
    let enable_rl_traces = r.read_bool()?;
    let enable_bank_blending = r.read_bool()?;
    let ro_lr = r.read_f32()?;
    let critic_lr = r.read_f32()?;
    let idbd_lr = r.read_f32()?;
    let gamma = r.read_f32()?;
    let trace_lambda = r.read_f32()?;
    let entropy_beta = r.read_f32()?;
    let proto_scale = r.read_f32()?;
    let proto_center_beta = r.read_f32()?;
    let proto_ema_lr = r.read_f32()?;
    let ou_rho = r.read_f32()?;
    let use_gaussian_score_ctrl = r.read_bool()?;

    let max_banks = r.read_u32()? as usize;
    let enable_bank_switching = r.read_bool()?;
    let enable_bartlett_ph = r.read_bool()?;
    let enable_surprise_rl = r.read_bool()?;
    let enable_lyap_lk = r.read_bool()?;
    let ph_delta = r.read_f32()?;
    let ph_threshold = r.read_f32()?;
    let ph_warmup = r.read_u32()? as usize;
    let probe_episodes = r.read_u32()? as usize;

    if max_banks > MAX_BANKS_CAP
        || raw_in_dim > MAX_RAW_DIM_CAP
        || proj_dim > MAX_RAW_DIM_CAP
        || spatial_side > 4096
        || num_classes > MAX_CLASSES_CAP
        || reg_dim > MAX_REG_DIM_CAP
        || n_b0 > 4096
        || n_b1_2d > 4096
        || n_b2_3d > 4096
        || n_nl_pairs > 4096
        || n_frac_od_slots > 4096
        || n_frac_power_triads > 4096
        || n_powerlaw_channels > 4096
        || thought_loop_rank > 4096
    {
        return Err(SerdeError::CapacityExceeded);
    }

    let cfg = EngineConfig {
        profile,
        seed,
        input: InputConfig {
            raw_in_dim,
            proj_dim,
            use_count_sketch,
            spatial_side,
            use_delta_channel,
            delta_scale,
            enable_smooth_var_norm,
            learn_norm,
        },
        backbone: BackboneConfig {
            use_band0,
            n_b0,
            n_b1_2d,
            n_b2_3d,
            n_nl_pairs,
            shared_backbone,
            enable_selectivity,
            enable_local_feedback,
            enable_j_xor,
            enable_bank_rotor_adapter,
            enable_finsler_diode,
            enable_kerr_overlay,
            enable_fractional_od_band,
            n_frac_od_slots,
            freeze_frac_gates,
            init_frac_u,
            enable_thought_loop,
            thought_loop_rank,
            enable_frac_cayley_powers,
            n_frac_power_triads,
            frac_power_same_power_ctrl,
            enable_powerlaw_tail,
            n_powerlaw_channels,
            freeze_powerlaw_beta,
            min_alpha_sq,
            unitary_limit,
            exact_inv_sqrt,
            rtrl_lr,
            weight_decay,
        },
        head: HeadConfig {
            kind,
            num_classes,
            reg_dim,
            enable_idbd,
            enable_idbd_binary_fix,
            enable_shared_actor_rms,
            enable_rl_traces,
            enable_bank_blending,
            ro_lr,
            critic_lr,
            idbd_lr,
            gamma,
            trace_lambda,
            entropy_beta,
            proto_scale,
            proto_center_beta,
            proto_ema_lr,
            ou_rho,
            use_gaussian_score_ctrl,
        },
        regime: RegimeConfig {
            max_banks,
            enable_bank_switching,
            enable_bartlett_ph,
            enable_surprise_rl,
            enable_lyap_lk,
            ph_delta,
            ph_threshold,
            ph_warmup,
            probe_episodes,
        },
    };
    if raw_in_dim == 0
        || (kind.has_actor_linear() && num_classes == 0)
        || (matches!(kind, HeadKind::MultiReg | HeadKind::DualActorCritic | HeadKind::ContinuousActorCritic) && reg_dim == 0)
    {
        return Err(SerdeError::ConfigMismatch);
    }
    let [ifu0, ifu1] = init_frac_u;
    if !(delta_scale.is_finite()
        && ifu0.is_finite()
        && ifu1.is_finite()
        && min_alpha_sq.is_finite()
        && rtrl_lr.is_finite()
        && weight_decay.is_finite()
        && ro_lr.is_finite()
        && critic_lr.is_finite()
        && idbd_lr.is_finite()
        && gamma.is_finite()
        && trace_lambda.is_finite()
        && entropy_beta.is_finite()
        && proto_scale.is_finite()
        && proto_center_beta.is_finite()
        && proto_ema_lr.is_finite()
        && ou_rho.is_finite()
        && ph_delta.is_finite()
        && ph_threshold.is_finite())
    {
        return Err(SerdeError::ConfigMismatch);
    }
    if required_floats(&cfg) > MAX_ARENA_FLOATS_CAP {
        return Err(SerdeError::CapacityExceeded);
    }
    Ok(cfg)
}

#[axiom_zero]
fn write_input_meta(w: &mut BinWriter<'_>, m: &InputMeta) -> Result<(), SerdeError> {
    w.write_u8(input_kind_to_u8(m.kind))?;
    w.write_u64(m.count)?;
    w.write_bool(m.has_prev)?;
    w.write_u64(m.sketch_seed)?;
    w.write_f32(m.inv_sketch_norm)?;
    w.write_f32(m.delta_scale)?;
    w.write_u64(m.seu_faults)?;
    Ok(())
}

#[axiom_zero]
fn read_input_meta(r: &mut BinReader<'_>) -> Result<InputMeta, SerdeError> {
    let kind = input_kind_from_u8(r.read_u8()?)?;
    let count = r.read_u64()?;
    let has_prev = r.read_bool()?;
    let sketch_seed = r.read_u64()?;
    let inv_sketch_norm = r.read_f32()?;
    let delta_scale = r.read_f32()?;
    let seu_faults = r.read_u64()?;
    if !inv_sketch_norm.is_finite() || !delta_scale.is_finite() {
        return Err(SerdeError::ConfigMismatch);
    }
    Ok(InputMeta {
        kind,
        count,
        has_prev,
        sketch_seed,
        inv_sketch_norm,
        delta_scale,
        seu_faults,
    })
}

#[axiom_zero]
fn write_bank_meta(w: &mut BinWriter<'_>, b: &BankMeta) -> Result<(), SerdeError> {
    w.write_f32(b.ph.mu_bank)?;
    w.write_f32(b.ph.var_bank)?;
    w.write_f32(b.ph.cov1_bank)?;
    w.write_f32(b.ph.prev_err)?;
    w.write_bool(b.ph.has_prev_err)?;
    w.write_f32(b.ph.cusum)?;
    w.write_f32(b.ph.delta)?;
    w.write_f32(b.ph.threshold)?;
    w.write_u32(b.ph.min_warmup as u32)?;
    w.write_u32(b.ph.episodes_seen as u32)?;

    w.write_f32(b.ret_ema)?;
    w.write_f32(b.td_var_ema)?;
    w.write_f32(b.lyap_err_ema)?;
    let [lk0, lk1, lk2] = b.lk_s;
    w.write_f32(lk0)?;
    w.write_f32(lk1)?;
    w.write_f32(lk2)?;
    w.write_u32(b.age_eps as u32)?;
    w.write_u32(b.cooldown_until as u32)?;
    w.write_u32(b.last_used_ep as u32)?;
    w.write_u64(b.train_steps)?;
    w.write_u64(b.cls_steps)?;
    w.write_u64(b.reg_steps)?;
    w.write_u64(b.rl_steps)?;
    Ok(())
}

#[axiom_zero]
fn read_bank_meta(r: &mut BinReader<'_>) -> Result<BankMeta, SerdeError> {
    let ph = BartlettPageHinkley {
        mu_bank: r.read_f32()?,
        var_bank: r.read_f32()?,
        cov1_bank: r.read_f32()?,
        prev_err: r.read_f32()?,
        has_prev_err: r.read_bool()?,
        cusum: r.read_f32()?,
        delta: r.read_f32()?,
        threshold: r.read_f32()?,
        min_warmup: r.read_u32()? as usize,
        episodes_seen: r.read_u32()? as usize,
    };
    let ret_ema = r.read_f32()?;
    let td_var_ema = r.read_f32()?;
    let lyap_err_ema = r.read_f32()?;
    let lk0 = r.read_f32()?;
    let lk1 = r.read_f32()?;
    let lk2 = r.read_f32()?;
    let age_eps = r.read_u32()? as usize;
    let cooldown_until = r.read_u32()? as usize;
    let last_used_ep = r.read_u32()? as usize;
    let train_steps = r.read_u64()?;
    let cls_steps = r.read_u64()?;
    let reg_steps = r.read_u64()?;
    let rl_steps = r.read_u64()?;
    if !(ph.mu_bank.is_finite()
        && ph.var_bank.is_finite()
        && ph.cov1_bank.is_finite()
        && ph.prev_err.is_finite()
        && ph.cusum.is_finite()
        && ph.delta.is_finite()
        && ph.threshold.is_finite()
        && ret_ema.is_finite()
        && td_var_ema.is_finite()
        && lyap_err_ema.is_finite()
        && lk0.is_finite()
        && lk1.is_finite()
        && lk2.is_finite())
    {
        return Err(SerdeError::ConfigMismatch);
    }
    Ok(BankMeta {
        ph,
        ret_ema,
        td_var_ema,
        lyap_err_ema,
        lk_s: [lk0, lk1, lk2],
        age_eps,
        cooldown_until,
        last_used_ep,
        train_steps,
        cls_steps,
        reg_steps,
        rl_steps,
    })
}

/// Geometry hash for `MCB6` single-bank capsule compatibility verification.
#[axiom_zero]
pub fn bank_geometry_hash(cfg: &EngineConfig, bank_idx: usize) -> u64 {
    let mut buf = [0u8; 32];
    let fdim = cfg.feat_dim() as u32;
    let hk = head_kind_to_u8(cfg.head.kind);
    let na = cfg.head.sanitized_classes() as u32;
    let k_reg = cfg.head.sanitized_reg_dim() as u32;
    let has_ad = if cfg.bank_has_adapter(bank_idx) { 1u8 } else { 0u8 };
    let n1 = cfg.backbone.n_b1_2d as u32;
    let n2 = cfg.backbone.n_b2_3d as u32;
    let bb_n = cfg.active_blend_banks() as u32;
    let wf = required_bank_weights_floats(cfg, bank_idx) as u32;

    let mut w = BinWriter::new(&mut buf);
    let _ = w.write_u32(fdim);
    let _ = w.write_u8(hk);
    let _ = w.write_u8(has_ad);
    let _ = w.write_u32(na);
    let _ = w.write_u32(k_reg);
    let _ = w.write_u32(n1);
    let _ = w.write_u32(n2);
    let _ = w.write_u32(bb_n);
    let _ = w.write_u32(wf);
    fnv1a64_bytes(&buf)
}

#[axiom_zero]
fn verify_trailing_checksum(src: &[u8]) -> Result<usize, SerdeError> {
    if src.len() < 12 {
        return Err(SerdeError::Truncated);
    }
    let payload_len = src.len() - 8;
    let tail = src.get(payload_len..src.len()).ok_or(SerdeError::Truncated)?;
    let mut cbuf = [0u8; 8];
    cbuf.copy_from_slice(tail);
    let expected = u64::from_le_bytes(cbuf);
    let actual = fnv1a64_bytes(src.get(..payload_len).ok_or(SerdeError::Truncated)?);
    if expected != actual {
        return Err(SerdeError::ChecksumMismatch);
    }
    Ok(payload_len)
}

#[axiom_zero]
fn bank_arena_range(cfg: &EngineConfig, bank_idx: usize) -> (usize, usize) {
    let ein = cfg.input.eff_in_dim();
    let base = required_input_floats(&cfg.input)
        .saturating_add(required_band0_weights_floats(&cfg.backbone, ein))
        .saturating_add(
            cfg.backbone_copies()
                .saturating_mul(required_backbone_params_floats(&cfg.backbone, ein)),
        );
    let mut b_off = 0usize;
    for bi in 0..bank_idx {
        b_off = b_off.saturating_add(required_bank_weights_floats(cfg, bi));
    }
    let start = base.saturating_add(b_off);
    let len = required_bank_weights_floats(cfg, bank_idx);
    (start, len)
}

#[axiom_zero]
impl<A: FloatArena, B: BankMetaStore> CayleyEngine<A, B> {
    /// Exact byte length required by `write_checkpoint_into` (`MCC6`).
    #[inline]
    pub fn checkpoint_byte_len(&self) -> usize {
        let nb = self.regime.num_banks();
        let af = self.arena.as_slice().len();
        MCC6_HEADER_AND_META_BASE
            .saturating_add(nb.saturating_mul(BANK_META_BYTES))
            .saturating_add(af.saturating_mul(4))
            .saturating_add(8)
    }

    /// Writes a bit-exact `MCC6` checkpoint into `dst` with 0 heap allocations (`no_std`).
    pub fn write_checkpoint_into(&self, dst: &mut [u8]) -> Result<usize, SerdeError> {
        let req_len = self.checkpoint_byte_len();
        if dst.len() < req_len {
            return Err(SerdeError::BufferTooSmall);
        }
        let nb = self.regime.num_banks();
        let arena_slice = self.arena.as_slice();
        if nb > MAX_BANKS_CAP || arena_slice.len() > MAX_ARENA_FLOATS_CAP {
            return Err(SerdeError::CapacityExceeded);
        }
        let mut w = BinWriter::new(dst);
        w.write_bytes(&MCC6_MAGIC)?;
        w.write_u16(BIN_FORMAT_VERSION)?;
        w.write_u16(0)?;
        write_engine_cfg(&mut w, &self.cfg)?;
        write_input_meta(&mut w, &self.input_meta)?;

        w.write_u32(self.regime.active_bank as u32)?;
        w.write_u32(self.regime.total_episodes as u32)?;
        w.write_u32(self.regime.bank_switches as u32)?;
        w.write_u32(self.regime.probe_eps_left as u32)?;
        w.write_f32(self.regime.probe_score_sum)?;
        w.write_u32(self.regime.probe_score_cnt as u32)?;
        w.write_u32(self.regime.probe_origin_slot as u32)?;
        w.write_f32(self.regime.last_surp)?;
        w.write_u8(domain_to_u8(self.regime.last_domain))?;
        w.write_u32(nb as u32)?;
        for bm in self.regime.banks.as_slice() {
            write_bank_meta(&mut w, bm)?;
        }

        w.write_u64(self.rng)?;
        w.write_u64(self.seu_faults_scrubbed)?;
        w.write_u32(self.last_action as u32)?;
        w.write_f32(self.last_critic_val)?;
        w.write_f32(self.pending_reward)?;
        w.write_bool(self.has_pending_step)?;
        w.write_bool(self.has_pending_reward)?;

        w.write_u32(arena_slice.len() as u32)?;
        for &v in arena_slice {
            w.write_f32(v)?;
        }
        let payload_end = w.pos;
        let chk = {
            let prefix = w.buf.get(..payload_end).ok_or(SerdeError::BufferTooSmall)?;
            fnv1a64_bytes(prefix)
        };
        w.write_u64(chk)?;
        Ok(w.pos)
    }

    /// Loads an `MCC6` checkpoint in place (`0` heap allocs, `no_std`).
    /// Validates magic, version, 64-bit FNV-1a checksum, and capacity/config compatibility BEFORE mutating `self`.
    pub fn load_checkpoint_in_place(&mut self, src: &[u8]) -> Result<(), SerdeError> {
        let payload_len = verify_trailing_checksum(src)?;
        let payload = src.get(..payload_len).ok_or(SerdeError::Truncated)?;
        let mut r = BinReader::new(payload);
        let magic = r.read_exact::<4>()?;
        if magic != MCC6_MAGIC {
            return Err(SerdeError::BadMagic);
        }
        let ver = r.read_u16()?;
        if ver != BIN_FORMAT_VERSION {
            return Err(SerdeError::UnsupportedVersion);
        }
        let _flags = r.read_u16()?;

        let loaded_cfg = read_engine_cfg(&mut r)?;
        let req_floats = required_floats(&loaded_cfg);
        let loaded_im = read_input_meta(&mut r)?;

        let active_bank = r.read_u32()? as usize;
        let total_episodes = r.read_u32()? as usize;
        let bank_switches = r.read_u32()? as usize;
        let probe_eps_left = r.read_u32()? as usize;
        let probe_score_sum = r.read_f32()?;
        let probe_score_cnt = r.read_u32()? as usize;
        let probe_origin_slot = r.read_u32()? as usize;
        let last_surp = r.read_f32()?;
        let last_domain = domain_from_u8(r.read_u8()?)?;
        let nb = r.read_u32()? as usize;

        if nb == 0 || nb > MAX_BANKS_CAP || nb != loaded_cfg.regime.sanitized_banks() {
            return Err(SerdeError::ConfigMismatch);
        }
        if !(probe_score_sum.is_finite() && last_surp.is_finite()) {
            return Err(SerdeError::ConfigMismatch);
        }
        let bank_meta_start = r.pos;
        for _ in 0..nb {
            let _ = read_bank_meta(&mut r)?;
        }

        let rng = r.read_u64()?;
        let seu_faults_scrubbed = r.read_u64()?;
        let last_action = r.read_u32()? as usize;
        let last_critic_val = r.read_f32()?;
        let pending_reward = r.read_f32()?;
        if !(last_critic_val.is_finite() && pending_reward.is_finite()) {
            return Err(SerdeError::ConfigMismatch);
        }
        let has_pending_step = r.read_bool()?;
        let has_pending_reward = r.read_bool()?;

        let arena_len = r.read_u32()? as usize;
        if arena_len != req_floats || arena_len > MAX_ARENA_FLOATS_CAP {
            return Err(SerdeError::ConfigMismatch);
        }
        let expected_end = r.pos.checked_add(arena_len.saturating_mul(4)).ok_or(SerdeError::Truncated)?;
        if expected_end != payload_len {
            return Err(SerdeError::Truncated);
        }

        // Check target storage capacity BEFORE mutating ANY field
        if self.arena.as_slice().len() < arena_len || self.regime.banks.as_slice().len() != nb {
            return Err(SerdeError::ConfigMismatch);
        }

        // Now apply verified state transactionally
        self.cfg = loaded_cfg;
        self.input_meta = loaded_im;
        self.regime.active_bank = active_bank.min(nb - 1);
        self.regime.total_episodes = total_episodes;
        self.regime.bank_switches = bank_switches;
        self.regime.probe_eps_left = probe_eps_left;
        self.regime.probe_score_sum = probe_score_sum;
        self.regime.probe_score_cnt = probe_score_cnt;
        self.regime.probe_origin_slot = probe_origin_slot.min(nb - 1);
        self.regime.last_surp = last_surp;
        self.regime.last_domain = last_domain;

        let mut mr = BinReader::new(payload);
        mr.pos = bank_meta_start;
        if let Some(bm_dst) = self.regime.banks.as_mut_slice().get_mut(..nb) {
            for slot in bm_dst.iter_mut() {
                *slot = read_bank_meta(&mut mr)?;
            }
        }

        self.rng = rng;
        self.seu_faults_scrubbed = seu_faults_scrubbed;
        self.last_action = last_action.min(loaded_cfg.head.sanitized_action_dim().saturating_sub(1));
        self.last_critic_val = last_critic_val;
        self.pending_reward = pending_reward;
        self.has_pending_step = has_pending_step;
        self.has_pending_reward = has_pending_reward;

        if let Some(a_dst) = self.arena.as_mut_slice().get_mut(..arena_len) {
            for v in a_dst.iter_mut() {
                *v = r.read_f32()?;
            }
        }
        Ok(())
    }

    /// Exact byte length required for exporting bank `bank_idx` as an `MCB6` capsule.
    #[inline]
    pub fn bank_capsule_byte_len(&self, bank_idx: usize, quant: BankQuant) -> usize {
        if bank_idx >= self.regime.num_banks() {
            return 0;
        }
        let nf = required_bank_weights_floats(&self.cfg, bank_idx);
        let elem_bytes = match quant {
            BankQuant::F32 => 4,
            BankQuant::Q14 => 2,
        };
        MCB6_HEADER_BYTES.saturating_add(nf.saturating_mul(elem_bytes)).saturating_add(8)
    }

    /// Exports one regime bank + `BankMeta` into `dst` (`MCB6`, 0 heap allocs, `no_std`).
    pub fn export_bank_into(
        &self,
        bank_idx: usize,
        quant: BankQuant,
        dst: &mut [u8],
    ) -> Result<usize, SerdeError> {
        if bank_idx >= self.regime.num_banks() {
            return Err(SerdeError::ConfigMismatch);
        }
        let req_len = self.bank_capsule_byte_len(bank_idx, quant);
        if dst.len() < req_len {
            return Err(SerdeError::BufferTooSmall);
        }
        let (start, w_len) = bank_arena_range(&self.cfg, bank_idx);
        let weights = self
            .arena
            .as_slice()
            .get(start..start + w_len)
            .ok_or(SerdeError::ConfigMismatch)?;
        let bm = self
            .regime
            .banks
            .as_slice()
            .get(bank_idx)
            .ok_or(SerdeError::ConfigMismatch)?;

        let q_scale = match quant {
            BankQuant::F32 => 1.0_f32,
            BankQuant::Q14 => {
                let mut max_abs = 0.0_f32;
                for &v in weights {
                    if !v.is_finite() {
                        return Err(SerdeError::ConfigMismatch);
                    }
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                if max_abs <= 1.99 {
                    16384.0_f32
                } else {
                    let s = total_div_f32(32767.0, max_abs, 16384.0);
                    if !s.is_normal() || s <= 1e-11 {
                        return Err(SerdeError::CapacityExceeded);
                    }
                    s
                }
            }
        };

        let mut w = BinWriter::new(dst);
        w.write_bytes(&MCB6_MAGIC)?;
        w.write_u16(BIN_FORMAT_VERSION)?;
        w.write_u8(quant as u8)?;
        w.write_u8(0)?;
        w.write_u64(bank_geometry_hash(&self.cfg, bank_idx))?;
        w.write_u32(w_len as u32)?;
        w.write_f32(q_scale)?;
        write_bank_meta(&mut w, bm)?;

        match quant {
            BankQuant::F32 => {
                for &v in weights {
                    w.write_f32(v)?;
                }
            }
            BankQuant::Q14 => {
                for &v in weights {
                    let s = total_clamp_f32(sanitize_f32(v * q_scale), -32767.0, 32767.0);
                    let qi = if s >= 0.0 { (s + 0.5) as i16 } else { (s - 0.5) as i16 };
                    w.write_i16(qi)?;
                }
            }
        }

        let payload_end = w.pos;
        let chk = {
            let prefix = w.buf.get(..payload_end).ok_or(SerdeError::BufferTooSmall)?;
            fnv1a64_bytes(prefix)
        };
        w.write_u64(chk)?;
        Ok(w.pos)
    }

    /// Imports an `MCB6` capsule into `dst_bank_idx` (`0` heap allocs, `no_std`).
    /// Verifies magic, version, checksum, geometry hash, and `q14_scale` BEFORE mutating target bank!
    pub fn import_bank_from_slice(&mut self, dst_bank_idx: usize, src: &[u8]) -> Result<(), SerdeError> {
        let nb = self.regime.num_banks();
        if dst_bank_idx >= nb {
            return Err(SerdeError::ConfigMismatch);
        }
        let payload_len = verify_trailing_checksum(src)?;
        let payload = src.get(..payload_len).ok_or(SerdeError::Truncated)?;
        let mut r = BinReader::new(payload);
        let magic = r.read_exact::<4>()?;
        if magic != MCB6_MAGIC {
            return Err(SerdeError::BadMagic);
        }
        let ver = r.read_u16()?;
        if ver != BIN_FORMAT_VERSION {
            return Err(SerdeError::UnsupportedVersion);
        }
        let quant = match r.read_u8()? {
            0 => BankQuant::F32,
            1 => BankQuant::Q14,
            _ => return Err(SerdeError::InvalidEnumTag),
        };
        let _res = r.read_u8()?;
        let geom = r.read_u64()?;
        let nf = r.read_u32()? as usize;
        let q_scale = r.read_f32()?;
        let meta = read_bank_meta(&mut r)?;

        let expected_geom = bank_geometry_hash(&self.cfg, dst_bank_idx);
        let (start, w_len) = bank_arena_range(&self.cfg, dst_bank_idx);
        if geom != expected_geom || nf != w_len {
            return Err(SerdeError::ConfigMismatch);
        }
        if matches!(quant, BankQuant::Q14) && (!q_scale.is_normal() || q_scale <= 1e-11) {
            return Err(SerdeError::ConfigMismatch);
        }
        let elem_bytes = match quant {
            BankQuant::F32 => 4,
            BankQuant::Q14 => 2,
        };
        let expected_end = r.pos.checked_add(nf.saturating_mul(elem_bytes)).ok_or(SerdeError::Truncated)?;
        if expected_end != payload_len {
            return Err(SerdeError::Truncated);
        }
        if self.arena.as_slice().len() < start.saturating_add(w_len) {
            return Err(SerdeError::ConfigMismatch);
        }

        // Write verified weights & BankMeta
        if let Some(dst_w) = self.arena.as_mut_slice().get_mut(start..start + w_len) {
            match quant {
                BankQuant::F32 => {
                    for p in dst_w.iter_mut() {
                        *p = r.read_f32()?;
                    }
                }
                BankQuant::Q14 => {
                    for p in dst_w.iter_mut() {
                        let q = r.read_i16()?;
                        *p = total_div_f32(q as f32, q_scale, 0.0);
                    }
                }
            }
        }
        if let Some(bm) = self.regime.banks.as_mut_slice().get_mut(dst_bank_idx) {
            *bm = meta;
        }
        // Reset optimizer scratchpad cleanly if restoring into currently active bank
        if self.regime.active_idx() == dst_bank_idx {
            let cfg = self.cfg;
            let mut cur = ArenaCursorMut::new(self.arena.as_mut_slice());
            let ein = cfg.input.eff_in_dim();
            let _ = crate::modular::input::InputViewMut::carve(&mut cur, &cfg.input);
            let _ = crate::modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
            for _ in 0..cfg.backbone_copies() {
                let _ = crate::modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            }
            for bi in 0..nb {
                let _ = crate::modular::heads::BankWeightsMut::carve(&mut cur, &cfg, bi);
            }
            let _ = crate::modular::backbone::BackboneGradViewMut::carve(&mut cur, &cfg.backbone, ein);
            let mut opt_head = crate::modular::heads::HeadOptScratchMut::carve(&mut cur, &cfg);
            opt_head.reset_default();
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl DynamicEngine {
    /// Serializes full engine checkpoint (`MCC6`) to a newly allocated `Vec<u8>`.
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let len = self.checkpoint_byte_len();
        let mut out = vec![0u8; len];
        let _ = self.write_checkpoint_into(&mut out);
        out
    }

    /// Reconstructs a `DynamicEngine` from verified `MCC6` checkpoint bytes.
    pub fn from_checkpoint_bytes(src: &[u8]) -> Result<Self, SerdeError> {
        let payload_len = verify_trailing_checksum(src)?;
        let payload = src.get(..payload_len).ok_or(SerdeError::Truncated)?;
        let mut r = BinReader::new(payload);
        let magic = r.read_exact::<4>()?;
        if magic != MCC6_MAGIC {
            return Err(SerdeError::BadMagic);
        }
        let ver = r.read_u16()?;
        if ver != BIN_FORMAT_VERSION {
            return Err(SerdeError::UnsupportedVersion);
        }
        let _flags = r.read_u16()?;
        let cfg = read_engine_cfg(&mut r)?;
        let mut eng = DynamicEngine::new(cfg);
        eng.load_checkpoint_in_place(src)?;
        Ok(eng)
    }

    /// Exports one regime bank (`MCB6`) as a byte vector (`BankQuant::F32` or `BankQuant::Q14`).
    pub fn export_bank_bytes(&self, bank_idx: usize, quant: BankQuant) -> Result<Vec<u8>, SerdeError> {
        let len = self.bank_capsule_byte_len(bank_idx, quant);
        if len == 0 {
            return Err(SerdeError::ConfigMismatch);
        }
        let mut out = vec![0u8; len];
        let written = self.export_bank_into(bank_idx, quant, &mut out)?;
        out.truncate(written);
        Ok(out)
    }
}
