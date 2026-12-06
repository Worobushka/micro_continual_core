// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Modular `MicroContinualCore v0.6.0` architecture (`Phase M1`):
//!
//! - Flat Slice/Arena memory model (`FloatArena`, `DynamicArena`, `StaticArena<CAP>`, `&mut [f32]`)
//!   compatible with stable Rust 2024 and `#![no_std]` (no `generic_const_exprs`).
//! - Structure-of-Arrays (SoA) recurrent bands (`Band0`, `Band1 2D`, `Band2 3D`, generalized `P1 J-XOR`)
//!   with configurable dimensions and zero ceilings (`raw_in_dim = 1..4096+`, `num_classes = 1..10000+`, `reg_dim = K`).
//! - Zero bytes of optimizer state (`v_*`) or RTRL traces stored in sleeping regime banks.
//! - Swappable readout heads (`Classifier`, `MultiReg`, `ProtoMetric`, `DualActorCritic`), `action_mask`,
//!   `CustomLoss` (`MseLoss`, `HuberLoss`, `AsymmetricScoreLoss`, `RationalMultiLabelLoss`), and pure `&self`
//!   `RolloutState` preserving causal `dx_t` for MPC rollouts and `Par6` parallel bank probing.
//! - Orthogonal static traits `FaultInjectable` and `XRayTelemetry` unified across the crate.

pub mod arena;
pub mod backbone;
pub mod config;
pub mod engine;
pub mod heads;
pub mod input;
pub mod kerr_overlay;
pub mod regime;
pub mod traits;

pub use arena::{ArenaCursorMut, ArenaCursorRef, DynamicArena, FloatArena, StaticArena};
pub use config::{
    required_all_banks_floats, required_backbone_grad_floats, required_backbone_params_floats,
    required_band0_weights_floats, required_bank_weights_floats, required_floats,
    required_input_floats, required_optimizer_scratchpad_floats, required_rollout_floats,
    required_rtrl_sens_floats, required_workspace_floats, BackboneConfig, EngineConfig,
    EngineProfile, HeadConfig, HeadKind, InputConfig, RegimeConfig, MODULAR_NUM_BANDS,
};
pub use engine::{
    ArenaEngine, CayleyEngine, DynamicEngine, DynamicRolloutState, RolloutState,
    SliceRolloutState, StaticEngine, StaticRolloutState,
};
pub use heads::{
    fill_p4_logprob_grads_masked, masked_argmax, rational_probs_p4_masked_into,
};
pub use input::{count_sketch_project, spatial_d4_project, InputMeta, InputStageKind};
pub use kerr_overlay::{CayleyBeliefState, EligibilityTraceRing, KerrEpisodicOverlay};
pub use regime::{
    BankMeta, BankMetaStore, BankSwitchOutcome, BartlettPageHinkley, DynamicBanks, FeedbackDomain,
    RegimeController, StaticBanks,
};
pub use traits::{
    participation_ratio_from_energies, AsymmetricScoreLoss, CustomLoss, FaultInjectable,
    HuberLoss, MseLoss, RationalMultiLabelLoss, SeuTarget, StepFeedback, XRaySnapshot,
    XRayTelemetry,
};
