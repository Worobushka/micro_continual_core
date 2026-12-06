// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Modular zero-alloc `CayleyEngine<A, B>` and `&self` `RolloutState<R>` (`v0.6.0` Phase M1).
//!
//! Composes the 4 orthogonal layers (`InputStage`, SoA `CayleyBackbone`, `ReadoutHead`, `RegimeController`)
//! over a single flat `FloatArena` (`DynamicArena`, `StaticArena<CAP>`, or `&mut [f32]`) with:
//! - 0 heap allocations on hot paths (and 0 heap allocations even in `StaticEngine::try_new`);
//! - 0 bytes of RMSProp moments (`v_*`) or RTRL traces in sleeping banks;
//! - Arbitrary `raw_in_dim` (direct or `Count-Sketch`), arbitrary `num_classes` (with `action_mask`),
//!   arbitrary `reg_dim = K` (`MultiReg` / `CustomLoss`), and pure `&self` `RolloutState` preserving `dx_t`;
//! - Full `FaultInjectable` and `XRayTelemetry` implementations.

use axiom_zero::{
    axiom_zero, sanitize_f32, total_clamp_f32, total_div_f32, total_div_unit_shifted_f32,
    total_get_copy, total_set,
};

use crate::algebra::{nlms_step, rational_sat_and_deriv, rmsprop_step, scrub_slice_seu};
use crate::math::{fast_dot, fast_scale, rand_unit_f32, rational_pos_and_deriv, splitmix64};
#[cfg(feature = "std")]
use crate::modular::arena::DynamicArena;
use crate::modular::arena::{ArenaCursorMut, ArenaCursorRef, FloatArena, StaticArena};
use crate::modular::backbone::{
    apply_backbone_rmsprop_soa, assemble_gated_features_soa, backward_adapter_and_rtrl_soa,
    backward_backbone_soa, backward_features_only_soa, step_backbone_recurrence_soa,
    thought_loop_twist_backward_soa, thought_loop_twist_forward_soa, BackboneGradViewMut,
    BackboneParamsMut, BackboneParamsRef, Band0WeightsMut, Band0WeightsRef, RtrlSensViewMut,
};
use crate::modular::config::{
    required_backbone_params_floats, required_bank_weights_floats, required_floats,
    required_rollout_floats, EngineConfig, HeadKind, MODULAR_NUM_BANDS, MODULAR_PT_SCALES,
};
use crate::modular::heads::{
    bank_blend_eligible, continuous_cauchy_step, fill_p4_logprob_grads_masked,
    head_backward_to_feat, head_blend_accumulate_other_bank, head_blend_backward_other_bank,
    head_forward_into, masked_argmax, rational_probs_p4_masked_into, update_bank_blending_rmsprop,
    update_classifier_head, update_multi_reg_head, update_proto_metric_head, BankWeightsMut,
    BankWeightsRef, HeadOptScratchMut,
};
use crate::modular::input::{InputMeta, InputViewMut, InputViewRef};
#[cfg(feature = "std")]
use crate::modular::regime::DynamicBanks;
use crate::modular::regime::{
    BankMeta, BankMetaStore, BankSwitchOutcome, FeedbackDomain, RegimeController,
    StaticBanks,
};
use crate::modular::traits::{
    participation_ratio_from_energies, CustomLoss, FaultInjectable, MseLoss, SeuTarget,
    StepFeedback, XRaySnapshot, XRayTelemetry,
};

/// Single-allocation heap-backed modular engine (`1` `Vec<f32>` at construction, `0` allocs on hot step).
#[cfg(feature = "std")]
pub type DynamicEngine = CayleyEngine<DynamicArena, DynamicBanks>;

/// Pure stack/static modular engine (`0` heap allocations even in constructor; `#![no_std]` ready).
pub type StaticEngine<const CAP: usize, const BANKS: usize = 4> =
    CayleyEngine<StaticArena<CAP>, StaticBanks<BANKS>>;

/// Caller-borrowed flat-slice modular engine (0 internal storage ownership).
pub type ArenaEngine<'a> = CayleyEngine<&'a mut [f32], &'a mut [BankMeta]>;

#[cfg(feature = "std")]
pub type DynamicRolloutState = RolloutState<DynamicArena>;
pub type StaticRolloutState<const CAP: usize> = RolloutState<StaticArena<CAP>>;
pub type SliceRolloutState<'a> = RolloutState<&'a mut [f32]>;

// ============================================================================
// Live Workspace & Full Arena Views (Exact Match with `required_floats`)
// ============================================================================

pub struct WorkspaceViewMut<'a> {
    pub b0_x: &'a mut [f32],
    pub b0_y: &'a mut [f32],
    pub b0_z: &'a mut [f32],
    pub b1_re: &'a mut [f32],
    pub b1_im: &'a mut [f32],
    pub b2_x: &'a mut [f32],
    pub b2_y: &'a mut [f32],
    pub b2_z: &'a mut [f32],
    pub bf_x0: &'a mut [f32],
    pub bf_x1: &'a mut [f32],
    pub bf_x2: &'a mut [f32],
    pub bf_x3: &'a mut [f32],
    pub fp_re: &'a mut [f32],
    pub fp_im: &'a mut [f32],
    pub pt_h: &'a mut [f32],
    pub pt_y: &'a mut [f32],
    pub b1_eff_re: &'a mut [f32],
    pub b1_eff_im: &'a mut [f32],
    pub b2_eff_x: &'a mut [f32],
    pub b2_eff_y: &'a mut [f32],
    pub b2_eff_z: &'a mut [f32],
    pub nl_raw: &'a mut [f32],
    pub grad_nl_raw: &'a mut [f32],
    pub norm_inv: &'a mut [f32],
    pub bf_norm_inv: &'a mut [f32],
    pub fp_norm_inv: &'a mut [f32],
    pub pt_norm_inv: &'a mut [f32],
    pub gate_val: &'a mut [f32],
    pub gate_deriv: &'a mut [f32],
    pub feat_normed: &'a mut [f32],
    pub feat_gated: &'a mut [f32],
    pub grad_feat: &'a mut [f32],
    pub grad_b1_re: &'a mut [f32],
    pub grad_b1_im: &'a mut [f32],
    pub grad_b2_x: &'a mut [f32],
    pub grad_b2_y: &'a mut [f32],
    pub grad_b2_z: &'a mut [f32],
    pub grad_bf_x0: &'a mut [f32],
    pub grad_bf_x1: &'a mut [f32],
    pub grad_bf_x2: &'a mut [f32],
    pub grad_bf_x3: &'a mut [f32],
    pub grad_fp_re: &'a mut [f32],
    pub grad_fp_im: &'a mut [f32],
    pub grad_pt_y: &'a mut [f32],
    pub g_gates: &'a mut [f32],
    pub g_adapter_b1_t: &'a mut [f32],
    pub g_adapter_b2_gx: &'a mut [f32],
    pub g_adapter_b2_gy: &'a mut [f32],
    pub g_adapter_b2_gz: &'a mut [f32],
    // Optional M2.1-A ThoughtLoop K=2 workspace (0 floats when disabled)
    pub tl_norm_inv_1: &'a mut [f32],
    pub tl_bf_norm_inv_1: &'a mut [f32],
    pub tl_fp_norm_inv_1: &'a mut [f32],
    pub tl_pt_norm_inv_1: &'a mut [f32],
    pub tl_nl_raw_1: &'a mut [f32],
    pub tl_feat_normed_1: &'a mut [f32],
    pub tl_feat_gated_1: &'a mut [f32],
    pub tl_grad_feat_1: &'a mut [f32],
    pub tl_z: &'a mut [f32],
    pub tl_dz: &'a mut [f32],
    pub tl_t1: &'a mut [f32],
    pub tl_b1_re: &'a mut [f32],
    pub tl_b1_im: &'a mut [f32],
    pub tl_d_b1_re: &'a mut [f32],
    pub tl_d_b1_im: &'a mut [f32],
    pub tl_g2x: &'a mut [f32],
    pub tl_g2y: &'a mut [f32],
    pub tl_g2z: &'a mut [f32],
    pub tl_b2_x: &'a mut [f32],
    pub tl_b2_y: &'a mut [f32],
    pub tl_b2_z: &'a mut [f32],
    pub tl_d_b2_x: &'a mut [f32],
    pub tl_d_b2_y: &'a mut [f32],
    pub tl_d_b2_z: &'a mut [f32],
    // Optional M2.1-B Cross-Bank Soft Blending workspace (0 floats when disabled)
    pub blend_other_logits: &'a mut [f32],
    pub blend_other_reg: &'a mut [f32],
    pub g_blend_actor_u: &'a mut [f32],
    pub g_blend_reg_u: &'a mut [f32],
    // Head I/O buffers (arbitrary num_classes & reg_dim)
    pub logits: &'a mut [f32],
    pub probs: &'a mut [f32],
    pub psis: &'a mut [f32],
    pub logit_errs: &'a mut [f32],
    pub reg_pred: &'a mut [f32],
    pub reg_errs: &'a mut [f32],
    // M4-A optional ContinuousActorCritic I/O & OU residual buffers (0 floats when disabled)
    pub cont_ou_state: &'a mut [f32],
    pub cont_act_raw: &'a mut [f32],
    pub cont_act_exec: &'a mut [f32],
    // RTRL sensitivities & instant backbone grads
    pub sens: RtrlSensViewMut<'a>,
    pub g_bb: BackboneGradViewMut<'a>,
    // Optional RL eligibility traces (empty slices when `enable_rl_traces == false`)
    pub e_gates: &'a mut [f32],
    pub e_adapter_b1_t: &'a mut [f32],
    pub e_adapter_b2_gx: &'a mut [f32],
    pub e_adapter_b2_gy: &'a mut [f32],
    pub e_adapter_b2_gz: &'a mut [f32],
    pub e_bb: BackboneGradViewMut<'a>,
    pub e_actor_w: &'a mut [f32],
    pub e_actor_b: &'a mut [f32],
    pub e_cont_log_sigma: &'a mut [f32],
    pub e_reg_w: &'a mut [f32],
    pub e_reg_b: &'a mut [f32],
    pub e_blend_actor_u: &'a mut [f32],
    pub e_blend_reg_u: &'a mut [f32],
}

#[axiom_zero]
impl<'a> WorkspaceViewMut<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorMut<'a>, cfg: &EngineConfig) -> Self {
        let ein = cfg.input.eff_in_dim();
        let fdim = cfg.feat_dim();
        let b0_s = cfg.backbone.active_b0_slots();
        let n1 = cfg.backbone.n_b1_2d;
        let n2 = cfg.backbone.n_b2_3d;
        let nf = cfg.backbone.active_bf_slots();
        let bf_norm_f = if nf > 0 { 1 } else { 0 };
        let fps = cfg.backbone.fp_slots();
        let fp_norm_f = if fps > 0 { 1 } else { 0 };
        let pt_c = cfg.backbone.active_pt_channels();
        let pt_h_len = pt_c.saturating_mul(MODULAR_PT_SCALES);
        let pt_norm_f = if pt_c > 0 { 1 } else { 0 };
        let nl = cfg.backbone.nl_dim();
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        let ad = cfg.backbone.enable_bank_rotor_adapter;
        let ad1 = if ad { n1 } else { 0 };
        let ad2 = if ad { n2 } else { 0 };
        let rl = cfg.head.enable_rl_traces;

        let b0_x = cur.take(b0_s);
        let b0_y = cur.take(b0_s);
        let b0_z = cur.take(b0_s);
        let b1_re = cur.take(n1);
        let b1_im = cur.take(n1);
        let b2_x = cur.take(n2);
        let b2_y = cur.take(n2);
        let b2_z = cur.take(n2);
        let bf_x0 = cur.take(nf);
        let bf_x1 = cur.take(nf);
        let bf_x2 = cur.take(nf);
        let bf_x3 = cur.take(nf);
        let fp_re = cur.take(fps);
        let fp_im = cur.take(fps);
        let pt_h = cur.take(pt_h_len);
        let pt_y = cur.take(pt_c);
        let b1_eff_re = cur.take(ad1);
        let b1_eff_im = cur.take(ad1);
        let b2_eff_x = cur.take(ad2);
        let b2_eff_y = cur.take(ad2);
        let b2_eff_z = cur.take(ad2);
        let nl_raw = cur.take(nl);
        let grad_nl_raw = cur.take(nl);
        let norm_inv = cur.take(MODULAR_NUM_BANDS);
        let bf_norm_inv = cur.take(bf_norm_f);
        let fp_norm_inv = cur.take(fp_norm_f);
        let pt_norm_inv = cur.take(pt_norm_f);
        let gate_val = cur.take(MODULAR_NUM_BANDS);
        let gate_deriv = cur.take(MODULAR_NUM_BANDS);
        let feat_normed = cur.take(fdim);
        let feat_gated = cur.take(fdim);
        let grad_feat = cur.take(fdim);
        let grad_b1_re = cur.take(n1);
        let grad_b1_im = cur.take(n1);
        let grad_b2_x = cur.take(n2);
        let grad_b2_y = cur.take(n2);
        let grad_b2_z = cur.take(n2);
        let grad_bf_x0 = cur.take(nf);
        let grad_bf_x1 = cur.take(nf);
        let grad_bf_x2 = cur.take(nf);
        let grad_bf_x3 = cur.take(nf);
        let grad_fp_re = cur.take(fps);
        let grad_fp_im = cur.take(fps);
        let grad_pt_y = cur.take(pt_c);
        let g_gates = cur.take(MODULAR_NUM_BANDS);
        let g_adapter_b1_t = cur.take(ad1);
        let g_adapter_b2_gx = cur.take(ad2);
        let g_adapter_b2_gy = cur.take(ad2);
        let g_adapter_b2_gz = cur.take(ad2);

        let tl_r = cfg.backbone.active_thought_rank();
        let tl_on = tl_r > 0;
        let tl_norm_inv_1 = cur.take(if tl_on { MODULAR_NUM_BANDS } else { 0 });
        let tl_bf_norm_inv_1 = cur.take(if tl_on { bf_norm_f } else { 0 });
        let tl_fp_norm_inv_1 = cur.take(if tl_on { fp_norm_f } else { 0 });
        let tl_pt_norm_inv_1 = cur.take(if tl_on { pt_norm_f } else { 0 });
        let tl_nl_raw_1 = cur.take(if tl_on { nl } else { 0 });
        let tl_feat_normed_1 = cur.take(if tl_on { fdim } else { 0 });
        let tl_feat_gated_1 = cur.take(if tl_on { fdim } else { 0 });
        let tl_grad_feat_1 = cur.take(if tl_on { fdim } else { 0 });
        let tl_z = cur.take(tl_r);
        let tl_dz = cur.take(tl_r);
        let tl_n1 = if tl_on { n1 } else { 0 };
        let tl_n2 = if tl_on { n2 } else { 0 };
        let tl_t1 = cur.take(tl_n1);
        let tl_b1_re = cur.take(tl_n1);
        let tl_b1_im = cur.take(tl_n1);
        let tl_d_b1_re = cur.take(tl_n1);
        let tl_d_b1_im = cur.take(tl_n1);
        let tl_g2x = cur.take(tl_n2);
        let tl_g2y = cur.take(tl_n2);
        let tl_g2z = cur.take(tl_n2);
        let tl_b2_x = cur.take(tl_n2);
        let tl_b2_y = cur.take(tl_n2);
        let tl_b2_z = cur.take(tl_n2);
        let tl_d_b2_x = cur.take(tl_n2);
        let tl_d_b2_y = cur.take(tl_n2);
        let tl_d_b2_z = cur.take(tl_n2);

        let bb_n = cfg.active_blend_banks();
        let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };
        let blend_other_logits = cur.take(if ba > 0 { bb_n.saturating_mul(na) } else { 0 });
        let blend_other_reg = cur.take(if br > 0 { bb_n.saturating_mul(k_reg) } else { 0 });
        let g_blend_actor_u = cur.take(ba);
        let g_blend_reg_u = cur.take(br);

        let logits = cur.take(na);
        let probs = cur.take(na);
        let psis = cur.take(na);
        let logit_errs = cur.take(na);
        let reg_pred = cur.take(k_reg);
        let reg_errs = cur.take(k_reg);
        let cont_n = if cfg.head.kind.has_continuous_actor() { na } else { 0 };
        let cont_ou_state = cur.take(cont_n);
        let cont_act_raw = cur.take(cont_n);
        let cont_act_exec = cur.take(cont_n);

        let sens = RtrlSensViewMut::carve(cur, &cfg.backbone, ein);
        let g_bb = BackboneGradViewMut::carve(cur, &cfg.backbone, ein);

        let e_gates = cur.take(if rl { MODULAR_NUM_BANDS } else { 0 });
        let e_adapter_b1_t = cur.take(if rl { ad1 } else { 0 });
        let e_adapter_b2_gx = cur.take(if rl { ad2 } else { 0 });
        let e_adapter_b2_gy = cur.take(if rl { ad2 } else { 0 });
        let e_adapter_b2_gz = cur.take(if rl { ad2 } else { 0 });
        let e_bb = if rl {
            BackboneGradViewMut::carve(cur, &cfg.backbone, ein)
        } else {
            let empty_bb = crate::modular::config::BackboneConfig {
                use_band0: false,
                n_b0: 0,
                n_b1_2d: 0,
                n_b2_3d: 0,
                n_nl_pairs: 0,
                shared_backbone: true,
                enable_selectivity: false,
                enable_local_feedback: false,
                enable_j_xor: false,
                enable_bank_rotor_adapter: false,
                enable_finsler_diode: false,
                enable_kerr_overlay: false,
                enable_fractional_od_band: false,
                n_frac_od_slots: 0,
                freeze_frac_gates: false,
                init_frac_u: [0.0, 0.0],
                enable_thought_loop: false,
                thought_loop_rank: 0,
                enable_frac_cayley_powers: false,
                n_frac_power_triads: 0,
                frac_power_same_power_ctrl: false,
                enable_powerlaw_tail: false,
                n_powerlaw_channels: 0,
                freeze_powerlaw_beta: false,
                min_alpha_sq: 0.0,
                unitary_limit: false,
                exact_inv_sqrt: false,
                rtrl_lr: 0.0,
                weight_decay: 0.0,
            };
            BackboneGradViewMut::carve(cur, &empty_bb, 0)
        };
        let e_actor_w = cur.take(if rl && cfg.head.kind.has_actor_linear() { na.saturating_mul(fdim) } else { 0 });
        let e_actor_b = cur.take(if rl && cfg.head.kind.has_actor_linear() { na } else { 0 });
        let e_cont_log_sigma = cur.take(if rl && cfg.head.kind.has_continuous_actor() { na } else { 0 });
        let e_reg_w = cur.take(if rl && cfg.head.kind.has_reg() { k_reg.saturating_mul(fdim) } else { 0 });
        let e_reg_b = cur.take(if rl && cfg.head.kind.has_reg() { k_reg } else { 0 });
        let e_blend_actor_u = cur.take(if rl { ba } else { 0 });
        let e_blend_reg_u = cur.take(if rl { br } else { 0 });

        Self {
            b0_x,
            b0_y,
            b0_z,
            b1_re,
            b1_im,
            b2_x,
            b2_y,
            b2_z,
            bf_x0,
            bf_x1,
            bf_x2,
            bf_x3,
            fp_re,
            fp_im,
            pt_h,
            pt_y,
            b1_eff_re,
            b1_eff_im,
            b2_eff_x,
            b2_eff_y,
            b2_eff_z,
            nl_raw,
            grad_nl_raw,
            norm_inv,
            bf_norm_inv,
            fp_norm_inv,
            pt_norm_inv,
            gate_val,
            gate_deriv,
            feat_normed,
            feat_gated,
            grad_feat,
            grad_b1_re,
            grad_b1_im,
            grad_b2_x,
            grad_b2_y,
            grad_b2_z,
            grad_bf_x0,
            grad_bf_x1,
            grad_bf_x2,
            grad_bf_x3,
            grad_fp_re,
            grad_fp_im,
            grad_pt_y,
            g_gates,
            g_adapter_b1_t,
            g_adapter_b2_gx,
            g_adapter_b2_gy,
            g_adapter_b2_gz,
            tl_norm_inv_1,
            tl_bf_norm_inv_1,
            tl_fp_norm_inv_1,
            tl_pt_norm_inv_1,
            tl_nl_raw_1,
            tl_feat_normed_1,
            tl_feat_gated_1,
            tl_grad_feat_1,
            tl_z,
            tl_dz,
            tl_t1,
            tl_b1_re,
            tl_b1_im,
            tl_d_b1_re,
            tl_d_b1_im,
            tl_g2x,
            tl_g2y,
            tl_g2z,
            tl_b2_x,
            tl_b2_y,
            tl_b2_z,
            tl_d_b2_x,
            tl_d_b2_y,
            tl_d_b2_z,
            blend_other_logits,
            blend_other_reg,
            g_blend_actor_u,
            g_blend_reg_u,
            logits,
            probs,
            psis,
            logit_errs,
            reg_pred,
            reg_errs,
            cont_ou_state,
            cont_act_raw,
            cont_act_exec,
            sens,
            g_bb,
            e_gates,
            e_adapter_b1_t,
            e_adapter_b2_gx,
            e_adapter_b2_gy,
            e_adapter_b2_gz,
            e_bb,
            e_actor_w,
            e_actor_b,
            e_cont_log_sigma,
            e_reg_w,
            e_reg_b,
            e_blend_actor_u,
            e_blend_reg_u,
        }
    }

    pub fn clear_state_and_traces(&mut self) {
        self.b0_x.fill(0.0);
        self.b0_y.fill(0.0);
        self.b0_z.fill(0.0);
        self.b1_re.fill(0.0);
        self.b1_im.fill(0.0);
        self.b2_x.fill(0.0);
        self.b2_y.fill(0.0);
        self.b2_z.fill(0.0);
        self.bf_x0.fill(0.0);
        self.bf_x1.fill(0.0);
        self.bf_x2.fill(0.0);
        self.bf_x3.fill(0.0);
        self.fp_re.fill(0.0);
        self.fp_im.fill(0.0);
        self.pt_h.fill(0.0);
        self.pt_y.fill(0.0);
        self.nl_raw.fill(0.0);
        self.grad_nl_raw.fill(0.0);
        self.norm_inv.fill(1.0);
        self.bf_norm_inv.fill(1.0);
        self.fp_norm_inv.fill(1.0);
        self.pt_norm_inv.fill(1.0);
        self.gate_val.fill(0.5);
        self.gate_deriv.fill(0.0);
        self.sens.clear();
        self.g_adapter_b1_t.fill(0.0);
        self.g_adapter_b2_gx.fill(0.0);
        self.g_adapter_b2_gy.fill(0.0);
        self.g_adapter_b2_gz.fill(0.0);
        self.g_blend_actor_u.fill(0.0);
        self.g_blend_reg_u.fill(0.0);
        self.e_gates.fill(0.0);
        self.e_adapter_b1_t.fill(0.0);
        self.e_adapter_b2_gx.fill(0.0);
        self.e_adapter_b2_gy.fill(0.0);
        self.e_adapter_b2_gz.fill(0.0);
        self.e_bb.fill(0.0);
        self.e_actor_w.fill(0.0);
        self.e_actor_b.fill(0.0);
        self.e_cont_log_sigma.fill(0.0);
        self.cont_ou_state.fill(0.0);
        self.cont_act_raw.fill(0.0);
        self.cont_act_exec.fill(0.0);
        self.e_reg_w.fill(0.0);
        self.e_reg_b.fill(0.0);
        self.e_blend_actor_u.fill(0.0);
        self.e_blend_reg_u.fill(0.0);
    }

    pub fn decay_eligibility(&mut self, decay: f32) {
        if decay <= 1e-6 {
            self.e_gates.fill(0.0);
            self.e_adapter_b1_t.fill(0.0);
            self.e_adapter_b2_gx.fill(0.0);
            self.e_adapter_b2_gy.fill(0.0);
            self.e_adapter_b2_gz.fill(0.0);
            self.e_bb.fill(0.0);
            self.e_actor_w.fill(0.0);
            self.e_actor_b.fill(0.0);
            self.e_cont_log_sigma.fill(0.0);
            self.e_reg_w.fill(0.0);
            self.e_reg_b.fill(0.0);
            self.e_blend_actor_u.fill(0.0);
            self.e_blend_reg_u.fill(0.0);
            return;
        }
        fast_scale(self.e_gates, decay);
        fast_scale(self.e_adapter_b1_t, decay);
        fast_scale(self.e_adapter_b2_gx, decay);
        fast_scale(self.e_adapter_b2_gy, decay);
        fast_scale(self.e_adapter_b2_gz, decay);
        self.e_bb.scale(decay);
        fast_scale(self.e_actor_w, decay);
        fast_scale(self.e_actor_b, decay);
        fast_scale(self.e_cont_log_sigma, decay);
        fast_scale(self.e_reg_w, decay);
        fast_scale(self.e_reg_b, decay);
        fast_scale(self.e_blend_actor_u, decay);
        fast_scale(self.e_blend_reg_u, decay);
    }

    /// Scrubs 100% of every slice inside `WorkspaceViewMut` (`C5` + `M-1` fix: zero surviving NaNs anywhere,
    /// and thresholds strictly above operational clamps so `seu_guard = true` never false-positive wipes healthy steps!).
    pub fn scrub_seu(&mut self) -> u64 {
        self.scrub_seu_for(false)
    }

    pub fn scrub_seu_for(&mut self, allow_neg_probs: bool) -> u64 {
        let mut f = 0u64;
        f = f.saturating_add(scrub_slice_seu(self.b0_x, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b0_y, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b0_z, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_re, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_im, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_x, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_y, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_z, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_x0, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_x1, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_x2, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_x3, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.fp_re, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.fp_im, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.pt_h, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.pt_y, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_eff_re, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b1_eff_im, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_eff_x, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_eff_y, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.b2_eff_z, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.nl_raw, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_nl_raw, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.norm_inv, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.bf_norm_inv, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.fp_norm_inv, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.pt_norm_inv, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.gate_val, 16.0, 0.5));
        f = f.saturating_add(scrub_slice_seu(self.gate_deriv, 16.0, 0.5));
        f = f.saturating_add(scrub_slice_seu(self.feat_normed, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.feat_gated, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_feat, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_b1_re, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_b1_im, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_b2_x, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_b2_y, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_b2_z, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_bf_x0, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_bf_x1, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_bf_x2, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_bf_x3, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_fp_re, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_fp_im, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.grad_pt_y, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_gates, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_adapter_b1_t, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_adapter_b2_gx, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_adapter_b2_gy, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_adapter_b2_gz, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_norm_inv_1, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_bf_norm_inv_1, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_fp_norm_inv_1, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_pt_norm_inv_1, 256.0, 1.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_nl_raw_1, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_feat_normed_1, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_feat_gated_1, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_grad_feat_1, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_z, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_dz, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_t1, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_b1_re, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_b1_im, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_d_b1_re, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_d_b1_im, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_g2x, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_g2y, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_g2z, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_b2_x, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_b2_y, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_b2_z, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_d_b2_x, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_d_b2_y, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.tl_d_b2_z, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.blend_other_logits, 256.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.blend_other_reg, 1e6, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_blend_actor_u, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.g_blend_reg_u, 1024.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.logits, 256.0, 0.0));
        let min_prob = if allow_neg_probs { -2.0_f32 } else { 0.0_f32 };
        for v in self.probs.iter_mut() {
            if !v.is_finite() || *v < min_prob || *v > 2.0 {
                *v = 0.0;
                f = f.saturating_add(1);
            }
        }
        f = f.saturating_add(scrub_slice_seu(self.psis, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.logit_errs, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.reg_pred, 1e6, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.reg_errs, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.cont_ou_state, 4.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.cont_act_raw, 32.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.cont_act_exec, 2.0, 0.0));
        f = f.saturating_add(self.sens.scrub_seu());
        f = f.saturating_add(self.g_bb.scrub_seu(1024.0, 0.0, false));
        f = f.saturating_add(scrub_slice_seu(self.e_gates, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_adapter_b1_t, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_adapter_b2_gx, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_adapter_b2_gy, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_adapter_b2_gz, 64.0, 0.0));
        f = f.saturating_add(self.e_bb.scrub_seu(64.0, 0.0, false));
        f = f.saturating_add(scrub_slice_seu(self.e_actor_w, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_actor_b, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_cont_log_sigma, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_reg_w, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_reg_b, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_blend_actor_u, 64.0, 0.0));
        f = f.saturating_add(scrub_slice_seu(self.e_blend_reg_u, 64.0, 0.0));
        f
    }
}

/// Read-only view of the live workspace slices needed by `begin_rollout`, `XRayTelemetry`, and output getters.
pub struct WorkspaceViewRef<'a> {
    pub b0_x: &'a [f32],
    pub b0_y: &'a [f32],
    pub b0_z: &'a [f32],
    pub b1_re: &'a [f32],
    pub b1_im: &'a [f32],
    pub b2_x: &'a [f32],
    pub b2_y: &'a [f32],
    pub b2_z: &'a [f32],
    pub bf_x0: &'a [f32],
    pub bf_x1: &'a [f32],
    pub bf_x2: &'a [f32],
    pub bf_x3: &'a [f32],
    pub fp_re: &'a [f32],
    pub fp_im: &'a [f32],
    pub pt_h: &'a [f32],
    pub pt_y: &'a [f32],
    pub nl_raw: &'a [f32],
    pub norm_inv: &'a [f32],
    pub gate_val: &'a [f32],
    pub feat_normed: &'a [f32],
    pub feat_gated: &'a [f32],
    pub logits: &'a [f32],
    pub probs: &'a [f32],
    pub psis: &'a [f32],
    pub reg_pred: &'a [f32],
    pub cont_act_exec: &'a [f32],
}

#[axiom_zero]
impl<'a> WorkspaceViewRef<'a> {
    #[inline]
    pub fn carve(cur: &mut ArenaCursorRef<'a>, cfg: &EngineConfig) -> Self {
        let fdim = cfg.feat_dim();
        let b0_s = cfg.backbone.active_b0_slots();
        let n1 = cfg.backbone.n_b1_2d;
        let n2 = cfg.backbone.n_b2_3d;
        let nf = cfg.backbone.active_bf_slots();
        let bf_norm_f = if nf > 0 { 1 } else { 0 };
        let fps = cfg.backbone.fp_slots();
        let fp_norm_f = if fps > 0 { 1 } else { 0 };
        let pt_c = cfg.backbone.active_pt_channels();
        let pt_h_len = pt_c.saturating_mul(MODULAR_PT_SCALES);
        let pt_norm_f = if pt_c > 0 { 1 } else { 0 };
        let nl = cfg.backbone.nl_dim();
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        let ad = cfg.backbone.enable_bank_rotor_adapter;
        let ad1 = if ad { n1 } else { 0 };
        let ad2 = if ad { n2 } else { 0 };

        let b0_x = cur.take(b0_s);
        let b0_y = cur.take(b0_s);
        let b0_z = cur.take(b0_s);
        let b1_re = cur.take(n1);
        let b1_im = cur.take(n1);
        let b2_x = cur.take(n2);
        let b2_y = cur.take(n2);
        let b2_z = cur.take(n2);
        let bf_x0 = cur.take(nf);
        let bf_x1 = cur.take(nf);
        let bf_x2 = cur.take(nf);
        let bf_x3 = cur.take(nf);
        let fp_re = cur.take(fps);
        let fp_im = cur.take(fps);
        let pt_h = cur.take(pt_h_len);
        let pt_y = cur.take(pt_c);
        cur.skip(ad1 * 2 + ad2 * 3); // b1_eff_*, b2_eff_*
        let nl_raw = cur.take(nl);
        cur.skip(nl); // grad_nl_raw
        let norm_inv = cur.take(MODULAR_NUM_BANDS);
        cur.skip(bf_norm_f + fp_norm_f + pt_norm_f); // bf/fp/pt_norm_inv
        let gate_val = cur.take(MODULAR_NUM_BANDS);
        cur.skip(MODULAR_NUM_BANDS); // gate_deriv
        let feat_normed = cur.take(fdim);
        let feat_gated = cur.take(fdim);
        cur.skip(fdim + n1 * 2 + n2 * 3 + nf * 4 + fps * 2 + pt_c + MODULAR_NUM_BANDS + ad1 + ad2 * 3); // grad_feat, grad_b1/b2/bf/fp/pt, g_gates, g_adapter_*
        let tl_r = cfg.backbone.active_thought_rank();
        let tl_ws = if tl_r > 0 {
            MODULAR_NUM_BANDS + bf_norm_f + fp_norm_f + pt_norm_f + nl + fdim * 3 + tl_r * 2 + n1 * 5 + n2 * 9
        } else {
            0
        };
        let bb_n = cfg.active_blend_banks();
        let ba = if bb_n > 0 && cfg.head.kind.has_actor_linear() { bb_n } else { 0 };
        let br = if bb_n > 0 && cfg.head.kind.has_reg() { bb_n } else { 0 };
        let blend_ws = if bb_n > 0 {
            let ol = if ba > 0 { bb_n.saturating_mul(na) } else { 0 };
            let or = if br > 0 { bb_n.saturating_mul(k_reg) } else { 0 };
            ol + or + ba + br
        } else {
            0
        };
        cur.skip(tl_ws + blend_ws);
        let logits = cur.take(na);
        let probs = cur.take(na);
        let psis = cur.take(na);
        cur.skip(na); // logit_errs
        let reg_pred = cur.take(k_reg);
        cur.skip(k_reg); // reg_errs
        let cont_n = if cfg.head.kind.has_continuous_actor() { na } else { 0 };
        cur.skip(cont_n * 2); // cont_ou_state, cont_act_raw
        let cont_act_exec = cur.take(cont_n);

        Self {
            b0_x,
            b0_y,
            b0_z,
            b1_re,
            b1_im,
            b2_x,
            b2_y,
            b2_z,
            bf_x0,
            bf_x1,
            bf_x2,
            bf_x3,
            fp_re,
            fp_im,
            pt_h,
            pt_y,
            nl_raw,
            norm_inv,
            gate_val,
            feat_normed,
            feat_gated,
            logits,
            probs,
            psis,
            reg_pred,
            cont_act_exec,
        }
    }
}

struct ArenaPartsMut<'a> {
    input: InputViewMut<'a>,
    band0: Band0WeightsMut<'a>,
    bb_active: BackboneParamsMut<'a>,
    pre_banks: &'a [f32],
    bank_active: BankWeightsMut<'a>,
    post_banks: &'a [f32],
    opt_bb: BackboneGradViewMut<'a>,
    opt_head: HeadOptScratchMut<'a>,
    ws: WorkspaceViewMut<'a>,
    cursor_ok: bool,
    consumed: usize,
}

struct ArenaPartsRef<'a> {
    input: InputViewRef<'a>,
    band0: Band0WeightsRef<'a>,
    bb_active: BackboneParamsRef<'a>,
    pre_banks: &'a [f32],
    bank_active: BankWeightsRef<'a>,
    post_banks: &'a [f32],
    ws: WorkspaceViewRef<'a>,
}

/// Carves a read-only view of sleeping bank `b != active` from the disjoint `pre_banks` / `post_banks` arena slices.
#[axiom_zero]
#[inline]
fn carve_other_bank_ref<'a>(
    pre_banks: &'a [f32],
    post_banks: &'a [f32],
    cfg: &EngineConfig,
    active: usize,
    b: usize,
) -> Option<BankWeightsRef<'a>> {
    if b == active {
        return Option::default();
    }
    if b < active {
        let mut off = 0usize;
        for i in 0..b {
            off = off.saturating_add(required_bank_weights_floats(cfg, i));
        }
        let mut cur = ArenaCursorRef::new(pre_banks);
        cur.skip(off);
        Some(BankWeightsRef::carve(&mut cur, cfg, b))
    } else {
        let mut off = 0usize;
        for i in (active + 1)..b {
            off = off.saturating_add(required_bank_weights_floats(cfg, i));
        }
        let mut cur = ArenaCursorRef::new(post_banks);
        cur.skip(off);
        Some(BankWeightsRef::carve(&mut cur, cfg, b))
    }
}

#[axiom_zero]
#[inline]
fn carve_parts_mut<'a>(
    buf: &'a mut [f32],
    cfg: &EngineConfig,
    active_bank: usize,
) -> ArenaPartsMut<'a> {
    let ein = cfg.input.eff_in_dim();
    let nb = cfg.regime.sanitized_banks();
    let active = active_bank.min(nb.saturating_sub(1));
    let bb_copies = cfg.backbone_copies();
    let bb_idx = if cfg.backbone.shared_backbone { 0 } else { active };
    let bb_each = required_backbone_params_floats(&cfg.backbone, ein);

    let mut cur = ArenaCursorMut::new(buf);
    let input = InputViewMut::carve(&mut cur, &cfg.input);
    let band0 = Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);

    // Backbone active copy
    cur.skip(bb_idx.saturating_mul(bb_each));
    let bb_active = BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
    cur.skip(bb_copies.saturating_sub(bb_idx + 1).saturating_mul(bb_each));

    // Active regime bank weights (keeping sleeping banks disjoint as read-only slices for M2.1-B blending!)
    let mut pre_bank = 0usize;
    for bi in 0..active {
        pre_bank = pre_bank.saturating_add(required_bank_weights_floats(cfg, bi));
    }
    let pre_banks: &'a [f32] = cur.take(pre_bank);
    let bank_active = BankWeightsMut::carve(&mut cur, cfg, active);
    let mut post_bank = 0usize;
    for bi in (active + 1)..nb {
        post_bank = post_bank.saturating_add(required_bank_weights_floats(cfg, bi));
    }
    let post_banks: &'a [f32] = cur.take(post_bank);

    // Single shared optimizer scratchpad
    let opt_bb = BackboneGradViewMut::carve(&mut cur, &cfg.backbone, ein);
    let opt_head = HeadOptScratchMut::carve(&mut cur, cfg);

    // Single shared workspace
    let ws = WorkspaceViewMut::carve(&mut cur, cfg);

    let consumed = cur.consumed();
    let cursor_ok = cur.is_ok();
    ArenaPartsMut {
        input,
        band0,
        bb_active,
        pre_banks,
        bank_active,
        post_banks,
        opt_bb,
        opt_head,
        ws,
        cursor_ok,
        consumed,
    }
}

#[axiom_zero]
#[inline]
fn carve_parts_ref<'a>(
    buf: &'a [f32],
    cfg: &EngineConfig,
    bank_idx: usize,
) -> ArenaPartsRef<'a> {
    let ein = cfg.input.eff_in_dim();
    let nb = cfg.regime.sanitized_banks();
    let active = bank_idx.min(nb.saturating_sub(1));
    let bb_copies = cfg.backbone_copies();
    let bb_idx = if cfg.backbone.shared_backbone { 0 } else { active };
    let bb_each = required_backbone_params_floats(&cfg.backbone, ein);

    let mut cur = ArenaCursorRef::new(buf);
    let input = InputViewRef::carve(&mut cur, &cfg.input);
    let band0 = Band0WeightsRef::carve(&mut cur, &cfg.backbone, ein);

    cur.skip(bb_idx.saturating_mul(bb_each));
    let bb_active = BackboneParamsRef::carve(&mut cur, &cfg.backbone, ein);
    cur.skip(bb_copies.saturating_sub(bb_idx + 1).saturating_mul(bb_each));

    let mut pre_bank = 0usize;
    for bi in 0..active {
        pre_bank = pre_bank.saturating_add(required_bank_weights_floats(cfg, bi));
    }
    let pre_banks = cur.take(pre_bank);
    let bank_active = BankWeightsRef::carve(&mut cur, cfg, active);
    let mut post_bank = 0usize;
    for bi in (active + 1)..nb {
        post_bank = post_bank.saturating_add(required_bank_weights_floats(cfg, bi));
    }
    let post_banks = cur.take(post_bank);

    // Skip single shared optimizer scratchpad
    cur.skip(crate::modular::config::required_optimizer_scratchpad_floats(cfg));
    let ws = WorkspaceViewRef::carve(&mut cur, cfg);

    ArenaPartsRef {
        input,
        band0,
        bb_active,
        pre_banks,
        bank_active,
        post_banks,
        ws,
    }
}

// ============================================================================
// Pure `&self` RolloutState (MPC / Read-Only Evaluation with Honest `dx_t`)
// ============================================================================

/// Standalone rollout state carved from a flat `FloatArena` (`DynamicArena`, `StaticArena<CAP>`, or `&mut [f32]`).
/// Copies live `b0/b1/b2` AND `prev_norm` / `has_prev` on `begin_rollout` so branched MPC rollouts
/// compute exact causal velocities `dx_t` on the very first step with zero mutation of `&self`.
#[derive(Clone)]
pub struct RolloutState<R: FloatArena> {
    pub cfg: EngineConfig,
    pub arena: R,
    pub has_prev: bool,
}

#[cfg(feature = "std")]
impl RolloutState<DynamicArena> {
    pub fn new(cfg: EngineConfig) -> Self {
        let len = required_rollout_floats(&cfg);
        Self {
            cfg,
            arena: DynamicArena::new_zeroed(len),
            has_prev: false,
        }
    }
}

impl<const CAP: usize> RolloutState<StaticArena<CAP>> {
    pub fn try_new(cfg: EngineConfig) -> Option<Self> {
        let len = required_rollout_floats(&cfg);
        if len > CAP {
            return None;
        }
        Some(Self {
            cfg,
            arena: StaticArena::new_zeroed(len),
            has_prev: false,
        })
    }
}

impl<'a> RolloutState<&'a mut [f32]> {
    pub fn from_slice(cfg: EngineConfig, buf: &'a mut [f32]) -> Option<Self> {
        let len = required_rollout_floats(&cfg);
        if buf.len() < len {
            return None;
        }
        if let Some(sub) = buf.get_mut(..len) {
            sub.fill(0.0);
        }
        Some(Self {
            cfg,
            arena: buf,
            has_prev: false,
        })
    }
}

struct RolloutViewsMut<'a> {
    prev_norm: &'a mut [f32],
    sketch_buf: &'a mut [f32],
    eff_x: &'a mut [f32],
    b0_x: &'a mut [f32],
    b0_y: &'a mut [f32],
    b0_z: &'a mut [f32],
    b1_re: &'a mut [f32],
    b1_im: &'a mut [f32],
    b2_x: &'a mut [f32],
    b2_y: &'a mut [f32],
    b2_z: &'a mut [f32],
    bf_x0: &'a mut [f32],
    bf_x1: &'a mut [f32],
    bf_x2: &'a mut [f32],
    bf_x3: &'a mut [f32],
    fp_re: &'a mut [f32],
    fp_im: &'a mut [f32],
    pt_h: &'a mut [f32],
    pt_y: &'a mut [f32],
    b1_eff_re: &'a mut [f32],
    b1_eff_im: &'a mut [f32],
    b2_eff_x: &'a mut [f32],
    b2_eff_y: &'a mut [f32],
    b2_eff_z: &'a mut [f32],
    nl_raw: &'a mut [f32],
    tl_b1_re: &'a mut [f32],
    tl_b1_im: &'a mut [f32],
    tl_b2_x: &'a mut [f32],
    tl_b2_y: &'a mut [f32],
    tl_b2_z: &'a mut [f32],
    tl_feat_normed_1: &'a mut [f32],
    tl_feat_gated_1: &'a mut [f32],
    feat_normed: &'a mut [f32],
    feat_gated: &'a mut [f32],
}

#[axiom_zero]
impl<'a> RolloutViewsMut<'a> {
    #[inline]
    fn carve(cur: &mut ArenaCursorMut<'a>, cfg: &EngineConfig) -> Self {
        let cd = cfg.input.cond_dim();
        let sk = if cfg.input.sketch_active() || cfg.input.spatial_active() { cd } else { 0 };
        let ein = cfg.input.eff_in_dim();
        let b0_s = cfg.backbone.active_b0_slots();
        let n1 = cfg.backbone.n_b1_2d;
        let n2 = cfg.backbone.n_b2_3d;
        let nf = cfg.backbone.active_bf_slots();
        let fps = cfg.backbone.fp_slots();
        let pt_c = cfg.backbone.active_pt_channels();
        let pt_h_len = pt_c.saturating_mul(MODULAR_PT_SCALES);
        let ad = cfg.backbone.enable_bank_rotor_adapter;
        let ad1 = if ad { n1 } else { 0 };
        let ad2 = if ad { n2 } else { 0 };
        let nl = cfg.backbone.nl_dim();
        let fdim = cfg.feat_dim();
        let tl_on = cfg.backbone.active_thought_rank() > 0;
        let tl_n1 = if tl_on { n1 } else { 0 };
        let tl_n2 = if tl_on { n2 } else { 0 };
        let tl_fd = if tl_on { fdim } else { 0 };

        Self {
            prev_norm: cur.take(cd),
            sketch_buf: cur.take(sk),
            eff_x: cur.take(ein),
            b0_x: cur.take(b0_s),
            b0_y: cur.take(b0_s),
            b0_z: cur.take(b0_s),
            b1_re: cur.take(n1),
            b1_im: cur.take(n1),
            b2_x: cur.take(n2),
            b2_y: cur.take(n2),
            b2_z: cur.take(n2),
            bf_x0: cur.take(nf),
            bf_x1: cur.take(nf),
            bf_x2: cur.take(nf),
            bf_x3: cur.take(nf),
            fp_re: cur.take(fps),
            fp_im: cur.take(fps),
            pt_h: cur.take(pt_h_len),
            pt_y: cur.take(pt_c),
            b1_eff_re: cur.take(ad1),
            b1_eff_im: cur.take(ad1),
            b2_eff_x: cur.take(ad2),
            b2_eff_y: cur.take(ad2),
            b2_eff_z: cur.take(ad2),
            nl_raw: cur.take(nl),
            tl_b1_re: cur.take(tl_n1),
            tl_b1_im: cur.take(tl_n1),
            tl_b2_x: cur.take(tl_n2),
            tl_b2_y: cur.take(tl_n2),
            tl_b2_z: cur.take(tl_n2),
            tl_feat_normed_1: cur.take(tl_fd),
            tl_feat_gated_1: cur.take(tl_fd),
            feat_normed: cur.take(fdim),
            feat_gated: cur.take(fdim),
        }
    }
}

#[axiom_zero]
impl<R: FloatArena> RolloutState<R> {
    pub fn reset_zero(&mut self) {
        self.arena.as_mut_slice().fill(0.0);
        self.has_prev = false;
    }

    pub fn feat_gated(&self) -> &[f32] {
        let total = required_rollout_floats(&self.cfg);
        let fdim = self.cfg.feat_dim();
        let start = total.saturating_sub(fdim);
        self.arena.as_slice().get(start..start + fdim).unwrap_or(&[])
    }
}

// ============================================================================
// Modular `CayleyEngine<A, B>`
// ============================================================================

#[derive(Clone)]
pub struct CayleyEngine<A: FloatArena, B: BankMetaStore> {
    pub cfg: EngineConfig,
    pub arena: A,
    pub input_meta: InputMeta,
    pub regime: RegimeController<B>,
    pub rng: u64,
    pub seu_faults_scrubbed: u64,
    pub last_action: usize,
    pub last_critic_val: f32,
    pub pending_reward: f32,
    pub has_pending_step: bool,
    pub has_pending_reward: bool,
}

#[cfg(feature = "std")]
impl DynamicEngine {
    /// Creates a heap-backed modular engine with ONE flat `Vec<f32>` allocation (0 allocs on hot step).
    pub fn new(cfg: EngineConfig) -> Self {
        let floats = required_floats(&cfg);
        let arena = DynamicArena::new_zeroed(floats);
        let banks = DynamicBanks::new(&cfg.regime);
        let mut eng = Self::from_parts_uninit(cfg, arena, banks);
        eng.init_all_weights();
        eng
    }
}

impl<const CAP: usize, const BANKS: usize> StaticEngine<CAP, BANKS> {
    /// Creates a pure stack/static modular engine (`0` heap allocations even in constructor!).
    /// Returns `None` if `required_floats(&cfg) > CAP` or `cfg.regime.sanitized_banks() > BANKS`.
    pub fn try_new(cfg: EngineConfig) -> Option<Self> {
        let floats = required_floats(&cfg);
        if floats > CAP || cfg.regime.sanitized_banks() > BANKS {
            return None;
        }
        let arena = StaticArena::<CAP>::new_zeroed(floats);
        let banks = StaticBanks::<BANKS>::new(&cfg.regime);
        let mut eng = Self::from_parts_uninit(cfg, arena, banks);
        eng.init_all_weights();
        Some(eng)
    }
}

impl<'a> ArenaEngine<'a> {
    /// Initializes a modular engine directly inside caller-provided slices (0 allocations).
    pub fn init_in_place(
        cfg: EngineConfig,
        floats: &'a mut [f32],
        banks: &'a mut [BankMeta],
    ) -> Option<Self> {
        let req = required_floats(&cfg);
        let nb = cfg.regime.sanitized_banks();
        if floats.len() < req || banks.len() < nb {
            return None;
        }
        if let Some(sub) = floats.get_mut(..req) {
            sub.fill(0.0);
        }
        for b in banks.iter_mut().take(nb) {
            *b = BankMeta::new(&cfg.regime);
        }
        let Some(f_slice) = floats.get_mut(..req) else {
            return None;
        };
        let Some(b_slice) = banks.get_mut(..nb) else {
            return None;
        };
        let mut eng = Self::from_parts_uninit(cfg, f_slice, b_slice);
        eng.init_all_weights();
        Some(eng)
    }
}

#[axiom_zero]
impl<A: FloatArena, B: BankMetaStore> CayleyEngine<A, B> {
    fn from_parts_uninit(cfg: EngineConfig, arena: A, banks: B) -> Self {
        let input_meta = InputMeta::new(&cfg.input, cfg.seed);
        Self {
            cfg,
            arena,
            input_meta,
            regime: RegimeController::new(banks),
            rng: splitmix64(cfg.seed ^ 0xA1E7_5EED_0000_0001),
            seu_faults_scrubbed: 0,
            last_action: 0,
            last_critic_val: 0.0,
            pending_reward: 0.0,
            has_pending_step: false,
            has_pending_reward: false,
        }
    }

    fn init_all_weights(&mut self) {
        let cfg = self.cfg;
        let ein = cfg.input.eff_in_dim();
        let nb = cfg.regime.sanitized_banks();
        let bb_copies = cfg.backbone_copies();

        let mut cur = ArenaCursorMut::new(self.arena.as_mut_slice());
        let mut inp = InputViewMut::carve(&mut cur, &cfg.input);
        inp.hard_reset(&mut self.input_meta);

        let mut band0 = Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
        band0.init(ein, cfg.seed);

        for cpy in 0..bb_copies {
            let mut bb = BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            bb.init(&cfg.backbone, ein, cfg.seed, cpy);
        }

        for bi in 0..nb {
            let mut bk = BankWeightsMut::carve(&mut cur, &cfg, bi);
            bk.init(&cfg, bi);
        }

        let mut opt_bb = BackboneGradViewMut::carve(&mut cur, &cfg.backbone, ein);
        opt_bb.fill(0.04);
        let mut opt_head = HeadOptScratchMut::carve(&mut cur, &cfg);
        opt_head.reset_default();

        let mut ws = WorkspaceViewMut::carve(&mut cur, &cfg);
        ws.clear_state_and_traces();
    }

    #[inline]
    fn band_bounds(&self) -> [(usize, usize); MODULAR_NUM_BANDS] {
        let ein = self.cfg.input.eff_in_dim();
        let off_b0 = ein;
        let off_b1 = off_b0 + self.cfg.backbone.b0_dim() + self.cfg.backbone.pt_dim();
        let off_b2 = off_b1 + self.cfg.backbone.b1_dim() + self.cfg.backbone.fp_dim();
        let off_nl = off_b2 + self.cfg.backbone.b2_dim() + self.cfg.backbone.bf_dim();
        let fdim = off_nl + self.cfg.backbone.nl_dim();
        [
            (0usize, off_b0),
            (off_b0, off_b1),
            (off_b1, off_b2),
            (off_b2, off_nl),
            (off_nl, fdim),
        ]
    }

    /// Exact verification helper: confirms carved float layout matches `required_floats(&self.cfg)` to the float.
    pub fn verify_arena_layout(&mut self) -> (usize, usize, bool) {
        let active = self.regime.active_idx();
        let p = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        (p.consumed, required_floats(&self.cfg), p.cursor_ok)
    }

    /// Resets per-episode recurrent state, RTRL sensitivities, RL eligibility traces, and delta channel `prev_norm`.
    pub fn start_episode(&mut self) {
        let active = self.regime.active_idx();
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        parts.input.reset_episode_delta(&mut self.input_meta);
        parts.ws.clear_state_and_traces();
        self.pending_reward = 0.0;
        self.has_pending_step = false;
        self.has_pending_reward = false;
        self.last_critic_val = 0.0;
        self.last_action = 0;
    }

    /// Resets the shared optimizer scratchpad after a bank switch (preserves backbone `v_*` if `shared_backbone`).
    pub(crate) fn handle_bank_switch(&mut self, outcome: BankSwitchOutcome) {
        if !outcome.switched && !outcome.evicted_lru {
            return;
        }
        if outcome.evicted_lru && self.cfg.head.enable_bank_blending {
            let ev = outcome.new_bank;
            let nb = self.cfg.regime.sanitized_banks();
            for bi in 0..nb {
                if bi != ev {
                    let p = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, bi);
                    if ev < p.bank_active.blend_actor_u.len() {
                        let _ = total_set(p.bank_active.blend_actor_u, ev, 0.0);
                    }
                    if ev < p.bank_active.blend_reg_u.len() {
                        let _ = total_set(p.bank_active.blend_reg_u, ev, 0.0);
                    }
                }
            }
        }
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, outcome.new_bank);
        if outcome.evicted_lru {
            parts.bank_active.reset_on_lru_evict(&self.cfg, outcome.new_bank);
            if !self.cfg.backbone.shared_backbone {
                let ein = self.cfg.input.eff_in_dim();
                parts.bb_active.init(&self.cfg.backbone, ein, self.cfg.seed, outcome.new_bank);
            }
        }
        parts.opt_head.reset_default();
        if !self.cfg.backbone.shared_backbone {
            parts.opt_bb.fill(0.04);
        }
    }

    /// Explicitly switches the active bank index (e.g. for inspection/testing) and resets head scratchpad.
    pub fn set_active_bank(&mut self, bank_idx: usize) {
        let nb = self.regime.num_banks();
        let clamped = bank_idx.min(nb.saturating_sub(1));
        if clamped != self.regime.active_bank {
            self.regime.active_bank = clamped;
            let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, clamped);
            parts.opt_head.reset_default();
            if !self.cfg.backbone.shared_backbone {
                parts.opt_bb.fill(0.04);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Read-Only Slice Getters
    // ------------------------------------------------------------------------

    pub fn feat_gated(&self) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        p.ws.feat_gated
    }

    pub fn logits(&self) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        p.ws.logits
    }

    pub fn probs(&self) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        p.ws.probs
    }

    pub fn reg_pred(&self) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        p.ws.reg_pred
    }

    pub fn bank_blend_actor_u(&self, bank_idx: usize) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, bank_idx);
        p.bank_active.blend_actor_u
    }

    pub fn bank_blend_reg_u(&self, bank_idx: usize) -> &[f32] {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, bank_idx);
        p.bank_active.blend_reg_u
    }

    pub fn bank_train_steps(&self, bank_idx: usize) -> u64 {
        self.regime.banks.as_slice().get(bank_idx).map(|m| m.train_steps).unwrap_or(0)
    }

    #[cfg(feature = "std")]
    pub fn export_active_proto_q14(&self) -> Vec<i16> {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        p.bank_active.export_proto_q14()
    }

    /// Total memory footprint in bytes (flat arena + regime metadata + exact non-arena struct overhead, `M5` fix).
    pub fn memory_footprint_bytes(&self) -> usize {
        let struct_overhead = core::mem::size_of::<Self>()
            .saturating_sub(core::mem::size_of::<A>())
            .saturating_sub(core::mem::size_of::<B>());
        self.arena.bytes()
            + self.regime.num_banks().saturating_mul(core::mem::size_of::<BankMeta>())
            + struct_overhead
    }

    /// Optimizer state bytes stored inside sleeping banks: guaranteed `0` by architectural construction!
    #[inline]
    pub const fn sleeping_bank_optimizer_bytes(&self) -> usize {
        0
    }

    /// 64-bit FNV-1a bit-exact state digest across the entire flat arena & active bank index.
    pub fn state_digest_fnv1a(&self) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mix_u32 = |acc: &mut u64, v: u32| {
            for b in v.to_le_bytes() {
                *acc ^= b as u64;
                *acc = acc.wrapping_mul(0x0100_0000_01B3);
            }
        };
        for &v in self.arena.as_slice().iter() {
            mix_u32(&mut h, v.to_bits());
        }
        mix_u32(&mut h, self.regime.active_idx() as u32);
        mix_u32(&mut h, self.input_meta.count as u32);
        h
    }

    /// Mean continuous effective dimension `d_eff = 2 + a2 + a2*a3 in [2, 4]` across active M2-B
    /// fractional-d slots (returns `0.0` when `enable_fractional_od_band == false`).
    pub fn fractional_band_mean_d_eff(&self) -> f32 {
        let nf = self.cfg.backbone.active_bf_slots();
        if nf == 0 {
            return 0.0;
        }
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        let mut sum_d = 0.0_f32;
        for s in 0..nf {
            let (a2, _) = crate::fractional_od::frac_axis_gate_and_deriv(
                total_get_copy(src.bb_active.bf_u2, s, 0.0),
            );
            let (a3, _) = crate::fractional_od::frac_axis_gate_and_deriv(
                total_get_copy(src.bb_active.bf_u3, s, 0.0),
            );
            sum_d = sanitize_f32(sum_d + 2.0 + a2 + a2 * a3);
        }
        total_div_f32(sum_d, nf as f32, 2.0)
    }

    /// Mean learned power-law exponent `beta in (0.05, 1.45)` across active M3-B channels (`0.0` when disabled).
    pub fn powerlaw_mean_beta(&self) -> f32 {
        let npt = self.cfg.backbone.active_pt_channels();
        if npt == 0 {
            return 0.0;
        }
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        let exact = self.cfg.backbone.exact_inv_sqrt;
        let mut sum_b = 0.0_f32;
        for c in 0..npt {
            let (b, _) = crate::modular::backbone::powerlaw_beta_and_deriv(
                total_get_copy(src.bb_active.pt_beta_u, c, 0.0),
                exact,
            );
            sum_b = sanitize_f32(sum_b + b);
        }
        total_div_f32(sum_b, npt as f32, 0.5)
    }

    // ------------------------------------------------------------------------
    // Pure `&self` MPC & Read-Only Rollout Contract
    // ------------------------------------------------------------------------

    /// Copies live `b0/b1/b2/bf` states AND causal `prev_norm` / `has_prev` into `st`
    /// so branched `&self` MPC rollouts compute exact `dx_t` on the very first step.
    pub fn begin_rollout<R: FloatArena>(&self, st: &mut RolloutState<R>) {
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        let mut cur = ArenaCursorMut::new(st.arena.as_mut_slice());
        let dst = RolloutViewsMut::carve(&mut cur, &self.cfg);

        copy_slice(src.input.prev_norm, dst.prev_norm);
        copy_slice(src.ws.b0_x, dst.b0_x);
        copy_slice(src.ws.b0_y, dst.b0_y);
        copy_slice(src.ws.b0_z, dst.b0_z);
        copy_slice(src.ws.b1_re, dst.b1_re);
        copy_slice(src.ws.b1_im, dst.b1_im);
        copy_slice(src.ws.b2_x, dst.b2_x);
        copy_slice(src.ws.b2_y, dst.b2_y);
        copy_slice(src.ws.b2_z, dst.b2_z);
        copy_slice(src.ws.bf_x0, dst.bf_x0);
        copy_slice(src.ws.bf_x1, dst.bf_x1);
        copy_slice(src.ws.bf_x2, dst.bf_x2);
        copy_slice(src.ws.bf_x3, dst.bf_x3);
        copy_slice(src.ws.fp_re, dst.fp_re);
        copy_slice(src.ws.fp_im, dst.fp_im);
        copy_slice(src.ws.pt_h, dst.pt_h);
        copy_slice(src.ws.pt_y, dst.pt_y);
        st.has_prev = self.input_meta.has_prev;
    }

    /// Initializes `st` for a fresh episode-start read-only rollout (all states zero, `has_prev = false`).
    pub fn begin_fresh_rollout<R: FloatArena>(&self, st: &mut RolloutState<R>) {
        st.reset_zero();
    }

    /// Pure `&self` rollout step using the specified `bank_idx` (returns gated features `&'a [f32]`).
    pub fn step_rollout_bank<'a, R: FloatArena>(
        &self,
        bank_idx: usize,
        st: &'a mut RolloutState<R>,
        raw_x: &[f32],
    ) -> &'a [f32] {
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, bank_idx);
        let ein = self.cfg.input.eff_in_dim();
        let mut cur = ArenaCursorMut::new(st.arena.as_mut_slice());
        let dst = RolloutViewsMut::carve(&mut cur, &self.cfg);

        src.input.step_transform_readonly(
            &self.cfg.input,
            &self.input_meta,
            raw_x,
            dst.prev_norm,
            &mut st.has_prev,
            dst.sketch_buf,
            dst.eff_x,
        );

        if self.cfg.backbone.active_b0_slots() > 0 {
            src.band0.step_into_soa(ein, dst.eff_x, dst.b0_x, dst.b0_y, dst.b0_z);
        }

        step_backbone_recurrence_soa(
            &self.cfg.backbone,
            ein,
            dst.eff_x,
            &src.bb_active,
            dst.b1_re,
            dst.b1_im,
            dst.b2_x,
            dst.b2_y,
            dst.b2_z,
            dst.bf_x0,
            dst.bf_x1,
            dst.bf_x2,
            dst.bf_x3,
            dst.fp_re,
            dst.fp_im,
            dst.pt_h,
            dst.pt_y,
            Option::default(),
        );

        let mut tmp_norm = [1.0_f32; MODULAR_NUM_BANDS];
        let mut tmp_bf_norm = [1.0_f32; 1];
        let mut tmp_fp_norm = [1.0_f32; 1];
        let mut tmp_pt_norm = [1.0_f32; 1];
        let mut tmp_gv = [0.5_f32; MODULAR_NUM_BANDS];
        let mut tmp_gd = [0.0_f32; MODULAR_NUM_BANDS];
        if self.cfg.backbone.active_thought_rank() > 0 {
            assemble_gated_features_soa(
                &self.cfg.backbone,
                ein,
                dst.eff_x,
                dst.b0_x,
                dst.b0_y,
                dst.b0_z,
                dst.b1_re,
                dst.b1_im,
                dst.b2_x,
                dst.b2_y,
                dst.b2_z,
                dst.bf_x0,
                dst.bf_x1,
                dst.bf_x2,
                dst.bf_x3,
                dst.fp_re,
                dst.fp_im,
                dst.pt_y,
                src.bank_active.adapter_b1_t,
                src.bank_active.adapter_b2_gx,
                src.bank_active.adapter_b2_gy,
                src.bank_active.adapter_b2_gz,
                dst.b1_eff_re,
                dst.b1_eff_im,
                dst.b2_eff_x,
                dst.b2_eff_y,
                dst.b2_eff_z,
                dst.nl_raw,
                src.bank_active.gate_logits,
                &mut tmp_norm,
                &mut tmp_bf_norm,
                &mut tmp_fp_norm,
                &mut tmp_pt_norm,
                &mut tmp_gv,
                &mut tmp_gd,
                dst.tl_feat_normed_1,
                dst.tl_feat_gated_1,
            );
            let use_eff = self.cfg.backbone.enable_bank_rotor_adapter
                && src.bank_active.adapter_b1_t.len() >= self.cfg.backbone.n_b1_2d
                && dst.b1_eff_re.len() >= self.cfg.backbone.n_b1_2d;
            let (s_b1r, s_b1i, s_b2x, s_b2y, s_b2z): (&[f32], &[f32], &[f32], &[f32], &[f32]) = if use_eff {
                (dst.b1_eff_re, dst.b1_eff_im, dst.b2_eff_x, dst.b2_eff_y, dst.b2_eff_z)
            } else {
                (dst.b1_re, dst.b1_im, dst.b2_x, dst.b2_y, dst.b2_z)
            };
            thought_loop_twist_forward_soa(
                &self.cfg.backbone,
                ein,
                src.bb_active.tl_w_down,
                src.bb_active.tl_u_b1,
                src.bb_active.tl_u_b2x,
                src.bb_active.tl_u_b2y,
                src.bb_active.tl_u_b2z,
                dst.tl_feat_gated_1,
                s_b1r,
                s_b1i,
                s_b2x,
                s_b2y,
                s_b2z,
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                dst.tl_b1_re,
                dst.tl_b1_im,
                dst.tl_b2_x,
                dst.tl_b2_y,
                dst.tl_b2_z,
            );
            assemble_gated_features_soa(
                &self.cfg.backbone,
                ein,
                dst.eff_x,
                dst.b0_x,
                dst.b0_y,
                dst.b0_z,
                dst.tl_b1_re,
                dst.tl_b1_im,
                dst.tl_b2_x,
                dst.tl_b2_y,
                dst.tl_b2_z,
                dst.bf_x0,
                dst.bf_x1,
                dst.bf_x2,
                dst.bf_x3,
                dst.fp_re,
                dst.fp_im,
                dst.pt_y,
                &[],
                &[],
                &[],
                &[],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                dst.nl_raw,
                src.bank_active.gate_logits,
                &mut tmp_norm,
                &mut tmp_bf_norm,
                &mut tmp_fp_norm,
                &mut tmp_pt_norm,
                &mut tmp_gv,
                &mut tmp_gd,
                dst.feat_normed,
                dst.feat_gated,
            );
        } else {
            assemble_gated_features_soa(
                &self.cfg.backbone,
                ein,
                dst.eff_x,
                dst.b0_x,
                dst.b0_y,
                dst.b0_z,
                dst.b1_re,
                dst.b1_im,
                dst.b2_x,
                dst.b2_y,
                dst.b2_z,
                dst.bf_x0,
                dst.bf_x1,
                dst.bf_x2,
                dst.bf_x3,
                dst.fp_re,
                dst.fp_im,
                dst.pt_y,
                src.bank_active.adapter_b1_t,
                src.bank_active.adapter_b2_gx,
                src.bank_active.adapter_b2_gy,
                src.bank_active.adapter_b2_gz,
                dst.b1_eff_re,
                dst.b1_eff_im,
                dst.b2_eff_x,
                dst.b2_eff_y,
                dst.b2_eff_z,
                dst.nl_raw,
                src.bank_active.gate_logits,
                &mut tmp_norm,
                &mut tmp_bf_norm,
                &mut tmp_fp_norm,
                &mut tmp_pt_norm,
                &mut tmp_gv,
                &mut tmp_gd,
                dst.feat_normed,
                dst.feat_gated,
            );
        }

        dst.feat_gated
    }

    /// Pure `&self` rollout step using the active bank (zero mutation of `self`, zero heap allocs).
    #[inline]
    pub fn step_rollout<'a, R: FloatArena>(
        &self,
        st: &'a mut RolloutState<R>,
        raw_x: &[f32],
    ) -> &'a [f32] {
        self.step_rollout_bank(self.regime.active_idx(), st, raw_x)
    }

    /// Read-only class prediction from rollout features `feat_gated` under `bank_idx` with optional `action_mask`.
    pub fn readout_class_from_features(
        &self,
        bank_idx: usize,
        feat_gated: &[f32],
        mask: Option<&[bool]>,
    ) -> usize {
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, bank_idx);
        let na = self.cfg.head.sanitized_classes();
        if na == 0 {
            return 0;
        }
        let fdim = self.cfg.feat_dim();
        let exact = self.cfg.backbone.exact_inv_sqrt;

        let mut allowed_cnt = 0usize;
        if let Some(m) = mask {
            for c in 0..na {
                if m.get(c).copied().unwrap_or(true) {
                    allowed_cnt = allowed_cnt.saturating_add(1);
                }
            }
        }
        let use_mask = mask.is_some() && allowed_cnt > 0;

        let inv_r = if matches!(self.cfg.head.kind, HeadKind::ProtoMetric) {
            let nsq = sanitize_f32(fast_dot(feat_gated, feat_gated) + 1e-6);
            crate::algebra::inv_sqrt_select(nsq, exact)
        } else {
            1.0
        };
        let sc = sanitize_f32(self.cfg.head.proto_scale).clamp(0.5, 64.0);

        let mut best_c = 0usize;
        let mut has_best = false;
        let mut best_l = -1e30_f32;
        let bb_n = self.cfg.active_blend_banks();
        let blend_dim = self.cfg.blend_feat_dim().min(feat_gated.len());
        let fg_blend = feat_gated.get(..blend_dim).unwrap_or(&[]);
        let active_clamped = bank_idx.min(self.cfg.regime.sanitized_banks().saturating_sub(1));
        for c in 0..na {
            if use_mask {
                if let Some(m) = mask {
                    if !m.get(c).copied().unwrap_or(true) {
                        continue;
                    }
                }
            }
            let off = c.saturating_mul(fdim);
            let mut lg = if matches!(self.cfg.head.kind, HeadKind::ProtoMetric) {
                let mut dot = 0.0_f32;
                if let Some(pc) = src.bank_active.proto.get(off..off + fdim) {
                    dot = fast_dot(pc, feat_gated);
                }
                sanitize_f32(sc * dot * inv_r).clamp(-64.0, 64.0)
            } else {
                let mut dot = 0.0_f32;
                if let Some(wc) = src.bank_active.actor_w.get(off..off + fdim) {
                    dot = fast_dot(wc, feat_gated);
                }
                sanitize_f32(total_get_copy(src.bank_active.actor_b, c, 0.0) + dot).clamp(-64.0, 64.0)
            };
            if bb_n > 0 && self.cfg.head.kind.has_classifier() && !src.bank_active.actor_w.is_empty() {
                let bank_dom = self
                    .regime
                    .banks_slice()
                    .get(active_clamped)
                    .map(|m| {
                        if m.rl_steps > m.cls_steps {
                            FeedbackDomain::Reinforcement
                        } else {
                            FeedbackDomain::Classification
                        }
                    })
                    .unwrap_or(FeedbackDomain::Classification);
                for b in 0..bb_n {
                    let allow = self
                        .regime
                        .banks_slice()
                        .get(b)
                        .map(|m| bank_blend_eligible(m, bank_dom, true))
                        .unwrap_or(false);
                    if b == active_clamped || !allow {
                        continue;
                    }
                    let u_a = total_get_copy(src.bank_active.blend_actor_u, b, 0.0);
                    if u_a.abs() <= 1e-12 {
                        continue;
                    }
                    if let Some(oth) = carve_other_bank_ref(src.pre_banks, src.post_banks, &self.cfg, active_clamped, b) {
                        if oth.actor_w.is_empty() {
                            continue;
                        }
                        let (alpha_a, _) = crate::modular::heads::blend_alpha_and_deriv(u_a, exact);
                        let mut dot_o = 0.0_f32;
                        if let Some(wc) = oth.actor_w.get(off..off + blend_dim) {
                            dot_o = fast_dot(wc, fg_blend);
                        }
                        let lb = sanitize_f32(total_get_copy(oth.actor_b, c, 0.0) + dot_o).clamp(-64.0, 64.0);
                        lg = sanitize_f32(lg + alpha_a * lb).clamp(-64.0, 64.0);
                    }
                }
            }
            if !has_best || lg > best_l {
                best_l = lg;
                best_c = c;
                has_best = true;
            }
        }
        best_c
    }

    /// Read-only regression readout from rollout features `feat_gated` into `out_y[..reg_dim]`.
    pub fn readout_reg_from_features(&self, bank_idx: usize, feat_gated: &[f32], out_y: &mut [f32]) {
        let src = carve_parts_ref(self.arena.as_slice(), &self.cfg, bank_idx);
        let k_reg = self.cfg.head.sanitized_reg_dim().min(out_y.len());
        let fdim = self.cfg.feat_dim();
        let blend_dim = self.cfg.blend_feat_dim().min(feat_gated.len());
        let fg_blend = feat_gated.get(..blend_dim).unwrap_or(&[]);
        let exact = self.cfg.backbone.exact_inv_sqrt;
        let bb_n = self.cfg.active_blend_banks();
        let active_clamped = bank_idx.min(self.cfg.regime.sanitized_banks().saturating_sub(1));
        for k in 0..k_reg {
            let off = k.saturating_mul(fdim);
            let mut dot = 0.0_f32;
            if let Some(wk) = src.bank_active.reg_w.get(off..off + fdim) {
                dot = fast_dot(wk, feat_gated);
            }
            let mut y = sanitize_f32(total_get_copy(src.bank_active.reg_b, k, 0.0) + dot).clamp(-1e5, 1e5);
            if bb_n > 0 && self.cfg.head.kind.has_reg() {
                let bank_dom = self
                    .regime
                    .banks_slice()
                    .get(active_clamped)
                    .map(|m| {
                        if m.rl_steps > m.reg_steps {
                            FeedbackDomain::Reinforcement
                        } else {
                            FeedbackDomain::Regression
                        }
                    })
                    .unwrap_or(FeedbackDomain::Regression);
                for b in 0..bb_n {
                    let allow = self
                        .regime
                        .banks_slice()
                        .get(b)
                        .map(|m| bank_blend_eligible(m, bank_dom, false))
                        .unwrap_or(false);
                    if b == active_clamped || !allow {
                        continue;
                    }
                    let u_r = total_get_copy(src.bank_active.blend_reg_u, b, 0.0);
                    if u_r.abs() <= 1e-12 {
                        continue;
                    }
                    if let Some(oth) = carve_other_bank_ref(src.pre_banks, src.post_banks, &self.cfg, active_clamped, b) {
                        if oth.reg_w.is_empty() {
                            continue;
                        }
                        let (alpha_r, _) = crate::modular::heads::blend_alpha_and_deriv(u_r, exact);
                        let mut dot_o = 0.0_f32;
                        if let Some(wk) = oth.reg_w.get(off..off + blend_dim) {
                            dot_o = fast_dot(wk, fg_blend);
                        }
                        let yb = sanitize_f32(total_get_copy(oth.reg_b, k, 0.0) + dot_o).clamp(-1e5, 1e5);
                        y = sanitize_f32(y + alpha_r * yb).clamp(-1e5, 1e5);
                    }
                }
            }
            let _ = total_set(out_y, k, y);
        }
    }

    /// Zero-alloc read-only sequence classification using a caller-owned `RolloutState` (works for ANY dim/classes!).
    pub fn predict_class_with_rollout<R: FloatArena>(
        &self,
        st: &mut RolloutState<R>,
        bank_idx: usize,
        raw_seq: &[&[f32]],
        mask: Option<&[bool]>,
    ) -> usize {
        if raw_seq.is_empty() {
            return 0;
        }
        self.begin_fresh_rollout(st);
        for step_x in raw_seq.iter() {
            let _ = self.step_rollout_bank(bank_idx, st, step_x);
        }
        self.readout_class_from_features(bank_idx, st.feat_gated(), mask)
    }

    #[inline(never)]
    fn predict_class_readonly_stack<const N: usize>(&self, req: usize, active: usize, raw_seq: &[&[f32]]) -> usize {
        let mut st = RolloutState {
            cfg: self.cfg,
            arena: StaticArena::<N>::new_zeroed(req),
            has_prev: false,
        };
        self.predict_class_with_rollout(&mut st, active, raw_seq, Option::default())
    }

    /// Pure `&self` fail-loud zero-heap sequence classification (`M3` + `M-2` fix):
    /// executes strictly on stack for all configs with `required_rollout_floats <= 32768`
    /// (`0` heap allocations ever!), and returns `Err(req)` above `32768` instead of silently
    /// allocating on the heap (callers with `req > 32768` must pass a pre-allocated `RolloutState`
    /// to `predict_class_with_rollout`).
    pub fn predict_class_readonly(&self, raw_seq: &[&[f32]]) -> Result<usize, usize> {
        if raw_seq.is_empty() {
            return Ok(0);
        }
        let req = required_rollout_floats(&self.cfg);
        let active = self.regime.active_idx();
        if req <= 1024 {
            Ok(self.predict_class_readonly_stack::<1024>(req, active, raw_seq))
        } else if req <= 4096 {
            Ok(self.predict_class_readonly_stack::<4096>(req, active, raw_seq))
        } else if req <= 16384 {
            Ok(self.predict_class_readonly_stack::<16384>(req, active, raw_seq))
        } else if req <= 32768 {
            Ok(self.predict_class_readonly_stack::<32768>(req, active, raw_seq))
        } else {
            Err(req)
        }
    }

    /// Parallel Read-Only Probe (`Par6`, `M1` + `M6` fix): evaluates ALL mature banks (`0..num_banks`,
    /// zero 16-bank ceiling, zero heap allocations!) on `eval_seqs` via `&self` `RolloutState` without
    /// mutating active state, and switches immediately if the best mature bank passes acceptance.
    pub fn parallel_probe_banks_class<R: FloatArena>(
        &mut self,
        st: &mut RolloutState<R>,
        eval_seqs: &[(&[&[f32]], usize)],
        min_accept: f32,
    ) -> BankSwitchOutcome {
        let nb = self.regime.num_banks();
        let prev = self.regime.active_idx();
        if nb <= 1 || eval_seqs.is_empty() {
            return BankSwitchOutcome {
                drift_detected: false,
                switched: false,
                new_bank: prev,
                evicted_lru: false,
            };
        }
        let inv_n = total_div_f32(1.0, eval_seqs.len() as f32, 0.0);
        let mut best_bi = prev;
        let mut best_sc = -1.0_f32;
        let mut found = false;
        for bi in 0..nb {
            let (is_mature, ret_ema) = match self.regime.banks.as_slice().get(bi) {
                Some(m) => {
                    let cls_ok = m.cls_steps > 0 || (m.reg_steps == 0 && m.rl_steps == 0);
                    (m.age_eps > 0 && cls_ok, m.ret_ema)
                }
                _ => (false, 0.0),
            };
            if !is_mature {
                continue;
            }
            let mut hits = 0usize;
            for &(seq, target) in eval_seqs.iter() {
                let pred = self.predict_class_with_rollout(st, bi, seq, Option::default());
                if pred == target {
                    hits = hits.saturating_add(1);
                }
            }
            let sc = sanitize_f32((hits as f32) * inv_n).clamp(0.0, 1.0);
            let ok = sc >= min_accept || (ret_ema >= 0.35 && sc >= 0.72 * ret_ema);
            if ok && (!found || sc > best_sc) {
                best_sc = sc;
                best_bi = bi;
                found = true;
            }
        }
        let outcome = if found {
            self.regime.commit_parallel_probe_winner(best_bi, best_sc)
        } else {
            BankSwitchOutcome {
                drift_detected: false,
                switched: false,
                new_bank: prev,
                evicted_lru: false,
            }
        };
        self.handle_bank_switch(outcome);
        outcome
    }

    // ------------------------------------------------------------------------
    // Core Composable Forward / Backward Contract (Custom-Head & Custom-Loss)
    // ------------------------------------------------------------------------

    /// Composable forward step: updates input conditioning, recurrent bands (`B0/B1/B2`), RTRL traces (when `train`),
    /// RMSNorm, NL J-XOR, band gates, and readout heads. Returns `&[f32]` slice of gated features.
    pub fn step_forward(&mut self, raw_x: &[f32], train: bool, seu_guard: bool) -> &[f32] {
        let eff_train = train && !self.regime.is_probing();
        if seu_guard {
            let _ = self.scrub_all_seu();
        }
        let active = self.regime.active_idx();
        let dom = self.regime.last_domain;
        {
            let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
            forward_parts(
                &self.cfg,
                active,
                dom,
                self.regime.banks_slice(),
                &mut self.input_meta,
                &mut parts,
                raw_x,
                self.cfg.input.learn_norm && eff_train,
                eff_train,
                Option::default(),
            );
        }
        self.feat_gated()
    }

    /// Composable backward step: takes upstream feature gradient `d_feat = dJ / d(feat_gated)` (ascent direction)
    /// and separated `StepFeedback { err_sq, quality_01, rtrl_lr_scale }`.
    /// Updates band gates, optional P2 adapter, and backbone via RTRL + P4 Lyapunov/LK.
    pub fn step_backward(&mut self, d_feat: &[f32], fb: StepFeedback) {
        if self.regime.is_probing() {
            return;
        }
        let active = self.regime.active_idx();
        let fdim = self.cfg.feat_dim();
        {
            let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
            for i in 0..fdim {
                let g = sanitize_f32(total_get_copy(d_feat, i, 0.0)).clamp(-16.0, 16.0);
                let _ = total_set(parts.ws.grad_feat, i, g);
            }
            backward_parts(&self.cfg, &mut parts);

            let (g_lyap, _w_head, w_rtrl) = if let Some(err_sq) = fb.err_sq {
                self.regime.p4_step_gates(&self.cfg.regime, err_sq, FeedbackDomain::Custom)
            } else {
                (1.0, 1.0, 1.0)
            };
            let scale = sanitize_f32(fb.rtrl_lr_scale).clamp(0.0, 8.0);
            apply_backbone_and_gate_rmsprop_parts(
                &self.cfg,
                active,
                &mut parts,
                false,
                1.0,
                sanitize_f32(scale * w_rtrl),
                g_lyap,
            );
        }

        if let Some(q) = fb.quality_01 {
            let outcome = self.regime.end_episode_score(&self.cfg.regime, q, true);
            self.handle_bank_switch(outcome);
        }
    }

    /// Computes exact instantaneous RTRL parameter gradients (`g_gates`, `g_adapter_*`, `g_b1_*`, `g_b2_*`, `g_blend_*`)
    /// from `logit_errs` and `reg_errs` WITHOUT modifying weights (useful for FD verification & custom loops).
    pub fn compute_instant_rtrl_grads(&mut self, logit_errs: &[f32], reg_errs: &[f32]) {
        let active = self.regime.active_idx();
        let dom = self.regime.last_domain;
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        head_backward_parts(&self.cfg, active, dom, self.regime.banks_slice(), &mut parts, logit_errs, reg_errs);
        backward_parts(&self.cfg, &mut parts);
    }

    // ------------------------------------------------------------------------
    // High-Level Task APIs (Classification + Masking, Multi-Reg, CustomLoss, RL)
    // ------------------------------------------------------------------------

    /// Online streaming classification with optional `action_mask: Option<&[bool]>`.
    /// Works with `Classifier`, `DualActorCritic`, and `ProtoMetric` heads with NO ceiling on `num_classes`!
    pub fn step_supervised_class_masked(
        &mut self,
        raw_x: &[f32],
        target_class: usize,
        has_target: bool,
        mask: Option<&[bool]>,
        train: bool,
        seu_guard: bool,
    ) -> (usize, f32) {
        if train && has_target {
            self.regime.set_active_domain(FeedbackDomain::Classification);
        }
        let eff_train = train && !self.regime.is_probing();
        if seu_guard {
            let _ = self.scrub_all_seu();
        }
        let active = self.regime.active_idx();
        let na = self.cfg.head.sanitized_classes();
        let fdim = self.cfg.feat_dim();
        let exact = self.cfg.backbone.exact_inv_sqrt;
        let bounds = self.band_bounds();

        // Single arena carve for the ENTIRE forward + backward + optimizer step!
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        forward_parts(
            &self.cfg,
            active,
            FeedbackDomain::Classification,
            self.regime.banks_slice(),
            &mut self.input_meta,
            &mut parts,
            raw_x,
            self.cfg.input.learn_norm && eff_train,
            eff_train,
            mask,
        );

        let pred = masked_argmax(parts.ws.logits, mask);
        let conf = total_get_copy(parts.ws.probs, pred, 0.0);
        let p_tgt = total_get_copy(parts.ws.probs, target_class, 0.0).clamp(0.0, 1.0);

        if eff_train && has_target && target_class < na {
            // 1. Fill logit_errs in flat workspace (0 stack ceiling!) and backprop to feat_gated & backbone
            fill_p4_logprob_grads_masked(
                parts.ws.logits,
                parts.ws.probs,
                parts.ws.psis,
                mask,
                target_class,
                parts.ws.logit_errs,
            );
            head_backward_parts_ws_cls(&self.cfg, active, self.regime.banks_slice(), &mut parts);
            backward_parts(&self.cfg, &mut parts);

            // 2. P4 Lyapunov gate & LK balance
            let cls_err_sq = sanitize_f32((1.0 - p_tgt) * (1.0 - p_tgt));
            let (g_lyap, w_actor, w_rtrl) =
                self.regime.p4_step_gates(&self.cfg.regime, cls_err_sq, FeedbackDomain::Classification);

            // 3. Update readout head using single shared `opt_head` scratchpad
            match self.cfg.head.kind {
                HeadKind::ProtoMetric => {
                    update_proto_metric_head(
                        &self.cfg.head,
                        fdim,
                        exact,
                        parts.ws.feat_gated,
                        target_class,
                        &mut parts.bank_active,
                    );
                }
                HeadKind::Classifier | HeadKind::DualActorCritic => {
                    update_classifier_head(
                        &self.cfg.head,
                        self.cfg.backbone.weight_decay,
                        exact,
                        fdim,
                        &bounds,
                        parts.ws.feat_gated,
                        parts.ws.logit_errs,
                        w_actor,
                        &mut parts.bank_active,
                        &mut parts.opt_head,
                    );
                    if self.cfg.head.enable_bank_blending {
                        let b_lr = sanitize_f32(self.cfg.head.ro_lr * 6.0 * w_actor);
                        update_bank_blending_rmsprop(
                            active,
                            self.regime.banks_slice(),
                            FeedbackDomain::Classification,
                            true,
                            parts.bank_active.blend_actor_u,
                            parts.opt_head.v_blend_actor_u,
                            parts.ws.g_blend_actor_u,
                            1.0,
                            b_lr,
                            0.002,
                            exact,
                        );
                    }
                }
                HeadKind::MultiReg | HeadKind::ContinuousActorCritic => {}
            }

            // 4. Update backbone & gates via RTRL
            apply_backbone_and_gate_rmsprop_parts(&self.cfg, active, &mut parts, false, 1.0, w_rtrl, g_lyap);
            self.regime.record_domain_train_step(FeedbackDomain::Classification);
        }

        (pred, conf)
    }

    /// Online streaming classification (unmasked shorthand).
    #[inline]
    pub fn step_supervised_class(
        &mut self,
        raw_x: &[f32],
        target_class: usize,
        has_target: bool,
        train: bool,
        seu_guard: bool,
    ) -> (usize, f32) {
        self.step_supervised_class_masked(raw_x, target_class, has_target, Option::default(), train, seu_guard)
    }

    /// Online vector regression / multi-label step with ANY zero-alloc `CustomLoss` (`MseLoss`, `HuberLoss`,
    /// `AsymmetricScoreLoss`, `RationalMultiLabelLoss`, or user loss).
    /// Writes predictions into `pred_out[..reg_dim]` and returns scalar loss `>= 0`.
    pub fn step_custom_loss<L: CustomLoss>(
        &mut self,
        raw_x: &[f32],
        targets: &[f32],
        has_target: bool,
        loss_fn: &L,
        train: bool,
        seu_guard: bool,
        pred_out: &mut [f32],
    ) -> f32 {
        if train && has_target {
            self.regime.set_active_domain(FeedbackDomain::Regression);
        }
        let eff_train = train && !self.regime.is_probing();
        if seu_guard {
            let _ = self.scrub_all_seu();
        }
        let active = self.regime.active_idx();
        let k_reg = self.cfg.head.sanitized_reg_dim();
        let fdim = self.cfg.feat_dim();
        let exact = self.cfg.backbone.exact_inv_sqrt;
        let bounds = self.band_bounds();

        // Single arena carve for the ENTIRE forward + custom loss + backward + optimizer step!
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        forward_parts(
            &self.cfg,
            active,
            FeedbackDomain::Regression,
            self.regime.banks_slice(),
            &mut self.input_meta,
            &mut parts,
            raw_x,
            self.cfg.input.learn_norm && eff_train,
            eff_train,
            Option::default(),
        );

        let n_copy = k_reg.min(pred_out.len());
        for k in 0..n_copy {
            let _ = total_set(pred_out, k, total_get_copy(parts.ws.reg_pred, k, 0.0));
        }

        if !has_target || k_reg == 0 {
            return 0.0;
        }

        let loss_val = loss_fn.loss_and_grad(parts.ws.reg_pred, targets, parts.ws.reg_errs);
        // Convert descent gradient `dL/d_pred` -> ascent direction `-dL/d_pred`
        let mut sum_g2 = 0.0_f32;
        for k in 0..k_reg {
            let g_desc = sanitize_f32(total_get_copy(parts.ws.reg_errs, k, 0.0)).clamp(-8.0, 8.0);
            let asc = -g_desc;
            let _ = total_set(parts.ws.reg_errs, k, asc);
            sum_g2 = sanitize_f32(sum_g2 + g_desc * g_desc);
        }
        // Match exact `err_sq = (target - pred)^2` scale for K=1 MSE, and average squared residual for K>1
        let err_sq_mag = sanitize_f32(2.0 * loss_val).max(sum_g2);

        if eff_train {
            head_backward_parts_ws_reg(&self.cfg, active, self.regime.banks_slice(), &mut parts);
            backward_parts(&self.cfg, &mut parts);

            let lk_on = self.cfg.regime.enable_lyap_lk;
            let (g_lyap, w_crit, w_rtrl) =
                self.regime.p4_step_gates(&self.cfg.regime, err_sq_mag, FeedbackDomain::Regression);
            let rtrl_scale = if lk_on { sanitize_f32(0.15 * w_rtrl) } else { 0.15_f32 };

            update_multi_reg_head(
                &self.cfg.head,
                self.cfg.backbone.weight_decay,
                lk_on,
                fdim,
                &bounds,
                parts.ws.feat_gated,
                parts.ws.reg_errs,
                w_crit,
                &mut parts.bank_active,
            );
            if self.cfg.head.enable_bank_blending {
                let b_lr = sanitize_f32(self.cfg.head.critic_lr * 3.0 * w_crit);
                update_bank_blending_rmsprop(
                    active,
                    self.regime.banks_slice(),
                    FeedbackDomain::Regression,
                    false,
                    parts.bank_active.blend_reg_u,
                    parts.opt_head.v_blend_reg_u,
                    parts.ws.g_blend_reg_u,
                    1.0,
                    b_lr,
                    0.002,
                    exact,
                );
            }
            apply_backbone_and_gate_rmsprop_parts(&self.cfg, active, &mut parts, false, 1.0, rtrl_scale, g_lyap);
            self.regime.record_domain_train_step(FeedbackDomain::Regression);
        }

        loss_val
    }

    /// Online vector regression (`R^K`, `K >= 1`) with built-in MSE loss.
    #[inline]
    pub fn step_supervised_multi_reg(
        &mut self,
        raw_x: &[f32],
        targets: &[f32],
        has_target: bool,
        train: bool,
        seu_guard: bool,
        pred_out: &mut [f32],
    ) -> f32 {
        let mse = MseLoss::default();
        self.step_custom_loss(raw_x, targets, has_target, &mse, train, seu_guard, pred_out)
    }

    /// Online scalar regression (`K = 1` shorthand).
    #[inline]
    pub fn step_supervised_reg(
        &mut self,
        raw_x: &[f32],
        target_y: f32,
        has_target: bool,
        train: bool,
        seu_guard: bool,
    ) -> f32 {
        let mut pred = [0.0_f32; 1];
        let tgt = [target_y];
        let mse = MseLoss::default();
        let _ = self.step_custom_loss(raw_x, &tgt, has_target, &mse, train, seu_guard, &mut pred);
        total_get_copy(&pred, 0, 0.0)
    }

    // ------------------------------------------------------------------------
    // Online TD(lambda) RL API (Explicit Eligibility Traces + Masked Policy)
    // ------------------------------------------------------------------------

    /// Explicit eligibility trace accumulation for custom online RL loops:
    /// decays existing backbone/gate traces by `decay`, backprops `d_feat`, and accumulates into `e_*`.
    pub fn accumulate_eligibility(&mut self, d_feat: &[f32], decay: f32) {
        if !self.cfg.head.enable_rl_traces {
            return;
        }
        let active = self.regime.active_idx();
        let fdim = self.cfg.feat_dim();
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        parts.ws.decay_eligibility(decay);
        for i in 0..fdim {
            let _ = total_set(parts.ws.grad_feat, i, sanitize_f32(total_get_copy(d_feat, i, 0.0)).clamp(-16.0, 16.0));
        }
        backward_parts(&self.cfg, &mut parts);
        add_instant_grads_to_elig_parts(&mut parts);
    }

    /// Explicit TD-error application onto eligibility traces (Surprise RL + P4 Lyapunov/LK + NLMS heads + RTRL).
    pub fn apply_td_delta(&mut self, td_err: f32) {
        if !self.cfg.head.enable_rl_traces {
            return;
        }
        let active = self.regime.active_idx();
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        apply_td_delta_parts(&self.cfg, &mut self.regime, active, &mut parts, td_err);
        self.regime.record_domain_train_step(FeedbackDomain::Reinforcement);
    }

    /// Online RL step with optional `action_mask: Option<&[bool]>` and exact `TD(lambda)` eligibility traces.
    pub fn decide_rl_masked(
        &mut self,
        raw_x: &[f32],
        mask: Option<&[bool]>,
        train: bool,
        inject_seu: bool,
        seu_guard: bool,
    ) -> (usize, f32) {
        if train {
            self.regime.set_active_domain(FeedbackDomain::Reinforcement);
        }
        let eff_train = train && !self.regime.is_probing();
        if inject_seu {
            let active = self.regime.active_idx();
            self.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: active, slot_idx: 0 });
        }
        if seu_guard {
            let _ = self.scrub_all_seu();
        }
        let active = self.regime.active_idx();
        let na = self.cfg.head.sanitized_classes();
        let fdim = self.cfg.feat_dim();

        // Single arena carve for the ENTIRE RL step (forward + TD update + refresh + policy sample + elig)!
        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        forward_parts(
            &self.cfg,
            active,
            FeedbackDomain::Reinforcement,
            self.regime.banks_slice(),
            &mut self.input_meta,
            &mut parts,
            raw_x,
            self.cfg.input.learn_norm && eff_train,
            eff_train,
            mask,
        );

        let cur_critic = total_get_copy(parts.ws.reg_pred, 0, 0.0);

        if eff_train && self.has_pending_step && self.has_pending_reward {
            let td_prev = sanitize_f32(
                self.pending_reward + self.cfg.head.gamma * cur_critic - self.last_critic_val,
            )
            .clamp(-4.0, 4.0);
            apply_td_delta_parts(&self.cfg, &mut self.regime, active, &mut parts, td_prev);
            self.regime.record_domain_train_step(FeedbackDomain::Reinforcement);
            self.has_pending_reward = false;
            refresh_heads_parts(
                &self.cfg,
                active,
                FeedbackDomain::Reinforcement,
                self.regime.banks_slice(),
                &mut parts,
                mask,
            );
        }

        let act = if eff_train && na > 0 {
            self.rng = splitmix64(self.rng);
            let u = rand_unit_f32(&mut self.rng);
            let mut cum = 0.0_f32;
            let mut last_allowed = masked_argmax(parts.ws.logits, mask);
            let mut picked = last_allowed;
            for c in 0..na {
                let pr = total_get_copy(parts.ws.probs, c, 0.0);
                if pr > 0.0 {
                    last_allowed = c;
                    cum = sanitize_f32(cum + pr);
                    if u <= cum {
                        picked = c;
                        break;
                    }
                }
                picked = last_allowed;
            }
            picked
        } else {
            masked_argmax(parts.ws.logits, mask)
        };
        let act_prob = total_get_copy(parts.ws.probs, act, 0.0);
        let new_critic = total_get_copy(parts.ws.reg_pred, 0, 0.0);

        self.last_action = act;
        self.last_critic_val = new_critic;
        self.has_pending_step = eff_train;

        if eff_train && self.cfg.head.enable_rl_traces {
            let decay = sanitize_f32(self.cfg.head.gamma * self.cfg.head.trace_lambda).clamp(0.0, 0.98);
            parts.ws.decay_eligibility(decay);
            fill_p4_logprob_grads_masked(
                parts.ws.logits,
                parts.ws.probs,
                parts.ws.psis,
                mask,
                act,
                parts.ws.logit_errs,
            );
            if !parts.ws.e_actor_w.is_empty() {
                for c in 0..na {
                    let ec = total_get_copy(parts.ws.logit_errs, c, 0.0);
                    if let Some(p) = parts.ws.e_actor_b.get_mut(c) {
                        *p = sanitize_f32(*p + ec).clamp(-16.0, 16.0);
                    }
                    let off = c.saturating_mul(fdim);
                    if let (Some(ew), Some(fg)) = (parts.ws.e_actor_w.get_mut(off..off + fdim), parts.ws.feat_gated.get(..fdim)) {
                        for (p, &f_i) in ew.iter_mut().zip(fg.iter()) {
                            *p = sanitize_f32(*p + ec * f_i).clamp(-16.0, 16.0);
                        }
                    }
                }
            }
            if !parts.ws.e_reg_b.is_empty() {
                let old_cb = total_get_copy(parts.ws.e_reg_b, 0, 0.0);
                let _ = total_set(parts.ws.e_reg_b, 0, sanitize_f32(old_cb + 1.0).clamp(0.0, 16.0));
                if let (Some(erw), Some(fg)) = (parts.ws.e_reg_w.get_mut(..fdim), parts.ws.feat_gated.get(..fdim)) {
                    for (p, &f_i) in erw.iter_mut().zip(fg.iter()) {
                        *p = sanitize_f32(*p + f_i).clamp(-16.0, 16.0);
                    }
                }
            }
            let reg_e = [0.35_f32];
            head_backward_parts_ws_rl(&self.cfg, active, self.regime.banks_slice(), &mut parts, &reg_e);
            backward_parts(&self.cfg, &mut parts);
            add_instant_grads_to_elig_parts(&mut parts);
        }

        (act, act_prob)
    }

    /// Online RL step (unmasked shorthand).
    #[inline]
    pub fn decide_rl(&mut self, raw_x: &[f32], train: bool, inject_seu: bool, seu_guard: bool) -> (usize, f32) {
        self.decide_rl_masked(raw_x, Option::default(), train, inject_seu, seu_guard)
    }

    /// Online continuous-action RL step (`ContinuousActorCritic`: rational Cauchy + OU policy).
    /// Writes `a_exec in [-1, 1]^{action_dim}` into `out_action` and returns critic estimate `V(s)`.
    pub fn decide_continuous_rl(
        &mut self,
        raw_x: &[f32],
        out_action: &mut [f32],
        train: bool,
        inject_seu: bool,
        seu_guard: bool,
    ) -> f32 {
        if train {
            self.regime.set_active_domain(FeedbackDomain::Reinforcement);
        }
        let eff_train = train && !self.regime.is_probing();
        if inject_seu {
            let active = self.regime.active_idx();
            self.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: active, slot_idx: 0 });
        }
        if seu_guard {
            let _ = self.scrub_all_seu();
        }
        let active = self.regime.active_idx();
        let na = self.cfg.head.sanitized_action_dim();
        let fdim = self.cfg.feat_dim();
        let exact = self.cfg.backbone.exact_inv_sqrt;

        let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
        forward_parts(
            &self.cfg,
            active,
            FeedbackDomain::Reinforcement,
            self.regime.banks_slice(),
            &mut self.input_meta,
            &mut parts,
            raw_x,
            self.cfg.input.learn_norm && eff_train,
            eff_train,
            Option::default(),
        );

        let cur_critic = total_get_copy(parts.ws.reg_pred, 0, 0.0);
        if eff_train && self.has_pending_step && self.has_pending_reward {
            let td_prev = sanitize_f32(
                self.pending_reward + self.cfg.head.gamma * cur_critic - self.last_critic_val,
            )
            .clamp(-4.0, 4.0);
            apply_td_delta_parts(&self.cfg, &mut self.regime, active, &mut parts, td_prev);
            self.regime.record_domain_train_step(FeedbackDomain::Reinforcement);
            self.has_pending_reward = false;
            refresh_heads_parts(
                &self.cfg,
                active,
                FeedbackDomain::Reinforcement,
                self.regime.banks_slice(),
                &mut parts,
                Option::default(),
            );
        }

        let decay = if eff_train && self.cfg.head.enable_rl_traces {
            sanitize_f32(self.cfg.head.gamma * self.cfg.head.trace_lambda).clamp(0.0, 0.98)
        } else {
            0.0
        };
        if eff_train && self.cfg.head.enable_rl_traces {
            parts.ws.decay_eligibility(decay);
        }

        self.rng = splitmix64(self.rng);
        let mut step_rng = self.rng;
        let sample_train = eff_train;
        continuous_cauchy_step(
            &self.cfg.head,
            exact,
            sample_train,
            &mut step_rng,
            parts.ws.logits,
            parts.bank_active.cont_log_sigma,
            parts.ws.cont_ou_state,
            parts.ws.cont_act_raw,
            parts.ws.cont_act_exec,
            parts.ws.logit_errs,
            parts.ws.e_cont_log_sigma,
        );
        self.rng = step_rng;

        copy_slice(parts.ws.cont_act_exec, out_action);
        let new_critic = total_get_copy(parts.ws.reg_pred, 0, 0.0);
        self.last_action = 0;
        self.last_critic_val = new_critic;
        self.has_pending_step = eff_train;

        if eff_train && self.cfg.head.enable_rl_traces {
            if !parts.ws.e_actor_w.is_empty() {
                for j in 0..na {
                    let ej = total_get_copy(parts.ws.logit_errs, j, 0.0);
                    if let Some(p) = parts.ws.e_actor_b.get_mut(j) {
                        *p = sanitize_f32(*p + ej).clamp(-16.0, 16.0);
                    }
                    let off = j.saturating_mul(fdim);
                    if let (Some(ew), Some(fg)) =
                        (parts.ws.e_actor_w.get_mut(off..off + fdim), parts.ws.feat_gated.get(..fdim))
                    {
                        for (p, &f_i) in ew.iter_mut().zip(fg.iter()) {
                            *p = sanitize_f32(*p + ej * f_i).clamp(-16.0, 16.0);
                        }
                    }
                }
            }
            if !parts.ws.e_reg_b.is_empty() {
                let old_cb = total_get_copy(parts.ws.e_reg_b, 0, 0.0);
                let _ = total_set(parts.ws.e_reg_b, 0, sanitize_f32(old_cb + 1.0).clamp(0.0, 16.0));
                if let (Some(erw), Some(fg)) = (parts.ws.e_reg_w.get_mut(..fdim), parts.ws.feat_gated.get(..fdim)) {
                    for (p, &f_i) in erw.iter_mut().zip(fg.iter()) {
                        *p = sanitize_f32(*p + f_i).clamp(-16.0, 16.0);
                    }
                }
            }
            let reg_e = [0.35_f32];
            head_backward_parts_ws_rl(&self.cfg, active, self.regime.banks_slice(), &mut parts, &reg_e);
            backward_parts(&self.cfg, &mut parts);
            add_instant_grads_to_elig_parts(&mut parts);
        }

        new_critic
    }

    /// Reads the most recent executed continuous action `a_exec` (`0` allocs).
    #[inline]
    pub fn last_continuous_action(&self, out_action: &mut [f32]) {
        let p = carve_parts_ref(self.arena.as_slice(), &self.cfg, self.regime.active_idx());
        copy_slice(p.ws.cont_act_exec, out_action);
    }

    /// Observes step reward; applies terminal `TD(lambda)` update when `done == true`.
    pub fn observe_rl_reward(&mut self, reward: f32, _next_obs: &[f32], done: bool, train: bool) {
        let eff_train = train && !self.regime.is_probing();
        if !eff_train || !self.has_pending_step {
            return;
        }
        let r = sanitize_f32(reward).clamp(-16.0, 16.0);
        if done {
            let td_err = sanitize_f32(r - self.last_critic_val).clamp(-4.0, 4.0);
            self.apply_td_delta(td_err);
            self.has_pending_step = false;
            self.has_pending_reward = false;
        } else {
            self.pending_reward = r;
            self.has_pending_reward = true;
        }
    }

    /// Records end-of-episode quality score `score_01 in [0, 1]`, updating Bartlett PH and bank switching.
    pub fn end_episode_score(&mut self, score_01: f32, train: bool) -> bool {
        let outcome = self.regime.end_episode_score(&self.cfg.regime, score_01, train);
        self.handle_bank_switch(outcome);
        outcome.drift_detected
    }

    /// Domain-aware end-of-episode update returning the full `BankSwitchOutcome` (for overlay sync).
    pub fn end_episode_score_domain_outcome(
        &mut self,
        score_01: f32,
        domain: FeedbackDomain,
        train: bool,
    ) -> BankSwitchOutcome {
        let outcome = self
            .regime
            .end_episode_score_domain(&self.cfg.regime, score_01, domain, train);
        self.handle_bank_switch(outcome);
        outcome
    }
}

// ============================================================================
// Orthogonal Static Traits: `FaultInjectable` and `XRayTelemetry`
// ============================================================================

#[axiom_zero]
impl<A: FloatArena, B: BankMetaStore> FaultInjectable for CayleyEngine<A, B> {
    fn inject_bit30_seu(&mut self, target: SeuTarget) {
        let flip_at = |slice: &mut [f32], idx: usize| {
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
                let active = self.regime.active_idx();
                let parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, active);
                flip_at(parts.ws.b0_x, slot_idx);
                flip_at(parts.ws.b1_re, slot_idx);
                flip_at(parts.ws.b2_x, slot_idx);
                flip_at(parts.ws.bf_x0, slot_idx);
                flip_at(parts.ws.fp_re, slot_idx);
                flip_at(parts.ws.pt_h, slot_idx);
                flip_at(parts.ws.pt_y, slot_idx);
                flip_at(parts.ws.cont_ou_state, slot_idx);
            }
            SeuTarget::Weights { bank_idx } => {
                let mut parts = carve_parts_mut(self.arena.as_mut_slice(), &self.cfg, bank_idx);
                parts.band0.inject_bit30_seu();
                parts.bb_active.inject_bit30_seu();
                parts.bank_active.inject_bit30_seu();
            }
            SeuTarget::StateAndWeights { bank_idx, slot_idx } => {
                self.inject_bit30_seu(SeuTarget::State { slot_idx });
                self.inject_bit30_seu(SeuTarget::Weights { bank_idx });
            }
        }
    }

    fn scrub_all_seu(&mut self) -> u64 {
        let cfg = self.cfg;
        let ein = cfg.input.eff_in_dim();
        let nb = cfg.regime.sanitized_banks();
        let bb_copies = cfg.backbone_copies();
        let mut faults = 0u64;

        let mut cur = ArenaCursorMut::new(self.arena.as_mut_slice());
        let mut inp = InputViewMut::carve(&mut cur, &cfg.input);
        faults = faults.saturating_add(inp.scrub_seu());

        // Band 0 frozen clock (ALL 10 slices scrubbed, `C5` fix)
        let mut band0 = Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
        faults = faults.saturating_add(band0.scrub_seu());

        // ALL backbone copies
        for _ in 0..bb_copies {
            let mut bb = BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            faults = faults.saturating_add(bb.scrub_seu());
        }

        // ALL regime banks (weights + adapters + IDBD + blending)
        for bi in 0..nb {
            let mut bk = BankWeightsMut::carve(&mut cur, &cfg, bi);
            faults = faults.saturating_add(bk.scrub_seu());
        }

        // Shared optimizer scratchpad (ALL 37 opt_bb slices + ALL 9 opt_head slices, `C5` fix)
        let mut opt_bb = BackboneGradViewMut::carve(&mut cur, &cfg.backbone, ein);
        faults = faults.saturating_add(opt_bb.scrub_seu(1e6, 0.04, true));

        let mut opt_head = HeadOptScratchMut::carve(&mut cur, &cfg);
        faults = faults.saturating_add(opt_head.scrub_seu());

        // Live workspace states, RTRL traces, instant grads & RL eligibility traces
        let mut ws = WorkspaceViewMut::carve(&mut cur, &cfg);
        faults = faults.saturating_add(ws.scrub_seu_for(cfg.head.kind.has_continuous_actor()));

        // Inline input & regime metadata (including `inv_sketch_norm`, `delta_scale`, `probe_score_sum`, `last_surp`, and Bartlett PH)
        faults = faults.saturating_add(self.input_meta.scrub_seu(&cfg.input));
        faults = faults.saturating_add(self.regime.scrub_seu());

        // Inline RL scalars
        if !self.last_critic_val.is_finite() || self.last_critic_val.abs() > 1e6 {
            self.last_critic_val = 0.0;
            faults = faults.saturating_add(1);
        }
        if !self.pending_reward.is_finite() || self.pending_reward.abs() > 1e6 {
            self.pending_reward = 0.0;
            faults = faults.saturating_add(1);
        }

        self.seu_faults_scrubbed = self.seu_faults_scrubbed.saturating_add(faults);
        faults
    }

    #[inline]
    fn total_seu_faults(&self) -> u64 {
        self.seu_faults_scrubbed.saturating_add(self.input_meta.seu_faults)
    }
}

#[axiom_zero]
impl<A: FloatArena, B: BankMetaStore> XRayTelemetry for CayleyEngine<A, B> {
    fn xray_snapshot(&self) -> XRaySnapshot {
        let active = self.regime.active_idx();
        let parts = carve_parts_ref(self.arena.as_slice(), &self.cfg, active);
        let bounds = self.band_bounds();

        let mut band_energies = [0.0_f32; MODULAR_NUM_BANDS];
        let mut band_gates = [0.5_f32; MODULAR_NUM_BANDS];
        for b in 0..MODULAR_NUM_BANDS {
            let (lo, hi) = total_get_copy(&bounds, b, (0, 0));
            if hi > lo {
                if let Some(sub) = parts.ws.feat_gated.get(lo..hi) {
                    let s2 = fast_dot(sub, sub);
                    let e = total_div_f32(s2, (hi - lo) as f32, 0.0);
                    let _ = total_set(&mut band_energies, b, sanitize_f32(e));
                }
            }
            let _ = total_set(&mut band_gates, b, total_get_copy(parts.ws.gate_val, b, 0.5));
        }

        let r_pr = participation_ratio_from_energies(&band_energies);
        // Include ALL active recurrent bands: B0 + B1 + B2 + continuous Band F + M3-A FP + M3-B PT (`M8` fix)
        let nf = self.cfg.backbone.active_bf_slots();
        let bf_eff = if nf > 0 {
            sanitize_f32(self.fractional_band_mean_d_eff() * (nf as f32))
        } else {
            0.0_f32
        };
        let eff_dim = sanitize_f32(
            (self.cfg.backbone.b0_dim()
                + self.cfg.backbone.b1_dim()
                + self.cfg.backbone.b2_dim()
                + self.cfg.backbone.fp_dim()
                + self.cfg.backbone.pt_dim()) as f32
                + bf_eff,
        );
        let (ph_cusum, ph_threshold, lyap_err_ema, lk_s) = if let Some(m) = self.regime.active_meta() {
            (m.ph.cusum, m.ph.threshold, m.lyap_err_ema, m.lk_s)
        } else {
            (0.0, 0.0, 0.25, [0.5; 3])
        };

        XRaySnapshot {
            active_bank: active,
            num_banks: self.regime.num_banks(),
            bank_switches: self.regime.bank_switches,
            total_episodes: self.regime.total_episodes,
            seu_faults_total: self.seu_faults_scrubbed.saturating_add(self.input_meta.seu_faults),
            effective_dim: eff_dim,
            participation_ratio: r_pr,
            band_energies,
            band_gates,
            ph_cusum,
            ph_threshold,
            lyap_err_ema,
            lk_s,
            memory_bytes: self.memory_footprint_bytes(),
        }
    }
}

// ============================================================================
// Single-Carve Hot-Path Helpers (Operate Directly on Pre-Carved `ArenaPartsMut`)
// ============================================================================

#[axiom_zero]
#[inline]
#[allow(clippy::too_many_arguments)]
fn forward_parts(
    cfg: &EngineConfig,
    active: usize,
    domain: FeedbackDomain,
    banks: &[BankMeta],
    input_meta: &mut InputMeta,
    parts: &mut ArenaPartsMut<'_>,
    raw_x: &[f32],
    learn_norm: bool,
    update_traces: bool,
    mask: Option<&[bool]>,
) {
    let ein = cfg.input.eff_in_dim();

    parts.input.step_transform(&cfg.input, input_meta, raw_x, learn_norm);

    if cfg.backbone.active_b0_slots() > 0 {
        parts.band0.as_ref().step_into_soa(
            ein,
            parts.input.out_feat,
            parts.ws.b0_x,
            parts.ws.b0_y,
            parts.ws.b0_z,
        );
    }

    let bb_ref = parts.bb_active.as_ref();
    step_backbone_recurrence_soa(
        &cfg.backbone,
        ein,
        parts.input.out_feat,
        &bb_ref,
        parts.ws.b1_re,
        parts.ws.b1_im,
        parts.ws.b2_x,
        parts.ws.b2_y,
        parts.ws.b2_z,
        parts.ws.bf_x0,
        parts.ws.bf_x1,
        parts.ws.bf_x2,
        parts.ws.bf_x3,
        parts.ws.fp_re,
        parts.ws.fp_im,
        parts.ws.pt_h,
        parts.ws.pt_y,
        if update_traces { Some(&mut parts.ws.sens) } else { Option::default() },
    );

    let bk_ref = parts.bank_active.as_ref();
    if cfg.backbone.active_thought_rank() > 0 {
        // Pass 1: Perception + P1 nonlinear invariants -> tl_feat_gated_1
        assemble_gated_features_soa(
            &cfg.backbone,
            ein,
            parts.input.out_feat,
            parts.ws.b0_x,
            parts.ws.b0_y,
            parts.ws.b0_z,
            parts.ws.b1_re,
            parts.ws.b1_im,
            parts.ws.b2_x,
            parts.ws.b2_y,
            parts.ws.b2_z,
            parts.ws.bf_x0,
            parts.ws.bf_x1,
            parts.ws.bf_x2,
            parts.ws.bf_x3,
            parts.ws.fp_re,
            parts.ws.fp_im,
            parts.ws.pt_y,
            bk_ref.adapter_b1_t,
            bk_ref.adapter_b2_gx,
            bk_ref.adapter_b2_gy,
            bk_ref.adapter_b2_gz,
            parts.ws.b1_eff_re,
            parts.ws.b1_eff_im,
            parts.ws.b2_eff_x,
            parts.ws.b2_eff_y,
            parts.ws.b2_eff_z,
            parts.ws.tl_nl_raw_1,
            bk_ref.gate_logits,
            parts.ws.tl_norm_inv_1,
            parts.ws.tl_bf_norm_inv_1,
            parts.ws.tl_fp_norm_inv_1,
            parts.ws.tl_pt_norm_inv_1,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.tl_feat_normed_1,
            parts.ws.tl_feat_gated_1,
        );
        let use_eff = cfg.backbone.enable_bank_rotor_adapter
            && bk_ref.adapter_b1_t.len() >= cfg.backbone.n_b1_2d
            && parts.ws.b1_eff_re.len() >= cfg.backbone.n_b1_2d;
        let (s_b1r, s_b1i, s_b2x, s_b2y, s_b2z): (&[f32], &[f32], &[f32], &[f32], &[f32]) = if use_eff {
            (
                parts.ws.b1_eff_re,
                parts.ws.b1_eff_im,
                parts.ws.b2_eff_x,
                parts.ws.b2_eff_y,
                parts.ws.b2_eff_z,
            )
        } else {
            (parts.ws.b1_re, parts.ws.b1_im, parts.ws.b2_x, parts.ws.b2_y, parts.ws.b2_z)
        };
        thought_loop_twist_forward_soa(
            &cfg.backbone,
            ein,
            bb_ref.tl_w_down,
            bb_ref.tl_u_b1,
            bb_ref.tl_u_b2x,
            bb_ref.tl_u_b2y,
            bb_ref.tl_u_b2z,
            parts.ws.tl_feat_gated_1,
            s_b1r,
            s_b1i,
            s_b2x,
            s_b2y,
            s_b2z,
            parts.ws.tl_z,
            parts.ws.tl_dz,
            parts.ws.tl_t1,
            parts.ws.tl_g2x,
            parts.ws.tl_g2y,
            parts.ws.tl_g2z,
            parts.ws.tl_b1_re,
            parts.ws.tl_b1_im,
            parts.ws.tl_b2_x,
            parts.ws.tl_b2_y,
            parts.ws.tl_b2_z,
        );
        // Pass 2: Re-evaluate P1 nonlinear invariants + RMSNorm on orthogonally twisted rotors
        assemble_gated_features_soa(
            &cfg.backbone,
            ein,
            parts.input.out_feat,
            parts.ws.b0_x,
            parts.ws.b0_y,
            parts.ws.b0_z,
            parts.ws.tl_b1_re,
            parts.ws.tl_b1_im,
            parts.ws.tl_b2_x,
            parts.ws.tl_b2_y,
            parts.ws.tl_b2_z,
            parts.ws.bf_x0,
            parts.ws.bf_x1,
            parts.ws.bf_x2,
            parts.ws.bf_x3,
            parts.ws.fp_re,
            parts.ws.fp_im,
            parts.ws.pt_y,
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            parts.ws.nl_raw,
            bk_ref.gate_logits,
            parts.ws.norm_inv,
            parts.ws.bf_norm_inv,
            parts.ws.fp_norm_inv,
            parts.ws.pt_norm_inv,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.feat_normed,
            parts.ws.feat_gated,
        );
    } else {
        assemble_gated_features_soa(
            &cfg.backbone,
            ein,
            parts.input.out_feat,
            parts.ws.b0_x,
            parts.ws.b0_y,
            parts.ws.b0_z,
            parts.ws.b1_re,
            parts.ws.b1_im,
            parts.ws.b2_x,
            parts.ws.b2_y,
            parts.ws.b2_z,
            parts.ws.bf_x0,
            parts.ws.bf_x1,
            parts.ws.bf_x2,
            parts.ws.bf_x3,
            parts.ws.fp_re,
            parts.ws.fp_im,
            parts.ws.pt_y,
            bk_ref.adapter_b1_t,
            bk_ref.adapter_b2_gx,
            bk_ref.adapter_b2_gy,
            bk_ref.adapter_b2_gz,
            parts.ws.b1_eff_re,
            parts.ws.b1_eff_im,
            parts.ws.b2_eff_x,
            parts.ws.b2_eff_y,
            parts.ws.b2_eff_z,
            parts.ws.nl_raw,
            bk_ref.gate_logits,
            parts.ws.norm_inv,
            parts.ws.bf_norm_inv,
            parts.ws.fp_norm_inv,
            parts.ws.pt_norm_inv,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.feat_normed,
            parts.ws.feat_gated,
        );
    }

    refresh_heads_parts(cfg, active, domain, banks, parts, mask);
}

#[axiom_zero]
#[inline]
fn head_backward_parts(
    cfg: &EngineConfig,
    active: usize,
    domain: FeedbackDomain,
    banks: &[BankMeta],
    parts: &mut ArenaPartsMut<'_>,
    logit_errs: &[f32],
    reg_errs: &[f32],
) {
    let fdim = cfg.feat_dim();
    let blend_dim = cfg.blend_feat_dim();
    let exact = cfg.backbone.exact_inv_sqrt;
    let bk_ref = parts.bank_active.as_ref();
    head_backward_to_feat(
        &cfg.head,
        fdim,
        exact,
        &bk_ref,
        parts.ws.feat_gated,
        logit_errs,
        reg_errs,
        parts.ws.grad_feat,
    );
    let bb_n = cfg.active_blend_banks();
    if bb_n > 0 {
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        parts.ws.g_blend_actor_u.fill(0.0);
        parts.ws.g_blend_reg_u.fill(0.0);
        for b in 0..bb_n {
            let (allow_a, allow_r) = banks
                .get(b)
                .map(|m| (bank_blend_eligible(m, domain, true), bank_blend_eligible(m, domain, false)))
                .unwrap_or((false, false));
            if b == active || (!allow_a && !allow_r) {
                continue;
            }
            if let Some(oth) = carve_other_bank_ref(parts.pre_banks, parts.post_banks, cfg, active, b) {
                let ua = total_get_copy(bk_ref.blend_actor_u, b, 0.0);
                let ur = total_get_copy(bk_ref.blend_reg_u, b, 0.0);
                let ol = parts.ws.blend_other_logits.get(b.saturating_mul(na)..b.saturating_mul(na) + na).unwrap_or(&[]);
                let or = parts.ws.blend_other_reg.get(b.saturating_mul(k_reg)..b.saturating_mul(k_reg) + k_reg).unwrap_or(&[]);
                let (gua, gur) = head_blend_backward_other_bank(
                    &cfg.head,
                    fdim,
                    blend_dim,
                    exact,
                    allow_a,
                    allow_r,
                    &oth,
                    ua,
                    ur,
                    ol,
                    or,
                    logit_errs,
                    reg_errs,
                    parts.ws.grad_feat,
                );
                if b < parts.ws.g_blend_actor_u.len() {
                    let _ = total_set(parts.ws.g_blend_actor_u, b, gua);
                }
                if b < parts.ws.g_blend_reg_u.len() {
                    let _ = total_set(parts.ws.g_blend_reg_u, b, gur);
                }
            }
        }
    }
}

#[axiom_zero]
#[inline]
fn head_backward_parts_ws_cls(
    cfg: &EngineConfig,
    active: usize,
    banks: &[BankMeta],
    parts: &mut ArenaPartsMut<'_>,
) {
    let fdim = cfg.feat_dim();
    let blend_dim = cfg.blend_feat_dim();
    let exact = cfg.backbone.exact_inv_sqrt;
    let bk_ref = parts.bank_active.as_ref();
    head_backward_to_feat(
        &cfg.head,
        fdim,
        exact,
        &bk_ref,
        parts.ws.feat_gated,
        parts.ws.logit_errs,
        &[],
        parts.ws.grad_feat,
    );
    let bb_n = cfg.active_blend_banks();
    if bb_n > 0 {
        let na = cfg.head.sanitized_classes();
        parts.ws.g_blend_actor_u.fill(0.0);
        for b in 0..bb_n {
            let allow_a = banks
                .get(b)
                .map(|m| bank_blend_eligible(m, FeedbackDomain::Classification, true))
                .unwrap_or(false);
            if b == active || !allow_a {
                continue;
            }
            if let Some(oth) = carve_other_bank_ref(parts.pre_banks, parts.post_banks, cfg, active, b) {
                let ua = total_get_copy(bk_ref.blend_actor_u, b, 0.0);
                let ol = parts.ws.blend_other_logits.get(b.saturating_mul(na)..b.saturating_mul(na) + na).unwrap_or(&[]);
                let (gua, _) = head_blend_backward_other_bank(
                    &cfg.head,
                    fdim,
                    blend_dim,
                    exact,
                    true,
                    false,
                    &oth,
                    ua,
                    0.0,
                    ol,
                    &[],
                    parts.ws.logit_errs,
                    &[],
                    parts.ws.grad_feat,
                );
                if b < parts.ws.g_blend_actor_u.len() {
                    let _ = total_set(parts.ws.g_blend_actor_u, b, gua);
                }
            }
        }
    }
}

#[axiom_zero]
#[inline]
fn head_backward_parts_ws_reg(
    cfg: &EngineConfig,
    active: usize,
    banks: &[BankMeta],
    parts: &mut ArenaPartsMut<'_>,
) {
    let fdim = cfg.feat_dim();
    let blend_dim = cfg.blend_feat_dim();
    let exact = cfg.backbone.exact_inv_sqrt;
    let bk_ref = parts.bank_active.as_ref();
    head_backward_to_feat(
        &cfg.head,
        fdim,
        exact,
        &bk_ref,
        parts.ws.feat_gated,
        &[],
        parts.ws.reg_errs,
        parts.ws.grad_feat,
    );
    let bb_n = cfg.active_blend_banks();
    if bb_n > 0 {
        let k_reg = cfg.head.sanitized_reg_dim();
        parts.ws.g_blend_reg_u.fill(0.0);
        for b in 0..bb_n {
            let allow_r = banks
                .get(b)
                .map(|m| bank_blend_eligible(m, FeedbackDomain::Regression, false))
                .unwrap_or(false);
            if b == active || !allow_r {
                continue;
            }
            if let Some(oth) = carve_other_bank_ref(parts.pre_banks, parts.post_banks, cfg, active, b) {
                let ur = total_get_copy(bk_ref.blend_reg_u, b, 0.0);
                let or = parts.ws.blend_other_reg.get(b.saturating_mul(k_reg)..b.saturating_mul(k_reg) + k_reg).unwrap_or(&[]);
                let (_, gur) = head_blend_backward_other_bank(
                    &cfg.head,
                    fdim,
                    blend_dim,
                    exact,
                    false,
                    true,
                    &oth,
                    0.0,
                    ur,
                    &[],
                    or,
                    &[],
                    parts.ws.reg_errs,
                    parts.ws.grad_feat,
                );
                if b < parts.ws.g_blend_reg_u.len() {
                    let _ = total_set(parts.ws.g_blend_reg_u, b, gur);
                }
            }
        }
    }
}

#[axiom_zero]
#[inline]
fn head_backward_parts_ws_rl(
    cfg: &EngineConfig,
    active: usize,
    banks: &[BankMeta],
    parts: &mut ArenaPartsMut<'_>,
    reg_errs: &[f32],
) {
    let fdim = cfg.feat_dim();
    let blend_dim = cfg.blend_feat_dim();
    let exact = cfg.backbone.exact_inv_sqrt;
    let bk_ref = parts.bank_active.as_ref();
    head_backward_to_feat(
        &cfg.head,
        fdim,
        exact,
        &bk_ref,
        parts.ws.feat_gated,
        parts.ws.logit_errs,
        reg_errs,
        parts.ws.grad_feat,
    );
    let bb_n = cfg.active_blend_banks();
    if bb_n > 0 {
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        parts.ws.g_blend_actor_u.fill(0.0);
        parts.ws.g_blend_reg_u.fill(0.0);
        // For RL critic blending trace use unscaled reg_err = [1.0] (matching e_reg_w += feat_gated)
        let crit_one = [1.0_f32];
        for b in 0..bb_n {
            let allow_rl = banks
                .get(b)
                .map(|m| bank_blend_eligible(m, FeedbackDomain::Reinforcement, true))
                .unwrap_or(false);
            if b == active || !allow_rl {
                continue;
            }
            if let Some(oth) = carve_other_bank_ref(parts.pre_banks, parts.post_banks, cfg, active, b) {
                let ua = total_get_copy(bk_ref.blend_actor_u, b, 0.0);
                let ur = total_get_copy(bk_ref.blend_reg_u, b, 0.0);
                let ol = parts.ws.blend_other_logits.get(b.saturating_mul(na)..b.saturating_mul(na) + na).unwrap_or(&[]);
                let or = parts.ws.blend_other_reg.get(b.saturating_mul(k_reg)..b.saturating_mul(k_reg) + k_reg).unwrap_or(&[]);
                let (gua, _) = head_blend_backward_other_bank(
                    &cfg.head,
                    fdim,
                    blend_dim,
                    exact,
                    true,
                    true,
                    &oth,
                    ua,
                    ur,
                    ol,
                    or,
                    parts.ws.logit_errs,
                    reg_errs,
                    parts.ws.grad_feat,
                );
                let (_, d_ar) = crate::modular::heads::blend_alpha_and_deriv(ur, exact);
                let gur = sanitize_f32(
                    d_ar * total_get_copy(&crit_one, 0, 1.0) * total_get_copy(or, 0, 0.0),
                )
                .clamp(-8.0, 8.0);
                if b < parts.ws.g_blend_actor_u.len() {
                    let _ = total_set(parts.ws.g_blend_actor_u, b, gua);
                }
                if b < parts.ws.g_blend_reg_u.len() {
                    let _ = total_set(parts.ws.g_blend_reg_u, b, gur);
                }
            }
        }
    }
}

#[axiom_zero]
#[inline]
fn backward_parts(cfg: &EngineConfig, parts: &mut ArenaPartsMut<'_>) {
    let ein = cfg.input.eff_in_dim();
    let bk_ref = parts.bank_active.as_ref();
    let bb_ref = parts.bb_active.as_ref();
    if cfg.backbone.active_thought_rank() > 0 {
        // 1. Pass-2 backward through Band Gates, P1 NL, RMSNorm -> grad_b1/b2 (= dJ/d(tl_b1/b2))
        backward_features_only_soa(
            &cfg.backbone,
            ein,
            parts.ws.norm_inv,
            parts.ws.bf_norm_inv,
            parts.ws.fp_norm_inv,
            parts.ws.pt_norm_inv,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.feat_normed,
            parts.ws.grad_feat,
            parts.ws.grad_nl_raw,
            parts.ws.grad_b1_re,
            parts.ws.grad_b1_im,
            parts.ws.grad_b2_x,
            parts.ws.grad_b2_y,
            parts.ws.grad_b2_z,
            parts.ws.grad_bf_x0,
            parts.ws.grad_bf_x1,
            parts.ws.grad_bf_x2,
            parts.ws.grad_bf_x3,
            parts.ws.grad_fp_re,
            parts.ws.grad_fp_im,
            parts.ws.grad_pt_y,
            parts.ws.g_gates,
            false,
        );
        // 2. Exact backward through Orthogonal Cayley Twist + Thought Bottleneck
        let use_eff = cfg.backbone.enable_bank_rotor_adapter
            && bk_ref.adapter_b1_t.len() >= cfg.backbone.n_b1_2d
            && parts.ws.b1_eff_re.len() >= cfg.backbone.n_b1_2d;
        let (s_b1r, s_b1i, s_b2x, s_b2y, s_b2z): (&[f32], &[f32], &[f32], &[f32], &[f32]) = if use_eff {
            (
                parts.ws.b1_eff_re,
                parts.ws.b1_eff_im,
                parts.ws.b2_eff_x,
                parts.ws.b2_eff_y,
                parts.ws.b2_eff_z,
            )
        } else {
            (parts.ws.b1_re, parts.ws.b1_im, parts.ws.b2_x, parts.ws.b2_y, parts.ws.b2_z)
        };
        thought_loop_twist_backward_soa(
            &cfg.backbone,
            ein,
            bb_ref.tl_w_down,
            bb_ref.tl_u_b1,
            bb_ref.tl_u_b2x,
            bb_ref.tl_u_b2y,
            bb_ref.tl_u_b2z,
            parts.ws.tl_feat_gated_1,
            s_b1r,
            s_b1i,
            s_b2x,
            s_b2y,
            s_b2z,
            parts.ws.tl_z,
            parts.ws.tl_dz,
            parts.ws.tl_t1,
            parts.ws.tl_g2x,
            parts.ws.tl_g2y,
            parts.ws.tl_g2z,
            parts.ws.grad_b1_re,
            parts.ws.grad_b1_im,
            parts.ws.grad_b2_x,
            parts.ws.grad_b2_y,
            parts.ws.grad_b2_z,
            parts.ws.tl_d_b1_re,
            parts.ws.tl_d_b1_im,
            parts.ws.tl_d_b2_x,
            parts.ws.tl_d_b2_y,
            parts.ws.tl_d_b2_z,
            parts.ws.tl_grad_feat_1,
            parts.ws.g_bb.tl_w_down,
            parts.ws.g_bb.tl_u_b1,
            parts.ws.g_bb.tl_u_b2x,
            parts.ws.g_bb.tl_u_b2y,
            parts.ws.g_bb.tl_u_b2z,
        );
        // Seed grad_b1/b2 with direct orthogonal-twist path `tl_d_b1/b2`, then accumulate Pass-1 indirect path!
        copy_slice(parts.ws.tl_d_b1_re, parts.ws.grad_b1_re);
        copy_slice(parts.ws.tl_d_b1_im, parts.ws.grad_b1_im);
        copy_slice(parts.ws.tl_d_b2_x, parts.ws.grad_b2_x);
        copy_slice(parts.ws.tl_d_b2_y, parts.ws.grad_b2_y);
        copy_slice(parts.ws.tl_d_b2_z, parts.ws.grad_b2_z);
        // 3. Pass-1 backward (accumulating into g_gates, grad_b1/b2, grad_bf/fp/pt!)
        backward_features_only_soa(
            &cfg.backbone,
            ein,
            parts.ws.tl_norm_inv_1,
            parts.ws.tl_bf_norm_inv_1,
            parts.ws.tl_fp_norm_inv_1,
            parts.ws.tl_pt_norm_inv_1,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.tl_feat_normed_1,
            parts.ws.tl_grad_feat_1,
            parts.ws.grad_nl_raw,
            parts.ws.grad_b1_re,
            parts.ws.grad_b1_im,
            parts.ws.grad_b2_x,
            parts.ws.grad_b2_y,
            parts.ws.grad_b2_z,
            parts.ws.grad_bf_x0,
            parts.ws.grad_bf_x1,
            parts.ws.grad_bf_x2,
            parts.ws.grad_bf_x3,
            parts.ws.grad_fp_re,
            parts.ws.grad_fp_im,
            parts.ws.grad_pt_y,
            parts.ws.g_gates,
            true,
        );
        // 4. Optional P2 adapter backward + RTRL sensitivity projection ONCE on exact summed gradients!
        backward_adapter_and_rtrl_soa(
            &cfg.backbone,
            ein,
            parts.ws.b1_re,
            parts.ws.b1_im,
            parts.ws.b2_x,
            parts.ws.b2_y,
            parts.ws.b2_z,
            bb_ref.pt_beta_u,
            parts.ws.pt_h,
            bk_ref.adapter_b1_t,
            bk_ref.adapter_b2_gx,
            bk_ref.adapter_b2_gy,
            bk_ref.adapter_b2_gz,
            parts.ws.grad_b1_re,
            parts.ws.grad_b1_im,
            parts.ws.grad_b2_x,
            parts.ws.grad_b2_y,
            parts.ws.grad_b2_z,
            parts.ws.grad_bf_x0,
            parts.ws.grad_bf_x1,
            parts.ws.grad_bf_x2,
            parts.ws.grad_bf_x3,
            parts.ws.grad_fp_re,
            parts.ws.grad_fp_im,
            parts.ws.grad_pt_y,
            parts.ws.g_adapter_b1_t,
            parts.ws.g_adapter_b2_gx,
            parts.ws.g_adapter_b2_gy,
            parts.ws.g_adapter_b2_gz,
            &parts.ws.sens,
            &mut parts.ws.g_bb,
        );
    } else {
        backward_backbone_soa(
            &cfg.backbone,
            ein,
            parts.ws.b1_re,
            parts.ws.b1_im,
            parts.ws.b2_x,
            parts.ws.b2_y,
            parts.ws.b2_z,
            bb_ref.pt_beta_u,
            parts.ws.pt_h,
            bk_ref.adapter_b1_t,
            bk_ref.adapter_b2_gx,
            bk_ref.adapter_b2_gy,
            bk_ref.adapter_b2_gz,
            parts.ws.norm_inv,
            parts.ws.bf_norm_inv,
            parts.ws.fp_norm_inv,
            parts.ws.pt_norm_inv,
            parts.ws.gate_val,
            parts.ws.gate_deriv,
            parts.ws.feat_normed,
            parts.ws.grad_feat,
            parts.ws.grad_nl_raw,
            parts.ws.grad_b1_re,
            parts.ws.grad_b1_im,
            parts.ws.grad_b2_x,
            parts.ws.grad_b2_y,
            parts.ws.grad_b2_z,
            parts.ws.grad_bf_x0,
            parts.ws.grad_bf_x1,
            parts.ws.grad_bf_x2,
            parts.ws.grad_bf_x3,
            parts.ws.grad_fp_re,
            parts.ws.grad_fp_im,
            parts.ws.grad_pt_y,
            parts.ws.g_gates,
            parts.ws.g_adapter_b1_t,
            parts.ws.g_adapter_b2_gx,
            parts.ws.g_adapter_b2_gy,
            parts.ws.g_adapter_b2_gz,
            &parts.ws.sens,
            &mut parts.ws.g_bb,
        );
    }
}

#[axiom_zero]
#[inline]
fn apply_backbone_and_gate_rmsprop_parts(
    cfg: &EngineConfig,
    active: usize,
    parts: &mut ArenaPartsMut<'_>,
    use_elig: bool,
    grad_scale: f32,
    lr_mult: f32,
    bb_gate: f32,
) {
    let ein = cfg.input.eff_in_dim();
    let lr_base = sanitize_f32(cfg.backbone.rtrl_lr * lr_mult);
    let wd = cfg.backbone.weight_decay;
    let exact = cfg.backbone.exact_inv_sqrt;
    let nl_on = cfg.backbone.nl_dim() > 0;
    let ad_on = cfg.backbone.enable_bank_rotor_adapter;
    let anchor_scale = if cfg.backbone.shared_backbone && ad_on && active > 0 {
        0.60_f32
    } else {
        1.0_f32
    };
    let bb_lr = sanitize_f32(lr_base * anchor_scale * sanitize_f32(bb_gate).clamp(0.30, 1.0));

    // 1. Active bank gates + optional P2 adapter (using shared `opt_head` scratchpad!)
    for b in 0..MODULAR_NUM_BANDS {
        if b == 4 && !nl_on {
            continue;
        }
        let raw_g = if use_elig {
            total_get_copy(parts.ws.e_gates, b, 0.0)
        } else {
            total_get_copy(parts.ws.g_gates, b, 0.0)
        };
        if let (Some(p), Some(v)) = (parts.bank_active.gate_logits.get_mut(b), parts.opt_head.v_gates.get_mut(b)) {
            rmsprop_step(p, v, raw_g * grad_scale, lr_base * 1.5, wd * 0.25, 4.0, exact);
        }
    }

    if ad_on && !parts.bank_active.adapter_b1_t.is_empty() {
        let ad_lr = sanitize_f32(lr_base * 0.50);
        for k in 0..cfg.backbone.n_b1_2d {
            let g = if use_elig {
                total_get_copy(parts.ws.e_adapter_b1_t, k, 0.0)
            } else {
                total_get_copy(parts.ws.g_adapter_b1_t, k, 0.0)
            };
            if let (Some(p), Some(v)) = (parts.bank_active.adapter_b1_t.get_mut(k), parts.opt_head.v_adapter_b1_t.get_mut(k)) {
                rmsprop_step(p, v, g * grad_scale, ad_lr, wd * 0.5, 4.0, exact);
            }
        }
        for s in 0..cfg.backbone.n_b2_3d {
            let (gx, gy, gz) = if use_elig {
                (
                    total_get_copy(parts.ws.e_adapter_b2_gx, s, 0.0),
                    total_get_copy(parts.ws.e_adapter_b2_gy, s, 0.0),
                    total_get_copy(parts.ws.e_adapter_b2_gz, s, 0.0),
                )
            } else {
                (
                    total_get_copy(parts.ws.g_adapter_b2_gx, s, 0.0),
                    total_get_copy(parts.ws.g_adapter_b2_gy, s, 0.0),
                    total_get_copy(parts.ws.g_adapter_b2_gz, s, 0.0),
                )
            };
            if let (Some(p), Some(v)) = (parts.bank_active.adapter_b2_gx.get_mut(s), parts.opt_head.v_adapter_b2_gx.get_mut(s)) {
                rmsprop_step(p, v, gx * grad_scale, ad_lr, wd * 0.5, 4.0, exact);
            }
            if let (Some(p), Some(v)) = (parts.bank_active.adapter_b2_gy.get_mut(s), parts.opt_head.v_adapter_b2_gy.get_mut(s)) {
                rmsprop_step(p, v, gy * grad_scale, ad_lr, wd * 0.5, 4.0, exact);
            }
            if let (Some(p), Some(v)) = (parts.bank_active.adapter_b2_gz.get_mut(s), parts.opt_head.v_adapter_b2_gz.get_mut(s)) {
                rmsprop_step(p, v, gz * grad_scale, ad_lr, wd * 0.5, 4.0, exact);
            }
        }
    }

    // 2. Recurrent backbone B1+B2 (using single shared `opt_bb` scratchpad!)
    let src_grads = if use_elig { &parts.ws.e_bb } else { &parts.ws.g_bb };
    apply_backbone_rmsprop_soa(
        &cfg.backbone,
        ein,
        &mut parts.bb_active,
        &mut parts.opt_bb,
        src_grads,
        grad_scale,
        bb_lr,
    );
}

#[axiom_zero]
#[inline]
fn refresh_heads_parts(
    cfg: &EngineConfig,
    active: usize,
    domain: FeedbackDomain,
    banks: &[BankMeta],
    parts: &mut ArenaPartsMut<'_>,
    mask: Option<&[bool]>,
) {
    let fdim = cfg.feat_dim();
    let blend_dim = cfg.blend_feat_dim();
    let exact = cfg.backbone.exact_inv_sqrt;
    let bk_ref = parts.bank_active.as_ref();
    head_forward_into(
        &cfg.head,
        fdim,
        exact,
        &bk_ref,
        parts.ws.feat_gated,
        mask,
        parts.ws.logits,
        parts.ws.probs,
        parts.ws.psis,
        parts.ws.reg_pred,
    );
    let bb_n = cfg.active_blend_banks();
    if bb_n > 0 {
        let na = cfg.head.sanitized_classes();
        let k_reg = cfg.head.sanitized_reg_dim();
        let mut blended_cls = false;
        let mut blended_cont = false;
        for b in 0..bb_n {
            let (allow_a, allow_r) = banks
                .get(b)
                .map(|m| (bank_blend_eligible(m, domain, true), bank_blend_eligible(m, domain, false)))
                .unwrap_or((false, false));
            if b == active || (!allow_a && !allow_r) {
                continue;
            }
            if let Some(oth) = carve_other_bank_ref(parts.pre_banks, parts.post_banks, cfg, active, b) {
                let ua = total_get_copy(bk_ref.blend_actor_u, b, 0.0);
                let ur = total_get_copy(bk_ref.blend_reg_u, b, 0.0);
                let l_off = b.saturating_mul(na);
                let r_off = b.saturating_mul(k_reg);
                let ol = parts.ws.blend_other_logits.get_mut(l_off..l_off + na).unwrap_or(&mut []);
                let or = parts.ws.blend_other_reg.get_mut(r_off..r_off + k_reg).unwrap_or(&mut []);
                head_blend_accumulate_other_bank(
                    &cfg.head,
                    fdim,
                    blend_dim,
                    exact,
                    allow_a,
                    allow_r,
                    &oth,
                    ua,
                    ur,
                    parts.ws.feat_gated,
                    ol,
                    or,
                    parts.ws.logits,
                    parts.ws.reg_pred,
                );
                if allow_a && cfg.head.kind.has_classifier() {
                    blended_cls = true;
                } else if allow_a && cfg.head.kind.has_continuous_actor() {
                    blended_cont = true;
                }
            }
        }
        if blended_cls {
            rational_probs_p4_masked_into(parts.ws.logits, mask, parts.ws.probs, parts.ws.psis);
        } else if blended_cont {
            for j in 0..na {
                let z = total_get_copy(parts.ws.logits, j, 0.0);
                let (mu, dmu_dz) = rational_sat_and_deriv(z, exact);
                let _ = total_set(parts.ws.probs, j, mu);
                let _ = total_set(parts.ws.psis, j, dmu_dz);
            }
        }
    }
}

#[axiom_zero]
#[inline]
fn add_instant_grads_to_elig_parts(parts: &mut ArenaPartsMut<'_>) {
    let add_bounded = |dst: &mut [f32], src: &[f32]| {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = sanitize_f32(*d + s).clamp(-16.0, 16.0);
        }
    };
    add_bounded(parts.ws.e_gates, parts.ws.g_gates);
    add_bounded(parts.ws.e_adapter_b1_t, parts.ws.g_adapter_b1_t);
    add_bounded(parts.ws.e_adapter_b2_gx, parts.ws.g_adapter_b2_gx);
    add_bounded(parts.ws.e_adapter_b2_gy, parts.ws.g_adapter_b2_gy);
    add_bounded(parts.ws.e_adapter_b2_gz, parts.ws.g_adapter_b2_gz);
    add_bounded(parts.ws.e_blend_actor_u, parts.ws.g_blend_actor_u);
    add_bounded(parts.ws.e_blend_reg_u, parts.ws.g_blend_reg_u);

    add_bounded(parts.ws.e_bb.b1_alpha, parts.ws.g_bb.b1_alpha);
    add_bounded(parts.ws.e_bb.b1_omega, parts.ws.g_bb.b1_omega);
    add_bounded(parts.ws.e_bb.b1_in_w, parts.ws.g_bb.b1_in_w);
    add_bounded(parts.ws.e_bb.b1_beta, parts.ws.g_bb.b1_beta);
    add_bounded(parts.ws.e_bb.b1_bdelta, parts.ws.g_bb.b1_bdelta);
    add_bounded(parts.ws.e_bb.b1_sel_w, parts.ws.g_bb.b1_sel_w);
    add_bounded(parts.ws.e_bb.b1_qfb_re, parts.ws.g_bb.b1_qfb_re);
    add_bounded(parts.ws.e_bb.b1_qfb_im, parts.ws.g_bb.b1_qfb_im);
    add_bounded(parts.ws.e_bb.b1_vdr_re, parts.ws.g_bb.b1_vdr_re);
    add_bounded(parts.ws.e_bb.b1_vdr_im, parts.ws.g_bb.b1_vdr_im);

    add_bounded(parts.ws.e_bb.b2_alpha, parts.ws.g_bb.b2_alpha);
    add_bounded(parts.ws.e_bb.b2_omega, parts.ws.g_bb.b2_omega);
    add_bounded(parts.ws.e_bb.b2_in_w, parts.ws.g_bb.b2_in_w);
    add_bounded(parts.ws.e_bb.b2_beta, parts.ws.g_bb.b2_beta);
    add_bounded(parts.ws.e_bb.b2_bdelta, parts.ws.g_bb.b2_bdelta);
    add_bounded(parts.ws.e_bb.b2_sel_w, parts.ws.g_bb.b2_sel_w);
    add_bounded(parts.ws.e_bb.b2_qfb_x, parts.ws.g_bb.b2_qfb_x);
    add_bounded(parts.ws.e_bb.b2_qfb_y, parts.ws.g_bb.b2_qfb_y);
    add_bounded(parts.ws.e_bb.b2_qfb_z, parts.ws.g_bb.b2_qfb_z);
    add_bounded(parts.ws.e_bb.b2_vdr_x, parts.ws.g_bb.b2_vdr_x);
    add_bounded(parts.ws.e_bb.b2_vdr_y, parts.ws.g_bb.b2_vdr_y);
    add_bounded(parts.ws.e_bb.b2_vdr_z, parts.ws.g_bb.b2_vdr_z);

    add_bounded(parts.ws.e_bb.bf_alpha, parts.ws.g_bb.bf_alpha);
    add_bounded(parts.ws.e_bb.bf_th, parts.ws.g_bb.bf_th);
    add_bounded(parts.ws.e_bb.bf_u2, parts.ws.g_bb.bf_u2);
    add_bounded(parts.ws.e_bb.bf_u3, parts.ws.g_bb.bf_u3);
    add_bounded(parts.ws.e_bb.bf_in_w, parts.ws.g_bb.bf_in_w);

    add_bounded(parts.ws.e_bb.fp_alpha, parts.ws.g_bb.fp_alpha);
    add_bounded(parts.ws.e_bb.fp_omega, parts.ws.g_bb.fp_omega);
    add_bounded(parts.ws.e_bb.fp_in_w, parts.ws.g_bb.fp_in_w);

    add_bounded(parts.ws.e_bb.pt_beta_u, parts.ws.g_bb.pt_beta_u);
    add_bounded(parts.ws.e_bb.pt_in_w, parts.ws.g_bb.pt_in_w);

    add_bounded(parts.ws.e_bb.tl_w_down, parts.ws.g_bb.tl_w_down);
    add_bounded(parts.ws.e_bb.tl_u_b1, parts.ws.g_bb.tl_u_b1);
    add_bounded(parts.ws.e_bb.tl_u_b2x, parts.ws.g_bb.tl_u_b2x);
    add_bounded(parts.ws.e_bb.tl_u_b2y, parts.ws.g_bb.tl_u_b2y);
    add_bounded(parts.ws.e_bb.tl_u_b2z, parts.ws.g_bb.tl_u_b2z);
}

#[axiom_zero]
#[inline]
fn apply_td_delta_parts<B: BankMetaStore>(
    cfg: &EngineConfig,
    regime: &mut RegimeController<B>,
    active: usize,
    parts: &mut ArenaPartsMut<'_>,
    td_err: f32,
) {
    let td_sq = sanitize_f32(td_err * td_err);
    let surp_mult = regime.surprise_rl_step(&cfg.regime, td_sq);
    let (g_lyap, w_act_rl, w_rtrl_rl) =
        regime.p4_step_gates(&cfg.regime, td_sq, FeedbackDomain::Reinforcement);

    let wd = cfg.backbone.weight_decay;
    let na = cfg.head.sanitized_classes();
    let fdim = cfg.feat_dim();
    let ent = cfg.head.entropy_beta;
    let exact = cfg.backbone.exact_inv_sqrt;

    let feat_norm_sq = sanitize_f32(fast_dot(parts.ws.feat_gated, parts.ws.feat_gated));
    let inv_nlms = total_div_unit_shifted_f32(1.0, feat_norm_sq);
    let ro_lr = sanitize_f32(cfg.head.ro_lr * 4.5 * surp_mult * w_act_rl * inv_nlms);
    let c_lr = sanitize_f32(cfg.head.critic_lr * 3.0 * w_act_rl * inv_nlms);

    if !parts.bank_active.actor_w.is_empty() && na > 0 {
        if cfg.head.kind.has_continuous_actor() {
            let sig_lr = sanitize_f32(cfg.head.ro_lr * 0.4 * surp_mult * w_act_rl);
            for j in 0..na {
                let eb = total_get_copy(parts.ws.e_actor_b, j, 0.0);
                if let Some(pb) = parts.bank_active.actor_b.get_mut(j) {
                    nlms_step(pb, td_err * eb, 0.5 * ro_lr, 0.0, 4.0);
                }
                let off = j.saturating_mul(fdim);
                if let (Some(aw), Some(ew)) = (
                    parts.bank_active.actor_w.get_mut(off..off + fdim),
                    parts.ws.e_actor_w.get(off..off + fdim),
                ) {
                    for (pw, &ew_i) in aw.iter_mut().zip(ew.iter()) {
                        nlms_step(pw, td_err * ew_i, ro_lr, wd, 8.0);
                    }
                }
                if let (Some(ps), Some(vs)) = (
                    parts.bank_active.cont_log_sigma.get_mut(j),
                    parts.opt_head.v_cont_log_sigma.get_mut(j),
                ) {
                    let (rp, drp_ds) = rational_pos_and_deriv(*ps);
                    let raw_sig = sanitize_f32(0.5 * rp);
                    let sig_j = total_clamp_f32(raw_sig, 0.05, 1.0);
                    let dsig_ds = if raw_sig > 0.05 && raw_sig < 1.0 {
                        sanitize_f32(0.5 * drp_ds)
                    } else {
                        0.0
                    };
                    let d_ent_ds = total_div_f32(dsig_ds, sig_j, 0.0);
                    let esig = total_get_copy(parts.ws.e_cont_log_sigma, j, 0.0);
                    let g_sig = sanitize_f32(td_err * esig + ent * d_ent_ds);
                    rmsprop_step(ps, vs, g_sig, sig_lr, 0.002, 4.0, exact);
                }
            }
        } else {
            let mut active_cnt = 0usize;
            for c in 0..na {
                if total_get_copy(parts.ws.psis, c, 0.0) > 0.0 {
                    active_cnt = active_cnt.saturating_add(1);
                }
            }
            let inv_na = total_div_f32(1.0, active_cnt.max(1) as f32, 0.5);
            for c in 0..na {
                let eb = total_get_copy(parts.ws.e_actor_b, c, 0.0);
                let psi = total_get_copy(parts.ws.psis, c, 0.0);
                let pr = total_get_copy(parts.ws.probs, c, 0.0);
                let ent_b = ent * psi * (inv_na - pr);
                if let Some(pb) = parts.bank_active.actor_b.get_mut(c) {
                    nlms_step(pb, td_err * eb + ent_b, 0.5 * ro_lr, 0.0, 4.0);
                }
                let off = c.saturating_mul(fdim);
                if let (Some(aw), Some(ew), Some(fg)) = (
                    parts.bank_active.actor_w.get_mut(off..off + fdim),
                    parts.ws.e_actor_w.get(off..off + fdim),
                    parts.ws.feat_gated.get(..fdim),
                ) {
                    for ((pw, &ew_i), &f_i) in aw.iter_mut().zip(ew.iter()).zip(fg.iter()) {
                        nlms_step(pw, td_err * ew_i + ent_b * f_i, ro_lr, wd, 8.0);
                    }
                }
            }
        }
    }

    if !parts.bank_active.reg_w.is_empty() && !parts.ws.e_reg_b.is_empty() {
        let ecb = total_get_copy(parts.ws.e_reg_b, 0, 0.0);
        if let Some(cb) = parts.bank_active.reg_b.get_mut(0) {
            nlms_step(cb, td_err * ecb, 0.5 * c_lr, 0.0, 4.0);
        }
        if let (Some(rw), Some(erw)) = (parts.bank_active.reg_w.get_mut(..fdim), parts.ws.e_reg_w.get(..fdim)) {
            for (pw, &ecw) in rw.iter_mut().zip(erw.iter()) {
                nlms_step(pw, td_err * ecw, c_lr, wd, 8.0);
            }
        }
    }

    if cfg.head.enable_bank_blending {
        let banks = regime.banks_slice();
        if !parts.bank_active.blend_actor_u.is_empty() {
            let ba_lr = sanitize_f32(cfg.head.ro_lr * 0.8 * surp_mult * w_act_rl);
            update_bank_blending_rmsprop(
                active,
                banks,
                FeedbackDomain::Reinforcement,
                true,
                parts.bank_active.blend_actor_u,
                parts.opt_head.v_blend_actor_u,
                parts.ws.e_blend_actor_u,
                td_err,
                ba_lr,
                0.015,
                exact,
            );
        }
        if !parts.bank_active.blend_reg_u.is_empty() {
            let br_lr = sanitize_f32(cfg.head.critic_lr * 0.6 * w_act_rl);
            update_bank_blending_rmsprop(
                active,
                banks,
                FeedbackDomain::Reinforcement,
                false,
                parts.bank_active.blend_reg_u,
                parts.opt_head.v_blend_reg_u,
                parts.ws.e_blend_reg_u,
                td_err,
                br_lr,
                0.005,
                exact,
            );
        }
    }

    apply_backbone_and_gate_rmsprop_parts(
        cfg,
        active,
        parts,
        true,
        td_err,
        sanitize_f32(surp_mult * w_rtrl_rl),
        g_lyap,
    );
}

#[axiom_zero]
#[inline]
fn copy_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    if let (Some(s), Some(d)) = (src.get(..n), dst.get_mut(..n)) {
        d.copy_from_slice(s);
    }
}
