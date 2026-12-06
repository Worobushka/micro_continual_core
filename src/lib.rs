#![cfg_attr(not(feature = "std"), no_std)]
// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! MicroContinualCore v0.6.0 — Clean Modular Axiom-Zero Architecture:
//! - `modular`: SoA Slice/Arena `CayleyEngine` (`DynamicEngine`, `StaticEngine`, `ArenaEngine`),
//!   composable `InputStage`, `CayleyBackbone`, `ReadoutHead`, `RegimeController`, `CustomLoss`,
//!   and orthogonal `FaultInjectable` + `XRayTelemetry` traits.
//! - `fractional_od`: Continuous Fractional-Dimension Orthogonal RTRL (`FractionalOdCore`)
//!   with gauge-proof factorized quaternion retraction and rational spectral rank `r_PR(C)`.
//! - `fixed_point`: Strictly integer deterministic `Q8.24 / Q39.24` core (`FixedCayleyCore`).
//! - `algebra` & `math`: Shared `#[axiom_zero]` rational algebraic primitives (0% exp/ln/sin/cos/sqrt).
//! - `memory`: Rational Kerr episodic memory primitives (reserved for M4 `KerrEpisodicOverlay`).

pub mod algebra;
#[cfg(feature = "std")]
pub mod env_hard_pomdp;
pub mod fixed_point;
pub mod fractional_od;
pub mod math;
#[cfg(feature = "std")]
pub mod memory;
pub mod modular;
pub mod serde_bin;

pub use fixed_point::*;
pub use fractional_od::*;
#[cfg(feature = "std")]
pub use modular::{DynamicArena, DynamicEngine, DynamicRolloutState};
pub use modular::{
    required_floats, required_rollout_floats, ArenaEngine, AsymmetricScoreLoss, BackboneConfig,
    BankMeta, BankSwitchOutcome, BartlettPageHinkley, CayleyEngine, CustomLoss, EngineConfig,
    EngineProfile, FaultInjectable, FeedbackDomain, FloatArena, HeadConfig, HeadKind, HuberLoss,
    InputConfig, InputStageKind, MseLoss, RationalMultiLabelLoss, RegimeConfig, RegimeController,
    RolloutState, SeuTarget, SliceRolloutState, StaticArena, StaticEngine, StaticRolloutState,
    StepFeedback, XRaySnapshot, XRayTelemetry,
};
pub use serde_bin::{fnv1a64_bytes, BankQuant, SerdeError};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rational_policy_and_tsallis_exact_gradients() {
        use crate::math::{rational_circle_wave, rational_probs_and_psi_into, rational_probs_into};

        let logits = [1.4_f32, -0.8, 0.25, -2.1];
        let mut probs = [0.0_f32; 4];
        let mut psis = [0.0_f32; 4];
        rational_probs_and_psi_into(&logits, &mut probs, &mut psis);
        let sum_p: f32 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "probs must sum to 1, got {sum_p}");
        assert!(probs.iter().all(|&p| p > 0.0 && p < 1.0));

        let shifted = [logits[0] + 7.5, logits[1] + 7.5, logits[2] + 7.5, logits[3] + 7.5];
        let mut probs_sh = [0.0_f32; 4];
        rational_probs_into(&shifted, &mut probs_sh);
        for a in 0..4 {
            assert!(
                (probs[a] - probs_sh[a]).abs() < 1e-5,
                "shift invariance failed a={a}: {} vs {}",
                probs[a],
                probs_sh[a]
            );
        }

        let eps = 1e-3_f32;
        let chosen = 2usize;
        let sum_p2: f32 = probs.iter().map(|&p| p * p).sum();
        let mut raw_s = [0.0_f32; 4];
        let mut raw_h = [0.0_f32; 4];
        for a in 0..4 {
            let ind = if a == chosen { 1.0_f32 } else { 0.0_f32 };
            raw_s[a] = psis[a] * (ind - probs[a]);
            raw_h[a] = probs[a] * psis[a] * (sum_p2 - probs[a]);
        }
        let mean_s: f32 = raw_s.iter().sum::<f32>() / 4.0;
        let mean_h: f32 = raw_h.iter().sum::<f32>() / 4.0;

        for a in 0..4 {
            let mut lp = logits;
            let mut lm = logits;
            lp[a] += eps;
            lm[a] -= eps;
            let mut pp = [0.0_f32; 4];
            let mut pm = [0.0_f32; 4];
            rational_probs_into(&lp, &mut pp);
            rational_probs_into(&lm, &mut pm);

            let fd_logp = (pp[chosen].ln() - pm[chosen].ln()) / (2.0 * eps);
            let ex_logp = raw_s[a] - mean_s;
            assert!((fd_logp - ex_logp).abs() < 1e-3, "score mismatch a={a}: fd={fd_logp} ex={ex_logp}");

            let h2_p = 0.5 * (1.0 - pp.iter().map(|&x| x * x).sum::<f32>());
            let h2_m = 0.5 * (1.0 - pm.iter().map(|&x| x * x).sum::<f32>());
            let fd_h2 = (h2_p - h2_m) / (2.0 * eps);
            let ex_h2 = raw_h[a] - mean_h;
            assert!((fd_h2 - ex_h2).abs() < 1e-3, "tsallis mismatch a={a}: fd={fd_h2} ex={ex_h2}");
        }

        let (s0, c0) = rational_circle_wave(0.0);
        assert!(s0.abs() < 1e-6 && (c0 - 1.0).abs() < 1e-6);
        for k in -25..=25 {
            let (s, c) = rational_circle_wave((k as f32) * 0.37);
            assert!((s * s + c * c - 1.0).abs() < 1e-5, "circle norm failed at k={k}");
        }
    }

    #[test]
    fn test_rational_p4_softmax_and_pos_gate_derivatives() {
        // 1. Shift invariance, positivity, sum=1, and exact log-derivative psi for rational_probs_p4_into
        let logits = [-3.2_f32, 0.5, 2.1, -0.8, 1.4];
        let shifted: Vec<f32> = logits.iter().map(|v| v + 12.5).collect();
        let (mut p1, mut psi1) = (vec![0.0_f32; 5], vec![0.0_f32; 5]);
        let (mut p2, mut psi2) = (vec![0.0_f32; 5], vec![0.0_f32; 5]);
        math::rational_probs_p4_into(&logits, &mut p1, &mut psi1);
        math::rational_probs_p4_into(&shifted, &mut p2, &mut psi2);
        let sum_p: f32 = p1.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "p4 probs must sum to 1: {sum_p}");
        for i in 0..5 {
            assert!(p1[i] > 0.0 && p1[i].is_finite());
            assert!((p1[i] - p2[i]).abs() < 1e-5, "p4 must be shift-invariant");
            assert!((psi1[i] - psi2[i]).abs() < 1e-5, "p4 psi must be shift-invariant");
        }
        // Check exact finite-diff of log(w(z)) for non-max entries (z < 0)
        let eps = 1e-3_f32;
        for &z in &[-5.0_f32, -2.0, -0.7, -0.1] {
            let mut lp = [0.0_f32; 2];
            let mut lm = [0.0_f32; 2];
            let mut pp = [0.0_f32; 2];
            let mut pm = [0.0_f32; 2];
            let mut psip = [0.0_f32; 2];
            lp[0] = 0.0; lp[1] = z + eps;
            lm[0] = 0.0; lm[1] = z - eps;
            math::rational_probs_p4_into(&lp, &mut pp, &mut psip);
            math::rational_probs_p4_into(&lm, &mut pm, &mut psip);
            let mut p0 = [0.0_f32; 2];
            let mut psi0 = [0.0_f32; 2];
            math::rational_probs_p4_into(&[0.0, z], &mut p0, &mut psi0);
            // d/dz log(p_1 / p_0) == d/dz log(w(z)) == psi(z)
            let fd = ((pp[1] / pp[0]).ln() - (pm[1] / pm[0]).ln()) / (2.0 * eps);
            assert!(
                (fd - psi0[1]).abs() < 2e-3,
                "p4 log-derivative mismatch at z={z}: fd={fd} psi={}",
                psi0[1]
            );
        }

        // 2. Exact C^1 derivative of rational_pos_and_deriv
        for &z in &[-2.5_f32, -0.8, -0.1, 0.2, 0.7] {
            let (vp, _) = math::rational_pos_and_deriv(z + eps);
            let (vm, _) = math::rational_pos_and_deriv(z - eps);
            let (v0, dv) = math::rational_pos_and_deriv(z);
            let fd = (vp - vm) / (2.0 * eps);
            assert!(v0 >= 0.05 && v0 <= 2.0);
            assert!(
                (fd - dv).abs() < 2e-3,
                "rational_pos_and_deriv mismatch at z={z}: fd={fd} an={dv}"
            );
        }
    }


    #[test]
    fn test_inv_sqrt_newton_f32_ten_order_jump() {
        let test_vals = [
            1e-12_f32, 1e-6, 0.003, 0.5, 0.99, 1.0, 1.5, 2.0, 125.0, 1e6, 1e-6, 1e10, 1e-10, 3.7e-4,
        ];
        for &a in &test_vals {
            let y2 = math::inv_sqrt_newton_2step_f32(a);
            let y3 = math::inv_sqrt_newton_f32(a);
            let exact = 1.0_f32 / a.sqrt();
            assert!(y2.is_finite() && y2 > 0.0, "2-step newton <= 0 for a={a}: {y2}");
            assert!(y3.is_finite() && y3 > 0.0, "3-step newton <= 0 for a={a}: {y3}");
            let rel2 = ((y2 - exact) / exact).abs();
            let rel3 = ((y3 - exact) / exact).abs();
            assert!(rel2 < 1.5e-4, "2-step rel err too big for a={a}: {rel2}");
            assert!(rel3 < 1.5e-6, "3-step rel err too big for a={a}: {rel3}");
        }
        // Резкий скачок мощности при использовании y_prev: reset должен защитить от <= 0
        let y_small = math::inv_sqrt_newton_f32(1e-4);
        let y_jump = math::inv_sqrt_newton_guarded_f32(1e6, y_small);
        assert!(y_jump > 0.0 && y_jump.is_finite());
        let exact_jump = 1.0_f32 / (1e6_f32).sqrt();
        assert!(((y_jump - exact_jump) / exact_jump).abs() < 1e-5);
        assert_eq!(math::inv_sqrt_newton_f32(0.0), 0.0);
        assert_eq!(math::inv_sqrt_newton_f32(-5.0), 0.0);
        assert_eq!(math::inv_sqrt_newton_f32(f32::NAN), 0.0);
    }


    #[test]
    fn test_fixed_point_q8_24_vs_q16_16_nasa_ruling_and_determinism() {
        // 1. q8_24_inv_sqrt по 10+ порядкам (1/16000 .. 1e6, выход <= 126.5 < 128.0 потолка Q8.24)
        let scales = [1.0f32 / 16000.0, 1.0e-3, 0.25, 1.0, 125.0, 4096.0, 1.0e6];
        for &a_f in &scales {
            let a_q = Q39_24::from_f32_boundary(a_f);
            let y_q = q8_24_inv_sqrt(a_q);
            assert!(y_q.0 > 0, "q8_24_inv_sqrt({}) must stay > 0, got {}", a_f, y_q.0);
            let y_got = y_q.to_f32_boundary() as f64;
            let y_exp = 1.0f64 / (a_f as f64).sqrt();
            let rel_err = (y_got - y_exp).abs() / y_exp;
            assert!(
                rel_err < 5.0e-4,
                "inv_sqrt rel_err too high at a={}: got={}, exp={}, rel_err={}",
                a_f,
                y_got,
                y_exp,
                rel_err
            );
        }

        // 2. Q8.24 vs Q16.16: шаг lr=1e-4 * grad=0.05 живёт в Q8.24 (>0 LSB), но зануляется в Q16.16
        let lr_q24 = Q8_24::from_f32_boundary(1.0e-4);
        let grad_q24 = Q8_24::from_f32_boundary(0.05);
        let step_q24 = q24_mul(lr_q24, grad_q24);
        assert!(step_q24.0 > 0, "Q8.24 update must stay > 0 LSB, got {}", step_q24.0);

        let lr_q16 = Q16_16::from_f32_boundary(1.0e-4);
        let grad_q16 = Q16_16::from_f32_boundary(0.05);
        let step_q16 = q16_mul(lr_q16, grad_q16);
        assert_eq!(step_q16, Q16_16(0), "expected Q16.16 underflow for 1e-4 * 0.05, got {:?}", step_q16);

        // 3. PageHinkleyQ39_24 принимает NASA RUL = 125.0 без насыщения 128.0 и ловит дрейф
        let mut ph = PageHinkleyQ39_24::new(
            Q39_24::from_f32_boundary(2.0),
            Q39_24::from_f32_boundary(60.0),
            8,
        );
        for _ in 0..16 {
            assert!(!ph.observe(Q39_24::from_f32_boundary(125.0)));
        }
        assert!(
            (ph.mu_bank.to_f32_boundary() - 125.0).abs() < 0.05,
            "Q39.24 mu_bank saturated prematurely: {}",
            ph.mu_bank.to_f32_boundary()
        );
        let mut caught = false;
        for _ in 0..10 {
            if ph.observe(Q39_24::from_f32_boundary(40.0)) {
                caught = true;
                break;
            }
        }
        assert!(caught, "PageHinkleyQ39_24 failed to detect 125.0 -> 40.0 drift");

        // 4. FixedO4Rotor удерживает единичную норму 10 000 шагов без дрейфа FPU
        let mut rotor = FixedO4Rotor::new(42, Q8_24::from_f32_boundary(1.0));
        for _ in 0..10_000 {
            rotor.step_and_renorm();
        }
        let norm_sq = rotor.sphere_norm_sq_q39().to_f32_boundary();
        assert!(
            (norm_sq - 1.0).abs() < 1.0e-5,
            "FixedO4Rotor norm^2 drifted after 10k steps: {}",
            norm_sq
        );

        // 5. FixedCayleyCore детерминированный дайджест на потоке с амплитудой NASA 125.0
        let run_stream = || -> u64 {
            let mut c = FixedCayleyCore::new(4, 2, 777);
            for t in 0..120usize {
                let x = [
                    Q39_24::from_f32_boundary(125.0 + (t as f32) * 0.1),
                    Q39_24::from_f32_boundary(((t % 5) as f32 - 2.0) * 15.0),
                    Q39_24::from_f32_boundary(0.5),
                    Q39_24::from_f32_boundary(-3.0),
                ];
                let cls = t & 1;
                let _ = c.step_supervised_class_q(&x, cls, true);
                let _ = c.step_supervised_reg_q(&x, Q39_24::from_f32_boundary(125.0 - (t as f32)), true);
            }
            c.state_digest_fnv1a()
        };
        let d1 = run_stream();
        let d2 = run_stream();
        assert_eq!(d1, d2);
        assert_ne!(d1, 0);
    }


    #[test]
    fn test_modular_arena_exact_layout_and_zero_sleeping_optimizer_ram() {
        let mut cfgs = vec![
            EngineConfig::one_config(2, 8, 1),
            EngineConfig::one_config(4, 4, 2),
            EngineConfig::one_config_v050(3, 6, 3),
            EngineConfig::reversible_memory(4, 4, 4),
            EngineConfig::causal_arithmetic(12, 6, 5),
            EngineConfig::episodic_kerr(6, 12, 6),
            EngineConfig::multi_reg(8, 16, 7),
            EngineConfig::high_dim_sketch(10, 128, 16, 8),
            EngineConfig::high_dim_sketch(10, 4096, 16, 9),
            EngineConfig::unitary_limit(5, 4, 10),
        ];
        // Test ProtoMetric, Classifier, non-shared backbone, shared actor RMS, P2+P3 combined, non-default slots
        let mut proto_cfg = EngineConfig::one_config(12, 6, 11);
        proto_cfg.head.kind = HeadKind::ProtoMetric;
        cfgs.push(proto_cfg);

        let mut cls_cfg = EngineConfig::one_config(120, 128, 12);
        cls_cfg.head.kind = HeadKind::Classifier;
        cls_cfg.head.enable_rl_traces = false;
        cfgs.push(cls_cfg);

        let mut full_cfg = EngineConfig::one_config(5, 6, 13);
        full_cfg.backbone.shared_backbone = false;
        full_cfg.backbone.enable_bank_rotor_adapter = true;
        full_cfg.backbone.enable_finsler_diode = true;
        full_cfg.head.enable_shared_actor_rms = true;
        full_cfg.backbone.n_b1_2d = 6;
        full_cfg.backbone.n_b2_3d = 4;
        full_cfg.backbone.n_nl_pairs = 4;
        full_cfg.regime.max_banks = 3;
        cfgs.push(full_cfg);

        for (idx, cfg) in cfgs.iter().enumerate() {
            let mut eng = DynamicEngine::new(*cfg);
            let (consumed, expected, ok) = eng.verify_arena_layout();
            assert!(ok, "Arena overflow on config #{idx}");
            assert_eq!(
                consumed, expected,
                "Arena layout mismatch on config #{idx}: consumed={consumed}, expected={expected}"
            );
            assert_eq!(eng.sleeping_bank_optimizer_bytes(), 0);
        }

        // Strict RAM budgets on canonical ELEC2 (2, 8) and RepeatPrev (4, 4)
        let mod_elec = DynamicEngine::new(EngineConfig::one_config(2, 8, 1));
        assert!(
            mod_elec.memory_footprint_bytes() <= 40 * 1024,
            "Modular One-Config ELEC2 RAM {} > 40 KB",
            mod_elec.memory_footprint_bytes()
        );

        let mod_rp = DynamicEngine::new(EngineConfig::one_config(4, 4, 1));
        assert!(
            mod_rp.memory_footprint_bytes() <= 32 * 1024,
            "Modular One-Config RepeatPrev RAM {} > 32 KB",
            mod_rp.memory_footprint_bytes()
        );

        // High-dim Count-Sketch has O(1) RAM w.r.t. raw_in_dim (identical at 128 and 4096!) and < 40 KB at proj_dim=8
        let mod_128 = DynamicEngine::new(EngineConfig::high_dim_sketch(4, 128, 16, 42));
        let mod_4k = DynamicEngine::new(EngineConfig::high_dim_sketch(4, 4096, 16, 42));
        assert_eq!(
            mod_128.memory_footprint_bytes(),
            mod_4k.memory_footprint_bytes(),
            "CountSketch RAM must be strictly O(1) w.r.t. raw_in_dim"
        );
        let mod_4k_p8 = DynamicEngine::new(EngineConfig::high_dim_sketch(4, 4096, 8, 42));
        assert!(
            mod_4k_p8.memory_footprint_bytes() <= 40 * 1024,
            "CountSketch raw_in=4096->8 RAM {} > 40 KB",
            mod_4k_p8.memory_footprint_bytes()
        );

        // Multi-bank 120-class sleeping savings: adding 3 extra banks adds ONLY head weights + gates + IDBD (0 B of v_actor_w!)
        let b1_cfg = {
            let mut c = EngineConfig::one_config(120, 6, 42);
            c.regime.max_banks = 1;
            c
        };
        let b4_cfg = {
            let mut c = EngineConfig::one_config(120, 6, 42);
            c.regime.max_banks = 4;
            c
        };
        let e1 = DynamicEngine::new(b1_cfg);
        let e4 = DynamicEngine::new(b4_cfg);
        let per_extra_bank = (e4.memory_footprint_bytes() - e1.memory_footprint_bytes()) / 3;
        let fdim = b4_cfg.feat_dim();
        let expected_bank_w_bytes = (120 * fdim + 120 + fdim + 1 + 5 + 20) * 4;
        assert!(
            per_extra_bank < expected_bank_w_bytes + 256,
            "Sleeping bank stored unexpected optimizer buffers: per_extra={per_extra_bank}, weights_only={expected_bank_w_bytes}"
        );
    }

    #[test]
    fn test_modular_static_dynamic_and_slice_arena_bit_identical() {
        let cfg = EngineConfig::one_config(3, 4, 2026);
        let req = required_floats(&cfg);
        assert!(req <= 12000, "One-Config (3,4) needs {req} floats");

        let mut dyn_eng = DynamicEngine::new(cfg);
        let mut sta_eng = StaticEngine::<12000, 4>::try_new(cfg).expect("static arena fits");
        let mut raw_floats = vec![0.0_f32; req];
        let mut raw_banks = [
            BankMeta::new(&cfg.regime),
            BankMeta::new(&cfg.regime),
            BankMeta::new(&cfg.regime),
            BankMeta::new(&cfg.regime),
        ];
        let mut sl_eng = ArenaEngine::init_in_place(cfg, &mut raw_floats, &mut raw_banks)
            .expect("slice arena fits");

        let seq: [[f32; 4]; 6] = [
            [0.6, -0.4, 0.2, 0.9],
            [-0.5, 0.7, -0.3, 0.1],
            [0.2, 0.4, -0.8, -0.6],
            [-0.9, -0.2, 0.5, 0.3],
            [0.4, -0.7, 0.6, -0.2],
            [-0.1, 0.8, -0.4, 0.5],
        ];
        dyn_eng.start_episode();
        sta_eng.start_episode();
        sl_eng.start_episode();

        for (t, x) in seq.iter().enumerate() {
            let p_d = dyn_eng.step_supervised_class(x, t % 3, true, true, false);
            let p_s = sta_eng.step_supervised_class(x, t % 3, true, true, false);
            let p_a = sl_eng.step_supervised_class(x, t % 3, true, true, false);
            assert_eq!(p_d.0, p_s.0);
            assert_eq!(p_d.0, p_a.0);
            assert_eq!(p_d.1.to_bits(), p_s.1.to_bits());
            assert_eq!(p_d.1.to_bits(), p_a.1.to_bits());
        }
        let d_dyn = dyn_eng.state_digest_fnv1a();
        let d_sta = sta_eng.state_digest_fnv1a();
        let d_sl = sl_eng.state_digest_fnv1a();
        assert_eq!(d_dyn, d_sta, "StaticEngine and DynamicEngine diverged!");
        assert_eq!(d_dyn, d_sl, "ArenaEngine and DynamicEngine diverged!");
    }

    #[test]
    fn test_modular_fd_gradients_soa_p1_p2_p3_and_nondefault_slots() {
        // Test BOTH default (16x2D + 8x3D) AND non-default (6x2D + 4x3D, n_nl_pairs=4) with P1+P2+P3 ALL ON!
        let cases = [(16usize, 8usize, 3usize, 1usize), (6, 4, 4, 1), (4, 2, 2, 0)];
        let seq: [[f32; 3]; 5] = [
            [0.85, -0.45, 0.35],
            [-0.55, 0.80, -0.30],
            [0.45, 0.65, -0.75],
            [-0.65, -0.35, 0.70],
            [0.60, -0.50, 0.40],
        ];

        for &(n_b1, n_b2, n_nl_pairs, active_bank) in &cases {
            let mut cfg = EngineConfig::one_config(3, 3, 2031 + n_b1 as u64);
            cfg.backbone.n_b1_2d = n_b1;
            cfg.backbone.n_b2_3d = n_b2;
            cfg.backbone.n_nl_pairs = n_nl_pairs;
            cfg.backbone.enable_j_xor = true;
            cfg.backbone.enable_bank_rotor_adapter = true;
            cfg.backbone.enable_finsler_diode = true;
            cfg.backbone.exact_inv_sqrt = true;
            cfg.input.learn_norm = false;

            let mut base = DynamicEngine::new(cfg);
            base.set_active_bank(active_bank);

            // Seed non-zero selectivity/feedback/diode/adapter/head weights inside the flat arena
            {
                let mut cur = modular::ArenaCursorMut::new(base.arena.as_mut_slice());
                let _inp = modular::input::InputViewMut::carve(&mut cur, &cfg.input);
                let _b0 = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, cfg.input.eff_in_dim());
                let bb = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, cfg.input.eff_in_dim());
                for (i, v) in bb.b1_beta.iter_mut().enumerate() { *v = 0.40 * if (i & 1) == 0 { 1.0 } else { -0.8 }; }
                for (i, v) in bb.b2_beta.iter_mut().enumerate() { *v = 0.35 * if (i & 1) == 0 { 1.0 } else { -0.7 }; }
                for (i, v) in bb.b1_qfb_re.iter_mut().enumerate() { *v = 0.25 * ((i as f32) * 0.5).cos(); }
                for (i, v) in bb.b1_qfb_im.iter_mut().enumerate() { *v = 0.25 * ((i as f32) * 0.7).sin(); }
                for (i, v) in bb.b1_vdr_re.iter_mut().enumerate() { *v = 0.50 * ((i as f32) * 0.8).sin(); }
                for (i, v) in bb.b1_vdr_im.iter_mut().enumerate() { *v = 0.45 * ((i as f32) * 0.6).cos(); }
                for (i, v) in bb.b2_qfb_x.iter_mut().enumerate() { *v = 0.25 * ((i as f32) * 0.4).sin(); }
                for (i, v) in bb.b2_qfb_y.iter_mut().enumerate() { *v = 0.22 * ((i as f32) * 0.9).cos(); }
                for (i, v) in bb.b2_vdr_x.iter_mut().enumerate() { *v = 0.48 * ((i as f32) * 0.7).cos(); }
                for (i, v) in bb.b2_vdr_z.iter_mut().enumerate() { *v = 0.42 * ((i as f32) * 0.5).sin(); }

                for bi in 0..cfg.regime.sanitized_banks() {
                    let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, bi);
                    for (i, w) in bk.actor_w.iter_mut().enumerate() { *w += 0.14 * ((i as f32) * 0.61).sin(); }
                    for (i, w) in bk.reg_w.iter_mut().enumerate() { *w = 0.13 * ((i as f32) * 0.37 + 0.3).cos(); }
                    for (k, t) in bk.adapter_b1_t.iter_mut().enumerate() { *t = 0.32 * if (k & 1) == 0 { 1.0 } else { -0.8 }; }
                    for (s, g) in bk.adapter_b2_gx.iter_mut().enumerate() { *g = 0.26 * ((s as f32) * 0.7).cos(); }
                    for (s, g) in bk.adapter_b2_gy.iter_mut().enumerate() { *g = -0.21 * ((s as f32) * 0.5).sin(); }
                }
            }

            let eval_obj = |tpl: &DynamicEngine, arena_idx: usize, delta: f32| -> f64 {
                let mut c = tpl.clone();
                c.arena.as_mut_slice()[arena_idx] += delta;
                c.start_episode();
                for x in &seq {
                    let _ = c.step_forward(x, false, false);
                }
                (c.probs()[0] as f64).ln() + (c.reg_pred()[0] as f64)
            };

            let mut c = base.clone();
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, true, false);
            }
            let mut lerrs = [0.0_f32; 3];
            modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &{
                let mut cur = modular::ArenaCursorRef::new(c.arena.as_slice());
                let ein = cfg.input.eff_in_dim();
                cur.skip(modular::required_input_floats(&cfg.input));
                cur.skip(modular::required_band0_weights_floats(&cfg.backbone, ein));
                cur.skip(cfg.backbone_copies() * modular::required_backbone_params_floats(&cfg.backbone, ein));
                cur.skip(modular::required_all_banks_floats(&cfg));
                cur.skip(modular::required_optimizer_scratchpad_floats(&cfg));
                let ws = modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg);
                ws.psis.to_vec()
            }, None, 0, &mut lerrs);
            c.compute_instant_rtrl_grads(&lerrs, &[1.0]);

            // Collect exact offsets & analytical grads from the workspace
            let ein = cfg.input.eff_in_dim();
            let off_bb = modular::required_input_floats(&cfg.input)
                + modular::required_band0_weights_floats(&cfg.backbone, ein);
            let off_banks = off_bb + cfg.backbone_copies() * modular::required_backbone_params_floats(&cfg.backbone, ein);
            let mut off_act_bank = off_banks;
            for bi in 0..active_bank {
                off_act_bank += modular::required_bank_weights_floats(&cfg, bi);
            }

            let off_ws = off_banks
                + modular::required_all_banks_floats(&cfg)
                + modular::required_optimizer_scratchpad_floats(&cfg);
            let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
            let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);

            let eps = 1e-3_f32;
            let tol = 7e-4_f64;
            let mut max_g = 0.0_f64;
            let mut check_idx = |name: &str, arena_idx: usize, ana: f32| {
                let jp = eval_obj(&base, arena_idx, eps);
                let jm = eval_obj(&base, arena_idx, -eps);
                let fd = (jp - jm) / (2.0 * eps as f64);
                let err = (ana as f64 - fd).abs();
                max_g = max_g.max(fd.abs());
                assert!(
                    err < tol,
                    "Modular FD mismatch (n1={n_b1},n2={n_b2},bank={active_bank}) on {name}: ana={ana:.6}, fd={fd:.6}, err={err:.6}"
                );
            };

            // Band gates (first 5 floats of active bank)
            for b in 0..5 {
                check_idx("gate_logits", off_act_bank + b, ws.g_gates[b]);
            }
            // P2 adapter (when active_bank > 0)
            if cfg.bank_has_adapter(active_bank) {
                let ad_off = off_act_bank + 5;
                for k in 0..n_b1.min(4) {
                    check_idx("adapter_b1_t", ad_off + k, ws.g_adapter_b1_t[k]);
                }
                let ad2_off = ad_off + n_b1;
                for s in 0..n_b2.min(3) {
                    check_idx("adapter_b2_gx", ad2_off + s, ws.g_adapter_b2_gx[s]);
                    check_idx("adapter_b2_gy", ad2_off + n_b2 + s, ws.g_adapter_b2_gy[s]);
                }
            }
            // Backbone Band 1: alpha, omega, in_w, beta, bdelta, sel_w, qfb, vdr
            let mut p_off = off_bb;
            check_idx("b1_alpha[0]", p_off, ws.g_bb.b1_alpha[0]);
            check_idx("b1_alpha[last]", p_off + n_b1 - 1, ws.g_bb.b1_alpha[n_b1 - 1]);
            p_off += n_b1;
            check_idx("b1_omega[0]", p_off, ws.g_bb.b1_omega[0]);
            check_idx("b1_omega[last]", p_off + n_b1 - 1, ws.g_bb.b1_omega[n_b1 - 1]);
            p_off += n_b1;
            for j in 0..ein.min(4) {
                check_idx("b1_in_w", p_off + j, ws.g_bb.b1_in_w[j]);
            }
            p_off += n_b1 * ein;
            check_idx("b1_beta[0]", p_off, ws.g_bb.b1_beta[0]);
            p_off += n_b1;
            check_idx("b1_bdelta[0]", p_off, ws.g_bb.b1_bdelta[0]);
            p_off += n_b1;
            check_idx("b1_sel_w[0]", p_off, ws.g_bb.b1_sel_w[0]);
            p_off += n_b1 * ein;
            check_idx("b1_qfb_re[0]", p_off, ws.g_bb.b1_qfb_re[0]);
            p_off += n_b1;
            check_idx("b1_qfb_im[0]", p_off, ws.g_bb.b1_qfb_im[0]);
            p_off += n_b1;
            check_idx("b1_vdr_re[0]", p_off, ws.g_bb.b1_vdr_re[0]);
            p_off += n_b1;
            check_idx("b1_vdr_im[0]", p_off, ws.g_bb.b1_vdr_im[0]);
            p_off += n_b1;

            // Backbone Band 2: alpha, omega, skip ax/ay/az/dx/dy/dz, in_w, beta, bdelta, sel_w, qfb, vdr
            check_idx("b2_alpha[0]", p_off, ws.g_bb.b2_alpha[0]);
            p_off += n_b2;
            check_idx("b2_omega[0]", p_off, ws.g_bb.b2_omega[0]);
            p_off += n_b2 + 6 * n_b2;
            for j in 0..ein.min(4) {
                check_idx("b2_in_w", p_off + j, ws.g_bb.b2_in_w[j]);
            }
            p_off += n_b2 * ein;
            check_idx("b2_beta[0]", p_off, ws.g_bb.b2_beta[0]);
            p_off += n_b2;
            check_idx("b2_bdelta[0]", p_off, ws.g_bb.b2_bdelta[0]);
            p_off += n_b2;
            check_idx("b2_sel_w[0]", p_off, ws.g_bb.b2_sel_w[0]);
            p_off += n_b2 * ein;
            check_idx("b2_qfb_x[0]", p_off, ws.g_bb.b2_qfb_x[0]);
            p_off += 3 * n_b2;
            check_idx("b2_vdr_x[0]", p_off, ws.g_bb.b2_vdr_x[0]);

            assert!(max_g > 1e-2, "Trivial zero gradient in modular FD check (n1={n_b1}, n2={n_b2})");
        }
    }

    #[test]
    fn test_modular_ceilings_removed_raw_in_128_classes_120_and_action_mask_fd() {
        // 1. Direct raw_in = 128, num_classes = 120 (far beyond v0.5.1 24/32 ceilings!)
        let mut cfg = EngineConfig::one_config(120, 128, 777);
        cfg.head.kind = HeadKind::Classifier;
        cfg.head.enable_rl_traces = false;
        let mut eng = DynamicEngine::new(cfg);
        eng.start_episode();

        let mut x128 = vec![0.0_f32; 128];
        for step in 0..240usize {
            let cls = step % 120;
            x128.fill(0.0);
            x128[cls] = 1.5;
            x128[(cls + 7) % 128] = -0.7;
            let (pred, conf) = eng.step_supervised_class(&x128, cls, true, true, true);
            assert!(pred < 120 && conf.is_finite() && conf > 0.0);
        }

        // 2. CountSketch raw_in = 128 -> proj_dim = 16 and raw_in = 4096 -> proj_dim = 16
        let mut sk = DynamicEngine::new(EngineConfig::high_dim_sketch(120, 128, 16, 888));
        sk.start_episode();
        let (p_sk, c_sk) = sk.step_supervised_class(&x128, 95, true, true, true);
        assert!(p_sk < 120 && c_sk.is_finite());

        let x4096 = vec![0.25_f32; 4096];
        let mut sk4k = DynamicEngine::new(EngineConfig::high_dim_sketch(8, 4096, 16, 999));
        sk4k.start_episode();
        let (p_4k, c_4k) = sk4k.step_supervised_class(&x4096, 5, true, true, true);
        assert!(p_4k < 8 && c_4k.is_finite());

        // 3. Action mask totality + exact FD gradient check
        let logits = [2.1_f32, 3.5, -0.4, 1.2, 4.0, -1.3];
        let mask = [true, false, true, true, false, true]; // illegal: 1 (3.5) and 4 (4.0)!
        let mut probs = [0.0_f32; 6];
        let mut psis = [0.0_f32; 6];
        modular::rational_probs_p4_masked_into(&logits, Some(&mask), &mut probs, &mut psis);
        assert_eq!(probs[1], 0.0);
        assert_eq!(probs[4], 0.0);
        assert_eq!(psis[1], 0.0);
        assert_eq!(psis[4], 0.0);
        let sum_p: f32 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "masked probs must sum to 1, got {sum_p}");
        assert_eq!(modular::masked_argmax(&logits, Some(&mask)), 0);

        let target = 3usize;
        let mut grads = [0.0_f32; 6];
        modular::fill_p4_logprob_grads_masked(&logits, &probs, &psis, Some(&mask), target, &mut grads);
        assert_eq!(grads[1], 0.0);
        assert_eq!(grads[4], 0.0);

        let eps = 1e-3_f32;
        for c in 0..6usize {
            let mut lp = logits;
            let mut lm = logits;
            lp[c] += eps;
            lm[c] -= eps;
            let mut pp = [0.0_f32; 6];
            let mut pm = [0.0_f32; 6];
            let mut dummy = [0.0_f32; 6];
            modular::rational_probs_p4_masked_into(&lp, Some(&mask), &mut pp, &mut dummy);
            modular::rational_probs_p4_masked_into(&lm, Some(&mask), &mut pm, &mut dummy);
            let fd = (pp[target].ln() - pm[target].ln()) / (2.0 * eps);
            assert!(
                (fd - grads[c]).abs() < 1e-3,
                "masked p4 logprob FD mismatch c={c}: fd={fd:.6}, ana={:.6}",
                grads[c]
            );
        }

        // All-false mask safety fallback (Axiom-Zero totality: no NaN/div0)
        let all_false = [false; 6];
        modular::rational_probs_p4_masked_into(&logits, Some(&all_false), &mut probs, &mut psis);
        assert!(probs.iter().all(|v| v.is_finite()));
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Masked RL never picks illegal actions
        let mut rl = DynamicEngine::new(EngineConfig::one_config(6, 4, 321));
        rl.start_episode();
        for _ in 0..40 {
            let (act, pr) = rl.decide_rl_masked(&[0.5, -0.2, 0.3, 0.1], Some(&mask), true, false, true);
            assert!(mask[act], "decide_rl_masked selected illegal action {act}!");
            assert!(pr.is_finite() && pr > 0.0);
            rl.observe_rl_reward(0.2, &[], false, true);
        }
    }

    #[test]
    fn test_modular_multi_reg_k8_custom_loss_fd_and_composable_backward() {
        // 1. Multi-output K=8 online regression convergence
        let mut reg = DynamicEngine::new(EngineConfig::multi_reg(8, 6, 404));
        reg.start_episode();
        let mut pred = [0.0_f32; 8];
        let mut early_mse = 0.0_f32;
        let mut late_mse = 0.0_f32;
        for t in 0..300usize {
            let a = ((t as f32) * 0.17).sin();
            let b = ((t as f32) * 0.29).cos();
            let x = [a, b, a * b, a - b, 0.5 * a + 0.3 * b, -b];
            let y = [
                0.8 * a + 0.2 * b,
                -0.6 * b + 0.3 * a,
                0.5 * (a - b),
                0.7 * a,
                -0.7 * b,
                0.4 * a + 0.4 * b,
                0.3 * (a - 0.5 * b),
                -0.5 * a + 0.6 * b,
            ];
            let loss = reg.step_supervised_multi_reg(&x, &y, true, true, true, &mut pred);
            assert!(loss.is_finite() && pred.iter().all(|v| v.is_finite()));
            if t >= 20 && t < 60 {
                early_mse += loss;
            }
            if t >= 240 {
                late_mse += loss;
            }
        }
        assert!(
            late_mse < early_mse * 0.45,
            "MultiReg K=8 failed to converge: early={early_mse:.4}, late={late_mse:.4}"
        );

        // 2. Exact central FD verification of MseLoss, HuberLoss, AsymmetricScoreLoss (S-Score), RationalMultiLabelLoss
        let pred_v = [0.85_f32, -0.40, 1.35, -1.10];
        let tgt_v = [0.30_f32, 0.20, 0.40, -0.10];
        let verify_loss_fd = |name: &str, loss_fn: &dyn CustomLoss| {
            let mut ana = [0.0_f32; 4];
            let l0 = loss_fn.loss_and_grad(&pred_v, &tgt_v, &mut ana);
            assert!(l0 >= 0.0 && l0.is_finite());
            let eps = 1e-3_f32;
            for k in 0..4usize {
                let mut pp = pred_v;
                let mut pm = pred_v;
                pp[k] += eps;
                pm[k] -= eps;
                let mut d = [0.0_f32; 4];
                let lp = loss_fn.loss_and_grad(&pp, &tgt_v, &mut d);
                let lm = loss_fn.loss_and_grad(&pm, &tgt_v, &mut d);
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (fd - ana[k]).abs() < 2e-3,
                    "CustomLoss {name} FD mismatch k={k}: fd={fd:.6}, ana={:.6}",
                    ana[k]
                );
            }
        };
        verify_loss_fd("MseLoss", &MseLoss::default());
        verify_loss_fd("HuberLoss", &HuberLoss { delta: 0.5 });
        verify_loss_fd("AsymmetricScoreLoss", &AsymmetricScoreLoss::default());
        verify_loss_fd("RationalMultiLabelLoss", &RationalMultiLabelLoss { exact_inv_sqrt: true });

        // Asymmetric S-Score penalizes late over-estimation strictly harder than equal-magnitude early under-estimation
        let s_loss = AsymmetricScoreLoss::default();
        let mut dg = [0.0_f32; 1];
        let l_late = s_loss.loss_and_grad(&[1.2], &[0.5], &mut dg);
        let l_early = s_loss.loss_and_grad(&[-0.2], &[0.5], &mut dg);
        assert!(l_late > l_early * 2.0, "Asymmetric S-Score must penalize late > early: late={l_late}, early={l_early}");

        // 3. Composable step_forward + step_backward(d_feat, StepFeedback) smoke + convergence check
        let mut comp = DynamicEngine::new(EngineConfig::multi_reg(2, 4, 505));
        comp.start_episode();
        let fdim = comp.cfg.feat_dim();
        let mut d_feat = vec![0.0_f32; fdim];
        for step in 0..25usize {
            let x = [0.4_f32, -0.3, 0.2, 0.1];
            let feat = comp.step_forward(&x, true, true);
            for (d, &f) in d_feat.iter_mut().zip(feat.iter()) {
                *d = -0.1 * f;
            }
            let fb = StepFeedback::with_quality(0.25, 0.85).with_rtrl_scale(0.5);
            comp.step_backward(&d_feat, fb);
            assert!(comp.feat_gated().iter().all(|v| v.is_finite()), "step {step} non-finite");
        }
    }

    #[test]
    fn test_modular_proto_metric_head_fd_and_q14_export() {
        let mut cfg = EngineConfig::one_config(6, 4, 606);
        cfg.head.kind = HeadKind::ProtoMetric;
        cfg.head.enable_rl_traces = false;
        cfg.backbone.exact_inv_sqrt = true;
        cfg.input.learn_norm = false;

        let base = DynamicEngine::new(cfg);
        let seq = [[0.7_f32, -0.4, 0.3, 0.2], [-0.5, 0.6, -0.2, 0.8], [0.3, 0.5, -0.7, -0.1]];

        // Exact FD verification through ProtoMetric tangent sphere projection -> backbone RTRL
        let eval_lp = |tpl: &DynamicEngine, idx: usize, delta: f32| -> f64 {
            let mut c = tpl.clone();
            c.arena.as_mut_slice()[idx] += delta;
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, false, false);
            }
            (c.probs()[2] as f64).ln()
        };

        let mut c = base.clone();
        c.start_episode();
        for x in &seq {
            let _ = c.step_forward(x, true, false);
        }
        let ein = cfg.input.eff_in_dim();
        let off_bb = modular::required_input_floats(&cfg.input)
            + modular::required_band0_weights_floats(&cfg.backbone, ein);
        let off_ws = off_bb
            + cfg.backbone_copies() * modular::required_backbone_params_floats(&cfg.backbone, ein)
            + modular::required_all_banks_floats(&cfg)
            + modular::required_optimizer_scratchpad_floats(&cfg);

        let psis = {
            let mut cur = modular::ArenaCursorRef::new(&c.arena.as_slice()[off_ws..]);
            modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg).psis.to_vec()
        };
        let mut lerrs = [0.0_f32; 6];
        modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &psis, None, 2, &mut lerrs);
        c.compute_instant_rtrl_grads(&lerrs, &[]);

        let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
        let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);
        let eps = 1e-3_f32;
        for k in [0usize, 5, 15] {
            let jp = eval_lp(&base, off_bb + k, eps);
            let jm = eval_lp(&base, off_bb + k, -eps);
            let fd = (jp - jm) / (2.0 * eps as f64);
            let ana = ws.g_bb.b1_alpha[k] as f64;
            assert!((fd - ana).abs() < 8e-4, "ProtoMetric FD mismatch b1_alpha[{k}]: fd={fd:.6}, ana={ana:.6}");
        }

        // Q1.14 prototype export size check (2x smaller than f32)
        let mut train_eng = base.clone();
        train_eng.start_episode();
        for ep in 0..30usize {
            let tgt = ep % 6;
            let x = [if tgt == 0 { 1.0 } else { -0.2 }, if tgt == 1 { 1.0 } else { 0.1 }, (tgt as f32) * 0.3, -0.4];
            let _ = train_eng.step_supervised_class(&x, tgt, true, true, true);
        }
        let q14 = train_eng.export_active_proto_q14();
        assert_eq!(q14.len(), 6 * cfg.feat_dim());
    }

    #[test]
    fn test_modular_rollout_exact_dx_and_par6_parallel_probe() {
        // 1. Exact dx_t fidelity on branched `&self` RolloutState vs mutable step_forward
        let mut cfg = EngineConfig::one_config(3, 4, 707);
        cfg.input.use_delta_channel = true;
        let mut eng = DynamicEngine::new(cfg);
        eng.start_episode();
        for t in 0..12usize {
            let x = [((t as f32) * 0.3).sin(), ((t as f32) * 0.5).cos(), (t as f32) * 0.05, -0.2];
            let _ = eng.step_supervised_class(&x, t % 3, true, true, false);
        }

        let digest_before = eng.state_digest_fnv1a();
        let mut ro = DynamicRolloutState::new(cfg);
        eng.begin_rollout(&mut ro);
        let mut clone_eng = eng.clone();

        let branch: [[f32; 4]; 5] = [
            [0.9, -0.1, 0.4, 0.3],
            [-0.4, 0.8, -0.2, 0.5],
            [0.2, -0.7, 0.6, -0.3],
            [0.5, 0.3, -0.8, 0.1],
            [-0.6, 0.2, 0.3, 0.9],
        ];
        for (step, x) in branch.iter().enumerate() {
            let ro_feat = eng.step_rollout(&mut ro, x);
            let mut_feat = clone_eng.step_forward(x, false, false);
            assert_eq!(ro_feat.len(), mut_feat.len());
            let max_diff = ro_feat
                .iter()
                .zip(mut_feat.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "RolloutState diverged at step {step} (check prev_norm/dx_t copy!): max_diff={max_diff}"
            );
        }
        assert_eq!(digest_before, eng.state_digest_fnv1a(), "&self rollout must not mutate engine");

        // 2. Par6 Parallel Read-Only Bank Probe recalls Bank 0 immediately when Bank 1 is active
        let mut p_cfg = EngineConfig::one_config(2, 2, 808);
        p_cfg.input.learn_norm = false;
        let mut p_eng = DynamicEngine::new(p_cfg);
        let xa = [1.0_f32, -1.0];
        let xb = [-1.0_f32, 1.0];

        // Train Bank 0: xa -> 0, xb -> 1
        for _ in 0..80 {
            p_eng.start_episode();
            let _ = p_eng.step_supervised_class(&xa, 0, true, true, false);
            p_eng.start_episode();
            let _ = p_eng.step_supervised_class(&xb, 1, true, true, false);
            let _ = p_eng.end_episode_score(1.0, false);
        }
        // Switch to Bank 1 and train opposite mapping: xa -> 1, xb -> 0
        p_eng.set_active_bank(1);
        for _ in 0..80 {
            p_eng.start_episode();
            let _ = p_eng.step_supervised_class(&xa, 1, true, true, false);
            p_eng.start_episode();
            let _ = p_eng.step_supervised_class(&xb, 0, true, true, false);
            let _ = p_eng.end_episode_score(1.0, false);
        }
        assert_eq!(p_eng.regime.active_idx(), 1);

        // Present Regime A evaluation sequences to Par6 parallel read-only probe
        let seq_a0: [&[f32]; 1] = [&xa];
        let seq_a1: [&[f32]; 1] = [&xb];
        let eval_a: [(&[&[f32]], usize); 2] = [(&seq_a0, 0), (&seq_a1, 1)];
        let mut p_ro = DynamicRolloutState::new(p_cfg);
        let out = p_eng.parallel_probe_banks_class(&mut p_ro, &eval_a, 0.75);
        assert!(out.switched && out.new_bank == 0, "Par6 must immediately recall Bank 0, got {out:?}");
    }

    #[test]
    fn test_unified_fault_injectable_and_xray_telemetry_across_all_cores() {
        fn exercise_traits<T: FaultInjectable + XRayTelemetry>(core: &mut T, label: &str) {
            // Test each SeuTarget independently (avoid XOR-cancelling the same bit twice before scrub!)
            for (tag, target) in [
                ("State", SeuTarget::State { slot_idx: 0 }),
                ("Weights", SeuTarget::Weights { bank_idx: 0 }),
                ("StateAndWeights", SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 }),
            ] {
                let before = core.total_seu_faults();
                core.inject_bit30_seu(target);
                let scrubbed = core.scrub_all_seu();
                assert!(
                    scrubbed >= 1,
                    "{label} ({tag}): scrub_all_seu must detect injected Bit-30 SEU faults, got {scrubbed}"
                );
                assert_eq!(core.total_seu_faults(), before + scrubbed);
            }
            let snap = core.xray_snapshot();
            assert!(snap.effective_dim.is_finite() && snap.effective_dim > 0.0, "{label}: invalid effective_dim");
            assert!(snap.participation_ratio.is_finite() && snap.participation_ratio >= 0.0, "{label}: invalid r_PR");
            assert!(snap.memory_bytes > 0, "{label}: zero memory_bytes");
            assert_eq!(snap.seu_faults_total, core.total_seu_faults());
        }

        // 1. DynamicEngine (One-Config)
        let mut mod_dyn = DynamicEngine::new(EngineConfig::one_config(3, 4, 101));
        mod_dyn.start_episode();
        let _ = mod_dyn.step_supervised_class(&[0.5, -0.3, 0.4, 0.2], 1, true, true, false);
        exercise_traits(&mut mod_dyn, "DynamicEngine");
        let (p, c) = mod_dyn.step_supervised_class(&[0.5, -0.3, 0.4, 0.2], 1, true, true, true);
        assert!(p < 3 && c.is_finite());

        // 2. StaticEngine (zero heap!)
        let mut mod_sta = StaticEngine::<12000, 4>::try_new(EngineConfig::one_config(3, 4, 102)).unwrap();
        mod_sta.start_episode();
        let _ = mod_sta.step_supervised_class(&[0.5, -0.3, 0.4, 0.2], 0, true, true, false);
        exercise_traits(&mut mod_sta, "StaticEngine");

        // 3. FixedCayleyCore (Q8.24 / Q39.24)
        let mut fx = FixedCayleyCore::new(4, 3, 105);
        let qx = [
            Q39_24::from_f32_boundary(0.5),
            Q39_24::from_f32_boundary(-0.3),
            Q39_24::from_f32_boundary(0.2),
            Q39_24::from_f32_boundary(0.1),
        ];
        let _ = fx.step_supervised_class_q(&qx, 1, true);
        exercise_traits(&mut fx, "FixedCayleyCore");

        // 6. FractionalOdCore (M2)
        let mut fr = FractionalOdCore::new(2, 3, 12, 106, FractionalOdConfig::bottom_up());
        fr.reset();
        let _ = fr.step_supervised(&[1.0, 0.0, 0.0], true, 1, 0.025, 0.025);
        exercise_traits(&mut fr, "FractionalOdCore");
    }

    #[test]
    fn test_fractional_od_fd_gradients_givens_and_gates() {
        let seq: [[f32; 3]; 5] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let target = 3usize;
        let eps = 1e-3_f32;

        for &cascade in &[true, false] {
            let mut cfg = FractionalOdConfig::bottom_up();
            cfg.enable_cascade_gates = cascade;
            cfg.enable_quat_retraction = false;
            let mut base = FractionalOdCore::new(1, 3, 7, 7701, cfg);
            // Put u_k strictly inside (0, 1) where alpha_k(u_k) = 2u/(1+u) is C^infinity smooth
            base.gate_u[0] = [0.48, 0.37, 0.29, 0.21];
            // Seed non-zero diverse unit prototypes so logits depend on all axes and columns
            let mut prng = crate::math::splitmix64(9901);
            for p in base.proto.iter_mut() {
                let mut n2 = 0.0_f32;
                for v in p.iter_mut() {
                    let r = crate::math::rand_signed_f32(&mut prng);
                    *v = r;
                    n2 += r * r;
                }
                let inv = 1.0 / n2.sqrt();
                for v in p.iter_mut() {
                    *v *= inv;
                }
            }

            let eval_logprob = |model: &FractionalOdCore| -> f32 {
                let mut m = model.clone();
                m.reset();
                for s in &seq {
                    m.step_forward_and_rtrl(s, false);
                }
                let mut logits = vec![0.0_f32; m.num_classes];
                m.compute_frame_logits_readonly(0, &mut logits);
                let mut probs = vec![0.0_f32; m.num_classes];
                let mut psi = vec![0.0_f32; m.num_classes];
                crate::math::rational_probs_p4_into(&logits, &mut probs, &mut psi);
                probs[target].max(1e-12).ln()
            };

            let mut ana = base.clone();
            ana.reset();
            for s in &seq {
                ana.step_forward_and_rtrl(s, true);
            }
            let mut ch_grads = vec![0.0_f32; 3 * FRAC_PARAMS_PER_CH];
            let mut u_grads = [0.0_f32; FRAC_NUM_GATES];
            ana.compute_frame_logprob_grads_readonly(0, target, &mut ch_grads, &mut u_grads);

            // 1. Check all 4 continuous axis gates u_k
            let mut checked_u = 0usize;
            for j in 0..FRAC_NUM_GATES {
                let mut mp = base.clone();
                let mut mm = base.clone();
                mp.gate_u[0][j] += eps;
                mm.gate_u[0][j] -= eps;
                let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                let ag = u_grads[j];
                let denom = ag.abs().max(fd.abs()).max(1e-3);
                let rel = (ag - fd).abs() / denom;
                assert!(
                    rel < 0.03 || (ag - fd).abs() < 2e-3,
                    "cascade={cascade} gate u[{j}] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                );
                if fd.abs() > 1e-3 {
                    checked_u += 1;
                }
            }
            assert!(checked_u >= 2, "Expected non-trivial gate gradients, got {checked_u}");

            // 2. Check Givens planes, h_vec, and beta across channels
            for gx in 0..3usize {
                for &k in &[0usize, 1, 2, 3, 5, 7, 11, 14] {
                    let mut mp = base.clone();
                    let mut mm = base.clone();
                    mp.planes[gx][k] += eps;
                    mm.planes[gx][k] -= eps;
                    let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                    let ag = ch_grads[gx * FRAC_PARAMS_PER_CH + k];
                    let denom = ag.abs().max(fd.abs()).max(1e-3);
                    let rel = (ag - fd).abs() / denom;
                    assert!(
                        rel < 0.03 || (ag - fd).abs() < 2e-3,
                        "cascade={cascade} plane[{gx}][{k}] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                    );
                }
                for a in 0..FRAC_D_MAX {
                    let mut mp = base.clone();
                    let mut mm = base.clone();
                    mp.h_vec[gx][a] += eps;
                    mm.h_vec[gx][a] -= eps;
                    let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                    let ag = ch_grads[gx * FRAC_PARAMS_PER_CH + FRAC_MAX_PLANES + a];
                    let denom = ag.abs().max(fd.abs()).max(1e-3);
                    let rel = (ag - fd).abs() / denom;
                    assert!(
                        rel < 0.03 || (ag - fd).abs() < 2e-3,
                        "cascade={cascade} h_vec[{gx}][{a}] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                    );
                }
                let mut mp = base.clone();
                let mut mm = base.clone();
                mp.betas[gx] += eps;
                mm.betas[gx] -= eps;
                let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                let ag = ch_grads[gx * FRAC_PARAMS_PER_CH + FRAC_MAX_PLANES + FRAC_D_MAX];
                let denom = ag.abs().max(fd.abs()).max(1e-3);
                let rel = (ag - fd).abs() / denom;
                assert!(
                    rel < 0.03 || (ag - fd).abs() < 2e-3,
                    "cascade={cascade} beta[{gx}] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                );
            }
        }
    }

    #[test]
    fn test_fractional_od_fd_gradients_s3_quat_retraction_and_180deg() {
        let seq: [[f32; 3]; 5] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let target = 2usize;
        let eps = 1e-3_f32;

        for &(label, u_init, force_180deg) in &[
            ("fractional_a2", [0.46_f32, 0.35, 0.22, 0.0], false),
            ("exact_180deg_pole_free", [1.0_f32, 0.40, 0.0, 0.0], true),
        ] {
            let mut cfg = FractionalOdConfig::bottom_up();
            cfg.enable_quat_retraction = true;
            let mut base = FractionalOdCore::new(1, 3, 6, 8801, cfg);
            base.gate_u[0] = u_init;
            if force_180deg {
                // Exact pole-free 180-degree rotations at finite ||v|| = 5/3 when a2 = 1.0 (FRAC_TILT_MAX = 1.25):
                // [w_z, z_z, v_x, v_y] -> q_eff = [0, 0, 1, 0] and [0, 0.6, 0.8, 0] (0 poles!)
                let r180 = 5.0_f32 / 3.0_f32;
                base.quats[0] = [1.0, 0.0, 0.0, r180];
                base.quats[1] = [1.0, 0.0, 0.6 * r180, 0.8 * r180];
                let q0 = quat_gate_alpha2(base.quats[0], 1.0);
                let q1 = quat_gate_alpha2(base.quats[1], 1.0);
                assert!(q0[0].abs() < 1e-5 && (q0[2] - 1.0).abs() < 1e-5, "Expected 180° y-flip, got {q0:?}");
                assert!(q1[0].abs() < 1e-5 && (q1[1] - 0.6).abs() < 1e-5 && (q1[2] - 0.8).abs() < 1e-5, "Expected 180° tilt, got {q1:?}");
            }
            let mut prng = crate::math::splitmix64(9902);
            for p in base.proto.iter_mut() {
                let mut n2 = 0.0_f32;
                for v in p.iter_mut() {
                    let r = crate::math::rand_signed_f32(&mut prng);
                    *v = r;
                    n2 += r * r;
                }
                let inv = 1.0 / n2.sqrt();
                for v in p.iter_mut() {
                    *v *= inv;
                }
            }

            let eval_logprob = |model: &FractionalOdCore| -> f32 {
                let mut m = model.clone();
                m.reset();
                for s in &seq {
                    m.step_forward_and_rtrl(s, false);
                }
                let mut logits = vec![0.0_f32; m.num_classes];
                m.compute_frame_logits_readonly(0, &mut logits);
                let mut probs = vec![0.0_f32; m.num_classes];
                let mut psi = vec![0.0_f32; m.num_classes];
                crate::math::rational_probs_p4_into(&logits, &mut probs, &mut psi);
                probs[target].max(1e-12).ln()
            };

            let mut ana = base.clone();
            ana.reset();
            for s in &seq {
                ana.step_forward_and_rtrl(s, true);
            }
            let mut ch_grads = vec![0.0_f32; 3 * FRAC_PARAMS_PER_CH];
            let mut u_grads = [0.0_f32; FRAC_NUM_GATES];
            ana.compute_frame_logprob_grads_readonly(0, target, &mut ch_grads, &mut u_grads);

            // Check exact factorized retraction FD gradients for all 3 channels x 3 axes!
            for gx in 0..3usize {
                for a in 0..3usize {
                    let mut dp = [0.0_f32; 3];
                    let mut dm = [0.0_f32; 3];
                    dp[a] = eps;
                    dm[a] = -eps;
                    let mut mp = base.clone();
                    let mut mm = base.clone();
                    mp.quats[gx] = quat_factorized_retract(base.quats[gx], dp);
                    mm.quats[gx] = quat_factorized_retract(base.quats[gx], dm);
                    // Verify exact S^1 yaw unit norm & S^3 q_eff unit norm preservation!
                    let n2_z = mp.quats[gx][0] * mp.quats[gx][0] + mp.quats[gx][1] * mp.quats[gx][1];
                    assert!((n2_z - 1.0).abs() < 1e-5, "{label}: S^1 yaw norm broken: {n2_z}");
                    let q_eff = quat_gate_alpha2(mp.quats[gx], 0.5);
                    let n2_q = q_eff.iter().map(|v| v * v).sum::<f32>();
                    assert!((n2_q - 1.0).abs() < 1e-5, "{label}: factorized q_eff S^3 norm broken: {n2_q}");

                    let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                    let ag = ch_grads[gx * FRAC_PARAMS_PER_CH + a];
                    let denom = ag.abs().max(fd.abs()).max(1e-3);
                    let rel = (ag - fd).abs() / denom;
                    assert!(
                        rel < 0.03 || (ag - fd).abs() < 2e-3,
                        "{label}: quat factorized [{gx}][{a}] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                    );
                }
            }

            // When u_init[0] < 1.0, verify gate u[0] FD gradient through gated quaternion `q_eff`!
            if !force_180deg {
                let mut mp = base.clone();
                let mut mm = base.clone();
                mp.gate_u[0][0] += eps;
                mm.gate_u[0][0] -= eps;
                let fd = (eval_logprob(&mp) - eval_logprob(&mm)) / (2.0 * eps);
                let ag = u_grads[0];
                let denom = ag.abs().max(fd.abs()).max(1e-3);
                let rel = (ag - fd).abs() / denom;
                assert!(
                    rel < 0.03 || (ag - fd).abs() < 2e-3,
                    "{label}: quat gate u[0] FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
                );
            }
        }
    }

    #[test]
    fn test_fractional_od_zero_gate_pruning_anti_gauge_r_pr_and_q14() {
        // 1. Exact degeneration at u = 0 even with huge theta = 1000 (anti-gauge-cheat!)
        let mut cfg = FractionalOdConfig::bottom_up();
        cfg.init_u = 0.0;
        let mut net = FractionalOdCore::new(2, 2, 5, 5501, cfg);
        for pl in net.planes.iter_mut() {
            for k in 1..FRAC_MAX_PLANES {
                pl[k] = 1000.0;
            }
        }
        assert!((net.effective_dim() - 2.0).abs() < 1e-6);
        net.reset();
        net.step_forward_and_rtrl(&[1.0, 0.0], false);
        net.step_forward_and_rtrl(&[0.0, 1.0], false);
        for m in 0..2 {
            // Spatial axes 2..6 in col 0 and col 1 must be identically 0.0!
            for col in 0..2 {
                for ax in 2..FRAC_D_MAX {
                    assert!(
                        net.state[m][col][ax].abs() < 1e-6,
                        "Expected exact 0 on pruned axis {ax}, got {}",
                        net.state[m][col][ax]
                    );
                }
            }
        }

        // 2. Anti-gauge bound: |alpha_tilde * psi(theta)| < alpha_tilde * FRAC_THETA_MAX for theta = 1e4
        let (psi_big, _) = frac_sat_theta_and_deriv(10_000.0);
        assert!(psi_big.abs() <= FRAC_THETA_MAX + 1e-4);
        assert!(0.01 * psi_big.abs() < 0.01 * FRAC_THETA_MAX + 1e-5);

        // 3. Rotation-invariant spectral Participation Ratio r_PR(C) on a diagonally rotated 3D subspace in R^6
        // Construct 3 orthonormal vectors spanning a tilted 3D subspace inside R^6:
        let inv_s2 = 1.0_f32 / 2.0_f32.sqrt();
        let basis3: [[f32; FRAC_D_MAX]; 3] = [
            [inv_s2, 0.0, inv_s2, 0.0, 0.0, 0.0],
            [0.0, inv_s2, 0.0, inv_s2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, inv_s2, inv_s2],
        ];
        let mut cov = [[0.0_f32; FRAC_D_MAX]; FRAC_D_MAX];
        for v in &basis3 {
            for i in 0..FRAC_D_MAX {
                for j in 0..FRAC_D_MAX {
                    cov[i][j] += v[i] * v[j] / 3.0;
                }
            }
        }
        let r_pr = spectral_participation_ratio_6x6(&cov);
        assert!((r_pr - 3.0).abs() < 1e-4, "Expected exact r_PR = 3.0 for tilted 3D subspace, got {r_pr}");

        // 4. Q1.14 export matches f32 readonly prediction on trained C_5
        let mut c5_net = FractionalOdCore::new(2, 2, 5, 17, FractionalOdConfig::bottom_up());
        let mut rng = crate::math::splitmix64(17);
        for ep in 0..400usize {
            let len = 1 + (ep % 6);
            c5_net.reset();
            let mut st = 0usize;
            for _ in 0..len {
                rng = crate::math::splitmix64(rng);
                let g = ((rng >> 16) as usize) % 2;
                st = if g == 0 { (st + 1) % 5 } else { (st + 4) % 5 };
                let x = if g == 0 { [1.0_f32, 0.0] } else { [0.0, 1.0] };
                let _ = c5_net.step_supervised(&x, true, st, 0.03, 0.03);
            }
            c5_net.end_episode();
        }
        let q14 = c5_net.export_proto_q14();
        let x0 = [1.0_f32, 0.0];
        let x1 = [0.0_f32, 1.0];
        let seq: [&[f32]; 5] = [&x0, &x0, &x1, &x0, &x0];
        let pf = c5_net.predict_k_ahead_readonly(&seq);
        let pq = c5_net.predict_k_ahead_q14_readonly(&seq, &q14);
        assert_eq!(pf, pq, "Q1.14 prediction must match f32 prediction");
    }

    #[test]
    fn test_fractional_od_fd_holonomy_loop_closure() {
        let word = [0usize, 1, 0, 1, 0];
        let eps = 2e-3_f32;
        for &use_quat in &[false, true] {
            let mut cfg = FractionalOdConfig::bottom_up();
            cfg.init_u = 0.65;
            cfg.enable_quat_retraction = use_quat;
            let base = FractionalOdCore::new(1, 2, 7, 7707, cfg);
            let mut ana = vec![0.0_f32; 2 * FRAC_PARAMS_PER_CH];
            let tr0 = base.accumulate_holonomy_loop_grads(0, &word, 1.0, &mut ana);
            assert!(tr0.is_finite());

            let eval_tr = |net: &FractionalOdCore| -> f32 {
                let mut dummy = [0.0_f32; 2 * FRAC_PARAMS_PER_CH];
                net.accumulate_holonomy_loop_grads(0, &word, 0.0, &mut dummy)
            };

            let start_pl = if use_quat { 3 } else { 0 };
            for gx in 0..2usize {
                if use_quat {
                    for a in 0..3usize {
                        let mut dp = [0.0_f32; 3];
                        let mut dm = [0.0_f32; 3];
                        dp[a] = eps;
                        dm[a] = -eps;
                        let mut mp = base.clone();
                        let mut mm = base.clone();
                        mp.quats[gx] = quat_factorized_retract(base.quats[gx], dp);
                        mm.quats[gx] = quat_factorized_retract(base.quats[gx], dm);
                        let fd = (eval_tr(&mp) - eval_tr(&mm)) / (2.0 * eps);
                        let ag = ana[gx * FRAC_PARAMS_PER_CH + a];
                        let denom = ag.abs().max(fd.abs()).max(1e-3);
                        assert!(
                            (ag - fd).abs() / denom < 0.02 || (ag - fd).abs() < 1e-3,
                            "holonomy quat[{gx}][{a}] FD mismatch: ana={ag:.6}, fd={fd:.6}"
                        );
                    }
                }
                for k in start_pl..FRAC_MAX_PLANES {
                    let mut mp = base.clone();
                    let mut mm = base.clone();
                    mp.planes[gx][k] += eps;
                    mm.planes[gx][k] -= eps;
                    let fd = (eval_tr(&mp) - eval_tr(&mm)) / (2.0 * eps);
                    let ag = ana[gx * FRAC_PARAMS_PER_CH + k];
                    let denom = ag.abs().max(fd.abs()).max(1e-3);
                    assert!(
                        (ag - fd).abs() / denom < 0.02 || (ag - fd).abs() < 1e-3,
                        "holonomy (quat={use_quat}) plane[{gx}][{k}] FD mismatch: ana={ag:.6}, fd={fd:.6}"
                    );
                }
                for a in 0..FRAC_D_MAX {
                    let mut mp = base.clone();
                    let mut mm = base.clone();
                    mp.h_vec[gx][a] += eps;
                    mm.h_vec[gx][a] -= eps;
                    let fd = (eval_tr(&mp) - eval_tr(&mm)) / (2.0 * eps);
                    let ag = ana[gx * FRAC_PARAMS_PER_CH + FRAC_MAX_PLANES + a];
                    let denom = ag.abs().max(fd.abs()).max(1e-3);
                    assert!(
                        (ag - fd).abs() / denom < 0.02 || (ag - fd).abs() < 1e-3,
                        "holonomy (quat={use_quat}) h_vec[{gx}][{a}] FD mismatch: ana={ag:.6}, fd={fd:.6}"
                    );
                }
                let mut mp = base.clone();
                let mut mm = base.clone();
                mp.betas[gx] += eps;
                mm.betas[gx] -= eps;
                let fd = (eval_tr(&mp) - eval_tr(&mm)) / (2.0 * eps);
                let ag = ana[gx * FRAC_PARAMS_PER_CH + FRAC_MAX_PLANES + FRAC_D_MAX];
                let denom = ag.abs().max(fd.abs()).max(1e-3);
                assert!(
                    (ag - fd).abs() / denom < 0.02 || (ag - fd).abs() < 1e-3,
                    "holonomy (quat={use_quat}) beta[{gx}] FD mismatch: ana={ag:.6}, fd={fd:.6}"
                );
            }
        }
    }

    #[test]
    fn test_m2b_fractional_od_band_fd_and_exact_degeneration() {
        use crate::modular::arena::ArenaCursorMut;
        use crate::modular::backbone::{
            assemble_gated_features_soa, backward_backbone_soa, step_backbone_recurrence_soa,
            BackboneGradViewMut, BackboneParamsMut, RtrlSensViewMut,
        };
        use crate::modular::config::{
            required_backbone_grad_floats, required_backbone_params_floats,
            required_rtrl_sens_floats, EngineConfig, MODULAR_NUM_BANDS,
        };
        use crate::modular::engine::DynamicEngine;

        // 1. Exact arena layout verification & 0-byte overhead when OFF
        let cfg_off = EngineConfig::one_config(2, 4, 101);
        let mut eng_off = DynamicEngine::new(cfg_off);
        let (c_off, r_off, ok_off) = eng_off.verify_arena_layout();
        assert!(ok_off && c_off == r_off);
        assert_eq!(eng_off.fractional_band_mean_d_eff(), 0.0);

        let mut cfg_on = EngineConfig::one_config(2, 4, 101);
        cfg_on.backbone.enable_fractional_od_band = true;
        cfg_on.backbone.n_frac_od_slots = 4;
        cfg_on.backbone.init_frac_u = [0.35, 0.45];
        let mut eng_on = DynamicEngine::new(cfg_on);
        let (c_on, r_on, ok_on) = eng_on.verify_arena_layout();
        assert!(ok_on && c_on == r_on && r_on > r_off);
        assert!(eng_on.fractional_band_mean_d_eff() > 2.5 && eng_on.fractional_band_mean_d_eff() < 3.8);

        // 2. Exact degeneration at u = [0, 0] (d=2) and u = [1, 0] (d=3)
        let mut cfg_d2 = EngineConfig::one_config(2, 3, 202);
        cfg_d2.backbone.n_b1_2d = 0;
        cfg_d2.backbone.n_b2_3d = 0;
        cfg_d2.backbone.use_band0 = false;
        cfg_d2.backbone.n_b0 = 0;
        cfg_d2.backbone.enable_j_xor = false;
        cfg_d2.backbone.enable_fractional_od_band = true;
        cfg_d2.backbone.n_frac_od_slots = 3;
        cfg_d2.backbone.freeze_frac_gates = true;
        cfg_d2.backbone.init_frac_u = [0.0, 0.0];
        let mut eng_d2 = DynamicEngine::new(cfg_d2);
        assert!((eng_d2.fractional_band_mean_d_eff() - 2.0).abs() < 1e-6);
        let ein = cfg_d2.input.eff_in_dim();
        for t in 0..5usize {
            let x = [(t as f32) * 0.4 + 0.2, -0.3 * (t as f32), 0.7];
            let _ = eng_d2.step_supervised_class(&x, t % 2, true, true, false);
        }
        // Check rollout state axes x2, x3 are identically 0 at d=2!
        let mut rst = crate::modular::engine::DynamicRolloutState::new(cfg_d2);
        eng_d2.begin_rollout(&mut rst);
        let f_gated = eng_d2.step_rollout(&mut rst, &[0.5, -0.2, 0.9]);
        // feat layout: [eff_in (6), bf_x0(3), bf_x1(3), bf_x2(3), bf_x3(3)]
        for idx in (ein + 6)..(ein + 12) {
            assert!(
                f_gated[idx].abs() < 1e-6,
                "Expected exact 0 on pruned axes x2/x3 at u=[0,0], got f[{idx}]={}",
                f_gated[idx]
            );
        }

        // 3. Exact multi-step Finite-Difference gradient verification on Band F (alpha, 6 planes, u2, u3, in_w)
        let mut cfg = EngineConfig::one_config(2, 2, 303);
        cfg.input.use_delta_channel = false;
        cfg.backbone.use_band0 = false;
        cfg.backbone.n_b0 = 0;
        cfg.backbone.n_b1_2d = 0;
        cfg.backbone.n_b2_3d = 0;
        cfg.backbone.enable_j_xor = false;
        cfg.backbone.enable_fractional_od_band = true;
        cfg.backbone.n_frac_od_slots = 2;
        cfg.backbone.init_frac_u = [0.40, 0.55];
        cfg.backbone.exact_inv_sqrt = true;

        let bb = cfg.backbone;
        let eff_in = cfg.input.eff_in_dim(); // 2
        let nf = bb.active_bf_slots();
        let fdim = bb.feat_dim(eff_in);
        let p_len = required_backbone_params_floats(&bb, eff_in);
        let g_len = required_backbone_grad_floats(&bb, eff_in);
        let s_len = required_rtrl_sens_floats(&bb, eff_in);

        let mut p_buf = vec![0.0_f32; p_len];
        {
            let mut cur = ArenaCursorMut::new(&mut p_buf);
            let mut p = BackboneParamsMut::carve(&mut cur, &bb, eff_in);
            p.init(&bb, eff_in, 777, 0);
        }
        let seq: [[f32; 2]; 3] = [[0.7, -0.4], [-0.5, 0.9], [0.3, 0.6]];
        let target_w: Vec<f32> = (0..fdim).map(|i| ((i as f32) * 0.37 - 1.1).sin()).collect();
        let gate_logits = [0.0_f32; MODULAR_NUM_BANDS];

        let eval_j = |params_raw: &[f32]| -> f32 {
            let mut p_copy = params_raw.to_vec();
            let mut cur = ArenaCursorMut::new(&mut p_copy);
            let p_mut = BackboneParamsMut::carve(&mut cur, &bb, eff_in);
            let p_ref = p_mut.as_ref();
            let mut x0 = vec![0.0_f32; nf];
            let mut x1 = vec![0.0_f32; nf];
            let mut x2 = vec![0.0_f32; nf];
            let mut x3 = vec![0.0_f32; nf];
            let mut norm_inv = [1.0_f32; MODULAR_NUM_BANDS];
            let mut bf_norm_inv = [1.0_f32; 1];
            let mut gv = [0.5_f32; MODULAR_NUM_BANDS];
            let mut gd = [0.0_f32; MODULAR_NUM_BANDS];
            let mut fnm = vec![0.0_f32; fdim];
            let mut fgt = vec![0.0_f32; fdim];
            for x in &seq {
                step_backbone_recurrence_soa(
                    &bb, eff_in, x, &p_ref, &mut [], &mut [], &mut [], &mut [], &mut [],
                    &mut x0, &mut x1, &mut x2, &mut x3, &mut [], &mut [], &mut [], &mut [], None,
                );
                assemble_gated_features_soa(
                    &bb, eff_in, x, &[], &[], &[], &[], &[], &[], &[], &[],
                    &x0, &x1, &x2, &x3, &[], &[], &[], &[], &[], &[], &[],
                    &mut [], &mut [], &mut [], &mut [], &mut [], &mut [],
                    &gate_logits, &mut norm_inv, &mut bf_norm_inv, &mut [], &mut [], &mut gv, &mut gd,
                    &mut fnm, &mut fgt,
                );
            }
            fgt.iter().zip(target_w.iter()).map(|(a, b)| a * b).sum()
        };

        // Analytical RTRL gradient
        let mut s_buf = vec![0.0_f32; s_len];
        let mut g_buf = vec![0.0_f32; g_len];
        let mut p_copy = p_buf.clone();
        {
            let mut pc = ArenaCursorMut::new(&mut p_copy);
            let p_mut = BackboneParamsMut::carve(&mut pc, &bb, eff_in);
            let p_ref = p_mut.as_ref();
            let mut sc = ArenaCursorMut::new(&mut s_buf);
            let mut sens = RtrlSensViewMut::carve(&mut sc, &bb, eff_in);
            let mut gc = ArenaCursorMut::new(&mut g_buf);
            let mut grads = BackboneGradViewMut::carve(&mut gc, &bb, eff_in);
            let mut x0 = vec![0.0_f32; nf];
            let mut x1 = vec![0.0_f32; nf];
            let mut x2 = vec![0.0_f32; nf];
            let mut x3 = vec![0.0_f32; nf];
            let mut norm_inv = [1.0_f32; MODULAR_NUM_BANDS];
            let mut bf_norm_inv = [1.0_f32; 1];
            let mut gv = [0.5_f32; MODULAR_NUM_BANDS];
            let mut gd = [0.0_f32; MODULAR_NUM_BANDS];
            let mut fnm = vec![0.0_f32; fdim];
            let mut fgt = vec![0.0_f32; fdim];
            for x in &seq {
                step_backbone_recurrence_soa(
                    &bb, eff_in, x, &p_ref, &mut [], &mut [], &mut [], &mut [], &mut [],
                    &mut x0, &mut x1, &mut x2, &mut x3, &mut [], &mut [], &mut [], &mut [], Some(&mut sens),
                );
                assemble_gated_features_soa(
                    &bb, eff_in, x, &[], &[], &[], &[], &[], &[], &[], &[],
                    &x0, &x1, &x2, &x3, &[], &[], &[], &[], &[], &[], &[],
                    &mut [], &mut [], &mut [], &mut [], &mut [], &mut [],
                    &gate_logits, &mut norm_inv, &mut bf_norm_inv, &mut [], &mut [], &mut gv, &mut gd,
                    &mut fnm, &mut fgt,
                );
            }
            let mut gfeat = target_w.clone();
            let mut gbf0 = vec![0.0_f32; nf];
            let mut gbf1 = vec![0.0_f32; nf];
            let mut gbf2 = vec![0.0_f32; nf];
            let mut gbf3 = vec![0.0_f32; nf];
            let mut ggates = [0.0_f32; MODULAR_NUM_BANDS];
            backward_backbone_soa(
                &bb, eff_in, &[], &[], &[], &[], &[], &[], &[], &[], &[], &[], &[],
                &norm_inv, &bf_norm_inv, &[], &[], &gv, &gd, &fnm, &mut gfeat, &mut [],
                &mut [], &mut [], &mut [], &mut [], &mut [],
                &mut gbf0, &mut gbf1, &mut gbf2, &mut gbf3, &mut [], &mut [], &mut [],
                &mut ggates, &mut [], &mut [], &mut [], &mut [],
                &sens, &mut grads,
            );
        }

        // Compare every learnable param in p_buf (skipping frozen bf_d0..d3!) against FD
        // Layout of p_buf when n1=0, n2=0: alpha(nf), th(6*nf), u2(nf), u3(nf), d0..d3(4*nf), in_w(nf*eff_in)
        // Layout of g_buf when n1=0, n2=0: alpha(nf), th(6*nf), u2(nf), u3(nf), in_w(nf*eff_in)
        let eps = 1e-3_f32;
        let pre_d = nf + 6 * nf + 2 * nf;
        let mut checked = 0usize;
        for gi in 0..g_len {
            let pi = if gi < pre_d { gi } else { gi + 4 * nf };
            let mut pp = p_buf.clone();
            let mut pm = p_buf.clone();
            pp[pi] += eps;
            pm[pi] -= eps;
            let fd = (eval_j(&pp) - eval_j(&pm)) / (2.0 * eps);
            let ag = g_buf[gi];
            let denom = ag.abs().max(fd.abs()).max(1e-3);
            let rel = (ag - fd).abs() / denom;
            assert!(
                rel < 0.02 || (ag - fd).abs() < 1e-3,
                "M2-B BandF param gi={gi} (pi={pi}) FD mismatch: ana={ag:.6}, fd={fd:.6}, rel={rel:.4}"
            );
            if fd.abs() > 1e-3 {
                checked += 1;
            }
        }
        assert!(checked >= 10, "Expected >=10 active BandF FD gradients, got {checked}");
    }

    #[test]
    fn test_fractional_od_plasticity_revival_invariants_and_zero_overhead() {
        use crate::modular::{FaultInjectable, SeuTarget};

        // 1. Strictly 0 bytes extra state when disabled
        let off_cfg = FractionalOdConfig::bottom_up();
        assert!(!off_cfg.enable_plasticity_revival);
        let net_off = FractionalOdCore::new(2, 4, 24, 101, off_cfg);
        assert_eq!(net_off.local_eps.len(), 0);
        assert_eq!(net_off.quiet_eps.len(), 0);
        assert_eq!(net_off.revival_window_eps.len(), 0);
        assert_eq!(net_off.window_novel_count.len(), 0);
        assert_eq!(net_off.peak_acc_ema.len(), 0);
        assert_eq!(net_off.seen_class_count.len(), 0);

        // 2. Enabled: unseen-channel parity protection + 0 false revivals on cold startup
        let mut on_cfg = FractionalOdConfig::bottom_up();
        on_cfg.enable_plasticity_revival = true;
        on_cfg.enable_quat_retraction = true;
        let mut net = FractionalOdCore::new(2, 4, 24, 101, on_cfg);
        let init_beta_g2 = net.betas[2];
        let init_beta_g3 = net.betas[3];

        let onehot: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Stage 1: train 220 episodes using ONLY channels g0, g1 and classes 0..5
        for ep in 0..220usize {
            net.reset();
            for t in 0..4usize {
                let g = (ep + t) & 1; // only channels 0, 1
                let y = (ep + t) % 5;
                let _ = net.step_supervised(&onehot[g], true, y, 0.025, 0.025);
            }
            net.end_episode();
        }
        assert_eq!(
            net.plasticity_revivals, 0,
            "Cold single-task startup must trigger 0 false revivals, got {}",
            net.plasticity_revivals
        );
        // Unseen channels g2, g3 must NOT collapse off the parity watershed!
        assert!(
            (net.betas[2] - init_beta_g2).abs() < 1e-6 && (net.betas[3] - init_beta_g3).abs() < 1e-6,
            "Unseen channels g2/g3 drifted prematurely: {:.4}->{:.4}, {:.4}->{:.4}",
            init_beta_g2,
            net.betas[2],
            init_beta_g3,
            net.betas[3]
        );

        // Simulate severe Geometric Subspace Lock-In right before Stage 2 arrives:
        // ossified RMSProp (1.5), ossified old proto_visits (500), collapsed gate_u (0.0), all-even betas (0.02)
        for r in net.rms_theta.iter_mut() {
            *r = 1.5;
        }
        for c in 0..5usize {
            net.proto_visits[c] = 500.0;
        }
        net.gate_u[0] = [0.0; 4];
        for g in 0..4usize {
            net.betas[g] = 0.02;
        }
        let pre_local_ep = net.local_eps[0];
        assert!(pre_local_ep >= 200);

        // Stage 2 (ZERO oracles!): introduce 12 unseen classes 5..17 -> must trigger bounded soft Revival ONCE per frame!
        for ep in 0..12usize {
            net.reset();
            let y = 5 + ep;
            let _ = net.step_supervised(&onehot[2], true, y, 0.025, 0.025);
            net.end_episode();
        }
        assert_eq!(
            net.plasticity_revivals, net.frames as u64,
            "H6 Fix: bounded soft revival must fire ONCE per frame per burst ({}), not 59x wipe, got {}",
            net.frames,
            net.plasticity_revivals
        );
        assert!(
            net.local_eps[0] < pre_local_ep / 2,
            "local_eps did not rewind: pre={pre_local_ep}, post={}",
            net.local_eps[0]
        );
        assert!(
            net.rms_theta[0] > 0.50 && net.rms_theta[0] < 0.95,
            "H6 Fix: ossified rms_theta (1.5) must soften by ~50% (not 99.99% wipe!), got {}",
            net.rms_theta[0]
        );
        assert!(
            net.proto_visits[0] > 200.0 && net.proto_visits[0] < 320.0,
            "H6 Fix: old prototype visits (500) must soften gently (~0.55x), got {}",
            net.proto_visits[0]
        );
        assert!(
            net.gate_u[0][0] > 0.05,
            "Collapsed spatial gate_u[0][0] did not escape 0-saddle: {}",
            net.gate_u[0][0]
        );
        assert!(
            net.betas[0] > 0.10,
            "All-even parity saddle betas[0] did not escape 0-saddle: {}",
            net.betas[0]
        );

        // 3. Error-spike revival on reused class IDs (genuine collapse peak > 0.88 -> fa < 0.30)
        let rev_before_spike = net.plasticity_revivals;
        net.local_eps[0] = 200;
        net.peak_acc_ema[0] = 0.95;
        net.frame_acc_ema[0] = 0.15;
        net.rms_theta[0] = 2.0;
        net.reset();
        let _ = net.step_supervised(&onehot[0], true, 0, 0.025, 0.025);
        assert!(
            net.plasticity_revivals > rev_before_spike,
            "Error-spike revival did not fire on 80pp accuracy collapse"
        );
        assert!(
            net.local_eps[0] == 0 && net.rms_theta[0] < 1.2,
            "Error-spike revival did not reset local_eps / soften rms_theta"
        );

        // 4. Bit-30 SEU fault injection & scrubbing covers peak_acc_ema with 0 NaNs
        net.peak_acc_ema[0] = f32::from_bits(net.peak_acc_ema[0].to_bits() ^ (1u32 << 30));
        net.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        let scrubbed = net.scrub_all_seu();
        assert!(scrubbed >= 4, "Expected >=4 scrubbed SEU faults, got {scrubbed}");
        assert!(net.peak_acc_ema[0].is_finite() && net.effective_dim().is_finite());
    }

    #[test]
    fn test_m21_thought_loop_k2_fd_layout_and_readonly() {
        // 1. Zero-overhead invariant when disabled + exact layout when enabled
        let base_cfg = EngineConfig::one_config(3, 3, 2101);
        let mut cfg = base_cfg;
        cfg.backbone.n_b1_2d = 6;
        cfg.backbone.n_b2_3d = 4;
        cfg.backbone.n_nl_pairs = 2;
        cfg.backbone.enable_j_xor = true;
        cfg.backbone.enable_bank_rotor_adapter = true;
        cfg.backbone.exact_inv_sqrt = true;
        cfg.input.learn_norm = false;

        let req_off = modular::required_floats(&cfg);
        cfg.backbone.enable_thought_loop = true;
        cfg.backbone.thought_loop_rank = 4;
        let req_on = modular::required_floats(&cfg);
        assert!(req_on > req_off, "ThoughtLoop ON must allocate loop weights & workspace");

        let mut base = DynamicEngine::new(cfg);
        let (consumed, req, ok) = base.verify_arena_layout();
        assert!(ok && consumed == req, "ThoughtLoop arena mismatch: consumed={consumed}, req={req}, ok={ok}");
        base.set_active_bank(1);

        let ein = cfg.input.eff_in_dim();
        let n_b1 = cfg.backbone.n_b1_2d;
        let n_b2 = cfg.backbone.n_b2_3d;
        let fdim = cfg.feat_dim();
        let r = cfg.backbone.active_thought_rank();

        // Seed non-zero ThoughtLoop, adapter, and head weights to exercise both Pass 1 & Pass 2
        let (off_tl_w_down, off_tl_u_b1, off_tl_u_b2x, off_tl_u_b2y, off_tl_u_b2z);
        {
            let mut cur = modular::ArenaCursorMut::new(base.arena.as_mut_slice());
            let _inp = modular::input::InputViewMut::carve(&mut cur, &cfg.input);
            let _b0 = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
            let bb = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            for (i, w) in bb.tl_w_down.iter_mut().enumerate() {
                *w = 0.28 * ((i as f32) * 0.43 + 0.2).sin();
            }
            for (i, u) in bb.tl_u_b1.iter_mut().enumerate() {
                *u = 0.42 * ((i as f32) * 0.71 - 0.1).cos();
            }
            for (i, u) in bb.tl_u_b2x.iter_mut().enumerate() {
                *u = 0.36 * ((i as f32) * 0.57 + 0.3).sin();
            }
            for (i, u) in bb.tl_u_b2y.iter_mut().enumerate() {
                *u = -0.31 * ((i as f32) * 0.63 + 0.1).cos();
            }
            for (i, u) in bb.tl_u_b2z.iter_mut().enumerate() {
                *u = 0.33 * ((i as f32) * 0.49 - 0.2).sin();
            }
            for bi in 0..cfg.regime.sanitized_banks() {
                let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, bi);
                for (i, w) in bk.actor_w.iter_mut().enumerate() {
                    *w += 0.16 * ((i as f32) * 0.53 + 0.4).sin();
                }
                for (i, w) in bk.reg_w.iter_mut().enumerate() {
                    *w = 0.14 * ((i as f32) * 0.39 - 0.2).cos();
                }
                for (k, t) in bk.adapter_b1_t.iter_mut().enumerate() {
                    *t = 0.29 * if (k & 1) == 0 { 1.0 } else { -0.7 };
                }
                for (s, g) in bk.adapter_b2_gx.iter_mut().enumerate() {
                    *g = 0.24 * ((s as f32) * 0.6 + 0.2).cos();
                }
                for (s, g) in bk.adapter_b2_gy.iter_mut().enumerate() {
                    *g = -0.22 * ((s as f32) * 0.5 + 0.1).sin();
                }
            }
        }

        // Compute exact parameter offsets inside arena
        let off_bb = modular::required_input_floats(&cfg.input)
            + modular::required_band0_weights_floats(&cfg.backbone, ein);
        let bb_size = modular::required_backbone_params_floats(&cfg.backbone, ein);
        let tl_total = r * fdim + n_b1 * r + 3 * n_b2 * r;
        off_tl_w_down = off_bb + bb_size - tl_total;
        off_tl_u_b1 = off_tl_w_down + r * fdim;
        off_tl_u_b2x = off_tl_u_b1 + n_b1 * r;
        off_tl_u_b2y = off_tl_u_b2x + n_b2 * r;
        off_tl_u_b2z = off_tl_u_b2y + n_b2 * r;

        let off_banks = off_bb + cfg.backbone_copies() * bb_size;
        let off_act_bank = off_banks + modular::required_bank_weights_floats(&cfg, 0);
        let off_ws = off_banks
            + modular::required_all_banks_floats(&cfg)
            + modular::required_optimizer_scratchpad_floats(&cfg);

        let seq: [[f32; 3]; 5] = [
            [0.80, -0.40, 0.30],
            [-0.50, 0.75, -0.35],
            [0.45, 0.60, -0.70],
            [-0.60, -0.30, 0.65],
            [0.55, -0.45, 0.42],
        ];

        let eval_obj = |tpl: &DynamicEngine, arena_idx: usize, delta: f32| -> f64 {
            let mut c = tpl.clone();
            c.arena.as_mut_slice()[arena_idx] += delta;
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, false, false);
            }
            (c.probs()[0] as f64).ln() + (c.reg_pred()[0] as f64)
        };

        let mut c = base.clone();
        c.start_episode();
        for x in &seq {
            let _ = c.step_forward(x, true, false);
        }
        let psis = {
            let mut cur = modular::ArenaCursorRef::new(&c.arena.as_slice()[off_ws..]);
            modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg).psis.to_vec()
        };
        let mut lerrs = [0.0_f32; 3];
        modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &psis, None, 0, &mut lerrs);
        c.compute_instant_rtrl_grads(&lerrs, &[1.0]);

        let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
        let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);

        let eps = 1e-3_f32;
        let tol = 8e-4_f64;
        let mut max_g = 0.0_f64;
        let mut check_idx = |name: &str, arena_idx: usize, ana: f32| {
            let jp = eval_obj(&base, arena_idx, eps);
            let jm = eval_obj(&base, arena_idx, -eps);
            let fd = (jp - jm) / (2.0 * eps as f64);
            let err = (ana as f64 - fd).abs();
            max_g = max_g.max(fd.abs());
            assert!(
                err < tol,
                "ThoughtLoop K=2 FD mismatch on {name}: ana={ana:.6}, fd={fd:.6}, err={err:.6}"
            );
        };

        // ThoughtLoop bottleneck & twist generators
        for ri in 0..r {
            for &j in &[0usize, 5, fdim / 2, fdim - 1] {
                let idx = ri * fdim + j;
                check_idx("tl_w_down", off_tl_w_down + idx, ws.g_bb.tl_w_down[idx]);
            }
        }
        for k in 0..n_b1.min(3) {
            for ri in 0..r {
                let idx = k * r + ri;
                check_idx("tl_u_b1", off_tl_u_b1 + idx, ws.g_bb.tl_u_b1[idx]);
            }
        }
        for s in 0..n_b2.min(2) {
            for ri in 0..r {
                let idx = s * r + ri;
                check_idx("tl_u_b2x", off_tl_u_b2x + idx, ws.g_bb.tl_u_b2x[idx]);
                check_idx("tl_u_b2y", off_tl_u_b2y + idx, ws.g_bb.tl_u_b2y[idx]);
                check_idx("tl_u_b2z", off_tl_u_b2z + idx, ws.g_bb.tl_u_b2z[idx]);
            }
        }
        // Band gates (receive BOTH Pass 1 + Pass 2 gradients!) & P2 adapter
        for b in 0..5 {
            check_idx("gate_logits", off_act_bank + b, ws.g_gates[b]);
        }
        let ad_off = off_act_bank + 5;
        for k in 0..3 {
            check_idx("adapter_b1_t", ad_off + k, ws.g_adapter_b1_t[k]);
        }
        check_idx("adapter_b2_gx[0]", ad_off + n_b1, ws.g_adapter_b2_gx[0]);
        check_idx("adapter_b2_gy[0]", ad_off + n_b1 + n_b2, ws.g_adapter_b2_gy[0]);
        // Backbone RTRL parameters through 2-pass ThoughtLoop
        check_idx("b1_alpha[0]", off_bb, ws.g_bb.b1_alpha[0]);
        check_idx("b1_omega[0]", off_bb + n_b1, ws.g_bb.b1_omega[0]);
        check_idx("b1_in_w[0]", off_bb + 2 * n_b1, ws.g_bb.b1_in_w[0]);
        assert!(max_g > 0.05, "Expected non-trivial ThoughtLoop gradients, max_g={max_g}");

        // 2. Pure `&self` rollout & predict_class_readonly equivalence + 0 mutation
        let mut live = base.clone();
        live.start_episode();
        let digest = live.state_digest_fnv1a();
        let mut ro = DynamicRolloutState::new(cfg);
        live.begin_fresh_rollout(&mut ro);
        let mut live_cmp = live.clone();
        for x in &seq {
            let rf = live.step_rollout(&mut ro, x);
            let mf = live_cmp.step_forward(x, false, false);
            let diff = rf.iter().zip(mf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(diff < 1e-6, "ThoughtLoop rollout mismatch: diff={diff}");
        }
        assert_eq!(digest, live.state_digest_fnv1a());
        let seq_refs: [&[f32]; 5] = [&seq[0], &seq[1], &seq[2], &seq[3], &seq[4]];
        let pred_ro = live.predict_class_readonly(&seq_refs).expect("within stack rollout cap");
        let pred_live = live_cmp
            .logits()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        assert_eq!(pred_ro, pred_live);

        // 3. SEU fault injection & scrub safety
        live.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 1, slot_idx: 0 });
        let scrubbed = live.scrub_all_seu();
        assert!(scrubbed >= 1);
        let (p, conf) = live.step_supervised_class(&seq[0], 1, true, true, true);
        assert!(p < 3 && conf.is_finite());
    }

    #[test]
    fn test_m21_cross_bank_blending_fd_zero_forgetting_and_readonly() {
        let mut cfg = EngineConfig::one_config(3, 3, 2102);
        cfg.backbone.n_b1_2d = 6;
        cfg.backbone.n_b2_3d = 4;
        cfg.backbone.n_nl_pairs = 2;
        cfg.backbone.exact_inv_sqrt = true;
        cfg.input.learn_norm = false;
        let req_off = modular::required_floats(&cfg);

        cfg.head.enable_bank_blending = true;
        let req_on = modular::required_floats(&cfg);
        assert!(req_on > req_off, "BankBlending ON must allocate blend scalars & scratch");

        let mut base = DynamicEngine::new(cfg);
        let (consumed, req, ok) = base.verify_arena_layout();
        assert!(ok && consumed == req, "BankBlending arena mismatch: consumed={consumed}, req={req}, ok={ok}");

        // Populate Bank 0 and Bank 1 via real training steps so `train_steps > 0`
        let seq: [[f32; 3]; 4] = [
            [0.85, -0.35, 0.25],
            [-0.45, 0.80, -0.30],
            [0.40, 0.55, -0.75],
            [-0.55, -0.35, 0.70],
        ];
        base.set_active_bank(0);
        base.start_episode();
        for t in 0..8usize {
            let _ = base.step_supervised_class(&seq[t % 4], t % 3, true, true, false);
            let _ = base.step_supervised_reg(&seq[t % 4], 0.6 * (t as f32 * 0.3).sin(), true, true, false);
        }
        base.set_active_bank(1);
        base.start_episode();
        for t in 0..8usize {
            let _ = base.step_supervised_class(&seq[t % 4], (t + 1) % 3, true, true, false);
            let _ = base.step_supervised_reg(&seq[t % 4], -0.5 * (t as f32 * 0.4).cos(), true, true, false);
        }
        assert!(base.bank_train_steps(0) > 0 && base.bank_train_steps(1) > 0);
        assert_eq!(base.bank_train_steps(2), 0);

        // Switch to Bank 2 and seed non-zero blend scalars (including negative sign inversion!)
        base.set_active_bank(2);
        let ein = cfg.input.eff_in_dim();
        let nb = cfg.regime.sanitized_banks();
        let off_bb = modular::required_input_floats(&cfg.input)
            + modular::required_band0_weights_floats(&cfg.backbone, ein);
        let off_banks = off_bb
            + cfg.backbone_copies() * modular::required_backbone_params_floats(&cfg.backbone, ein);
        let mut off_bank2 = off_banks;
        for bi in 0..2usize {
            off_bank2 += modular::required_bank_weights_floats(&cfg, bi);
        }
        let bank2_size = modular::required_bank_weights_floats(&cfg, 2);
        let off_blend_actor = off_bank2 + bank2_size - 2 * nb;
        let off_blend_reg = off_blend_actor + nb;
        let off_ws = off_banks
            + modular::required_all_banks_floats(&cfg)
            + modular::required_optimizer_scratchpad_floats(&cfg);

        // Set blend_actor_u = [0.65, -0.90, 0, 0] and blend_reg_u = [-0.85, 0.55, 0, 0] on Bank 2
        base.arena.as_mut_slice()[off_blend_actor] = 0.65;
        base.arena.as_mut_slice()[off_blend_actor + 1] = -0.90;
        base.arena.as_mut_slice()[off_blend_reg] = -0.85;
        base.arena.as_mut_slice()[off_blend_reg + 1] = 0.55;

        // Snapshot raw bytes of Bank 0 and Bank 1 BEFORE training Bank 2
        let bank0_end = off_banks + modular::required_bank_weights_floats(&cfg, 0);
        let bank1_end = bank0_end + modular::required_bank_weights_floats(&cfg, 1);
        let snap_b0 = base.arena.as_slice()[off_banks..bank0_end].to_vec();
        let snap_b1 = base.arena.as_slice()[bank0_end..bank1_end].to_vec();

        // 1. Exact FD verification on blend_actor_u, blend_reg_u, and backbone RTRL through blended heads!
        let eval_obj = |tpl: &DynamicEngine, arena_idx: usize, delta: f32| -> f64 {
            let mut c = tpl.clone();
            c.arena.as_mut_slice()[arena_idx] += delta;
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, false, false);
            }
            (c.probs()[0] as f64).ln() + (c.reg_pred()[0] as f64)
        };

        let mut c = base.clone();
        c.start_episode();
        for x in &seq {
            let _ = c.step_forward(x, true, false);
        }
        let psis = {
            let mut cur = modular::ArenaCursorRef::new(&c.arena.as_slice()[off_ws..]);
            modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg).psis.to_vec()
        };
        let mut lerrs = [0.0_f32; 3];
        modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &psis, None, 0, &mut lerrs);
        c.compute_instant_rtrl_grads(&lerrs, &[1.0]);

        let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
        let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);

        let eps = 1e-3_f32;
        let tol = 8e-4_f64;
        let mut max_blend_g = 0.0_f64;
        for b in 0..2usize {
            let fd_a = (eval_obj(&base, off_blend_actor + b, eps)
                - eval_obj(&base, off_blend_actor + b, -eps))
                / (2.0 * eps as f64);
            let ana_a = ws.g_blend_actor_u[b] as f64;
            max_blend_g = max_blend_g.max(fd_a.abs());
            assert!(
                (fd_a - ana_a).abs() < tol,
                "blend_actor_u[{b}] FD mismatch: ana={ana_a:.6}, fd={fd_a:.6}"
            );

            let fd_r = (eval_obj(&base, off_blend_reg + b, eps)
                - eval_obj(&base, off_blend_reg + b, -eps))
                / (2.0 * eps as f64);
            let ana_r = ws.g_blend_reg_u[b] as f64;
            max_blend_g = max_blend_g.max(fd_r.abs());
            assert!(
                (fd_r - ana_r).abs() < tol,
                "blend_reg_u[{b}] FD mismatch: ana={ana_r:.6}, fd={fd_r:.6}"
            );
        }
        assert!(max_blend_g > 0.02, "Expected non-trivial blend gradients, max={max_blend_g}");

        // Verify gradient flows through blended sleeping banks into backbone RTRL!
        let n_b1 = cfg.backbone.n_b1_2d;
        for (name, idx, ana) in [
            ("b1_alpha[0]", off_bb, ws.g_bb.b1_alpha[0]),
            ("b1_omega[0]", off_bb + n_b1, ws.g_bb.b1_omega[0]),
            ("gate_logits[2]", off_bank2 + 2, ws.g_gates[2]),
        ] {
            let fd = (eval_obj(&base, idx, eps) - eval_obj(&base, idx, -eps)) / (2.0 * eps as f64);
            assert!(
                (fd - ana as f64).abs() < tol,
                "Blended RTRL FD mismatch on {name}: ana={ana:.6}, fd={fd:.6}"
            );
        }

        // 2. Read-only rollout & readout_reg/class match live blended predictions!
        let mut live = base.clone();
        live.start_episode();
        let mut ro = DynamicRolloutState::new(cfg);
        live.begin_fresh_rollout(&mut ro);
        for x in &seq {
            let _ = live.step_forward(x, false, false);
            let _ = live.step_rollout(&mut ro, x);
        }
        let mut ro_reg = [0.0_f32; 1];
        live.readout_reg_from_features(2, ro.feat_gated(), &mut ro_reg);
        assert!(
            (ro_reg[0] - live.reg_pred()[0]).abs() < 1e-6,
            "Blended readout_reg mismatch: ro={}, live={}",
            ro_reg[0],
            live.reg_pred()[0]
        );
        let ro_cls = live.readout_class_from_features(2, ro.feat_gated(), None);
        let live_cls = live
            .logits()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        assert_eq!(ro_cls, live_cls, "Blended readout_class mismatch");

        // 3. Strict 0% catastrophic forgetting on sleeping Bank 0 & Bank 1 while training Bank 2!
        let mut train_b2 = base.clone();
        train_b2.start_episode();
        for t in 0..40usize {
            let _ = train_b2.step_supervised_class(&seq[t % 4], (t + 2) % 3, true, true, true);
            let _ = train_b2.step_supervised_reg(&seq[t % 4], 0.35, true, true, true);
        }
        assert_eq!(
            &train_b2.arena.as_slice()[off_banks..bank0_end],
            &snap_b0[..],
            "Sleeping Bank 0 was mutated during Bank 2 blended training!"
        );
        assert_eq!(
            &train_b2.arena.as_slice()[bank0_end..bank1_end],
            &snap_b1[..],
            "Sleeping Bank 1 was mutated during Bank 2 blended training!"
        );
    }

    #[test]
    fn test_m3a_fractional_cayley_powers_algebra_fd_and_readonly() {
        use crate::modular::backbone::cayley_frac_powers_3;

        // 1. Pole-free check including critical tan(pi/6)=1/sqrt(3) and tan(pi/4)=1.0!
        let inv_sqrt3 = 1.0_f32 / 3.0_f32.sqrt();
        for &t in &[0.0_f32, inv_sqrt3, -inv_sqrt3, 1.0, -1.0, 2.75, -5.5] {
            let (p, inv_d) = cayley_frac_powers_3(t);
            assert!(inv_d.is_finite() && inv_d > 0.0);
            for (pi, &(c, s)) in p.iter().enumerate() {
                let n2 = c * c + s * s;
                assert!(
                    (n2 - 1.0).abs() < 1e-5,
                    "R^{} norm drift at t={t}: n2={n2}",
                    pi + 1
                );
            }
            // Exact algebraic law: (R_1^2)^3 == (R_1^3)^2
            let cmul = |a: (f32, f32), b: (f32, f32)| -> (f32, f32) {
                (a.0 * b.0 - a.1 * b.1, a.1 * b.0 + a.0 * b.1)
            };
            let r2_3 = cmul(cmul(p[1], p[1]), p[1]);
            let r3_2 = cmul(p[2], p[2]);
            assert!(
                (r2_3.0 - r3_2.0).abs() < 1e-5 && (r2_3.1 - r3_2.1).abs() < 1e-5,
                "(R^2)^3 != (R^3)^2 at t={t}: {r2_3:?} vs {r3_2:?}"
            );
        }

        // 2. Zero-overhead when OFF + exact arena layout & FD gradients (with P1 NL ON!)
        let mut cfg = EngineConfig::one_config(3, 3, 3001);
        cfg.backbone.n_b1_2d = 6;
        cfg.backbone.n_b2_3d = 4;
        cfg.backbone.n_nl_pairs = 2;
        cfg.backbone.enable_j_xor = true;
        cfg.backbone.exact_inv_sqrt = true;
        cfg.input.learn_norm = false;
        let req_off = modular::required_floats(&cfg);

        cfg.backbone.enable_frac_cayley_powers = true;
        cfg.backbone.n_frac_power_triads = 3;
        let req_on = modular::required_floats(&cfg);
        assert!(req_on > req_off);

        let mut base = DynamicEngine::new(cfg);
        let (consumed, req, ok) = base.verify_arena_layout();
        assert!(ok && consumed == req, "M3-A arena mismatch: {consumed} vs {req}, ok={ok}");

        let ein = cfg.input.eff_in_dim();
        let nfp = cfg.backbone.active_fp_triads();
        {
            let mut cur = modular::ArenaCursorMut::new(base.arena.as_mut_slice());
            let _inp = modular::input::InputViewMut::carve(&mut cur, &cfg.input);
            let _b0 = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
            let _bb = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            for bi in 0..cfg.regime.sanitized_banks() {
                let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, bi);
                for (i, w) in bk.actor_w.iter_mut().enumerate() {
                    *w += 0.16 * ((i as f32) * 0.57 + 0.2).sin();
                }
                for (i, w) in bk.reg_w.iter_mut().enumerate() {
                    *w = 0.15 * ((i as f32) * 0.41 - 0.3).cos();
                }
            }
        }

        let off_bb = modular::required_input_floats(&cfg.input)
            + modular::required_band0_weights_floats(&cfg.backbone, ein);
        let bb_size = modular::required_backbone_params_floats(&cfg.backbone, ein);
        let fp_size = nfp * (2 + ein);
        let off_fp_alpha = off_bb + bb_size - fp_size;
        let off_fp_omega = off_fp_alpha + nfp;
        let off_fp_inw = off_fp_omega + nfp;
        let off_banks = off_bb + cfg.backbone_copies() * bb_size;
        let off_ws = off_banks
            + modular::required_all_banks_floats(&cfg)
            + modular::required_optimizer_scratchpad_floats(&cfg);

        let seq: [[f32; 3]; 5] = [
            [0.85, -0.40, 0.30],
            [-0.55, 0.75, -0.35],
            [0.45, 0.60, -0.70],
            [-0.60, -0.30, 0.65],
            [0.50, -0.45, 0.42],
        ];
        let eval_obj = |tpl: &DynamicEngine, idx: usize, delta: f32| -> f64 {
            let mut c = tpl.clone();
            c.arena.as_mut_slice()[idx] += delta;
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, false, false);
            }
            (c.probs()[0] as f64).ln() + (c.reg_pred()[0] as f64)
        };

        let mut c = base.clone();
        c.start_episode();
        for x in &seq {
            let _ = c.step_forward(x, true, false);
        }
        let psis = {
            let mut cur = modular::ArenaCursorRef::new(&c.arena.as_slice()[off_ws..]);
            modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg).psis.to_vec()
        };
        let mut lerrs = [0.0_f32; 3];
        modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &psis, None, 0, &mut lerrs);
        c.compute_instant_rtrl_grads(&lerrs, &[1.0]);

        let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
        let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);

        let eps = 1e-3_f32;
        let tol = 8e-4_f64;
        let mut max_g = 0.0_f64;
        let mut check = |name: &str, idx: usize, ana: f32| {
            let fd = (eval_obj(&base, idx, eps) - eval_obj(&base, idx, -eps)) / (2.0 * eps as f64);
            max_g = max_g.max(fd.abs());
            assert!(
                (fd - ana as f64).abs() < tol,
                "M3-A FD mismatch on {name}: ana={ana:.6}, fd={fd:.6}"
            );
        };

        for g in 0..nfp {
            check("fp_alpha", off_fp_alpha + g, ws.g_bb.fp_alpha[g]);
            check("fp_omega", off_fp_omega + g, ws.g_bb.fp_omega[g]);
            for j in 0..ein.min(4) {
                check("fp_in_w", off_fp_inw + g * ein + j, ws.g_bb.fp_in_w[g * ein + j]);
            }
        }
        // Confirm P1 NL + Band1 + Band2 + Gates remain 100% exact alongside BandFP!
        for b in 0..5 {
            check("gate_logits", off_banks + b, ws.g_gates[b]);
        }
        check("b1_omega[0]", off_bb + cfg.backbone.n_b1_2d, ws.g_bb.b1_omega[0]);
        assert!(max_g > 0.05, "Expected non-trivial M3-A gradients, max_g={max_g}");

        // 3. Read-only rollout equivalence & SEU scrub
        let mut live = base.clone();
        live.start_episode();
        let mut ro = DynamicRolloutState::new(cfg);
        live.begin_fresh_rollout(&mut ro);
        let mut cmp = live.clone();
        for x in &seq {
            let rf = live.step_rollout(&mut ro, x);
            let mf = cmp.step_forward(x, false, false);
            let diff = rf.iter().zip(mf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(diff < 1e-6, "M3-A rollout mismatch: {diff}");
        }
        live.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        let scrubbed = live.scrub_all_seu();
        assert!(scrubbed >= 1);
        let (p, conf) = live.step_supervised_class(&seq[0], 1, true, true, true);
        assert!(p < 3 && conf.is_finite());
    }

    #[test]
    fn test_m3b_powerlaw_tail_loglog_slope_fd_bibo_and_readonly() {
        use crate::modular::backbone::{powerlaw_weights_and_deriv, PT_LAM, PT_ONE_MINUS_LAM};
        use crate::modular::config::MODULAR_PT_SCALES;

        // 1. Direct log-log power-law survival-tail test:
        //    For BIBO-normalized recursion h_m(t) = lam_m * h_m(t-1) + (1 - lam_m) * u_t,
        //    the step-memory survival tail `1 - S(t; beta) = sum_m p_m(beta) * lam_m^t ~ t^{-beta}` on t in [4, 512],
        //    AND the unit-step response strictly obeys BIBO L_inf norm == 1.0 (NEVER sawtooth resets!).
        let ts: [usize; 12] = [4, 6, 9, 14, 22, 34, 52, 80, 125, 195, 310, 512];
        for &beta in &[0.33_f32, 0.50, 0.67, 1.00] {
            let (pm, _) = powerlaw_weights_and_deriv(beta);
            let p_sum: f32 = pm.iter().sum();
            assert!((p_sum - 1.0).abs() < 1e-5, "Scale weights not convex (sum!=1): sum={p_sum}");
            assert!(pm.iter().all(|&v| v > 0.0));

            let mut xs = [0.0_f64; 12];
            let mut ys = [0.0_f64; 12];
            for (idx, &t) in ts.iter().enumerate() {
                let mut k_val = 0.0_f64;
                for m in 0..MODULAR_PT_SCALES {
                    let lam = PT_LAM[m] as f64;
                    k_val += (pm[m] as f64) * lam.powi(t as i32);
                }
                assert!(k_val > 0.0);
                xs[idx] = (t as f64).ln();
                ys[idx] = k_val.ln();
            }
            let mx = xs.iter().sum::<f64>() / xs.len() as f64;
            let my = ys.iter().sum::<f64>() / ys.len() as f64;
            let mut sxx = 0.0_f64;
            let mut sxy = 0.0_f64;
            let mut syy = 0.0_f64;
            for i in 0..xs.len() {
                let dx = xs[i] - mx;
                let dy = ys[i] - my;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
            }
            let slope = sxy / sxx;
            let r2 = (sxy * sxy) / (sxx * syy);
            let beta_hat = -slope;
            assert!(
                r2 > 0.992,
                "Power-law log-log R^2 too low for beta={beta}: R^2={r2:.5}, beta_hat={beta_hat:.4}"
            );
            assert!(
                (beta_hat - beta as f64).abs() < 0.055,
                "Power-law slope mismatch for beta={beta}: beta_hat={beta_hat:.4} (R^2={r2:.5})"
            );

            // Strict unit-DC-gain BIBO contract on unit step input u_t = 1: 0 <= h_m(t) <= 1 and 0 <= y_t <= 1!
            let mut h = [0.0_f32; MODULAR_PT_SCALES];
            let mut prev_y = 0.0_f32;
            for _ in 0..2000 {
                let mut y = 0.0_f32;
                for m in 0..MODULAR_PT_SCALES {
                    h[m] = PT_LAM[m] * h[m] + PT_ONE_MINUS_LAM[m] * 1.0;
                    assert!(h[m] >= 0.0 && h[m] <= 1.0 + 1e-5, "Scale BIBO violation: h[{m}]={}", h[m]);
                    y += pm[m] * h[m];
                }
                assert!(
                    y >= prev_y - 1e-6 && y <= 1.0 + 1e-5,
                    "Unit-DC BIBO / monotonicity violation for beta={beta}: y={y}, prev={prev_y}"
                );
                prev_y = y;
            }
        }

        // 2. Full engine FD verification (with M3-A + M3-B + ThoughtLoop ALL ON simultaneously!)
        let mut cfg = EngineConfig::one_config(3, 3, 3002);
        cfg.backbone.n_b1_2d = 6;
        cfg.backbone.n_b2_3d = 4;
        cfg.backbone.n_nl_pairs = 2;
        cfg.backbone.enable_j_xor = true;
        cfg.backbone.enable_frac_cayley_powers = true;
        cfg.backbone.n_frac_power_triads = 2;
        cfg.backbone.enable_powerlaw_tail = true;
        cfg.backbone.n_powerlaw_channels = 6;
        cfg.backbone.enable_thought_loop = true;
        cfg.backbone.thought_loop_rank = 2;
        cfg.backbone.exact_inv_sqrt = true;
        cfg.input.learn_norm = false;

        let mut base = DynamicEngine::new(cfg);
        let (consumed, req, ok) = base.verify_arena_layout();
        assert!(ok && consumed == req, "M3-A+M3-B+TL arena mismatch: {consumed} vs {req}, ok={ok}");
        assert!(base.powerlaw_mean_beta() > 0.2 && base.powerlaw_mean_beta() < 1.3);

        let ein = cfg.input.eff_in_dim();
        let npt = cfg.backbone.active_pt_channels();
        let tl_r = cfg.backbone.active_thought_rank();
        let fdim = cfg.feat_dim();
        {
            let mut cur = modular::ArenaCursorMut::new(base.arena.as_mut_slice());
            let _inp = modular::input::InputViewMut::carve(&mut cur, &cfg.input);
            let _b0 = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
            let _bb = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            for bi in 0..cfg.regime.sanitized_banks() {
                let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, bi);
                for (i, w) in bk.actor_w.iter_mut().enumerate() {
                    *w += 0.15 * ((i as f32) * 0.49 + 0.1).sin();
                }
                for (i, w) in bk.reg_w.iter_mut().enumerate() {
                    *w = 0.17 * ((i as f32) * 0.37 - 0.2).cos();
                }
            }
        }

        let off_bb = modular::required_input_floats(&cfg.input)
            + modular::required_band0_weights_floats(&cfg.backbone, ein);
        let bb_size = modular::required_backbone_params_floats(&cfg.backbone, ein);
        let tl_size = tl_r * (fdim + cfg.backbone.n_b1_2d + cfg.backbone.n_b2_3d * 3);
        let pt_size = npt * (1 + ein);
        let off_pt_beta = off_bb + bb_size - tl_size - pt_size;
        let off_pt_inw = off_pt_beta + npt;
        let off_banks = off_bb + cfg.backbone_copies() * bb_size;
        let off_ws = off_banks
            + modular::required_all_banks_floats(&cfg)
            + modular::required_optimizer_scratchpad_floats(&cfg);

        let seq: [[f32; 3]; 6] = [
            [0.90, -0.35, 0.25],
            [-0.50, 0.80, -0.30],
            [0.45, 0.55, -0.75],
            [-0.65, -0.25, 0.70],
            [0.55, -0.50, 0.40],
            [-0.35, 0.65, 0.55],
        ];
        let eval_obj = |tpl: &DynamicEngine, idx: usize, delta: f32| -> f64 {
            let mut c = tpl.clone();
            c.arena.as_mut_slice()[idx] += delta;
            c.start_episode();
            for x in &seq {
                let _ = c.step_forward(x, false, false);
            }
            (c.probs()[0] as f64).ln() + (c.reg_pred()[0] as f64)
        };

        let mut c = base.clone();
        c.start_episode();
        for x in &seq {
            let _ = c.step_forward(x, true, false);
        }
        let psis = {
            let mut cur = modular::ArenaCursorRef::new(&c.arena.as_slice()[off_ws..]);
            modular::engine::WorkspaceViewRef::carve(&mut cur, &cfg).psis.to_vec()
        };
        let mut lerrs = [0.0_f32; 3];
        modular::fill_p4_logprob_grads_masked(c.logits(), c.probs(), &psis, None, 0, &mut lerrs);
        c.compute_instant_rtrl_grads(&lerrs, &[1.0]);

        let mut cur_ws = modular::ArenaCursorMut::new(&mut c.arena.as_mut_slice()[off_ws..]);
        let ws = modular::engine::WorkspaceViewMut::carve(&mut cur_ws, &cfg);

        let eps = 1e-3_f32;
        let tol = 8e-4_f64;
        let mut max_pt_g = 0.0_f64;
        for ch in 0..npt {
            let fd_b = (eval_obj(&base, off_pt_beta + ch, eps)
                - eval_obj(&base, off_pt_beta + ch, -eps))
                / (2.0 * eps as f64);
            let ana_b = ws.g_bb.pt_beta_u[ch] as f64;
            max_pt_g = max_pt_g.max(fd_b.abs());
            assert!(
                (fd_b - ana_b).abs() < tol,
                "M3-B pt_beta_u[{ch}] FD mismatch: ana={ana_b:.6}, fd={fd_b:.6}"
            );
            for j in 0..ein.min(3) {
                let idx = ch * ein + j;
                let fd_w = (eval_obj(&base, off_pt_inw + idx, eps)
                    - eval_obj(&base, off_pt_inw + idx, -eps))
                    / (2.0 * eps as f64);
                let ana_w = ws.g_bb.pt_in_w[idx] as f64;
                max_pt_g = max_pt_g.max(fd_w.abs());
                assert!(
                    (fd_w - ana_w).abs() < tol,
                    "M3-B pt_in_w[{ch},{j}] FD mismatch: ana={ana_w:.6}, fd={fd_w:.6}"
                );
            }
        }
        assert!(max_pt_g > 0.02, "Expected non-trivial M3-B gradients, max={max_pt_g}");

        // 3. Rollout bit-exact equivalence & SEU safety
        let mut live = base.clone();
        live.start_episode();
        let mut ro = DynamicRolloutState::new(cfg);
        live.begin_fresh_rollout(&mut ro);
        let mut cmp = live.clone();
        for x in &seq {
            let rf = live.step_rollout(&mut ro, x);
            let mf = cmp.step_forward(x, false, false);
            let diff = rf.iter().zip(mf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(diff < 1e-6, "M3-B rollout mismatch: {diff}");
        }
        live.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        assert!(live.scrub_all_seu() >= 1);
        let pred = live.step_supervised_reg(&seq[0], 0.5, true, true, true);
        assert!(pred.is_finite());
    }

    // =========================================================================
    // Adversarial Verification Regression Suite (PoC 1..8 from v0.6.0 audit)
    // =========================================================================

    #[test]
    fn test_poc1_c1_quat_gate_anti_gauge_continuity_and_180deg() {
        use crate::fractional_od::{quat_gate_alpha2, quat_rot3};
        // Extreme adversarial tilt vector v = (1e6, 1e6): must NEVER bypass small alpha_2!
        let p_adv = [0.6_f32, 0.8_f32, 1.0e6_f32, 1.0e6_f32];
        let ez = [0.0_f32, 0.0, 1.0];
        let q0 = quat_gate_alpha2(p_adv, 0.0);
        let q_tiny = quat_gate_alpha2(p_adv, 1.0e-9);
        let q_small = quat_gate_alpha2(p_adv, 1.0e-4);

        // Continuity at a2 = 0 (zero jump!)
        let jump: f32 = q0.iter().zip(q_tiny.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(jump < 1.0e-6, "C1 discontinuity at a2->0: jump={jump}");

        // Anti-gauge bound: 1 - (R(q_eff) e_z).z <= 8 * a2^2 * 1.25^2
        let r_small = quat_rot3(q_small, ez);
        let dep = 1.0 - r_small[2];
        let bound = 8.0 * (1.0e-4_f32).powi(2) * (1.25_f32).powi(2) + 1.0e-6;
        assert!(dep <= bound, "C1 anti-gauge bypass detected: dep={dep}, bound={bound}");

        // Exact 2D SO(2) at a2 = 0 (non-degenerate, z-axis invariant)
        let r0 = quat_rot3(q0, [1.0, 0.0, 0.5]);
        assert!((r0[2] - 0.5).abs() < 1.0e-5, "C1 a2=0 must preserve z-axis, got {}", r0[2]);
        let n2 = q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3];
        assert!((n2 - 1.0).abs() < 1.0e-5, "C1 a2=0 must stay unit norm, got {n2}");

        // Finite pole-free 180-deg flip at ||v|| = 5/3, a2 = 1.0
        let p_flip = [1.0_f32, 0.0, 5.0 / 3.0, 0.0];
        let q_flip = quat_gate_alpha2(p_flip, 1.0);
        let r_flip = quat_rot3(q_flip, ez);
        assert!((r_flip[2] + 1.0).abs() < 1.0e-5, "C1 exact 180° flip failed: r_flip={r_flip:?}");

        // Exact 90-deg tilt (`||tau|| = sqrt(2) - 1`, `(R e_z).z = 0`)
        let t90 = 2.0_f32.sqrt() - 1.0;
        let u90 = t90 / 1.25;
        let v90 = t90 / (1.0 - u90 * u90).sqrt();
        let q_90 = quat_gate_alpha2([1.0, 0.0, v90, 0.0], 1.0);
        let r_90 = quat_rot3(q_90, ez);
        assert!(r_90[2].abs() < 1.0e-5, "C1 exact 90° tilt failed: r_90={r_90:?}");

        // Degenerate zero parameter vector p = [0, 0, 0, 0] stays finite unit quaternion
        let q_deg = quat_gate_alpha2([0.0; 4], 1.0);
        assert!(q_deg.iter().all(|v| v.is_finite()));
        let n2_deg: f32 = q_deg.iter().map(|v| v * v).sum();
        assert!((n2_deg - 1.0).abs() < 1.0e-5, "C1 degenerate p=0 broke unit norm: n2={n2_deg}");

        // Exact right-derivative dq/d(a2) at a2 = 0 matches finite difference
        let (_, _, dq_da2) = crate::fractional_od::quat_factorized_tangents(p_adv, 0.0);
        let eps = 1.0e-4_f32;
        let q_eps = quat_gate_alpha2(p_adv, eps);
        for i in 0..4usize {
            let fd = (q_eps[i] - q0[i]) / eps;
            assert!(
                (dq_da2[i] - fd).abs() < 1.0e-3,
                "C1 a2=0 right-derivative mismatch at comp {i}: ana={}, fd={fd}",
                dq_da2[i]
            );
        }
    }

    #[test]
    fn test_poc2_c6_cycle_consistency_ep_len_gt_32_zero_drift() {
        let mut cfg = FractionalOdConfig::bottom_up();
        cfg.enable_cycle_consistency = true;
        cfg.enable_quat_retraction = false;
        cfg.freeze_gates = true;
        cfg.init_u = 0.0;
        cfg.lambda_dim = 0.0;
        cfg.lambda_par = 0.0;

        // Exact C_5 rotation (±72°: tan(36°) = 0.72654253 -> psi(theta) = t)
        let t_c5 = (std::f32::consts::PI / 5.0).tan();
        let tm = 4.0_f32;
        let th_c5 = t_c5 / (1.0 - (t_c5 / tm) * (t_c5 / tm)).sqrt();

        // Helper: runs a 45-step (> 32!) C_5 episode with ACTIVE holonomy (`lr_rot > 0.0`, `fa = 0.95 > 0.55`),
        // restoring `planes` after inspecting `hol_grads` each step so CE noise cannot mask or fabricate drift.
        let run_45_steps = |th0: f32, th1: f32| -> (f32, usize) {
            let mut net = FractionalOdCore::new(1, 2, 5, 606, cfg);
            for p in net.planes.iter_mut() {
                *p = [0.0; 15];
            }
            net.planes[0][0] = th0;
            net.planes[1][0] = th1;
            net.betas.fill(0.0);
            let mut st = 0usize;
            net.reset();
            let mut max_wrap_hg = 0.0_f32;
            let mut wrap_steps = 0usize;
            for step in 0..45usize {
                net.frame_acc_ema.fill(0.95); // keep fa > 0.55 so holonomy ALWAYS fires!
                net.planes[0][0] = th0;
                net.planes[1][0] = th1;
                let g = if step % 3 == 0 { 1 } else { 0 };
                st = if g == 0 { (st + 1) % 5 } else { (st + 4) % 5 };
                let mut x = [0.0_f32; 2];
                x[g] = 1.0;
                let _ = net.step_supervised(&x, true, st, 0.01, 0.0);
                let cur_hg = net.hol_grads.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                if step >= 32 {
                    wrap_steps += 1;
                    if cur_hg > max_wrap_hg {
                        max_wrap_hg = cur_hg;
                    }
                }
            }
            (max_wrap_hg, wrap_steps)
        };

        // 1. Exact C_5 across ring-buffer wrap (steps 32..44): MUST yield ~0 holonomy gradient (0 bogus subwords!)
        let (exact_hg, wrap_n) = run_45_steps(th_c5, -th_c5);
        assert_eq!(wrap_n, 13);
        assert!(
            exact_hg < 1.0e-4,
            "C6 ring-buffer wrap bug (ep_len > 32): bogus hol_grad={exact_hg} on exact C_5"
        );

        // 2. Non-vacuity positive control: perturb angle by +0.15 -> holonomy MUST fire strongly on steps 32..44!
        let (pert_hg, _) = run_45_steps(th_c5 + 0.15, -th_c5);
        assert!(
            pert_hg > 1.0e-2,
            "C6 non-vacuity check failed: holonomy did not fire past step 32 (pert_hg={pert_hg})"
        );
    }

    #[test]
    fn test_poc3_h1_hyperplane_saddle_escape_and_no_false_trigger() {
        // Exact reproduction of PoC 3 (H1):
        // 1. Frame converged on 2D C_5 (`d_eff = 2.000`, `gate_u = [0; 4]`, `betas = 0`, 2D prototypes in plane 0..2).
        //    Without H1 saddle escape, CE gradient wrt u_0 is identically 0 and 3D A_4 stays trapped at d_eff = 2.000!
        let mut cfg = FractionalOdConfig::bottom_up();
        cfg.enable_plasticity_revival = false;
        cfg.enable_cycle_consistency = false;
        cfg.init_u = 0.0;
        let mut net = FractionalOdCore::new(2, 2, 12, 303, cfg);
        let onehot = [[1.0_f32, 0.0], [0.0, 1.0]];

        // Place frame strictly on the exact 2D hyperplane saddle (`u_k = 0`, `beta = 0`,
        // cols 0..2 strictly in R^2 plane `p[2..6] = 0`, inactive cols 2..5 = basis e_2..e_4).
        // On this hyperplane, CE gradient wrt u_0 is identically 0!
        for m in 0..net.frames {
            net.gate_u[m] = [0.0; 4];
        }
        net.betas.fill(0.0);
        for m in 0..net.frames {
            for c in 0..net.num_classes {
                let off = (m * net.num_classes + c) * 5;
                for col in 0..5usize {
                    let mut p = net.proto[off + col];
                    if col < 2 {
                        p[2] = 0.0; p[3] = 0.0; p[4] = 0.0; p[5] = 0.0; p[6] = 0.0;
                    } else {
                        p = [0.0; 7];
                        p[col] = 1.0;
                    }
                    net.proto[off + col] = p;
                }
            }
        }
        let mut rng_c5 = crate::math::splitmix64(0xC5_1234_5678);
        for ep in 0..200usize {
            net.reset();
            let mut st = 0usize;
            let len = 1 + (ep % 8);
            for _ in 0..len {
                rng_c5 = crate::math::splitmix64(rng_c5);
                let g = ((rng_c5 >> 16) as usize) & 1;
                st = if g == 0 { (st + 1) % 5 } else { (st + 4) % 5 };
                let _ = net.step_supervised(&onehot[g], true, st, 0.025, 0.025);
            }
            net.end_episode();
        }
        // Converged C_5 MUST stay strictly at d_eff = 2.000 with 0 false saddle probes!
        assert!(
            net.effective_dim() < 2.02 && net.saddle_probes.iter().all(|&p| p == 0),
            "H1 false trigger on converged 2D C_5: d_eff={:.4}, probes={:?}",
            net.effective_dim(),
            net.saddle_probes
        );

        // Construct A_4 Cayley table (12 even permutations of 4 elements)
        let mut perms: Vec<[u8; 4]> = Vec::new();
        for a in 0..4u8 {
            for b in 0..4u8 {
                if b == a { continue; }
                for c in 0..4u8 {
                    if c == a || c == b { continue; }
                    let d = 6 - a - b - c;
                    let p = [a, b, c, d];
                    let mut inv = 0usize;
                    for i in 0..4 { for j in (i+1)..4 { if p[i] > p[j] { inv += 1; } } }
                    if inv % 2 == 0 { perms.push(p); }
                }
            }
        }
        perms.sort();
        let g0 = [1u8, 2, 0, 3]; // (0 1 2)
        let g1 = [0u8, 2, 3, 1]; // (1 2 3)
        let compose = |a: [u8; 4], b: [u8; 4]| [a[b[0] as usize], a[b[1] as usize], a[b[2] as usize], a[b[3] as usize]];
        let mul0: Vec<usize> = perms.iter().map(|&p| perms.binary_search(&compose(p, g0)).unwrap()).collect();
        let mul1: Vec<usize> = perms.iter().map(|&p| perms.binary_search(&compose(p, g1)).unwrap()).collect();
        let id = perms.binary_search(&[0, 1, 2, 3]).unwrap();

        let mut rng = crate::math::splitmix64(0xA4_5ADD1E);
        for ep in 0..400usize {
            net.reset();
            let mut st = id;
            let len = 1 + (ep % 6);
            for _ in 0..len {
                rng = crate::math::splitmix64(rng);
                let g = ((rng >> 16) as usize) & 1;
                st = if g == 0 { mul0[st] } else { mul1[st] };
                let _ = net.step_supervised(&onehot[g], true, st, 0.025, 0.025);
            }
            net.end_episode();
        }
        assert!(
            net.effective_dim() > 2.2,
            "H1 regression: stuck in u_0=0 hyperplane saddle on A_4 (d_eff={:.3})",
            net.effective_dim()
        );

        // 2. Pure Label-Shuffle from hyperplane u=0 must NEVER trigger false H1 probes,
        //    and from default bottom_up (init_u=0.12) must prune to d_eff <= 2.05 with 0 probes!
        let mut cfg_sh0 = FractionalOdConfig::bottom_up();
        cfg_sh0.enable_plasticity_revival = false;
        cfg_sh0.init_u = 0.0;
        let mut net_sh0 = FractionalOdCore::new(2, 2, 12, 304, cfg_sh0);
        let mut rng_sh = crate::math::splitmix64(0x540F_1234);
        for _ in 0..400usize {
            net_sh0.reset();
            for _ in 0..5usize {
                rng_sh = crate::math::splitmix64(rng_sh);
                let g = ((rng_sh >> 16) as usize) & 1;
                rng_sh = crate::math::splitmix64(rng_sh);
                let y = ((rng_sh >> 16) as usize) % 12;
                let _ = net_sh0.step_supervised(&onehot[g], true, y, 0.025, 0.025);
            }
            net_sh0.end_episode();
        }
        assert!(
            net_sh0.saddle_probes.iter().all(|&p| p == 0),
            "H1 false saddle probe on Label-Shuffle: probes={:?}",
            net_sh0.saddle_probes
        );

        let mut cfg_sh = FractionalOdConfig::bottom_up();
        cfg_sh.enable_plasticity_revival = false;
        let mut net_sh = FractionalOdCore::new(2, 2, 12, 305, cfg_sh);
        for _ in 0..2500usize {
            net_sh.reset();
            for _ in 0..5usize {
                rng_sh = crate::math::splitmix64(rng_sh);
                let g = ((rng_sh >> 16) as usize) & 1;
                rng_sh = crate::math::splitmix64(rng_sh);
                let y = ((rng_sh >> 16) as usize) % 12;
                let _ = net_sh.step_supervised(&onehot[g], true, y, 0.025, 0.025);
            }
            net_sh.end_episode();
        }
        assert!(
            net_sh.effective_dim() <= 2.05 && net_sh.saddle_probes.iter().all(|&p| p == 0),
            "H1 false trigger on Label-Shuffle: d_eff={:.3}, probes={:?}",
            net_sh.effective_dim(),
            net_sh.saddle_probes
        );
    }

    #[test]
    fn test_poc4_m5_exact_memory_footprint_accounting() {
        let mut cfg_off = FractionalOdConfig::bottom_up();
        cfg_off.enable_quat_retraction = false;
        cfg_off.enable_cycle_consistency = false;
        cfg_off.enable_plasticity_revival = false;
        let f_off = FractionalOdCore::new(3, 4, 120, 404, cfg_off);
        assert_eq!(f_off.quats.capacity(), 0, "M5: disabled quats must not allocate");
        assert_eq!(f_off.hol_grads.capacity(), 0, "M5: disabled hol_grads must not allocate");
        assert_eq!(f_off.seen_gens.capacity(), 0, "M5: disabled seen_gens must not allocate");

        let mut cfg_on = cfg_off;
        cfg_on.enable_quat_retraction = true;
        cfg_on.enable_cycle_consistency = true;
        let f_on = FractionalOdCore::new(3, 4, 120, 404, cfg_on);
        assert!(
            f_on.memory_footprint_bytes() > f_off.memory_footprint_bytes() + 400,
            "M5: enabled quats + hol_grads must be reflected in memory_footprint_bytes()"
        );

        use crate::modular::regime::BankMetaStore;
        let eng_cfg = EngineConfig::one_config(4, 6, 405);
        let eng = DynamicEngine::new(eng_cfg);
        let arena_bytes = eng.arena.as_slice().len() * core::mem::size_of::<f32>();
        let bank_bytes = eng.regime.banks.as_slice().len() * core::mem::size_of::<modular::BankMeta>();
        let struct_overhead = eng.memory_footprint_bytes() - arena_bytes - bank_bytes;
        assert!(
            struct_overhead > 250,
            "M5: CayleyEngine struct overhead underreported ({struct_overhead} B)"
        );
    }

    #[test]
    fn test_poc5_c5_full_arena_seu_injection_and_100pct_nan_scrub() {
        use crate::modular::regime::BankMetaStore;
        use crate::modular::{FaultInjectable, SeuTarget};
        // 1. ALL-ON DynamicEngine: verify inject_bit30_seu hits EVERY v0.6.0 band + diode + fb + adapter + head!
        let mut cfg = EngineConfig::one_config(4, 4, 505);
        cfg.backbone.enable_fractional_od_band = true;
        cfg.backbone.n_frac_od_slots = 4;
        cfg.backbone.enable_frac_cayley_powers = true;
        cfg.backbone.n_frac_power_triads = 2;
        cfg.backbone.enable_powerlaw_tail = true;
        cfg.backbone.n_powerlaw_channels = 4;
        cfg.backbone.enable_thought_loop = true;
        cfg.backbone.thought_loop_rank = 4;
        cfg.backbone.enable_bank_rotor_adapter = true;
        cfg.backbone.enable_local_feedback = true;
        cfg.backbone.enable_finsler_diode = true;
        cfg.head.enable_bank_blending = true;
        let mut eng = DynamicEngine::new(cfg);
        eng.set_active_bank(1); // Bank 1 has active P2 geodesic rotor adapter under shared_backbone=true!
        eng.start_episode();
        let x4 = [0.5_f32, -0.3, 0.7, -0.2];
        let _ = eng.step_supervised_class(&x4, 1, true, true, false);
        let before = eng.arena.as_slice().to_vec();
        eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 1, slot_idx: 0 });
        let after = eng.arena.as_slice();
        let changed_count = before.iter().zip(after.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert!(
            changed_count >= 25,
            "C5: StateAndWeights SEU must strike all bands + diode/fb/adapter (only {changed_count} changed)"
        );
        // Verify >= 1 bit-flip in EVERY individual v0.6.0 module (Band0, B1, B2, FB, Diode, BandF, FP, PT, TL, Adapter, Blend, State)
        {
            let ein = cfg.input.eff_in_dim();
            let mut cb = modular::ArenaCursorRef::new(&before);
            let mut ca = modular::ArenaCursorRef::new(after);
            let _ = modular::input::InputViewRef::carve(&mut cb, &cfg.input);
            let _ = modular::input::InputViewRef::carve(&mut ca, &cfg.input);
            let b0_b = modular::backbone::Band0WeightsRef::carve(&mut cb, &cfg.backbone, ein);
            let b0_a = modular::backbone::Band0WeightsRef::carve(&mut ca, &cfg.backbone, ein);
            let bb_b = modular::backbone::BackboneParamsRef::carve(&mut cb, &cfg.backbone, ein);
            let bb_a = modular::backbone::BackboneParamsRef::carve(&mut ca, &cfg.backbone, ein);
            let _ = modular::heads::BankWeightsRef::carve(&mut cb, &cfg, 0);
            let _ = modular::heads::BankWeightsRef::carve(&mut ca, &cfg, 0);
            let bk_b = modular::heads::BankWeightsRef::carve(&mut cb, &cfg, 1);
            let bk_a = modular::heads::BankWeightsRef::carve(&mut ca, &cfg, 1);
            for bi in 2..cfg.regime.sanitized_banks() {
                let _ = modular::heads::BankWeightsRef::carve(&mut cb, &cfg, bi);
                let _ = modular::heads::BankWeightsRef::carve(&mut ca, &cfg, bi);
            }
            cb.skip(modular::config::required_optimizer_scratchpad_floats(&cfg));
            ca.skip(modular::config::required_optimizer_scratchpad_floats(&cfg));
            let ws_b = modular::engine::WorkspaceViewRef::carve(&mut cb, &cfg);
            let ws_a = modular::engine::WorkspaceViewRef::carve(&mut ca, &cfg);
            let any_diff = |s1: &[f32], s2: &[f32]| s1.iter().zip(s2).any(|(x, y)| x.to_bits() != y.to_bits());
            assert!(any_diff(b0_b.proj_w, b0_a.proj_w), "C5: Band0 missed by SEU");
            assert!(any_diff(bb_b.b1_alpha, bb_a.b1_alpha), "C5: Band1 missed by SEU");
            assert!(any_diff(bb_b.b2_in_w, bb_a.b2_in_w), "C5: Band2 missed by SEU");
            assert!(any_diff(bb_b.b1_qfb_re, bb_a.b1_qfb_re) && any_diff(bb_b.b2_qfb_x, bb_a.b2_qfb_x), "C5: FB missed by SEU");
            assert!(any_diff(bb_b.b1_vdr_re, bb_a.b1_vdr_re) && any_diff(bb_b.b2_vdr_x, bb_a.b2_vdr_x), "C5: Diode missed by SEU");
            assert!(any_diff(bb_b.bf_th, bb_a.bf_th), "C5: BandF missed by SEU");
            assert!(any_diff(bb_b.fp_omega, bb_a.fp_omega), "C5: M3-A FP missed by SEU");
            assert!(any_diff(bb_b.pt_beta_u, bb_a.pt_beta_u) && any_diff(bb_b.pt_in_w, bb_a.pt_in_w), "C5: M3-B PT missed by SEU");
            assert!(any_diff(bb_b.tl_w_down, bb_a.tl_w_down), "C5: M2.1-A TL missed by SEU");
            assert!(any_diff(bk_b.adapter_b1_t, bk_a.adapter_b1_t), "C5: Adapter missed by SEU");
            assert!(any_diff(bk_b.blend_actor_u, bk_a.blend_actor_u), "C5: M2.1-B Blend missed by SEU");
            assert!(any_diff(ws_b.b0_x, ws_a.b0_x), "C5: State b0_x missed by SEU");
            assert!(any_diff(ws_b.b1_re, ws_a.b1_re), "C5: State b1_re missed by SEU");
            assert!(any_diff(ws_b.b2_x, ws_a.b2_x), "C5: State b2_x missed by SEU");
            assert!(any_diff(ws_b.bf_x0, ws_a.bf_x0), "C5: State bf_x0 missed by SEU");
            assert!(any_diff(ws_b.fp_re, ws_a.fp_re), "C5: State fp_re missed by SEU");
            assert!(any_diff(ws_b.pt_h, ws_a.pt_h) && any_diff(ws_b.pt_y, ws_a.pt_y), "C5: State pt_h/pt_y missed by SEU");
        }
        let scrubbed_inj = eng.scrub_all_seu();
        assert!(
            scrubbed_inj >= changed_count as u64,
            "C5: scrub_all_seu caught {scrubbed_inj} < {changed_count} injected faults!"
        );

        // 2. Full-arena NaN sweep: corrupt EVERY SINGLE FLOAT in arena + PH + InputMeta + Regime + scalars!
        let arena_len = eng.arena.as_slice().len();
        for v in eng.arena.as_mut_slice().iter_mut() {
            *v = f32::NAN;
        }
        eng.regime.banks.as_mut_slice()[0].ph.cusum = f32::NAN;
        eng.regime.banks.as_mut_slice()[0].ph.mu_bank = f32::INFINITY;
        eng.regime.probe_score_sum = f32::NAN;
        eng.regime.last_surp = f32::INFINITY;
        eng.input_meta.inv_sketch_norm = f32::NAN;
        eng.input_meta.delta_scale = f32::NEG_INFINITY;
        eng.last_critic_val = f32::NAN;
        eng.pending_reward = f32::NEG_INFINITY;
        let scrubbed_all = eng.scrub_all_seu();
        assert!(
            scrubbed_all >= arena_len as u64 + 8,
            "C5: Full-arena + metadata NaN sweep missed floats: scrubbed={scrubbed_all}, expected>={}",
            arena_len + 8
        );
        let rem_nan = eng.arena.as_slice().iter().filter(|v| !v.is_finite()).count();
        assert_eq!(rem_nan, 0, "C5: {rem_nan} NaN/Inf floats remained in CayleyEngine arena after scrub!");
        assert!(eng.regime.banks.as_slice()[0].ph.cusum.is_finite()
            && eng.regime.banks.as_slice()[0].ph.mu_bank.is_finite());
        assert!(eng.regime.probe_score_sum.is_finite() && eng.regime.last_surp.is_finite());
        assert!(eng.input_meta.inv_sketch_norm.is_finite() && eng.input_meta.inv_sketch_norm > 0.0);
        assert!(eng.input_meta.delta_scale.is_finite() && eng.input_meta.delta_scale >= 0.1);
        assert!(eng.last_critic_val.is_finite() && eng.pending_reward.is_finite());
        let (_, conf) = eng.step_supervised_class(&x4, 0, true, true, true);
        let rpred = eng.step_supervised_reg(&x4, 0.5, true, true, true);
        assert!(conf.is_finite() && rpred.is_finite());

        // 3. Full-field FractionalOdCore NaN sweep + non-dead basis recovery after State SEU
        let mut fcfg = FractionalOdConfig::bottom_up();
        fcfg.enable_quat_retraction = true;
        fcfg.enable_cycle_consistency = true;
        fcfg.enable_plasticity_revival = true;
        let mut fnet = FractionalOdCore::new(2, 4, 10, 506, fcfg);
        fnet.reset();
        fnet.inject_bit30_seu(SeuTarget::State { slot_idx: 0 });
        assert!(fnet.scrub_all_seu() >= 1);
        let col0_n2: f32 = fnet.state[0][0].iter().map(|v| v * v).sum();
        assert!(
            col0_n2 > 0.99,
            "C5: FractionalOdCore::scrub_all_seu left hit basis column dead at zero (n2={col0_n2})"
        );
        // Also verify pre-existing dead [0; 7] column, dead [0; 4] quat, and dead [0; 6] h_vec recovery (`M-2` + `H-3`):
        fnet.state[0][1] = [0.0; 7];
        fnet.quats[0] = [0.0, 0.0, 0.2, -0.3];
        fnet.h_vec[0] = [0.0; 6];
        fnet.gate_u[0][0] = -0.5;
        assert!(fnet.scrub_all_seu() >= 4, "M-2/H-3: dead basis/quat/h_vec or negative gate_u missed!");
        let col1_n2: f32 = fnet.state[0][1].iter().map(|v| v * v).sum();
        let hv0_n2: f32 = fnet.h_vec[0].iter().map(|v| v * v).sum();
        assert!(col1_n2 > 0.99 && hv0_n2 > 0.99 && fnet.gate_u[0][0] >= 0.0);
        assert!((fnet.quats[0][0] * fnet.quats[0][0] + fnet.quats[0][1] * fnet.quats[0][1]) > 0.99);
        fnet.inject_bit30_seu(SeuTarget::Weights { bank_idx: 0 });
        assert!(fnet.scrub_all_seu() >= 1);
        let hv_after_w: f32 = fnet.h_vec[0].iter().map(|v| v * v).sum();
        assert!(hv_after_w > 0.99, "H-3: Weights SEU left h_vec dead (n2={hv_after_w})");
        fnet.prev_state[0][0][0] = f32::NAN;
        fnet.m_gate_u[0][0] = f32::NAN;
        fnet.rms_gate_u[0][0] = f32::NAN;
        fnet.m_theta[0] = f32::NAN;
        fnet.rms_theta[0] = f32::NAN;
        fnet.proto_visits[0] = f32::NAN;
        fnet.frame_acc_ema[0] = f32::NAN;
        fnet.frame_peak_acc[0] = f32::NAN;
        fnet.cov_ema[0][0][0] = f32::NAN;
        fnet.hol_grads[0] = f32::NAN;
        fnet.quats[0][0] = f32::NAN;
        fnet.planes[0][0] = f32::NAN;
        fnet.betas[0] = f32::NAN;
        fnet.proto[0][0] = f32::NAN;
        fnet.sens[0][0] = f32::NAN;
        fnet.sens_alpha[0][0] = f32::NAN;
        let f_sc = fnet.scrub_all_seu();
        assert!(f_sc >= 16, "C5 FractionalOdCore full-field NaN scrub caught only {f_sc}");
        assert!(fnet.prev_state[0][0][0].is_finite() && fnet.cov_ema[0][0][0].is_finite());
        assert!(fnet.rms_theta[0].is_finite() && fnet.hol_grads[0].is_finite() && fnet.sens[0][0].is_finite());

        // 4. FixedCayleyCore scrub (C-2 zero-state Bit-30 SEU + H-1 healthy operational preservation + M9/lr/cache scrub)
        let mut fx = crate::fixed_point::FixedCayleyCore::new(4, 2, 507);
        // C-2: Bit-30 State SEU on ZERO-INITIALIZED / reset b_state (`0 ^ (1<<30) == +64.0`) MUST be caught!
        fx.reset_episode();
        fx.inject_bit30_seu(SeuTarget::State { slot_idx: 0 });
        assert_eq!(fx.b_state[0].0, 64 * crate::fixed_point::Q24_ONE);
        assert!(fx.scrub_all_seu() >= 1, "C-2 regression: FixedCayleyCore missed Bit-30 State SEU on zero b_state!");
        assert_eq!(fx.b_state[0].0, 0, "C-2 regression: b_state[0] not repaired to 0!");
        // Healthy operational limits MUST trigger 0 false-positive SEU wipes (incl. NASA RUL 125.0 & Welford m2):
        fx.reg_pred = crate::fixed_point::Q39_24(125i64 * crate::fixed_point::Q24_ONE_I64);
        fx.norm_m2[0] = crate::fixed_point::Q39_24(10_000_000i64 * crate::fixed_point::Q24_ONE_I64);
        fx.actor_w[0] = crate::fixed_point::Q8_24(8 * crate::fixed_point::Q24_ONE);
        fx.x_norm[0] = crate::fixed_point::Q8_24(12 * crate::fixed_point::Q24_ONE);
        fx.b_state[0] = crate::fixed_point::Q8_24(32 * crate::fixed_point::Q24_ONE);
        assert_eq!(fx.scrub_all_seu(), 0, "H-1 regression: scrub_all_seu wiped healthy FixedCayleyCore state!");
        assert_eq!(fx.reg_pred.0, 125i64 * crate::fixed_point::Q24_ONE_I64);
        fx.norm_mean[0] = crate::fixed_point::Q39_24(i64::MAX / 2);
        fx.feat[0] = crate::fixed_point::Q8_24(i32::MAX);
        fx.logits[0] = crate::fixed_point::Q8_24(i32::MAX);
        fx.probs[0] = crate::fixed_point::Q8_24(-100);
        fx.lr_ro = crate::fixed_point::Q8_24(-1);
        fx.alpha[0] = crate::fixed_point::Q8_24(i32::MAX);
        assert!(fx.scrub_all_seu() >= 6);
        assert!(fx.probs[0].0 >= 0 && fx.lr_ro.0 > 0);
    }

    #[test]
    fn test_poc6_c2_m3b_bibo_monotonic_no_sawtooth_and_long_horizon_rtrl() {
        use crate::modular::arena::ArenaCursorMut;
        use crate::modular::backbone::{
            powerlaw_beta_and_deriv, powerlaw_weights_and_deriv, step_backbone_recurrence_soa,
            BackboneParamsMut, RtrlSensViewMut,
        };
        use crate::modular::config::MODULAR_PT_SCALES;
        let mut bb = EngineConfig::one_config(2, 1, 600).backbone;
        bb.use_band0 = false;
        bb.n_b1_2d = 0;
        bb.n_b2_3d = 0;
        bb.n_nl_pairs = 0;
        bb.enable_powerlaw_tail = true;
        bb.n_powerlaw_channels = 1;
        bb.freeze_powerlaw_beta = false;
        let ein = 1usize;

        let p_len = modular::required_backbone_params_floats(&bb, ein);
        let mut p_buf = vec![0.0_f32; p_len];
        {
            let mut cur = ArenaCursorMut::new(&mut p_buf);
            let p = BackboneParamsMut::carve(&mut cur, &bb, ein);
            p.pt_beta_u[0] = 0.15;
            p.pt_in_w[0] = 2.0; // constant input x=[1.0] -> u_in = 2.0
        }

        // 1. T = 500 constant input: pt_h must approach 2.0 monotonically, NEVER sawtooth-reset to 0!
        let s_len = modular::required_rtrl_sens_floats(&bb, ein);
        let mut s_buf = vec![0.0_f32; s_len];
        let mut pt_h = vec![0.0_f32; MODULAR_PT_SCALES];
        let mut pt_y = vec![0.0_f32; 1];
        let mut prev_h = [0.0_f32; MODULAR_PT_SCALES];
        let mut ana_dy_dbeta = 0.0_f32;
        let mut ana_dy_dinw = 0.0_f32;
        {
            let mut pc = ArenaCursorMut::new(&mut p_buf);
            let p_mut = BackboneParamsMut::carve(&mut pc, &bb, ein);
            let p_ref = p_mut.as_ref();
            let mut sc = ArenaCursorMut::new(&mut s_buf);
            let mut sens = RtrlSensViewMut::carve(&mut sc, &bb, ein);
            for t in 0..500usize {
                step_backbone_recurrence_soa(
                    &bb, ein, &[1.0_f32], &p_ref,
                    &mut [], &mut [], &mut [], &mut [], &mut [],
                    &mut [], &mut [], &mut [], &mut [],
                    &mut [], &mut [], &mut pt_h, &mut pt_y, Some(&mut sens),
                );
                for m in 0..MODULAR_PT_SCALES {
                    assert!(
                        pt_h[m] >= prev_h[m] - 1e-6 && pt_h[m] <= 2.001,
                        "C2 BIBO violation at t={t}, m={m}: prev={}, cur={}",
                        prev_h[m], pt_h[m]
                    );
                    prev_h[m] = pt_h[m];
                }
                if t == 399 {
                    let (beta, dbeta_du) = powerlaw_beta_and_deriv(p_ref.pt_beta_u[0], bb.exact_inv_sqrt);
                    let (p_w, dp_dbeta) = powerlaw_weights_and_deriv(beta);
                    let mut dy_db = 0.0_f32;
                    let mut dy_dw = 0.0_f32;
                    for m in 0..MODULAR_PT_SCALES {
                        dy_db += dp_dbeta[m] * pt_h[m];
                        dy_dw += p_w[m] * sens.s_pt_x_filt[m * ein];
                    }
                    ana_dy_dbeta = dy_db * dbeta_du;
                    ana_dy_dinw = dy_dw;
                }
            }
        }
        assert!(pt_h[0] > 1.99 && pt_h[MODULAR_PT_SCALES - 1] > 0.15, "Expected real growth on all scales");

        // 2. Verify FD vs RTRL gradients at T = 400 for BOTH `pt_beta_u` AND `pt_in_w` (originally 50.70% err!)
        let eval_t400 = |beta_u: f32, in_w: f32| -> f64 {
            let mut pb = p_buf.clone();
            {
                let mut pc = ArenaCursorMut::new(&mut pb);
                let p = BackboneParamsMut::carve(&mut pc, &bb, ein);
                p.pt_beta_u[0] = beta_u;
                p.pt_in_w[0] = in_w;
            }
            let mut pc = ArenaCursorMut::new(&mut pb);
            let p_mut = BackboneParamsMut::carve(&mut pc, &bb, ein);
            let p_ref = p_mut.as_ref();
            let mut h = vec![0.0_f32; MODULAR_PT_SCALES];
            let mut y = vec![0.0_f32; 1];
            for _ in 0..400usize {
                step_backbone_recurrence_soa(
                    &bb, ein, &[1.0_f32], &p_ref,
                    &mut [], &mut [], &mut [], &mut [], &mut [],
                    &mut [], &mut [], &mut [], &mut [],
                    &mut [], &mut [], &mut h, &mut y, None,
                );
            }
            y[0] as f64
        };
        let eps = 1e-3_f32;
        let fd_b = (eval_t400(0.15 + eps, 2.0) - eval_t400(0.15 - eps, 2.0)) / (2.0 * eps as f64);
        let rel_b = (ana_dy_dbeta as f64 - fd_b).abs() / fd_b.abs().max(1e-4);
        assert!(
            rel_b < 0.02,
            "C2 long-horizon (T=400) pt_beta_u RTRL mismatch: ana={ana_dy_dbeta:.6}, fd={fd_b:.6}, rel={:.2}%",
            rel_b * 100.0
        );
        let fd_w = (eval_t400(0.15, 2.0 + eps) - eval_t400(0.15, 2.0 - eps)) / (2.0 * eps as f64);
        let rel_w = (ana_dy_dinw as f64 - fd_w).abs() / fd_w.abs().max(1e-4);
        assert!(
            rel_w < 0.02,
            "C2 long-horizon (T=400) pt_in_w RTRL mismatch: ana={ana_dy_dinw:.6}, fd={fd_w:.6}, rel={:.2}%",
            rel_w * 100.0
        );
    }

    #[test]
    fn test_poc7bcd_m1_m2_m4_20bank_probe_70bank_blend_and_lru_evict() {
        use crate::modular::regime::BankMetaStore;
        // 1. PoC 7b (M1): max_banks = 20, bank 18 trained on class 1 -> parallel_probe switches to 18!
        let mut cfg20 = EngineConfig::one_config(2, 2, 7002);
        cfg20.regime.max_banks = 20;
        let mut eng20 = DynamicEngine::new(cfg20);
        let x_pos = [1.0_f32, 0.5];
        eng20.set_active_bank(18);
        for _ in 0..25usize {
            eng20.start_episode();
            for _ in 0..4usize {
                let _ = eng20.step_supervised_class(&x_pos, 1, true, true, false);
            }
            let _ = eng20.end_episode_score(1.0, false);
        }
        eng20.regime.banks.as_mut_slice()[18].age_eps = 25;
        eng20.regime.banks.as_mut_slice()[18].ret_ema = 0.95;
        eng20.set_active_bank(0);
        let seq: [&[f32]; 2] = [&x_pos, &x_pos];
        let eval_seqs: [(&[&[f32]], usize); 2] = [(&seq, 1), (&seq, 1)];
        let mut ro = DynamicRolloutState::new(cfg20);
        let out = eng20.parallel_probe_banks_class(&mut ro, &eval_seqs, 0.7);
        assert!(
            out.switched && out.new_bank == 18,
            "M1 regression: parallel_probe_banks_class failed to find bank 18: {out:?}"
        );

        // 2. PoC 7c (M2): max_banks = 70 non-vacuous test!
        //    (a) Train bank 1 (`train_steps > 0`, setting bit 1 in any broken u64 mask!) while bank 65 (`65 % 64 == 1`)
        //        remains unpopulated with huge bogus weights -> bank 65 MUST NOT leak into bank 1!
        //    (b) Then train bank 65 (`train_steps > 0`) -> bank 65 MUST actively blend into bank 1!
        let mut cfg70 = EngineConfig::one_config(2, 2, 7003);
        cfg70.regime.max_banks = 70;
        cfg70.head.enable_bank_blending = true;
        let mut eng70 = DynamicEngine::new(cfg70);
        eng70.set_active_bank(1);
        eng70.start_episode();
        let _ = eng70.step_supervised_class(&x_pos, 0, true, true, false);
        assert!(eng70.bank_train_steps(1) > 0 && eng70.bank_train_steps(65) == 0);
        {
            let ein = cfg70.input.eff_in_dim();
            let mut cur = modular::ArenaCursorMut::new(eng70.arena.as_mut_slice());
            let _ = modular::input::InputViewMut::carve(&mut cur, &cfg70.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg70.backbone, ein);
            for _ in 0..cfg70.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg70.backbone, ein);
            }
            for bi in 0..70usize {
                let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg70, bi);
                if bi == 1 {
                    bk.actor_w.fill(0.0);
                    bk.actor_b.fill(0.0);
                    bk.blend_actor_u[65] = 3.0;
                }
                if bi == 65 {
                    bk.actor_b[0] = 30.0;
                    bk.actor_b[1] = -30.0;
                }
            }
        }
        eng70.set_active_bank(1);
        eng70.start_episode();
        let _ = eng70.step_forward(&x_pos, false, false);
        let max_logit_unpop = eng70.logits().iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_logit_unpop < 1.0,
            "M2 regression: unpopulated bank 65 aliased bank 1 and leaked into blending (max_logit={max_logit_unpop})"
        );
        // Now populate bank 65 and verify it DOES actively blend into bank 1!
        eng70.set_active_bank(65);
        eng70.start_episode();
        let _ = eng70.step_supervised_class(&x_pos, 0, true, true, false);
        assert!(eng70.bank_train_steps(65) > 0);
        eng70.set_active_bank(1);
        eng70.start_episode();
        let _ = eng70.step_forward(&x_pos, false, false);
        let max_logit_pop = eng70.logits().iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_logit_pop > 5.0,
            "M2 regression: populated bank 65 failed to blend into bank 1 (max_logit={max_logit_pop})"
        );

        // 3. PoC 7d (M4 + M-3): LRU eviction via `handle_bank_switch` wipes ALL head params on DualActorCritic AND ProtoMetric!
        let mut cfg_lru = EngineConfig::one_config(4, 4, 7004);
        cfg_lru.backbone.enable_bank_rotor_adapter = true;
        cfg_lru.head.enable_bank_blending = true;
        let mut eng_lru = DynamicEngine::new(cfg_lru);
        {
            let ein = eng_lru.cfg.input.eff_in_dim();
            let mut cur = modular::ArenaCursorMut::new(eng_lru.arena.as_mut_slice());
            let _ = modular::input::InputViewMut::carve(&mut cur, &eng_lru.cfg.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &eng_lru.cfg.backbone, ein);
            for _ in 0..eng_lru.cfg.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &eng_lru.cfg.backbone, ein);
            }
            let bk = modular::heads::BankWeightsMut::carve(&mut cur, &eng_lru.cfg, 0);
            bk.gate_logits.fill(5.5);
            bk.actor_w.fill(7.5);
            bk.actor_b.fill(3.5);
            bk.reg_w.fill(6.5);
            bk.reg_b.fill(2.5);
            bk.adapter_b1_t.fill(1.5);
            bk.idbd_beta_actor.fill(1.2);
            bk.blend_actor_u.fill(2.0);
        }
        eng_lru.handle_bank_switch(modular::regime::BankSwitchOutcome {
            drift_detected: true,
            switched: true,
            new_bank: 0,
            evicted_lru: true,
        });
        {
            let ein = eng_lru.cfg.input.eff_in_dim();
            let mut cur = modular::ArenaCursorRef::new(eng_lru.arena.as_slice());
            let _ = modular::input::InputViewRef::carve(&mut cur, &eng_lru.cfg.input);
            let _ = modular::backbone::Band0WeightsRef::carve(&mut cur, &eng_lru.cfg.backbone, ein);
            for _ in 0..eng_lru.cfg.backbone_copies() {
                let _ = modular::backbone::BackboneParamsRef::carve(&mut cur, &eng_lru.cfg.backbone, ein);
            }
            let bk = modular::heads::BankWeightsRef::carve(&mut cur, &eng_lru.cfg, 0);
            assert!(bk.actor_w.iter().all(|&v| v.abs() < 0.2), "M4: actor_w not reset");
            assert!(bk.actor_b.iter().all(|&v| v == 0.0), "M4: actor_b leaked");
            assert!(bk.reg_w.iter().all(|&v| v == 0.0), "M4: reg_w leaked");
            assert!(bk.reg_b.iter().all(|&v| v == 0.0), "M4: reg_b leaked");
            assert!(bk.adapter_b1_t.iter().all(|&v| v == 0.0), "M4: adapter leaked");
            assert!(bk.idbd_beta_actor.iter().all(|&v| v == 0.0), "M4: idbd leaked");
            assert!(bk.blend_actor_u.iter().all(|&v| v == 0.0), "M4: blend leaked");
            assert!((bk.gate_logits[0] + 0.25).abs() < 1e-6, "M-3: gate_logits not restored to init defaults");
        }
        // ProtoMetric LRU eviction: must wipe stale prototypes AND restore unit-norm S^{D-1} prototypes (never dead 0)!
        let mut cfg_pm = EngineConfig::one_config(4, 4, 7006);
        cfg_pm.head.kind = modular::HeadKind::ProtoMetric;
        let mut eng_pm = DynamicEngine::new(cfg_pm);
        {
            let ein = cfg_pm.input.eff_in_dim();
            let mut cur = modular::ArenaCursorMut::new(eng_pm.arena.as_mut_slice());
            let _ = modular::input::InputViewMut::carve(&mut cur, &cfg_pm.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg_pm.backbone, ein);
            for _ in 0..cfg_pm.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg_pm.backbone, ein);
            }
            let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg_pm, 0);
            bk.proto.fill(9.0);
            bk.proto_visits.fill(42.0);
        }
        eng_pm.handle_bank_switch(modular::regime::BankSwitchOutcome {
            drift_detected: true,
            switched: true,
            new_bank: 0,
            evicted_lru: true,
        });
        {
            let ein = cfg_pm.input.eff_in_dim();
            let fdim = cfg_pm.feat_dim();
            let mut cur = modular::ArenaCursorRef::new(eng_pm.arena.as_slice());
            let _ = modular::input::InputViewRef::carve(&mut cur, &cfg_pm.input);
            let _ = modular::backbone::Band0WeightsRef::carve(&mut cur, &cfg_pm.backbone, ein);
            for _ in 0..cfg_pm.backbone_copies() {
                let _ = modular::backbone::BackboneParamsRef::carve(&mut cur, &cfg_pm.backbone, ein);
            }
            let bk = modular::heads::BankWeightsRef::carve(&mut cur, &cfg_pm, 0);
            assert!(bk.proto_visits.iter().all(|&v| v == 0.0), "M4: proto_visits leaked");
            let n2_p0: f32 = bk.proto[..fdim].iter().map(|v| v * v).sum();
            assert!((n2_p0 - 1.0).abs() < 1e-3, "M-3: ProtoMetric LRU eviction left non-unit prototype (n2={n2_p0})");
        }
        // 4. PoC 7d (M4 IndepBB): LRU eviction under `shared_backbone = false` re-initializes private backbone too!
        {
            let mut cfg_ind_lru = EngineConfig::one_config(2, 2, 7005);
            cfg_ind_lru.backbone.shared_backbone = false;
            cfg_ind_lru.regime.max_banks = 2;
            let mut eng_lru = DynamicEngine::new(cfg_ind_lru);
            let ein = cfg_ind_lru.input.eff_in_dim();
            {
                let mut cur = modular::ArenaCursorMut::new(eng_lru.arena.as_mut_slice());
                let _ = modular::input::InputViewMut::carve(&mut cur, &cfg_ind_lru.input);
                let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg_ind_lru.backbone, ein);
                let bb0 = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg_ind_lru.backbone, ein);
                bb0.b1_in_w.fill(7.5_f32);
            }
            eng_lru.handle_bank_switch(modular::regime::BankSwitchOutcome {
                drift_detected: true,
                switched: true,
                new_bank: 0,
                evicted_lru: true,
            });
            let mut cur = modular::ArenaCursorRef::new(eng_lru.arena.as_slice());
            let _ = modular::input::InputViewRef::carve(&mut cur, &cfg_ind_lru.input);
            let _ = modular::backbone::Band0WeightsRef::carve(&mut cur, &cfg_ind_lru.backbone, ein);
            let bb0_after = modular::backbone::BackboneParamsRef::carve(&mut cur, &cfg_ind_lru.backbone, ein);
            assert!(
                bb0_after.b1_in_w.iter().all(|&v| (v - 7.5).abs() > 1.0),
                "M4 IndepBB regression: LRU eviction left stale private backbone weights!"
            );
        }
    }

    #[test]
    fn test_poc8_h2_h3_h4_m6_m7_m8_m9_invariants() {
        use crate::modular::XRayTelemetry;

        // 1. H2: Band F can truly prune to d_eff = 2.000 (no 0.04 floor!)
        let mut cfg_bf = EngineConfig::one_config(2, 2, 8001);
        cfg_bf.backbone.enable_fractional_od_band = true;
        cfg_bf.backbone.n_frac_od_slots = 4;
        cfg_bf.backbone.init_frac_u = [0.0, 0.0];
        let mut eng_bf = DynamicEngine::new(cfg_bf);
        eng_bf.start_episode();
        let _ = eng_bf.step_supervised_class(&[0.5, -0.5], 0, true, true, false);
        assert!(
            eng_bf.fractional_band_mean_d_eff() < 2.02,
            "H2 regression: Band F cannot prune to 2.0, got {}",
            eng_bf.fractional_band_mean_d_eff()
        );

        // 2. M8: XRayTelemetry::effective_dim counts Band F + M3-A FP + M3-B PT!
        let base_dim = DynamicEngine::new(EngineConfig::one_config(2, 2, 8002)).xray_snapshot().effective_dim;
        let mut cfg_all = EngineConfig::one_config(2, 2, 8002);
        cfg_all.backbone.enable_fractional_od_band = true;
        cfg_all.backbone.n_frac_od_slots = 4;
        cfg_all.backbone.enable_frac_cayley_powers = true;
        cfg_all.backbone.n_frac_power_triads = 2;
        cfg_all.backbone.enable_powerlaw_tail = true;
        cfg_all.backbone.n_powerlaw_channels = 4;
        let all_dim = DynamicEngine::new(cfg_all).xray_snapshot().effective_dim;
        assert!(
            all_dim > base_dim + 20.0,
            "M8 regression: XRayTelemetry::effective_dim ignored M2-B/M3 bands (base={base_dim}, all={all_dim})"
        );

        // 3. H3: rot2_cayley / rot3_cayley clamp cleanly at ±4.5 with exact 0 derivative when saturated
        let (y0, y1) = crate::algebra::rot2_cayley_apply(5.0, (1.0, 0.0));
        let (c0, c1) = crate::algebra::rot2_cayley_apply(4.5, (1.0, 0.0));
        assert!((y0 - c0).abs() < 1e-6 && (y1 - c1).abs() < 1e-6, "H3: rot2_cayley must clamp at 4.5, not zero!");
        let (_, dt2) = crate::algebra::rot2_cayley_backward(5.0, (1.0, 0.0), (0.3, -0.7));
        assert_eq!(dt2, 0.0, "H3: saturated rot2_cayley_backward must return 0.0 derivative");
        let (_, (dgx, dgy, dgz)) = crate::algebra::rot3_cayley_vec_backward((5.0, -5.0, 6.0), (1.0, 0.0, 0.0), (0.2, -0.3, 0.5));
        assert_eq!((dgx, dgy, dgz), (0.0, 0.0, 0.0), "H3: saturated rot3_cayley_vec_backward must return 0.0");

        // 4. H4: IndepBB Cross-Bank Blending restricts blending strictly to Skip + Band 0!
        let mut cfg_ind = EngineConfig::one_config(2, 2, 8003);
        cfg_ind.backbone.shared_backbone = false;
        cfg_ind.head.enable_bank_blending = true;
        let blend_d = cfg_ind.blend_feat_dim();
        assert!(blend_d < cfg_ind.feat_dim(), "H4: IndepBB blend_feat_dim must exclude private B1/B2");
        let mut eng_ind = DynamicEngine::new(cfg_ind);
        // Populate bank 0, set huge weights ONLY in bank 0's private indices [blend_d..fdim], and blend from bank 1!
        eng_ind.set_active_bank(0);
        eng_ind.start_episode();
        let _ = eng_ind.step_supervised_class(&[0.5, -0.4], 0, true, true, false);
        {
            let ein = cfg_ind.input.eff_in_dim();
            let fdim = cfg_ind.feat_dim();
            let mut cur = modular::ArenaCursorMut::new(eng_ind.arena.as_mut_slice());
            let _ = modular::input::InputViewMut::carve(&mut cur, &cfg_ind.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg_ind.backbone, ein);
            for _ in 0..cfg_ind.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg_ind.backbone, ein);
            }
            let b0 = modular::heads::BankWeightsMut::carve(&mut cur, &cfg_ind, 0);
            for c in 0..2 {
                for j in 0..blend_d { b0.actor_w[c * fdim + j] = 0.0; }
                for j in blend_d..fdim { b0.actor_w[c * fdim + j] = 80.0; }
            }
            let b1 = modular::heads::BankWeightsMut::carve(&mut cur, &cfg_ind, 1);
            b1.blend_actor_u[0] = 3.0;
        }
        eng_ind.set_active_bank(1);
        eng_ind.start_episode();
        let _ = eng_ind.step_forward(&[0.5, -0.4], false, false);
        let ind_max_logit = eng_ind.logits().iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            ind_max_logit < 5.0,
            "H4 regression: IndepBB blending bled private B1/B2 coordinates (max_logit={ind_max_logit})"
        );

        // 5. M6: Par6 apply_parallel_probe_scores rejects dead bank with ret_ema < 0.35!
        use crate::modular::regime::{BankMetaStore, DynamicBanks};
        let mut rcfg = EngineConfig::one_config(2, 2, 8005).regime;
        rcfg.max_banks = 4;
        let mut reg = modular::RegimeController::new(DynamicBanks::new(&rcfg));
        reg.banks.as_mut_slice()[1].age_eps = 20;
        reg.banks.as_mut_slice()[1].ret_ema = 0.05; // dead bank!
        let out_dead = reg.apply_parallel_probe_scores(&[0.01, 0.04, 0.0, 0.0], 0.7);
        assert!(!out_dead.switched, "M6 regression: Par6 switched to dead bank with ret_ema=0.05");

        // 6. M7: FractionalOdCore f32 vs Q1.14 parity under heterogeneous frame d_eff!
        let mut qnet = FractionalOdCore::new(2, 2, 6, 8006, FractionalOdConfig::bottom_up());
        qnet.gate_u[0] = [0.0, 0.0, 0.0, 0.0]; // frame 0: d_eff = 2.0
        qnet.gate_u[1] = [1.0, 1.0, 1.0, 0.0]; // frame 1: d_eff = 5.0
        let x0 = [1.0_f32, 0.0];
        let x1 = [0.0_f32, 1.0];
        qnet.reset();
        for c in 0..6usize {
            let _ = qnet.step_supervised(if c % 2 == 0 { &x0 } else { &x1 }, true, c, 0.025, 0.025);
        }
        let q14 = qnet.export_proto_q14();
        let seq: [&[f32]; 3] = [&x0, &x1, &x0];
        assert_eq!(
            qnet.predict_k_ahead_readonly(&seq),
            qnet.predict_k_ahead_q14_readonly(&seq, &q14),
            "M7 regression: f32 vs Q1.14 disagreed under heterogeneous frame d_eff"
        );

        // 7. M9: seen_gens handles num_inputs = 80 without mod-64 alias & p4 grads preserve exact zero-sum
        let mut r_cfg = FractionalOdConfig::bottom_up();
        r_cfg.enable_plasticity_revival = true;
        let mut g80 = FractionalOdCore::new(1, 80, 4, 8007, r_cfg);
        let mut x80 = [0.0_f32; 80];
        x80[0] = 1.0;
        g80.reset();
        let _ = g80.step_supervised(&x80, true, 0, 0.01, 0.01);
        assert_eq!(g80.seen_gens[0], 1);
        assert_eq!(g80.seen_gens[64], 0, "M9 regression: generator 64 aliased with generator 0!");

        let logits_ext = [100.0_f32, -50.0, f32::NAN, 0.0];
        let mut probs = [0.0_f32; 4];
        let mut psis = [0.0_f32; 4];
        let mut grads = [0.0_f32; 4];
        modular::rational_probs_p4_masked_into(&logits_ext, None, &mut probs, &mut psis);
        assert!(probs[0] > 0.99, "H-2: clamped logit +100.0 must stay argmax, got probs={probs:?}");
        assert_eq!(psis[1], 0.0, "M9: z <= -20 must yield psi = 0.0");
        modular::fill_p4_logprob_grads_masked(&logits_ext, &probs, &psis, None, 3, &mut grads);
        assert!(grads.iter().all(|g| g.is_finite()));
        let sum_g: f32 = grads.iter().sum();
        assert!(sum_g.abs() < 1e-5, "M9: p4 logprob grads broke zero-sum invariant: sum={sum_g}");
        // Also exercise the `sum_other.abs() > 4.0` zero-sum rescaling branch directly (`L5`):
        let mut grads_hi = [0.0_f32; 4];
        modular::fill_p4_logprob_grads_masked(&[1.0, 0.0, 0.0, 0.0], &[0.5; 4], &[6.0; 4], None, 0, &mut grads_hi);
        let sum_hi: f32 = grads_hi.iter().sum();
        assert!(sum_hi.abs() < 1e-5, "M9: rescaled p4 logprob grads broke zero-sum: sum={sum_hi}");
        assert!(grads_hi[0].abs() <= 4.0001, "M9: rescaled winner grad exceeded clamp 4.0: {}", grads_hi[0]);

        // 8. M-1 cross-cutting parity in `math::rational_probs_p4_into` & `algebra::fill_p4_logprob_grads`:
        let mut mp = [0.0_f32; 4];
        let mut mpsi = [0.0_f32; 4];
        let mut mg = [0.0_f32; 4];
        crate::math::rational_probs_p4_into(&logits_ext, &mut mp, &mut mpsi);
        assert!(mp[0] > 0.99, "M-1/H-2: math::rational_probs_p4_into must clamp +100.0 consistently: mp={mp:?}");
        assert_eq!(mpsi[1], 0.0, "M-1: math::rational_probs_p4_into must zero psi at z <= -20");
        crate::algebra::fill_p4_logprob_grads(&[1.0, 0.0, 0.0, 0.0], &[0.5; 4], &[6.0; 4], 0, &mut mg);
        let sum_mg: f32 = mg.iter().sum();
        assert!(sum_mg.abs() < 1e-5, "M-1: algebra::fill_p4_logprob_grads broke zero-sum: sum={sum_mg}");

        // 9. H-2 regression: optimizers, losses, rational activations, and KerrKernelBank clamp (never silently zero!)
        let mut w_rms = 0.0_f32;
        let mut v_rms = 0.04_f32;
        crate::algebra::rmsprop_step(&mut w_rms, &mut v_rms, 1.0, 0.1, 0.0, 8.0, false);
        assert!((w_rms - 0.3).abs() < 1e-4, "H-2 regression: rmsprop_step zeroed valid grad=1.0 (w={w_rms})");
        let mse = crate::modular::MseLoss::default();
        let mut g_mse = [0.0_f32; 1];
        let l_mse = crate::modular::CustomLoss::loss_and_grad(&mse, &[0.0], &[3.0], &mut g_mse);
        assert!(l_mse > 1.5 && (g_mse[0] + 2.0).abs() < 1e-5, "H-2 regression: MseLoss zeroed r=-3.0 (l={l_mse}, g={:?})", g_mse);
        let ml = crate::modular::RationalMultiLabelLoss::default();
        let mut g_ml = [0.0_f32; 1];
        let l_ml = crate::modular::CustomLoss::loss_and_grad(&ml, &[50.0], &[1.0], &mut g_ml);
        assert!(l_ml < 1e-3, "H-2 regression: RationalMultiLabelLoss zeroed logit=50.0 (l={l_ml})");
        assert!(crate::fractional_od::frac_sat_theta_and_deriv(100.0).0 > 3.9, "H-2: frac_sat_theta zeroed at 100.0");
        assert!((crate::math::rational_pos_and_deriv(20.0).0 - 2.0).abs() < 1e-6, "H-2: rational_pos zeroed at 20.0");
        let mut s_lk = 1.0_f32;
        let _ = crate::algebra::rational_lk_balance_step(&mut s_lk, 50.0, 0.1, 0.1, 0.5, 1.5);
        assert!(s_lk > 1.0, "H-2: rational_lk_balance_step zeroed loss_proxy=50.0 (s_lk={s_lk})");
        let mut kkb = crate::memory::KerrKernelBank::new(4, 3, 2, 16, 0.90);
        let mut tmp_k = [0.0_f32; 4];
        kkb.update_action_value(&[1.0, 0.0, 0.0, 0.0], 0, 2.8, 1.0, &mut tmp_k);
        assert!(kkb.q_vals[0] > 1.9 && kkb.q_max[0] > 2.4, "H-2: KerrKernelBank zeroed target_q=2.8!");

        // 10. C-1 / H-1 / H-2 / M-1 / M-2 adversarial regressions:
        // H-1: Lyapunov gate MUST crush update on err_sq > 1e6 (never invert to 1.0!), abs_sat & squash clamp!
        let g_lyap_hi = crate::algebra::lyapunov_backbone_gate(2.0e6, 1.0, 1.0, 0.0, 1e-4);
        assert!(g_lyap_hi < 1.0e-4, "H-1 regression: lyapunov_backbone_gate inverted on err_sq=2e6 ({g_lyap_hi})");
        assert!(crate::algebra::rational_abs_sat_and_deriv(33.0).0 > 0.9, "H-1: rational_abs_sat zeroed at 33.0");
        assert!(crate::math::algebraic_squash(5.0e4) > 0.99, "H-1: algebraic_squash zeroed at 5e4");

        // H-2: NaN logits must NEVER be promoted over negative finite logits; masked_argmax & fill_p4 edge cases
        let neg_nan = [-10.0_f32, -9.0, f32::NAN];
        let mut p_nn = [0.0_f32; 3];
        let mut psi_nn = [0.0_f32; 3];
        crate::math::rational_probs_p4_into(&neg_nan, &mut p_nn, &mut psi_nn);
        assert_eq!(p_nn[2], 0.0, "H-2: math::rational_probs_p4_into promoted NaN over negative logits: {p_nn:?}");
        assert_eq!(psi_nn[2], 0.0);
        assert!(p_nn[1] > p_nn[0]);
        let mut pm_nn = [0.0_f32; 3];
        let mut psim_nn = [0.0_f32; 3];
        modular::rational_probs_p4_masked_into(&neg_nan, None, &mut pm_nn, &mut psim_nn);
        assert_eq!(pm_nn, p_nn, "L-1/H-2: masked vs unmasked p4 probs disagreed: {pm_nn:?} vs {p_nn:?}");
        assert_eq!(modular::heads::masked_argmax(&[f32::NAN, -5.0], None), 1, "H-2: masked_argmax picked NaN!");
        let mut g_oob = [9.0_f32; 3];
        crate::algebra::fill_p4_logprob_grads(&[1.0, 0.0, -1.0], &[0.5, 0.3, 0.2], &[1.0; 3], 99, &mut g_oob);
        assert_eq!(g_oob, [0.0; 3], "H-2: fill_p4_logprob_grads wrote bogus grads for target >= na");
        let mut g_allnan = [9.0_f32; 3];
        crate::algebra::fill_p4_logprob_grads(&[f32::NAN; 3], &[0.33; 3], &[1.0; 3], 0, &mut g_allnan);
        assert_eq!(g_allnan, [0.0; 3], "H-2: fill_p4_logprob_grads wrote bogus grads on all-NaN logits");
        let mut q_p = [crate::fixed_point::Q8_24(0); 2];
        let mut q_psi = [crate::fixed_point::Q8_24(0); 2];
        crate::fixed_point::q24_rational_p4_into(
            &[crate::fixed_point::Q8_24(0), crate::fixed_point::Q8_24(-25 * crate::fixed_point::Q24_ONE)],
            &mut q_p,
            &mut q_psi,
        );
        assert_eq!(q_psi[1].0, 0, "H-2: q24_rational_p4_into failed to zero psi at z_raw <= -20");

        // C-1: Head forward clamps logits at +64 (never zeroes!) & preserves MultiReg RUL = 125.0!
        let mut cfg_c1 = EngineConfig::one_config(2, 2, 8010);
        cfg_c1.head.kind = modular::HeadKind::DualActorCritic;
        let mut eng_c1 = DynamicEngine::new(cfg_c1);
        {
            let ein = cfg_c1.input.eff_in_dim();
            let fdim = cfg_c1.feat_dim();
            let mut cur = modular::ArenaCursorMut::new(eng_c1.arena.as_mut_slice());
            let _ = modular::input::InputViewMut::carve(&mut cur, &cfg_c1.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg_c1.backbone, ein);
            for _ in 0..cfg_c1.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg_c1.backbone, ein);
            }
            let bk = modular::heads::BankWeightsMut::carve(&mut cur, &cfg_c1, 0);
            bk.actor_w.fill(0.0);
            bk.actor_b[0] = 80.0;
            bk.actor_b[1] = 10.0;
            bk.reg_w.fill(0.0);
            bk.reg_b[0] = 125.0;
            let _ = fdim;
        }
        eng_c1.start_episode();
        let _ = eng_c1.step_forward(&[0.0, 0.0], false, false);
        assert!((eng_c1.logits()[0] - 64.0).abs() < 1e-4, "C-1: logit > 64 was zeroed instead of clamped: {:?}", eng_c1.logits());
        assert!((eng_c1.reg_pred()[0] - 125.0).abs() < 1e-3, "C-1: reg_pred=125.0 was zeroed: {:?}", eng_c1.reg_pred());

        // C-1: Band 1 selectivity gate with beta=2.5, b_delta=-5.0 (arg=-12.5) stays at delta=0.05 (no flip to 1.0!)
        let mut bb_sel = EngineConfig::one_config(2, 2, 8011).backbone;
        bb_sel.use_band0 = false;
        bb_sel.n_b1_2d = 1;
        bb_sel.n_b2_3d = 0;
        bb_sel.n_nl_pairs = 0;
        bb_sel.enable_selectivity = true;
        let ein_s = 1usize;
        let mut p_s = vec![0.0_f32; modular::required_backbone_params_floats(&bb_sel, ein_s)];
        {
            let mut cur = modular::arena::ArenaCursorMut::new(&mut p_s);
            let p = modular::backbone::BackboneParamsMut::carve(&mut cur, &bb_sel, ein_s);
            p.b1_alpha[0] = 2.0; // eff_a2 ~ 4 -> at delta=0.05, lam ~ 0.833; at bogus delta=1.0, lam ~ 0.20!
            p.b1_omega[0] = 0.0;
            p.b1_beta[0] = 2.5;
            p.b1_bdelta[0] = -5.0; // beta * z = -12.5 (|arg| > 10.0!)
        }
        let mut pc = modular::arena::ArenaCursorMut::new(&mut p_s);
        let p_mut = modular::backbone::BackboneParamsMut::carve(&mut pc, &bb_sel, ein_s);
        let p_ref = p_mut.as_ref();
        let mut b1_re = [1.0_f32];
        let mut b1_im = [0.0_f32];
        modular::backbone::step_backbone_recurrence_soa(
            &bb_sel, ein_s, &[0.0_f32], &p_ref,
            &mut b1_re, &mut b1_im, &mut [], &mut [], &mut [],
            &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], None,
        );
        assert!(
            b1_re[0] > 0.75,
            "C-1 regression: selectivity gate |beta*z|=12.5 zeroed arg to 0.0 and forgot state (b1_re={})",
            b1_re[0]
        );
    }

    #[test]
    fn test_phase0_total_clamp_q24_i32_min_and_input_z_saturation() {
        use axiom_zero::total_clamp_f32;
        // 1. total_clamp_f32 never panics even when lo > hi or bounds/x are NaN/Inf
        assert_eq!(total_clamp_f32(f32::NAN, -2.0, 3.0), 0.0);
        assert_eq!(total_clamp_f32(5.0, 3.0, -2.0), 3.0);
        assert_eq!(total_clamp_f32(-5.0, 3.0, -2.0), -2.0);
        assert_eq!(total_clamp_f32(f32::INFINITY, 1.0, 4.0), 4.0);
        assert_eq!(total_clamp_f32(f32::NEG_INFINITY, f32::NAN, 2.0), 0.0);

        // 2. q24_clamp(x, Q8_24(i32::MIN)) must not panic in debug mode
        let clamped_min = crate::fixed_point::q24_clamp(
            crate::fixed_point::Q8_24(42),
            crate::fixed_point::Q8_24(i32::MIN),
        );
        assert_eq!(clamped_min.0, 42);
        let clamped_lo = crate::fixed_point::q24_clamp(
            crate::fixed_point::Q8_24(i32::MIN),
            crate::fixed_point::Q8_24(i32::MIN),
        );
        assert_eq!(clamped_lo.0, i32::MIN + 1);

        // 3. Large legitimate Z-score saturates at ±xn_lim instead of silently zeroing,
        //    and nominal clean stream incurs 0 SEU faults while raw NaN increments telemetry!
        let mut eng = DynamicEngine::new(EngineConfig::one_config(2, 2, 9001));
        eng.start_episode();
        for t in 0..40usize {
            let x = if (t & 1) == 0 { [1.0_f32, -1.0] } else { [-1.0_f32, 1.0] };
            let _ = eng.step_supervised_class(&x, t & 1, true, true, true);
        }
        assert_eq!(eng.total_seu_faults(), 0, "Nominal stream triggered false SEU!");

        // Large legitimate step (25.0 -> Z > 12) must saturate to positive xn_lim, not 0.0!
        let feat = eng.step_forward(&[25.0, -25.0], false, true);
        assert!(feat[0] > 0.5, "Large legitimate step Z-score was zeroed instead of saturated: {}", feat[0]);
        assert!(feat[1] < -0.5, "Large legitimate negative step Z-score was zeroed: {}", feat[1]);
        assert_eq!(eng.total_seu_faults(), 0, "Finite step 25.0 should not count as SEU!");

        let _ = eng.step_forward(&[f32::NAN, 0.0], false, true);
        assert!(eng.total_seu_faults() >= 1, "Raw NaN input must increment SEU telemetry!");
    }

    #[test]
    fn test_m31_thalamus_modality_isolation_and_cortical_columns_profile() {
        use crate::modular::regime::BankMetaStore;
        // 1. Domain-isolated RegimeController probe: Regression drift NEVER probes a Classification-only bank!
        let mut cfg = EngineConfig::cortical_columns(4, 4, 6, 9101);
        cfg.regime.ph_warmup = 6;
        cfg.regime.probe_episodes = 2;
        let mut eng = DynamicEngine::new(cfg);
        let (consumed, expected, ok) = eng.verify_arena_layout();
        assert!(ok && consumed == expected, "CorticalColumns arena mismatch");
        assert!(!eng.cfg.backbone.shared_backbone && eng.cfg.head.enable_bank_blending);

        let x = [0.6_f32, -0.4, 0.2, 0.7];
        // Populate Bank 0 with Classification steps only, Bank 1 with Classification steps only
        for b in 0..2usize {
            eng.set_active_bank(b);
            eng.start_episode();
            for t in 0..4usize {
                let _ = eng.step_supervised_class(&x, t % 4, true, true, false);
            }
            let _ = eng.end_episode_score(0.95, true);
            if let Some(m) = eng.regime.banks.as_mut_slice().get_mut(b) {
                m.age_eps = 10;
                m.cooldown_until = 0;
            }
        }
        assert!(eng.regime.banks.as_slice()[0].cls_steps > 0);
        assert_eq!(eng.regime.banks.as_slice()[0].reg_steps, 0);
        assert_eq!(eng.regime.banks.as_slice()[0].rl_steps, 0);

        // Switch to Bank 2, switch modality to Regression, trigger PH drift -> MUST NOT probe Bank 0/1 (cls-only)!
        eng.set_active_bank(2);
        eng.start_episode();
        let _ = eng.step_supervised_reg(&x, 0.5, true, true, false);
        eng.regime.total_episodes = 50;
        if let Some(m2) = eng.regime.banks.as_mut_slice().get_mut(2) {
            m2.age_eps = 20;
            m2.cooldown_until = 0;
            m2.ph.episodes_seen = 20;
            m2.ph.mu_bank = 0.90;
            m2.ph.cusum = m2.ph.threshold;
        }
        let drifted = eng.end_episode_score(0.05, true);
        assert!(drifted, "Expected drift trigger on Bank 2");
        assert_eq!(
            eng.regime.active_bank, 3,
            "M3.1 violation: Regression drift probed a Classification bank instead of allocating fresh Bank 3!"
        );
        assert_eq!(eng.regime.probe_eps_left, 0);

        // 2. Modal isolation of Cross-Bank Blending:
        // Bank 0 has huge actor_w from Classification (`cls_steps > 0`, `rl_steps == 0`).
        // When Bank 4 runs RL (`decide_rl`), Bank 0 MUST NOT bleed into Bank 4's logits even with huge blend_actor_u!
        {
            let mut cur = modular::ArenaCursorMut::new(eng.arena.as_mut_slice());
            let ein = cfg.input.eff_in_dim();
            let _ = modular::input::InputViewMut::carve(&mut cur, &cfg.input);
            let _ = modular::backbone::Band0WeightsMut::carve(&mut cur, &cfg.backbone, ein);
            for _ in 0..cfg.backbone_copies() {
                let _ = modular::backbone::BackboneParamsMut::carve(&mut cur, &cfg.backbone, ein);
            }
            let b0 = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, 0);
            b0.actor_b.fill(40.0);
            for _ in 1..4usize {
                let _ = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, 1);
            }
            let b4 = modular::heads::BankWeightsMut::carve(&mut cur, &cfg, 4);
            b4.blend_actor_u[0] = 3.0;
        }
        eng.set_active_bank(4);
        eng.start_episode();
        let _ = eng.decide_rl(&x, true, false, false);
        let max_rl_logit = eng.logits().iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_rl_logit < 5.0,
            "M3.1 violation: Classification bank 0 bled into RL bank 4 logits (max={max_rl_logit})"
        );

        // 3. CountSketch SEU telemetry parity
        let mut sk = DynamicEngine::new(EngineConfig::high_dim_sketch(4, 32, 8, 9102));
        sk.start_episode();
        let mut bad_x = [0.1_f32; 32];
        bad_x[17] = f32::NAN;
        let _ = sk.step_supervised_class(&bad_x, 0, true, true, false);
        assert_eq!(sk.total_seu_faults(), 1, "CountSketch raw NaN input must increment SEU telemetry");
    }

    #[test]
    fn test_m4a_continuous_cauchy_exact_fd_and_ou_zero_bias() {
        use crate::modular::heads::{continuous_cauchy_step, eval_continuous_cauchy_kernel_and_grads};

        // 1. Central Finite-Difference verification of (1/K)*dK/dz and (1/K)*dK/ds
        let eps = 1e-3_f32;
        for &(z, s, prev_ou, a_raw, rho) in &[
            (0.35_f32, 0.2_f32, -0.15_f32, 0.6_f32, 0.85_f32),
            (-0.8_f32, -0.4_f32, 0.25_f32, -1.3_f32, 0.85_f32),
            (1.1_f32, 0.0_f32, 0.0_f32, 0.45_f32, 0.0_f32),
        ] {
            let (k0, _, _, dlogk_dz, dlogk_ds, _, _) =
                eval_continuous_cauchy_kernel_and_grads(z, s, prev_ou, a_raw, rho, true, false);
            let (kzp, ..) = eval_continuous_cauchy_kernel_and_grads(z + eps, s, prev_ou, a_raw, rho, true, false);
            let (kzm, ..) = eval_continuous_cauchy_kernel_and_grads(z - eps, s, prev_ou, a_raw, rho, true, false);
            let fd_z = (kzp - kzm) / (2.0 * eps * k0);
            assert!(
                (fd_z - dlogk_dz).abs() < 1e-3,
                "Cauchy z-score FD mismatch at ({z},{s}): an={dlogk_dz} vs fd={fd_z}"
            );

            let (ksp, ..) = eval_continuous_cauchy_kernel_and_grads(z, s + eps, prev_ou, a_raw, rho, true, false);
            let (ksm, ..) = eval_continuous_cauchy_kernel_and_grads(z, s - eps, prev_ou, a_raw, rho, true, false);
            let fd_s = (ksp - ksm) / (2.0 * eps * k0);
            assert!(
                (fd_s - dlogk_ds).abs() < 1e-3,
                "Cauchy sigma-score FD mismatch at ({z},{s}): an={dlogk_ds} vs fd={fd_s}"
            );
        }

        // 2. Empirical zero-bias E[d log K / dz] == 0 under conditional OU (rho = 0.85)
        let mut hcfg = EngineConfig::continuous_rl(1, 4, 1, 9201).head;
        hcfg.ou_rho = 0.85;
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let logits = [0.4_f32];
        let log_sig = [0.3_f32];
        let mut ou_state = [0.0_f32];
        let mut act_raw = [0.0_f32];
        let mut act_exec = [0.0_f32];
        let mut lerr = [0.0_f32];
        let mut esig = [0.0_f32];
        let mut sum_z_score = 0.0_f64;
        let mut sum_ou_sq = 0.0_f64;
        let n_draws = 25_000usize;
        for _ in 0..n_draws {
            esig[0] = 0.0;
            continuous_cauchy_step(
                &hcfg,
                true,
                true,
                &mut rng,
                &logits,
                &log_sig,
                &mut ou_state,
                &mut act_raw,
                &mut act_exec,
                &mut lerr,
                &mut esig,
            );
            sum_z_score += lerr[0] as f64;
            sum_ou_sq += (ou_state[0] * ou_state[0]) as f64;
        }
        let mean_z = (sum_z_score / n_draws as f64).abs();
        let mean_ou_sq = sum_ou_sq / n_draws as f64;
        assert!(mean_z < 0.03, "OU conditional Cauchy score biased! |E[score]|={mean_z}");
        assert!(mean_ou_sq > 0.01 && mean_ou_sq < 2.5, "OU state variance out of range: {mean_ou_sq}");

        // 3. Engine layout, exact FD RTRL gradient, 0 false SEU scrubs, and Bit-30 recovery
        let cfg = EngineConfig::continuous_rl(2, 4, 2, 9202);
        let mut eng = DynamicEngine::new(cfg);
        let (consumed, expected, ok) = eng.verify_arena_layout();
        assert!(ok && consumed == expected, "ContinuousControl arena layout mismatch");

        let mut act = [0.0_f32; 2];
        eng.start_episode();
        for t in 0..30usize {
            let x = [0.4 * ((t as f32) * 0.2), -0.3, 0.25, -0.15];
            let v = eng.decide_continuous_rl(&x, &mut act, true, false, true);
            assert!(v.is_finite() && act[0].abs() <= 1.0 && act[1].abs() <= 1.0);
            eng.observe_rl_reward(0.1, &x, (t % 10) == 9, true);
            if (t % 10) == 9 {
                let _ = eng.end_episode_score(0.6, true);
                eng.start_episode();
            }
        }
        assert_eq!(eng.total_seu_faults(), 0, "Nominal continuous RL triggered false SEU!");

        // Active Bit-30 SEU injection + recovery
        eng.inject_bit30_seu(SeuTarget::StateAndWeights {
            bank_idx: eng.regime.active_idx(),
            slot_idx: 0,
        });
        let v_rec = eng.decide_continuous_rl(&[0.2, -0.1, 0.3, -0.2], &mut act, true, false, true);
        assert!(v_rec.is_finite() && act[0].is_finite() && act[1].is_finite());
        assert!(eng.total_seu_faults() > 0, "Bit-30 SEU must be detected and scrubbed");
        for &v in eng.arena.as_slice() {
            assert!(v.is_finite(), "Surviving NaN/Inf after SEU scrub!");
        }
    }

    #[test]
    fn test_m4b_spatial_d4_exact_dihedral_invariance_and_covariance() {
        use crate::modular::input::spatial_d4_project;

        // Asymmetric 5x5 grid so all 8 dihedral elements produce distinct arrays
        let s = 5usize;
        let mut grid = [0.0_f32; 25];
        for r in 0..s {
            for c in 0..s {
                grid[r * s + c] = 0.35 * (r as f32) - 0.55 * (c as f32) + 0.17 * ((r * r + c) as f32);
            }
        }
        grid[0 * s + 1] = 3.1;
        grid[1 * s + 4] = -2.4;
        grid[4 * s + 2] = 1.9;

        let transform = |op: usize| -> [f32; 25] {
            let mut out = [0.0_f32; 25];
            for r in 0..s {
                for c in 0..s {
                    let (sr, sc) = match op {
                        0 => (r, c),                   // Identity
                        1 => (s - 1 - c, r),           // Rot90
                        2 => (s - 1 - r, s - 1 - c),   // Rot180
                        3 => (c, s - 1 - r),           // Rot270
                        4 => (r, s - 1 - c),           // FlipH (u -> -u, v -> v)
                        5 => (s - 1 - r, c),           // FlipV (u -> u, v -> -v)
                        6 => (c, r),                   // Transpose (u <-> v)
                        _ => (s - 1 - c, s - 1 - r),   // Anti-Transpose
                    };
                    out[r * s + c] = grid[sr * s + sc];
                }
            }
            out
        };

        let mut base = [0.0_f32; 16];
        let f0 = spatial_d4_project(&grid, s, &mut base);
        assert_eq!(f0, 0);

        for op in 1..8usize {
            let g_op = transform(op);
            let mut feat = [0.0_f32; 16];
            let f_op = spatial_d4_project(&g_op, s, &mut feat);
            assert_eq!(f_op, 0);
            for ch in 0..8usize {
                assert!(
                    (feat[ch] - base[ch]).abs() < 1e-5,
                    "SpatialD4 invariant ch {ch} broke under op {op}: {} vs {}",
                    feat[ch],
                    base[ch]
                );
            }
        }

        // FlipH (op=4): u -> -u negates ch[8], ch[11], ch[12], ch[14], preserves ch[9], ch[10], ch[13], ch[15]
        let mut fliph = [0.0_f32; 16];
        let _ = spatial_d4_project(&transform(4), s, &mut fliph);
        assert!((fliph[8] + base[8]).abs() < 1e-5);
        assert!((fliph[9] - base[9]).abs() < 1e-5);
        assert!((fliph[10] - base[10]).abs() < 1e-5);
        assert!((fliph[11] + base[11]).abs() < 1e-5);
        assert!((fliph[12] + base[12]).abs() < 1e-5);
        assert!((fliph[13] - base[13]).abs() < 1e-5);
        assert!((fliph[14] + base[14]).abs() < 1e-5);
        assert!((fliph[15] - base[15]).abs() < 1e-5);

        // Transpose (op=6): u <-> v swaps (8,9), (12,13), (14,15), negates ch[10], preserves ch[11]
        let mut transp = [0.0_f32; 16];
        let _ = spatial_d4_project(&transform(6), s, &mut transp);
        assert!((transp[8] - base[9]).abs() < 1e-5);
        assert!((transp[9] - base[8]).abs() < 1e-5);
        assert!((transp[10] + base[10]).abs() < 1e-5);
        assert!((transp[11] - base[11]).abs() < 1e-5);
        assert!((transp[12] - base[13]).abs() < 1e-5);
        assert!((transp[13] - base[12]).abs() < 1e-5);
        assert!((transp[14] - base[15]).abs() < 1e-5);
        assert!((transp[15] - base[14]).abs() < 1e-5);

        // End-to-end EngineConfig::spatial_d4 arena & NaN telemetry check + OneConfig unchanged bytes check
        let mut eng = DynamicEngine::new(EngineConfig::spatial_d4(3, s, 9301));
        let (c, e, ok) = eng.verify_arena_layout();
        assert!(ok && c == e);
        eng.start_episode();
        let _ = eng.step_supervised_class(&grid, 1, true, true, true);
        assert_eq!(eng.total_seu_faults(), 0);
        let mut bad_grid = grid;
        bad_grid[11] = f32::NAN;
        let _ = eng.step_supervised_class(&bad_grid, 1, true, true, false);
        assert!(eng.total_seu_faults() >= 1);
    }

    #[test]
    fn test_m4b_kerr_episodic_overlay_seu_and_lru_sync() {
        use crate::modular::regime::BankMetaStore;
        use crate::modular::{FaultInjectable, KerrEpisodicOverlay, SeuTarget, XRayTelemetry};

        let mut ov = KerrEpisodicOverlay::new(12, 3, 9401);
        ov.start_episode();
        let (a0, _) = ov.decide_text("block storage driver disk array blk stall", true, false, true);
        assert!(a0 < 12);
        ov.observe_step_reward(0.0);
        let (a1, _) = ov.decide_text("hotfix ready repair staged run verify suite", true, false, true);
        assert!(a1 < 12);
        ov.observe_step_reward(1.0);
        let _ = ov.end_episode_with_solved(1.0, true, true);
        assert!(ov.belief_banks[0].active_count > 0);
        assert_eq!(FaultInjectable::total_seu_faults(&ov), 0, "Nominal Kerr overlay triggered false SEU");

        // Trigger LRU eviction of Bank 0 after populating Banks 0, 1, 2
        for b in 0..3usize {
            ov.engine.set_active_bank(b);
            ov.start_episode();
            let _ = ov.decide_text("posix capability gate clue perm denied", true, false, false);
            ov.observe_step_reward(1.0);
            let _ = ov.end_episode_with_solved(1.0, true, true);
            if let Some(m) = ov.engine.regime.banks.as_mut_slice().get_mut(b) {
                m.age_eps = 30;
                m.cooldown_until = 0;
                m.last_used_ep = b * 5;
            }
        }
        assert!(ov.belief_banks[0].active_count > 0);
        ov.engine.set_active_bank(2);
        ov.engine.regime.total_episodes = 40;
        if let Some(m2) = ov.engine.regime.banks.as_mut_slice().get_mut(2) {
            m2.ph.episodes_seen = 30;
            m2.ph.mu_bank = 0.9;
            m2.ph.cusum = m2.ph.threshold;
        }
        // Exhaust probe on best-matching bank or force cooldown so LRU evicts Bank 0
        for b in 0..2usize {
            if let Some(mb) = ov.engine.regime.banks.as_mut_slice().get_mut(b) {
                mb.cooldown_until = 999;
            }
        }
        ov.start_episode();
        let _ = ov.decide_text("gateway proxy filter webhook json parse drop", true, false, false);
        ov.observe_step_reward(-1.0);
        let _ = ov.end_episode_with_solved(-1.0, false, true);
        assert_eq!(ov.engine.regime.active_idx(), 0, "Expected LRU eviction back to oldest Bank 0");
        assert_eq!(ov.belief_banks[0].active_count, 0, "LRU eviction did not clear evicted belief KerrBank!");
        assert_eq!(ov.obs_banks[0].active_count, 0, "LRU eviction did not clear evicted obs KerrBank!");

        // Bit-30 SEU injection + recovery
        ov.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        let scrubbed = ov.scrub_all_seu();
        assert!(scrubbed > 0);
        let snap = ov.xray_snapshot();
        assert!(snap.memory_bytes > 0 && snap.seu_faults_total >= scrubbed);
        for &v in ov.engine.arena.as_slice().iter().chain(ov.belief.state.iter()) {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_m5_serde_mcc6_mcb6_q14_and_fixed_point_nostd_bit_exact() {
        use crate::fixed_point::{FixedCayleyCore, FixedCayleyCoreNoStd, Q39_24, FIXED_2D_SLOTS};
        use crate::modular::config::{required_floats, EngineConfig};
        use crate::modular::engine::{DynamicEngine, StaticEngine};
        use crate::modular::traits::{FaultInjectable, SeuTarget};
        use crate::serde_bin::{BankQuant, SerdeError};

        // 1. Bit-exactness: heap FixedCayleyCore vs stack-only FixedCayleyCoreNoStd over 500 steps + SEU
        let mut fc_heap = FixedCayleyCore::new(4, 3, 2026);
        let mut fc_nostd = FixedCayleyCoreNoStd::<4, FIXED_2D_SLOTS, 3>::new(2026);
        let mut rng = crate::math::splitmix64(0x9E37_79B9);
        for step in 0..500usize {
            let mut x_q = [Q39_24(0); 4];
            for item in &mut x_q {
                rng = crate::math::splitmix64(rng);
                let v = (((rng >> 48) as i32) - 32768) as f32 / 16384.0;
                *item = Q39_24::from_f32_boundary(v);
            }
            let target = step % 3;
            let p_h = fc_heap.step_supervised_class_q(&x_q, target, true);
            let p_n = fc_nostd.step_supervised_class_q(&x_q, target, true);
            assert_eq!(p_h, p_n, "class prediction diverged at step {step}");
            assert_eq!(fc_heap.logits, fc_nostd.logits, "logits diverged at step {step}");
            assert_eq!(fc_heap.probs, fc_nostd.probs, "probs diverged at step {step}");

            let ty = Q39_24::from_f32_boundary(((target as f32) - 1.0) * 0.5);
            let r_h = fc_heap.step_supervised_reg_q(&x_q, ty, true);
            let r_n = fc_nostd.step_supervised_reg_q(&x_q, ty, true);
            assert_eq!(r_h, r_n, "reg_pred diverged at step {step}");

            if step == 250 {
                fc_heap.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 2 });
                fc_nostd.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 2 });
                let s_h = fc_heap.scrub_all_seu();
                let s_n = fc_nostd.scrub_all_seu();
                assert!(s_h > 0 && s_h == s_n, "SEU scrub mismatch: {s_h} vs {s_n}");
            }
        }
        assert_eq!(
            fc_heap.state_digest_fnv1a(),
            fc_nostd.state_digest_fnv1a(),
            "0-ULP digest mismatch between heap and no_std FixedCayleyCore!"
        );

        // 2. Stack StaticEngine slice MCC6 + corruption immutability + MCB6 Q1.14 transfer
        let cfg = EngineConfig::cortical_columns(3, 6, 3, 77);
        let req_f = required_floats(&cfg);
        assert!(req_f <= 24_576, "unexpected req_f={req_f}");
        let mut s_eng = StaticEngine::<24_576, 3>::try_new(cfg.clone()).expect("StaticEngine fits");
        let mut s_clone = StaticEngine::<24_576, 3>::try_new(cfg).expect("StaticEngine clone fits");
        s_eng.start_episode();
        s_clone.start_episode();

        let mut x = [0.0_f32; 6];
        for step in 0..180usize {
            let cls = step % 3;
            for (j, xj) in x.iter_mut().enumerate() {
                *xj = if j % 3 == cls { 1.0 } else { -0.3 } + 0.05 * ((step as f32) * 0.17 + j as f32).cos();
            }
            let _ = s_eng.step_supervised_class(&x, cls, true, true, true);
        }

        let ckpt_len = s_eng.checkpoint_byte_len();
        let mut ckpt_buf = vec![0u8; ckpt_len];
        let written = s_eng.write_checkpoint_into(&mut ckpt_buf).expect("write MCC6");
        assert_eq!(written, ckpt_len);

        // Corrupted checksum/magic must fail BEFORE mutating destination engine
        let digest_before = s_clone.state_digest_fnv1a();
        let mut bad_chk = ckpt_buf.clone();
        bad_chk[10] ^= 0x5A;
        assert_eq!(
            s_clone.load_checkpoint_in_place(&bad_chk),
            Err(SerdeError::ChecksumMismatch)
        );
        assert_eq!(s_clone.state_digest_fnv1a(), digest_before, "mutated on bad checksum!");

        let mut bad_magic = ckpt_buf.clone();
        bad_magic[0] ^= 0x01;
        // Magic mismatch is reported as ChecksumMismatch (trailing FNV-1a checked first) or BadMagic
        assert!(s_clone.load_checkpoint_in_place(&bad_magic).is_err());
        assert_eq!(s_clone.state_digest_fnv1a(), digest_before, "mutated on corrupt header!");

        s_clone.load_checkpoint_in_place(&ckpt_buf).expect("load MCC6 into StaticEngine");
        assert_eq!(s_eng.state_digest_fnv1a(), s_clone.state_digest_fnv1a());

        // Bit-identical continuation after restore
        for step in 0..40usize {
            let cls = (step + 1) % 3;
            for (j, xj) in x.iter_mut().enumerate() {
                *xj = if j % 3 == cls { 0.9 } else { -0.4 };
            }
            let a = s_eng.step_supervised_class(&x, cls, true, true, true);
            let b = s_clone.step_supervised_class(&x, cls, true, true, true);
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        assert_eq!(s_eng.state_digest_fnv1a(), s_clone.state_digest_fnv1a());

        // MCB6 Q14 ~2x smaller than F32 + faithful cross-bank import on DynamicEngine
        let d_eng = DynamicEngine::from_checkpoint_bytes(&ckpt_buf).expect("load DynamicEngine from MCC6");
        let f32_len = d_eng.bank_capsule_byte_len(0, BankQuant::F32);
        let q14_len = d_eng.bank_capsule_byte_len(0, BankQuant::Q14);
        assert!(q14_len * 18 < f32_len * 10, "expected Q14 <= ~55% of F32: {q14_len} vs {f32_len}");
        let cap_f32 = d_eng.export_bank_bytes(0, BankQuant::F32).expect("export F32");
        let cap_q14 = d_eng.export_bank_bytes(0, BankQuant::Q14).expect("export Q14");

        let mut d_recv_f32 = DynamicEngine::from_checkpoint_bytes(&ckpt_buf).expect("recv F32");
        let mut d_recv_q14 = DynamicEngine::from_checkpoint_bytes(&ckpt_buf).expect("recv Q14");
        // Import Bank 0 capsule into Bank 1 and switch active bank cleanly via test switch or direct Bank 0 overwrite after reset
        d_recv_f32.import_bank_from_slice(0, &cap_f32).expect("import F32");
        d_recv_q14.import_bank_from_slice(0, &cap_q14).expect("import Q14");
        let probe = [1.0_f32, -0.3, -0.3, 1.0, -0.3, -0.3];
        d_recv_f32.step_supervised_class(&probe, 0, false, false, false);
        d_recv_q14.step_supervised_class(&probe, 0, false, false, false);
        let mut max_p_diff = 0.0_f32;
        for (pa, pb) in d_recv_f32.probs().iter().zip(d_recv_q14.probs().iter()) {
            max_p_diff = max_p_diff.max((pa - pb).abs());
        }
        assert!(max_p_diff < 1e-2, "Q1.14 transfer prob drift too large: {max_p_diff}");
    }
}
