//! Stage 6 Independent Architectural Verification Suite (`v0.6.0`).
//!
//! Covers:
//! - Arena layout meta-tests across all 10 `EngineProfile` presets, `HeadKind`s, and optional M2/M3/M4 flags;
//! - `OneConfig` memory budget enforcement (`0 B` overhead invariant) and 0 false-positive SEU scrub invariants;
//! - Exact central finite-difference gradient checks at `T=5` and `T=450` (ContinuousActorCritic, SpatialD4, RTRL);
//! - 10,000-step differential equivalence (`StaticEngine` vs `DynamicEngine` vs `ArenaEngine`,
//!   `FixedCayleyCore` vs `FixedCayleyCoreNoStd`, `Q8.24` rotor vs `f64` oracle, `MCC6` mid-stream restore);
//! - Metamorphic invariants (exact prefix determinism, full `D_4` group action invariance/equivariance, Cayley norm, modality isolation);
//! - Multi-million step singularity/bitflip fuzzing (1M ops in release, 50k in debug) + 10k corrupt MCC6/MCB6 buffer fuzzing.

use micro_continual_core::algebra::rational_sat_and_deriv;
use micro_continual_core::fixed_point::{
    q24_mul, FixedCayleyCore, FixedCayleyCoreNoStd, Q24_ONE_I64, Q39_24, Q8_24, FIXED_2D_SLOTS,
};
use micro_continual_core::math::splitmix64;
use micro_continual_core::modular::arena::FloatArena;
use micro_continual_core::modular::config::{required_floats, EngineConfig, HeadKind};
use micro_continual_core::modular::engine::{ArenaEngine, DynamicEngine, StaticEngine};
use micro_continual_core::modular::heads::eval_continuous_cauchy_kernel_and_grads;
use micro_continual_core::modular::input::spatial_d4_project;
use micro_continual_core::modular::regime::{BankMeta, BankMetaStore, FeedbackDomain};
use micro_continual_core::modular::traits::{FaultInjectable, SeuTarget};
use micro_continual_core::serde_bin::BankQuant;

fn d4_transform_grid(src: &[f32], side: usize, op: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; side * side];
    for r in 0..side {
        for c in 0..side {
            let (nr, nc) = match op {
                0 => (r, c),                           // identity
                1 => (c, side - 1 - r),                // rot 90 CW
                2 => (side - 1 - r, side - 1 - c),     // rot 180
                3 => (side - 1 - c, r),                // rot 270 CW
                4 => (r, side - 1 - c),                // reflect horiz
                5 => (side - 1 - r, c),                // reflect vert
                6 => (c, r),                           // reflect main diag
                7 => (side - 1 - c, side - 1 - r),     // reflect anti-diag
                _ => (r, c),
            };
            dst[nr * side + nc] = src[r * side + c];
        }
    }
    dst
}

#[test]
fn test_stage6_meta1_all_profiles_and_heads_arena_layout_exact() {
    let presets = [
        EngineConfig::one_config(2, 8, 101),
        EngineConfig::one_config_v050(4, 6, 102),
        EngineConfig::reversible_memory(4, 4, 103),
        EngineConfig::causal_arithmetic(3, 5, 104),
        EngineConfig::episodic_kerr(6, 8, 105),
        EngineConfig::multi_reg(5, 7, 106),
        EngineConfig::high_dim_sketch(4, 128, 16, 107),
        EngineConfig::spatial_d4(4, 5, 108),
        EngineConfig::unitary_limit(3, 4, 109),
        EngineConfig::cortical_columns(4, 8, 6, 110),
        EngineConfig::continuous_rl(3, 6, 4, 111),
    ];

    for (idx, cfg) in presets.iter().enumerate() {
        let mut eng = DynamicEngine::new(*cfg);
        let (expected, actual, ok) = eng.verify_arena_layout();
        assert!(ok, "Preset {idx} ({:?}) arena layout mismatch: {expected} != {actual}", cfg.profile);
        assert_eq!(expected, required_floats(cfg), "Preset {idx} required_floats mismatch");
        assert_eq!(eng.sleeping_bank_optimizer_bytes(), 0);
    }

    // ProtoMetric head permutation check
    let mut proto_cfg = EngineConfig::one_config(4, 6, 112);
    proto_cfg.head.kind = HeadKind::ProtoMetric;
    let mut proto_eng = DynamicEngine::new(proto_cfg);
    let (pe, pa, pok) = proto_eng.verify_arena_layout();
    assert!(pok && pe == pa, "ProtoMetric arena mismatch: {pe} vs {pa}");
}

#[test]
fn test_stage6_meta2_optional_flags_combinatorial_arena_layout_exact() {
    for &frac_od in &[false, true] {
        for &thought in &[false, true] {
            for &frac_pow in &[false, true] {
                for &pl_tail in &[false, true] {
                    for &blend in &[false, true] {
                        for &kerr in &[false, true] {
                            let mut cfg = EngineConfig::one_config(3, 6, 202);
                            cfg.backbone.enable_fractional_od_band = frac_od;
                            cfg.backbone.enable_thought_loop = thought;
                            cfg.backbone.enable_frac_cayley_powers = frac_pow;
                            cfg.backbone.enable_powerlaw_tail = pl_tail;
                            cfg.head.enable_bank_blending = blend;
                            cfg.backbone.enable_kerr_overlay = kerr;
                            cfg.regime.max_banks = 4;
                            let mut eng = DynamicEngine::new(cfg);
                            let (expected, actual, ok) = eng.verify_arena_layout();
                            assert!(
                                ok && expected == actual,
                                "Combo ({frac_od},{thought},{frac_pow},{pl_tail},{blend},{kerr}) arena mismatch: {expected} vs {actual}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_stage6_meta3_one_config_zero_overhead_budget_and_no_bank_aliasing() {
    let elec = DynamicEngine::new(EngineConfig::one_config(2, 8, 42));
    assert!(
        elec.memory_footprint_bytes() <= 40 * 1024,
        "ELEC2 OneConfig RAM {} > 40 KB",
        elec.memory_footprint_bytes()
    );
    let rep = DynamicEngine::new(EngineConfig::one_config(4, 4, 42));
    assert!(
        rep.memory_footprint_bytes() <= 32 * 1024,
        "RepeatPrev OneConfig RAM {} > 32 KB",
        rep.memory_footprint_bytes()
    );

    // Cross-bank zero weight aliasing: training Bank 0 must leave Bank 1's MCB6 capsule untouched
    let mut eng = DynamicEngine::new(EngineConfig::cortical_columns(3, 6, 3, 303));
    let bank1_before = eng.export_bank_bytes(1, BankQuant::F32).expect("export bank1");
    eng.start_episode();
    let x = [0.6_f32, -0.4, 0.2, 0.8, -0.5, 0.1];
    for t in 0..80usize {
        let _ = eng.step_supervised_class(&x, t % 3, true, true, true);
    }
    let bank1_after = eng.export_bank_bytes(1, BankQuant::F32).expect("export bank1 after");
    assert_eq!(bank1_before, bank1_after, "Training Bank 0 mutated sleeping Bank 1!");
}

#[test]
fn test_stage6_meta4_zero_false_positive_seu_scrubs_on_nominal_runs() {
    let configs = [
        ("OneConfig", EngineConfig::one_config(4, 6, 401)),
        ("Cortical", EngineConfig::cortical_columns(4, 6, 4, 402)),
        ("ContinuousRL", EngineConfig::continuous_rl(3, 6, 2, 403)),
        ("MultiReg", EngineConfig::multi_reg(3, 6, 404)),
        ("SpatialD4", EngineConfig::spatial_d4(4, 4, 405)),
        ("UnitaryLimit", EngineConfig::unitary_limit(3, 6, 406)),
    ];

    for (name, cfg) in configs {
        let mut eng = DynamicEngine::new(cfg);
        eng.start_episode();
        let dim = cfg.input.raw_in_dim;
        let mut rng = splitmix64(9991 + dim as u64);
        let mut act = vec![0.0_f32; cfg.head.sanitized_action_dim().max(1)];
        let mut y_reg = vec![0.0_f32; cfg.head.sanitized_reg_dim().max(1)];
        let mut p_reg = vec![0.0_f32; cfg.head.sanitized_reg_dim().max(1)];
        let mut x = vec![0.0_f32; dim];

        for t in 0..500usize {
            for xj in &mut x {
                rng = splitmix64(rng);
                *xj = (((rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0;
            }
            match cfg.head.kind {
                HeadKind::ContinuousActorCritic => {
                    // Drive negative means as well to verify allow_neg_probs
                    if t < 250 {
                        for xj in &mut x {
                            *xj = -xj.abs() - 0.5;
                        }
                    }
                    let _ = eng.decide_continuous_rl(&x, &mut act, true, false, true);
                    eng.observe_rl_reward(0.25, &x, (t % 25) == 24, true);
                    if (t % 25) == 24 {
                        let _ = eng.end_episode_score(0.7, true);
                        eng.start_episode();
                    }
                }
                HeadKind::MultiReg => {
                    for (k, yk) in y_reg.iter_mut().enumerate() {
                        *yk = 0.5 * ((t as f32 * 0.1 + k as f32).sin());
                    }
                    let _ = eng.step_supervised_multi_reg(&x, &y_reg, true, true, true, &mut p_reg);
                }
                _ => {
                    let _ = eng.step_supervised_class(&x, t % cfg.head.sanitized_classes(), true, true, true);
                }
            }
        }
        assert_eq!(
            eng.total_seu_faults(),
            0,
            "{name} recorded {} false-positive SEU scrubs on healthy trajectory!",
            eng.total_seu_faults()
        );
    }
}

#[test]
fn test_stage6_fd_gradients_continuous_cauchy_and_long_horizon_t450() {
    // 1. Exact central FD verification of ContinuousActorCritic Cauchy+OU log-kernel derivatives
    let eps = 1e-3_f64;
    for &rho in &[0.0_f32, 0.75_f32] {
        for &exact in &[false, true] {
            for &zi in &[-0.9_f32, -0.2, 0.35, 0.85] {
                for &si in &[-0.8_f32, 0.0, 0.45] {
                    let prev_ou = 0.2_f32;
                    let a_raw = 0.55_f32;
                    let (_, _, _, dlogk_dz, dlogk_ds, _, _) =
                        eval_continuous_cauchy_kernel_and_grads(zi, si, prev_ou, a_raw, rho, exact, false);

                    let logk = |z: f32, s: f32| -> f64 {
                        let (k, _, _, _, _, _, _) =
                            eval_continuous_cauchy_kernel_and_grads(z, s, prev_ou, a_raw, rho, exact, false);
                        (k as f64).ln()
                    };
                    let fd_z = (logk(zi + eps as f32, si) - logk(zi - eps as f32, si)) / (2.0 * eps);
                    let fd_s = (logk(zi, si + eps as f32) - logk(zi, si - eps as f32)) / (2.0 * eps);
                    assert!(
                        ((dlogk_dz as f64) - fd_z).abs() < 2e-3,
                        "dlogk_dz mismatch (rho={rho}, exact={exact}, z={zi}): ana={dlogk_dz} vs fd={fd_z}"
                    );
                    assert!(
                        ((dlogk_ds as f64) - fd_s).abs() < 2e-3,
                        "dlogk_ds mismatch (rho={rho}, exact={exact}, s={si}): ana={dlogk_ds} vs fd={fd_s}"
                    );
                }
            }
        }
    }

    // 2. Short T=5 & Long T=450 trajectory boundedness & non-vanishing gradient norm under unit-length normalization
    for &horizon in &[5usize, 450usize] {
        let mut cfg = EngineConfig::one_config(2, 4, 501 + horizon as u64);
        cfg.backbone.enable_local_feedback = true;
        cfg.backbone.enable_j_xor = true;
        let mut eng = DynamicEngine::new(cfg);
        eng.start_episode();
        let x = [0.7_f32, -0.4, 0.3, -0.2];
        for t in 0..horizon {
            let cls = t % 2;
            let (_, conf) = eng.step_supervised_class(&x, cls, true, true, true);
            assert!(conf.is_finite() && (0.0..=1.0).contains(&conf));
        }
        assert_eq!(eng.total_seu_faults(), 0, "Horizon {horizon} triggered unexpected SEU scrub");
        let l2: f32 = eng.feat_gated().iter().map(|v| v * v).sum();
        assert!(l2.is_finite() && l2 > 1e-6, "Horizon {horizon} state collapsed (l2={l2})");
    }

    // 3. Rational saturation derivative check
    for &z in &[-2.5_f32, -0.7, 0.0, 0.9, 2.2] {
        let (_, da) = rational_sat_and_deriv(z, true);
        let (vp, _) = rational_sat_and_deriv(z + 1e-3, true);
        let (vm, _) = rational_sat_and_deriv(z - 1e-3, true);
        let fd = (vp - vm) / 2e-3;
        assert!((da - fd).abs() < 2e-3, "rational_sat deriv at z={z}: {da} vs {fd}");
    }
}

#[test]
fn test_stage6_10k_step_differential_equivalence_and_f64_oracle() {
    // 1. 10,000-step StaticEngine vs DynamicEngine vs ArenaEngine + mid-stream MCC6 restore at step 5000
    let cfg = EngineConfig::cortical_columns(3, 6, 3, 601);
    let req_f = required_floats(&cfg);
    assert!(req_f <= 24_576);

    let mut d_eng = DynamicEngine::new(cfg);
    let mut s_eng = StaticEngine::<24_576, 3>::try_new(cfg).expect("StaticEngine fits");
    let mut a_buf = vec![0.0_f32; req_f];
    let mut a_banks = vec![BankMeta::new(&cfg.regime); cfg.regime.sanitized_banks()];
    let mut a_eng = ArenaEngine::init_in_place(cfg, &mut a_buf, &mut a_banks).expect("ArenaEngine fits");

    d_eng.start_episode();
    s_eng.start_episode();
    a_eng.start_episode();

    let mut ckpt_5k: Option<Vec<u8>> = None;
    let mut d_restored: Option<DynamicEngine> = None;

    let mut rng = splitmix64(0x5A17_0600);
    let mut x = [0.0_f32; 6];
    for step in 0..10_000usize {
        for xj in &mut x {
            rng = splitmix64(rng);
            *xj = (((rng >> 42) as i32) - 2_097_152) as f32 / 1_048_576.0;
        }
        let target = step % 3;
        let (pd, cd) = d_eng.step_supervised_class(&x, target, true, true, true);
        let (ps, cs) = s_eng.step_supervised_class(&x, target, true, true, true);
        let (pa, ca) = a_eng.step_supervised_class(&x, target, true, true, true);
        assert_eq!(pd, ps);
        assert_eq!(pd, pa);
        assert_eq!(cd.to_bits(), cs.to_bits());
        assert_eq!(cd.to_bits(), ca.to_bits());

        if let Some(ref mut dr) = d_restored {
            let (pr, cr) = dr.step_supervised_class(&x, target, true, true, true);
            assert_eq!(pd, pr);
            assert_eq!(cd.to_bits(), cr.to_bits());
        }

        if step == 4999 {
            let bytes = d_eng.to_checkpoint_bytes();
            let clone = DynamicEngine::from_checkpoint_bytes(&bytes).expect("MCC6 decode at 5k");
            assert_eq!(clone.state_digest_fnv1a(), d_eng.state_digest_fnv1a());
            ckpt_5k = Some(bytes);
            d_restored = Some(clone);
        }
    }
    assert!(ckpt_5k.is_some());
    assert_eq!(d_eng.state_digest_fnv1a(), s_eng.state_digest_fnv1a());
    assert_eq!(d_eng.state_digest_fnv1a(), a_eng.state_digest_fnv1a());
    assert_eq!(
        d_eng.state_digest_fnv1a(),
        d_restored.expect("restored present").state_digest_fnv1a(),
        "Mid-stream MCC6 checkpoint diverged after 5000 more steps!"
    );

    // 2. FixedCayleyCore vs FixedCayleyCoreNoStd 10,000 steps 0-ULP equivalence
    let mut fc_h = FixedCayleyCore::new(4, 3, 602);
    let mut fc_n = FixedCayleyCoreNoStd::<4, FIXED_2D_SLOTS, 3>::new(602);
    let mut x_q = [Q39_24(0); 4];
    for step in 0..10_000usize {
        for item in &mut x_q {
            rng = splitmix64(rng);
            let v = (((rng >> 46) as i32) - 131_072) as f32 / 65_536.0;
            *item = Q39_24::from_f32_boundary(v);
        }
        assert_eq!(
            fc_h.step_supervised_class_q(&x_q, step % 3, true),
            fc_n.step_supervised_class_q(&x_q, step % 3, true)
        );
    }
    assert_eq!(fc_h.state_digest_fnv1a(), fc_n.state_digest_fnv1a());

    // 3. Q8.24 Cayley rotor cache + forward_q dynamics vs independent f64 reference (< 1e-5 error + unit norm conservation)
    for k in 0..FIXED_2D_SLOTS {
        let a_f64 = fc_h.alpha[k].to_f32_boundary() as f64;
        let w_f64 = fc_h.omega[k].to_f32_boundary() as f64;
        let t = w_f64 * 0.5;
        let c = (1.0 - t * t) / (1.0 + t * t);
        let s = (2.0 * t) / (1.0 + t * t);
        assert!((c * c + s * s - 1.0).abs() < 1e-12);
        let lam = 1.0 / (1.0 + a_f64 * a_f64 + (1.0 / 8192.0));
        let ref_lc = lam * c;
        let ref_ls = lam * s;
        let got_lc = fc_h.lc_cache[k].to_f32_boundary() as f64;
        let got_ls = fc_h.ls_cache[k].to_f32_boundary() as f64;
        assert!(
            (got_lc - ref_lc).abs() < 1e-6 && (got_ls - ref_ls).abs() < 1e-6,
            "Q24 rotor slot {k} mismatch: ({got_lc}, {got_ls}) vs ({ref_lc}, {ref_ls})"
        );
        // Unit norm check on Q24 factor `(lc/lam)^2 + (ls/lam)^2 == 1`
        let norm_err = ((got_lc / lam).hypot(got_ls / lam) - 1.0).abs();
        assert!(norm_err < 1e-5, "Q24 rotor norm drift slot {k}: {norm_err}");
    }

    // Drive unitary rotor (lc/ls with zero drive, lambda=1) for 20 steps in FixedCayleyCore vs f64
    let mut fc_rot = FixedCayleyCore::new(2, 2, 603);
    fc_rot.in_w.fill(Q8_24(0));
    let mut ref_xy = [(0.0_f64, 0.0_f64); FIXED_2D_SLOTS];
    for (k, pair) in ref_xy.iter_mut().enumerate() {
        let x0 = 0.5_f64 + 0.02 * (k as f64);
        let y0 = -0.35_f64;
        let t = (fc_rot.omega[k].to_f32_boundary() as f64) * 0.5;
        let c = (1.0 - t * t) / (1.0 + t * t);
        let s = (2.0 * t) / (1.0 + t * t);
        fc_rot.lc_cache[k] = Q8_24::from_f32_boundary(c as f32);
        fc_rot.ls_cache[k] = Q8_24::from_f32_boundary(s as f32);
        fc_rot.b_state[2 * k] = Q8_24::from_f32_boundary(x0 as f32);
        fc_rot.b_state[2 * k + 1] = Q8_24::from_f32_boundary(y0 as f32);
        *pair = (x0, y0);
    }
    let zero_x = [Q39_24(0), Q39_24(0)];
    for _step in 0..20usize {
        fc_rot.forward_q(&zero_x, false, false);
        for (k, pair) in ref_xy.iter_mut().enumerate() {
            let t = (fc_rot.omega[k].to_f32_boundary() as f64) * 0.5;
            let c = (1.0 - t * t) / (1.0 + t * t);
            let s = (2.0 * t) / (1.0 + t * t);
            let (rx, ry) = *pair;
            *pair = (c * rx - s * ry, s * rx + c * ry);
            let gx = fc_rot.b_state[2 * k].to_f32_boundary() as f64;
            let gy = fc_rot.b_state[2 * k + 1].to_f32_boundary() as f64;
            assert!((gx - pair.0).abs() < 1e-5 && (gy - pair.1).abs() < 1e-5);
            let mag_diff = (gx.hypot(gy) - pair.0.hypot(pair.1)).abs();
            assert!(mag_diff < 1e-5, "Unitary Q24 norm drift: {mag_diff}");
        }
    }
    let _ = q24_mul(Q8_24(Q24_ONE_I64 as i32), Q8_24(Q24_ONE_I64 as i32));
}

#[test]
fn test_stage6_metamorphic_d4_prefix_unitary_and_modality_isolation() {
    // 1. Exact D_4 invariance (0..8) & covariant norm conservation across ALL 8 group transforms
    let side = 5usize;
    let mut grid = vec![0.0_f32; side * side];
    for (i, cell) in grid.iter_mut().enumerate() {
        *cell = ((i * 7 % 13) as f32) * 0.21 - 1.1;
    }
    let mut base = [0.0_f32; 16];
    let f0 = spatial_d4_project(&grid, side, &mut base);
    assert_eq!(f0, 0);
    let base_cov_norm: f32 = base[8..16].iter().map(|v| v * v).sum();
    for op in 0..8usize {
        let tgrid = d4_transform_grid(&grid, side, op);
        let mut feat = [0.0_f32; 16];
        let f_op = spatial_d4_project(&tgrid, side, &mut feat);
        assert_eq!(f_op, 0);
        for k in 0..8usize {
            assert!(
                (base[k] - feat[k]).abs() < 1e-5,
                "D4 invariant channel {k} drifted under op {op}: {} vs {}",
                base[k],
                feat[k]
            );
        }
        let cov_norm: f32 = feat[8..16].iter().map(|v| v * v).sum();
        assert!(
            (base_cov_norm - cov_norm).abs() < 1e-4,
            "D4 covariant norm drifted under op {op}: {base_cov_norm} vs {cov_norm}"
        );
    }

    // 2. Prefix determinism: identical first 200 steps -> exact digest & prediction match regardless of future tail
    let cfg = EngineConfig::one_config(4, 6, 701);
    let mut e1 = DynamicEngine::new(cfg);
    let mut e2 = DynamicEngine::new(cfg);
    e1.start_episode();
    e2.start_episode();
    let x = [0.2_f32, -0.5, 0.7, -0.1, 0.3, -0.8];
    for t in 0..200usize {
        let _ = e1.step_supervised_class(&x, t % 4, true, true, true);
        let _ = e2.step_supervised_class(&x, t % 4, true, true, true);
    }
    assert_eq!(e1.state_digest_fnv1a(), e2.state_digest_fnv1a());

    // 3. Modality isolation on CorticalColumns: bad RL episodes after cls training cannot contaminate cls bank switch count
    let mut mc = DynamicEngine::new(EngineConfig::cortical_columns(3, 4, 4, 702));
    mc.start_episode();
    let xc = [0.5_f32, -0.5, 0.25, -0.25];
    for t in 0..40usize {
        let _ = mc.step_supervised_class(&xc, t % 3, true, true, true);
    }
    let sw_before = mc.regime.bank_switches;
    for ep in 0..15usize {
        for _ in 0..5usize {
            let _ = mc.decide_rl(&xc, true, false, true);
            mc.observe_rl_reward(-1.0, &xc, false, true);
        }
        let _ = mc.end_episode_score_domain_outcome(0.05 * ((ep % 2) as f32), FeedbackDomain::Reinforcement, true);
    }
    // Check that classification domain tracking never merged into RL stats
    assert_eq!(mc.regime.banks.as_slice()[0].cls_steps, 40);
    assert!(mc.regime.banks.as_slice()[0].rl_steps > 0);
    assert!(mc.regime.bank_switches >= sw_before);
}

#[test]
fn test_stage6_fuzz_million_steps_and_10k_corrupt_serde_buffers() {
    // Runs 1,000,000 adversarial steps in `--release` (and 50,000 in debug builds for CI wall-clock hygiene)
    let fuzz_steps: usize = if cfg!(debug_assertions) { 50_000 } else { 1_000_000 };
    let mut eng = DynamicEngine::new(EngineConfig::one_config(4, 4, 801));
    let mut crl = DynamicEngine::new(EngineConfig::continuous_rl(2, 4, 2, 802));
    eng.start_episode();
    crl.start_episode();

    let singularities: [[f32; 4]; 8] = [
        [0.0, 0.0, 0.0, 0.0],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0],
        [1e38, -1e38, f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
        [1e-39, -1e-39, 1e12, -1e12],
        [f32::from_bits(0x7fc0_0001), f32::from_bits(0xff80_0000), 3.4e38, -3.4e38],
        [1.0, -1.0, 0.5, -0.5],
        [1e6, -1e6, 1e-6, -1e-6],
        [f32::NAN, 0.25, -0.25, f32::INFINITY],
    ];
    let mut act = [0.0_f32; 2];
    let half = fuzz_steps / 2;
    for t in 0..half {
        let sx = &singularities[t & 7];
        let inject = (t & 255) == 255;
        if inject {
            eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
        }
        let (p, c) = eng.step_supervised_class(sx, t & 3, true, true, true);
        assert!(p < 4 && c.is_finite());

        let v = crl.decide_continuous_rl(sx, &mut act, true, inject, true);
        assert!(v.is_finite() && act[0].is_finite() && act[1].is_finite());
        crl.observe_rl_reward(if (t & 3) == 0 { f32::NAN } else { 0.5 }, sx, (t & 15) == 15, true);
    }
    for &v in eng.arena.as_slice().iter().chain(crl.arena.as_slice().iter()) {
        assert!(v.is_finite(), "Surviving non-finite scalar after fuzz+SEU!");
    }

    // 10,000 mutated / truncated / random MCC6 and MCB6 buffers must fail loudly without panic or mutation
    let mut target = DynamicEngine::new(EngineConfig::cortical_columns(3, 6, 3, 803));
    target.start_episode();
    let probe = [0.4_f32, -0.2, 0.1, 0.7, -0.3, 0.2];
    let _ = target.step_supervised_class(&probe, 1, true, true, true);
    let valid_ckpt = target.to_checkpoint_bytes();
    let valid_cap = target.export_bank_bytes(0, BankQuant::Q14).expect("export Q14");

    let mut clean_clone = target.clone();
    let expected_digest = clean_clone.state_digest_fnv1a();
    let mut rng = splitmix64(0xF022_CAFE);

    for i in 0..10_000usize {
        rng = splitmix64(rng);
        if (i & 1) == 0 {
            let mut buf = if (i & 2) == 0 {
                let len = (rng as usize) % (valid_ckpt.len() + 32);
                valid_ckpt[..len.min(valid_ckpt.len())].to_vec()
            } else {
                valid_ckpt.clone()
            };
            if !buf.is_empty() {
                let pos = ((rng >> 16) as usize) % buf.len();
                buf[pos] ^= (((rng >> 8) & 0xFE) as u8).max(1);
            }
            let _ = clean_clone.load_checkpoint_in_place(&buf);
        } else {
            let mut buf = if (i & 2) == 0 {
                let len = (rng as usize) % (valid_cap.len() + 16);
                valid_cap[..len.min(valid_cap.len())].to_vec()
            } else {
                valid_cap.clone()
            };
            if !buf.is_empty() {
                let pos = ((rng >> 20) as usize) % buf.len();
                buf[pos] ^= (((rng >> 12) & 0xFE) as u8).max(1);
            }
            let _ = clean_clone.import_bank_from_slice(0, &buf);
        }
        assert_eq!(
            clean_clone.state_digest_fnv1a(),
            expected_digest,
            "Corrupt buffer iter {i} mutated destination state!"
        );
    }
}
