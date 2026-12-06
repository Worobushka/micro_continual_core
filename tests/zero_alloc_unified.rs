// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Strict zero-heap-allocation audit (`GlobalAlloc`) for `MicroContinualCore v0.6.0`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use micro_continual_core::{
    AsymmetricScoreLoss, DynamicEngine, DynamicRolloutState, EngineConfig, FractionalOdConfig,
    FractionalOdCore, HeadKind, HuberLoss, MseLoss, RationalMultiLabelLoss, StaticEngine,
    StepFeedback,
};

struct CountingAlloc;

static TEST_LOCK: Mutex<()> = Mutex::new(());
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static TRACKING_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline(always)]
fn set_tracking(on: bool) {
    TRACKING_THIS_THREAD.with(|c| c.set(on));
}

struct TrackGuard;

impl TrackGuard {
    #[inline]
    fn enable() -> Self {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        set_tracking(true);
        Self
    }
}

impl Drop for TrackGuard {
    fn drop(&mut self) {
        set_tracking(false);
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_THIS_THREAD.try_with(|c| c.get()).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_THIS_THREAD.try_with(|c| c.get()).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn test_modular_cayley_engine_zero_heap_allocations_on_hot_paths() {
    let _guard = TEST_LOCK.lock().unwrap();

    // 1. DynamicEngine presets: One-Config, high-dim CountSketch (128->16, 120 classes), MultiReg K=8, ProtoMetric
    let mut cls = DynamicEngine::new(EngineConfig::one_config(4, 6, 42));
    let mut opt_cfg = EngineConfig::one_config(4, 6, 46);
    opt_cfg.backbone.enable_bank_rotor_adapter = true;
    opt_cfg.backbone.enable_finsler_diode = true;
    opt_cfg.backbone.enable_fractional_od_band = true;
    opt_cfg.backbone.n_frac_od_slots = 4;
    opt_cfg.head.enable_shared_actor_rms = true;
    let mut cls_opt = DynamicEngine::new(opt_cfg);
    cls_opt.set_active_bank(1);

    let mut reg8 = DynamicEngine::new(EngineConfig::multi_reg(8, 6, 43));
    let mut rl = DynamicEngine::new(EngineConfig::one_config(4, 4, 44));

    let sk_cfg = EngineConfig::high_dim_sketch(120, 128, 16, 45);
    let mut sk128 = DynamicEngine::new(sk_cfg);

    let mut proto_cfg = EngineConfig::one_config(8, 6, 47);
    proto_cfg.head.kind = HeadKind::ProtoMetric;
    proto_cfg.head.enable_rl_traces = false;
    let mut proto = DynamicEngine::new(proto_cfg);

    let mut ro_cls = DynamicRolloutState::new(cls.cfg);
    let mut ro_sk = DynamicRolloutState::new(sk128.cfg);

    let x6 = [0.4_f32, -0.3, 0.8, -0.1, 0.2, 0.5];
    let x4 = [0.2_f32, -0.7, 0.1, 0.9];
    let x128 = [0.15_f32; 128];
    let y8 = [0.2_f32, -0.3, 0.5, 0.1, -0.4, 0.6, 0.0, 0.3];
    let mut pred8 = [0.0_f32; 8];
    let mask4 = [true, false, true, true];
    let seq6: [&[f32]; 4] = [&x6, &x6, &x6, &x6];
    let seq128: [&[f32]; 2] = [&x128, &x128];
    let eval_par6: [(&[&[f32]], usize); 2] = [(&seq6, 0), (&seq6, 1)];
    let d_feat_buf = vec![0.01_f32; cls.cfg.feat_dim()];

    let mse = MseLoss::default();
    let huber = HuberLoss::default();
    let sscore = AsymmetricScoreLoss::default();
    let multilabel = RationalMultiLabelLoss::default();

    // Warmup
    cls.start_episode();
    cls_opt.start_episode();
    reg8.start_episode();
    rl.start_episode();
    sk128.start_episode();
    proto.start_episode();

    let _ = cls.step_supervised_class(&x6, 1, true, true, false);
    let _ = cls_opt.step_supervised_class(&x6, 1, true, true, false);
    let _ = reg8.step_custom_loss(&x6, &y8, true, &mse, true, false, &mut pred8);
    let _ = rl.decide_rl_masked(&x4, Some(&mask4), true, false, false);
    rl.observe_rl_reward(0.25, &[], false, true);
    let _ = sk128.step_supervised_class(&x128, 77, true, true, false);
    let _ = proto.step_supervised_class(&x6, 3, true, true, false);
    cls.begin_rollout(&mut ro_cls);
    let _ = cls.step_rollout(&mut ro_cls, &x6);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);

    // Verify StaticEngine has 0 heap allocations EVEN IN ITS CONSTRUCTOR!
    let mut static_eng = StaticEngine::<12000, 4>::try_new(EngineConfig::one_config(4, 4, 99))
        .expect("StaticEngine fits");
    static_eng.start_episode();

    for step in 0..400usize {
        if step % 50 == 0 {
            cls.start_episode();
            cls_opt.start_episode();
            reg8.start_episode();
            rl.start_episode();
            sk128.start_episode();
            proto.start_episode();
            static_eng.start_episode();
        }
        let _ = cls.step_supervised_class_masked(&x6, step % 4, true, Some(&mask4), true, true);
        let _ = cls_opt.step_supervised_class(&x6, step % 4, true, true, true);
        let _ = static_eng.step_supervised_class(&x4, step % 4, true, true, true);
        match step % 4 {
            0 => { let _ = reg8.step_custom_loss(&x6, &y8, true, &mse, true, true, &mut pred8); }
            1 => { let _ = reg8.step_custom_loss(&x6, &y8, true, &huber, true, true, &mut pred8); }
            2 => { let _ = reg8.step_custom_loss(&x6, &y8, true, &sscore, true, true, &mut pred8); }
            _ => { let _ = reg8.step_custom_loss(&x6, &y8, true, &multilabel, true, true, &mut pred8); }
        }
        let _ = rl.decide_rl_masked(&x4, Some(&mask4), true, false, true);
        rl.observe_rl_reward(0.1, &[], (step % 50) == 49, true);
        let _ = sk128.step_supervised_class(&x128, step % 120, true, true, true);
        let _ = proto.step_supervised_class(&x6, step % 8, true, true, true);

        // Composable forward/backward & &self rollout & readonly prediction
        let _ = cls.step_forward(&x6, true, false);
        cls.step_backward(&d_feat_buf, StepFeedback::loss_sq(0.1));
        cls.begin_rollout(&mut ro_cls);
        let _ = cls.step_rollout(&mut ro_cls, &x6);
        let _ = cls.predict_class_readonly(&seq6).expect("within stack rollout cap");
        let _ = sk128.predict_class_with_rollout(&mut ro_sk, 0, &seq128, None);
        if (step % 50) == 49 {
            let _ = rl.end_episode_score(0.8, true);
            let _ = cls.parallel_probe_banks_class(&mut ro_cls, &eval_par6, 0.7);
        }
    }

    set_tracking(false);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "Expected 0 heap allocations in modular CayleyEngine + StaticEngine constructor/hot paths, got {count}"
    );
}

#[test]
fn test_fractional_od_zero_heap_allocations_on_hot_paths() {
    let _guard = TEST_LOCK.lock().unwrap();
    let mut cfg_g = FractionalOdConfig::bottom_up();
    cfg_g.enable_cycle_consistency = true;
    cfg_g.enable_proto_regen = true;
    cfg_g.enable_quat_retraction = false;
    let mut net_g = FractionalOdCore::new(2, 4, 24, 42, cfg_g);

    let mut cfg_q = FractionalOdConfig::bottom_up();
    cfg_q.enable_cycle_consistency = true;
    cfg_q.enable_proto_regen = true;
    cfg_q.enable_quat_retraction = true;
    cfg_q.enable_plasticity_revival = true;
    let mut net_q = FractionalOdCore::new(2, 4, 24, 43, cfg_q);

    let onehot: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let seq: [&[f32]; 6] = [
        &onehot[0], &onehot[1], &onehot[2], &onehot[3], &onehot[0], &onehot[2],
    ];
    let q14_g = net_g.export_proto_q14();
    let q14_q = net_q.export_proto_q14();

    // Warmup + arm quiet consolidation plateau on net_q so Local Plasticity Revival fires inside tracking!
    net_g.reset();
    net_q.reset();
    for c in 0..4usize {
        let _ = net_g.step_supervised(&onehot[c], true, c, 0.025, 0.025);
        let _ = net_q.step_supervised(&onehot[c], true, c, 0.025, 0.025);
    }
    net_q.quiet_eps.fill(200);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);

    for ep in 0..12usize {
        net_g.reset();
        net_q.reset();
        // Run ep_len = 50 > FRAC_EP_HIST (32) to exercise ring-buffer wrap & cycle-consistency under GlobalAlloc!
        for t in 0..50usize {
            let g = (ep + t) % 4;
            let y = (ep * 3 + t * 5) % 24;
            let _ = net_g.step_supervised(&onehot[g], true, y, 0.025, 0.025);
            let _ = net_q.step_supervised(&onehot[g], true, y, 0.025, 0.025);
        }
        net_g.end_episode();
        net_q.end_episode();
        let _ = net_g.predict_k_ahead_readonly(&seq);
        let _ = net_q.predict_k_ahead_readonly(&seq);
        let _ = net_g.predict_k_ahead_q14_readonly(&seq, &q14_g);
        let _ = net_q.predict_k_ahead_q14_readonly(&seq, &q14_q);
        let _ = net_g.effective_dim();
        let _ = net_q.spectral_rank_pr();
    }

    set_tracking(false);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert!(
        net_q.plasticity_revivals > 0,
        "Expected Local Plasticity Revival to actually trigger inside zero-alloc hot loop"
    );
    assert_eq!(
        count, 0,
        "Expected 0 heap allocations in FractionalOdCore (Givens + S^3 Quat + CycleConsistency + ProtoRegen + PlasticityRevival) hot paths, got {count}"
    );
}

#[test]
fn test_m21_thought_loop_and_bank_blending_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap();
    let mut cfg = EngineConfig::one_config(4, 6, 2199);
    cfg.backbone.enable_thought_loop = true;
    cfg.backbone.thought_loop_rank = 4;
    cfg.backbone.enable_bank_rotor_adapter = true;
    cfg.head.enable_bank_blending = true;

    let mut eng = DynamicEngine::new(cfg);
    let mut ro = DynamicRolloutState::new(cfg);
    let x6 = [0.4_f32, -0.3, 0.8, -0.1, 0.2, 0.5];
    let seq6: [&[f32]; 4] = [&x6, &x6, &x6, &x6];
    let mut y_out = [0.0_f32; 1];

    // Warmup & populate Bank 0 so Bank 1 actively blends from Bank 0 inside tracked hot loop!
    eng.set_active_bank(0);
    eng.start_episode();
    for t in 0..8usize {
        let _ = eng.step_supervised_class(&x6, t % 4, true, true, false);
        let _ = eng.step_supervised_reg(&x6, 0.4, true, true, false);
    }
    eng.set_active_bank(1);
    eng.start_episode();
    let _ = eng.step_supervised_class(&x6, 1, true, true, false);
    let _ = eng.decide_rl(&x6, true, false, false);
    eng.observe_rl_reward(0.2, &[], true, true);
    let _ = eng.predict_class_readonly(&seq6).expect("within stack rollout cap");

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);

    for step in 0..250usize {
        if step % 50 == 0 {
            eng.start_episode();
        }
        let _ = eng.step_supervised_class(&x6, step % 4, true, true, true);
        let _ = eng.step_supervised_reg(&x6, 0.3, true, true, true);
        let _ = eng.decide_rl(&x6, true, false, true);
        eng.observe_rl_reward(0.15, &[], (step % 50) == 49, true);
        eng.begin_rollout(&mut ro);
        let _ = eng.step_rollout(&mut ro, &x6);
        eng.readout_reg_from_features(1, ro.feat_gated(), &mut y_out);
        let _ = eng.readout_class_from_features(1, ro.feat_gated(), None);
        let _ = eng.predict_class_readonly(&seq6).expect("within stack rollout cap");
        let _ = eng.predict_class_with_rollout(&mut ro, 1, &seq6, None);
    }

    set_tracking(false);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "Expected 0 heap allocations with ThoughtLoop K=2 + Cross-Bank Blending ON, got {count}"
    );
}

#[test]
fn test_m3_frac_powers_and_powerlaw_tail_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap();
    let mut cfg = EngineConfig::one_config(4, 6, 3099);
    cfg.backbone.enable_frac_cayley_powers = true;
    cfg.backbone.n_frac_power_triads = 4;
    cfg.backbone.enable_powerlaw_tail = true;
    cfg.backbone.n_powerlaw_channels = 8;

    let mut eng = DynamicEngine::new(cfg);
    let mut ro = DynamicRolloutState::new(cfg);
    let x6 = [0.4_f32, -0.3, 0.8, -0.1, 0.2, 0.5];
    let seq6: [&[f32]; 4] = [&x6, &x6, &x6, &x6];

    // Warmup
    eng.start_episode();
    let _ = eng.step_supervised_class(&x6, 1, true, true, false);
    let _ = eng.step_supervised_reg(&x6, 0.4, true, true, false);
    let _ = eng.decide_rl(&x6, true, false, false);
    eng.observe_rl_reward(0.2, &[], true, true);
    let _ = eng.predict_class_readonly(&seq6).expect("within stack rollout cap");

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);

    for step in 0..250usize {
        if step % 50 == 0 {
            eng.start_episode();
        }
        let _ = eng.step_supervised_class(&x6, step % 4, true, true, true);
        let _ = eng.step_supervised_reg(&x6, 0.35, true, true, true);
        let _ = eng.decide_rl(&x6, true, false, true);
        eng.observe_rl_reward(0.15, &[], (step % 50) == 49, true);
        eng.begin_rollout(&mut ro);
        let _ = eng.step_rollout(&mut ro, &x6);
        let _ = eng.predict_class_readonly(&seq6).expect("within stack rollout cap");
        let _ = eng.powerlaw_mean_beta();
    }

    set_tracking(false);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "Expected 0 heap allocations with M3-A FracPowers + M3-B PowerLawTail ON, got {count}"
    );
}

#[test]
fn test_poc7a_m3_predict_class_readonly_high_dim_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap();
    // PoC 7a (M3): OneConfig(4, raw_in=128) requires 1148 rollout floats (> 1024);
    // tiered StaticArena dispatch must execute with strictly 0 heap allocations!
    let cfg = EngineConfig::one_config(4, 128, 7001);
    let req = micro_continual_core::modular::required_rollout_floats(&cfg);
    assert!(req > 1024, "Expected req > 1024 for raw_in=128, got {req}");
    let eng = DynamicEngine::new(cfg);
    let x128 = [0.25_f32; 128];
    let seq: [&[f32]; 4] = [&x128, &x128, &x128, &x128];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);
    for _ in 0..20usize {
        let pred = eng.predict_class_readonly(&seq).expect("req <= 32768 must succeed on stack");
        assert!(pred < 4);
    }
    set_tracking(false);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "M3 regression: predict_class_readonly(req={req}) performed {count} heap allocations!"
    );

    // M-2 fail-loud check: config exceeding 32768 rollout floats MUST return Err(req) with 0 heap allocations!
    let mut cfg_huge = EngineConfig::one_config(2, 17000, 7009);
    cfg_huge.input.use_count_sketch = false; // disable CountSketch so cond_dim=17000, eff_in=34000 -> req > 51000 > 32768
    cfg_huge.backbone.use_band0 = false;
    cfg_huge.backbone.n_b1_2d = 1;
    cfg_huge.backbone.n_b2_3d = 0;
    cfg_huge.backbone.n_nl_pairs = 0;
    cfg_huge.regime.max_banks = 1;
    let req_huge = micro_continual_core::modular::required_rollout_floats(&cfg_huge);
    assert!(req_huge > 32768, "Expected req_huge > 32768, got {req_huge}");
    let eng_huge = DynamicEngine::new(cfg_huge);
    let x_huge = vec![0.1_f32; 17000];
    let seq_huge: [&[f32]; 1] = [&x_huge];
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);
    let res_huge = eng_huge.predict_class_readonly(&seq_huge);
    set_tracking(false);
    assert_eq!(res_huge, Err(req_huge), "M-2 regression: expected fail-loud Err({req_huge}), got {res_huge:?}");
    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0, "M-2 regression: fail-loud Err allocated on heap!");

    // H-4 check: max_banks = 70 (> 64) hot path (train + Cross-Bank Blending + Par6) with 0 heap allocations!
    let mut cfg70 = EngineConfig::one_config(2, 4, 7010);
    cfg70.regime.max_banks = 70;
    cfg70.head.enable_bank_blending = true;
    let mut eng70 = DynamicEngine::new(cfg70);
    let mut ro70 = DynamicRolloutState::new(cfg70);
    let x4 = [0.3_f32, -0.4, 0.5, -0.2];
    let seq4: [&[f32]; 2] = [&x4, &x4];
    let eval70: [(&[&[f32]], usize); 2] = [(&seq4, 0), (&seq4, 1)];
    eng70.set_active_bank(66);
    eng70.start_episode();
    let _ = eng70.step_supervised_class(&x4, 1, true, true, false);
    eng70.set_active_bank(1);
    eng70.start_episode();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    set_tracking(true);
    for t in 0..20usize {
        let _ = eng70.step_supervised_class(&x4, t % 2, true, true, true);
        let _ = eng70.parallel_probe_banks_class(&mut ro70, &eval70, 0.7);
    }
    set_tracking(false);
    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "H-4 regression: max_banks=70 hot path allocated on heap!"
    );
}

#[test]
fn test_m4a_continuous_rl_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = EngineConfig::continuous_rl(2, 4, 4, 7011);
    let mut eng = DynamicEngine::new(cfg);
    eng.start_episode();
    let x = [0.25_f32, -0.5, 0.3, -0.1];
    let mut act = [0.0_f32; 2];

    let _track = TrackGuard::enable();
    for t in 0..40usize {
        let v = eng.decide_continuous_rl(&x, &mut act, true, false, true);
        assert!(v.is_finite());
        eng.observe_rl_reward(0.2, &x, (t % 10) == 9, true);
        if (t % 10) == 9 {
            let _ = eng.end_episode_score(0.75, true);
            eng.start_episode();
        }
    }
    drop(_track);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "M4-A regression: ContinuousActorCritic hot path performed {count} heap allocations!"
    );
}

#[test]
fn test_m4b_kerr_overlay_and_spatial_d4_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. SpatialD4 hot-path zero heap allocations
    let mut eng = DynamicEngine::new(EngineConfig::spatial_d4(4, 5, 7012));
    let mut grid = [0.0_f32; 25];
    for i in 0..25usize {
        grid[i] = ((i % 7) as f32) * 0.25 - 0.5;
    }
    eng.start_episode();
    {
        let _track = TrackGuard::enable();
        for t in 0..30usize {
            let _ = eng.step_supervised_class(&grid, t % 4, true, true, true);
        }
    }
    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "M4-B regression: SpatialD4 step allocated on heap!"
    );

    // 2. KerrEpisodicOverlay hot-path zero heap allocations
    let mut ov = micro_continual_core::modular::KerrEpisodicOverlay::new(12, 4, 7013);
    ov.start_episode();
    let _ = ov.decide_text("block storage driver xtag disk array blk stall", true, false, true);
    ov.observe_step_reward(0.0);
    let _ = ov.end_episode_with_solved(-1.0, false, true);

    {
        let _track = TrackGuard::enable();
        for _ in 0..5usize {
            ov.start_episode();
            for _step in 0..6usize {
                let (a, c) = ov.decide_text("gateway proxy filter m_901 webhook json parse drop", true, false, true);
                assert!(a < 12 && c.is_finite());
                ov.observe_step_reward(0.0);
            }
            let _ = ov.end_episode_with_solved(1.0, true, true);
        }
    }
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "M4-B regression: KerrEpisodicOverlay hot path performed {count} heap allocations!"
    );
}

#[test]
fn test_m31_m5_cortical_fixed_nostd_and_serde_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use micro_continual_core::fixed_point::{FixedCayleyCoreNoStd, Q39_24, FIXED_2D_SLOTS};
    use micro_continual_core::modular::config::required_floats;
    use micro_continual_core::modular::engine::StaticEngine;
    use micro_continual_core::modular::regime::FeedbackDomain;
    use micro_continual_core::serde_bin::BankQuant;
    use micro_continual_core::{FaultInjectable, SeuTarget};

    // 1. CorticalColumns (M3.1) hot-path + domain outcome 0 heap allocations
    let cfg_c = EngineConfig::cortical_columns(3, 6, 4, 7014);
    let mut eng_c = DynamicEngine::new(cfg_c);
    eng_c.start_episode();
    let x6 = [0.4_f32, -0.3, 0.2, -0.1, 0.5, -0.4];
    let y1 = [0.25_f32];
    let mut pred1 = [0.0_f32; 1];

    {
        let _track = TrackGuard::enable();
        for t in 0..24usize {
            let _ = eng_c.step_supervised_class(&x6, t % 3, true, true, true);
            let _ = eng_c.step_supervised_multi_reg(&x6, &y1, true, true, true, &mut pred1);
            let _ = eng_c.decide_rl(&x6, true, false, true);
            eng_c.observe_rl_reward(0.1, &x6, (t % 8) == 7, true);
            if (t % 8) == 7 {
                let _ = eng_c.end_episode_score_domain_outcome(0.8, FeedbackDomain::Reinforcement, true);
                eng_c.start_episode();
            }
        }
    }
    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "M3.1 regression: CorticalColumns hot path performed heap allocations!"
    );

    // 2. FixedCayleyCoreNoStd steps + SEU scrub (Box allocation happens before tracking)
    let mut fc_box = Box::new(FixedCayleyCoreNoStd::<4, FIXED_2D_SLOTS, 3>::new(7015));
    let x4q = [
        Q39_24::from_f32_boundary(0.5),
        Q39_24::from_f32_boundary(-0.25),
        Q39_24::from_f32_boundary(0.75),
        Q39_24::from_f32_boundary(-0.5),
    ];
    let yq = Q39_24::from_f32_boundary(0.25);

    {
        let _track = TrackGuard::enable();
        for t in 0..50usize {
            let _ = fc_box.step_supervised_class_q(&x4q, t % 3, true);
            let _ = fc_box.step_supervised_reg_q(&x4q, yq, true);
            if t == 25 {
                fc_box.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 1 });
                let scrubbed = fc_box.scrub_all_seu();
                assert!(scrubbed > 0);
            }
        }
    }
    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "M5 regression: FixedCayleyCoreNoStd performed heap allocations!"
    );

    // 3. StaticEngine slice MCC6 & MCB6 serialization 0 heap allocations
    let cfg_s = EngineConfig::cortical_columns(3, 6, 3, 7016);
    assert!(required_floats(&cfg_s) <= 24_576);
    let mut s_eng = StaticEngine::<24_576, 3>::try_new(cfg_s).expect("fits");
    let mut s_dst = StaticEngine::<24_576, 3>::try_new(cfg_s).expect("fits");
    s_eng.start_episode();
    let _ = s_eng.step_supervised_class(&x6, 1, true, true, true);
    let ckpt_len = s_eng.checkpoint_byte_len();
    let cap_f32_len = s_eng.bank_capsule_byte_len(0, BankQuant::F32);
    let cap_q14_len = s_eng.bank_capsule_byte_len(0, BankQuant::Q14);
    let mut ckpt_buf = vec![0u8; ckpt_len];
    let mut cap_f32_buf = vec![0u8; cap_f32_len];
    let mut cap_q14_buf = vec![0u8; cap_q14_len];

    {
        let _track = TrackGuard::enable();
        let w_ckpt = s_eng.write_checkpoint_into(&mut ckpt_buf).expect("MCC6 write");
        assert_eq!(w_ckpt, ckpt_len);
        s_dst.load_checkpoint_in_place(&ckpt_buf).expect("MCC6 load");
        let w_f32 = s_eng.export_bank_into(0, BankQuant::F32, &mut cap_f32_buf).expect("F32 write");
        assert_eq!(w_f32, cap_f32_len);
        let w_q14 = s_eng.export_bank_into(0, BankQuant::Q14, &mut cap_q14_buf).expect("Q14 write");
        assert_eq!(w_q14, cap_q14_len);
        s_dst.import_bank_from_slice(0, &cap_q14_buf).expect("Q14 load");
    }
    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "M5 regression: MCC6/MCB6 slice serde performed heap allocations!"
    );
}
