// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

use std::collections::BTreeSet;

use bmd_lab::agents::{
    deserialize_belief_q14, deserialize_frac_od_q14, serialize_frac_od_q14, AgentRole, BmdCrew,
    BlindExecutor, BlindReader, CrewCapsules, MuteNavigator, CHAN_B_PERMS,
};
use bmd_lab::grammar::{
    is_ood_holdout_type, sample_ood_attr_episode, sample_ood_len_episode, sample_train_episode,
    Lang, Tier,
};
use bmd_lab::world::{ArenaWorld, ObjectType, ProprioObs};
use bmd_lab::{
    run_full_episode, run_stage1_episode, EpisodeOpts, ExamPerturb, TrainConfig,
};
use micro_continual_core::modular::FaultInjectable;
use micro_continual_core::serde_bin::fnv1a64_bytes;
use micro_continual_core::{BankQuant, SerdeError};

#[test]
fn test_72_types_and_zero_ood_leak_in_train() {
    let mut ids = BTreeSet::new();
    let mut all_ood_ids = BTreeSet::new();
    for id in 0..72u8 {
        let t = ObjectType::from_id(id);
        assert_eq!(t.type_id(), id);
        ids.insert(t.type_id());
        if is_ood_holdout_type(t) {
            all_ood_ids.insert(id);
        }
    }
    assert_eq!(ids.len(), 72);
    assert_eq!(all_ood_ids.len(), 17, "expected exact 17 compositional holdout types");

    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    for ep in 0..10_000usize {
        let tier = Tier::ALL[ep % Tier::ALL.len()];
        let (w, spec) = sample_train_episode(tier, None, &mut rng);
        assert!(spec.target_seq.len() <= 2, "train chain len > 2 on {tier:?}");
        for &tt in &spec.target_types {
            assert!(!is_ood_holdout_type(tt), "OOD holdout leaked into train target: {tt:?}");
        }
        // ALL world objects (including distractors and avoid) must exclude OOD holdout types during training
        for obj in &w.objects {
            assert!(
                !is_ood_holdout_type(obj.kind),
                "OOD holdout leaked into train world objects on {tier:?}: {:?}",
                obj.kind
            );
        }
    }

    // sample_ood_attr_episode must cover all 17 holdout types and ONLY emit OOD targets
    let mut seen_ood = BTreeSet::new();
    for i in 0..500usize {
        let lang = Lang::ALL[i % Lang::ALL.len()];
        let (w, spec) = sample_ood_attr_episode(lang, &mut rng);
        let tgt = spec.target_types[0];
        assert!(is_ood_holdout_type(tgt), "non-OOD target in sample_ood_attr_episode");
        seen_ood.insert(tgt.type_id());
        assert_eq!(w.objects[spec.target_seq[0]].kind, tgt);
    }
    assert_eq!(seen_ood, all_ood_ids, "sample_ood_attr_episode missed some of the 17 OOD holdout types");

    // Verify OOD length L=3 and L=4 generators
    for &lang in &Lang::ALL {
        let (w3, s3) = sample_ood_len_episode(3, lang, &mut rng);
        assert_eq!(s3.target_seq.len(), 3);
        assert!(!s3.instruction.is_empty());
        assert_eq!(s3.target_seq.iter().copied().collect::<BTreeSet<_>>().len(), 3);
        assert!(s3.target_seq.iter().all(|&i| i < w3.objects.len()));

        let (w4, s4) = sample_ood_len_episode(4, lang, &mut rng);
        assert_eq!(s4.target_seq.len(), 4);
        assert!(!s4.instruction.is_empty());
        assert_eq!(s4.target_seq.iter().copied().collect::<BTreeSet<_>>().len(), 4);
        assert!(s4.target_seq.iter().all(|&i| i < w4.objects.len()));
    }
}

#[test]
fn test_strict_information_isolation_three_agents() {
    let mut rng = 0xCAFE_BABE_1122_3344_u64;
    let (mut w1, spec1) = sample_train_episode(Tier::Tier2, Some(Lang::Ru), &mut rng);
    let (mut w2, spec2) = sample_train_episode(Tier::Tier2, Some(Lang::Kz), &mut rng);

    // 1. BlindReader: invariant to map edits, sensitive to instruction text
    let mut r1 = BlindReader::new(42);
    let mut r2 = BlindReader::new(42);
    let mut ca1 = Vec::new();
    let mut ca2 = Vec::new();
    let mut ca_diff = Vec::new();
    r1.emit_channel_a(&spec1.instruction, false, false, &mut ca1);
    w1.swap_map_positions(&mut rng);
    r2.emit_channel_a(&spec1.instruction, false, false, &mut ca2);
    assert_eq!(ca1, ca2);
    r1.emit_channel_a(&spec2.instruction, false, false, &mut ca_diff);
    assert_ne!(ca1, ca_diff, "BlindReader failed sensitivity to distinct text");

    // 2. MuteNavigator: identical (map, chan_a) => identical output; mutated map => different Channel B / grounding
    let mut nav1 = MuteNavigator::new(77);
    let mut nav2 = MuteNavigator::new(77);
    let mut cb1 = [0u8; 3];
    let mut cb2 = [0u8; 3];
    let m1 = w2.map_obs(None);
    let dec1 = nav1.ground_target(&m1, &ca1, false, false);
    nav1.emit_channel_b(&m1, &dec1, false, false, &mut cb1);
    let m2 = w2.map_obs(None);
    let dec2 = nav2.ground_target(&m2, &ca1, false, false);
    nav2.emit_channel_b(&m2, &dec2, false, false, &mut cb2);
    assert_eq!(dec1.chosen_target, dec2.chosen_target);
    assert_eq!(cb1, cb2);

    // Counterfactual sensitivity of Navigator when map coordinates change
    w2.swap_map_positions(&mut rng);
    let mut cb_moved = [0u8; 3];
    let mut changed = false;
    for _ in 0..8 {
        let (wa, _sa) = sample_train_episode(Tier::Tier2, None, &mut rng);
        let (wb, _sb) = sample_train_episode(Tier::Tier2, None, &mut rng);
        let d_a = nav1.ground_target(&wa.map_obs(None), &ca1, false, false);
        nav1.emit_channel_b(&wa.map_obs(None), &d_a, false, false, &mut cb1);
        let d_b = nav2.ground_target(&wb.map_obs(None), &ca1, false, false);
        nav2.emit_channel_b(&wb.map_obs(None), &d_b, false, false, &mut cb_moved);
        if cb1 != cb_moved || d_a.chosen_target != d_b.chosen_target {
            changed = true;
            break;
        }
    }
    assert!(changed, "MuteNavigator ignored map changes");

    // 3. BlindExecutor: invariant to map/text, sensitive to Channel B order, zeroed on empty Channel B
    let mut ex1 = BlindExecutor::new(99);
    let mut ex2 = BlindExecutor::new(99);
    assert_eq!(ex1.decode_channel_b(&[], false, false), [0.0; 8]);
    let prop = ProprioObs { vec: [0.1, -0.2, 1.0, 0.0, 0.05, 0.0, -1.0, 0.15] };
    ex1.decode_channel_b(&[0, 1, 2], false, false);
    ex2.decode_channel_b(&[0, 1, 2], false, false);
    let a1 = ex1.step_motor(&prop, false, false);
    let a2 = ex2.step_motor(&prop, false, false);
    assert!((a1[0] - a2[0]).abs() < 1e-7 && (a1[1] - a2[1]).abs() < 1e-7);

    ex2.decode_channel_b(&[2, 1, 0], false, false);
    let a_rev = ex2.step_motor(&prop, false, false);
    assert!(
        (a1[0] - a_rev[0]).abs() > 1e-4 || (a1[1] - a_rev[1]).abs() > 1e-4,
        "BlindExecutor action invariant to reversed Channel B packet!"
    );
    let _ = ArenaWorld::new(w1.objects, w1.body);
}

#[test]
fn test_swapped_map_derangement() {
    let mut rng = 0x55AA_33CC_7788_1122_u64;
    for ep in 0..120usize {
        let tier = Tier::ALL[ep % Tier::ALL.len()];
        let (mut w, _spec) = sample_train_episode(tier, None, &mut rng);
        let mut before: Vec<(i32, i32)> = w
            .objects
            .iter()
            .map(|o| ((o.x * 1e5).round() as i32, (o.y * 1e5).round() as i32))
            .collect();
        let before_raw: Vec<(f32, f32)> = w.objects.iter().map(|o| (o.x, o.y)).collect();
        let before_types: Vec<u8> = w.objects.iter().map(|o| o.kind.type_id()).collect();

        w.swap_map_positions(&mut rng);

        let mut after: Vec<(i32, i32)> = w
            .objects
            .iter()
            .map(|o| ((o.x * 1e5).round() as i32, (o.y * 1e5).round() as i32))
            .collect();
        let after_raw: Vec<(f32, f32)> = w.objects.iter().map(|o| (o.x, o.y)).collect();
        let after_types: Vec<u8> = w.objects.iter().map(|o| o.kind.type_id()).collect();

        assert_eq!(before_types, after_types);
        for (i, (&b, &a)) in before_raw.iter().zip(after_raw.iter()).enumerate() {
            assert!(
                (b.0 - a.0).abs() > 1e-5 || (b.1 - a.1).abs() > 1e-5,
                "object {i} on {tier:?} remained fixed under Swapped Map!"
            );
        }
        before.sort();
        after.sort();
        assert_eq!(before, after, "Swapped Map modified coordinate multiset on {tier:?}");
    }
}

#[test]
fn test_channel_b_non_commutativity() {
    let mut states = [[0.0_f32; 8]; 6];
    for (idx, perm) in CHAN_B_PERMS.iter().enumerate() {
        let mut ex = BlindExecutor::new(12345);
        states[idx] = ex.decode_channel_b(perm, false, false);
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let l2: f32 = states[i]
                .iter()
                .zip(states[j].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            assert!(
                l2 > 1e-4,
                "FractionalOdCore collapsed distinct S_3 permutations {:?} and {:?}: diff_sq={l2}",
                CHAN_B_PERMS[i],
                CHAN_B_PERMS[j]
            );
        }
    }
}

#[test]
fn test_bit30_seu_zero_nan_all_agents() {
    let mut crew = BmdCrew::new(2026);
    let mut rng = 0x1111_2222_3333_4444_u64;
    let cfg = TrainConfig::default();

    // 1. Guarded CLEAN run must produce EXACTLY 0 false-positive SEU scrubs
    let (w_clean, spec_clean) = sample_train_episode(Tier::Tier2, Some(Lang::Ru), &mut rng);
    let mut w_clean_mut = w_clean.clone();
    let opts_clean = EpisodeOpts {
        macro_steps_per_subgoal: cfg.macro_steps_per_subgoal,
        ticks_per_macro: cfg.ticks_per_macro,
        train_sem: false,
        perturb: ExamPerturb::CleanGuarded,
        reward_shuffle: false,
    };
    let (_ok_c, nan_c) = run_full_episode(&mut crew, &mut w_clean_mut, &spec_clean, opts_clean, &mut rng);
    assert!(!nan_c);
    assert_eq!(
        crew.total_seu_faults(),
        0,
        "CleanGuarded run produced non-zero false positive SEU scrubs!"
    );

    // 2. Active LiveBit30Seu across all 3 agents via run_full_episode: 0 NaN and ALL 7 submodules > 0
    let (mut w_seu, spec_seu) = sample_train_episode(Tier::Tier4, Some(Lang::En), &mut rng);
    let opts_seu = EpisodeOpts {
        macro_steps_per_subgoal: cfg.macro_steps_per_subgoal,
        ticks_per_macro: cfg.ticks_per_macro,
        train_sem: false,
        perturb: ExamPerturb::LiveBit30Seu,
        reward_shuffle: false,
    };
    let (_ok_s, nan_s) = run_full_episode(&mut crew, &mut w_seu, &spec_seu, opts_seu, &mut rng);
    assert!(!nan_s, "LiveBit30Seu produced NaN/Inf!");
    assert!(crew.reader.eng.total_seu_faults() > 0, "Reader scrubbed 0 SEUs under LiveBit30Seu");
    assert!(crew.navigator.ventral_eng.total_seu_faults() > 0, "Ventral scrubbed 0 SEUs under LiveBit30Seu");
    assert!(crew.navigator.dorsal_eng.total_seu_faults() > 0, "Dorsal scrubbed 0 SEUs under LiveBit30Seu");
    assert!(crew.navigator.syntax_core.total_seu_faults() > 0, "SyntaxCore scrubbed 0 SEUs under LiveBit30Seu");
    assert!(crew.navigator.belief_seu_faults > 0, "CayleyBeliefState scrubbed 0 SEUs");
    assert!(crew.executor.seq_core.total_seu_faults() > 0, "Exec SeqCore scrubbed 0 SEUs under LiveBit30Seu");
    assert!(crew.executor.motor_eng.total_seu_faults() > 0, "Motor scrubbed 0 SEUs under LiveBit30Seu");

    // 2b. Guarded empty-text emit_channel_a must still scrub Reader SEUs
    let r_pre_empty = crew.reader.eng.total_seu_faults();
    crew.inject_bit30_seu(AgentRole::Reader);
    let mut empty_ca = Vec::new();
    crew.reader.emit_channel_a("", false, true, &mut empty_ca);
    assert!(
        crew.reader.eng.total_seu_faults() > r_pre_empty,
        "Guarded empty-text emit_channel_a did not scrub Reader SEU!"
    );

    // 3. NaN/Inf inputs into ArenaWorld::step_physics must remain finite without hanging
    let _ = w_seu.step_physics(f32::NAN, f32::INFINITY);
    let _ = AgentRole::Reader;
    assert!(w_seu.body.x.is_finite() && w_seu.body.y.is_finite() && w_seu.body.heading.is_finite());
}

#[test]
fn test_mcc6_mcb6_q14_roundtrip_and_corrupt_reject() {
    let mut crew = BmdCrew::new(9001);
    let mut rng = 0xFACE_0001_5EED_u64;
    let cfg = TrainConfig::default();
    let mut pkt_log = Vec::new();
    for i in 0..40usize {
        let tier = if i % 2 == 0 { Tier::Tier0 } else { Tier::Tier3 };
        let (mut w, sp) = sample_train_episode(tier, None, &mut rng);
        let _ = run_stage1_episode(&mut crew, &mut w, sp.target_seq[0], &cfg, (true, false, false), &mut rng, &mut pkt_log);
        pkt_log.clear();
    }
    let opts_tr = EpisodeOpts {
        macro_steps_per_subgoal: cfg.macro_steps_per_subgoal,
        ticks_per_macro: cfg.ticks_per_macro,
        train_sem: true,
        perturb: ExamPerturb::None,
        reward_shuffle: false,
    };
    for i in 0..40usize {
        let tier = if i % 2 == 0 { Tier::Tier0 } else { Tier::Tier4 };
        let (mut w, sp) = sample_train_episode(tier, None, &mut rng);
        let _ = run_full_episode(&mut crew, &mut w, &sp, opts_tr, &mut rng);
    }

    crew.reset_episode();
    let caps = crew.export_capsules_q14().expect("export failed");
    assert!(caps.q14_weights_bytes() > 0);
    assert!(caps.full_wire_capsule_bytes() >= caps.q14_weights_bytes());

    // Directory write/read round-trip (all 11 blobs: 4 MCC6 + 7 Q14)
    let tmp_dir = std::env::temp_dir().join("bmd_lab_test_caps_v060");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    caps.write_to_dir(&tmp_dir).expect("write_to_dir failed");
    let reloaded_caps = CrewCapsules::read_from_dir(&tmp_dir).expect("read_from_dir failed");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut restored = BmdCrew::new(9002);
    // Exact MCC6 checkpoint restores bit-exact FNV-1a digest
    restored.reader.eng.load_checkpoint_in_place(&reloaded_caps.reader_ckpt).expect("ckpt load failed");
    assert_eq!(crew.reader.eng.state_digest_fnv1a(), restored.reader.eng.state_digest_fnv1a());

    // Complete Q14 capsule round-trip preserves decisions on a trained crew across different initial seeds (Tier 4 sequential)
    restored.import_capsules_q14(&reloaded_caps).expect("import failed");
    let (mut w_test, sp_test) = sample_train_episode(Tier::Tier4, Some(Lang::Kz), &mut rng);
    let mut ca_orig = Vec::new();
    let mut ca_rest = Vec::new();
    crew.reader.emit_channel_a(&sp_test.instruction, false, false, &mut ca_orig);
    restored.reader.emit_channel_a(&sp_test.instruction, false, false, &mut ca_rest);
    assert_eq!(ca_orig, ca_rest, "Reader Channel A mismatch after Q14 round-trip");

    let map_t = w_test.map_obs(None);
    let d_orig = crew.navigator.ground_target(&map_t, &ca_orig, false, false);
    let d_rest = restored.navigator.ground_target(&map_t, &ca_rest, false, false);
    assert_eq!(d_orig.chosen_target, d_rest.chosen_target, "Navigator target mismatch after Q14 round-trip");

    let mut cb_orig = [0u8; 3];
    let mut cb_rest = [0u8; 3];
    crew.navigator.emit_channel_b(&map_t, &d_orig, false, false, &mut cb_orig);
    restored.navigator.emit_channel_b(&map_t, &d_rest, false, false, &mut cb_rest);
    assert_eq!(cb_orig, cb_rest, "Navigator Channel B mismatch after Q14 round-trip");

    let s_orig = crew.executor.decode_channel_b(&cb_orig, false, false);
    let s_rest = restored.executor.decode_channel_b(&cb_rest, false, false);
    for i in 0..8 {
        assert!((s_orig[i] - s_rest[i]).abs() < 2e-3, "Executor seq_core Q14 drift too large: {}", (s_orig[i] - s_rest[i]).abs());
    }
    let prop_t = w_test.proprio_obs();
    let act_orig = crew.executor.step_motor(&prop_t, false, false);
    let act_rest = restored.executor.step_motor(&prop_t, false, false);
    assert!(
        (act_orig[0] - act_rest[0]).abs() < 1e-2 && (act_orig[1] - act_rest[1]).abs() < 1e-2,
        "Executor motor Q14 drift too large: orig={act_orig:?}, rest={act_rest:?}"
    );

    // Post-touch belief state & subgoal-1 parity on Tier 4
    let tgt0 = sp_test.target_seq[0];
    w_test.mark_touched(tgt0);
    let post_map = w_test.map_obs(None);
    crew.navigator.observe_touch(tgt0, &post_map, false);
    restored.navigator.observe_touch(tgt0, &post_map, false);
    let belief_l2: f32 = crew
        .navigator
        .belief
        .state
        .iter()
        .zip(restored.navigator.belief.state.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(belief_l2 < 1e-2, "Belief state Q14 drift too large: {belief_l2}");
    let d1_orig = crew.navigator.ground_target(&post_map, &ca_orig, false, false);
    let d1_rest = restored.navigator.ground_target(&post_map, &ca_rest, false, false);
    assert_eq!(d1_orig.chosen_target, d1_rest.chosen_target, "Navigator subgoal-1 mismatch after Q14 round-trip");

    // Flip 1 byte in ALL 7 Q14 capsules + all 4 MCC6 checkpoints -> must return ChecksumMismatch without mutating weights
    let flip_mid = |src: &[u8]| -> Vec<u8> {
        let mut bad = src.to_vec();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x5A;
        bad
    };
    let d_r = restored.reader.eng.state_digest_fnv1a();
    assert_eq!(restored.reader.eng.load_checkpoint_in_place(&flip_mid(&caps.reader_ckpt)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(restored.reader.eng.import_bank_from_slice(0, &flip_mid(&caps.reader_q14_bank0)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(d_r, restored.reader.eng.state_digest_fnv1a());

    let d_v = restored.navigator.ventral_eng.state_digest_fnv1a();
    assert_eq!(restored.navigator.ventral_eng.load_checkpoint_in_place(&flip_mid(&caps.ventral_ckpt)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(restored.navigator.ventral_eng.import_bank_from_slice(0, &flip_mid(&caps.ventral_q14_bank0)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(d_v, restored.navigator.ventral_eng.state_digest_fnv1a());

    let d_d = restored.navigator.dorsal_eng.state_digest_fnv1a();
    assert_eq!(restored.navigator.dorsal_eng.load_checkpoint_in_place(&flip_mid(&caps.dorsal_ckpt)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(restored.navigator.dorsal_eng.import_bank_from_slice(0, &flip_mid(&caps.dorsal_q14_bank0)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(d_d, restored.navigator.dorsal_eng.state_digest_fnv1a());

    let d_m = restored.executor.motor_eng.state_digest_fnv1a();
    assert_eq!(restored.executor.motor_eng.load_checkpoint_in_place(&flip_mid(&caps.motor_ckpt)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(restored.executor.motor_eng.import_bank_from_slice(0, &flip_mid(&caps.motor_q14_bank0)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(d_m, restored.executor.motor_eng.state_digest_fnv1a());

    let pre_seq = restored.executor.seq_core.planes.clone();
    assert_eq!(deserialize_frac_od_q14(&mut restored.executor.seq_core, &flip_mid(&caps.exec_seq_q14)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(pre_seq, restored.executor.seq_core.planes);

    // FODQ max_dim header mismatch rejection (even with recomputed valid FNV-1a checksum)
    let mut bad_dim_fodq = serialize_frac_od_q14(&restored.executor.seq_core);
    let payload_end = bad_dim_fodq.len() - 8;
    bad_dim_fodq[11] = bad_dim_fodq[11].wrapping_add(1);
    let new_chk = fnv1a64_bytes(&bad_dim_fodq[..payload_end]);
    bad_dim_fodq[payload_end..].copy_from_slice(&new_chk.to_le_bytes());
    assert_eq!(deserialize_frac_od_q14(&mut restored.executor.seq_core, &bad_dim_fodq), Err(SerdeError::ConfigMismatch));

    let pre_syn = restored.navigator.syntax_core.planes.clone();
    assert_eq!(deserialize_frac_od_q14(&mut restored.navigator.syntax_core, &flip_mid(&caps.nav_syntax_q14)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(pre_syn, restored.navigator.syntax_core.planes);

    let pre_bel = restored.navigator.belief.rotor_gauge.clone();
    assert_eq!(deserialize_belief_q14(&mut restored.navigator.belief, &flip_mid(&caps.nav_belief_q14)), Err(SerdeError::ChecksumMismatch));
    assert_eq!(pre_bel, restored.navigator.belief.rotor_gauge);

    // Atomic BmdCrew::import_capsules_q14 rollback test: fail on last blob (nav_belief_q14) -> ZERO partial mutations!
    // Use unimported distinct seed 9003 so EVERY submodule differs from crew (seed 9001) before import.
    let mut mut_test = BmdCrew::new(9003);
    let snap_r = mut_test.reader.eng.state_digest_fnv1a();
    let snap_v = mut_test.navigator.ventral_eng.state_digest_fnv1a();
    let snap_d = mut_test.navigator.dorsal_eng.state_digest_fnv1a();
    let snap_m = mut_test.executor.motor_eng.state_digest_fnv1a();
    let snap_seq = mut_test.executor.seq_core.planes.clone();
    let snap_syn = mut_test.navigator.syntax_core.planes.clone();
    let snap_bel = mut_test.navigator.belief.rotor_gauge.clone();

    assert_ne!(snap_r, crew.reader.eng.state_digest_fnv1a());
    assert_ne!(snap_v, crew.navigator.ventral_eng.state_digest_fnv1a());
    assert_ne!(snap_d, crew.navigator.dorsal_eng.state_digest_fnv1a());
    assert_ne!(snap_m, crew.executor.motor_eng.state_digest_fnv1a());
    assert_ne!(snap_seq, crew.executor.seq_core.planes);
    assert_ne!(snap_syn, crew.navigator.syntax_core.planes);
    assert_ne!(snap_bel, crew.navigator.belief.rotor_gauge);

    let mut other_caps = crew.export_capsules_q14().expect("export failed");
    other_caps.nav_belief_q14 = flip_mid(&other_caps.nav_belief_q14);
    assert_eq!(mut_test.import_capsules_q14(&other_caps), Err(SerdeError::ChecksumMismatch));
    assert_eq!(snap_r, mut_test.reader.eng.state_digest_fnv1a());
    assert_eq!(snap_v, mut_test.navigator.ventral_eng.state_digest_fnv1a());
    assert_eq!(snap_d, mut_test.navigator.dorsal_eng.state_digest_fnv1a());
    assert_eq!(snap_m, mut_test.executor.motor_eng.state_digest_fnv1a());
    assert_eq!(snap_seq, mut_test.executor.seq_core.planes);
    assert_eq!(snap_syn, mut_test.navigator.syntax_core.planes);
    assert_eq!(snap_bel, mut_test.navigator.belief.rotor_gauge);

    let _ = BankQuant::Q14;
}
