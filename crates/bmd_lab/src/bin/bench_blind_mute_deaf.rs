// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Honest 10-seed CLI Benchmark for SIZF Littlecore "Blind, Mute, and Deaf" (`bmd_lab`).
//! Runs BOTH main 3-agent crew (`N` seeds) AND `Reward-Shuffle` negative control (`N` seeds)
//! in parallel via `std::thread::scope`, computes Mean±Std, Median [IQR], Min/Max, and k/N
//! convergence counts, prints full tables, and writes `target/bmd_v060_results.csv`.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use bmd_lab::agents::{
    BlindReader, CrewCapsules, MuteNavigator, TouchOutcome, CHAN_A_VOCAB,
};
use bmd_lab::grammar::{
    blink_word, color_word, physics_word, sample_ood_attr_episode, sample_ood_len_episode,
    sample_train_episode, size_word, Lang, Tier,
};
use bmd_lab::world::{BlinkFreq, Color, ObjSize, PhysicsKind};
use bmd_lab::{
    eval_cross_seed_transplant, shuffle_channel_a_bytes, train_and_evaluate_seed, SeedReport,
    TrainConfig,
};
use micro_continual_core::math::splitmix64;

fn stats_summary(vals: &[f64]) -> (f64, f64, f64, f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let denom = if vals.len() > 1 { (vals.len() - 1) as f64 } else { 1.0 };
    let var = vals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / denom;
    let std = var.sqrt();
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let min = s[0];
    let max = s[s.len() - 1];
    let med = if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    };
    let q1 = s[s.len() / 4];
    let q3 = s[(3 * s.len()) / 4];
    let iqr = (q3 - q1).max(0.0);
    (mean, std, med, iqr, min, max)
}

fn print_row(label: &str, vals: &[f64], conv_thresh: Option<f64>) {
    let (m, sd, med, iqr, mn, mx) = stats_summary(vals);
    let conv_str = match conv_thresh {
        Some(th) => {
            let k = vals.iter().filter(|&&v| v >= th).count();
            format!("{k}/{}", vals.len())
        }
        None => "-".to_string(),
    };
    println!(
        "{label:<28} | {:6.2}% ± {:5.2}% | {:6.2}% [{:5.2}%] | {:6.2}%..{:6.2}% | {conv_str:>6}",
        m * 100.0,
        sd * 100.0,
        med * 100.0,
        iqr * 100.0,
        mn * 100.0,
        mx * 100.0
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut seeds = 10usize;
    let mut csv_path = PathBuf::from("target/bmd_v060_results.csv");
    let mut export_dir: Option<PathBuf> = None;

    let mut diag_mode = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--diag" => {
                diag_mode = true;
                i += 1;
            }
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].parse().unwrap_or(10).max(1);
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                csv_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--export-capsules" if i + 1 < args.len() => {
                export_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if diag_mode {
        run_stage2_diagnostics();
        return;
    }

    let t0 = Instant::now();
    let cfg = TrainConfig::default();

    println!("==========================================================================================");
    println!(" SIZF Littlecore v0.6.0 — Blind, Mute, and Deaf Benchmark (Zero-BPTT, 72-Type Tier 0->5)");
    println!(" Seeds: {seeds} Main + {seeds} Reward-Shuffle Control | Stage1: {} eps | Stage2: {}x6 tiers = {} eps",
        cfg.stage1_episodes, cfg.stage2_episodes_per_tier, cfg.stage2_episodes_per_tier * 6);
    println!("==========================================================================================");

    let mut main_results: Vec<Option<(SeedReport, CrewCapsules)>> = vec![None; seeds];
    let mut shuf_results: Vec<Option<SeedReport>> = vec![None; seeds];

    std::thread::scope(|scope| {
        let mut main_handles = Vec::with_capacity(seeds);
        let mut shuf_handles = Vec::with_capacity(seeds);
        for s_idx in 0..seeds {
            let seed = 2026_0600_u64 + (s_idx as u64) * 97;
            main_handles.push((
                s_idx,
                scope.spawn(move || {
                    let (rep, _crew, caps) = train_and_evaluate_seed(seed, &cfg, false);
                    (rep, caps)
                }),
            ));
            shuf_handles.push((
                s_idx,
                scope.spawn(move || {
                    let (rep, _crew, _caps) = train_and_evaluate_seed(seed, &cfg, true);
                    rep
                }),
            ));
        }
        for (idx, h) in main_handles {
            main_results[idx] = Some(h.join().expect("main worker panicked"));
        }
        for (idx, h) in shuf_handles {
            shuf_results[idx] = Some(h.join().expect("shuffle worker panicked"));
        }
    });

    let mut reports: Vec<SeedReport> = Vec::with_capacity(seeds);
    let mut caps_list: Vec<CrewCapsules> = Vec::with_capacity(seeds);
    for item in main_results {
        let (rep, caps) = item.expect("missing main result");
        reports.push(rep);
        caps_list.push(caps);
    }

    // Cross-seed transplant dialect verification
    if seeds >= 2 {
        for idx in 0..seeds {
            let donor_idx = (idx + 1) % seeds;
            let (tx_c, tx_r, tx_e, tx_nan) = eval_cross_seed_transplant(
                &caps_list[idx],
                &caps_list[donor_idx],
                &cfg,
                reports[idx].seed,
            );
            reports[idx].transplant_clean_acc = tx_c;
            reports[idx].transplant_reader_acc = tx_r;
            reports[idx].transplant_exec_acc = tx_e;
            reports[idx].any_nan |= tx_nan;
        }
    }

    let shuf_reports: Vec<SeedReport> = shuf_results.into_iter().map(|r| r.expect("missing shuf")).collect();
    let elapsed = t0.elapsed().as_secs_f64();

    // Optional capsule export (best Tier-2 seed: writes all 11 portable files)
    if let Some(dir) = export_dir
        && let Some((best_idx, _)) = reports
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.exam_t2.total_cmp(&b.1.exam_t2))
    {
        caps_list[best_idx]
            .write_to_dir(&dir)
            .expect("write_to_dir failed");
    }

    // Print Summary Table
    println!("\nMetric                       | Mean ± Std        | Median [IQR]      | Range (Min..Max)  | >=50%");
    println!("-----------------------------+-------------------+-------------------+-------------------+-------");
    let v = |f: fn(&SeedReport) -> f64| -> Vec<f64> { reports.iter().map(f).collect() };
    print_row("Stage 1 Reach (Highlight)", &v(|r| r.stage1_reach_acc), Some(0.50));
    print_row("Stage 1 Shuf Chan B (Order)", &v(|r| r.stage1_shuffled_chan_b), None);
    print_row("Exam Tier 0 (1-Axis)", &v(|r| r.exam_t0), Some(0.50));
    print_row("Exam Tier 1 (2-Axis Hard)", &v(|r| r.exam_t1), Some(0.50));
    print_row("Exam Tier 2 (4-Axis 72-Type)", &v(|r| r.exam_t2), Some(0.50));
    print_row("Exam Tier 2 Ventral (PreMtr)", &v(|r| r.exam_t2_ventral_acc), Some(0.50));
    print_row("Exam Tier 3 (Avoid+Take)", &v(|r| r.exam_t3), Some(0.50));
    print_row("Exam Tier 4 (Order L=2)", &v(|r| r.exam_t4), Some(0.50));
    print_row("Exam Tier 5 (Mixed Multi)", &v(|r| r.exam_t5), Some(0.50));
    print_row("Language: RU (Tier 2)", &v(|r| r.exam_ru), Some(0.50));
    print_row("Language: EN (Tier 2)", &v(|r| r.exam_en), Some(0.50));
    print_row("Language: KZ (Tier 2)", &v(|r| r.exam_kz), Some(0.50));
    print_row("OOD-Attr (All 17 Holdouts)", &v(|r| r.exam_ood_attr), Some(0.50));
    print_row("OOD-Len L=3", &v(|r| r.exam_ood_len3), Some(0.50));
    print_row("OOD-Len L=4", &v(|r| r.exam_ood_len4), Some(0.50));

    println!("\nAnti-Cheat Controls          | Mean ± Std        | Median [IQR]      | Range (Min..Max)  |   -");
    println!("-----------------------------+-------------------+-------------------+-------------------+-------");
    print_row("Clean Map (T2)", &v(|r| r.exam_map_clean), None);
    print_row("Swapped Map (Deranged)", &v(|r| r.exam_swapped_map), None);
    print_row("Clean Chan A (T4 Seq)", &v(|r| r.exam_chan_a_clean), None);
    print_row("Shuffled Chan A (Order)", &v(|r| r.exam_shuffled_chan_a), None);
    print_row("Clean Chan B (T2)", &v(|r| r.exam_chan_b_clean), None);
    print_row("Shuffled Chan B (Order)", &v(|r| r.exam_shuffled_chan_b), None);
    print_row("Clean Pre-SEU (Guarded T2)", &v(|r| r.exam_seu_clean), None);
    print_row("Live Bit-30 SEU (All 3)", &v(|r| r.exam_seu_active), None);
    print_row("MCB6+FODQ Q14 Retention", &v(|r| r.q14_roundtrip_retention), None);
    print_row("Cross-Lang Chan A Overlap", &v(|r| r.cross_lang_chan_a_overlap), None);
    if seeds >= 2 {
        print_row("Transplant Clean Host (T2)", &v(|r| r.transplant_clean_acc), None);
        print_row("Transplant Reader (Seed+1)", &v(|r| r.transplant_reader_acc), None);
        print_row("Transplant Exec (Seed+1)", &v(|r| r.transplant_exec_acc), None);
    }

    let sv = |f: fn(&SeedReport) -> f64| -> Vec<f64> { shuf_reports.iter().map(f).collect() };
    println!("\nReward-Shuffle Control       | Mean ± Std        | Median [IQR]      | Range (Min..Max)  |   -");
    println!("-----------------------------+-------------------+-------------------+-------------------+-------");
    print_row("Shuf Stage 1 Reach", &sv(|r| r.stage1_reach_acc), None);
    print_row("Shuf Exam Tier 0", &sv(|r| r.exam_t0), None);
    print_row("Shuf Exam Tier 2", &sv(|r| r.exam_t2), None);
    print_row("Shuf Exam T2 Ventral(PreMtr)", &sv(|r| r.exam_t2_ventral_acc), None);
    print_row("Shuf Exam Tier 4", &sv(|r| r.exam_t4), None);

    let (nonpal_m, _, _, _, _, _) = stats_summary(&v(|r| r.stage1_nonpal_pct));
    let (deff_m, deff_sd, _, _, _, _) = stats_summary(&v(|r| r.exec_seq_d_eff));
    let (rpr_m, rpr_sd, _, _, _, _) = stats_summary(&v(|r| r.exec_seq_r_pr));
    let max_ram_r = reports.iter().map(|r| r.ram_reader_kb).fold(0.0_f64, f64::max);
    let max_ram_n = reports.iter().map(|r| r.ram_nav_kb).fold(0.0_f64, f64::max);
    let max_ram_e = reports.iter().map(|r| r.ram_exec_kb).fold(0.0_f64, f64::max);
    let max_ram_t = reports.iter().map(|r| r.ram_total_kb).fold(0.0_f64, f64::max);
    let max_q14_w = reports.iter().map(|r| r.q14_capsule_kb).fold(0.0_f64, f64::max);
    let max_q14_full = reports.iter().map(|r| r.q14_full_wire_kb).fold(0.0_f64, f64::max);
    let any_nan_all = reports.iter().any(|r| r.any_nan) || shuf_reports.iter().any(|r| r.any_nan);
    let total_seu: u64 = reports.iter().map(|r| r.seu_faults_scrubbed).sum();
    let total_seu_r: u64 = reports.iter().map(|r| r.seu_reader_scrubbed).sum();
    let total_seu_n: u64 = reports.iter().map(|r| r.seu_nav_scrubbed).sum();
    let total_seu_e: u64 = reports.iter().map(|r| r.seu_exec_scrubbed).sum();
    let total_clean_fp: u64 = reports
        .iter()
        .chain(shuf_reports.iter())
        .map(|r| r.clean_seu_false_positives)
        .sum();
    let total_ord_b: f64 = reports.iter().map(|r| r.stage1_unique_ordered_b as f64).sum::<f64>() / seeds as f64;
    let total_ms_b: f64 = reports.iter().map(|r| r.stage1_unique_multiset_b as f64).sum::<f64>() / seeds as f64;

    let total_uniq_a: f64 = reports.iter().map(|r| r.reader_unique_chan_a_bytes as f64).sum::<f64>() / seeds as f64;

    println!("\nDiagnostics & Footprint (Max Across Seeds):");
    println!(
        "  RAM (KB): Reader={max_ram_r:.2} | Navigator={max_ram_n:.2} | Executor={max_ram_e:.2} | Total Crew={max_ram_t:.2} | Q14 Weights={max_q14_w:.2} KB (Full Wire Capsule={max_q14_full:.2} KB)"
    );
    println!(
        "  Channel A Vocab: Avg Unique 2-Byte Codes={:.1}/36 attrs ({}x{} max) | Channel B: Non-Palindromic={:.1}% | Unique Ordered={:.1} vs Multiset={:.1} | Exec d_eff={:.3}±{:.3} | r_PR={:.3}±{:.3}",
        total_uniq_a, CHAN_A_VOCAB, CHAN_A_VOCAB, nonpal_m, total_ord_b, total_ms_b, deff_m, deff_sd, rpr_m, rpr_sd
    );
    println!(
        "  Safety: any_nan={any_nan_all} | Clean SEU FP={total_clean_fp} | Bit-30 SEUs scrubbed={total_seu} (Reader={total_seu_r}, Nav={total_seu_n}, Exec={total_seu_e}) | Elapsed={elapsed:.2}s"
    );

    // Export CSV
    if let Some(parent) = csv_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut f = fs::File::create(&csv_path).expect("failed creating CSV");
    writeln!(
        f,
        "seed,reward_shuffle,any_nan,stage1_reach_acc,stage1_shuffled_chan_b,stage1_nonpal_pct,stage1_unique_ordered_b,stage1_unique_multiset_b,exec_seq_d_eff,exec_seq_r_pr,reader_unique_chan_a_bytes,ram_reader_kb,ram_nav_kb,ram_exec_kb,ram_total_kb,q14_capsule_kb,q14_full_wire_kb,q14_roundtrip_retention,exam_t0,exam_t1,exam_t2,exam_t2_ventral_acc,exam_t3,exam_t4,exam_t5,exam_ru,exam_en,exam_kz,exam_ood_attr,exam_ood_len3,exam_ood_len4,exam_map_clean,exam_swapped_map,exam_chan_a_clean,exam_shuffled_chan_a,exam_chan_b_clean,exam_shuffled_chan_b,exam_seu_clean,exam_seu_active,seu_faults_scrubbed,seu_reader_scrubbed,seu_nav_scrubbed,seu_exec_scrubbed,clean_seu_false_positives,cross_lang_chan_a_overlap,transplant_clean_acc,transplant_reader_acc,transplant_exec_acc"
    ).unwrap();
    for r in reports.iter().chain(shuf_reports.iter()) {
        writeln!(
            f,
            "{},{},{},{:.6},{:.6},{:.4},{},{},{:.6},{:.6},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6}",
            r.seed, r.reward_shuffle, r.any_nan, r.stage1_reach_acc, r.stage1_shuffled_chan_b, r.stage1_nonpal_pct,
            r.stage1_unique_ordered_b, r.stage1_unique_multiset_b, r.exec_seq_d_eff, r.exec_seq_r_pr,
            r.reader_unique_chan_a_bytes, r.ram_reader_kb, r.ram_nav_kb, r.ram_exec_kb, r.ram_total_kb,
            r.q14_capsule_kb, r.q14_full_wire_kb, r.q14_roundtrip_retention, r.exam_t0, r.exam_t1, r.exam_t2,
            r.exam_t2_ventral_acc, r.exam_t3, r.exam_t4, r.exam_t5, r.exam_ru, r.exam_en, r.exam_kz,
            r.exam_ood_attr, r.exam_ood_len3, r.exam_ood_len4, r.exam_map_clean, r.exam_swapped_map,
            r.exam_chan_a_clean, r.exam_shuffled_chan_a, r.exam_chan_b_clean, r.exam_shuffled_chan_b,
            r.exam_seu_clean, r.exam_seu_active, r.seu_faults_scrubbed, r.seu_reader_scrubbed,
            r.seu_nav_scrubbed, r.seu_exec_scrubbed, r.clean_seu_false_positives, r.cross_lang_chan_a_overlap,
            r.transplant_clean_acc, r.transplant_reader_acc, r.transplant_exec_acc
        ).unwrap();
    }
    println!("Wrote CSV: {}", csv_path.display());
}

// ============================================================================
// Stage 2 Root-Cause Diagnostics (--diag)
// ============================================================================

fn diag_eval_probe_d(
    reader: &mut BlindReader,
    nav: &mut MuteNavigator,
    rng: &mut u64,
) {
    type EpGenFn = Box<dyn FnMut(&mut u64) -> (bmd_lab::world::ArenaWorld, bmd_lab::grammar::TaskSpec)>;
    let n_ev = 120usize;
    let mut eval_one = |mut make_fn: EpGenFn, shuf_a: bool| -> (f64, bool) {
        let mut ok_cnt = 0usize;
        let mut nan_flag = false;
        let mut chan_a = Vec::with_capacity(12);
        for _ in 0..n_ev {
            let (mut w, spec) = make_fn(rng);
            nav.reset_episode();
            reader.emit_channel_a(&spec.instruction, false, false, &mut chan_a);
            if shuf_a {
                shuffle_channel_a_bytes(&mut chan_a);
            }
            let mut all_ok = true;
            for &tgt_idx in &spec.target_seq {
                let map = w.map_obs(None);
                let dec = nav.ground_target(&map, &chan_a, false, false);
                let pick = dec.chosen_target;
                if nav.ventral_eng.reg_pred().iter().any(|v| !v.is_finite()) {
                    nan_flag = true;
                }
                if pick != tgt_idx {
                    all_ok = false;
                    break;
                }
                w.mark_touched(pick);
                let post_map = w.map_obs(None);
                nav.observe_touch(pick, &post_map, false);
            }
            if all_ok {
                ok_cnt += 1;
            }
        }
        (ok_cnt as f64 / n_ev as f64, nan_flag)
    };

    let (t0, n0) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier0, None, r)), false);
    let (t1, n1) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier1, None, r)), false);
    let (t2, n2) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier2, None, r)), false);
    let (oa, noa) = eval_one(
        Box::new(|r| {
            let l = Lang::ALL[((*r >> 16) as usize) % Lang::ALL.len()];
            sample_ood_attr_episode(l, r)
        }),
        false,
    );
    let (t3, n3) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier3, None, r)), false);
    let (t4, n4) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier4, None, r)), false);
    let (t4_shuf, n4s) = eval_one(Box::new(|r| sample_train_episode(Tier::Tier4, None, r)), true);
    let (ol3, nol3) = eval_one(
        Box::new(|r| {
            let l = Lang::ALL[((*r >> 16) as usize) % Lang::ALL.len()];
            sample_ood_len_episode(3, l, r)
        }),
        false,
    );
    let any_nan = n0 | n1 | n2 | noa | n3 | n4 | n4s | nol3;
    println!(
        "  [Probe D PreMotor] T0={:5.1}% | T1={:5.1}% | T2={:5.1}% | OOD-Attr={:5.1}% | T3={:5.1}% | T4(S0+1)={:5.1}% | T4-ShufA={:5.1}% | OOD-L3={:5.1}% | any_nan={any_nan}",
        t0 * 100.0, t1 * 100.0, t2 * 100.0, oa * 100.0, t3 * 100.0, t4 * 100.0, t4_shuf * 100.0, ol3 * 100.0
    );
}

fn diag_unique_bytes_for_words(reader: &mut BlindReader, words: &[&str]) -> usize {
    let mut uniq = BTreeSet::new();
    let mut buf = Vec::with_capacity(4);
    for &w in words {
        reader.emit_channel_a(w, false, false, &mut buf);
        let tok = (buf.first().copied().unwrap_or(0) as u16)
            | ((buf.get(1).copied().unwrap_or(0) as u16) << 8);
        uniq.insert(tok);
    }
    uniq.len()
}

fn run_stage2_diagnostics() {
    let t_start = Instant::now();
    let seed = 2026_0600_u64;
    let mut rng = splitmix64(seed ^ 0xD1A6_0001);

    println!("==========================================================================================");
    println!(" Stage 2 Root-Cause Diagnostics (--diag, seed={seed})");
    println!("==========================================================================================");

    // ------------------------------------------------------------------------
    // Probe A: Rollout vs Forward Parity (MuteNavigator::ventral_eng 1-token)
    // ------------------------------------------------------------------------
    {
        let mut nav = MuteNavigator::new(seed);
        let (w, spec) = sample_train_episode(Tier::Tier0, Some(Lang::Ru), &mut rng);
        let map = w.map_obs(None);
        let tgt_p = map.objects[spec.target_seq[0]].perceptual;
        nav.reset_episode();
        let chan = [5u8, 12u8];
        for _ in 0..40 {
            let _ = nav.ground_target(&map, &chan, false, false);
            nav.learn_ventral_from_outcome(tgt_p, TouchOutcome::Good, false);
        }

        let proto_ro = nav.eval_token_raw(5, 12);

        nav.ventral_eng.start_episode();
        let mut feat = [0.0_f32; 256];
        let mut proto_fw = [0.0_f32; 10];
        MuteNavigator::build_ventral_token_feat(5, 12, &mut feat);
        let _ = nav.ventral_eng.step_supervised_multi_reg(&feat, &[0.0; 10], false, false, false, &mut proto_fw);

        let mut max_abs_diff = 0.0_f32;
        let mut norm_sq = 0.0_f32;
        for k in 0..10 {
            let d = (proto_ro[k] - proto_fw[k]).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
            norm_sq += proto_ro[k] * proto_ro[k];
        }
        println!(
            "[Probe A: Rollout vs Forward Parity] max_abs_diff={:.6e} | norm_ro={:.4} | finite={}",
            max_abs_diff,
            norm_sq.sqrt(),
            proto_ro.iter().all(|v| v.is_finite()) && proto_fw.iter().all(|v| v.is_finite())
        );
    }

    // ------------------------------------------------------------------------
    // Probe D: End-to-End BlindReader -> Channel A -> MuteNavigator (Zero Physics)
    // ------------------------------------------------------------------------
    println!("\n[Probe D: End-to-End BlindReader -> Channel A -> MuteNavigator (Zero Physics, 1600x6, 50% replay on T3..5)]");
    {
        let attrs_33 = [
            color_word(Color::Red, Lang::Ru), color_word(Color::Red, Lang::En), color_word(Color::Red, Lang::Kz),
            color_word(Color::Blue, Lang::Ru), color_word(Color::Blue, Lang::En), color_word(Color::Blue, Lang::Kz),
            color_word(Color::Green, Lang::Ru), color_word(Color::Green, Lang::En), color_word(Color::Green, Lang::Kz),
            color_word(Color::Yellow, Lang::Ru), color_word(Color::Yellow, Lang::En), color_word(Color::Yellow, Lang::Kz),
            blink_word(BlinkFreq::Slow, Lang::Ru), blink_word(BlinkFreq::Slow, Lang::En), blink_word(BlinkFreq::Slow, Lang::Kz),
            blink_word(BlinkFreq::Fast, Lang::Ru), blink_word(BlinkFreq::Fast, Lang::En), blink_word(BlinkFreq::Fast, Lang::Kz),
            physics_word(PhysicsKind::Solid, Lang::Ru), physics_word(PhysicsKind::Solid, Lang::En), physics_word(PhysicsKind::Solid, Lang::Kz),
            physics_word(PhysicsKind::Viscous, Lang::Ru), physics_word(PhysicsKind::Viscous, Lang::En), physics_word(PhysicsKind::Viscous, Lang::Kz),
            physics_word(PhysicsKind::Mobile, Lang::Ru), physics_word(PhysicsKind::Mobile, Lang::En), physics_word(PhysicsKind::Mobile, Lang::Kz),
            size_word(ObjSize::Small, Lang::Ru), size_word(ObjSize::Small, Lang::En), size_word(ObjSize::Small, Lang::Kz),
            size_word(ObjSize::Large, Lang::Ru), size_word(ObjSize::Large, Lang::En), size_word(ObjSize::Large, Lang::Kz),
        ];
        let fn_words = [
            "возьми", "take", "ал", "не", "трогай", "avoid", "тиме",
            "сначала", "потом", "first", "then", "алдымен", "содан",
        ];
        let mut words_49 = attrs_33.to_vec();
        words_49.push(blink_word(BlinkFreq::Medium, Lang::Ru));
        words_49.push(blink_word(BlinkFreq::Medium, Lang::En));
        words_49.push(blink_word(BlinkFreq::Medium, Lang::Kz));
        words_49.extend_from_slice(&fn_words);

        let mut reader = BlindReader::new(seed);
        let init_u33 = diag_unique_bytes_for_words(&mut reader, &attrs_33);
        let init_u49 = diag_unique_bytes_for_words(&mut reader, &words_49);
        println!("  BlindReader INIT unique bytes  : {init_u33}/33 attrs | {init_u49}/49 total (cap={CHAN_A_VOCAB}x{CHAN_A_VOCAB})");

        let mut nav = MuteNavigator::new(seed);
        let mut chan_a = Vec::with_capacity(24);
        let n_per_tier = 1_600usize;

        for (stage_idx, &tier) in Tier::ALL.iter().enumerate() {
            for ep in 0..n_per_tier {
                let replay = (stage_idx >= 3 && ep % 2 == 0) || (stage_idx > 0 && stage_idx < 3 && ep % 3 == 0);
                let sampled_tier = if replay {
                    rng = splitmix64(rng);
                    Tier::ALL[(rng as usize) % (stage_idx + 1)]
                } else {
                    tier
                };
                let (mut w, spec) = sample_train_episode(sampled_tier, None, &mut rng);
                nav.reset_episode();
                reader.emit_channel_a(&spec.instruction, true, false, &mut chan_a);

                let n_sub = spec.target_seq.len().max(1);
                let mut subgoal_idx = 0usize;
                let mut solved = false;
                while subgoal_idx < n_sub {
                    let map = w.map_obs(None);
                    let dec = nav.ground_target(&map, &chan_a, true, false);
                    let pick = dec.chosen_target;
                    let touched_p = map.objects.get(pick).map(|o| o.perceptual).unwrap_or([0.0; 10]);
                    w.mark_touched(pick);
                    let post_map = w.map_obs(None);
                    nav.observe_touch(pick, &post_map, false);

                    if pick == spec.target_seq[subgoal_idx] {
                        nav.learn_ventral_from_outcome(touched_p, TouchOutcome::Good, false);
                        subgoal_idx += 1;
                        if subgoal_idx >= n_sub {
                            solved = true;
                        }
                    } else if spec.avoid_idx == Some(pick) {
                        nav.learn_ventral_from_outcome(touched_p, TouchOutcome::AvoidHit, false);
                        break;
                    } else {
                        nav.learn_ventral_from_outcome(touched_p, TouchOutcome::WrongObj, false);
                        break;
                    }
                }

                let ep_r = if solved {
                    1.4
                } else if subgoal_idx > 0 {
                    0.35 * (subgoal_idx as f32) - 0.5
                } else {
                    -0.9
                };
                reader.observe_episode_outcome(ep_r, true, false);
            }
        }

        let u33 = diag_unique_bytes_for_words(&mut reader, &attrs_33);
        let u49 = diag_unique_bytes_for_words(&mut reader, &words_49);
        println!("  BlindReader frozen unique bytes: {u33}/33 attrs | {u49}/49 total (cap={CHAN_A_VOCAB}x{CHAN_A_VOCAB})");
        let mut attr_min = f32::INFINITY;
        let mut attr_max = 0.0_f32;
        let mut fn_max = 0.0_f32;
        let mut buf = Vec::with_capacity(4);
        for &w in &attrs_33 {
            reader.emit_channel_a(w, false, false, &mut buf);
            let p = nav.eval_token_percept(buf[0], buf.get(1).copied().unwrap_or(0));
            let n = p.iter().map(|&x| x * x).sum::<f32>().sqrt();
            attr_min = attr_min.min(n);
            attr_max = attr_max.max(n);
        }
        for &w in &fn_words {
            reader.emit_channel_a(w, false, false, &mut buf);
            let p = nav.eval_token_percept(buf[0], buf.get(1).copied().unwrap_or(0));
            let n = p.iter().map(|&x| x * x).sum::<f32>().sqrt();
            fn_max = fn_max.max(n);
        }
        println!("  [X-Ray Ventral Norms] attrs min={attr_min:.3}, max={attr_max:.3} | fn_words max={fn_max:.3}");
        diag_eval_probe_d(&mut reader, &mut nav, &mut rng);
    }

    println!("\nDiagnostics finished in {:.2}s", t_start.elapsed().as_secs_f64());
}
