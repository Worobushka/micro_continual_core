// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! MicroContinualCore v0.6.0 Phase M2 — Continual Group Curriculum & Local Plasticity Revival Benchmark:
//! Exact Track 1 protocol from `exp_continual_curriculum.rs` (zero memory/weight/optimizer/prototype wipe):
//!   C_5 (1,000 eps) -> S_3 (1,500 eps) -> A_5 (3,000 eps) -> S_5 (12,000 eps)
//! compared directly against Cold `S_5` Scratch (12,000 eps) with IDENTICAL `S_5` RNG and a single
//! continuous zero-boundary global LR schedule (no LR resets at stage boundaries!).
//!
//! Zero oracles: no task-boundary notification is ever passed to `FractionalOdCore`.
//!
//! Usage:
//!   cargo run --release --bin bench_m2_curriculum
//!   cargo run --release --bin bench_m2_curriculum -- --seeds 10

use std::thread;
use std::time::Instant;

use micro_continual_core::math::splitmix64;
use micro_continual_core::{FractionalOdConfig, FractionalOdCore};

#[derive(Clone)]
struct S5Group {
    mul_gen: Vec<Vec<usize>>,
    ident_id: usize,
}

impl S5Group {
    fn compose(a: &[u8; 5], b: &[u8; 5]) -> [u8; 5] {
        [
            a[b[0] as usize],
            a[b[1] as usize],
            a[b[2] as usize],
            a[b[3] as usize],
            a[b[4] as usize],
        ]
    }

    fn new() -> Self {
        let gens: [[u8; 5]; 4] = [
            [1, 0, 2, 3, 4], // g0: (0 1) odd
            [0, 2, 1, 3, 4], // g1: (1 2) odd
            [1, 2, 3, 4, 0], // g2: (0 1 2 3 4) even
            [4, 0, 1, 2, 3], // g3: (4 3 2 1 0) even
        ];
        let mut perms: Vec<[u8; 5]> = Vec::new();
        let mut cur = [0u8, 1, 2, 3, 4];
        fn heap(k: usize, arr: &mut [u8; 5], out: &mut Vec<[u8; 5]>) {
            if k == 1 {
                out.push(*arr);
                return;
            }
            heap(k - 1, arr, out);
            for i in 0..(k - 1) {
                if (k % 2) == 0 {
                    arr.swap(i, k - 1);
                } else {
                    arr.swap(0, k - 1);
                }
                heap(k - 1, arr, out);
            }
        }
        heap(5, &mut cur, &mut perms);
        perms.sort();
        let ident_id = perms.binary_search(&[0, 1, 2, 3, 4]).unwrap();
        let mut mul_gen = Vec::with_capacity(4);
        for g in &gens {
            let mut row = Vec::with_capacity(120);
            for p in &perms {
                row.push(perms.binary_search(&Self::compose(p, g)).unwrap());
            }
            mul_gen.push(row);
        }
        Self { mul_gen, ident_id }
    }

    fn gen_word_subset(&self, rng: &mut u64, allowed: &[usize], len: usize) -> (Vec<usize>, Vec<usize>) {
        let mut gs = Vec::with_capacity(len);
        let mut ids = Vec::with_capacity(len);
        let mut cur = self.ident_id;
        let na = allowed.len();
        for _ in 0..len {
            *rng = splitmix64(*rng);
            let g = allowed[((*rng >> 16) as usize) % na];
            cur = self.mul_gen[g][cur];
            gs.push(g);
            ids.push(cur);
        }
        (gs, ids)
    }

    fn gen_word_a5_embedded(&self, rng: &mut u64, n_ops: usize) -> (Vec<usize>, Vec<Option<usize>>) {
        let mut gs = Vec::with_capacity(n_ops * 2);
        let mut tgts = Vec::with_capacity(n_ops * 2);
        let mut cur = self.ident_id;
        for _ in 0..n_ops {
            *rng = splitmix64(*rng);
            let op = ((*rng >> 16) as usize) % 4;
            match op {
                0 => {
                    cur = self.mul_gen[0][cur];
                    gs.push(0);
                    tgts.push(None);
                    cur = self.mul_gen[1][cur];
                    gs.push(1);
                    tgts.push(Some(cur));
                }
                1 => {
                    cur = self.mul_gen[1][cur];
                    gs.push(1);
                    tgts.push(None);
                    cur = self.mul_gen[0][cur];
                    gs.push(0);
                    tgts.push(Some(cur));
                }
                2 => {
                    cur = self.mul_gen[2][cur];
                    gs.push(2);
                    tgts.push(Some(cur));
                }
                _ => {
                    cur = self.mul_gen[3][cur];
                    gs.push(3);
                    tgts.push(Some(cur));
                }
            }
        }
        (gs, tgts)
    }
}

fn eval_s5_subset(
    net: &FractionalOdCore,
    s5: &S5Group,
    mode: &str,
    word_len: usize,
    seed: u64,
) -> f64 {
    let onehot: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut rng = splitmix64(seed.wrapping_mul(100_003) ^ (word_len as u64) ^ 0x5155);
    let eval_eps = 80usize;
    let mut hits = 0usize;
    for _ in 0..eval_eps {
        let (gs, target_last) = match mode {
            "c5" => {
                let (g, st) = s5.gen_word_subset(&mut rng, &[2, 3], word_len);
                (g, *st.last().unwrap())
            }
            "s3" => {
                let (g, st) = s5.gen_word_subset(&mut rng, &[0, 1], word_len);
                (g, *st.last().unwrap())
            }
            "a5" => {
                let (g, tg) = s5.gen_word_a5_embedded(&mut rng, word_len);
                (g, tg.last().unwrap().unwrap())
            }
            _ => {
                let (g, st) = s5.gen_word_subset(&mut rng, &[0, 1, 2, 3], word_len);
                (g, *st.last().unwrap())
            }
        };
        let refs: Vec<&[f32]> = gs.iter().map(|&g| onehot[g].as_slice()).collect();
        if net.predict_k_ahead_readonly(&refs) == target_last {
            hits += 1;
        }
    }
    hits as f64 * 100.0 / eval_eps as f64
}

fn mean_sd(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let m = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 {
        return (m, 0.0);
    }
    let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / ((vals.len() - 1) as f64);
    (m, var.sqrt())
}

#[derive(Clone)]
struct RunMetrics {
    // Checkpoints during Stage 4 (S_5): ep = 0, 600, 1200, 2400, 4800, 7200, 9600, 12000
    l6: Vec<f64>,
    l30: Vec<f64>,
    l100: Vec<f64>,
    l500: Vec<f64>,
    d_eff_traj: Vec<f64>,
    // Retention [C5, S3, A5, S5] @ L=30 after each stage [after C5, after S3, after A5, after S5]
    ret: [[f64; 4]; 4],
    stage_d_eff: [f64; 4],
    stage_r_pr: [f64; 4],
    // Diagnostics at end of Stage 3 (A_5) right before S_5 begins
    a5_betas_g01: f64,
    a5_betas_g23: f64,
    a5_mean_rms: f64,
    a5_mean_vis_seen: f64,
    total_revivals: u64,
}

const CKPTS: [usize; 8] = [0, 600, 1200, 2400, 4800, 7200, 9600, 12000];

fn run_single(s5: &S5Group, cfg: FractionalOdConfig, sd: u64, with_curriculum: bool) -> RunMetrics {
    let mut net = FractionalOdCore::new(3, 4, 120, sd, cfg);
    let mut x4 = [0.0_f32; 4];
    let mut ret = [[0.0_f64; 4]; 4];
    let mut stage_d_eff = [0.0_f64; 4];
    let mut stage_r_pr = [0.0_f64; 4];

    // H6 fix: single continuous zero-boundary-signal global LR schedule across all 4 stages
    // (ZERO external LR resets at C_5 -> S_3 -> A_5 -> S_5 boundaries!).
    const TOTAL_CURRIC_EPS: f32 = 17_500.0;
    let global_lr = |global_ep: usize| -> f32 {
        0.025_f32 / (1.0 + 3.0 * (global_ep as f32) / TOTAL_CURRIC_EPS)
    };
    let mut global_ep = 0usize;

    if with_curriculum {
        let mut rng_c = splitmix64(sd ^ 0xC022_1C01);

        // Stage 1: C_5 (1,000 eps, g2/g3)
        for ep in 0..1000usize {
            let len = 1 + (ep % 8);
            let (gs, ids) = s5.gen_word_subset(&mut rng_c, &[2, 3], len);
            net.reset();
            let lr = global_lr(global_ep);
            global_ep += 1;
            for t in 0..len {
                x4.fill(0.0);
                x4[gs[t]] = 1.0;
                let _ = net.step_supervised(&x4, true, ids[t], lr, lr);
            }
            net.end_episode();
        }
        ret[0] = [
            eval_s5_subset(&net, s5, "c5", 30, sd),
            eval_s5_subset(&net, s5, "s3", 30, sd),
            eval_s5_subset(&net, s5, "a5", 20, sd),
            eval_s5_subset(&net, s5, "s5", 30, sd),
        ];
        stage_d_eff[0] = net.effective_dim() as f64;
        stage_r_pr[0] = net.spectral_rank_pr() as f64;

        // Stage 2: S_3 (1,500 eps, g0/g1, NO WIPE, NO LR RESET!)
        for ep in 0..1500usize {
            let len = 1 + (ep % 8);
            let (gs, ids) = s5.gen_word_subset(&mut rng_c, &[0, 1], len);
            net.reset();
            let lr = global_lr(global_ep);
            global_ep += 1;
            for t in 0..len {
                x4.fill(0.0);
                x4[gs[t]] = 1.0;
                let _ = net.step_supervised(&x4, true, ids[t], lr, lr);
            }
            net.end_episode();
        }
        ret[1] = [
            eval_s5_subset(&net, s5, "c5", 30, sd),
            eval_s5_subset(&net, s5, "s3", 30, sd),
            eval_s5_subset(&net, s5, "a5", 20, sd),
            eval_s5_subset(&net, s5, "s5", 30, sd),
        ];
        stage_d_eff[1] = net.effective_dim() as f64;
        stage_r_pr[1] = net.spectral_rank_pr() as f64;

        // Stage 3: A_5 (3,000 eps, 60 even elements via {g0*g1, g1*g0, g2, g3}, NO WIPE, NO LR RESET!)
        for ep in 0..3000usize {
            let n_ops = 1 + (ep % 7);
            let (gs, tgts) = s5.gen_word_a5_embedded(&mut rng_c, n_ops);
            net.reset();
            let lr = global_lr(global_ep);
            global_ep += 1;
            for t in 0..gs.len() {
                x4.fill(0.0);
                x4[gs[t]] = 1.0;
                match tgts[t] {
                    Some(y) => {
                        let _ = net.step_supervised(&x4, true, y, lr, lr);
                    }
                    None => {
                        let _ = net.step_supervised(&x4, false, 0, lr, lr);
                    }
                }
            }
            net.end_episode();
        }
        ret[2] = [
            eval_s5_subset(&net, s5, "c5", 30, sd),
            eval_s5_subset(&net, s5, "s3", 30, sd),
            eval_s5_subset(&net, s5, "a5", 20, sd),
            eval_s5_subset(&net, s5, "s5", 30, sd),
        ];
        stage_d_eff[2] = net.effective_dim() as f64;
        stage_r_pr[2] = net.spectral_rank_pr() as f64;
    }

    // Diagnostics right before S_5 begins
    let mut b01 = 0.0_f64;
    let mut b23 = 0.0_f64;
    for m in 0..net.frames {
        b01 += 0.5 * (net.betas[m * 4] + net.betas[m * 4 + 1]) as f64;
        b23 += 0.5 * (net.betas[m * 4 + 2] + net.betas[m * 4 + 3]) as f64;
    }
    let a5_betas_g01 = b01 / net.frames as f64;
    let a5_betas_g23 = b23 / net.frames as f64;
    let a5_mean_rms = net.rms_theta.iter().map(|&v| v as f64).sum::<f64>() / net.rms_theta.len() as f64;
    let seen_vis: Vec<f64> = net
        .proto_visits
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .map(|v| v as f64)
        .collect();
    let a5_mean_vis_seen = if seen_vis.is_empty() {
        0.0
    } else {
        seen_vis.iter().sum::<f64>() / seen_vis.len() as f64
    };

    // Stage 4: Full S_5 (12,000 eps, IDENTICAL RNG; continuous global LR continues without boundary reset!)
    let mut l6 = Vec::with_capacity(CKPTS.len());
    let mut l30 = Vec::with_capacity(CKPTS.len());
    let mut l100 = Vec::with_capacity(CKPTS.len());
    let mut l500 = Vec::with_capacity(CKPTS.len());
    let mut d_eff_traj = Vec::with_capacity(CKPTS.len());

    let record_ckpt = |n: &FractionalOdCore,
                       v6: &mut Vec<f64>,
                       v30: &mut Vec<f64>,
                       v100: &mut Vec<f64>,
                       v500: &mut Vec<f64>,
                       vd: &mut Vec<f64>| {
        v6.push(eval_s5_subset(n, s5, "s5", 6, sd));
        v30.push(eval_s5_subset(n, s5, "s5", 30, sd));
        v100.push(eval_s5_subset(n, s5, "s5", 100, sd));
        v500.push(eval_s5_subset(n, s5, "s5", 500, sd));
        vd.push(n.effective_dim() as f64);
    };

    record_ckpt(&net, &mut l6, &mut l30, &mut l100, &mut l500, &mut d_eff_traj);
    let mut rng_s5 = splitmix64(sd ^ 0x5555_00A1);
    for ep in 1..=12000usize {
        let ep0 = ep - 1;
        let len = 1 + (ep0 % 10);
        let (gs, ids) = s5.gen_word_subset(&mut rng_s5, &[0, 1, 2, 3], len);
        net.reset();
        // Continuous global LR (ZERO reset at Stage 4 boundary for Curriculum;
        // Scratch starts at global_ep = 0 with the exact same decay slope).
        let lr = global_lr(global_ep);
        global_ep += 1;
        for t in 0..len {
            x4.fill(0.0);
            x4[gs[t]] = 1.0;
            let _ = net.step_supervised(&x4, true, ids[t], lr, lr);
        }
        net.end_episode();
        if CKPTS.contains(&ep) {
            record_ckpt(&net, &mut l6, &mut l30, &mut l100, &mut l500, &mut d_eff_traj);
        }
    }

    ret[3] = [
        eval_s5_subset(&net, s5, "c5", 30, sd),
        eval_s5_subset(&net, s5, "s3", 30, sd),
        eval_s5_subset(&net, s5, "a5", 20, sd),
        eval_s5_subset(&net, s5, "s5", 30, sd),
    ];
    stage_d_eff[3] = net.effective_dim() as f64;
    stage_r_pr[3] = net.spectral_rank_pr() as f64;

    RunMetrics {
        l6,
        l30,
        l100,
        l500,
        d_eff_traj,
        ret,
        stage_d_eff,
        stage_r_pr,
        a5_betas_g01,
        a5_betas_g23,
        a5_mean_rms,
        a5_mean_vis_seen,
        total_revivals: net.plasticity_revivals,
    }
}

fn run_config(label: &str, s5: &S5Group, cfg: FractionalOdConfig, seeds: &[u64], with_curriculum: bool) {
    let results: Vec<RunMetrics> = thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&sd| sc.spawn(move || run_single(s5, cfg, sd, with_curriculum)))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    println!("\n--- {} ({} seeds) ---", label, seeds.len());
    if with_curriculum {
        let st_names = ["After C_5 (1k) ", "After S_3 (2.5k)", "After A_5 (5.5k)", "After S_5 (17.5k)"];
        for (si, sname) in st_names.iter().enumerate() {
            let mut r_m = [0.0_f64; 4];
            for c in 0..4 {
                let vals: Vec<f64> = results.iter().map(|r| r.ret[si][c]).collect();
                r_m[c] = mean_sd(&vals).0;
            }
            let (dm, ds) = mean_sd(&results.iter().map(|r| r.stage_d_eff[si]).collect::<Vec<_>>());
            let (rm, _) = mean_sd(&results.iter().map(|r| r.stage_r_pr[si]).collect::<Vec<_>>());
            println!(
                "  {} | Ret@L30: C5={:5.1}% S3={:5.1}% A5={:5.1}% S5={:5.1}% | d_eff={:.2}±{:.2} r_PR={:.2}",
                sname, r_m[0], r_m[1], r_m[2], r_m[3], dm, ds, rm
            );
        }
        let b01 = mean_sd(&results.iter().map(|r| r.a5_betas_g01).collect::<Vec<_>>()).0;
        let b23 = mean_sd(&results.iter().map(|r| r.a5_betas_g23).collect::<Vec<_>>()).0;
        let rms = mean_sd(&results.iter().map(|r| r.a5_mean_rms).collect::<Vec<_>>()).0;
        let vis = mean_sd(&results.iter().map(|r| r.a5_mean_vis_seen).collect::<Vec<_>>()).0;
        println!(
            "  Pre-S5 state   | beta(g0,g1)={:.3} beta(g2,g3)={:.3} | mean_rms={:.4} mean_seen_vis={:.1}",
            b01, b23, rms, vis
        );
    }

    println!("  S_5 Trajectory:");
    for (ci, &ep) in CKPTS.iter().enumerate() {
        let (m6, s6) = mean_sd(&results.iter().map(|r| r.l6[ci]).collect::<Vec<_>>());
        let (m30, s30) = mean_sd(&results.iter().map(|r| r.l30[ci]).collect::<Vec<_>>());
        let (m100, s100) = mean_sd(&results.iter().map(|r| r.l100[ci]).collect::<Vec<_>>());
        let (m500, s500) = mean_sd(&results.iter().map(|r| r.l500[ci]).collect::<Vec<_>>());
        let (md, sd_d) = mean_sd(&results.iter().map(|r| r.d_eff_traj[ci]).collect::<Vec<_>>());
        println!(
            "    ep={:5} | L=6: {:5.1}±{:4.1}% | L=30: {:5.1}±{:4.1}% | L=100: {:5.1}±{:4.1}% | L=500: {:5.1}±{:4.1}% | d_eff={:.2}±{:.2}",
            ep, m6, s6, m30, s30, m100, s100, m500, s500, md, sd_d
        );
    }
    let auc30: Vec<f64> = results
        .iter()
        .map(|r| r.l30.iter().sum::<f64>() / r.l30.len() as f64)
        .collect();
    let auc100: Vec<f64> = results
        .iter()
        .map(|r| r.l100.iter().sum::<f64>() / r.l100.len() as f64)
        .collect();
    let (ma30, sa30) = mean_sd(&auc30);
    let (ma100, sa100) = mean_sd(&auc100);
    let mean_l30_curve: Vec<f64> = (0..CKPTS.len())
        .map(|ci| mean_sd(&results.iter().map(|r| r.l30[ci]).collect::<Vec<_>>()).0)
        .collect();
    let ep50 = CKPTS
        .iter()
        .enumerate()
        .find(|&(ci, _)| mean_l30_curve[ci] >= 50.0)
        .map(|(_, &e)| format!("{}", e))
        .unwrap_or_else(|| "N/A".to_string());
    let ep80 = CKPTS
        .iter()
        .enumerate()
        .find(|&(ci, _)| mean_l30_curve[ci] >= 80.0)
        .map(|(_, &e)| format!("{}", e))
        .unwrap_or_else(|| "N/A".to_string());
    let rev_m = results.iter().map(|r| r.total_revivals as f64).sum::<f64>() / results.len() as f64;
    println!(
        "  Summary | AUC@L30={:.1}±{:.1}% | AUC@L100={:.1}±{:.1}% | ep>=50%: {} | ep>=80%: {} | revivals={:.1}",
        ma30, sa30, ma100, sa100, ep50, ep80, rev_m
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut n_seeds = 5usize;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--seeds" && i + 1 < args.len() {
            n_seeds = args[i + 1].parse().unwrap_or(5);
            i += 2;
        } else {
            i += 1;
        }
    }
    let seeds: Vec<u64> = (1..=(n_seeds as u64)).collect();
    let s5 = S5Group::new();
    let t0 = Instant::now();

    println!("==========================================================================================");
    println!(" M2 FractionalOdCore — Continual Group Curriculum (C_5 -> S_3 -> A_5 -> S_5) vs Scratch");
    println!(" Seeds: 1..={} | Zero Oracles | Zero Memory/Weight/Optimizer Wipe", n_seeds);
    println!("==========================================================================================");

    let cfg_givens_off = FractionalOdConfig::bottom_up();
    let mut cfg_givens_on = cfg_givens_off;
    cfg_givens_on.enable_plasticity_revival = true;

    let mut cfg_quat_off = FractionalOdConfig::bottom_up();
    cfg_quat_off.enable_quat_retraction = true;
    let mut cfg_quat_on = cfg_quat_off;
    cfg_quat_on.enable_plasticity_revival = true;

    run_config("1) Givens — Cold S_5 Scratch (revival=OFF)", &s5, cfg_givens_off, &seeds, false);
    run_config("2) Givens — Curriculum (revival=OFF)", &s5, cfg_givens_off, &seeds, true);
    run_config("3) Givens — Curriculum (revival=ON) ", &s5, cfg_givens_on, &seeds, true);
    run_config("4) S^3 Quat — Cold S_5 Scratch (revival=OFF)", &s5, cfg_quat_off, &seeds, false);
    run_config("5) S^3 Quat — Cold S_5 Scratch (revival=ON) ", &s5, cfg_quat_on, &seeds, false);
    run_config("6) S^3 Quat — Curriculum (revival=OFF)", &s5, cfg_quat_off, &seeds, true);
    run_config("7) S^3 Quat — Curriculum (revival=ON) ", &s5, cfg_quat_on, &seeds, true);

    println!("\nTotal elapsed: {:.2}s", t0.elapsed().as_secs_f64());
}
