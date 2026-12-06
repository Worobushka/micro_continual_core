// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! MicroContinualCore v0.6.0 Phase M2-A Forensic Benchmark:
//! - Part 1: Suite D Core Ladder (`C_5`, `A_5`, `S_5 12k`, `S_5 24k`, `Label-Shuffle`, optional `--s6`)
//!           comparing `v0.5.1 AdaptiveOrthogonalRtrl` vs `v0.6.0 M2 FractionalOdCore`;
//! - Part 2: 7-Group Blind OOD Suite (`D_5`, `A_4`, `S_4`, `C_7`, `C_9`, `D_7`, `Q_8`) — ZERO oracles;
//! - Part 3: Disentangled Single-Flag LOO Ablation:
//!           * `Bottom-up` vs `Top-down` ("child model") + rotation-invariant `r_PR(C)` rotated-subspace audit
//!           * `enable_cycle_consistency` ON vs OFF (`C_7`, `C_9`, `D_7`, `Q_8`, `A_5`, `S_5`)
//!           * `enable_proto_regen` ON vs OFF (eval-only high-margin snapping)
//!           * `enable_quat_retraction` ON vs OFF (`A_4`, `A_5`, `S_4`, `Q_8`, `S_5`: mean, seed std, µs/step)
//!           * Bit-30 State+Weight SEU self-healing check (`any_nan = false`).
//!
//! Usage:
//!   cargo run --release --bin bench_m2_fractional
//!   cargo run --release --bin bench_m2_fractional -- --seeds 10 --s6

use std::thread;
use std::time::Instant;

use micro_continual_core::math::splitmix64;
use micro_continual_core::{
    FaultInjectable, FractionalOdConfig, FractionalOdCore, SeuTarget,
};

fn mean_sd(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let m = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 {
        return (m, 0.0);
    }
    let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / ((vals.len() - 1) as f64);
    (m, var.sqrt())
}

#[derive(Clone)]
struct FiniteGroup {
    name: &'static str,
    d_min: usize,
    num_elems: usize,
    mul_gen: Vec<Vec<usize>>,
    ident_id: usize,
}

impl FiniteGroup {
    fn compose(a: &[u8], b: &[u8]) -> Vec<u8> {
        b.iter().map(|&idx| a[idx as usize]).collect()
    }

    fn is_even(p: &[u8]) -> bool {
        let mut inv = 0usize;
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                if p[i] > p[j] {
                    inv += 1;
                }
            }
        }
        (inv % 2) == 0
    }

    fn build_perm(name: &'static str, d_min: usize, n: usize, only_even: bool, gens: &[Vec<u8>]) -> Self {
        let mut perms: Vec<Vec<u8>> = Vec::new();
        let mut cur: Vec<u8> = (0..(n as u8)).collect();
        fn heap_perm(k: usize, arr: &mut Vec<u8>, only_even: bool, out: &mut Vec<Vec<u8>>) {
            if k == 1 {
                if !only_even || FiniteGroup::is_even(arr) {
                    out.push(arr.clone());
                }
                return;
            }
            heap_perm(k - 1, arr, only_even, out);
            for i in 0..(k - 1) {
                if (k % 2) == 0 {
                    arr.swap(i, k - 1);
                } else {
                    arr.swap(0, k - 1);
                }
                heap_perm(k - 1, arr, only_even, out);
            }
        }
        heap_perm(n, &mut cur, only_even, &mut perms);
        perms.sort();

        let ident_vec: Vec<u8> = (0..(n as u8)).collect();
        let ident_id = perms.binary_search(&ident_vec).unwrap();
        let mut mul_gen = Vec::with_capacity(gens.len());
        for g in gens {
            let mut row = Vec::with_capacity(perms.len());
            for p in &perms {
                let prod = Self::compose(p, g);
                row.push(perms.binary_search(&prod).unwrap());
            }
            mul_gen.push(row);
        }
        Self {
            name,
            d_min,
            num_elems: perms.len(),
            mul_gen,
            ident_id,
        }
    }

    fn cyclic(name: &'static str, n: usize) -> Self {
        let mut g_plus = vec![0usize; n];
        let mut g_minus = vec![0usize; n];
        for s in 0..n {
            g_plus[s] = (s + 1) % n;
            g_minus[s] = (s + n - 1) % n;
        }
        Self {
            name,
            d_min: 2,
            num_elems: n,
            mul_gen: vec![g_plus, g_minus],
            ident_id: 0,
        }
    }

    /// Dihedral group D_n (order 2n, O(2) with reflections): state = (rot in 0..n, flip in 0..2) -> id = flip*n + rot.
    /// Generators: g0 = rotation r (+1 mod n), g1 = reflection s (s^2 = e, r*s = s*r^{-1}).
    fn dihedral(name: &'static str, n: usize) -> Self {
        let sz = 2 * n;
        let mut g_r = vec![0usize; sz];
        let mut g_s = vec![0usize; sz];
        for flip in 0..2usize {
            for rot in 0..n {
                let id = flip * n + rot;
                // Right-multiply by r: (s^flip r^rot) * r = s^flip r^{(rot+1)%n}
                g_r[id] = flip * n + ((rot + 1) % n);
                // Right-multiply by s: (s^flip r^rot) * s = s^{flip^1} r^{(-rot) mod n}
                g_s[id] = (flip ^ 1) * n + ((n - rot) % n);
            }
        }
        Self {
            name,
            d_min: 2,
            num_elems: sz,
            mul_gen: vec![g_r, g_s],
            ident_id: 0,
        }
    }

    /// Quaternion group Q_8 (order 8, non-Abelian, minimal faithful real orthogonal irrep d_min = 4 in SO(4)!).
    /// Elements: 0:+1, 1:-1, 2:+i, 3:-i, 4:+j, 5:-j, 6:+k, 7:-k. Generators: g0 = i, g1 = j.
    fn q8() -> Self {
        Self {
            name: "Q_8",
            d_min: 4,
            num_elems: 8,
            mul_gen: vec![
                // Right-multiply by i: (+1)i=+i, (-1)i=-i, (+i)i=-1, (-i)i=+1, (+j)i=-k, (-j)i=+k, (+k)i=+j, (-k)i=-j
                vec![2, 3, 1, 0, 7, 6, 4, 5],
                // Right-multiply by j: (+1)j=+j, (-1)j=-j, (+i)j=+k, (-i)j=-k, (+j)j=-1, (-j)j=+1, (+k)j=-i, (-k)j=+i
                vec![4, 5, 6, 7, 1, 0, 3, 2],
            ],
            ident_id: 0,
        }
    }

    fn c5() -> Self { Self::cyclic("C_5", 5) }
    fn c7() -> Self { Self::cyclic("C_7", 7) }
    fn c9() -> Self { Self::cyclic("C_9", 9) }
    fn d5() -> Self { Self::dihedral("D_5", 5) }
    fn d7() -> Self { Self::dihedral("D_7", 7) }

    fn a4() -> Self {
        Self::build_perm("A_4", 3, 4, true, &[vec![1, 2, 0, 3], vec![0, 2, 3, 1]])
    }

    fn s4() -> Self {
        Self::build_perm(
            "S_4",
            3,
            4,
            false,
            &[vec![1, 0, 2, 3], vec![0, 2, 1, 3], vec![1, 2, 3, 0], vec![3, 0, 1, 2]],
        )
    }

    fn a5() -> Self {
        Self::build_perm(
            "A_5",
            3,
            5,
            true,
            &[
                vec![1, 2, 0, 3, 4],
                vec![2, 0, 1, 3, 4],
                vec![1, 2, 3, 4, 0],
                vec![4, 0, 1, 2, 3],
            ],
        )
    }

    fn s5() -> Self {
        Self::build_perm(
            "S_5",
            4,
            5,
            false,
            &[
                vec![1, 0, 2, 3, 4],
                vec![0, 2, 1, 3, 4],
                vec![1, 2, 3, 4, 0],
                vec![4, 0, 1, 2, 3],
            ],
        )
    }

    fn s6() -> Self {
        let g = Self::build_perm(
            "S_6",
            5,
            6,
            false,
            &[
                vec![1, 0, 2, 3, 4, 5],
                vec![5, 1, 2, 3, 4, 0],
                vec![1, 2, 3, 4, 0, 5],
                vec![4, 0, 1, 2, 3, 5],
            ],
        );
        assert_eq!(g.num_elems, 720);
        g
    }

    fn gen_word(&self, rng: &mut u64, len: usize) -> (Vec<usize>, Vec<usize>) {
        let mut gs = Vec::with_capacity(len);
        let mut st_ids = Vec::with_capacity(len);
        let mut cur = self.ident_id;
        let ng = self.mul_gen.len();
        for _ in 0..len {
            *rng = splitmix64(*rng);
            let g = ((*rng >> 16) as usize) % ng;
            cur = self.mul_gen[g][cur];
            gs.push(g);
            st_ids.push(cur);
        }
        (gs, st_ids)
    }
}

struct SeedResult {
    accs: Vec<f64>,
    d_eff: f64,
    r_pr: f64,
    ram_bytes: usize,
    us_per_step: f64,
}

fn frozen_integer_cfg(d_target: usize) -> FractionalOdConfig {
    let mut cfg = FractionalOdConfig::bottom_up();
    cfg.max_dim = d_target.clamp(2, 6);
    cfg.freeze_gates = true;
    cfg.init_u = if d_target > 2 { 1.0 } else { 0.0 };
    cfg
}

fn eval_fractional(
    group: &FiniteGroup,
    frames: usize,
    train_eps: usize,
    max_train_len: usize,
    dec_k: f32,
    eval_lens: &[usize],
    seed: u64,
    shuffle_labels: bool,
    cfg: FractionalOdConfig,
) -> SeedResult {
    let ng = group.mul_gen.len();
    let nc = group.num_elems;
    let mut net = FractionalOdCore::new(frames, ng, nc, seed, cfg);
    let mut rng = splitmix64(seed ^ 0xAD0D_5600_7200);
    let mut x = vec![0.0_f32; ng];

    let t0 = Instant::now();
    let mut total_steps = 0usize;
    for ep in 0..train_eps {
        let len = 1 + (ep % max_train_len);
        let (gs, st_ids) = group.gen_word(&mut rng, len);
        net.reset();
        let dec = 1.0_f32 / (1.0 + dec_k * (ep as f32) / (train_eps as f32));
        for t in 0..len {
            x.fill(0.0);
            x[gs[t]] = 1.0;
            let y = if shuffle_labels {
                rng = splitmix64(rng);
                ((rng >> 16) as usize) % nc
            } else {
                st_ids[t]
            };
            let _ = net.step_supervised(&x, true, y, 0.025 * dec, 0.025 * dec);
            total_steps += 1;
        }
        net.end_episode();
    }
    let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / (total_steps.max(1) as f64);

    let onehot: Vec<Vec<f32>> = (0..ng)
        .map(|g| {
            let mut v = vec![0.0_f32; ng];
            v[g] = 1.0;
            v
        })
        .collect();

    let eval_eps = 200usize;
    let mut accs = Vec::with_capacity(eval_lens.len());
    for &el in eval_lens {
        let mut hits = 0usize;
        let mut ev_rng = splitmix64(seed.wrapping_mul(100_003) ^ (el as u64));
        for _ in 0..eval_eps {
            let (gs, st_ids) = group.gen_word(&mut ev_rng, el);
            let refs: Vec<&[f32]> = gs.iter().map(|&g| onehot[g].as_slice()).collect();
            let pred = net.predict_k_ahead_readonly(&refs);
            if pred == st_ids[el - 1] {
                hits += 1;
            }
        }
        accs.push((hits as f64) * 100.0 / (eval_eps as f64));
    }

    // Exact rotation-invariant orbit spectral rank r_PR(C) on 60 fresh L=30 trajectories
    let mut pr_rng = splitmix64(seed ^ 0x9999_1111);
    let words: Vec<Vec<usize>> = (0..60).map(|_| group.gen_word(&mut pr_rng, 30).0).collect();
    let ref_vecs: Vec<Vec<&[f32]>> = words
        .iter()
        .map(|gs| gs.iter().map(|&g| onehot[g].as_slice()).collect())
        .collect();
    let seq_slices: Vec<&[&[f32]]> = ref_vecs.iter().map(|v| v.as_slice()).collect();
    let r_pr = net.measure_orbit_r_pr_readonly(&seq_slices) as f64;

    SeedResult {
        accs,
        d_eff: net.effective_dim() as f64,
        r_pr,
        ram_bytes: net.memory_footprint_bytes(),
        us_per_step,
    }
}

fn run_parallel<F>(seeds: &[u64], f: F) -> Vec<SeedResult>
where
    F: Fn(u64) -> SeedResult + Sync,
{
    thread::scope(|s| {
        seeds
            .iter()
            .map(|&sd| {
                let fref = &f;
                s.spawn(move || fref(sd))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    })
}

fn print_row(label: &str, d_min: usize, res: &[SeedResult]) {
    let ds: Vec<f64> = res.iter().map(|r| r.d_eff).collect();
    let prs: Vec<f64> = res.iter().map(|r| r.r_pr).collect();
    let us: Vec<f64> = res.iter().map(|r| r.us_per_step).collect();
    let (dm, dsd) = mean_sd(&ds);
    let (prm, _) = mean_sd(&prs);
    let (um, _) = mean_sd(&us);
    let ram_kb = res[0].ram_bytes as f64 / 1024.0;
    let n_lens = res[0].accs.len();
    let mut acc_parts = Vec::with_capacity(n_lens);
    for li in 0..n_lens {
        let vals: Vec<f64> = res.iter().map(|r| r.accs[li]).collect();
        let (m, sd) = mean_sd(&vals);
        if li == 2 || li == n_lens - 1 {
            acc_parts.push(format!("{:5.1}±{:4.1}", m, sd));
        } else {
            acc_parts.push(format!("{:5.1}", m));
        }
    }
    println!(
        "  {:<30} (d*={}) | d={:.2}±{:.2} rPR={:.2} | {:5.1}KB {:4.1}us | [6,12,30±sd,100,250,500±sd]: {}",
        label,
        d_min,
        dm,
        dsd,
        prm,
        ram_kb,
        um,
        acc_parts.join(" | ")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut n_seeds = 5usize;
    let mut run_s6 = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" if i + 1 < args.len() => {
                n_seeds = args[i + 1].parse().unwrap_or(5);
                i += 1;
            }
            "--s6" => run_s6 = true,
            _ => {}
        }
        i += 1;
    }

    let seeds: Vec<u64> = (1..=(n_seeds as u64)).collect();
    let lens = &[6usize, 12, 30, 100, 250, 500];
    let t0 = Instant::now();

    let c5 = FiniteGroup::c5();
    let a5 = FiniteGroup::a5();
    let s5 = FiniteGroup::s5();
    let d5 = FiniteGroup::d5();
    let a4 = FiniteGroup::a4();
    let s4 = FiniteGroup::s4();
    let c7 = FiniteGroup::c7();
    let c9 = FiniteGroup::c9();
    let d7 = FiniteGroup::d7();
    let q8 = FiniteGroup::q8();

    let cfg_bu = FractionalOdConfig::bottom_up();
    let mut cfg_bu_q = FractionalOdConfig::bottom_up();
    cfg_bu_q.enable_quat_retraction = true;
    let cfg_td = FractionalOdConfig::top_down();

    println!("==========================================================================================================");
    println!("  MicroContinualCore v0.6.0 Phase M2-A — Fractional-d, Zero-Oracle Cycle-Consistency & S^3 Quat Retraction");
    println!("  Seeds = {} | Zero Oracles | All M2 Primitives Independently Flag-Gated", n_seeds);
    println!("==========================================================================================================\n");

    println!("[PART 1] Suite D Core Ladder: Frozen Integer Control vs M2 Bottom-Up / S^3 Quat / Top-Down");
    for (g, eps, shuf, tag) in [
        (&s5, 12_000usize, true, "Label-Shuffle (S_5, 12k)"),
        (&c5, 2_500usize, false, "C_5 (5 cls, 2.5k)"),
        (&a5, 6_000usize, false, "A_5 (60 cls, 6k)"),
        (&s5, 12_000usize, false, "S_5 (120 cls, 12k)"),
        (&s5, 24_000usize, false, "S_5 (120 cls, 24k runout)"),
    ] {
        println!("\n--- {} ---", tag);
        let cfg_frz = frozen_integer_cfg(g.d_min);
        let frz = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, shuf, cfg_frz));
        let bu = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, shuf, cfg_bu));
        let buq = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, shuf, cfg_bu_q));
        print_row("Frozen Integer d=d_min (Ctrl)", g.d_min, &frz);
        print_row("M2 Fractional BU (Givens)", g.d_min, &bu);
        print_row("M2 Fractional BU (S^3 Quat)", g.d_min, &buq);
        if shuf || g.name == "C_5" || g.name == "A_5" || (g.name == "S_5" && eps == 12_000) {
            let td = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, shuf, cfg_td));
            print_row("M2 Fractional TD (Child)", g.d_min, &td);
        }
    }

    if run_s6 {
        let s6 = FiniteGroup::s6();
        println!("\n--- S_6 (720 cls, 48k, max_len=24) ---");
        let bu = run_parallel(&seeds, |sd| eval_fractional(&s6, 2, 48_000, 24, 5.0, lens, sd, false, cfg_bu));
        print_row("M2 Fractional BU (Givens)", s6.d_min, &bu);
    }

    println!("\n[PART 2] Blind OOD Finite-Group Suite (7 Unseen Groups: D_5, A_4, S_4, C_7, C_9, D_7, Q_8)");
    for (g, eps) in [
        (&d5, 3_000usize),
        (&a4, 4_000usize),
        (&s4, 6_000usize),
        (&c7, 3_000usize),
        (&c9, 4_000usize),
        (&d7, 4_000usize),
        (&q8, 4_000usize),
    ] {
        println!("\n--- Blind OOD: {} (ord={}, gen={}, d_min={}) ---", g.name, g.num_elems, g.mul_gen.len(), g.d_min);
        let cfg_frz = frozen_integer_cfg(g.d_min);
        let frz = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_frz));
        let bu = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_bu));
        let buq = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_bu_q));
        print_row("Frozen Integer d=d_min (Ctrl)", g.d_min, &frz);
        print_row("M2 Fractional BU (Givens)", g.d_min, &bu);
        print_row("M2 Fractional BU (S^3 Quat)", g.d_min, &buq);
    }

    println!("\n[PART 3] Disentangled Single-Flag LOO Ablation (Cycle-Consistency & Proto-Regen)");
    let mut cfg_no_cyc = cfg_bu;
    cfg_no_cyc.enable_cycle_consistency = false;
    let mut cfg_regen = cfg_bu;
    cfg_regen.enable_proto_regen = true;
    for (g, eps) in [(&c7, 3_000usize), (&c9, 4_000usize), (&q8, 4_000usize), (&a5, 6_000usize), (&s5, 12_000usize)] {
        println!("\n--- LOO Ablation: {} ---", g.name);
        let nocyc = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_no_cyc));
        let cyc = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_bu));
        let regen = run_parallel(&seeds, |sd| eval_fractional(g, 2, eps, 10, 5.0, lens, sd, false, cfg_regen));
        print_row("LOO: cycle_consistency=OFF", g.d_min, &nocyc);
        print_row("LOO: cycle_consistency=ON", g.d_min, &cyc);
        print_row("LOO: +proto_regen=ON (eval)", g.d_min, &regen);
    }

    // Part 4: Bit-30 State+Weight SEU check on FractionalOdCore (Givens & S^3 Quat)
    println!("\n[PART 4] Bit-30 State+Weight SEU Check (FractionalOdCore Givens & S^3 Quat)");
    for (label, c) in [("Givens", cfg_bu), ("S^3 Quat", cfg_bu_q)] {
        let mut net = FractionalOdCore::new(2, 4, 120, 42, c);
        net.reset();
        let mut any_nan = false;
        let mut total_scrubbed = 0u64;
        for step in 0..200usize {
            let mut x = [0.0_f32; 4];
            x[step % 4] = 1.0;
            if step % 20 == 10 {
                // C5 fix: inject Bit-30 SEU, step LIVE through the fault first, then scrub and verify!
                net.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: 0, slot_idx: 0 });
                let _ = net.step_supervised(&x, true, step % 120, 0.025, 0.025);
                total_scrubbed += net.scrub_all_seu();
            } else {
                let _ = net.step_supervised(&x, true, step % 120, 0.025, 0.025);
            }
            if !net.effective_dim().is_finite() || !net.spectral_rank_pr().is_finite() {
                any_nan = true;
            }
        }
        // Verify zero residual NaNs after scrub across states, weights, and read-only inference
        let x0 = [1.0_f32, 0.0, 0.0, 0.0];
        let pred = net.predict_k_ahead_readonly(&[&x0[..]]);
        let state_nan = net.state.iter().any(|fr| fr.iter().any(|col| col.iter().any(|v| !v.is_finite())));
        let proto_nan = net.proto.iter().any(|p| p.iter().any(|v| !v.is_finite()));
        if pred >= 120 || state_nan || proto_nan {
            any_nan = true;
        }
        println!(
            "  {:<12}: scrubbed_faults={} | d_eff={:.2} | r_PR={:.2} | any_nan={}",
            label,
            total_scrubbed,
            net.effective_dim(),
            net.spectral_rank_pr(),
            any_nan
        );
        assert!(!any_nan && total_scrubbed > 0);
    }

    println!("\nM2-A Forensic Benchmark completed in {:.2}s.", t0.elapsed().as_secs_f64());
}
