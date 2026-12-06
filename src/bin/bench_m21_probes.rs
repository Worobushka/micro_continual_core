// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Phase M2.1 Honest Scientific Probe & LOO Ablation (`v0.6.0`):
//! Strictly evaluates two decoupled experimental ideas against `OneConfig` baseline:
//!   - Track A (`enable_thought_loop`): K=2 Closed-Loop Cross-Rotor Cayley Thought Step
//!     (no extra lambda decay, orthogonal Cayley twist -> 2nd P1 J-XOR/Cross3D pass).
//!   - Track B (`enable_bank_blending`): Cross-Bank Soft Blending / Resonance
//!     (read-only sleeping banks, signed bounded gain `alpha(u) = 2*sat(0.5*u) in (-2, 2)`,
//!      separate actor/reg resonance scalars for policy inversion & compositional transfer).
//!
//! No-placebo discipline: report raw multi-seed metrics, RAM delta, latency, AND
//! negative-control (orthogonal task) interference honestly.
//!
//! Run:
//!   cargo run --release --bin bench_m21_probes

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;
use std::time::Instant;

use micro_continual_core::math::{rand_signed_f32, rand_unit_f32, splitmix64};
use micro_continual_core::modular::heads::blend_alpha_and_deriv;
use micro_continual_core::{DynamicEngine, EngineConfig};

const CMAPSS_RUL_MAX: f32 = 125.0;
const CMAPSS_CRIT_RUL: f32 = 30.0;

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

#[derive(Clone, Copy)]
struct ProbeVariant {
    name: &'static str,
    thought_loop: bool,
    tl_rank: usize,
    bank_blending: bool,
}

impl ProbeVariant {
    fn make_cfg(&self, num_classes: usize, raw_in_dim: usize, seed: u64) -> EngineConfig {
        let mut cfg = EngineConfig::one_config(num_classes, raw_in_dim, seed);
        cfg.backbone.enable_thought_loop = self.thought_loop;
        cfg.backbone.thought_loop_rank = self.tl_rank;
        cfg.head.enable_bank_blending = self.bank_blending;
        cfg
    }
}

// ============================================================================
// Data Loaders (Matched to `bench_m1_parity.rs` / `bench_m2b_streams.rs`)
// ============================================================================

fn try_load_elec2_data() -> Option<Vec<(Vec<f32>, usize)>> {
    let candidates = [
        "electricity-normalized.arff",
        "../micro_continual_core/electricity-normalized.arff",
        "electricity.csv",
        "elecNormNew.csv",
    ];
    for p in candidates {
        if let Ok(text) = std::fs::read_to_string(Path::new(p)) {
            let mut out = Vec::new();
            let is_arff = p.ends_with(".arff") || text.contains("@relation");
            let mut in_data = !is_arff;
            for (li, line) in text.lines().enumerate() {
                let tr = line.trim();
                if tr.is_empty() || tr.starts_with('%') {
                    continue;
                }
                if is_arff && !in_data {
                    if tr.eq_ignore_ascii_case("@data") {
                        in_data = true;
                    }
                    continue;
                }
                if !is_arff && li == 0 && tr.chars().any(|c| c.is_alphabetic()) {
                    continue;
                }
                let cols: Vec<&str> = tr.split(',').collect();
                if cols.len() < 4 {
                    continue;
                }
                let mut feats = Vec::with_capacity(cols.len() - 1);
                let mut ok = true;
                for &c in &cols[..cols.len() - 1] {
                    let clean = c.trim().trim_matches('\'').trim_matches('"');
                    if let Ok(v) = clean.parse::<f32>() {
                        feats.push(v);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok || feats.is_empty() {
                    continue;
                }
                let lbl = cols[cols.len() - 1]
                    .trim()
                    .trim_matches('\'')
                    .trim_matches('"')
                    .to_ascii_lowercase();
                let y = if lbl == "up" || lbl == "1" || lbl == "true" { 1 } else { 0 };
                out.push((feats, y));
            }
            if out.len() >= 1000 {
                return Some(out);
            }
        }
    }
    None
}

fn augment_elec2_yprev(data: &[(Vec<f32>, usize)]) -> Vec<(Vec<f32>, usize)> {
    let mut out = Vec::with_capacity(data.len());
    let mut py = 0.0_f32;
    for (x, y) in data {
        let mut aug = Vec::with_capacity(x.len() + 1);
        aug.extend_from_slice(x);
        aug.push(py);
        out.push((aug, *y));
        py = if *y == 1 { 1.0 } else { -1.0 };
    }
    out
}

#[derive(Clone)]
struct CmapssUnit {
    feats: Vec<Vec<f32>>,
    true_rul: Vec<f32>,
    end_rul: f32,
}

struct CmapssData {
    in_dim: usize,
    train: Vec<CmapssUnit>,
    test: Vec<CmapssUnit>,
}

fn find_cmapss_dir() -> Option<std::path::PathBuf> {
    let candidates = [
        "CMAPSSData",
        "../CMAPSSData",
        "../micro_continual_core/CMAPSSData",
        "data/CMAPSSData",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.join("train_FD001.txt").exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn load_cmapss_causal(dir: &Path, name: &'static str, multi_regime: bool) -> CmapssData {
    let parse_rows = |p: &Path| -> Vec<(usize, usize, [f32; 3], [f32; 21])> {
        let f = File::open(p).unwrap_or_else(|e| panic!("Cannot open {}: {e}", p.display()));
        let mut rows = Vec::new();
        for l in BufReader::new(f).lines().map_while(Result::ok) {
            let parts: Vec<&str> = l.split_whitespace().collect();
            if parts.len() < 26 {
                continue;
            }
            let uid: usize = parts[0].parse().unwrap();
            let cyc: usize = parts[1].parse().unwrap();
            let mut ops = [0.0_f32; 3];
            let mut sns = [0.0_f32; 21];
            for i in 0..3 { ops[i] = parts[2 + i].parse().unwrap(); }
            for i in 0..21 { sns[i] = parts[5 + i].parse().unwrap(); }
            rows.push((uid, cyc, ops, sns));
        }
        rows
    };
    let tr_rows = parse_rows(&dir.join(format!("train_{name}.txt")));
    let te_rows = parse_rows(&dir.join(format!("test_{name}.txt")));
    let ruls: Vec<f32> = std::fs::read_to_string(dir.join(format!("RUL_{name}.txt")))
        .unwrap()
        .lines()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<f32>().unwrap())
        .collect();

    let n = tr_rows.len().max(1) as f64;
    let (centroids, op_mean, op_std, s_mean, s_std) = if !multi_regime {
        let mut sm = [0.0_f64; 21];
        let mut sv = [0.0_f64; 21];
        for &(_, _, _, sns) in &tr_rows {
            for j in 0..21 { sm[j] += sns[j] as f64; }
        }
        for m in &mut sm { *m /= n; }
        for &(_, _, _, sns) in &tr_rows {
            for j in 0..21 { let d = sns[j] as f64 - sm[j]; sv[j] += d * d; }
        }
        let mut sd = [0.0_f64; 21];
        for j in 0..21 { sd[j] = (sv[j] / n).sqrt(); }
        (vec![[0.0_f64; 3]], [0.0_f64; 3], [1.0_f64; 3], vec![sm], vec![sd])
    } else {
        let mut om = [0.0_f64; 3];
        let mut ov = [0.0_f64; 3];
        for &(_, _, ops, _) in &tr_rows { for j in 0..3 { om[j] += ops[j] as f64; } }
        for m in &mut om { *m /= n; }
        for &(_, _, ops, _) in &tr_rows { for j in 0..3 { let d = ops[j] as f64 - om[j]; ov[j] += d * d; } }
        let mut os = [1.0_f64; 3];
        for j in 0..3 { os[j] = (ov[j] / n).sqrt().max(1e-6); }
        let norm_ops: Vec<[f64; 3]> = tr_rows.iter().map(|&(_, _, ops, _)| [
            (ops[0] as f64 - om[0]) / os[0],
            (ops[1] as f64 - om[1]) / os[1],
            (ops[2] as f64 - om[2]) / os[2],
        ]).collect();
        let k = 6usize;
        let mut ctr = Vec::with_capacity(k);
        ctr.push(norm_ops[0]);
        for _ in 1..k {
            let mut best_i = 0; let mut best_d = -1.0_f64;
            for (idx, p) in norm_ops.iter().enumerate() {
                let mut md = f64::INFINITY;
                for c in &ctr {
                    let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    if d < md { md = d; }
                }
                if md > best_d { best_d = md; best_i = idx; }
            }
            ctr.push(norm_ops[best_i]);
        }
        for _ in 0..25 {
            let mut sums = vec![[0.0_f64; 3]; k];
            let mut cnts = vec![0usize; k];
            for p in &norm_ops {
                let mut bi = 0; let mut bd = f64::INFINITY;
                for (ci, c) in ctr.iter().enumerate() {
                    let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    if d < bd { bd = d; bi = ci; }
                }
                for j in 0..3 { sums[bi][j] += p[j]; }
                cnts[bi] += 1;
            }
            for ci in 0..k {
                if cnts[ci] > 0 {
                    for j in 0..3 { ctr[ci][j] = sums[ci][j] / cnts[ci] as f64; }
                }
            }
        }
        // Deterministically sort centroids and recompute final assignments after last update (H7.4)
        ctr.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        let mut assign = vec![0usize; tr_rows.len()];
        for (idx, p) in norm_ops.iter().enumerate() {
            let mut bi = 0; let mut bd = f64::INFINITY;
            for (ci, c) in ctr.iter().enumerate() {
                let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                if d < bd { bd = d; bi = ci; }
            }
            assign[idx] = bi;
        }
        let mut sm = vec![[0.0_f64; 21]; k];
        let mut sc = vec![0usize; k];
        for (idx, &(_, _, _, sns)) in tr_rows.iter().enumerate() {
            let ci = assign[idx]; sc[ci] += 1;
            for j in 0..21 { sm[ci][j] += sns[j] as f64; }
        }
        for ci in 0..k { for j in 0..21 { sm[ci][j] /= sc[ci].max(1) as f64; } }
        let mut sv = vec![[0.0_f64; 21]; k];
        for (idx, &(_, _, _, sns)) in tr_rows.iter().enumerate() {
            let ci = assign[idx];
            for j in 0..21 { let d = sns[j] as f64 - sm[ci][j]; sv[ci][j] += d * d; }
        }
        let mut ssd = vec![[0.0_f64; 21]; k];
        for ci in 0..k { for j in 0..21 { ssd[ci][j] = (sv[ci][j] / sc[ci].max(1) as f64).sqrt(); } }
        (ctr, om, os, sm, ssd)
    };

    let xform = |ops: &[f32; 3], sns: &[f32; 21]| -> Vec<f32> {
        let reg = if centroids.len() <= 1 {
            0
        } else {
            let p = [(ops[0] as f64 - op_mean[0]) / op_std[0], (ops[1] as f64 - op_mean[1]) / op_std[1], (ops[2] as f64 - op_mean[2]) / op_std[2]];
            let mut bi = 0; let mut bd = f64::INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                if d < bd { bd = d; bi = ci; }
            }
            bi
        };
        (0..21).map(|j| {
            let st = s_std[reg][j];
            if st < 1e-6 { 0.0 } else { ((sns[j] as f64 - s_mean[reg][j]) / st) as f32 }
        }).collect()
    };

    let build_units = |rows: &[(usize, usize, [f32; 3], [f32; 21])], ruls_opt: Option<&[f32]>| -> Vec<CmapssUnit> {
        let max_u = rows.iter().map(|r| r.0).max().unwrap_or(0);
        let mut by_u = vec![Vec::new(); max_u + 1];
        for r in rows { by_u[r.0].push(r); }
        let mut out = Vec::new();
        for u in 1..=max_u {
            if by_u[u].is_empty() { continue; }
            by_u[u].sort_by_key(|r| r.1);
            let max_c = by_u[u].last().unwrap().1;
            let er = ruls_opt.map_or(0.0, |v| v[u - 1]);
            let feats = by_u[u].iter().map(|r| xform(&r.2, &r.3)).collect();
            let tr = by_u[u].iter().map(|r| (er + (max_c - r.1) as f32).min(CMAPSS_RUL_MAX)).collect();
            out.push(CmapssUnit { feats, true_rul: tr, end_rul: er.min(CMAPSS_RUL_MAX) });
        }
        out
    };

    CmapssData {
        in_dim: 21,
        train: build_units(&tr_rows, None),
        test: build_units(&te_rows, Some(&ruls)),
    }
}

// ============================================================================
// Environments
// ============================================================================

struct CartPoleSim { x: f32, xdot: f32, theta: f32, theta_dot: f32, steps: usize }
impl CartPoleSim {
    fn new(rng: &mut u64) -> Self {
        Self {
            x: rand_signed_f32(rng) * 0.04,
            xdot: rand_signed_f32(rng) * 0.04,
            theta: rand_signed_f32(rng) * 0.04,
            theta_dot: rand_signed_f32(rng) * 0.04,
            steps: 0,
        }
    }
    fn obs(&self) -> [f32; 2] { [self.x / 2.4, self.theta / 0.2095] }
    fn step(&mut self, action: usize, flipped: bool) -> bool {
        let (g, mc, mp, l, tau) = (9.8_f32, 1.0_f32, 0.1_f32, 0.5_f32, 0.02_f32);
        let mt = mc + mp; let mpl = mp * l;
        let force = 10.0 * if flipped { if action == 1 { -1.0 } else { 1.0 } } else if action == 1 { 1.0 } else { -1.0 };
        let (ct, st) = (self.theta.cos(), self.theta.sin());
        let tmp = (force + mpl * self.theta_dot * self.theta_dot * st) / mt;
        let th_acc = (g * st - ct * tmp) / (l * (4.0 / 3.0 - mp * ct * ct / mt));
        let x_acc = tmp - mpl * th_acc * ct / mt;
        self.x += tau * self.xdot; self.xdot += tau * x_acc;
        self.theta += tau * self.theta_dot; self.theta_dot += tau * th_acc;
        self.steps += 1;
        self.x.abs() > 2.4 || self.theta.abs() > 0.2095 || self.steps >= 200
    }
}

fn gen_wave_ep(rng: &mut u64, wa: f32, wb: f32, wc: f32, ep_len: usize, flip: bool) -> (Vec<f32>, Vec<usize>) {
    let pi2 = std::f32::consts::TAU;
    let a_sign0 = if rand_unit_f32(rng) < 0.5 { 1.0_f32 } else { -1.0_f32 };
    let flip_at = 16usize + ((splitmix64(*rng) as usize) % 12);
    *rng = splitmix64(*rng);
    let phi_b = rand_unit_f32(rng) * pi2;
    let phi_c = rand_unit_f32(rng) * pi2;
    let eval_w = |t: usize| -> f32 {
        let sa = if t < flip_at { a_sign0 } else { -a_sign0 };
        wa * sa + wb * (pi2 * (t as f32) / 8.0 + phi_b).cos() + wc * (pi2 * (t as f32) / 3.0 + phi_c).cos()
    };
    let mut obs = Vec::with_capacity(ep_len); let mut tgts = Vec::with_capacity(ep_len);
    for t in 0..ep_len {
        obs.push(eval_w(t) + rand_signed_f32(rng) * 0.06);
        let raw = if eval_w(t + 1) >= 0.0 { 1 } else { 0 };
        tgts.push(if flip { 1 - raw } else { raw });
    }
    (obs, tgts)
}

fn gen_dyck2(rng: &mut u64, len: usize, max_depth: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut toks = Vec::with_capacity(len); let mut tgts = Vec::with_capacity(len); let mut deps = Vec::with_capacity(len);
    let mut stack: Vec<u8> = Vec::new();
    for t in 0..len {
        *rng = splitmix64(*rng);
        let rem = len - t;
        let can_push = stack.len() < max_depth && stack.len() + 1 <= rem;
        let can_pop = !stack.is_empty();
        let do_push = if !can_pop { true } else if !can_push { false } else { ((*rng >> 12) & 3) != 0 };
        let tok = if do_push {
            let ot = ((*rng >> 18) as usize) & 1; stack.push(ot as u8); if ot == 0 { 0 } else { 2 }
        } else {
            let top = stack.pop().unwrap(); if top == 0 { 1 } else { 3 }
        };
        let tgt = match stack.last().copied() { Some(0) => 0, Some(_) => 1, None => 2 };
        toks.push(tok); tgts.push(tgt); deps.push(stack.len());
    }
    (toks, tgts, deps)
}

// ============================================================================
// TRACK A: ThoughtLoop K=2 Evaluators
// ============================================================================

/// A1a: Delayed Cross-Channel 4-Way Parity-of-XORs (requires degree-3/4 cross-time nonlinear mixing)
fn eval_delayed_nl_xor4(v: ProbeVariant, seeds: &[u64]) -> (f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, 4, sd));
                let mut rng = splitmix64(sd ^ 0xA104_C409);
                let n_eps = 320usize;
                let ep_len = 40usize;
                let mut ep_accs = Vec::with_capacity(n_eps);
                let t0 = Instant::now();
                let mut tot_steps = 0usize;
                for ep in 0..n_eps {
                    let tr = ep < n_eps - 40;
                    core.start_episode();
                    let mut hist = [[0.0_f32; 4]; 40];
                    let mut hits = 0usize; let mut n = 0usize;
                    for t in 0..ep_len {
                        let mut x = [0.0_f32; 4];
                        for j in 0..4 {
                            rng = splitmix64(rng);
                            x[j] = if ((rng >> 20) & 1) == 0 { 1.0 } else { -1.0 };
                        }
                        hist[t] = x;
                        // Degree-4 temporal XOR: (x[t][0] * x[t-2][1]) XOR (x[t-1][2] * x[t-3][3])
                        let y = if t >= 3 {
                            let p1 = hist[t][0] * hist[t - 2][1];
                            let p2 = hist[t - 1][2] * hist[t - 3][3];
                            if p1 * p2 > 0.0 { 1 } else { 0 }
                        } else {
                            0
                        };
                        let (pred, _) = core.step_supervised_class(&x, y, t >= 3 && tr, tr, false);
                        tot_steps += 1;
                        if t >= 3 {
                            if pred == y { hits += 1; }
                            n += 1;
                        }
                    }
                    ep_accs.push(hits as f64 * 100.0 / n.max(1) as f64);
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / tot_steps.max(1) as f64;
                let ev = ep_accs[ep_accs.len() - 40..].iter().sum::<f64>() / 40.0;
                (ev, core.memory_footprint_bytes() as f64 / 1024.0, lat)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (m, sd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>());
    (m, sd, res[0].1, lt)
}

fn eval_dyck2(v: ProbeVariant, seeds: &[u64]) -> (f64, f64, f64) {
    let res: Vec<(f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(3, 4, sd));
                let mut rng = splitmix64(sd ^ 0xD7C2_0001);
                for _ in 0..420usize {
                    let (toks, tgts, _) = gen_dyck2(&mut rng, 20, 4);
                    core.start_episode();
                    for t in 0..toks.len() {
                        let mut x = [0.0_f32; 4]; x[toks[t]] = 1.0;
                        let _ = core.step_supervised_class(&x, tgts[t], true, true, false);
                    }
                }
                let mut erng = splitmix64(sd ^ 0xD7C2_E7A1);
                let mut h_id = 0usize; let mut n_id = 0usize;
                let mut h_ood = 0usize; let mut n_ood = 0usize;
                for _ in 0..60usize {
                    let (toks, tgts, _) = gen_dyck2(&mut erng, 20, 4);
                    core.start_episode();
                    for t in 0..toks.len() {
                        let mut x = [0.0_f32; 4]; x[toks[t]] = 1.0;
                        let p = core.step_supervised_class(&x, 0, false, false, false).0;
                        if p == tgts[t] { h_id += 1; }
                        n_id += 1;
                    }
                }
                for _ in 0..60usize {
                    let (toks, tgts, deps) = gen_dyck2(&mut erng, 36, 6);
                    core.start_episode();
                    for t in 0..toks.len() {
                        let mut x = [0.0_f32; 4]; x[toks[t]] = 1.0;
                        let p = core.step_supervised_class(&x, 0, false, false, false).0;
                        if deps[t] >= 4 {
                            if p == tgts[t] { h_ood += 1; }
                            n_ood += 1;
                        }
                    }
                }
                (
                    h_id as f64 * 100.0 / n_id.max(1) as f64,
                    h_ood as f64 * 100.0 / n_ood.max(1) as f64,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mi, si) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (mo, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    (mi, si, mo)
}

fn eval_repeat_prev(v: ProbeVariant, k_delay: usize, seeds: &[u64]) -> (f64, f64) {
    let ep_len = (k_delay + 18).max(24);
    let n_eps = 220usize + k_delay * 5;
    let res: Vec<f64> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(4, 4, sd));
                let mut rng = splitmix64(sd ^ 0x2E9E_A700 ^ (k_delay as u64));
                let mut ep_accs = Vec::with_capacity(n_eps);
                for ep in 0..n_eps {
                    let tr = ep < n_eps - 30;
                    core.start_episode();
                    let mut hist = Vec::with_capacity(ep_len);
                    let mut hits = 0usize; let mut ev_n = 0usize;
                    for t in 0..ep_len {
                        rng = splitmix64(rng);
                        let sym = ((rng >> 16) as usize) % 4;
                        hist.push(sym);
                        let mut obs = [0.0_f32; 4]; obs[sym] = 1.0;
                        let pred = core.decide_rl(&obs, tr, false, false).0;
                        let r = if t >= k_delay {
                            let ok = pred == hist[t - k_delay];
                            if ok { hits += 1; }
                            ev_n += 1;
                            if ok { 1.0 } else { -1.0 }
                        } else { 0.0 };
                        core.observe_rl_reward(r, &[], t + 1 == ep_len, tr);
                    }
                    let acc = hits as f64 * 100.0 / ev_n.max(1) as f64;
                    let _ = core.end_episode_score((acc / 100.0) as f32, tr);
                    ep_accs.push(acc);
                }
                ep_accs[ep_accs.len() - 30..].iter().sum::<f64>() / 30.0
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    mean_sd(&res)
}

fn eval_elec2(v: ProbeVariant, data: &[(Vec<f32>, usize)], seeds: &[u64]) -> (f64, f64, f64, f64) {
    let d_in = data[0].0.len();
    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, d_in, sd));
                core.start_episode();
                let mut hits = 0usize;
                let t0 = Instant::now();
                for (x, y) in data {
                    let (p, _) = core.step_supervised_class(x, *y, true, true, false);
                    if p == *y { hits += 1; }
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / data.len() as f64;
                (
                    hits as f64 * 100.0 / data.len() as f64,
                    core.memory_footprint_bytes() as f64 / 1024.0,
                    lat,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (m, sd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>());
    (m, sd, res[0].1, lt)
}

fn eval_nasa(v: ProbeVariant, ds: &CmapssData, passes: usize, seeds: &[u64]) -> (f64, f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, ds.in_dim, sd));
                let mut tot_c = 0usize;
                let t0 = Instant::now();
                for pass in 0..passes {
                    let mut order: Vec<usize> = (0..ds.train.len()).collect();
                    let mut rng = splitmix64(sd.wrapping_mul(131) ^ (pass as u64 + 17));
                    for i in (1..order.len()).rev() { rng = splitmix64(rng); let j = (rng as usize) % (i + 1); order.swap(i, j); }
                    for &uid in &order {
                        let unit = &ds.train[uid];
                        core.start_episode();
                        for (ci, feat) in unit.feats.iter().enumerate() {
                            let yn = unit.true_rul[ci] / CMAPSS_RUL_MAX;
                            let _ = core.step_supervised_reg(feat, yn, true, true, false);
                            tot_c += 1;
                        }
                    }
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / tot_c.max(1) as f64;
                let mut se = 0.0_f64; let mut tp = 0usize; let mut fn_c = 0usize;
                for unit in &ds.test {
                    let mut m = core.clone();
                    m.start_episode();
                    let mut last_p = 0.0_f32;
                    for feat in &unit.feats {
                        last_p = m.step_supervised_reg(feat, 0.0, false, false, false);
                    }
                    let p_rul = (last_p.clamp(0.0, 1.0) * CMAPSS_RUL_MAX) as f64;
                    let y = unit.end_rul as f64;
                    se += (p_rul - y) * (p_rul - y);
                    if y <= CMAPSS_CRIT_RUL as f64 { if p_rul <= CMAPSS_CRIT_RUL as f64 { tp += 1; } else { fn_c += 1; } }
                }
                let rmse = (se / ds.test.len().max(1) as f64).sqrt();
                let rec = if tp + fn_c > 0 { tp as f64 * 100.0 / (tp + fn_c) as f64 } else { 0.0 };
                (rmse, rec, core.memory_footprint_bytes() as f64 / 1024.0, lat)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rm, rsd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (rc, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>());
    (rm, rsd, rc, res[0].2, lt)
}

// ============================================================================
// TRACK B: Cross-Bank Soft Blending / Conditional Imagination Evaluators
// ============================================================================

/// Generates a rich multi-frequency 4D input stream `x_t` and two basis nonlinear temporal
/// targets `y_a`, `y_b`, plus an orthogonal unrelated target `y_orth`.
fn gen_compositional_stream(rng: &mut u64, len: usize) -> (Vec<[f32; 4]>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let pi2 = std::f32::consts::TAU;
    let p0 = rand_unit_f32(rng) * pi2;
    let p1 = rand_unit_f32(rng) * pi2;
    let p2 = rand_unit_f32(rng) * pi2;
    let p3 = rand_unit_f32(rng) * pi2;
    let mut xs = Vec::with_capacity(len);
    let mut ya = Vec::with_capacity(len);
    let mut yb = Vec::with_capacity(len);
    let mut yo = Vec::with_capacity(len);
    for t in 0..len {
        let tf = t as f32;
        let x0 = (pi2 * tf / 11.0 + p0).sin();
        let x1 = (pi2 * tf / 7.0 + p1).cos();
        let x2 = (pi2 * tf / 5.0 + p2).sin();
        let x3 = (pi2 * tf / 17.0 + p3).cos();
        xs.push([x0, x1, x2, x3]);
        // Task A: delayed temporal linear + quadratic filter on (x0, x1)
        let prev_x0 = if t >= 2 { xs[t - 2][0] } else { 0.0 };
        let prev_x1 = if t >= 1 { xs[t - 1][1] } else { 0.0 };
        let a_val = 0.70 * prev_x0 - 0.55 * prev_x1 + 0.35 * (x0 * x1);
        // Task B: delayed filter on (x2, x3) with cross-coupling
        let prev_x2 = if t >= 2 { xs[t - 2][2] } else { 0.0 };
        let prev_x3 = if t >= 3 { xs[t - 3][3] } else { 0.0 };
        let b_val = 0.65 * prev_x2 + 0.50 * prev_x3 - 0.30 * (x1 * x2);
        // Orthogonal Task D: nonlinear function orthogonal to A & B
        let o_val = 0.75 * (x0 * x3 - x1 * x3) + 0.45 * (if t >= 4 { xs[t - 4][0] - xs[t - 4][2] } else { 0.0 });
        ya.push(a_val);
        yb.push(b_val);
        yo.push(o_val);
    }
    (xs, ya, yb, yo)
}

#[derive(Clone, Copy)]
enum CompTarget {
    Interp,    // 0.6 * A + 0.4 * B
    InvertA,   // -1.0 * A
    Extrap,    // 1.2 * A - 0.6 * B
    Orthogonal,// Unrelated task D (negative control!)
}

impl CompTarget {
    fn name(&self) -> &'static str {
        match self {
            Self::Interp => "Interp (0.6A+0.4B)",
            Self::InvertA => "Invert (-1.0A)    ",
            Self::Extrap => "Extrap (1.2A-0.6B)",
            Self::Orthogonal => "NEG-CTRL (Orth D) ",
        }
    }
    fn eval(&self, a: f32, b: f32, o: f32) -> f32 {
        match self {
            Self::Interp => 0.6 * a + 0.4 * b,
            Self::InvertA => -1.0 * a,
            Self::Extrap => 1.2 * a - 0.6 * b,
            Self::Orthogonal => o,
        }
    }
}

/// B1 & B4: Compositional Continual Regression (Banks 0=A, 1=B -> Bank 2=Target) + 0% Forgetting Audit
fn eval_compositional_reg(
    v: ProbeVariant,
    target: CompTarget,
    seeds: &[u64],
) -> (f64, f64, f64, f64, f64, f64) {
    // Returns: (rmse_first50, rmse_first200, rmse_final, mean_alpha0, mean_alpha1, bank0_forget_delta)
    let res: Vec<(f64, f64, f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, 4, sd));
                let mut rng = splitmix64(sd ^ 0xC059_1111);
                let ep_len = 32usize;

                // Phase 1: Train Bank 0 on Task A (45 eps)
                core.set_active_bank(0);
                for _ in 0..45usize {
                    let (xs, ya, _, _) = gen_compositional_stream(&mut rng, ep_len);
                    core.start_episode();
                    for t in 0..ep_len {
                        let _ = core.step_supervised_reg(&xs[t], ya[t], t >= 4, true, false);
                    }
                }
                // Phase 2: Train Bank 1 on Task B (45 eps)
                core.set_active_bank(1);
                for _ in 0..45usize {
                    let (xs, _, yb, _) = gen_compositional_stream(&mut rng, ep_len);
                    core.start_episode();
                    for t in 0..ep_len {
                        let _ = core.step_supervised_reg(&xs[t], yb[t], t >= 4, true, false);
                    }
                }

                // Evaluate Bank 0 BEFORE training Bank 2 (to measure 0% forgetting)
                let eval_bank0 = |eng: &DynamicEngine| -> f64 {
                    let mut erng = splitmix64(sd ^ 0xB000_E7A1);
                    let mut m = eng.clone();
                    m.set_active_bank(0);
                    let mut se = 0.0_f64; let mut cnt = 0usize;
                    for _ in 0..10usize {
                        let (xs, ya, _, _) = gen_compositional_stream(&mut erng, ep_len);
                        m.start_episode();
                        for t in 0..ep_len {
                            let p = m.step_supervised_reg(&xs[t], 0.0, false, false, false);
                            if t >= 4 {
                                let d = (p - ya[t]) as f64;
                                se += d * d;
                                cnt += 1;
                            }
                        }
                    }
                    (se / cnt.max(1) as f64).sqrt()
                };
                let b0_before = eval_bank0(&core);

                // Phase 3: Switch to Bank 2 and learn target task online (18 eps = ~500 scored steps)
                core.set_active_bank(2);
                let mut sq_errs = Vec::new();
                for _ in 0..18usize {
                    let (xs, ya, yb, yo) = gen_compositional_stream(&mut rng, ep_len);
                    core.start_episode();
                    for t in 0..ep_len {
                        let yt = target.eval(ya[t], yb[t], yo[t]);
                        let p = core.step_supervised_reg(&xs[t], yt, t >= 4, true, false);
                        if t >= 4 {
                            let d = (p - yt) as f64;
                            sq_errs.push(d * d);
                        }
                    }
                }
                let rmse_slice = |sl: &[f64]| -> f64 {
                    (sl.iter().sum::<f64>() / sl.len().max(1) as f64).sqrt()
                };
                let r50 = rmse_slice(&sq_errs[..50.min(sq_errs.len())]);
                let r200 = rmse_slice(&sq_errs[..200.min(sq_errs.len())]);
                let rfin = rmse_slice(&sq_errs[sq_errs.len().saturating_sub(140)..]);

                let (a0, a1) = if v.bank_blending {
                    let u = core.bank_blend_reg_u(2);
                    (
                        blend_alpha_and_deriv(u.first().copied().unwrap_or(0.0), false).0 as f64,
                        blend_alpha_and_deriv(u.get(1).copied().unwrap_or(0.0), false).0 as f64,
                    )
                } else {
                    (0.0, 0.0)
                };
                let b0_after = eval_bank0(&core);
                (r50, r200, rfin, a0, a1, b0_after - b0_before)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.4).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.5).collect::<Vec<_>>()).0,
    )
}

/// B2a & B2b: Non-Stationary CartPole-v1 2D POMDP (Auto-PH 0% oracles AND Controlled Bank-Switch)
fn eval_cartpole_detailed(
    v: ProbeVariant,
    controlled_bank_switch: bool,
    seeds: &[u64],
) -> (f64, f64, f64, f64, f64, f64, f64) {
    // Returns: (flip_early40, flip_late40, flip_eval, ret_tr, ret_eval, mean_alpha_actor0, mean_alpha_reg0)
    let res: Vec<(f64, f64, f64, f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, 2, sd));
                let mut rng = splitmix64(sd ^ 0xCA27_901E);
                let mut phase_early40 = Vec::new();
                let mut phase_late40 = Vec::new();
                let mut phase_ev = Vec::new();
                let mut flip_alpha_a = 0.0_f64;
                let mut flip_alpha_r = 0.0_f64;

                let phases = [(false, 140usize, 0usize), (true, 140, 1), (false, 80, 0)];
                for (pi, &(flipped, cnt, bank_id)) in phases.iter().enumerate() {
                    if controlled_bank_switch {
                        core.set_active_bank(bank_id);
                    }
                    let mut surv = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        let mut env = CartPoleSim::new(&mut rng);
                        core.start_episode();
                        loop {
                            let o = env.obs();
                            let act = core.decide_rl(&o, true, false, false).0;
                            let done = env.step(act, flipped);
                            let r = if done && env.steps < 200 { -1.0_f32 } else { 0.06_f32 };
                            core.observe_rl_reward(r, &[], done, true);
                            if done { break; }
                        }
                        if !controlled_bank_switch {
                            let _ = core.end_episode_score(((env.steps as f32) / 140.0).clamp(0.0, 1.0), true);
                        }
                        surv.push(env.steps as f64);
                    }
                    if pi == 1 && v.bank_blending {
                        let ab = core.regime.active_idx();
                        let ua = core.bank_blend_actor_u(ab).first().copied().unwrap_or(0.0);
                        let ur = core.bank_blend_reg_u(ab).first().copied().unwrap_or(0.0);
                        flip_alpha_a = blend_alpha_and_deriv(ua, false).0 as f64;
                        flip_alpha_r = blend_alpha_and_deriv(ur, false).0 as f64;
                    }
                    phase_early40.push(surv[..40.min(surv.len())].iter().sum::<f64>() / 40.0);
                    phase_late40.push(surv[surv.len() - 40..].iter().sum::<f64>() / 40.0);
                    let mut erng = splitmix64(rng ^ 0xE7A1_0001);
                    let mut esum = 0.0_f64;
                    for _ in 0..30usize {
                        let mut env = CartPoleSim::new(&mut erng);
                        core.start_episode();
                        loop {
                            let o = env.obs();
                            let act = core.decide_rl(&o, false, false, false).0;
                            if env.step(act, flipped) { break; }
                        }
                        esum += env.steps as f64;
                    }
                    phase_ev.push(esum / 30.0);
                }
                (
                    phase_early40[1],
                    phase_late40[1],
                    phase_ev[1],
                    phase_late40[2],
                    phase_ev[2],
                    flip_alpha_a,
                    flip_alpha_r,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.4).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.5).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.6).collect::<Vec<_>>()).0,
    )
}

/// B3 & Track A: Waves Continual Classification (Auto-PH 0% oracles OR Controlled Bank Switch)
fn eval_waves_full(v: ProbeVariant, controlled_switch: bool, seeds: &[u64]) -> (f64, f64, f64, f64, f64, f64, f64) {
    // Returns: (full, zs_mean, flip_early5, flip_early25, cont_late, ret12, flip_alpha_actor0)
    let res: Vec<(f64, f64, f64, f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, 1, sd));
                let mut rng = splitmix64(sd ^ 0xBA7E_509E);
                let ep_len = 48usize;
                for _ in 0..220usize {
                    let (obs, tgts) = gen_wave_ep(&mut rng, 1.0, 1.0, 1.0, ep_len, false);
                    core.start_episode();
                    for t in 0..ep_len { let _ = core.step_supervised_class(&[obs[t]], tgts[t], t >= 6, true, false); }
                }
                let cfgs = [(1.0_f32, 1.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)];
                let mut zs = [0.0_f64; 5];
                let mut erng = splitmix64(sd ^ 0xE7A1_0001);
                for (ci, &(wa, wb, wc)) in cfgs.iter().enumerate() {
                    let mut h = 0usize; let mut tot = 0usize;
                    for _ in 0..40usize {
                        let (obs, tgts) = gen_wave_ep(&mut erng, wa, wb, wc, ep_len, false);
                        core.start_episode();
                        for t in 0..ep_len {
                            let p = core.step_supervised_class(&[obs[t]], 0, false, false, false).0;
                            if t >= 6 { if p == tgts[t] { h += 1; } tot += 1; }
                        }
                    }
                    zs[ci] = h as f64 * 100.0 / tot.max(1) as f64;
                }
                let zs_m = (zs[1] + zs[2] + zs[3] + zs[4]) * 0.25;

                let mut ccore = DynamicEngine::new(v.make_cfg(2, 1, sd ^ 0xF119));
                let mut crng = splitmix64(sd ^ 0xC071_5CA1);
                let run_reg = |ccore: &mut DynamicEngine, crng: &mut u64, flip: bool, cnt: usize| -> Vec<f64> {
                    let mut accs = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        let (obs, tgts) = gen_wave_ep(crng, 1.0, 1.0, 1.0, ep_len, flip);
                        ccore.start_episode();
                        let mut h = 0usize; let mut n = 0usize;
                        for t in 0..ep_len {
                            let p = ccore.step_supervised_class(&[obs[t]], tgts[t], t >= 6, true, false).0;
                            if t >= 6 { if p == tgts[t] { h += 1; } n += 1; }
                        }
                        let acc = h as f64 * 100.0 / n.max(1) as f64;
                        if !controlled_switch {
                            let _ = ccore.end_episode_score((acc / 100.0) as f32, true);
                        }
                        accs.push(acc);
                    }
                    accs
                };
                if controlled_switch { ccore.set_active_bank(0); }
                let ra = run_reg(&mut ccore, &mut crng, false, 180);
                if controlled_switch { ccore.set_active_bank(1); }
                let rb = run_reg(&mut ccore, &mut crng, true, 180);
                let alpha_flip = if v.bank_blending {
                    let ab = ccore.regime.active_idx();
                    let ua = ccore.bank_blend_actor_u(ab).first().copied().unwrap_or(0.0);
                    blend_alpha_and_deriv(ua, false).0 as f64
                } else {
                    0.0
                };
                if controlled_switch { ccore.set_active_bank(0); }
                let rret = run_reg(&mut ccore, &mut crng, false, 40);
                let t40 = |x: &[f64]| x[x.len() - 40..].iter().sum::<f64>() / 40.0;
                let rb_e5 = rb[..5].iter().sum::<f64>() / 5.0;
                let rb_e25 = rb[..25].iter().sum::<f64>() / 25.0;
                (zs[0], zs_m, rb_e5, rb_e25, 0.5 * (t40(&ra) + t40(&rb)), rret[..12].iter().sum::<f64>() / 12.0, alpha_flip)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.4).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.5).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.6).collect::<Vec<_>>()).0,
    )
}

fn main() {
    let t0 = Instant::now();
    let seeds5 = [11u64, 29, 47, 73, 101];
    let seeds10 = [11u64, 29, 47, 73, 101, 137, 173, 199, 227, 251];

    let v_base = ProbeVariant { name: "OneConfig (OFF)      ", thought_loop: false, tl_rank: 4, bank_blending: false };
    let v_tl2  = ProbeVariant { name: "ThoughtLoop K=2 (R=2)", thought_loop: true,  tl_rank: 2, bank_blending: false };
    let v_tl4  = ProbeVariant { name: "ThoughtLoop K=2 (R=4)", thought_loop: true,  tl_rank: 4, bank_blending: false };
    let v_bb   = ProbeVariant { name: "BankBlending (ON)    ", thought_loop: false, tl_rank: 4, bank_blending: true  };
    let v_both = ProbeVariant { name: "BOTH (TL R=4 + BB)   ", thought_loop: true,  tl_rank: 4, bank_blending: true  };

    println!("===================================================================================================");
    println!("  MicroContinualCore v0.6.0 Phase M2.1 — Honest LOO Scientific Probe");
    println!("  Track A: ThoughtLoop K=2 (Orthogonal Cross-Rotor Twist)  |  Track B: Cross-Bank Soft Blending");
    println!("===================================================================================================");

    // ========================================================================
    // TRACK A: ThoughtLoop K=2
    // ========================================================================
    println!("\n==================== TRACK A: ThoughtLoop K=2 (OFF vs R=2 vs R=4, 5 seeds) ====================");
    let tl_variants = [v_base, v_tl2, v_tl4];

    println!("\n--- A1a. Delayed 4-Way Temporal XOR (deg-4 cross-channel, 5 seeds) ---");
    for v in &tl_variants {
        let (m, sd, kb, us) = eval_delayed_nl_xor4(*v, &seeds5);
        println!("  {} | Acc={:6.2}±{:4.2}% | {:6.1}KB | {:5.2}us/step", v.name, m, sd, kb, us);
    }

    println!("\n--- A1b. Dyck-2 Hierarchical Stack (ID d<=4 / OOD d>=4, 5 seeds) ---");
    for v in &tl_variants {
        let (mi, si, mo) = eval_dyck2(*v, &seeds5);
        println!("  {} | ID={:6.2}±{:4.2}% | OOD(d>=4)={:6.2}%", v.name, mi, si, mo);
    }

    println!("\n--- A2. RepeatPrev RL Working Memory (K=8 & K=16, 5 seeds) ---");
    for v in &tl_variants {
        let (m8, s8) = eval_repeat_prev(*v, 8, &seeds5);
        let (m16, s16) = eval_repeat_prev(*v, 16, &seeds5);
        println!("  {} | K=8: {:6.2}±{:4.2}% | K=16: {:6.2}±{:4.2}%", v.name, m8, s8, m16, s16);
    }

    if let Some(raw_elec2) = try_load_elec2_data() {
        let elec2 = augment_elec2_yprev(&raw_elec2);
        println!("\n--- A3a. Real-World ELEC2 +y_prev ({} steps, 5 seeds) ---", elec2.len());
        for v in &tl_variants {
            let (m, sd, kb, us) = eval_elec2(*v, &elec2, &seeds5);
            println!("  {} | Acc={:6.2}±{:4.2}% | {:6.1}KB | {:5.2}us/step", v.name, m, sd, kb, us);
        }
    }

    if let Some(dir) = find_cmapss_dir() {
        let fd001 = load_cmapss_causal(&dir, "FD001", false);
        println!("\n--- A3b. Real-World NASA C-MAPSS FD001 (1 pass, 10 seeds — outlier check!) ---");
        for v in &tl_variants {
            let (rm, rsd, rc, kb, us) = eval_nasa(*v, &fd001, 1, &seeds10);
            println!("  {} | RMSE={:5.2}±{:4.2} | CritRec={:5.1}% | {:6.1}KB | {:5.2}us", v.name, rm, rsd, rc, kb, us);
        }

        let fd004 = load_cmapss_causal(&dir, "FD004", true);
        println!("\n--- A3c. Real-World NASA C-MAPSS FD004 (1 pass, 6 regimes, 10 seeds) ---");
        for v in &tl_variants {
            let (rm, rsd, rc, kb, us) = eval_nasa(*v, &fd004, 1, &seeds10);
            println!("  {} | RMSE={:5.2}±{:4.2} | CritRec={:5.1}% | {:6.1}KB | {:5.2}us", v.name, rm, rsd, rc, kb, us);
        }
    }

    // ========================================================================
    // TRACK B: Cross-Bank Soft Blending / Resonance (+ Synergy Check)
    // ========================================================================
    println!("\n==================== TRACK B: Cross-Bank Soft Blending / Resonance ====================");
    let bb_variants = [v_base, v_bb];

    println!("\n--- B1 & B4. Compositional Continual Regression (Bank0=A, Bank1=B -> Bank2=Target, 10 seeds) ---");
    for tgt in [CompTarget::Interp, CompTarget::InvertA, CompTarget::Extrap, CompTarget::Orthogonal] {
        println!("  [{}]", tgt.name());
        for v in &bb_variants {
            let (r50, r200, rfin, a0, a1, df0) = eval_compositional_reg(*v, tgt, &seeds10);
            println!(
                "    {} | RMSE@50={:.4} | @200={:.4} | Fin={:.4} | a0={:+.2} a1={:+.2} | B0_forget={:+.5}",
                v.name, r50, r200, rfin, a0, a1, df0
            );
        }
    }

    println!("\n--- B2a. CartPole-v1 2D POMDP (Auto-PH 0% oracles: Normal->Flip->Ret, 10 seeds) ---");
    for v in &[v_base, v_tl2, v_tl4, v_bb, v_both] {
        let (fe, fl, fev, rt, rev, aa, ar) = eval_cartpole_detailed(*v, false, &seeds10);
        println!(
            "  {} | FlipEarly40={:5.1} | FlipLate40={:5.1} | FlipEv={:5.1} | RetTr={:5.1} | RetEv={:5.1} | a_act={:+.2} a_crt={:+.2}",
            v.name, fe, fl, fev, rt, rev, aa, ar
        );
    }

    println!("\n--- B2b. CartPole-v1 2D POMDP (Controlled Bank Switch Bank0->Bank1->Bank0, 10 seeds) ---");
    for v in &bb_variants {
        let (fe, fl, fev, rt, rev, aa, ar) = eval_cartpole_detailed(*v, true, &seeds10);
        println!(
            "  {} | FlipEarly40={:5.1} | FlipLate40={:5.1} | FlipEv={:5.1} | RetTr={:5.1} | RetEv={:5.1} | a_act={:+.2} a_crt={:+.2}",
            v.name, fe, fl, fev, rt, rev, aa, ar
        );
    }

    println!("\n--- B3a. Waves Continual Classification (Auto-PH 0% oracles, 5 seeds) ---");
    for v in &[v_base, v_tl2, v_tl4, v_bb] {
        let (full, zs, fe5, fe25, cont, ret, af) = eval_waves_full(*v, false, &seeds5);
        println!(
            "  {} | Full={:5.1}% | ZS={:5.1}% | FlipE5={:5.1}% | E25={:5.1}% | Cont={:5.1}% | Ret={:5.1}% | a_act={:+.2}",
            v.name, full, zs, fe5, fe25, cont, ret, af
        );
    }

    println!("\n--- B3b. Waves Continual Classification (Controlled Bank Switch Bank0->Bank1->Bank0, 5 seeds) ---");
    for v in &bb_variants {
        let (_full, _zs, fe5, fe25, cont, ret, af) = eval_waves_full(*v, true, &seeds5);
        println!(
            "  {} | FlipE5={:5.1}% | FlipE25={:5.1}% | Cont={:5.1}% | Ret={:5.1}% | a_act={:+.2}",
            v.name, fe5, fe25, cont, ret, af
        );
    }

    println!("\nPhase M2.1 Probe Suite completed in {:.2}s.", t0.elapsed().as_secs_f64());
}
