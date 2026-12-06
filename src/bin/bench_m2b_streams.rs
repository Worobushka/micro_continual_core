// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Phase M2-B Matched-Parameter Continuous-Stream Ablation (`v0.6.0`):
//! Compares `OneConfig` baseline (`BandF OFF`) vs 4 parameter-matched `BandF` variants:
//!   - `BandF Frozen d=2` (`u = [0, 0]`, frozen)
//!   - `BandF Frozen d=3` (`u = [1, 0]`, frozen)
//!   - `BandF Frozen d=4` (`u = [1, 1]`, frozen)
//!   - `BandF Fractional d_eff` (`u_0 = [0.25, 0.25]`, learnable `d_eff in [2, 4]`)
//! across `ELEC2`, `NASA FD001`, `NASA FD004`, `Waves`, and `CartPole-v1` (5 seeds).
//!
//! No-placebo discipline: `enable_fractional_od_band` remains `false` by default in `OneConfig`
//! unless learnable fractional `d_eff` shows a clear, reproducible gain over `OneConfig` and frozen integer `d`.
//!
//! Run:
//!   cargo run --release --bin bench_m2b_streams

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;
use std::time::Instant;

use micro_continual_core::math::{rand_signed_f32, rand_unit_f32, splitmix64};
use micro_continual_core::{DynamicEngine, EngineConfig};

const CMAPSS_RUL_MAX: f32 = 125.0;
const CMAPSS_CRIT_RUL: f32 = 30.0;

#[derive(Clone, Copy)]
struct BandFVariant {
    name: &'static str,
    enable: bool,
    freeze: bool,
    init_u: [f32; 2],
    no_selectivity: bool,
}

impl BandFVariant {
    fn make_cfg(&self, num_classes: usize, raw_in_dim: usize, seed: u64) -> EngineConfig {
        let mut cfg = EngineConfig::one_config(num_classes, raw_in_dim, seed);
        if self.no_selectivity {
            cfg.backbone.enable_selectivity = false;
            cfg.backbone.enable_local_feedback = false;
        }
        if self.enable {
            // Replaces 4 of 8 fixed 3D slots with 4 fractional 4D slots (+4 feat_dim, no per-slot selectivity;
            // compare Learnable d_eff strictly against Frozen d=2/3/4 for exact matched-architecture LOO!).
            cfg.backbone.n_b2_3d = 4;
            cfg.backbone.enable_fractional_od_band = true;
            cfg.backbone.n_frac_od_slots = 4;
            cfg.backbone.freeze_frac_gates = self.freeze;
            cfg.backbone.init_frac_u = self.init_u;
        }
        cfg
    }
}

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

// ============================================================================
// Data Loaders (Identical to `bench_m1_parity.rs`)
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
        (vec![[0.0; 3]], [0.0; 3], [1.0; 3], vec![sm], vec![sd])
    } else {
        let mut om = [0.0_f64; 3];
        let mut ov = [0.0_f64; 3];
        for &(_, _, ops, _) in &tr_rows { for j in 0..3 { om[j] += ops[j] as f64; } }
        for m in &mut om { *m /= n; }
        for &(_, _, ops, _) in &tr_rows { for j in 0..3 { let d = ops[j] as f64 - om[j]; ov[j] += d * d; } }
        let mut os = [1.0_f64; 3];
        for j in 0..3 { let s = (ov[j] / n).sqrt(); os[j] = if s > 1e-6 { s } else { 1.0 }; }
        let ops_n: Vec<[f64; 3]> = tr_rows.iter().map(|r| [(r.2[0] as f64 - om[0]) / os[0], (r.2[1] as f64 - om[1]) / os[1], (r.2[2] as f64 - om[2]) / os[2]]).collect();
        let d2 = |a: &[f64; 3], b: &[f64; 3]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
        let k = 6usize;
        let mut ctr = vec![ops_n[0]];
        for _ in 1..k {
            let mut best_i = 0; let mut best_d = -1.0_f64;
            for (idx, p) in ops_n.iter().enumerate() {
                let md = ctr.iter().map(|c| d2(p, c)).fold(f64::INFINITY, f64::min);
                if md > best_d { best_d = md; best_i = idx; }
            }
            ctr.push(ops_n[best_i]);
        }
        for _ in 0..25 {
            let mut sums = vec![[0.0_f64; 3]; k]; let mut cnts = vec![0usize; k];
            for p in &ops_n {
                let mut bi = 0; let mut bd = f64::INFINITY;
                for (ci, c) in ctr.iter().enumerate() { let d = d2(p, c); if d < bd { bd = d; bi = ci; } }
                cnts[bi] += 1;
                for j in 0..3 { sums[bi][j] += p[j]; }
            }
            for ci in 0..k { if cnts[ci] > 0 { for j in 0..3 { ctr[ci][j] = sums[ci][j] / cnts[ci] as f64; } } }
        }
        ctr.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        let mut sm = vec![[0.0_f64; 21]; k]; let mut sv = vec![[0.0_f64; 21]; k]; let mut sc = vec![0usize; k];
        for (i, r) in tr_rows.iter().enumerate() {
            let p = ops_n[i];
            let mut bi = 0; let mut bd = f64::INFINITY;
            for (ci, c) in ctr.iter().enumerate() { let d = d2(&p, c); if d < bd { bd = d; bi = ci; } }
            sc[bi] += 1;
            for j in 0..21 { sm[bi][j] += r.3[j] as f64; }
        }
        for ci in 0..k { for j in 0..21 { sm[ci][j] /= sc[ci].max(1) as f64; } }
        for r in &tr_rows {
            let p = [(r.2[0] as f64 - om[0]) / os[0], (r.2[1] as f64 - om[1]) / os[1], (r.2[2] as f64 - om[2]) / os[2]];
            let mut bi = 0; let mut bd = f64::INFINITY;
            for (ci, c) in ctr.iter().enumerate() { let d = d2(&p, c); if d < bd { bd = d; bi = ci; } }
            for j in 0..21 { let d = r.3[j] as f64 - sm[bi][j]; sv[bi][j] += d * d; }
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

struct CartPoleSim { x: f32, xdot: f32, theta: f32, theta_dot: f32, steps: usize }
impl CartPoleSim {
    fn new(rng: &mut u64) -> Self {
        Self { x: rand_signed_f32(rng) * 0.04, xdot: rand_signed_f32(rng) * 0.04, theta: rand_signed_f32(rng) * 0.04, theta_dot: rand_signed_f32(rng) * 0.04, steps: 0 }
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

// ============================================================================
// Evaluators
// ============================================================================

fn eval_elec2(v: BandFVariant, data: &[(Vec<f32>, usize)], seeds: &[u64]) -> (f64, f64, f64, f64, f64) {
    let d_in = data[0].0.len();
    let res: Vec<(f64, f64, f64, f64)> = thread::scope(|s| {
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
                    core.fractional_band_mean_d_eff() as f64,
                    core.memory_footprint_bytes() as f64 / 1024.0,
                    lat,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (m, sd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (dm, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    let (lm, _) = mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>());
    (m, sd, dm, res[0].2, lm)
}

fn eval_nasa(v: BandFVariant, ds: &CmapssData, passes: usize, seeds: &[u64]) -> (f64, f64, f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64, f64)> = thread::scope(|s| {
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
                (
                    rmse,
                    rec,
                    core.fractional_band_mean_d_eff() as f64,
                    core.memory_footprint_bytes() as f64 / 1024.0,
                    lat,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rm, rsd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (rc, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    let (dm, _) = mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.4).collect::<Vec<_>>());
    (rm, rsd, rc, dm, res[0].3, lt)
}

fn eval_waves(v: BandFVariant, seeds: &[u64]) -> (f64, f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64, f64)> = thread::scope(|s| {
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
                let deff = core.fractional_band_mean_d_eff() as f64;

                let mut ccore = DynamicEngine::new(v.make_cfg(2, 1, sd ^ 0xF119));
                let mut crng = splitmix64(sd ^ 0xC071_5CA1);
                let mut run_reg = |flip: bool, cnt: usize| -> Vec<f64> {
                    let mut accs = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        let (obs, tgts) = gen_wave_ep(&mut crng, 1.0, 1.0, 1.0, ep_len, flip);
                        ccore.start_episode();
                        let mut h = 0usize; let mut n = 0usize;
                        for t in 0..ep_len {
                            let p = ccore.step_supervised_class(&[obs[t]], tgts[t], t >= 6, true, false).0;
                            if t >= 6 { if p == tgts[t] { h += 1; } n += 1; }
                        }
                        let acc = h as f64 * 100.0 / n.max(1) as f64;
                        let _ = ccore.end_episode_score((acc / 100.0) as f32, true);
                        accs.push(acc);
                    }
                    accs
                };
                let ra = run_reg(false, 180);
                let rb = run_reg(true, 180);
                let rret = run_reg(false, 40);
                let t40 = |x: &[f64]| x[x.len() - 40..].iter().sum::<f64>() / 40.0;
                (zs[0], zs_m, 0.5 * (t40(&ra) + t40(&rb)), rret[..12].iter().sum::<f64>() / 12.0, deff)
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
    )
}

fn eval_cartpole(v: BandFVariant, seeds: &[u64]) -> (f64, f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, 2, sd));
                let mut rng = splitmix64(sd ^ 0xCA27_901E);
                let mut phase_tr = Vec::new();
                let mut phase_ev = Vec::new();
                for (flipped, cnt) in [(false, 140usize), (true, 140), (false, 80)] {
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
                        let _ = core.end_episode_score(((env.steps as f32) / 140.0).clamp(0.0, 1.0), true);
                        surv.push(env.steps as f64);
                    }
                    phase_tr.push(surv[surv.len() - 40..].iter().sum::<f64>() / 40.0);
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
                    0.5 * (phase_tr[0] + phase_tr[1]),
                    phase_tr[2],
                    0.5 * (phase_ev[0] + phase_ev[1]),
                    phase_ev[2],
                    core.fractional_band_mean_d_eff() as f64,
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
    )
}

fn main() {
    let t0 = Instant::now();
    let seeds = [11u64, 29, 47, 73, 101];
    // H7.2 fix: include selectivity-matched OneConfig control alongside exact within-BandF Frozen d=2/3/4 vs Learnable d_eff.
    let variants = [
        BandFVariant { name: "OneConfig (BandF OFF)     ", enable: false, freeze: false, init_u: [0.0, 0.0], no_selectivity: false },
        BandFVariant { name: "OneConfig (Sel/FB OFF)    ", enable: false, freeze: false, init_u: [0.0, 0.0], no_selectivity: true  },
        BandFVariant { name: "BandF Frozen d=2 (+4f)    ", enable: true,  freeze: true,  init_u: [0.0, 0.0], no_selectivity: false },
        BandFVariant { name: "BandF Frozen d=3 (+4f)    ", enable: true,  freeze: true,  init_u: [1.0, 0.0], no_selectivity: false },
        BandFVariant { name: "BandF Frozen d=4 (+4f)    ", enable: true,  freeze: true,  init_u: [1.0, 1.0], no_selectivity: false },
        BandFVariant { name: "BandF Learnable d_eff(+4f)", enable: true,  freeze: false, init_u: [0.25, 0.25], no_selectivity: false },
    ];

    println!("==============================================================================================");
    println!("  MicroContinualCore v0.6.0 Phase M2-B — Matched-Parameter Fractional-d Stream Ablation");
    println!("  Seeds = {} | Frozen Integer d={{2,3,4}} vs Learnable d_eff in [2,4] vs OneConfig", seeds.len());
    println!("==============================================================================================");

    if let Some(raw_elec2) = try_load_elec2_data() {
        let elec2 = augment_elec2_yprev(&raw_elec2);
        println!("\n--- ELEC2 +y_prev ({} steps, 5 seeds) ---", elec2.len());
        for v in &variants {
            let (m, sd, dm, kb, us) = eval_elec2(*v, &elec2, &seeds);
            println!("  {} | Acc={:6.2}±{:4.2}% | d_eff={:4.2} | {:6.1}KB | {:5.2}us", v.name, m, sd, dm, kb, us);
        }
    } else {
        println!("\n[SKIP] ELEC2 dataset not found.");
    }

    if let Some(dir) = find_cmapss_dir() {
        let fd001 = load_cmapss_causal(&dir, "FD001", false);
        println!("\n--- NASA C-MAPSS FD001 (1 pass, 5 seeds) ---");
        for v in &variants {
            let (rm, rsd, rc, dm, kb, us) = eval_nasa(*v, &fd001, 1, &seeds);
            println!("  {} | RMSE={:5.2}±{:4.2} | CritRec={:5.1}% | d_eff={:4.2} | {:6.1}KB | {:5.2}us", v.name, rm, rsd, rc, dm, kb, us);
        }

        let fd004 = load_cmapss_causal(&dir, "FD004", true);
        println!("\n--- NASA C-MAPSS FD004 (1 pass, 6 regimes, 5 seeds) ---");
        for v in &variants {
            let (rm, rsd, rc, dm, kb, us) = eval_nasa(*v, &fd004, 1, &seeds);
            println!("  {} | RMSE={:5.2}±{:4.2} | CritRec={:5.1}% | d_eff={:4.2} | {:6.1}KB | {:5.2}us", v.name, rm, rsd, rc, dm, kb, us);
        }
    } else {
        println!("\n[SKIP] NASA CMAPSSData not found.");
    }

    println!("\n--- Waves (Full / ZeroShot / Continual / Return, 5 seeds) ---");
    for v in &variants {
        let (f, zs, cont, ret, dm) = eval_waves(*v, &seeds);
        println!("  {} | Full={:5.1}% | ZS={:5.1}% | Cont={:5.1}% | Ret={:5.1}% | d_eff={:4.2}", v.name, f, zs, cont, ret, dm);
    }

    println!("\n--- CartPole-v1 Non-Stationary RL (PhaseTr / RetTr / Eval / RetEval, 5 seeds) ---");
    for v in &variants {
        let (pt, rt, pe, re, dm) = eval_cartpole(*v, &seeds);
        println!("  {} | Tr={:5.1} | RetTr={:5.1} | Ev={:5.1} | RetEv={:5.1} | d_eff={:4.2}", v.name, pt, rt, pe, re, dm);
    }

    println!("\nM2-B Stream Ablation completed in {:.2}s.", t0.elapsed().as_secs_f64());
}
