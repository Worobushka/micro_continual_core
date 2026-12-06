// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Core regression & capability benchmark suite for clean `MicroContinualCore v0.6.0` (`DynamicEngine` / `StaticEngine`).
//!
//! Run:
//!   cargo run --release --bin bench_m1_suite

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;
use std::time::Instant;

use micro_continual_core::math::{rand_signed_f32, rand_unit_f32, splitmix64};
use micro_continual_core::{
    AsymmetricScoreLoss, DynamicEngine, EngineConfig, FaultInjectable, HuberLoss, SeuTarget,
    StaticEngine,
};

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

// ============================================================================
// Data Loaders (Identical to `bench_step8_v050.rs`)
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

fn shuffle_data_labels(data: &[(Vec<f32>, usize)], seed: u64) -> Vec<(Vec<f32>, usize)> {
    let mut ys: Vec<usize> = data.iter().map(|d| d.1).collect();
    let mut rng = splitmix64(seed ^ 0x540F_F1E1);
    for i in (1..ys.len()).rev() {
        rng = splitmix64(rng);
        let j = (rng as usize) % (i + 1);
        ys.swap(i, j);
    }
    data.iter().zip(ys.into_iter()).map(|((x, _), y)| (x.clone(), y)).collect()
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

// ============================================================================
// Common Runner Trait for Clean v0.6.0 `DynamicEngine`
// ============================================================================

trait ParityModel: Clone + Send {
    fn create(num_classes: usize, raw_in_dim: usize, seed: u64) -> Self;
    fn start_episode(&mut self);
    fn step_supervised_class(&mut self, x: &[f32], y: usize, has_t: bool, train: bool, seu: bool) -> (usize, f32);
    fn step_supervised_reg(&mut self, x: &[f32], y: f32, has_t: bool, train: bool, seu: bool) -> f32;
    fn decide_rl(&mut self, x: &[f32], train: bool, inj_seu: bool, seu_guard: bool) -> (usize, f32);
    fn observe_rl_reward(&mut self, r: f32, next_obs: &[f32], done: bool, train: bool);
    fn end_episode_score(&mut self, score_01: f32, train: bool) -> bool;
    fn inject_seu(&mut self);
    fn mem_kb(&self) -> f64;
}

impl ParityModel for DynamicEngine {
    fn create(na: usize, rin: usize, sd: u64) -> Self {
        Self::new(EngineConfig::one_config(na, rin, sd))
    }
    fn start_episode(&mut self) { DynamicEngine::start_episode(self); }
    fn step_supervised_class(&mut self, x: &[f32], y: usize, ht: bool, tr: bool, seu: bool) -> (usize, f32) {
        DynamicEngine::step_supervised_class(self, x, y, ht, tr, seu)
    }
    fn step_supervised_reg(&mut self, x: &[f32], y: f32, ht: bool, tr: bool, seu: bool) -> f32 {
        DynamicEngine::step_supervised_reg(self, x, y, ht, tr, seu)
    }
    fn decide_rl(&mut self, x: &[f32], tr: bool, inj: bool, seu: bool) -> (usize, f32) {
        DynamicEngine::decide_rl(self, x, tr, inj, seu)
    }
    fn observe_rl_reward(&mut self, r: f32, no: &[f32], done: bool, tr: bool) {
        DynamicEngine::observe_rl_reward(self, r, no, done, tr);
    }
    fn end_episode_score(&mut self, sc: f32, tr: bool) -> bool {
        DynamicEngine::end_episode_score(self, sc, tr)
    }
    fn inject_seu(&mut self) {
        // C5 fix: always strike the ACTUAL active bank!
        let active_b = self.regime.active_bank;
        self.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: active_b, slot_idx: 0 });
    }
    fn mem_kb(&self) -> f64 { self.memory_footprint_bytes() as f64 / 1024.0 }
}

// ============================================================================
// Suites
// ============================================================================

fn eval_causal_prefix_6000<M: ParityModel>() -> (usize, usize) {
    let mut passed = 0usize;
    let total = 6000usize;
    let mut rng = splitmix64(0xCA05_A100);
    for ep in 0..100usize {
        let len = 60usize;
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            seq.push([
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
                rand_signed_f32(&mut rng),
            ]);
        }
        let mut ref_core = M::create(3, 4, 777);
        ref_core.start_episode();
        let mut ref_bits: Vec<(usize, u32)> = Vec::with_capacity(len);
        for t in 0..len {
            let out = match ep % 3 {
                0 => { let (c, p) = ref_core.step_supervised_class(&seq[t], t % 3, true, true, false); (c, p.to_bits()) }
                1 => { let r = ref_core.step_supervised_reg(&seq[t], 0.5, true, true, false); (0, r.to_bits()) }
                _ => { let (a, p) = ref_core.decide_rl(&seq[t], true, false, false); ref_core.observe_rl_reward(0.1, &[], false, true); (a, p.to_bits()) }
            };
            ref_bits.push(out);
        }
        for t_cut in 0..len {
            let mut probe = M::create(3, 4, 777);
            probe.start_episode();
            let mut ok = true;
            for t in 0..len {
                let nan_x = [f32::NAN; 4];
                let inp = if t <= t_cut { &seq[t] } else { &nan_x };
                let out = match ep % 3 {
                    0 => { let (c, p) = probe.step_supervised_class(inp, t % 3, t <= t_cut, t <= t_cut, false); (c, p.to_bits()) }
                    1 => { let r = probe.step_supervised_reg(inp, 0.5, t <= t_cut, t <= t_cut, false); (0, r.to_bits()) }
                    _ => {
                        let (a, p) = probe.decide_rl(inp, t <= t_cut, false, false);
                        if t <= t_cut { probe.observe_rl_reward(0.1, &[], false, true); }
                        (a, p.to_bits())
                    }
                };
                if t <= t_cut && out != ref_bits[t] { ok = false; break; }
            }
            if ok { passed += 1; }
        }
    }
    (passed, total)
}

fn eval_elec2<M: ParityModel>(data: &[(Vec<f32>, usize)], seeds: &[u64]) -> (f64, f64, f64, f64) {
    let d_in = data[0].0.len();
    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = M::create(2, d_in, sd);
                core.start_episode();
                let mut hits = 0usize;
                let t0 = Instant::now();
                for (x, y) in data {
                    let (p, _) = core.step_supervised_class(x, *y, true, true, false);
                    if p == *y { hits += 1; }
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / data.len() as f64;
                (hits as f64 * 100.0 / data.len() as f64, core.mem_kb(), lat)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (m, sd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (lm, _) = mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>());
    (m, sd, res[0].1, lm)
}

fn eval_nasa<M: ParityModel>(ds: &CmapssData, passes: usize, seu: bool, shuf: bool, seeds: &[u64]) -> (f64, f64, f64, f64, f64, bool) {
    let mut flat_ruls: Vec<f32> = Vec::new();
    if shuf {
        for u in &ds.train { for &r in &u.true_rul { flat_ruls.push(r / CMAPSS_RUL_MAX); } }
        let mut rng = splitmix64(0x901_580F);
        for i in (1..flat_ruls.len()).rev() { rng = splitmix64(rng); let j = (rng as usize) % (i + 1); flat_ruls.swap(i, j); }
    }
    let res: Vec<(f64, f64, f64, f64, bool)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            let ds_ref = ds;
            let shuf_ref = &flat_ruls;
            s.spawn(move || {
                let mut core = M::create(2, ds_ref.in_dim, sd);
                let mut tot_c = 0usize;
                let t0 = Instant::now();
                let mut fp = 0usize;
                for pass in 0..passes {
                    let mut order: Vec<usize> = (0..ds_ref.train.len()).collect();
                    let mut rng = splitmix64(sd.wrapping_mul(131) ^ (pass as u64 + 17));
                    for i in (1..order.len()).rev() { rng = splitmix64(rng); let j = (rng as usize) % (i + 1); order.swap(i, j); }
                    for &uid in &order {
                        let unit = &ds_ref.train[uid];
                        core.start_episode();
                        for (ci, feat) in unit.feats.iter().enumerate() {
                            let yn = if shuf { let v = shuf_ref[fp % shuf_ref.len()]; fp += 1; v } else { unit.true_rul[ci] / CMAPSS_RUL_MAX };
                            let _ = core.step_supervised_reg(feat, yn, true, true, false);
                            tot_c += 1;
                        }
                    }
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / tot_c.max(1) as f64;
                let mut se = 0.0_f64; let mut tp = 0usize; let mut fn_c = 0usize; let mut any_nan = false;
                for unit in &ds_ref.test {
                    let mut m = core.clone();
                    m.start_episode();
                    let mut last_p = 0.0_f32;
                    for (ci, feat) in unit.feats.iter().enumerate() {
                        if seu && ci >= 9 && ((ci - 9) % 25 == 0) { m.inject_seu(); }
                        last_p = m.step_supervised_reg(feat, 0.0, false, false, seu);
                    }
                    if !last_p.is_finite() { any_nan = true; }
                    let p_rul = (last_p.clamp(0.0, 1.0) * CMAPSS_RUL_MAX) as f64;
                    let y = unit.end_rul as f64;
                    se += (p_rul - y) * (p_rul - y);
                    if y <= CMAPSS_CRIT_RUL as f64 { if p_rul <= CMAPSS_CRIT_RUL as f64 { tp += 1; } else { fn_c += 1; } }
                }
                let rmse = (se / ds_ref.test.len().max(1) as f64).sqrt();
                let rec = if tp + fn_c > 0 { tp as f64 * 100.0 / (tp + fn_c) as f64 } else { 0.0 };
                (rmse, rec, core.mem_kb(), lat, any_nan)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rm, rsd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (rc, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>());
    (rm, rsd, rc, res[0].2, lt, res.iter().any(|r| r.4))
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

fn eval_cartpole<M: ParityModel>(seeds: &[u64]) -> (f64, f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = M::create(2, 2, sd);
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
                (0.5 * (phase_tr[0] + phase_tr[1]), phase_tr[2], 0.5 * (phase_ev[0] + phase_ev[1]), phase_ev[2], core.mem_kb())
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>()).0,
        res[0].4,
    )
}

fn eval_repeat_prev<M: ParityModel>(k_delay: usize, seeds: &[u64]) -> (f64, f64, f64) {
    let ep_len = (k_delay + 18).max(24);
    let n_eps = 220usize + k_delay * 5;
    let res: Vec<(f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = M::create(4, 4, sd);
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
                (ep_accs[ep_accs.len() - 30..].iter().sum::<f64>() / 30.0, core.mem_kb())
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (m, sd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    (m, sd, res[0].1)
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

fn eval_dyck2<M: ParityModel>(seeds: &[u64]) -> (f64, f64, f64) {
    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = M::create(3, 4, sd);
                let mut rng = splitmix64(sd ^ 0xD7C2_0001);
                for _ in 0..1600usize {
                    let (toks, tgts, _) = gen_dyck2(&mut rng, 24, 5);
                    core.start_episode();
                    for t in 0..toks.len() {
                        let mut x = [0.0_f32; 4]; x[toks[t]] = 1.0;
                        let _ = core.step_supervised_class(&x, tgts[t], true, true, false);
                    }
                }
                let mut ah = 0usize; let mut an = 0usize; let mut d3h = 0usize; let mut d3n = 0usize;
                for _ in 0..400usize {
                    let (toks, tgts, deps) = gen_dyck2(&mut rng, 24, 5);
                    core.start_episode();
                    for t in 0..toks.len() {
                        let mut x = [0.0_f32; 4]; x[toks[t]] = 1.0;
                        let p = core.step_supervised_class(&x, 0, false, false, false).0;
                        if p == tgts[t] { ah += 1; }
                        an += 1;
                        if deps[t] >= 3 { if p == tgts[t] { d3h += 1; } d3n += 1; }
                    }
                }
                (ah as f64 * 100.0 / an as f64, d3h as f64 * 100.0 / d3n as f64, core.mem_kb())
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0, mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0, res[0].2)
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

fn eval_waves<M: ParityModel>(seeds: &[u64]) -> (f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut core = M::create(2, 1, sd);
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

                let mut ccore = M::create(2, 1, sd ^ 0xF119);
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
                let t40 = |v: &[f64]| v[v.len() - 40..].iter().sum::<f64>() / 40.0;
                (zs[0], zs_m, 0.5 * (t40(&ra) + t40(&rb)), rret[..12].iter().sum::<f64>() / 12.0)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.3).collect::<Vec<_>>()).0,
    )
}

fn main() {
    let t_start = Instant::now();
    let seeds5: [u64; 5] = [1, 2, 3, 4, 5];
    let seeds20: [u64; 20] = [
        1, 2, 3, 4, 5, 11, 29, 47, 73, 101,
        137, 173, 199, 227, 251, 281, 311, 349, 383, 419,
    ];

    println!("=================================================================================================");
    println!("  MicroContinualCore v0.6.0 — Clean Modular Core Regression & Capability Suite (bench_m1_suite)");
    println!("=================================================================================================");

    // 1. Causal Prefix Invariance (6000/6000)
    let (cp_mod, cp_tot) = eval_causal_prefix_6000::<DynamicEngine>();
    println!("\n[1] Causal Prefix Invariance:  v0.6.0 DynamicEngine = {cp_mod}/{cp_tot}");
    assert_eq!(cp_mod, cp_tot, "v0.6.0 violated Causal Prefix Invariance!");

    // 2. ELEC2 (if dataset present)
    if let Some(elec) = try_load_elec2_data() {
        let elec_y = augment_elec2_yprev(&elec);
        let elec_sh = shuffle_data_labels(&elec, 42);
        let m_raw = eval_elec2::<DynamicEngine>(&elec, &seeds5);
        let m_yp = eval_elec2::<DynamicEngine>(&elec_y, &seeds5);
        let m_sh = eval_elec2::<DynamicEngine>(&elec_sh, &seeds5);
        println!("\n[2] ELEC2 Temporal ({} rows, 5 seeds):", elec.len());
        println!("  raw      : {:5.2}±{:4.2}% ({:4.1}KB, {:4.2}us)", m_raw.0, m_raw.1, m_raw.2, m_raw.3);
        println!("  +y_{{t-1}} : {:5.2}±{:4.2}% ({:4.1}KB, {:4.2}us)", m_yp.0, m_yp.1, m_yp.2, m_yp.3);
        println!("  Shuffled : {:5.2}±{:4.2}% (chance control)", m_sh.0, m_sh.1);
    }

    // 3. NASA C-MAPSS FD001 & FD004 (3-pass; 5-seed + 20-seed variance audit for C7)
    let cmapss_dir = Path::new("CMAPSSData");
    if cmapss_dir.exists() {
        let fd1 = load_cmapss_causal(cmapss_dir, "FD001", false);
        let fd4 = load_cmapss_causal(cmapss_dir, "FD004", true);
        let m1_5 = eval_nasa::<DynamicEngine>(&fd1, 3, false, false, &seeds5);
        let m1_20 = eval_nasa::<DynamicEngine>(&fd1, 3, false, false, &seeds20);
        let m4 = eval_nasa::<DynamicEngine>(&fd4, 3, false, false, &seeds5);
        let m4_seu = eval_nasa::<DynamicEngine>(&fd4, 3, true, false, &seeds5);
        let m1_sh = eval_nasa::<DynamicEngine>(&fd1, 3, false, true, &seeds5);
        println!("\n[3] NASA C-MAPSS (3-pass):");
        println!("  FD001 (5s)  : RMSE={:5.2}±{:4.2} | EW-Rec={:5.1}% ({:4.1}KB, {:4.2}us)", m1_5.0, m1_5.1, m1_5.2, m1_5.3, m1_5.4);
        println!("  FD001 (20s) : RMSE={:5.2}±{:4.2} | EW-Rec={:5.1}% ({:4.1}KB, {:4.2}us)", m1_20.0, m1_20.1, m1_20.2, m1_20.3, m1_20.4);
        println!("  FD004 (5s)  : RMSE={:5.2}±{:4.2} | EW-Rec={:5.1}% ({:4.1}KB, {:4.2}us)", m4.0, m4.1, m4.2, m4.3, m4.4);
        println!("  FD004 SEU   : RMSE={:5.2}±{:4.2} | EW-Rec={:5.1}% | any_nan={} (Active-Bank Bit-30)", m4_seu.0, m4_seu.1, m4_seu.2, m4_seu.5);
        println!("  FD001 Shuf  : RMSE={:5.2}±{:4.2} (chance control)", m1_sh.0, m1_sh.1);
    }

    // 4. CartPole Position-Only 2D (A -> B -> A, 5 seeds)
    let cp_m = eval_cartpole::<DynamicEngine>(&seeds5);
    println!("\n[4] CartPole Position-Only 2D (A->B->A, 5 seeds):");
    println!("  v0.6.0 : TrSc={:5.1} | TrRet={:5.1} | Ev(S/R)={:5.1}/{:5.1} | RAM={:4.1}KB", cp_m.0, cp_m.1, cp_m.2, cp_m.3, cp_m.4);

    // 5. RepeatPrevious K = 4, 8, 16 (5 seeds)
    println!("\n[5] RepeatPrevious RL Delay Horizon (5 seeds):");
    for k in [4usize, 8, 16] {
        let rl_m = eval_repeat_prev::<DynamicEngine>(k, &seeds5);
        println!("  K={k:2} : {:5.1}±{:4.1}% ({:4.1}KB)", rl_m.0, rl_m.1, rl_m.2);
    }

    // 6. Dyck-2 (5 seeds)
    let dk_m = eval_dyck2::<DynamicEngine>(&seeds5);
    println!("\n[6] Dyck-2 Depth 1..5 (5 seeds):");
    println!("  v0.6.0 : All={:5.2}% | D>=3={:5.2}% | RAM={:4.1}KB", dk_m.0, dk_m.1, dk_m.2);

    // 7. Waves Superposition & Continual Flip (5 seeds)
    let w_m = eval_waves::<DynamicEngine>(&seeds5);
    println!("\n[7] Waves Superposition & Continual Flip (5 seeds):");
    println!("  v0.6.0 : ABC={:5.1}% | ZeroShot={:5.1}% | Cont={:5.1}% | Ret12={:5.1}%", w_m.0, w_m.1, w_m.2, w_m.3);

    // 8. M1 New Capabilities Throughput & Footprint Summary
    println!("\n[8] M1 Modular Capabilities:");
    let mut st_eng = StaticEngine::<12000, 4>::try_new(EngineConfig::one_config(4, 4, 42)).unwrap();
    let t0 = Instant::now();
    st_eng.start_episode();
    let x4 = [0.3_f32, -0.5, 0.2, 0.7];
    for step in 0..10_000usize {
        let _ = st_eng.step_supervised_class(&x4, step % 4, true, true, false);
    }
    let st_us = t0.elapsed().as_secs_f64() * 1e6 / 10_000.0;
    println!("  StaticEngine<12000,4> (0 heap total) : RAM={:4.1}KB | {:.2} us/step", st_eng.memory_footprint_bytes() as f64 / 1024.0, st_us);

    let mut sk4k = DynamicEngine::new(EngineConfig::high_dim_sketch(120, 4096, 8, 42));
    let x4096 = vec![0.2_f32; 4096];
    let t1 = Instant::now();
    sk4k.start_episode();
    for step in 0..1_000usize {
        let _ = sk4k.step_supervised_class(&x4096, step % 120, true, true, false);
    }
    let sk_us = t1.elapsed().as_secs_f64() * 1e6 / 1_000.0;
    println!("  CountSketch (raw_in=4096->8, C=120)  : RAM={:4.1}KB | {:.2} us/step | sleeping_v=0 B",
        sk4k.memory_footprint_bytes() as f64 / 1024.0, sk_us);

    let mut reg8 = DynamicEngine::new(EngineConfig::multi_reg(8, 12, 42));
    let x12 = [0.25_f32; 12];
    let y8 = [0.5_f32; 8];
    let mut p8 = [0.0_f32; 8];
    let hub = HuberLoss::default();
    let ssc = AsymmetricScoreLoss::default();
    let t2 = Instant::now();
    reg8.start_episode();
    for step in 0..5_000usize {
        if (step & 1) == 0 {
            let _ = reg8.step_custom_loss(&x12, &y8, true, &hub, true, false, &mut p8);
        } else {
            let _ = reg8.step_custom_loss(&x12, &y8, true, &ssc, true, false, &mut p8);
        }
    }
    let r8_us = t2.elapsed().as_secs_f64() * 1e6 / 5_000.0;
    println!("  MultiReg K=8 (Huber + S-Score)       : RAM={:4.1}KB | {:.2} us/step",
        reg8.memory_footprint_bytes() as f64 / 1024.0, r8_us);

    println!("\nv0.6.0 Core Suite completed in {:.2}s.", t_start.elapsed().as_secs_f64());
}
