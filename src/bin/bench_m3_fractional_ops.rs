// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Phase M3 Honest LOO Ablation & Falsification Benchmark (`v0.6.0`):
//! Strictly evaluates the two decoupled M3 primitives against `OneConfig` baseline:
//!   - M3-A (`enable_frac_cayley_powers`): Pole-free algebraic fractional Cayley powers
//!     `R^{1/3}, R^{2/3}, R^1` (with matched same-power control `p=(1,1,1)` and param-matched B1=12+4T).
//!   - M3-B (`enable_powerlaw_tail`): Rational Padé `[2/2]^2` diffusive power-law tails `K(t) ~ t^{-beta}`
//!     (with frozen-beta control vs learnable `beta_c`, BIBO-1.0).
//!
//! Benchmarks:
//!   1. Synthetic Long-Memory Fractional Process (`ARFI` power-law convolution `t^{-beta}` over L=256).
//!   2. Real-World `NASA C-MAPSS` (`FD001`, `FD002`, `FD003`, `FD004` + `RUL-Shuffle` + `Bit-30 SEU`).
//!   3. Cross-Domain Regression Guard (`ELEC2`, `RepeatPrev K=8/K=16`, `Waves`, `CartPole-v1`).
//!
//! Run:
//!   cargo run --release --bin bench_m3_fractional_ops

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;
use std::time::Instant;

use micro_continual_core::math::{rand_signed_f32, rand_unit_f32, splitmix64};
use micro_continual_core::{DynamicEngine, EngineConfig, FaultInjectable, SeuTarget};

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
struct M3Variant {
    name: &'static str,
    n_b1: usize,
    fp_on: bool,
    fp_triads: usize,
    fp_same_ctrl: bool,
    pt_on: bool,
    pt_ch: usize,
    pt_freeze: bool,
}

impl M3Variant {
    fn make_cfg(&self, num_classes: usize, raw_in_dim: usize, seed: u64) -> EngineConfig {
        let mut cfg = EngineConfig::one_config(num_classes, raw_in_dim, seed);
        cfg.backbone.n_b1_2d = self.n_b1;
        cfg.backbone.enable_frac_cayley_powers = self.fp_on;
        cfg.backbone.n_frac_power_triads = self.fp_triads;
        cfg.backbone.frac_power_same_power_ctrl = self.fp_same_ctrl;
        cfg.backbone.enable_powerlaw_tail = self.pt_on;
        cfg.backbone.n_powerlaw_channels = self.pt_ch;
        cfg.backbone.freeze_powerlaw_beta = self.pt_freeze;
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
// Track 1: Long-Memory Fractional Process (ARFI / Power-Law Kernel t^{-beta})
// ============================================================================

fn eval_arfi_fractional(v: M3Variant, beta_true: f32, seeds: &[u64]) -> (f64, f64, f64, f64) {
    // True causal power-law fractional convolution h_k = (k + 1)^{-beta_true} over L=256 on pure white noise!
    const KERN_LEN: usize = 256;
    let mut kern = [0.0_f32; KERN_LEN];
    let mut k_l2 = 0.0_f32;
    for k in 0..KERN_LEN {
        let w = ((k + 1) as f32).powf(-beta_true);
        kern[k] = w;
        k_l2 += w * w;
    }
    let inv_l2 = 1.0 / k_l2.sqrt();
    for w in &mut kern {
        *w *= inv_l2;
    }

    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            s.spawn(move || {
                let mut cfg = v.make_cfg(2, 4, sd);
                cfg.input.learn_norm = false;
                cfg.head.critic_lr = 0.05;
                let mut core = DynamicEngine::new(cfg);
                let mut rng = splitmix64(sd ^ 0xA2F1_0001 ^ ((beta_true * 1000.0) as u64));
                let n_steps = 4500usize;
                let mut xs = vec![[0.0_f32; 4]; n_steps];
                for t in 0..n_steps {
                    for j in 0..4 {
                        xs[t][j] = rand_signed_f32(&mut rng);
                    }
                }
                core.start_episode();
                let mut se_late = 0.0_f64;
                let mut cnt_late = 0usize;
                for t in 0..n_steps {
                    let mut conv0 = 0.0_f32;
                    let mut conv1 = 0.0_f32;
                    let max_k = t.min(KERN_LEN - 1);
                    for k in 0..=max_k {
                        let wk = kern[k];
                        conv0 += wk * xs[t - k][0];
                        conv1 += wk * xs[t - k][1];
                    }
                    let y = 0.85 * conv0 - 0.65 * conv1;
                    let pred = core.step_supervised_reg(&xs[t], y, t >= 64, true, false);
                    if t >= n_steps - 1200 {
                        let d = (pred - y) as f64;
                        se_late += d * d;
                        cnt_late += 1;
                    }
                }
                (
                    (se_late / cnt_late.max(1) as f64).sqrt(),
                    core.powerlaw_mean_beta() as f64,
                    core.memory_footprint_bytes() as f64 / 1024.0,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rm, rsd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (bm, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    (rm, rsd, bm, res[0].2)
}

// ============================================================================
// Track 2: NASA C-MAPSS (FD001..FD004 + RUL-Shuffle + Bit-30 SEU, canonical 3-pass)
// ============================================================================

fn eval_nasa(
    v: M3Variant,
    ds: &CmapssData,
    passes: usize,
    shuffle_rul: bool,
    inject_seu: bool,
    seeds: &[u64],
) -> (f64, f64, f64, f64, f64, f64, bool) {
    let mut flat_ruls: Vec<f32> = Vec::new();
    if shuffle_rul {
        for u in &ds.train {
            for &r in &u.true_rul {
                flat_ruls.push(r / CMAPSS_RUL_MAX);
            }
        }
        let mut rng = splitmix64(0x901_580F);
        for i in (1..flat_ruls.len()).rev() {
            rng = splitmix64(rng);
            let j = (rng as usize) % (i + 1);
            flat_ruls.swap(i, j);
        }
    }
    let res: Vec<(f64, f64, f64, f64, f64, bool)> = thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&sd| {
            let shuf_ref = &flat_ruls;
            s.spawn(move || {
                let mut core = DynamicEngine::new(v.make_cfg(2, ds.in_dim, sd));
                let mut tot_c = 0usize;
                let mut fp = 0usize;
                let mut any_nan = false;
                let t0 = Instant::now();
                for pass in 0..passes {
                    let mut order: Vec<usize> = (0..ds.train.len()).collect();
                    let mut rng = splitmix64(sd.wrapping_mul(131) ^ (pass as u64 + 17));
                    for i in (1..order.len()).rev() {
                        rng = splitmix64(rng);
                        let j = (rng as usize) % (i + 1);
                        order.swap(i, j);
                    }
                    for &uid in &order {
                        let unit = &ds.train[uid];
                        core.start_episode();
                        for (ci, feat) in unit.feats.iter().enumerate() {
                            let yn = if shuffle_rul {
                                let val = shuf_ref[fp % shuf_ref.len()];
                                fp += 1;
                                val
                            } else {
                                unit.true_rul[ci] / CMAPSS_RUL_MAX
                            };
                            let p = core.step_supervised_reg(feat, yn, true, true, false);
                            if !p.is_finite() {
                                any_nan = true;
                            }
                            tot_c += 1;
                        }
                    }
                }
                let lat = t0.elapsed().as_secs_f64() * 1e6 / tot_c.max(1) as f64;
                let mut se = 0.0_f64;
                let mut tp = 0usize;
                let mut fn_c = 0usize;
                for unit in &ds.test {
                    let mut m = core.clone();
                    m.start_episode();
                    let mut last_p = 0.0_f32;
                    for (ci, feat) in unit.feats.iter().enumerate() {
                        if inject_seu && ci >= 9 && ((ci - 9) % 25 == 0) {
                            // C5 fix: always strike the ACTUAL active bank, not sleeping banks!
                            let active_b = m.regime.active_bank;
                            m.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx: active_b, slot_idx: 0 });
                        }
                        last_p = m.step_supervised_reg(feat, 0.0, false, false, inject_seu);
                    }
                    if !last_p.is_finite() {
                        any_nan = true;
                    }
                    let p_rul = (last_p.clamp(0.0, 1.0) * CMAPSS_RUL_MAX) as f64;
                    let y = unit.end_rul as f64;
                    se += (p_rul - y) * (p_rul - y);
                    if y <= CMAPSS_CRIT_RUL as f64 {
                        if p_rul <= CMAPSS_CRIT_RUL as f64 { tp += 1; } else { fn_c += 1; }
                    }
                }
                let rmse = (se / ds.test.len().max(1) as f64).sqrt();
                let rec = if tp + fn_c > 0 { tp as f64 * 100.0 / (tp + fn_c) as f64 } else { 0.0 };
                (
                    rmse,
                    rec,
                    core.powerlaw_mean_beta() as f64,
                    core.memory_footprint_bytes() as f64 / 1024.0,
                    lat,
                    any_nan,
                )
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rm, rsd) = mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>());
    let (rc, _) = mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>());
    let (bm, _) = mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>());
    let (lt, _) = mean_sd(&res.iter().map(|r| r.4).collect::<Vec<_>>());
    let any_nan = res.iter().any(|r| r.5);
    (rm, rsd, rc, bm, res[0].3, lt, any_nan)
}

// ============================================================================
// Track 3: Cross-Domain Regression Guard (ELEC2, RepeatPrev, Waves, CartPole)
// ============================================================================

fn eval_elec2(v: M3Variant, data: &[(Vec<f32>, usize)], seeds: &[u64]) -> (f64, f64, f64, f64) {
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

fn eval_repeat_prev(v: M3Variant, k_delay: usize, seeds: &[u64]) -> (f64, f64) {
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

fn eval_cartpole(v: M3Variant, seeds: &[u64]) -> (f64, f64, f64, f64) {
    let res: Vec<(f64, f64, f64, f64)> = thread::scope(|s| {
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
                (0.5 * (phase_tr[0] + phase_tr[1]), phase_tr[2], 0.5 * (phase_ev[0] + phase_ev[1]), phase_ev[2])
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

fn eval_waves(v: M3Variant, seeds: &[u64]) -> (f64, f64, f64) {
    let res: Vec<(f64, f64, f64)> = thread::scope(|s| {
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
                (zs[0], zs_m, core.powerlaw_mean_beta() as f64)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (
        mean_sd(&res.iter().map(|r| r.0).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.1).collect::<Vec<_>>()).0,
        mean_sd(&res.iter().map(|r| r.2).collect::<Vec<_>>()).0,
    )
}

fn main() {
    let t0 = Instant::now();
    let seeds5 = [11u64, 29, 47, 73, 101];
    let seeds10 = [11u64, 29, 47, 73, 101, 137, 173, 199, 227, 251];
    let seeds20 = [
        1u64, 2, 3, 4, 5, 11, 29, 47, 73, 101,
        137, 173, 199, 227, 251, 281, 311, 349, 383, 419,
    ];

    // H7.3 fix: honest labels (M3-A adds +16 feat_dim vs OneConfig; M3-B adds 8 PT channels).
    let variants = [
        M3Variant { name: "OneConfig (M3 OFF)        ", n_b1: 16, fp_on: false, fp_triads: 0, fp_same_ctrl: false, pt_on: false, pt_ch: 0, pt_freeze: false },
        M3Variant { name: "M3-A FracPow (12+4T,+16f) ", n_b1: 12, fp_on: true,  fp_triads: 4, fp_same_ctrl: false, pt_on: false, pt_ch: 0, pt_freeze: false },
        M3Variant { name: "M3-A Ctrl p=(1,1,1) (+16f)", n_b1: 12, fp_on: true,  fp_triads: 4, fp_same_ctrl: true,  pt_on: false, pt_ch: 0, pt_freeze: false },
        M3Variant { name: "M3-B PowerLaw (Frozen +8c)", n_b1: 16, fp_on: false, fp_triads: 0, fp_same_ctrl: false, pt_on: true,  pt_ch: 8, pt_freeze: true  },
        M3Variant { name: "M3-B PowerLaw (Learn +8c) ", n_b1: 16, fp_on: false, fp_triads: 0, fp_same_ctrl: false, pt_on: true,  pt_ch: 8, pt_freeze: false },
        M3Variant { name: "M3-A + M3-B (BOTH)        ", n_b1: 12, fp_on: true,  fp_triads: 4, fp_same_ctrl: false, pt_on: true,  pt_ch: 8, pt_freeze: false },
    ];

    println!("========================================================================================================");
    println!("  MicroContinualCore v0.6.0 Phase M3 — Fractional Cayley Powers & Power-Law Tails LOO Ablation");
    println!("========================================================================================================");

    // Track 1: Long-Memory ARFI Fractional Process (Pure White-Noise Fractional Integral)
    for &bt in &[0.25_f32, 0.55_f32, 0.90_f32] {
        println!("\n--- Track 1: Long-Memory Fractional Process ARFI (white noise, true beta={bt:.2}, L=256, 5 seeds) ---");
        for v in &variants {
            let (rm, rsd, bm, kb) = eval_arfi_fractional(*v, bt, &seeds5);
            println!("  {} | RMSE={:.4}±{:.4} | mean_beta={:.2} | {:6.1}KB", v.name, rm, rsd, bm, kb);
        }
    }

    // Track 2: NASA C-MAPSS FD001..FD004 (canonical 3-pass; 20 seeds on FD001 for C7 seed-variance audit!)
    if let Some(dir) = find_cmapss_dir() {
        let fleets: [(&'static str, bool, &[u64]); 4] = [
            ("FD001", false, &seeds20),
            ("FD002", true,  &seeds5),
            ("FD003", false, &seeds5),
            ("FD004", true,  &seeds10),
        ];
        for &(name, multi, sds) in &fleets {
            if !dir.join(format!("train_{name}.txt")).exists() {
                continue;
            }
            let ds = load_cmapss_causal(&dir, name, multi);
            println!("\n--- Track 2: Real-World NASA C-MAPSS {name} (canonical 3-pass, {} seeds) ---", sds.len());
            for v in &variants {
                let (rm, rsd, rc, bm, kb, us, _) = eval_nasa(*v, &ds, 3, false, false, sds);
                println!(
                    "  {} | RMSE={:5.2}±{:4.2} | CritRec={:5.1}% | beta={:4.2} | {:6.1}KB | {:5.2}us",
                    v.name, rm, rsd, rc, bm, kb, us
                );
            }
            if name == "FD001" {
                let v_pt = variants[4];
                let (sh_rm, _, _, _, _, _, _) = eval_nasa(v_pt, &ds, 3, true, false, &seeds5);
                let (seu_rm, _, _, _, _, _, any_nan) = eval_nasa(v_pt, &ds, 3, false, true, &seeds5);
                println!("  [FD001 Anti-Leakage & Active-Bank SEU Guard on M3-B]: RUL-Shuffle RMSE={sh_rm:.2} (>40 req) | Active-Bank Bit-30 SEU RMSE={seu_rm:.2}, any_nan={any_nan}");
            }
        }
    } else {
        println!("\n[SKIP] NASA CMAPSSData not found.");
    }

    // Track 3: Cross-Domain Regression Guards (includes M3-A placebo Ctrl p=(1,1,1) per H7.3!)
    let track3_variants = [variants[0], variants[1], variants[2], variants[4], variants[5]];
    if let Some(raw_elec2) = try_load_elec2_data() {
        let elec2 = augment_elec2_yprev(&raw_elec2);
        println!("\n--- Track 3a: Real-World ELEC2 +y_prev ({} steps, 5 seeds) ---", elec2.len());
        for v in &track3_variants {
            let (m, sd, kb, us) = eval_elec2(*v, &elec2, &seeds5);
            println!("  {} | Acc={:6.2}±{:4.2}% | {:6.1}KB | {:5.2}us/step", v.name, m, sd, kb, us);
        }
    }

    println!("\n--- Track 3b: RepeatPrev RL Working Memory (K=8 & K=16, 5 seeds) ---");
    for v in &track3_variants {
        let (m8, s8) = eval_repeat_prev(*v, 8, &seeds5);
        let (m16, s16) = eval_repeat_prev(*v, 16, &seeds5);
        println!("  {} | K=8: {:6.2}±{:4.2}% | K=16: {:6.2}±{:4.2}%", v.name, m8, s8, m16, s16);
    }

    println!("\n--- Track 3c: Waves (Full / ZeroShot, 5 seeds) & CartPole-v1 (5 seeds) ---");
    for v in &track3_variants {
        let (wf, wz, wb) = eval_waves(*v, &seeds5);
        let (ct, crt, ce, cre) = eval_cartpole(*v, &seeds5);
        println!(
            "  {} | Waves Full={:5.1}% ZS={:5.1}% (b={:.2}) | CP Tr={:5.1} RetTr={:5.1} Ev={:5.1} RetEv={:5.1}",
            v.name, wf, wz, wb, ct, crt, ce, cre
        );
    }

    println!("\nPhase M3 Ablation Suite completed in {:.2}s.", t0.elapsed().as_secs_f64());
}
