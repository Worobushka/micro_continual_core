//! Stage 6 External Oracle Stream Exporter.
//!
//! Runs deterministic online prequential streams (binary drift, 4-class cortical drift,
//! and nonlinear regression drift), exports row-by-row CSVs under `target/oracle_streams/`,
//! and writes `target/oracle_streams/summary.json` with Rust-computed metrics for
//! exact (`< 1e-5`) verification against independent `numpy`/`scikit-learn` oracles.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use micro_continual_core::math::splitmix64;
use micro_continual_core::modular::config::EngineConfig;
use micro_continual_core::modular::engine::DynamicEngine;

fn compute_macro_f1(y_true: &[usize], y_pred: &[usize], num_classes: usize) -> f64 {
    let mut sum_f1 = 0.0_f64;
    for c in 0..num_classes {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            match (yt == c, yp == c) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_ += 1,
                (false, false) => {}
            }
        }
        let denom = 2 * tp + fp + fn_;
        if denom > 0 {
            sum_f1 += (2.0 * tp as f64) / (denom as f64);
        }
    }
    sum_f1 / (num_classes as f64)
}

fn export_binary_drift(dir: &Path) -> (f64, f64, usize) {
    let cfg = EngineConfig::one_config(2, 8, 42);
    let ram = DynamicEngine::new(cfg).memory_footprint_bytes();
    let mut eng = DynamicEngine::new(cfg);
    eng.start_episode();

    let path = dir.join("cls_binary_drift.csv");
    let mut w = BufWriter::new(File::create(path).expect("create cls_binary_drift.csv"));
    writeln!(w, "step,x0,x1,x2,x3,x4,x5,x6,x7,y_true,y_pred,conf").expect("hdr");

    let mut rng = splitmix64(0x1111_2222);
    let mut ys = Vec::with_capacity(1200);
    let mut ps = Vec::with_capacity(1200);
    for t in 0..1200usize {
        let mut x = [0.0_f32; 8];
        for xj in &mut x {
            rng = splitmix64(rng);
            *xj = (((rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0;
        }
        let score = if t < 600 {
            x[0] * 1.1 - x[1] * 0.9 + 0.6 * x[2] * x[3]
        } else {
            -x[0] * 0.8 + x[4] * 1.2 + 0.6 * x[5] * x[6]
        };
        let y_true = if score >= 0.0 { 1 } else { 0 };
        let (y_pred, conf) = eng.step_supervised_class(&x, y_true, true, true, true);
        ys.push(y_true);
        ps.push(y_pred);
        writeln!(
            w,
            "{},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{},{},{:.7}",
            t, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], y_true, y_pred, conf
        )
        .expect("row");
    }
    w.flush().expect("flush");
    let acc = ys.iter().zip(ps.iter()).filter(|(a, b)| a == b).count() as f64 / ys.len() as f64;
    let f1 = compute_macro_f1(&ys, &ps, 2);
    (acc, f1, ram)
}

fn export_multiclass_cortical(dir: &Path) -> (f64, f64, usize) {
    let mut cfg = EngineConfig::cortical_columns(4, 8, 4, 77);
    cfg.head.enable_rl_traces = false;
    let mut eng = DynamicEngine::new(cfg);
    let ram = eng.memory_footprint_bytes();
    eng.start_episode();

    let path = dir.join("cls_multiclass_cortical.csv");
    let mut w = BufWriter::new(File::create(path).expect("create cls_multiclass_cortical.csv"));
    writeln!(w, "step,x0,x1,x2,x3,x4,x5,x6,x7,y_true,y_pred,conf").expect("hdr");

    let mut rng = splitmix64(0x3333_4444);
    let mut ys = Vec::with_capacity(1600);
    let mut ps = Vec::with_capacity(1600);
    for t in 0..1600usize {
        let shift = if t < 800 { 0 } else { 4 };
        let cls = (t + ((t / 200) & 3)) % 4;
        let mut x = [0.0_f32; 8];
        for (j, xj) in x.iter_mut().enumerate() {
            rng = splitmix64(rng);
            let noise = (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.35;
            let active_idx = (cls + shift) % 8;
            *xj = if j == active_idx { 1.1 } else { -0.25 } + noise;
        }
        let (y_pred, conf) = eng.step_supervised_class(&x, cls, true, true, true);
        ys.push(cls);
        ps.push(y_pred);
        writeln!(
            w,
            "{},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{},{},{:.7}",
            t, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], cls, y_pred, conf
        )
        .expect("row");
    }
    w.flush().expect("flush");
    let acc = ys.iter().zip(ps.iter()).filter(|(a, b)| a == b).count() as f64 / ys.len() as f64;
    let f1 = compute_macro_f1(&ys, &ps, 4);
    (acc, f1, ram)
}

fn export_reg_drift(dir: &Path) -> (f64, usize) {
    let cfg = EngineConfig::multi_reg(1, 6, 99);
    let mut eng = DynamicEngine::new(cfg);
    let ram = eng.memory_footprint_bytes();
    eng.start_episode();

    let path = dir.join("reg_nonlinear_drift.csv");
    let mut w = BufWriter::new(File::create(path).expect("create reg_nonlinear_drift.csv"));
    writeln!(w, "step,x0,x1,x2,x3,x4,x5,y_true,y_pred").expect("hdr");

    let mut rng = splitmix64(0x5555_6666);
    let mut se_sum = 0.0_f64;
    let n = 1200usize;
    for t in 0..n {
        let mut x = [0.0_f32; 6];
        for xj in &mut x {
            rng = splitmix64(rng);
            *xj = (((rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0;
        }
        let y_true = if t < 600 {
            0.7 * x[0] - 0.5 * x[1] + 0.4 * (x[2] * x[3])
        } else {
            -0.6 * x[0] + 0.8 * x[4] + 0.35 * (x[1] * x[5])
        };
        let y_pred = eng.step_supervised_reg(&x, y_true, true, true, true);
        let diff = (y_true as f64) - (y_pred as f64);
        se_sum += diff * diff;
        writeln!(
            w,
            "{},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7}",
            t, x[0], x[1], x[2], x[3], x[4], x[5], y_true, y_pred
        )
        .expect("row");
    }
    w.flush().expect("flush");
    let rmse = (se_sum / n as f64).sqrt();
    (rmse, ram)
}

fn main() {
    let dir = Path::new("target/oracle_streams");
    fs::create_dir_all(dir).expect("create target/oracle_streams");

    let (bin_acc, bin_f1, bin_ram) = export_binary_drift(dir);
    let (mc_acc, mc_f1, mc_ram) = export_multiclass_cortical(dir);
    let (reg_rmse, reg_ram) = export_reg_drift(dir);

    let summary_path = dir.join("summary.json");
    let summary = format!(
        concat!(
            "{{\n",
            "  \"binary_drift\": {{ \"acc\": {:.9}, \"macro_f1\": {:.9}, \"ram_bytes\": {} }},\n",
            "  \"multiclass_cortical\": {{ \"acc\": {:.9}, \"macro_f1\": {:.9}, \"ram_bytes\": {} }},\n",
            "  \"reg_nonlinear_drift\": {{ \"rmse\": {:.9}, \"ram_bytes\": {} }}\n",
            "}}\n"
        ),
        bin_acc, bin_f1, bin_ram, mc_acc, mc_f1, mc_ram, reg_rmse, reg_ram
    );
    fs::write(&summary_path, summary).expect("write summary.json");
    println!(
        "Exported oracle streams -> {:?}: bin(acc={:.4}, f1={:.4}, {}B), mc(acc={:.4}, f1={:.4}, {}B), reg(rmse={:.4}, {}B)",
        dir, bin_acc, bin_f1, bin_ram, mc_acc, mc_f1, mc_ram, reg_rmse, reg_ram
    );
}
