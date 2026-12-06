//! Stage 6 External Oracle Stream Exporter.
//!
//! Runs deterministic online prequential streams (binary drift, 4-class cortical drift,
//! and nonlinear regression drift), exports row-by-row CSVs under `target/oracle_streams/`,
//! and writes `target/oracle_streams/summary.json` with Rust-computed metrics for
//! exact (`< 1e-5`) verification against independent `numpy`/`scikit-learn` oracles.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use micro_continual_core::fixed_point::{FixedCayleyCore, Q39_24, Q8_24, FIXED_2D_SLOTS};
use micro_continual_core::math::{rational_probs_p4_into, splitmix64};
use micro_continual_core::modular::config::EngineConfig;
use micro_continual_core::modular::engine::DynamicEngine;
use micro_continual_core::modular::heads::eval_continuous_cauchy_kernel_and_grads;
use micro_continual_core::modular::input::spatial_d4_project;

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

fn write_kernel_reference(dir: &Path) {
    // 1. Cauchy kernel + derivatives across 6 parameter tuples
    let cauchy_cases: Vec<String> = [
        (-0.85_f32, -0.4_f32, 0.1_f32, 0.3_f32, 0.0_f32, false),
        (0.45, 0.25, -0.2, 0.65, 0.0, true),
        (0.75, -0.1, 0.25, -0.45, 0.85, true),
        (-0.3, 0.6, 0.0, 0.9, 0.75, false),
        (1.2, -0.9, 0.15, -1.1, 0.0, true),
        (0.0, 0.0, 0.2, 0.0, 0.5, true),
    ]
    .iter()
    .map(|&(z, s, po, ar, rho, ex)| {
        let (k, mc, si, dz, ds, sj, dg) =
            eval_continuous_cauchy_kernel_and_grads(z, s, po, ar, rho, ex, false);
        format!(
            "{{ \"z\": {z:.9}, \"s\": {s:.9}, \"prev_ou\": {po:.9}, \"a_raw\": {ar:.9}, \"rho\": {rho:.9}, \"exact\": {ex}, \"kernel\": {k:.9}, \"mu_cond\": {mc:.9}, \"sig_innov\": {si:.9}, \"dlogk_dz\": {dz:.9}, \"dlogk_ds\": {ds:.9}, \"sig_j\": {sj:.9}, \"dsig_ds\": {dg:.9} }}"
        )
    })
    .collect();

    // 2. SpatialD4 deterministic 5x5 grid
    let mut grid = [0.0_f32; 25];
    for (i, g) in grid.iter_mut().enumerate() {
        *g = ((i * 7 % 17) as f32) * 0.19 - 1.2;
    }
    let mut d4_feat = [0.0_f32; 16];
    let _ = spatial_d4_project(&grid, 5, &mut d4_feat);
    let grid_s: Vec<String> = grid.iter().map(|v| format!("{v:.9}")).collect();
    let d4_s: Vec<String> = d4_feat.iter().map(|v| format!("{v:.9}")).collect();

    // 3. Rational p=4 probs
    let p4_inputs = [
        [0.5_f32, -0.3, 1.2, -2.0],
        [-3.0, -3.0, -3.0, -3.0],
        [4.0, -1.5, 0.0, 2.25],
        [-12.0, 0.1, -0.2, 0.0],
    ];
    let mut p4_cases = Vec::new();
    for &inp in &p4_inputs {
        let mut pr = [0.0_f32; 4];
        let mut psi = [0.0_f32; 4];
        rational_probs_p4_into(&inp, &mut pr, &mut psi);
        let ins: Vec<String> = inp.iter().map(|v| format!("{v:.9}")).collect();
        let prs: Vec<String> = pr.iter().map(|v| format!("{v:.9}")).collect();
        let psis: Vec<String> = psi.iter().map(|v| format!("{v:.9}")).collect();
        p4_cases.push(format!(
            "{{ \"logits\": [{}], \"probs\": [{}], \"psi\": [{}] }}",
            ins.join(", "),
            prs.join(", "),
            psis.join(", ")
        ));
    }

    // 4. 30-step FixedCayleyCore zero-drive unitary rotation
    let mut fc = FixedCayleyCore::new(2, 2, 603);
    fc.in_w.fill(Q8_24(0));
    let mut omegas = Vec::with_capacity(FIXED_2D_SLOTS);
    let mut init_xy = Vec::with_capacity(FIXED_2D_SLOTS);
    for k in 0..FIXED_2D_SLOTS {
        let x0 = 0.5_f32 + 0.02 * (k as f32);
        let y0 = -0.35_f32;
        let w = fc.omega[k].to_f32_boundary();
        let t = w * 0.5;
        let c = (1.0 - t * t) / (1.0 + t * t);
        let s = (2.0 * t) / (1.0 + t * t);
        fc.lc_cache[k] = Q8_24::from_f32_boundary(c);
        fc.ls_cache[k] = Q8_24::from_f32_boundary(s);
        fc.b_state[2 * k] = Q8_24::from_f32_boundary(x0);
        fc.b_state[2 * k + 1] = Q8_24::from_f32_boundary(y0);
        omegas.push(format!("{:.9}", fc.omega[k].to_f32_boundary()));
        init_xy.push(format!("[{:.9}, {:.9}]", fc.b_state[2 * k].to_f32_boundary(), fc.b_state[2 * k + 1].to_f32_boundary()));
    }
    let zero_x = [Q39_24(0), Q39_24(0)];
    for _ in 0..30usize {
        fc.forward_q(&zero_x, false, false);
    }
    let final_xy: Vec<String> = (0..FIXED_2D_SLOTS)
        .map(|k| format!("[{:.9}, {:.9}]", fc.b_state[2 * k].to_f32_boundary(), fc.b_state[2 * k + 1].to_f32_boundary()))
        .collect();

    let json = format!(
        concat!(
            "{{\n",
            "  \"cauchy_cases\": [{}],\n",
            "  \"spatial_d4\": {{ \"side\": 5, \"grid\": [{}], \"features\": [{}] }},\n",
            "  \"p4_cases\": [{}],\n",
            "  \"q24_rotation\": {{ \"steps\": 30, \"omegas\": [{}], \"init_xy\": [{}], \"final_xy\": [{}] }}\n",
            "}}\n"
        ),
        cauchy_cases.join(", "),
        grid_s.join(", "),
        d4_s.join(", "),
        p4_cases.join(", "),
        omegas.join(", "),
        init_xy.join(", "),
        final_xy.join(", ")
    );
    fs::write(dir.join("kernel_reference.json"), json).expect("write kernel_reference.json");
}

fn main() {
    let dir = Path::new("target/oracle_streams");
    fs::create_dir_all(dir).expect("create target/oracle_streams");

    let (bin_acc, bin_f1, bin_ram) = export_binary_drift(dir);
    let (mc_acc, mc_f1, mc_ram) = export_multiclass_cortical(dir);
    let (reg_rmse, reg_ram) = export_reg_drift(dir);
    write_kernel_reference(dir);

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
