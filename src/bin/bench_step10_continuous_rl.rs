// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Benchmark Suite M4-A: Continuous-Action RL (`ContinuousActorCritic`)
//! Tasks (10 seeds, honest 1-Bit Config Diff):
//! 1. Continuous Inverted Pendulum `A -> B (torque flip) -> A (retention)`
//! 2. Continuous 2D CartPole (survival / 200 steps)
//! 3. 2-Link Planar Reacher (continuous `[tau1, tau2] in [-1, 1]^2`)
//! 4. Continuous CartPole under periodic Active-Bank Bit-30 SEU (`seu_guard = true`)

use std::time::Instant;

use axiom_zero::sanitize_f32;
use micro_continual_core::math::{rand_signed_f32, splitmix64};
use micro_continual_core::modular::{DynamicEngine, EngineConfig, FaultInjectable, SeuTarget};

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let m = xs.iter().sum::<f64>() / n;
    let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
    (m, v.sqrt())
}

fn median_iqr(xs: &[f64]) -> (f64, f64) {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let med = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let q1 = s[n / 4];
    let q3 = s[(3 * n) / 4];
    (med, (q3 - q1).max(0.0))
}

#[derive(Clone, Copy)]
enum Variant {
    Full,
    WithOu,
    SingleBank,
    GaussianScore,
    RewardShuffle,
}

impl Variant {
    fn label(self) -> &'static str {
        match self {
            Self::Full => "Full ContinuousControl (Cauchy, 4B)   ",
            Self::WithOu => "1-Bit: Correlated OU (ou_rho=0.85)    ",
            Self::SingleBank => "1-Bit: Single-Bank (max_banks=1)      ",
            Self::GaussianScore => "1-Bit: Gaussian Score (placebo)       ",
            Self::RewardShuffle => "Control: Reward-Shuffle               ",
        }
    }

    fn make_cfg(self, action_dim: usize, raw_in_dim: usize, seed: u64) -> EngineConfig {
        let mut cfg = match self {
            Self::SingleBank => EngineConfig::continuous_rl(action_dim, raw_in_dim, 1, seed),
            _ => EngineConfig::continuous_rl(action_dim, raw_in_dim, 4, seed),
        };
        if matches!(self, Self::WithOu) {
            cfg.head.ou_rho = 0.85;
        }
        if matches!(self, Self::GaussianScore) {
            cfg.head.use_gaussian_score_ctrl = true;
        }
        cfg
    }
}

fn eval_pendulum_aba(var: Variant, seed: u64) -> (f64, f64, f64) {
    let cfg = var.make_cfg(1, 3, seed);
    let mut eng = DynamicEngine::new(cfg);
    let mut rng = splitmix64(seed ^ 0xA4A4_0001);
    let mut shuf_rng = splitmix64(seed ^ 0x540F_0001);
    let shuffle = matches!(var, Variant::RewardShuffle);
    let mut act = [0.0_f32; 1];

    let mut run_phase = |episodes: usize, torque_sign: f32| -> f64 {
        let mut tail_scores = Vec::new();
        for ep in 0..episodes {
            eng.start_episode();
            let mut th = (rand_signed_f32(&mut rng) * 0.35) as f64;
            let mut th_dot = (rand_signed_f32(&mut rng) * 0.25) as f64;
            let mut ep_ret = 0.0_f64;
            let steps = 100usize;
            for _t in 0..steps {
                let x = [th.cos() as f32, th.sin() as f32, (th_dot / 6.0) as f32];
                let _ = eng.decide_continuous_rl(&x, &mut act, true, false, false);
                let u = (act[0] * torque_sign) as f64;
                let th_acc = 9.81 * th.sin() + 2.5 * u - 0.1 * th_dot;
                th_dot = (th_dot + 0.025 * th_acc).clamp(-8.0, 8.0);
                th = (th + 0.025 * th_dot).clamp(-std::f64::consts::PI, std::f64::consts::PI);
                let r = (th.cos() - 0.08 * th_dot * th_dot - 0.04 * u * u) as f32;
                let fed_r = if shuffle {
                    rand_signed_f32(&mut shuf_rng) * 0.5
                } else {
                    r
                };
                eng.observe_rl_reward(fed_r, &x, false, true);
                ep_ret += r as f64;
            }
            eng.observe_rl_reward(0.0, &[1.0, 0.0, 0.0], true, true);
            let mean_step_r = ep_ret / steps as f64;
            let score01 = if shuffle {
                shuf_rng = splitmix64(shuf_rng);
                ((shuf_rng >> 40) as f32) / ((1u64 << 24) as f32)
            } else {
                sanitize_f32(((mean_step_r + 2.5) / 3.5) as f32).clamp(0.0, 1.0)
            };
            let _ = eng.end_episode_score(score01, true);
            if ep + 30 >= episodes {
                tail_scores.push(mean_step_r);
            }
        }
        tail_scores.iter().sum::<f64>() / tail_scores.len().max(1) as f64
    };

    let a1 = run_phase(140, 1.0);
    let b = run_phase(140, -1.0);
    let a2 = run_phase(100, 1.0);
    (a1, b, a2)
}

fn eval_cont_cartpole(var: Variant, seed: u64, seu_period: usize) -> (f64, u64, bool) {
    let cfg = var.make_cfg(1, 4, seed);
    let mut eng = DynamicEngine::new(cfg);
    let mut rng = splitmix64(seed ^ 0xCA70_0002);
    let mut shuf_rng = splitmix64(seed ^ 0x540F_0002);
    let shuffle = matches!(var, Variant::RewardShuffle);
    let mut act = [0.0_f32; 1];
    let mut tail = Vec::new();
    let mut total_steps = 0usize;
    let mut any_nan = false;

    for ep in 0..240usize {
        eng.start_episode();
        let mut x = (rand_signed_f32(&mut rng) * 0.05) as f64;
        let mut xd = (rand_signed_f32(&mut rng) * 0.05) as f64;
        let mut th = (rand_signed_f32(&mut rng) * 0.06) as f64;
        let mut thd = (rand_signed_f32(&mut rng) * 0.05) as f64;
        let mut surv = 0usize;

        for _ in 0..200usize {
            let inject = seu_period > 0 && total_steps > 0 && (total_steps % seu_period) == 0;
            if inject {
                let bank_idx = eng.regime.active_idx();
                eng.inject_bit30_seu(SeuTarget::StateAndWeights { bank_idx, slot_idx: 0 });
            }
            let obs = [
                (x / 2.4) as f32,
                (xd / 3.0) as f32,
                (th / 0.25) as f32,
                (thd / 3.0) as f32,
            ];
            let v = eng.decide_continuous_rl(&obs, &mut act, true, false, seu_period > 0);
            if !v.is_finite() || !act[0].is_finite() {
                any_nan = true;
            }
            let f = 10.0 * (act[0] as f64);
            let costh = th.cos();
            let sinth = th.sin();
            let total_mass = 1.1_f64;
            let pole_mass_len = 0.05_f64;
            let temp = (f + pole_mass_len * thd * thd * sinth) / total_mass;
            let th_acc = (9.8 * sinth - costh * temp) / (0.5 * (4.0 / 3.0 - 0.1 * costh * costh / total_mass));
            let x_acc = temp - pole_mass_len * th_acc * costh / total_mass;
            x += 0.02 * xd;
            xd += 0.02 * x_acc;
            th += 0.02 * thd;
            thd += 0.02 * th_acc;
            surv += 1;
            total_steps += 1;
            let done = x.abs() > 2.4 || th.abs() > 0.25 || surv >= 200;
            let r = if x.abs() > 2.4 || th.abs() > 0.25 { -1.0_f32 } else { 0.05_f32 };
            let fed_r = if shuffle { rand_signed_f32(&mut shuf_rng) * 0.5 } else { r };
            eng.observe_rl_reward(fed_r, &obs, done, true);
            if done {
                break;
            }
        }
        let cp_score = if shuffle {
            shuf_rng = splitmix64(shuf_rng);
            ((shuf_rng >> 40) as f32) / ((1u64 << 24) as f32)
        } else {
            (surv as f32 / 200.0).clamp(0.0, 1.0)
        };
        let _ = eng.end_episode_score(cp_score, true);
        if ep >= 190 {
            tail.push(surv as f64);
        }
    }
    (tail.iter().sum::<f64>() / tail.len().max(1) as f64, eng.total_seu_faults(), any_nan)
}

fn eval_2link_reacher(var: Variant, seed: u64) -> f64 {
    let cfg = var.make_cfg(2, 8, seed);
    let mut eng = DynamicEngine::new(cfg);
    let mut rng = splitmix64(seed ^ 0x2E4C_0003);
    let mut shuf_rng = splitmix64(seed ^ 0x540F_0003);
    let shuffle = matches!(var, Variant::RewardShuffle);
    let mut act = [0.0_f32; 2];
    let mut tail = Vec::new();

    for ep in 0..240usize {
        eng.start_episode();
        let mut q1 = (rand_signed_f32(&mut rng) * 0.8) as f64;
        let mut q2 = (rand_signed_f32(&mut rng) * 0.8) as f64;
        let mut dq1 = 0.0_f64;
        let mut dq2 = 0.0_f64;
        let tgt_ang = (rand_signed_f32(&mut rng) * 1.4) as f64;
        let tx = 0.75 * tgt_ang.cos();
        let ty = 0.75 * tgt_ang.sin();
        let mut sum_dist = 0.0_f64;
        let steps = 80usize;

        for t in 0..steps {
            let ex = 0.5 * q1.cos() + 0.5 * (q1 + q2).cos();
            let ey = 0.5 * q1.sin() + 0.5 * (q1 + q2).sin();
            let obs = [
                q1.cos() as f32,
                q1.sin() as f32,
                q2.cos() as f32,
                q2.sin() as f32,
                (dq1 / 4.0) as f32,
                (dq2 / 4.0) as f32,
                (tx - ex) as f32,
                (ty - ey) as f32,
            ];
            let _ = eng.decide_continuous_rl(&obs, &mut act, true, false, false);
            dq1 = (0.9 * dq1 + 0.15 * (act[0] as f64)).clamp(-4.0, 4.0);
            dq2 = (0.9 * dq2 + 0.15 * (act[1] as f64)).clamp(-4.0, 4.0);
            q1 += 0.05 * dq1;
            q2 += 0.05 * dq2;
            let ex2 = 0.5 * q1.cos() + 0.5 * (q1 + q2).cos();
            let ey2 = 0.5 * q1.sin() + 0.5 * (q1 + q2).sin();
            let dist = ((tx - ex2).powi(2) + (ty - ey2).powi(2)).sqrt();
            sum_dist += dist;
            let r = (-dist - 0.02 * (act[0] * act[0] + act[1] * act[1]) as f64) as f32;
            let fed_r = if shuffle { rand_signed_f32(&mut shuf_rng) * 0.5 } else { r };
            eng.observe_rl_reward(fed_r, &obs, t + 1 == steps, true);
        }
        let mean_d = sum_dist / steps as f64;
        let score = if shuffle {
            shuf_rng = splitmix64(shuf_rng);
            ((shuf_rng >> 40) as f32) / ((1u64 << 24) as f32)
        } else {
            (1.0 - mean_d).clamp(0.0, 1.0) as f32
        };
        let _ = eng.end_episode_score(score, true);
        if ep >= 190 {
            tail.push(-mean_d);
        }
    }
    tail.iter().sum::<f64>() / tail.len().max(1) as f64
}

fn main() {
    println!("=== MicroContinualCore v0.6.0 M4-A ContinuousActorCritic Benchmark (10 seeds) ===");
    let variants = [
        Variant::Full,
        Variant::WithOu,
        Variant::SingleBank,
        Variant::GaussianScore,
        Variant::RewardShuffle,
    ];
    let n_seeds = 10usize;
    let t0 = Instant::now();
    for var in variants {
        let mut a1s = Vec::with_capacity(n_seeds);
        let mut bs = Vec::with_capacity(n_seeds);
        let mut a2s = Vec::with_capacity(n_seeds);
        let mut cps = Vec::with_capacity(n_seeds);
        let mut rcs = Vec::with_capacity(n_seeds);
        let mut seus = Vec::with_capacity(n_seeds);
        let mut seu_missing = 0usize;
        let mut nans = 0usize;

        for s in 0..n_seeds {
            let seed = 10_000 + s as u64;
            let (a1, b, a2) = eval_pendulum_aba(var, seed);
            let (cp, _, n1) = eval_cont_cartpole(var, seed, 0);
            let rc = eval_2link_reacher(var, seed);
            let (cp_seu, faults, n2) = eval_cont_cartpole(var, seed, 200);
            a1s.push(a1);
            bs.push(b);
            a2s.push(a2);
            cps.push(cp);
            rcs.push(rc);
            if matches!(var, Variant::Full) {
                seus.push(cp_seu);
                if faults == 0 {
                    seu_missing += 1;
                }
            }
            if n1 || n2 {
                nans += 1;
            }
        }
        let (m_a1, s_a1) = mean_std(&a1s);
        let (m_b, s_b) = mean_std(&bs);
        let (m_a2, s_a2) = mean_std(&a2s);
        let (m_cp, s_cp) = mean_std(&cps);
        let (med_cp, iqr_cp) = median_iqr(&cps);
        let (m_rc, s_rc) = mean_std(&rcs);
        println!(
            "{} | Pend(A/B/A2)={:.3}±{:.3}/{:.3}±{:.3}/{:.3}±{:.3} | CartPole={:.1}±{:.1} (med {:.1}[{:.1}]) | Reacher={:.3}±{:.3} | nan={}",
            var.label(),
            m_a1, s_a1, m_b, s_b, m_a2, s_a2,
            m_cp, s_cp, med_cp, iqr_cp,
            m_rc, s_rc, nans
        );
        if matches!(var, Variant::Full) {
            let (ms, ss) = mean_std(&seus);
            println!(
                "  -> Full + Bit-30 Active SEU /200 steps on CartPole: {:.1}±{:.1} (seu_missing={})",
                ms, ss, seu_missing
            );
        }
    }
    println!("Elapsed: {:.2}s", t0.elapsed().as_secs_f64());
}
