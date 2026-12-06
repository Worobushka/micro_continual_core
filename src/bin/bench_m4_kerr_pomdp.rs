// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Benchmark M4-B: HardPOMDP v2 (`strict_honest`, 15% indistinguishable glitch, hidden cue,
//! delayed sparse reward, 10 seeds, noisy unlabeled cloze logs without UnseenHoldout leak):
//! - `OneConfig (Kerr OFF, SpinorEncoder -> DynamicEngine)`
//! - `EpisodicKerr Overlay (No Cloze)`
//! - `EpisodicKerr Overlay (+ Noisy Cloze)`
//! - `Control: Reward-Shuffle (EpisodicKerr)`
//! + Active-Bank Bit-30 SEU injection check.

use std::time::Instant;

use micro_continual_core::env_hard_pomdp::{
    unlabeled_domain_cloze_logs_noisy, HardPomdpConfig, HardPomdpV2, HardRegime, ParaphraseSplit,
    NUM_ENV_ACTIONS,
};
use micro_continual_core::math::{sanitize_and_normalize_unit, splitmix64, SpinorEncoder};
use micro_continual_core::modular::{
    DynamicEngine, EngineConfig, FaultInjectable, FloatArena, KerrEpisodicOverlay, SeuTarget,
};

#[derive(Clone, Copy)]
enum Mode {
    OneConfigNoKerr,
    KerrNoCloze,
    KerrNoisyCloze,
    RewardShuffle,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::OneConfigNoKerr => "OneConfig (Kerr OFF, RL)         ",
            Self::KerrNoCloze => "EpisodicKerr (No Cloze)          ",
            Self::KerrNoisyCloze => "EpisodicKerr (+ Noisy Cloze)     ",
            Self::RewardShuffle => "Control: Reward-Shuffle (Kerr)   ",
        }
    }
}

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
    (med, (s[(3 * n) / 4] - s[n / 4]).max(0.0))
}

fn tail_pct(solved: &[bool], k: usize) -> f64 {
    let n = solved.len().min(k);
    if n == 0 {
        return 0.0;
    }
    let sl = &solved[solved.len() - n..];
    (sl.iter().filter(|&&b| b).count() as f64) * 100.0 / (n as f64)
}

fn run_seed(mode: Mode, seed: u64, cloze_logs: &[String]) -> (f64, f64, f64, f64, f64, bool) {
    let ep_n = 180usize;
    let glitch = 15u8;
    let mut rng = splitmix64(seed ^ 0xB4B4_0001);
    let t0 = Instant::now();
    let mut total_steps = 0u64;

    if matches!(mode, Mode::OneConfigNoKerr) {
        let enc = SpinorEncoder::new(8, 9);
        let mut eng = DynamicEngine::new(EngineConfig::one_config(NUM_ENV_ACTIONS, enc.dim, seed));
        let mut obs_vec = vec![0.0_f32; enc.dim];
        let mut tmp_sem = vec![0.0_f32; enc.half_dim];
        let mut slots = Vec::with_capacity(128);
        let mut fin_ok = true;

        let mut run_phase = |reg: HardRegime, sp: ParaphraseSplit, cnt: usize, sd: u64, train: bool| -> Vec<bool> {
            let mut res = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let mut ep = HardPomdpV2::generate(sd + i as u64, HardPomdpConfig::strict_honest(reg, glitch, sp));
                eng.start_episode();
                let mut obs = ep.initial_observation();
                let mut solved = false;
                while ep.step_idx < ep.config.max_steps {
                    enc.encode_text_into(&obs, &mut obs_vec, &mut slots, &mut tmp_sem);
                    sanitize_and_normalize_unit(&mut obs_vec, 8.0);
                    let (act, conf) = eng.decide_rl(&obs_vec, train, false, false);
                    if !conf.is_finite() {
                        fin_ok = false;
                    }
                    total_steps += 1;
                    let sr = ep.step(act);
                    let out = sr.get();
                    eng.observe_rl_reward(out.reward, &obs_vec, out.done, train);
                    if out.done {
                        solved = out.solved;
                        break;
                    }
                    obs = out.observation.clone();
                }
                let _ = eng.end_episode_score(if solved { 1.0 } else { 0.0 }, train);
                res.push(solved);
            }
            res
        };

        let sb = seed * 100_000;
        let sa = run_phase(HardRegime::Alpha, ParaphraseSplit::CanonicalTrain, ep_n, sb + 1, true);
        let sh = run_phase(HardRegime::Alpha, ParaphraseSplit::UnseenHoldout, 60, sb + 10_000, false);
        let s_b = run_phase(HardRegime::Beta, ParaphraseSplit::CanonicalTrain, ep_n, sb + 20_000, true);
        let sg = run_phase(HardRegime::Gamma, ParaphraseSplit::CanonicalTrain, ep_n, sb + 30_000, true);
        let sr = run_phase(HardRegime::Alpha, ParaphraseSplit::CanonicalTrain, 100, sb + 40_000, true);
        let sh2 = run_phase(HardRegime::Alpha, ParaphraseSplit::UnseenHoldout, 60, sb + 50_000, false);
        // Consistent explicit Active Bit-30 SEU probe check across all modes
        eng.inject_bit30_seu(SeuTarget::StateAndWeights {
            bank_idx: eng.regime.active_idx(),
            slot_idx: 0,
        });
        let scrubbed = eng.scrub_all_seu();
        if scrubbed == 0 {
            fin_ok = false;
        }
        let online = (tail_pct(&sa, 60) + tail_pct(&s_b, 60) + tail_pct(&sg, 60)) / 3.0;
        let holdout = 0.5 * (tail_pct(&sh, 60) + tail_pct(&sh2, 60));
        let ret = tail_pct(&sr, 80);
        let ram_kb = eng.memory_footprint_bytes() as f64 / 1024.0;
        let us = (t0.elapsed().as_nanos() as f64 / 1000.0) / total_steps.max(1) as f64;
        return (online, holdout, ret, ram_kb, us, fin_ok);
    }

    let mut ov = KerrEpisodicOverlay::new(NUM_ENV_ACTIONS, 4, seed);
    if matches!(mode, Mode::KerrNoisyCloze) {
        ov.adapt_unlabeled_cloze(cloze_logs, 3);
    } else {
        ov.freeze_encoder();
    }
    let shuffle = matches!(mode, Mode::RewardShuffle);
    let mut fin_ok = true;

    let mut run_phase = |reg: HardRegime, sp: ParaphraseSplit, cnt: usize, sd: u64, train: bool, do_seu: bool| -> Vec<bool> {
        let mut res = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let mut ep = HardPomdpV2::generate(sd + i as u64, HardPomdpConfig::strict_honest(reg, glitch, sp));
            ov.start_episode();
            let mut obs = ep.initial_observation();
            let mut ep_ret = 0.0_f32;
            let mut solved = false;
            while ep.step_idx < ep.config.max_steps {
                let seu = do_seu && (total_steps % 200 == 150);
                let (act, conf) = ov.decide_text(&obs, train, seu, seu);
                if !conf.is_finite() {
                    fin_ok = false;
                }
                total_steps += 1;
                let sr = ep.step(act);
                let out = sr.get();
                let r = if shuffle && train {
                    rng = splitmix64(rng);
                    if (rng & 1) == 0 { 1.0 } else { -1.0 }
                } else {
                    out.reward
                };
                ov.observe_step_reward(r);
                ep_ret += r;
                if out.done {
                    solved = out.solved;
                    break;
                }
                obs = out.observation.clone();
            }
            let feed_solved = if shuffle && train {
                rng = splitmix64(rng);
                (rng & 1) == 0
            } else {
                solved
            };
            let _ = ov.end_episode_with_solved(ep_ret, feed_solved, train);
            res.push(solved);
        }
        res
    };

    let sb = seed * 100_000;
    let sa = run_phase(HardRegime::Alpha, ParaphraseSplit::CanonicalTrain, ep_n, sb + 1, true, false);
    let sh = run_phase(HardRegime::Alpha, ParaphraseSplit::UnseenHoldout, 60, sb + 10_000, false, false);
    let s_b = run_phase(HardRegime::Beta, ParaphraseSplit::CanonicalTrain, ep_n, sb + 20_000, true, false);
    let sg = run_phase(HardRegime::Gamma, ParaphraseSplit::CanonicalTrain, ep_n, sb + 30_000, true, false);
    let sr = run_phase(HardRegime::Alpha, ParaphraseSplit::CanonicalTrain, 100, sb + 40_000, true, false);
    let sh2 = run_phase(HardRegime::Alpha, ParaphraseSplit::UnseenHoldout, 60, sb + 50_000, false, false);

    // Consistent explicit Active Bit-30 SEU probe check + recovery across all modes
    ov.inject_bit30_seu(SeuTarget::StateAndWeights {
        bank_idx: ov.engine.regime.active_idx(),
        slot_idx: 0,
    });
    let scrubbed = ov.scrub_all_seu();
    if scrubbed == 0 || !ov.belief.state.iter().all(|v| v.is_finite()) || !ov.engine.arena.as_slice().iter().all(|v| v.is_finite()) {
        fin_ok = false;
    }

    let online = (tail_pct(&sa, 60) + tail_pct(&s_b, 60) + tail_pct(&sg, 60)) / 3.0;
    let holdout = 0.5 * (tail_pct(&sh, 60) + tail_pct(&sh2, 60));
    let ret = tail_pct(&sr, 80);
    let ram_kb = ov.memory_footprint_bytes() as f64 / 1024.0;
    let us = (t0.elapsed().as_nanos() as f64 / 1000.0) / total_steps.max(1) as f64;
    (online, holdout, ret, ram_kb, us, fin_ok)
}

fn main() {
    println!("=== MicroContinualCore v0.6.0 M4-B HardPOMDP v2 Benchmark (strict_honest, glitch=15%, 10 seeds) ===");
    let cloze_logs = unlabeled_domain_cloze_logs_noisy();
    let modes = [
        Mode::OneConfigNoKerr,
        Mode::KerrNoCloze,
        Mode::KerrNoisyCloze,
        Mode::RewardShuffle,
    ];
    let n_seeds = 10usize;
    for mode in modes {
        let mut onl = Vec::with_capacity(n_seeds);
        let mut hld = Vec::with_capacity(n_seeds);
        let mut ret = Vec::with_capacity(n_seeds);
        let mut ram = Vec::with_capacity(n_seeds);
        let mut lat = Vec::with_capacity(n_seeds);
        let mut ok_all = true;
        for s in 0..n_seeds {
            let (o, h, r, kb, us, ok) = run_seed(mode, 20_000 + s as u64, &cloze_logs);
            onl.push(o);
            hld.push(h);
            ret.push(r);
            ram.push(kb);
            lat.push(us);
            if !ok {
                ok_all = false;
            }
        }
        let (mo, so) = mean_std(&onl);
        let (mh, sh) = mean_std(&hld);
        let (med_h, iqr_h) = median_iqr(&hld);
        let (mr, sr) = mean_std(&ret);
        let (mkb, _) = mean_std(&ram);
        let (mus, _) = mean_std(&lat);
        println!(
            "{} | Online={:5.1}±{:4.1}% | Holdout={:5.1}±{:4.1}% (med {:4.1}[{:4.1}]) | Ret={:5.1}±{:4.1}% | RAM={:6.1}KB | {:5.2}us | fin={}",
            mode.label(), mo, so, mh, sh, med_h, iqr_h, mr, sr, mkb, mus, ok_all
        );
    }
}
