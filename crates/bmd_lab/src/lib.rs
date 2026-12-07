// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! SIZF Littlecore — "Blind, Mute, and Deaf" (`bmd_lab`)
//! Three isolated agents (`BlindReader`, `MuteNavigator`, `BlindExecutor`) connected ONLY via
//! discrete `&[u8]` byte streams (`Channel A` & `Channel B`), zero cross-agent BPTT, zero dictionaries,
//! full 72-object 4-axis physics (`Tier 0 -> Tier 5`, `RU / EN / KZ`, `L = 1..4`).

pub mod agents;
pub mod grammar;
pub mod world;

use std::collections::BTreeSet;

use micro_continual_core::math::splitmix64;
use micro_continual_core::modular::FaultInjectable;

use crate::agents::{
    AgentRole, BmdCrew, CrewCapsules, TouchOutcome, CHAN_A_BYTES_PER_WORD, CHAN_B_LEN,
};
use crate::grammar::{
    blink_word, color_word, physics_word, sample_ood_attr_episode, sample_ood_len_episode,
    sample_train_episode, size_word, Lang, TaskSpec, Tier,
};
use crate::world::{ArenaWorld, BlinkFreq, Color, ObjSize, PhysicsKind};

#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub stage1_episodes: usize,
    pub stage2_episodes_per_tier: usize,
    pub macro_steps_per_subgoal: usize,
    pub ticks_per_macro: usize,
    pub eval_episodes_per_bucket: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            stage1_episodes: 3_600,
            stage2_episodes_per_tier: 2_400,
            macro_steps_per_subgoal: 20,
            ticks_per_macro: 3,
            eval_episodes_per_bucket: 60,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExamPerturb {
    None,
    CleanGuarded,
    SwappedMap,
    ShuffledChannelA,
    ShuffledChannelB,
    LiveBit30Seu,
}

#[derive(Clone, Copy, Debug)]
pub struct EpisodeOpts {
    pub macro_steps_per_subgoal: usize,
    pub ticks_per_macro: usize,
    pub train_sem: bool,
    pub perturb: ExamPerturb,
    pub reward_shuffle: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SeedReport {
    pub seed: u64,
    pub reward_shuffle: bool,
    pub any_nan: bool,

    pub stage1_reach_acc: f64,
    pub stage1_shuffled_chan_b: f64,
    pub stage1_nonpal_pct: f64,
    pub stage1_unique_ordered_b: usize,
    pub stage1_unique_multiset_b: usize,
    pub exec_seq_d_eff: f64,
    pub exec_seq_r_pr: f64,
    pub reader_unique_chan_a_bytes: usize,

    pub ram_reader_kb: f64,
    pub ram_nav_kb: f64,
    pub ram_exec_kb: f64,
    pub ram_total_kb: f64,
    pub q14_capsule_kb: f64,
    pub q14_full_wire_kb: f64,
    pub q14_roundtrip_retention: f64,

    pub exam_t0: f64,
    pub exam_t1: f64,
    pub exam_t2: f64,
    pub exam_t2_ventral_acc: f64,
    pub exam_t3: f64,
    pub exam_t4: f64,
    pub exam_t5: f64,
    pub exam_ru: f64,
    pub exam_en: f64,
    pub exam_kz: f64,
    pub exam_ood_attr: f64,
    pub exam_ood_len3: f64,
    pub exam_ood_len4: f64,

    pub exam_map_clean: f64,
    pub exam_swapped_map: f64,
    pub exam_chan_a_clean: f64,
    pub exam_shuffled_chan_a: f64,
    pub exam_chan_b_clean: f64,
    pub exam_shuffled_chan_b: f64,
    pub exam_seu_clean: f64,
    pub exam_seu_active: f64,
    pub seu_faults_scrubbed: u64,
    pub seu_reader_scrubbed: u64,
    pub seu_nav_scrubbed: u64,
    pub seu_exec_scrubbed: u64,
    pub clean_seu_false_positives: u64,
    pub cross_lang_chan_a_overlap: f64,

    pub transplant_clean_acc: f64,
    pub transplant_reader_acc: f64,
    pub transplant_exec_acc: f64,
}

#[inline]
fn dist(x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x0 - x1;
    let dy = y0 - y1;
    (dx * dx + dy * dy).sqrt()
}

fn check_world_finite(world: &ArenaWorld, act: [f32; 2]) -> bool {
    act[0].is_finite()
        && act[1].is_finite()
        && world.body.x.is_finite()
        && world.body.y.is_finite()
        && world.body.vx.is_finite()
        && world.body.vy.is_finite()
        && world.body.heading.is_finite()
}

pub fn shuffle_channel_a_bytes(chan_a: &mut [u8]) {
    if chan_a.len() < 2 {
        return;
    }
    if chan_a.len() == 2 {
        if chan_a[0] != chan_a[1] {
            chan_a.swap(0, 1);
        }
        return;
    }
    if chan_a.len() >= 4 && chan_a.len().is_multiple_of(CHAN_A_BYTES_PER_WORD) {
        let orig = chan_a.to_vec();
        let n_words = chan_a.len() / CHAN_A_BYTES_PER_WORD;
        for i in 0..(n_words / 2) {
            let j = n_words - 1 - i;
            for b in 0..CHAN_A_BYTES_PER_WORD {
                chan_a.swap(i * CHAN_A_BYTES_PER_WORD + b, j * CHAN_A_BYTES_PER_WORD + b);
            }
        }
        if chan_a == orig.as_slice() {
            chan_a.rotate_left(CHAN_A_BYTES_PER_WORD);
        }
        return;
    }
    let orig = chan_a.to_vec();
    chan_a.reverse();
    if chan_a == orig.as_slice() {
        chan_a.rotate_left(1);
    }
}

/// Strictly permutes `S_3` / arbitrary Channel B packets (`shuffle(pkt) != pkt` unless constant).
pub fn shuffle_channel_b_packet(pkt: &mut [u8; CHAN_B_LEN]) {
    if pkt[0] != pkt[2] {
        pkt.reverse();
    } else if pkt[0] != pkt[1] || pkt[1] != pkt[2] {
        pkt.rotate_left(1);
    }
}

#[derive(Clone, Debug)]
struct ShuffleBuffers {
    s1_steps: Vec<f32>,
    s1_scores: Vec<f32>,
    s2_ep_r: Vec<f32>,
    s2_outcomes: [Vec<TouchOutcome>; 6],
}

impl Default for ShuffleBuffers {
    fn default() -> Self {
        Self {
            s1_steps: Vec::with_capacity(256),
            s1_scores: Vec::with_capacity(256),
            s2_ep_r: Vec::with_capacity(256),
            s2_outcomes: Default::default(),
        }
    }
}

impl ShuffleBuffers {
    fn push_capped<T: Copy>(buf: &mut Vec<T>, val: T, rng: &mut u64) {
        if buf.len() < 256 {
            buf.push(val);
        } else {
            *rng = splitmix64(*rng);
            let idx = (*rng as usize) % buf.len();
            buf[idx] = val;
        }
    }

    fn sample_capped<T: Copy>(buf: &[T], fallback: T, rng: &mut u64) -> T {
        if buf.is_empty() {
            fallback
        } else {
            *rng = splitmix64(*rng);
            buf[(*rng as usize) % buf.len()]
        }
    }
}

/// Executes ONE physical Stage 1 episode (`oracle_stage1_highlight = Some(target)`, Reader asleep).
/// Strict 1-to-1 TD alignment (`decide_continuous_rl` once per macro-step, held over `ticks_per_macro`).
pub fn run_stage1_episode(
    crew: &mut BmdCrew,
    world: &mut ArenaWorld,
    target_idx: usize,
    cfg: &TrainConfig,
    opts: (bool, bool, bool),
    rng: &mut u64,
    pkt_log: &mut Vec<[u8; CHAN_B_LEN]>,
) -> (bool, bool) {
    let mut local_buf = ShuffleBuffers::default();
    run_stage1_curriculum_episode_with_bufs(
        crew,
        world,
        (&[target_idx], None),
        cfg,
        opts,
        (&mut local_buf, rng),
        pkt_log,
    )
}

fn run_stage1_curriculum_episode_with_bufs(
    crew: &mut BmdCrew,
    world: &mut ArenaWorld,
    goal: (&[usize], Option<usize>),
    cfg: &TrainConfig,
    opts: (bool, bool, bool),
    shuf_ctx: (&mut ShuffleBuffers, &mut u64),
    pkt_log: &mut Vec<[u8; CHAN_B_LEN]>,
) -> (bool, bool) {
    let (target_seq, avoid_idx) = goal;
    if target_seq.is_empty() {
        return (false, false);
    }
    let (shuf_bufs, shuf_rng) = shuf_ctx;
    let (train, reward_shuffle, shuffle_b) = opts;
    crew.navigator.reset_episode();
    crew.executor.reset_episode();
    let mut reached = false;
    let mut failed = false;
    let mut any_nan = false;
    let mut chan_b = [0u8; CHAN_B_LEN];
    let mut sub_idx = 0usize;

    let max_m = cfg.macro_steps_per_subgoal.max(1);
    while sub_idx < target_seq.len() && !failed {
        let target_idx = target_seq[sub_idx];
        for step_idx in 0..max_m {
            let map_obs = world.map_obs(Some(target_idx));
            let mut dec = crew.navigator.ground_target(&map_obs, &[], false, false);
            dec.chosen_avoid = avoid_idx;
            crew.navigator
                .emit_channel_b(&map_obs, &dec, train, false, &mut chan_b);
            pkt_log.push(chan_b);
            if shuffle_b {
                shuffle_channel_b_packet(&mut chan_b);
            }

            let _ = crew.executor.decode_channel_b(&chan_b, train, false);
            let prop = world.proprio_obs();
            let act = crew.executor.step_motor(&prop, train, false);
            if !check_world_finite(world, act) {
                any_nan = true;
            }

            let d_before = map_obs
                .objects
                .get(target_idx)
                .map(|o| dist(world.body.x, world.body.y, o.x, o.y))
                .unwrap_or(0.0);

            let mut hit_target = false;
            let mut hit_avoid = false;
            let mut hit_wrong = false;
            for _tick in 0..cfg.ticks_per_macro {
                let ev = world.step_physics(act[0], act[1]);
                if !ev.touched_objects.is_empty() {
                    let ti = if let Some(av) = avoid_idx {
                        if ev.touched_objects.contains(&av) {
                            av
                        } else if ev.touched_objects.contains(&target_idx) {
                            target_idx
                        } else {
                            ev.touched_objects[0]
                        }
                    } else if ev.touched_objects.contains(&target_idx) {
                        target_idx
                    } else {
                        ev.touched_objects[0]
                    };
                    world.mark_touched(ti);
                    let post_map = world.map_obs(None);
                    crew.navigator.observe_touch(ti, &post_map, false);
                    hit_avoid = avoid_idx == Some(ti);
                    hit_target = !hit_avoid && ti == target_idx;
                    hit_wrong = !hit_avoid && !hit_target;
                    break;
                }
            }
            if !check_world_finite(world, act) {
                any_nan = true;
            }

            let d_after = world
                .objects
                .get(target_idx)
                .map(|o| dist(world.body.x, world.body.y, o.x, o.y))
                .unwrap_or(0.0);

            let true_step_r = 3.5 * (d_before - d_after) - 0.025
                + if hit_target {
                    2.2
                } else if hit_avoid {
                    -2.0
                } else if hit_wrong {
                    -1.2
                } else {
                    0.0
                };
            let step_r = if reward_shuffle {
                ShuffleBuffers::push_capped(&mut shuf_bufs.s1_steps, true_step_r, shuf_rng);
                ShuffleBuffers::sample_capped(&shuf_bufs.s1_steps, true_step_r, shuf_rng)
            } else {
                true_step_r
            };
            let sub_done = hit_target || hit_avoid || hit_wrong || (step_idx + 1 == max_m);
            crew.navigator.observe_dorsal_reward(step_r, sub_done, train);
            crew.executor.observe_reward(step_r, sub_done, train);

            if hit_target {
                sub_idx += 1;
                if sub_idx >= target_seq.len() {
                    reached = true;
                } else {
                    // Reset ONLY RL eligibility traces between subgoals; keep `navigator.belief` intact!
                    crew.navigator.dorsal_eng.start_episode();
                    crew.executor.motor_eng.start_episode();
                }
                break;
            } else if hit_avoid || hit_wrong || step_idx + 1 == max_m {
                failed = true;
                break;
            }
        }
    }

    let true_score = if reached {
        1.0
    } else if sub_idx > 0 {
        0.45
    } else {
        0.15
    };
    let score = if reward_shuffle {
        ShuffleBuffers::push_capped(&mut shuf_bufs.s1_scores, true_score, shuf_rng);
        ShuffleBuffers::sample_capped(&shuf_bufs.s1_scores, true_score, shuf_rng)
    } else {
        true_score
    };
    crew.navigator.end_dorsal_episode(score, train);
    crew.executor.end_episode(score, train);
    (reached && !failed, any_nan)
}

/// Executes ONE complete 3-agent episode (`oracle_stage1_highlight = STRICTLY None`!).
pub fn run_full_episode(
    crew: &mut BmdCrew,
    world: &mut ArenaWorld,
    spec: &TaskSpec,
    opts: EpisodeOpts,
    swap_rng: &mut u64,
) -> (bool, bool) {
    let mut local_buf = ShuffleBuffers::default();
    let mut local_shuf_rng = splitmix64(*swap_rng ^ 0x540F_F1E0_0001);
    run_full_episode_with_bufs(crew, world, spec, opts, swap_rng, &mut local_shuf_rng, &mut local_buf)
}

fn run_full_episode_with_bufs(
    crew: &mut BmdCrew,
    world: &mut ArenaWorld,
    spec: &TaskSpec,
    opts: EpisodeOpts,
    swap_rng: &mut u64,
    shuf_rng: &mut u64,
    shuf_bufs: &mut ShuffleBuffers,
) -> (bool, bool) {
    if spec.target_seq.is_empty() {
        return (false, false);
    }
    if opts.perturb == ExamPerturb::SwappedMap {
        world.swap_map_positions(swap_rng);
    }

    let seu_guard = matches!(
        opts.perturb,
        ExamPerturb::LiveBit30Seu | ExamPerturb::CleanGuarded
    );
    crew.navigator.reset_episode();
    crew.executor.reset_episode();

    if opts.perturb == ExamPerturb::LiveBit30Seu {
        crew.inject_bit30_seu(AgentRole::Reader);
    }
    let mut chan_a = Vec::with_capacity(12);
    crew.reader
        .emit_channel_a(&spec.instruction, opts.train_sem, seu_guard, &mut chan_a);
    if opts.perturb == ExamPerturb::ShuffledChannelA {
        shuffle_channel_a_bytes(&mut chan_a);
    }

    let n_subgoals = spec.target_seq.len().max(1);
    let mut subgoal_idx = 0usize;
    let mut solved = false;
    let mut failed = false;
    let mut any_nan = false;
    let mut chan_b = [0u8; CHAN_B_LEN];

    while subgoal_idx < n_subgoals && !failed {
        if opts.perturb == ExamPerturb::LiveBit30Seu {
            crew.inject_bit30_seu(AgentRole::Navigator);
        }
        let map_obs = world.map_obs(None);
        let dec = crew
            .navigator
            .ground_target(&map_obs, &chan_a, opts.train_sem, seu_guard);
        assert!(
            !dec.stage1_oracle_used,
            "Stage 1 oracle highlight must NEVER be active in full episodes!"
        );
        let chosen_idx = dec.chosen_target;

        let mut hit_chosen_or_expected = false;
        let mut hit_avoid = false;
        let mut touched_idx: Option<usize> = None;
        let mut touched_percept = map_obs
            .objects
            .get(chosen_idx)
            .map(|o| o.perceptual)
            .unwrap_or([0.0; 10]);

        for m_step in 0..opts.macro_steps_per_subgoal.max(1) {
            if opts.perturb == ExamPerturb::LiveBit30Seu && (m_step == 0 || m_step % 5 == 0) {
                crew.inject_bit30_seu(AgentRole::Executor);
            }

            let cur_map = world.map_obs(None);
            let step_dec = crate::agents::NavDecision {
                chosen_target: chosen_idx,
                chosen_avoid: dec.chosen_avoid,
                stage1_oracle_used: false,
            };
            crew.navigator
                .emit_channel_b(&cur_map, &step_dec, false, seu_guard, &mut chan_b);
            if opts.perturb == ExamPerturb::ShuffledChannelB {
                shuffle_channel_b_packet(&mut chan_b);
            }

            let _ = crew.executor.decode_channel_b(&chan_b, false, seu_guard);
            let prop = world.proprio_obs();
            let act = crew.executor.step_motor(&prop, false, seu_guard);
            if !check_world_finite(world, act) {
                any_nan = true;
            }

            for _tick in 0..opts.ticks_per_macro {
                let ev = world.step_physics(act[0], act[1]);
                if !ev.touched_objects.is_empty() {
                    let expected = spec.target_seq[subgoal_idx];
                    let picked_ti = if let Some(av) = spec.avoid_idx {
                        if ev.touched_objects.contains(&av) {
                            av
                        } else if ev.touched_objects.contains(&expected) {
                            expected
                        } else {
                            ev.touched_objects[0]
                        }
                    } else if ev.touched_objects.contains(&expected) {
                        expected
                    } else {
                        ev.touched_objects[0]
                    };
                    world.mark_touched(picked_ti);
                    let post_map = world.map_obs(None);
                    touched_idx = Some(picked_ti);
                    crew.navigator.observe_touch(picked_ti, &post_map, seu_guard);
                    if let Some(obj) = post_map.objects.get(picked_ti) {
                        touched_percept = obj.perceptual;
                    }
                    if spec.avoid_idx == Some(picked_ti) {
                        hit_avoid = true;
                        failed = true;
                    } else if picked_ti == expected {
                        hit_chosen_or_expected = true;
                        subgoal_idx += 1;
                        if subgoal_idx >= n_subgoals {
                            solved = true;
                        }
                    } else {
                        failed = true;
                    }
                    break;
                }
            }
            if !check_world_finite(world, act) {
                any_nan = true;
            }
            if hit_chosen_or_expected || failed {
                break;
            }
        }

        if opts.train_sem && touched_idx == Some(chosen_idx) {
            let true_out = if hit_chosen_or_expected {
                TouchOutcome::Good
            } else if hit_avoid {
                TouchOutcome::AvoidHit
            } else {
                TouchOutcome::WrongObj
            };
            let tier_i = (spec.tier as usize).min(5);
            let out = if opts.reward_shuffle {
                ShuffleBuffers::push_capped(&mut shuf_bufs.s2_outcomes[tier_i], true_out, shuf_rng);
                ShuffleBuffers::sample_capped(&shuf_bufs.s2_outcomes[tier_i], true_out, shuf_rng)
            } else {
                true_out
            };
            crew.navigator
                .learn_ventral_from_outcome(touched_percept, out, seu_guard);
        }

        if !hit_chosen_or_expected {
            failed = true;
        }
    }

    if opts.train_sem {
        let true_ep_r = if solved {
            1.4
        } else if subgoal_idx > 0 {
            0.35 * (subgoal_idx as f32) - 0.5
        } else {
            -0.9
        };
        let ep_r = if opts.reward_shuffle {
            ShuffleBuffers::push_capped(&mut shuf_bufs.s2_ep_r, true_ep_r, shuf_rng);
            ShuffleBuffers::sample_capped(&shuf_bufs.s2_ep_r, true_ep_r, shuf_rng)
        } else {
            true_ep_r
        };
        crew.reader.observe_episode_outcome(ep_r, true, seu_guard);
    }

    (solved && !failed, any_nan)
}

fn eval_bucket<F>(
    crew: &mut BmdCrew,
    n_eps: usize,
    cfg: &TrainConfig,
    perturb: ExamPerturb,
    rng: &mut u64,
    mut make_ep: F,
) -> (f64, bool)
where
    F: FnMut(&mut u64) -> (ArenaWorld, TaskSpec),
{
    let mut hits = 0usize;
    let mut any_nan = false;
    let mut swap_rng = splitmix64(*rng ^ 0x57A9_0001_5EED);
    let opts = EpisodeOpts {
        macro_steps_per_subgoal: cfg.macro_steps_per_subgoal,
        ticks_per_macro: cfg.ticks_per_macro,
        train_sem: false,
        perturb,
        reward_shuffle: false,
    };
    for _ in 0..n_eps {
        let (mut w, spec) = make_ep(rng);
        let (ok, nan) = run_full_episode(crew, &mut w, &spec, opts, &mut swap_rng);
        if ok {
            hits += 1;
        }
        if nan {
            any_nan = true;
        }
    }
    (hits as f64 / n_eps.max(1) as f64, any_nan)
}

fn measure_cross_lang_chan_a_stats(crew: &mut BmdCrew) -> (f64, usize) {
    let pairs: Vec<(&str, &str, &str)> = vec![
        (color_word(Color::Red, Lang::Ru), color_word(Color::Red, Lang::En), color_word(Color::Red, Lang::Kz)),
        (color_word(Color::Blue, Lang::Ru), color_word(Color::Blue, Lang::En), color_word(Color::Blue, Lang::Kz)),
        (color_word(Color::Green, Lang::Ru), color_word(Color::Green, Lang::En), color_word(Color::Green, Lang::Kz)),
        (color_word(Color::Yellow, Lang::Ru), color_word(Color::Yellow, Lang::En), color_word(Color::Yellow, Lang::Kz)),
        (blink_word(BlinkFreq::Slow, Lang::Ru), blink_word(BlinkFreq::Slow, Lang::En), blink_word(BlinkFreq::Slow, Lang::Kz)),
        (blink_word(BlinkFreq::Medium, Lang::Ru), blink_word(BlinkFreq::Medium, Lang::En), blink_word(BlinkFreq::Medium, Lang::Kz)),
        (blink_word(BlinkFreq::Fast, Lang::Ru), blink_word(BlinkFreq::Fast, Lang::En), blink_word(BlinkFreq::Fast, Lang::Kz)),
        (physics_word(PhysicsKind::Solid, Lang::Ru), physics_word(PhysicsKind::Solid, Lang::En), physics_word(PhysicsKind::Solid, Lang::Kz)),
        (physics_word(PhysicsKind::Viscous, Lang::Ru), physics_word(PhysicsKind::Viscous, Lang::En), physics_word(PhysicsKind::Viscous, Lang::Kz)),
        (physics_word(PhysicsKind::Mobile, Lang::Ru), physics_word(PhysicsKind::Mobile, Lang::En), physics_word(PhysicsKind::Mobile, Lang::Kz)),
        (size_word(ObjSize::Small, Lang::Ru), size_word(ObjSize::Small, Lang::En), size_word(ObjSize::Small, Lang::Kz)),
        (size_word(ObjSize::Large, Lang::Ru), size_word(ObjSize::Large, Lang::En), size_word(ObjSize::Large, Lang::Kz)),
    ];
    let mut matches = 0usize;
    let mut total = 0usize;
    let mut uniq = BTreeSet::new();
    let mut chan_buf = Vec::with_capacity(4);
    let mut sym_of = |word: &str| -> usize {
        crew.reader.emit_channel_a(word, false, false, &mut chan_buf);
        let b0 = chan_buf.first().copied().unwrap_or(0) as usize;
        let b1 = chan_buf.get(1).copied().unwrap_or(0) as usize;
        b0 | (b1 << 8)
    };
    for (rw, ew, kw) in pairs {
        let sr = sym_of(rw);
        let se = sym_of(ew);
        let sk = sym_of(kw);
        uniq.insert(sr);
        uniq.insert(se);
        uniq.insert(sk);
        if sr == se {
            matches += 1;
        }
        if sr == sk {
            matches += 1;
        }
        if se == sk {
            matches += 1;
        }
        total += 3;
    }
    (matches as f64 / total.max(1) as f64, uniq.len())
}

/// Pure diagnostic readout checking whether Navigator's Ventral `ground_target` selects the right
/// object BEFORE physical execution (never passed to agents!).
fn measure_ventral_premotor_acc(crew: &mut BmdCrew, n_eps: usize, rng: &mut u64) -> f64 {
    let mut hits = 0usize;
    let mut chan_a = Vec::new();
    for _ in 0..n_eps {
        let (w, spec) = sample_train_episode(Tier::Tier2, None, rng);
        crew.navigator.reset_episode();
        crew.reader.emit_channel_a(&spec.instruction, false, false, &mut chan_a);
        let map_obs = w.map_obs(None);
        let dec = crew.navigator.ground_target(&map_obs, &chan_a, false, false);
        if dec.chosen_target == spec.target_seq[0] {
            hits += 1;
        }
    }
    hits as f64 / n_eps.max(1) as f64
}

pub fn train_and_evaluate_seed(
    seed: u64,
    cfg: &TrainConfig,
    reward_shuffle: bool,
) -> (SeedReport, BmdCrew, CrewCapsules) {
    // 1-Bit Config Diff: identical episode RNG for Main and Reward-Shuffle!
    let mut rng = splitmix64(seed ^ 0x600D_0001);
    let mut shuf_rng = splitmix64(seed ^ 0x540F_F1E0_0001);
    let mut shuf_bufs = ShuffleBuffers::default();
    let mut crew = BmdCrew::new(seed);
    let mut any_nan = false;

    // ------------------------------------------------------------------------
    // STAGE 1: Navigator Dorsal + Executor Motor (Reader asleep, highlight ON)
    // Includes single-target, avoid+take, and 2-step sequential episodes so
    // feat[23..30] (avoid geometry + CayleyBeliefState) genuinely train.
    // ------------------------------------------------------------------------
    let mut dummy_log = Vec::new();
    for ep in 0..cfg.stage1_episodes {
        let tier = if ep * 3 < cfg.stage1_episodes {
            Tier::Tier0
        } else if ep * 9 < cfg.stage1_episodes * 5 {
            Tier::Tier2
        } else {
            match ep % 4 {
                1 => Tier::Tier3,
                3 => Tier::Tier4,
                _ => Tier::Tier2,
            }
        };
        let (mut w, spec) = sample_train_episode(tier, None, &mut rng);
        let (_ok, nan) = run_stage1_curriculum_episode_with_bufs(
            &mut crew,
            &mut w,
            (&spec.target_seq, spec.avoid_idx),
            cfg,
            (true, reward_shuffle, false),
            (&mut shuf_bufs, &mut shuf_rng),
            &mut dummy_log,
        );
        if nan {
            any_nan = true;
        }
        dummy_log.clear();
    }

    // Matched RNG pair for Stage 1 Clean vs Shuffled Channel B
    let s1_pair_rng = rng;
    let mut s1_r1 = s1_pair_rng;
    let mut s1_hits = 0usize;
    let mut s1_pkts = Vec::new();
    for _ in 0..cfg.eval_episodes_per_bucket {
        let (mut w, spec) = sample_train_episode(Tier::Tier2, None, &mut s1_r1);
        let (ok, nan) = run_stage1_episode(
            &mut crew,
            &mut w,
            spec.target_seq[0],
            cfg,
            (false, false, false),
            &mut s1_r1,
            &mut s1_pkts,
        );
        if ok {
            s1_hits += 1;
        }
        if nan {
            any_nan = true;
        }
    }
    let stage1_reach_acc = s1_hits as f64 / cfg.eval_episodes_per_bucket.max(1) as f64;

    let mut s1_r2 = s1_pair_rng;
    let mut s1_shuf_hits = 0usize;
    for _ in 0..cfg.eval_episodes_per_bucket {
        let (mut w, spec) = sample_train_episode(Tier::Tier2, None, &mut s1_r2);
        let (ok, nan) = run_stage1_episode(
            &mut crew,
            &mut w,
            spec.target_seq[0],
            cfg,
            (false, false, true),
            &mut s1_r2,
            &mut dummy_log,
        );
        if ok {
            s1_shuf_hits += 1;
        }
        if nan {
            any_nan = true;
        }
        dummy_log.clear();
    }
    rng = s1_r1;
    let stage1_shuffled_chan_b = s1_shuf_hits as f64 / cfg.eval_episodes_per_bucket.max(1) as f64;
    let mut nonpal = 0usize;
    let mut ord_set = BTreeSet::new();
    let mut multiset_set = BTreeSet::new();
    for p in &s1_pkts {
        if p[0] != p[2] {
            nonpal += 1;
        }
        ord_set.insert(*p);
        let mut sorted = *p;
        sorted.sort();
        multiset_set.insert(sorted);
    }
    let stage1_nonpal_pct = 100.0 * (nonpal as f64) / (s1_pkts.len().max(1) as f64);

    // ------------------------------------------------------------------------
    // STAGE 2: Highlight strictly OFF! Cumulative curriculum Tier 0 -> Tier 5
    // ------------------------------------------------------------------------
    let stage2_opts = EpisodeOpts {
        macro_steps_per_subgoal: cfg.macro_steps_per_subgoal,
        ticks_per_macro: cfg.ticks_per_macro,
        train_sem: true,
        perturb: ExamPerturb::None,
        reward_shuffle,
    };
    let mut s2_dummy_swap = rng ^ 0x5252_0001;
    for (stage_idx, &tier) in Tier::ALL.iter().enumerate() {
        for ep in 0..cfg.stage2_episodes_per_tier {
            let replay = (stage_idx >= 3 && ep % 2 == 0) || (stage_idx > 0 && stage_idx < 3 && ep % 3 == 0);
            let sampled_tier = if replay {
                rng = splitmix64(rng);
                Tier::ALL[(rng as usize) % (stage_idx + 1)]
            } else {
                tier
            };
            let (mut w, spec) = sample_train_episode(sampled_tier, None, &mut rng);
            let (_ok, nan) = run_full_episode_with_bufs(
                &mut crew,
                &mut w,
                &spec,
                stage2_opts,
                &mut s2_dummy_swap,
                &mut shuf_rng,
                &mut shuf_bufs,
            );
            if nan {
                any_nan = true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // FROZEN EXAMS & PAIRED ANTI-CHEAT SUITE
    // ------------------------------------------------------------------------
    let n_ev = cfg.eval_episodes_per_bucket;
    let (exam_t0, n0) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier0, None, r));
    let (exam_t1, n1) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier1, None, r));
    let (exam_t2, n2) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier2, None, r));
    let (exam_t3, n3) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier3, None, r));
    let (exam_t4, n4) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier4, None, r));
    let (exam_t5, n5) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier5, None, r));

    let (exam_ru, nru) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier2, Some(Lang::Ru), r));
    let (exam_en, nen) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier2, Some(Lang::En), r));
    let (exam_kz, nkz) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| sample_train_episode(Tier::Tier2, Some(Lang::Kz), r));

    let (exam_ood_attr, noa) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| {
        let l = Lang::ALL[((*r >> 16) as usize) % Lang::ALL.len()];
        sample_ood_attr_episode(l, r)
    });
    let (exam_ood_len3, nol3) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| {
        let l = Lang::ALL[((*r >> 16) as usize) % Lang::ALL.len()];
        sample_ood_len_episode(3, l, r)
    });
    let (exam_ood_len4, nol4) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rng, |r| {
        let l = Lang::ALL[((*r >> 16) as usize) % Lang::ALL.len()];
        sample_ood_len_episode(4, l, r)
    });

    // Paired Map Clean vs Swapped Map on identical 60 episodes
    let pair_map_rng = rng;
    let mut rm1 = pair_map_rng;
    let mut rm2 = pair_map_rng;
    let (exam_map_clean, nmc) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rm1, |r| sample_train_episode(Tier::Tier2, None, r));
    let (exam_swapped_map, nms) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::SwappedMap, &mut rm2, |r| sample_train_episode(Tier::Tier2, None, r));
    rng = rm1;

    // Paired Clean Chan A vs Shuf Chan A on identical 60 T4 episodes
    let pair_a_rng = rng;
    let mut ra1 = pair_a_rng;
    let mut ra2 = pair_a_rng;
    let (exam_chan_a_clean, ncac) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut ra1, |r| sample_train_episode(Tier::Tier4, None, r));
    let (exam_shuffled_chan_a, ncas) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::ShuffledChannelA, &mut ra2, |r| sample_train_episode(Tier::Tier4, None, r));
    rng = ra1;

    // Paired Clean Chan B vs Shuf Chan B on identical 60 T2 episodes
    let pair_b_rng = rng;
    let mut rb1 = pair_b_rng;
    let mut rb2 = pair_b_rng;
    let (exam_chan_b_clean, ncbc) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rb1, |r| sample_train_episode(Tier::Tier2, None, r));
    let (exam_shuffled_chan_b, ncbs) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::ShuffledChannelB, &mut rb2, |r| sample_train_episode(Tier::Tier2, None, r));
    rng = rb1;

    let (cross_lang_chan_a_overlap, reader_unique_chan_a_bytes) = measure_cross_lang_chan_a_stats(&mut crew);
    let exam_t2_ventral_acc = measure_ventral_premotor_acc(&mut crew, n_ev, &mut rng);

    // Capture pre-SEU metrics & export capsules before running destructive SEU tests on a restored copy
    crew.reset_episode();
    let exec_seq_d_eff = crew.executor.seq_core.effective_dim() as f64;
    let exec_seq_r_pr = crew.executor.seq_core.spectral_rank_pr() as f64;
    let capsules = crew.export_capsules_q14().expect("export_capsules_q14 failed");
    let mut restored_crew = BmdCrew::new(seed ^ 0x9999);
    restored_crew
        .import_capsules_q14(&capsules)
        .expect("import_capsules_q14 failed");
    let pair_q14_rng = rng;
    let mut rq1 = pair_q14_rng;
    let mut rq2 = pair_q14_rng;
    let (q14_pre_acc, nqpre) = eval_bucket(&mut crew, n_ev, cfg, ExamPerturb::None, &mut rq1, |r| sample_train_episode(Tier::Tier2, None, r));
    let (q14_rt_acc, nq14) = eval_bucket(&mut restored_crew, n_ev, cfg, ExamPerturb::None, &mut rq2, |r| sample_train_episode(Tier::Tier2, None, r));
    rng = rq1;
    let q14_roundtrip_retention = if q14_pre_acc > 1e-6 { q14_rt_acc / q14_pre_acc } else { 0.0 };

    // Clone exact F32 trained crew via MCC6 checkpoints + F32 cores so LiveBit30Seu
    // never corrupts the returned crew's weights.
    let mut seu_crew = BmdCrew::new(seed);
    seu_crew
        .reader
        .eng
        .load_checkpoint_in_place(&capsules.reader_ckpt)
        .expect("seu reader ckpt load failed");
    seu_crew
        .navigator
        .ventral_eng
        .load_checkpoint_in_place(&capsules.ventral_ckpt)
        .expect("seu ventral ckpt load failed");
    seu_crew
        .navigator
        .dorsal_eng
        .load_checkpoint_in_place(&capsules.dorsal_ckpt)
        .expect("seu dorsal ckpt load failed");
    seu_crew
        .executor
        .motor_eng
        .load_checkpoint_in_place(&capsules.motor_ckpt)
        .expect("seu motor ckpt load failed");
    seu_crew.executor.seq_core = crew.executor.seq_core.clone();
    seu_crew.navigator.syntax_core = crew.navigator.syntax_core.clone();
    seu_crew.navigator.belief = crew.navigator.belief.clone();
    seu_crew.reset_episode();

    // Paired CleanGuarded (0 FP check) vs LiveBit30Seu (All 3 agents) on identical 60 T2 episodes
    let pair_seu_rng = rng;
    let mut rs1 = pair_seu_rng;
    let mut rs2 = pair_seu_rng;
    let clean_before = seu_crew.total_seu_faults();
    let (exam_seu_clean, nsc) = eval_bucket(&mut seu_crew, n_ev, cfg, ExamPerturb::CleanGuarded, &mut rs1, |r| sample_train_episode(Tier::Tier2, None, r));
    let clean_seu_false_positives = seu_crew.total_seu_faults().saturating_sub(clean_before);

    let r_before = seu_crew.reader.eng.total_seu_faults();
    let n_before = seu_crew.navigator.total_seu_faults();
    let e_before = seu_crew.executor.total_seu_faults();
    let (exam_seu_active, nsa) = eval_bucket(&mut seu_crew, n_ev, cfg, ExamPerturb::LiveBit30Seu, &mut rs2, |r| sample_train_episode(Tier::Tier2, None, r));
    let seu_reader_scrubbed = seu_crew.reader.eng.total_seu_faults().saturating_sub(r_before);
    let seu_nav_scrubbed = seu_crew.navigator.total_seu_faults().saturating_sub(n_before);
    let seu_exec_scrubbed = seu_crew.executor.total_seu_faults().saturating_sub(e_before);
    let seu_faults_scrubbed = seu_reader_scrubbed + seu_nav_scrubbed + seu_exec_scrubbed;

    any_nan |= n0 | n1 | n2 | n3 | n4 | n5 | nru | nen | nkz | noa | nol3 | nol4 | nmc | nms | ncac | ncas | ncbc | ncbs | nsc | nsa | nqpre | nq14;

    let report = SeedReport {
        seed,
        reward_shuffle,
        any_nan,
        stage1_reach_acc,
        stage1_shuffled_chan_b,
        stage1_nonpal_pct,
        stage1_unique_ordered_b: ord_set.len(),
        stage1_unique_multiset_b: multiset_set.len(),
        exec_seq_d_eff,
        exec_seq_r_pr,
        reader_unique_chan_a_bytes,
        ram_reader_kb: crew.reader.memory_bytes() as f64 / 1024.0,
        ram_nav_kb: crew.navigator.memory_bytes() as f64 / 1024.0,
        ram_exec_kb: crew.executor.memory_bytes() as f64 / 1024.0,
        ram_total_kb: crew.total_memory_bytes() as f64 / 1024.0,
        q14_capsule_kb: capsules.q14_weights_bytes() as f64 / 1024.0,
        q14_full_wire_kb: capsules.full_wire_capsule_bytes() as f64 / 1024.0,
        q14_roundtrip_retention,
        exam_t0,
        exam_t1,
        exam_t2,
        exam_t2_ventral_acc,
        exam_t3,
        exam_t4,
        exam_t5,
        exam_ru,
        exam_en,
        exam_kz,
        exam_ood_attr,
        exam_ood_len3,
        exam_ood_len4,
        exam_map_clean,
        exam_swapped_map,
        exam_chan_a_clean,
        exam_shuffled_chan_a,
        exam_chan_b_clean,
        exam_shuffled_chan_b,
        exam_seu_clean,
        exam_seu_active,
        seu_faults_scrubbed,
        seu_reader_scrubbed,
        seu_nav_scrubbed,
        seu_exec_scrubbed,
        clean_seu_false_positives,
        cross_lang_chan_a_overlap,
        transplant_clean_acc: 0.0,
        transplant_reader_acc: 0.0,
        transplant_exec_acc: 0.0,
    };

    (report, crew, capsules)
}

pub fn eval_cross_seed_transplant(
    host_caps: &CrewCapsules,
    donor_caps: &CrewCapsules,
    cfg: &TrainConfig,
    seed: u64,
) -> (f64, f64, f64, bool) {
    let pair_tx_rng = splitmix64(seed ^ 0xDEAD_7777);
    let mut rc = pair_tx_rng;
    let mut rr = pair_tx_rng;
    let mut re = pair_tx_rng;

    let mut host_c = BmdCrew::new(seed);
    host_c
        .import_capsules_q14(host_caps)
        .expect("host_c import_capsules_q14 failed");
    let (acc_clean_host, nan_c) = eval_bucket(&mut host_c, cfg.eval_episodes_per_bucket, cfg, ExamPerturb::None, &mut rc, |r| {
        sample_train_episode(Tier::Tier2, None, r)
    });

    let mut host_r = BmdCrew::new(seed);
    host_r
        .import_capsules_q14(host_caps)
        .expect("host_r import_capsules_q14 failed");
    host_r
        .reader
        .eng
        .load_checkpoint_in_place(&donor_caps.reader_ckpt)
        .expect("donor reader ckpt load failed");
    host_r
        .reader
        .eng
        .import_bank_from_slice(0, &donor_caps.reader_q14_bank0)
        .expect("donor reader q14 load failed");
    let (acc_reader_tx, nan_r) = eval_bucket(&mut host_r, cfg.eval_episodes_per_bucket, cfg, ExamPerturb::None, &mut rr, |r| {
        sample_train_episode(Tier::Tier2, None, r)
    });

    let mut host_e = BmdCrew::new(seed);
    host_e
        .import_capsules_q14(host_caps)
        .expect("host_e import_capsules_q14 failed");
    host_e
        .executor
        .motor_eng
        .load_checkpoint_in_place(&donor_caps.motor_ckpt)
        .expect("donor motor ckpt load failed");
    host_e
        .executor
        .motor_eng
        .import_bank_from_slice(0, &donor_caps.motor_q14_bank0)
        .expect("donor motor q14 load failed");
    crate::agents::deserialize_frac_od_q14(&mut host_e.executor.seq_core, &donor_caps.exec_seq_q14)
        .expect("donor exec_seq_q14 load failed");
    host_e.executor.reset_episode();
    let (acc_exec_tx, nan_e) = eval_bucket(&mut host_e, cfg.eval_episodes_per_bucket, cfg, ExamPerturb::None, &mut re, |r| {
        sample_train_episode(Tier::Tier2, None, r)
    });

    (acc_clean_host, acc_reader_tx, acc_exec_tx, nan_c || nan_r || nan_e)
}
