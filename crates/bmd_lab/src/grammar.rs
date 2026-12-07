// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Multilingual `TaskGrammarGen` (`RU / EN / KZ`, `Tier 0 -> Tier 5`, `L = 1..4`).
//! Enforces strict compositional OOD holdout:
//!
//!   1. `Color::Blue && BlinkFreq::Fast` ("синий быстрый" / "blue fast" / "көк жылдам")
//!   2. `PhysicsKind::Viscous && ObjSize::Small` ("вязкий малый" / "viscous small" / "тұтқыр кіші")
//!
//! Neither combination EVER appears as a target during training (`Tier 0..5`), while every
//! individual constituent appears freely across other non-holdout combinations.

use micro_continual_core::math::{rand_signed_f32, splitmix64};

use crate::world::{ArenaWorld, BlinkFreq, BodyState, Color, ObjSize, ObjectType, PhysicsKind, WorldObject};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    Ru = 0,
    En = 1,
    Kz = 2,
}

impl Lang {
    pub const ALL: [Self; 3] = [Self::Ru, Self::En, Self::Kz];

    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ru => "RU",
            Self::En => "EN",
            Self::Kz => "KZ",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    Tier0 = 0,
    Tier1 = 1,
    Tier2 = 2,
    Tier3 = 3,
    Tier4 = 4,
    Tier5 = 5,
}

impl Tier {
    pub const ALL: [Self; 6] = [
        Self::Tier0,
        Self::Tier1,
        Self::Tier2,
        Self::Tier3,
        Self::Tier4,
        Self::Tier5,
    ];
}

#[derive(Clone, Debug)]
pub struct TaskSpec {
    pub tier: Tier,
    pub lang: Lang,
    pub instruction: String,
    /// Ordered sequence of target object indices in `ArenaWorld::objects` (`L = 1..4`).
    pub target_seq: Vec<usize>,
    /// Optional forbidden distractor index (`avoid`). Touching it ends episode as failure.
    pub avoid_idx: Option<usize>,
    /// Ground-truth types corresponding to `target_seq` (for verification / diagnostics only).
    pub target_types: Vec<ObjectType>,
}

/// Disjoint Compositional OOD holdout predicate:
/// Never appears as any training target (or avoid target) in `sample_train_episode`.
#[inline]
pub const fn is_ood_holdout_type(t: ObjectType) -> bool {
    (matches!(t.color, Color::Blue) && matches!(t.blink, BlinkFreq::Fast))
        || (matches!(t.physics, PhysicsKind::Viscous) && matches!(t.size, ObjSize::Small))
}

#[inline]
pub const fn color_word(c: Color, lang: Lang) -> &'static str {
    match (c, lang) {
        (Color::Red, Lang::Ru) => "красный",
        (Color::Blue, Lang::Ru) => "синий",
        (Color::Green, Lang::Ru) => "зелёный",
        (Color::Yellow, Lang::Ru) => "жёлтый",

        (Color::Red, Lang::En) => "red",
        (Color::Blue, Lang::En) => "blue",
        (Color::Green, Lang::En) => "green",
        (Color::Yellow, Lang::En) => "yellow",

        (Color::Red, Lang::Kz) => "қызыл",
        (Color::Blue, Lang::Kz) => "көк",
        (Color::Green, Lang::Kz) => "жасыл",
        (Color::Yellow, Lang::Kz) => "сары",
    }
}

#[inline]
pub const fn blink_word(b: BlinkFreq, lang: Lang) -> &'static str {
    match (b, lang) {
        (BlinkFreq::Slow, Lang::Ru) => "медленный",
        (BlinkFreq::Medium, Lang::Ru) => "ровный",
        (BlinkFreq::Fast, Lang::Ru) => "быстрый",

        (BlinkFreq::Slow, Lang::En) => "slow",
        (BlinkFreq::Medium, Lang::En) => "steady",
        (BlinkFreq::Fast, Lang::En) => "fast",

        (BlinkFreq::Slow, Lang::Kz) => "баяу",
        (BlinkFreq::Medium, Lang::Kz) => "орташа",
        (BlinkFreq::Fast, Lang::Kz) => "жылдам",
    }
}

#[inline]
pub const fn physics_word(p: PhysicsKind, lang: Lang) -> &'static str {
    match (p, lang) {
        (PhysicsKind::Solid, Lang::Ru) => "твёрдый",
        (PhysicsKind::Viscous, Lang::Ru) => "вязкий",
        (PhysicsKind::Mobile, Lang::Ru) => "подвижный",

        (PhysicsKind::Solid, Lang::En) => "solid",
        (PhysicsKind::Viscous, Lang::En) => "viscous",
        (PhysicsKind::Mobile, Lang::En) => "mobile",

        (PhysicsKind::Solid, Lang::Kz) => "қатты",
        (PhysicsKind::Viscous, Lang::Kz) => "тұтқыр",
        (PhysicsKind::Mobile, Lang::Kz) => "жылжымалы",
    }
}

#[inline]
pub const fn size_word(s: ObjSize, lang: Lang) -> &'static str {
    match (s, lang) {
        (ObjSize::Small, Lang::Ru) => "малый",
        (ObjSize::Large, Lang::Ru) => "большой",

        (ObjSize::Small, Lang::En) => "small",
        (ObjSize::Large, Lang::En) => "large",

        (ObjSize::Small, Lang::Kz) => "кіші",
        (ObjSize::Large, Lang::Kz) => "үлкен",
    }
}

fn describe_object(t: ObjectType, lang: Lang, mask_bits: u8) -> String {
    let mut parts = Vec::with_capacity(4);
    if (mask_bits & 1) != 0 {
        parts.push(color_word(t.color, lang));
    }
    if (mask_bits & 2) != 0 {
        parts.push(blink_word(t.blink, lang));
    }
    if (mask_bits & 4) != 0 {
        parts.push(physics_word(t.physics, lang));
    }
    if (mask_bits & 8) != 0 {
        parts.push(size_word(t.size, lang));
    }
    if parts.is_empty() {
        parts.push(color_word(t.color, lang));
    }
    parts.join(" ")
}

#[inline]
fn next_idx(rng: &mut u64, n: usize) -> usize {
    *rng = splitmix64(*rng);
    (*rng as usize) % n.max(1)
}

fn random_non_ood_type(rng: &mut u64) -> ObjectType {
    loop {
        *rng = splitmix64(*rng);
        let t = ObjectType::from_id((*rng % 72) as u8);
        if !is_ood_holdout_type(t) {
            return t;
        }
    }
}

type SpawnLayout = ((f32, f32, f32), Vec<(f32, f32, f32)>);

fn spawn_well_spaced_positions(count: usize, rng: &mut u64) -> SpawnLayout {
    *rng = splitmix64(*rng);
    let bx = rand_signed_f32(rng) * 0.45;
    *rng = splitmix64(*rng);
    let by = rand_signed_f32(rng) * 0.45;
    *rng = splitmix64(*rng);
    let bhead = rand_signed_f32(rng) * std::f32::consts::PI;

    let mut coords = Vec::with_capacity(count);
    for _ in 0..count {
        let mut best = (0.0_f32, 0.0_f32);
        let mut best_min_d2 = -1.0_f32;
        for _attempt in 0..36 {
            *rng = splitmix64(*rng);
            let px = rand_signed_f32(rng) * 0.86;
            *rng = splitmix64(*rng);
            let py = rand_signed_f32(rng) * 0.86;
            let mut min_d2 = (px - bx) * (px - bx) + (py - by) * (py - by);
            for &(ox, oy, _) in &coords {
                let d2 = (px - ox) * (px - ox) + (py - oy) * (py - oy);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 > best_min_d2 {
                best_min_d2 = min_d2;
                best = (px, py);
            }
            if min_d2 >= 0.52 {
                break;
            }
        }
        *rng = splitmix64(*rng);
        let phase = rand_signed_f32(rng) * std::f32::consts::PI;
        coords.push((best.0, best.1, phase));
    }
    ((bx, by, bhead), coords)
}

fn make_take_phrase(desc: &str, lang: Lang) -> String {
    match lang {
        Lang::Ru => format!("возьми {desc}"),
        Lang::En => format!("take {desc}"),
        Lang::Kz => format!("{desc} ал"),
    }
}

fn make_avoid_take_phrase(avoid_desc: &str, take_desc: &str, lang: Lang) -> String {
    match lang {
        Lang::Ru => format!("не трогай {avoid_desc} возьми {take_desc}"),
        Lang::En => format!("avoid {avoid_desc} take {take_desc}"),
        Lang::Kz => format!("{avoid_desc} тиме {take_desc} ал"),
    }
}

fn make_seq_phrase(descs: &[String], avoid_desc: Option<&str>, lang: Lang) -> String {
    let body = match descs.len() {
        0 => String::new(),
        1 => make_take_phrase(&descs[0], lang),
        2 => match lang {
            Lang::Ru => format!("сначала {} потом {}", descs[0], descs[1]),
            Lang::En => format!("first {} then {}", descs[0], descs[1]),
            Lang::Kz => format!("алдымен {} содан {} ал", descs[0], descs[1]),
        },
        _ => match lang {
            Lang::Ru => {
                let mut s = format!("сначала {}", descs[0]);
                for d in &descs[1..] {
                    s.push_str(&format!(" потом {d}"));
                }
                s
            }
            Lang::En => {
                let mut s = format!("first {}", descs[0]);
                for d in &descs[1..] {
                    s.push_str(&format!(" then {d}"));
                }
                s
            }
            Lang::Kz => {
                let mut s = format!("алдымен {}", descs[0]);
                for d in &descs[1..] {
                    s.push_str(&format!(" содан {d}"));
                }
                s.push_str(" ал");
                s
            }
        },
    };
    if let Some(av) = avoid_desc {
        match lang {
            Lang::Ru => format!("не трогай {av} {body}"),
            Lang::En => format!("avoid {av} {body}"),
            Lang::Kz => format!("{av} тиме {body}"),
        }
    } else {
        body
    }
}

fn matches_mask(cand: ObjectType, target: ObjectType, mask: u8) -> bool {
    if (mask & 1) != 0 && cand.color != target.color {
        return false;
    }
    if (mask & 2) != 0 && cand.blink != target.blink {
        return false;
    }
    if (mask & 4) != 0 && cand.physics != target.physics {
        return false;
    }
    if (mask & 8) != 0 && cand.size != target.size {
        return false;
    }
    true
}

fn sample_distinct_distractor(ref_types: &[ObjectType], mask: u8, rng: &mut u64, force_near: Option<ObjectType>) -> ObjectType {
    if let Some(anchor) = force_near {
        // Construct a hard distractor sharing one axis with anchor while differing on masked axes
        for _ in 0..48 {
            let mut cand = random_non_ood_type(rng);
            *rng = splitmix64(*rng);
            match (*rng) % 4 {
                0 => cand.color = anchor.color,
                1 => cand.blink = anchor.blink,
                2 => cand.physics = anchor.physics,
                _ => cand.size = anchor.size,
            }
            if is_ood_holdout_type(cand) {
                continue;
            }
            if !ref_types.iter().any(|&rt| matches_mask(cand, rt, mask)) {
                return cand;
            }
        }
    }
    for _ in 0..128 {
        let cand = random_non_ood_type(rng);
        if !ref_types.iter().any(|&rt| matches_mask(cand, rt, mask)) {
            return cand;
        }
    }
    // Deterministic scan across all 72 types respecting mask and OOD holdout
    for id in 0..72u8 {
        let cand = ObjectType::from_id(id);
        if !is_ood_holdout_type(cand) && !ref_types.iter().any(|&rt| matches_mask(cand, rt, mask)) {
            return cand;
        }
    }
    random_non_ood_type(rng)
}

/// Generates a training episode for `tier` (`Tier 0..5`), guaranteeing ZERO compositional OOD holdout types
/// and chain length `L <= 2`.
pub fn sample_train_episode(tier: Tier, lang_opt: Option<Lang>, rng: &mut u64) -> (ArenaWorld, TaskSpec) {
    let lang = lang_opt.unwrap_or_else(|| Lang::ALL[next_idx(rng, Lang::ALL.len())]);

    let (mask, n_obj, chain_len, has_avoid) = match tier {
        Tier::Tier0 => {
            // Single axis (color or physics or blink) across 3 objects
            let bit = match next_idx(rng, 3) {
                0 => 1,
                1 => 2,
                _ => 4,
            };
            (bit, 3, 1, false)
        }
        Tier::Tier1 => {
            // Two orthogonal axes across 4 objects (hard 1-axis distractors)
            let masks = [1 | 2, 1 | 4, 2 | 8, 4 | 8, 1 | 8];
            (masks[next_idx(rng, masks.len())], 4, 1, false)
        }
        Tier::Tier2 => {
            // Three axes across full 72 types, 5 objects
            let masks = [1 | 2 | 4, 1 | 4 | 8, 1 | 2 | 8, 2 | 4 | 8];
            (masks[next_idx(rng, masks.len())], 5, 1, false)
        }
        Tier::Tier3 => {
            // Avoidance + take (5 objects, 2-3 axes)
            let masks = [1 | 2, 1 | 4, 1 | 2 | 8];
            (masks[next_idx(rng, masks.len())], 5, 1, true)
        }
        Tier::Tier4 => {
            // Non-commutative 2-step order (`L=2`)
            let masks = [1 | 2, 1 | 4, 4 | 8];
            (masks[next_idx(rng, masks.len())], 5, 2, false)
        }
        Tier::Tier5 => {
            // Mixed full 72-type grammar: 2-step order + optional avoidance across RU/EN/KZ
            let avoid = next_idx(rng, 2) == 0;
            let masks = [1 | 2 | 4, 1 | 4 | 8, 1 | 2 | 8];
            (masks[next_idx(rng, masks.len())], 6, 2, avoid)
        }
    };

    let mut chosen_types = Vec::with_capacity(n_obj);
    for _ in 0..chain_len {
        loop {
            let t = random_non_ood_type(rng);
            if !chosen_types.iter().any(|&et| matches_mask(t, et, mask)) {
                chosen_types.push(t);
                break;
            }
        }
    }
    let avoid_idx = if has_avoid {
        let av = sample_distinct_distractor(&chosen_types, mask, rng, chosen_types.first().copied());
        let idx = chosen_types.len();
        chosen_types.push(av);
        Some(idx)
    } else {
        None
    };
    while chosen_types.len() < n_obj {
        let anchor = chosen_types.first().copied();
        let d = sample_distinct_distractor(&chosen_types, mask, rng, anchor);
        chosen_types.push(d);
    }

    let target_types: Vec<ObjectType> = (0..chain_len).map(|i| chosen_types[i]).collect();

    // Shuffle slot positions on map so index 0 isn't always target 0
    let mut order: Vec<usize> = (0..n_obj).collect();
    for i in (1..n_obj).rev() {
        let j = next_idx(rng, i + 1);
        order.swap(i, j);
    }
    let mut slot_of_role = vec![0usize; n_obj];
    let mut slot_types = vec![chosen_types[0]; n_obj];
    for (slot_idx, &role_idx) in order.iter().enumerate() {
        slot_of_role[role_idx] = slot_idx;
        slot_types[slot_idx] = chosen_types[role_idx];
    }

    let target_seq: Vec<usize> = (0..chain_len).map(|r| slot_of_role[r]).collect();
    let final_avoid = avoid_idx.map(|r| slot_of_role[r]);

    let descs: Vec<String> = target_types.iter().map(|&t| describe_object(t, lang, mask)).collect();
    let avoid_desc = avoid_idx.map(|r| describe_object(chosen_types[r], lang, mask));
    let instruction = if chain_len == 1 {
        if let Some(av) = avoid_desc {
            make_avoid_take_phrase(&av, &descs[0], lang)
        } else {
            make_take_phrase(&descs[0], lang)
        }
    } else {
        make_seq_phrase(&descs, avoid_desc.as_deref(), lang)
    };

    let ((bx, by, bhead), coords) = spawn_well_spaced_positions(n_obj, rng);
    let objects = slot_types
        .into_iter()
        .zip(coords)
        .map(|(k, (ox, oy, ph))| WorldObject::new(k, ox, oy, ph))
        .collect();

    let world = ArenaWorld::new(objects, BodyState::new(bx, by, bhead));
    let spec = TaskSpec {
        tier,
        lang,
        instruction,
        target_seq,
        avoid_idx: final_avoid,
        target_types,
    };
    (world, spec)
}

/// Compositional OOD-Attr Exam (uniformly across ALL 17 `(Blue, Fast)` / `(Viscous, Small)` holdouts)
/// WITH hard single-axis distractors!
pub fn sample_ood_attr_episode(lang: Lang, rng: &mut u64) -> (ArenaWorld, TaskSpec) {
    let mut ood_types = Vec::with_capacity(17);
    for id in 0..72u8 {
        let t = ObjectType::from_id(id);
        if is_ood_holdout_type(t) {
            ood_types.push(t);
        }
    }
    let target = ood_types[next_idx(rng, ood_types.len())];
    let is_bf = target.color == Color::Blue && target.blink == BlinkFreq::Fast;
    let is_vs = target.physics == PhysicsKind::Viscous && target.size == ObjSize::Small;
    let mask: u8 = if is_bf && is_vs {
        if next_idx(rng, 2) == 0 { 1 | 2 } else { 4 | 8 }
    } else if is_bf {
        1 | 2
    } else {
        4 | 8
    };

    let sample_hard_partial = |keep_axis_a: bool, r: &mut u64| -> ObjectType {
        loop {
            let mut cand = random_non_ood_type(r);
            if mask == (1 | 2) {
                if keep_axis_a {
                    cand.color = target.color;
                    let step = 1 + next_idx(r, 2);
                    cand.blink = BlinkFreq::from_u8((target.blink as u8) + (step as u8));
                } else {
                    cand.blink = target.blink;
                    let step = 1 + next_idx(r, 3);
                    cand.color = Color::from_u8((target.color as u8) + (step as u8));
                }
            } else if keep_axis_a {
                cand.physics = target.physics;
                cand.size = ObjSize::from_u8((target.size as u8) + 1);
            } else {
                cand.size = target.size;
                let step = 1 + next_idx(r, 2);
                cand.physics = PhysicsKind::from_u8((target.physics as u8) + (step as u8));
            }
            if !is_ood_holdout_type(cand) {
                return cand;
            }
        }
    };

    let hard_d1 = sample_hard_partial(true, rng);
    let hard_d2 = sample_hard_partial(false, rng);
    let d3 = sample_distinct_distractor(&[target, hard_d1, hard_d2], mask, rng, None);
    let roles = [target, hard_d1, hard_d2, d3];
    let n_obj = roles.len();

    let mut order: Vec<usize> = (0..n_obj).collect();
    for i in (1..n_obj).rev() {
        let j = next_idx(rng, i + 1);
        order.swap(i, j);
    }
    let mut target_slot = 0usize;
    let mut slot_types = vec![target; n_obj];
    for (slot_idx, &r) in order.iter().enumerate() {
        slot_types[slot_idx] = roles[r];
        if r == 0 {
            target_slot = slot_idx;
        }
    }

    let instruction = make_take_phrase(&describe_object(target, lang, mask), lang);
    let ((bx, by, bhead), coords) = spawn_well_spaced_positions(n_obj, rng);
    let objects = slot_types
        .into_iter()
        .zip(coords)
        .map(|(k, (ox, oy, ph))| WorldObject::new(k, ox, oy, ph))
        .collect();

    (
        ArenaWorld::new(objects, BodyState::new(bx, by, bhead)),
        TaskSpec {
            tier: Tier::Tier2,
            lang,
            instruction,
            target_seq: vec![target_slot],
            avoid_idx: None,
            target_types: vec![target],
        },
    )
}

/// Compositional OOD-Length Exam (`chain_len = 3` or `4`, strictly longer than training `L <= 2`).
pub fn sample_ood_len_episode(chain_len: usize, lang: Lang, rng: &mut u64) -> (ArenaWorld, TaskSpec) {
    let l = chain_len.clamp(3, 4);
    let mask = 1 | 2;
    let n_obj = (l + 2).min(6);
    let mut chosen = Vec::with_capacity(n_obj);
    for _ in 0..l {
        loop {
            let t = random_non_ood_type(rng);
            if !chosen.iter().any(|&et| matches_mask(t, et, mask)) {
                chosen.push(t);
                break;
            }
        }
    }
    let target_types = chosen.clone();
    while chosen.len() < n_obj {
        let d = sample_distinct_distractor(&chosen, mask, rng, None);
        chosen.push(d);
    }

    let mut order: Vec<usize> = (0..n_obj).collect();
    for i in (1..n_obj).rev() {
        let j = next_idx(rng, i + 1);
        order.swap(i, j);
    }
    let mut slot_of_role = vec![0usize; n_obj];
    let mut slot_types = vec![chosen[0]; n_obj];
    for (slot_idx, &role_idx) in order.iter().enumerate() {
        slot_of_role[role_idx] = slot_idx;
        slot_types[slot_idx] = chosen[role_idx];
    }

    let target_seq: Vec<usize> = (0..l).map(|r| slot_of_role[r]).collect();
    let descs: Vec<String> = target_types.iter().map(|&t| describe_object(t, lang, mask)).collect();
    let instruction = make_seq_phrase(&descs, None, lang);
    let ((bx, by, bhead), coords) = spawn_well_spaced_positions(n_obj, rng);
    let objects = slot_types
        .into_iter()
        .zip(coords)
        .map(|(k, (ox, oy, ph))| WorldObject::new(k, ox, oy, ph))
        .collect();

    (
        ArenaWorld::new(objects, BodyState::new(bx, by, bhead)),
        TaskSpec {
            tier: Tier::Tier5,
            lang,
            instruction,
            target_seq,
            avoid_idx: None,
            target_types,
        },
    )
}
