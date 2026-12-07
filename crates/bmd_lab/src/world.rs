// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! 72-Type 4-Axis Inertial 2D World (`Color x BlinkFreq x PhysicsKind x ObjSize`).
//! Strictly separates top-down `MapObs` (for Navigator) from blind `ProprioObs` (for Executor),
//! and provides verified derangement (`Swapped Map`) for anti-cheating exams.

use axiom_zero::sanitize_f32;
use micro_continual_core::math::{rand_signed_f32, rational_circle_wave, splitmix64};

#[inline]
fn wrap_angle_pi(a: f32) -> f32 {
    (sanitize_f32(a) + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    Red = 0,
    Blue = 1,
    Green = 2,
    Yellow = 3,
}

impl Color {
    pub const ALL: [Self; 4] = [Self::Red, Self::Blue, Self::Green, Self::Yellow];

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v % 4 {
            0 => Self::Red,
            1 => Self::Blue,
            2 => Self::Green,
            _ => Self::Yellow,
        }
    }

    #[inline]
    pub const fn rgb(self) -> [f32; 3] {
        match self {
            Self::Red => [0.70, -0.70, -0.70],
            Self::Green => [-0.70, 0.70, -0.70],
            Self::Blue => [-0.70, -0.70, 0.70],
            Self::Yellow => [0.70, 0.70, 0.70],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlinkFreq {
    Slow = 0,
    Medium = 1,
    Fast = 2,
}

impl BlinkFreq {
    pub const ALL: [Self; 3] = [Self::Slow, Self::Medium, Self::Fast];

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v % 3 {
            0 => Self::Slow,
            1 => Self::Medium,
            _ => Self::Fast,
        }
    }

    #[inline]
    pub const fn omega(self) -> f32 {
        match self {
            Self::Slow => 0.15,
            Self::Medium => 0.50,
            Self::Fast => 1.15,
        }
    }

    #[inline]
    pub const fn vec2(self) -> [f32; 2] {
        match self {
            Self::Slow => [1.0, 0.0],
            Self::Medium => [-0.5, 0.866_025_4],
            Self::Fast => [-0.5, -0.866_025_4],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PhysicsKind {
    Solid = 0,
    Viscous = 1,
    Mobile = 2,
}

impl PhysicsKind {
    pub const ALL: [Self; 3] = [Self::Solid, Self::Viscous, Self::Mobile];

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v % 3 {
            0 => Self::Solid,
            1 => Self::Viscous,
            _ => Self::Mobile,
        }
    }

    #[inline]
    pub const fn signature(self) -> [f32; 3] {
        match self {
            Self::Solid => [1.0, -0.5, -0.5],
            Self::Viscous => [-0.5, 1.0, -0.5],
            Self::Mobile => [-0.5, -0.5, 1.0],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObjSize {
    Small = 0,
    Large = 1,
}

impl ObjSize {
    pub const ALL: [Self; 2] = [Self::Small, Self::Large];

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        if v.is_multiple_of(2) { Self::Small } else { Self::Large }
    }

    #[inline]
    pub const fn radius(self) -> f32 {
        match self {
            Self::Small => 0.10,
            Self::Large => 0.16,
        }
    }

    #[inline]
    pub const fn scalar_code(self) -> f32 {
        match self {
            Self::Small => -0.85,
            Self::Large => 0.85,
        }
    }
}

/// Complete 4-axis object type (`4 * 3 * 3 * 2 = 72` unique classes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectType {
    pub color: Color,
    pub blink: BlinkFreq,
    pub physics: PhysicsKind,
    pub size: ObjSize,
}

impl ObjectType {
    pub const NUM_TYPES: usize = 72;

    #[inline]
    pub const fn type_id(self) -> u8 {
        let c = self.color as u8;
        let b = self.blink as u8;
        let p = self.physics as u8;
        let s = self.size as u8;
        (((c * 3 + b) * 3) + p) * 2 + s
    }

    #[inline]
    pub const fn from_id(id: u8) -> Self {
        let idx = id % 72;
        let s = idx % 2;
        let rem0 = idx / 2;
        let p = rem0 % 3;
        let rem1 = rem0 / 3;
        let b = rem1 % 3;
        let c = rem1 / 3;
        Self {
            color: Color::from_u8(c),
            blink: BlinkFreq::from_u8(b),
            physics: PhysicsKind::from_u8(p),
            size: ObjSize::from_u8(s),
        }
    }

    /// Balanced zero-mean equal-norm perceptual feature vector across all 4 axes:
    /// `[RGB_simplex(3), blink_simplex(2), physics_simplex(3), size(1), live_blink_wave(1)]`.
    #[inline]
    pub fn perceptual_vec(self, tick: u32) -> [f32; 10] {
        let rgb = self.color.rgb();
        let bv = self.blink.vec2();
        let (bw, _) = rational_circle_wave(self.blink.omega() * (tick as f32));
        let phys = self.physics.signature();
        [
            rgb[0],
            rgb[1],
            rgb[2],
            bv[0],
            bv[1],
            phys[0],
            phys[1],
            phys[2],
            self.size.scalar_code(),
            0.20 * bw,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct WorldObject {
    pub kind: ObjectType,
    pub x: f32,
    pub y: f32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub phase: f32,
    pub touched: bool,
}

impl WorldObject {
    pub fn new(kind: ObjectType, x: f32, y: f32, phase: f32) -> Self {
        let sx = sanitize_f32(x).clamp(-0.92, 0.92);
        let sy = sanitize_f32(y).clamp(-0.92, 0.92);
        let sp = sanitize_f32(phase);
        Self {
            kind,
            x: sx,
            y: sy,
            anchor_x: sx,
            anchor_y: sy,
            phase: sp,
            touched: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BodyState {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub heading: f32,
    pub ang_vel: f32,
    pub last_bump: f32,
    pub in_viscous: bool,
}

impl BodyState {
    pub fn new(x: f32, y: f32, heading: f32) -> Self {
        Self {
            x: sanitize_f32(x).clamp(-0.96, 0.96),
            y: sanitize_f32(y).clamp(-0.96, 0.96),
            vx: 0.0,
            vy: 0.0,
            heading: wrap_angle_pi(heading),
            ang_vel: 0.0,
            last_bump: 0.0,
            in_viscous: false,
        }
    }

    /// Blind proprioceptive observation (8D): ZERO map coords, ZERO object features, ZERO text.
    #[inline]
    pub fn proprio(&self) -> ProprioObs {
        let vx = sanitize_f32(self.vx).clamp(-1.5, 1.5);
        let vy = sanitize_f32(self.vy).clamp(-1.5, 1.5);
        let heading = wrap_angle_pi(self.heading);
        let ang_vel = sanitize_f32(self.ang_vel).clamp(-1.5, 1.5);
        let last_bump = sanitize_f32(self.last_bump).clamp(0.0, 1.0);
        let (sin_h, cos_h) = rational_circle_wave(heading);
        let speed_sq = vx * vx + vy * vy;
        let speed = sanitize_f32(speed_sq / (1.0 + speed_sq)).clamp(0.0, 1.0);
        ProprioObs {
            vec: [
                vx,
                vy,
                sanitize_f32(cos_h),
                sanitize_f32(sin_h),
                ang_vel,
                last_bump,
                if self.in_viscous { 1.0 } else { -1.0 },
                speed,
            ],
        }
    }
}

/// Strictly isolated sensory input to Agent 3 ("Blind Executor").
#[derive(Clone, Copy, Debug)]
pub struct ProprioObs {
    pub vec: [f32; 8],
}

#[derive(Clone, Debug)]
pub struct ObjectPercept {
    pub perceptual: [f32; 10],
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub touched: bool,
}

/// Strictly isolated sensory input to Agent 2 ("Mute Navigator").
#[derive(Clone, Debug)]
pub struct MapObs {
    pub objects: Vec<ObjectPercept>,
    pub executor_pose: [f32; 6],
    pub grid_5x5: [f32; 25],
    /// Highlighted goal index. STRICTLY `Some` ONLY in Stage 1, and `None` in Stage 2 & ALL exams.
    pub oracle_stage1_highlight_idx: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct PhysicsStepEvent {
    pub touched_objects: Vec<usize>,
    pub bumped_wall: bool,
}

#[derive(Clone, Debug)]
pub struct ArenaWorld {
    pub objects: Vec<WorldObject>,
    pub body: BodyState,
    pub tick: u32,
}

impl ArenaWorld {
    pub fn new(objects: Vec<WorldObject>, body: BodyState) -> Self {
        Self {
            objects,
            body,
            tick: 0,
        }
    }

    pub fn map_obs(&self, oracle_stage1_highlight_idx: Option<usize>) -> MapObs {
        let mut objects = Vec::with_capacity(self.objects.len());
        let mut grid = [0.0_f32; 25];
        for obj in &self.objects {
            let ox = sanitize_f32(obj.x).clamp(-1.0, 1.0);
            let oy = sanitize_f32(obj.y).clamp(-1.0, 1.0);
            objects.push(ObjectPercept {
                perceptual: obj.kind.perceptual_vec(self.tick),
                x: ox,
                y: oy,
                radius: obj.kind.size.radius(),
                touched: obj.touched,
            });
            let gx = ((((ox + 1.0) * 0.5) * 4.99).clamp(0.0, 4.99) as usize).min(4);
            let gy = ((((oy + 1.0) * 0.5) * 4.99).clamp(0.0, 4.99) as usize).min(4);
            let cell = gy * 5 + gx;
            if let Some(p) = grid.get_mut(cell) {
                *p = sanitize_f32(*p + if obj.touched { 0.25 } else { 0.85 }).clamp(-1.5, 1.5);
            }
        }
        let body_x = sanitize_f32(self.body.x).clamp(-1.0, 1.0);
        let body_y = sanitize_f32(self.body.y).clamp(-1.0, 1.0);
        let body_vx = sanitize_f32(self.body.vx).clamp(-1.5, 1.5);
        let body_vy = sanitize_f32(self.body.vy).clamp(-1.5, 1.5);
        let bx = ((((body_x + 1.0) * 0.5) * 4.99).clamp(0.0, 4.99) as usize).min(4);
        let by = ((((body_y + 1.0) * 0.5) * 4.99).clamp(0.0, 4.99) as usize).min(4);
        if let Some(p) = grid.get_mut(by * 5 + bx) {
            *p = sanitize_f32(*p - 0.9).clamp(-1.5, 1.5);
        }
        let (sin_h, cos_h) = rational_circle_wave(wrap_angle_pi(self.body.heading));
        MapObs {
            objects,
            executor_pose: [
                body_x,
                body_y,
                sanitize_f32(cos_h),
                sanitize_f32(sin_h),
                body_vx,
                body_vy,
            ],
            grid_5x5: grid,
            oracle_stage1_highlight_idx,
        }
    }

    #[inline]
    pub fn mark_touched(&mut self, idx: usize) {
        if let Some(obj) = self.objects.get_mut(idx) {
            obj.touched = true;
        }
    }

    #[inline]
    pub fn proprio_obs(&self) -> ProprioObs {
        self.body.proprio()
    }

    /// Inertial physics tick driven solely by continuous `(thrust, turn)` in `[-1, 1]^2`.
    pub fn step_physics(&mut self, thrust: f32, turn: f32) -> PhysicsStepEvent {
        self.tick = self.tick.saturating_add(1);
        let th_in = sanitize_f32(thrust).clamp(-1.0, 1.0);
        let tu_in = sanitize_f32(turn).clamp(-1.0, 1.0);

        // Sanitize body state before stepping
        self.body.x = sanitize_f32(self.body.x).clamp(-0.96, 0.96);
        self.body.y = sanitize_f32(self.body.y).clamp(-0.96, 0.96);
        self.body.vx = sanitize_f32(self.body.vx).clamp(-1.35, 1.35);
        self.body.vy = sanitize_f32(self.body.vy).clamp(-1.35, 1.35);
        self.body.ang_vel = sanitize_f32(self.body.ang_vel).clamp(-1.3, 1.3);
        self.body.heading = wrap_angle_pi(self.body.heading);

        // Move mobile objects smoothly around anchors
        for obj in &mut self.objects {
            if obj.kind.physics == PhysicsKind::Mobile {
                let ang = sanitize_f32(obj.phase) + (self.tick as f32) * 0.055;
                let (sa, ca) = rational_circle_wave(ang);
                obj.x = sanitize_f32(obj.anchor_x + 0.11 * ca).clamp(-0.88, 0.88);
                obj.y = sanitize_f32(obj.anchor_y + 0.11 * sa).clamp(-0.88, 0.88);
            }
        }

        // Check viscous drag field
        let mut viscous = false;
        for obj in &self.objects {
            if obj.kind.physics == PhysicsKind::Viscous {
                let dx = self.body.x - obj.x;
                let dy = self.body.y - obj.y;
                let d_lim = obj.kind.size.radius() * 1.65;
                if dx * dx + dy * dy <= d_lim * d_lim {
                    viscous = true;
                    break;
                }
            }
        }
        self.body.in_viscous = viscous;

        // Steering & inertial translation
        self.body.ang_vel = sanitize_f32(0.40 * self.body.ang_vel + 0.48 * tu_in).clamp(-1.3, 1.3);
        self.body.heading = wrap_angle_pi(self.body.heading + 0.34 * self.body.ang_vel);

        let (sin_h, cos_h) = rational_circle_wave(self.body.heading);
        let damp = if viscous { 0.50 } else { 0.78 };
        let accel = 0.28 * th_in;
        self.body.vx = sanitize_f32(self.body.vx * damp + accel * cos_h).clamp(-1.35, 1.35);
        self.body.vy = sanitize_f32(self.body.vy * damp + accel * sin_h).clamp(-1.35, 1.35);
        self.body.x = sanitize_f32(self.body.x + 0.16 * self.body.vx);
        self.body.y = sanitize_f32(self.body.y + 0.16 * self.body.vy);

        let mut bumped_wall = false;
        if self.body.x > 0.96 {
            self.body.x = 0.96;
            self.body.vx = -0.35 * self.body.vx.abs();
            bumped_wall = true;
        } else if self.body.x < -0.96 {
            self.body.x = -0.96;
            self.body.vx = 0.35 * self.body.vx.abs();
            bumped_wall = true;
        }
        if self.body.y > 0.96 {
            self.body.y = 0.96;
            self.body.vy = -0.35 * self.body.vy.abs();
            bumped_wall = true;
        } else if self.body.y < -0.96 {
            self.body.y = -0.96;
            self.body.vy = 0.35 * self.body.vy.abs();
            bumped_wall = true;
        }

        let mut touched_objects = Vec::new();
        let mut solid_bounce = false;
        for (idx, obj) in self.objects.iter().enumerate() {
            let dx = self.body.x - obj.x;
            let dy = self.body.y - obj.y;
            let reach = obj.kind.size.radius() + 0.045;
            if dx * dx + dy * dy <= reach * reach {
                if !obj.touched {
                    touched_objects.push(idx);
                }
                if obj.kind.physics == PhysicsKind::Solid {
                    solid_bounce = true;
                    let nx = if dx.abs() + dy.abs() > 1e-4 { dx } else { -cos_h };
                    let ny = if dx.abs() + dy.abs() > 1e-4 { dy } else { -sin_h };
                    let inv_n = 1.0 / (nx * nx + ny * ny + 1e-6).sqrt();
                    self.body.vx = sanitize_f32(self.body.vx + 0.18 * nx * inv_n).clamp(-1.35, 1.35);
                    self.body.vy = sanitize_f32(self.body.vy + 0.18 * ny * inv_n).clamp(-1.35, 1.35);
                }
            }
        }
        self.body.last_bump = if bumped_wall || solid_bounce {
            1.0
        } else {
            sanitize_f32(self.body.last_bump) * 0.4
        };

        PhysicsStepEvent {
            touched_objects,
            bumped_wall,
        }
    }

    /// Anti-cheat `Swapped Map`: guarantees a strict derangement of all object `(x, y)` coordinates
    /// while preserving `ObjectType` identities and task indices.
    pub fn swap_map_positions(&mut self, rng: &mut u64) {
        let n = self.objects.len();
        if n < 2 {
            return;
        }
        let orig: Vec<(f32, f32)> = self.objects.iter().map(|o| (o.anchor_x, o.anchor_y)).collect();
        let mut perm: Vec<usize> = (0..n).collect();
        // Fisher-Yates + derangement fix
        for i in (1..n).rev() {
            *rng = splitmix64(*rng);
            let j = (*rng as usize) % (i + 1);
            perm.swap(i, j);
        }
        for i in 0..n {
            if perm[i] == i {
                let next = (i + 1) % n;
                perm.swap(i, next);
            }
        }
        // Final check: break any lingering fixed point
        for i in 0..n {
            if perm[i] == i {
                perm.swap(i, (i + 1) % n);
            }
        }
        for i in 0..n {
            let (nx, ny) = orig[perm[i]];
            self.objects[i].anchor_x = nx;
            self.objects[i].anchor_y = ny;
            self.objects[i].x = nx;
            self.objects[i].y = ny;
        }
        // Randomize body heading deterministically so ego-frame angles aren't fixed
        *rng = splitmix64(*rng);
        self.body.heading = rand_signed_f32(rng) * std::f32::consts::PI;
    }
}
