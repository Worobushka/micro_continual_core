// Copyright (c) 2026 Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Flat Slice/Arena memory model for `MicroContinualCore v0.6.0` (M1):
//! - Stable Rust 2024 compatible (zero `generic_const_exprs`).
//! - `#![no_std]`-ready core: operates over flat `&[f32]` / `&mut [f32]` slices with panic-free
//!   `split_at_mut_checked` cursor carving (`noalias` disjoint mutable views).
//! - Provides two backing storages:
//!   * `StaticArena<const CAP: usize>`: zero heap allocations even in constructor (for FPU MCUs / stack);
//!   * `DynamicArena`: single flat `Vec<f32>` allocated once at construction, 0 heap allocs on hot step.

use axiom_zero::axiom_zero;

/// Panic-free cursor carving disjoint `noalias` mutable sub-slices out of a flat `&mut [f32]`.
pub struct ArenaCursorMut<'a> {
    rem: &'a mut [f32],
    consumed: usize,
    overflow: bool,
}

#[axiom_zero]
impl<'a> ArenaCursorMut<'a> {
    #[inline(always)]
    pub fn new(buf: &'a mut [f32]) -> Self {
        Self {
            rem: buf,
            consumed: 0,
            overflow: false,
        }
    }

    /// Carves the next `len` floats as a disjoint `&'a mut [f32]`.
    /// On insufficient capacity, marks `overflow = true` and returns `&mut []` (never panics).
    #[inline(always)]
    pub fn take(&mut self, len: usize) -> &'a mut [f32] {
        if len == 0 {
            return &mut [];
        }
        if len > self.rem.len() {
            self.overflow = true;
            return &mut [];
        }
        let cur = core::mem::take(&mut self.rem);
        match cur.split_at_mut_checked(len) {
            Some((head, tail)) => {
                self.rem = tail;
                self.consumed = self.consumed.saturating_add(len);
                head
            }
            _ => {
                self.overflow = true;
                &mut []
            }
        }
    }

    #[inline(always)]
    pub fn skip(&mut self, len: usize) {
        let _ = self.take(len);
    }

    #[inline(always)]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    #[inline(always)]
    pub fn remaining(&self) -> usize {
        self.rem.len()
    }

    #[inline(always)]
    pub fn is_ok(&self) -> bool {
        !self.overflow
    }
}

/// Panic-free read-only cursor carving immutable sub-slices out of a flat `&[f32]`.
pub struct ArenaCursorRef<'a> {
    rem: &'a [f32],
    consumed: usize,
    overflow: bool,
}

#[axiom_zero]
impl<'a> ArenaCursorRef<'a> {
    #[inline(always)]
    pub fn new(buf: &'a [f32]) -> Self {
        Self {
            rem: buf,
            consumed: 0,
            overflow: false,
        }
    }

    #[inline(always)]
    pub fn take(&mut self, len: usize) -> &'a [f32] {
        if len == 0 {
            return &[];
        }
        match self.rem.split_at_checked(len) {
            Some((head, tail)) => {
                self.rem = tail;
                self.consumed = self.consumed.saturating_add(len);
                head
            }
            _ => {
                self.overflow = true;
                &[]
            }
        }
    }

    #[inline(always)]
    pub fn skip(&mut self, len: usize) {
        let _ = self.take(len);
    }

    #[inline(always)]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    #[inline(always)]
    pub fn remaining(&self) -> usize {
        self.rem.len()
    }

    #[inline(always)]
    pub fn is_ok(&self) -> bool {
        !self.overflow
    }
}

/// Abstract flat float backing storage (zero-overhead static polymorphism).
/// Implemented for `&mut [f32]` (borrowed arena), `StaticArena<CAP>` (stack/no_std), and `DynamicArena` (single `Vec<f32>`).
pub trait FloatArena {
    fn as_slice(&self) -> &[f32];
    fn as_mut_slice(&mut self) -> &mut [f32];

    #[inline(always)]
    fn len_floats(&self) -> usize {
        self.as_slice().len()
    }

    #[inline(always)]
    fn bytes(&self) -> usize {
        self.as_slice().len().saturating_mul(4)
    }
}

impl FloatArena for &mut [f32] {
    #[inline(always)]
    fn as_slice(&self) -> &[f32] {
        self
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        self
    }
}

/// Fixed-capacity stack/static float arena (0 heap allocations even in constructor; `#![no_std]` compatible).
#[derive(Clone)]
pub struct StaticArena<const CAP: usize> {
    data: [f32; CAP],
    used: usize,
}

#[axiom_zero]
impl<const CAP: usize> StaticArena<CAP> {
    #[inline]
    pub const fn new_zeroed(used: usize) -> Self {
        let clamped = if used <= CAP { used } else { CAP };
        Self {
            data: [0.0_f32; CAP],
            used: clamped,
        }
    }

    #[inline(always)]
    pub const fn capacity() -> usize {
        CAP
    }

    #[inline(always)]
    pub const fn used_floats(&self) -> usize {
        self.used
    }

    #[inline(always)]
    pub const fn fits(required: usize) -> bool {
        required <= CAP
    }
}

impl<const CAP: usize> FloatArena for StaticArena<CAP> {
    #[inline(always)]
    fn as_slice(&self) -> &[f32] {
        self.data.get(..self.used).unwrap_or(&[])
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        let u = self.used;
        self.data.get_mut(..u).unwrap_or(&mut [])
    }
}

/// Heap-backed single-allocation flat float arena (`1` `Vec<f32>` at construction, `0` allocs on hot step).
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct DynamicArena {
    data: Vec<f32>,
}

#[cfg(feature = "std")]
#[axiom_zero]
impl DynamicArena {
    #[inline]
    pub fn new_zeroed(len: usize) -> Self {
        Self {
            data: vec![0.0_f32; len],
        }
    }

    #[inline(always)]
    pub fn raw_vec(&self) -> &Vec<f32> {
        &self.data
    }
}

#[cfg(feature = "std")]
impl FloatArena for DynamicArena {
    #[inline(always)]
    fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }
}
