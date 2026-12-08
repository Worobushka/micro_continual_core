#![cfg_attr(not(feature = "std"), no_std)]
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Axiom-Zero (`axiom_zero`)
//!
//! A compile-time totality validator and homeostatic runtime toolkit for zero-crash Rust.
//!
//! Modern software often relies on partial operations that can collapse at runtime: `Option::None`,
//! `panic!`, `.unwrap()`, out-of-bounds indexing (`arr[i]`), panicking slice methods (`.split_at()`,
//! `.chunks(0)`), and unchecked division or modulo (`/` and `%`).
//!
//! `axiom_zero` replaces those fragile patterns with a constructive, non-annihilating model:
//!
//! * **Compile-Time Static Validation (`#[axiom_zero]`):** Spanned AST validation pass (`[E001]`–`[E015]`)
//!   that rejects panics, assertions, `todo!`/`unimplemented!`/`unreachable!`, `.unwrap*()`/`.expect*()`
//!   (method and UFCS paths), `Option::None` / bare `None`, terminating calls (`exit`/`abort`),
//!   raw indexing (`arr[i]` and `.index()`), raw division/modulo (`/`, `%`, `.div()`), macro-argument
//!   bypasses (`vec!`, `format!`, `dbg!`, `matches!`), and panicking slice/cell methods (`[E015]`).
//!   Optional attribute profiles (`strict_math`, `no_unsafe`, `strict_std`, `strict`) opt into
//!   transcendental/sqrt bans (`[E012]`–`[E013]`), `unsafe`/`*_unchecked` bans (`[E014]`), and strict
//!   `.clamp()`/`.copy_from_slice()`/`.swap()` bans.
//! * **Total Presence (`Presence<T>`):** Algebraic replacement for `Option<T>` that eliminates empty
//!   null states by resolving every query to either a `Live(T)` payload or an explicit `Boundary(T)`
//!   fallback token.
//! * **Non-Empty Homeostatic Attractors (`Attractor<S>`, `FixedAttractor<S, N>`):** Inductively
//!   non-empty cyclical state machines (`(head, tail)` with `period >= 1`) using zero-free modular
//!   phase indexing — available in both `alloc`/`std` and zero-allocation `no_std`.
//! * **Total Slice, Arithmetic & Deterministic Math Helpers:** Bounds-safe `total_get`/`total_copy_slice`/
//!   `total_swap`/`total_split_at`, zero-safe integer/float division (`total_div_*`, `total_rem_*`),
//!   total clamping (`total_clamp_f32`/`total_clamp_f64`), finite sanitization (`sanitize_bounded_f32`),
//!   and division-free Newton square root (`inv_sqrt_newton_f32`, `sqrt_newton_f32`).
//!
//! ## Compile-Time Rule Verification (Doctests)
//!
//! `#[axiom_zero]` rejects partial primitives at compile time:
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_panic() {
//!     panic!("boom");
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_unwrap(x: Option<i32>) -> i32 {
//!     x.unwrap()
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_none() -> Option<i32> {
//!     None
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_debug_assert(x: i32) {
//!     debug_assert!(x > 0);
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_abort() {
//!     std::process::abort();
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_index(xs: &[i32]) -> i32 {
//!     xs[0]
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_div(a: usize, b: usize) -> usize {
//!     a / b
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_rem(a: usize, b: usize) -> usize {
//!     a % b
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_div_assign(mut a: usize, b: usize) -> usize {
//!     a /= b;
//!     a
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_index_write(xs: &mut [i32]) {
//!     xs[0] = 1;
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_expect(x: Option<i32>) -> i32 {
//!     x.expect("missing")
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_match_none(x: Option<i32>) -> i32 {
//!     match x {
//!         Some(v) => v,
//!         None => 0,
//!     }
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_exit() {
//!     std::process::exit(1);
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_incomplete(flag: bool) {
//!     if flag {
//!         todo!();
//!     } else {
//!         unreachable!();
//!     }
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(strict_math)]
//! fn bad_transcendental_method(x: f32) -> f32 {
//!     x.exp()
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(strict_math)]
//! fn bad_transcendental_ufcs(x: f32) -> f32 {
//!     f32::sin(x)
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_ufcs_unwrap(x: Option<i32>) -> i32 {
//!     Option::unwrap(x)
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_macro_div(a: usize, b: usize) {
//!     let _ = vec![a / b];
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(strict_math)]
//! fn bad_sqrt_method(x: f32) -> f32 {
//!     x.sqrt()
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(strict_math)]
//! fn bad_sqrt_ufcs(x: f32) -> f32 {
//!     f32::sqrt(x)
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(no_unsafe)]
//! fn bad_unsafe_block() -> i32 {
//!     unsafe { 1 }
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero]
//! fn bad_split_at(xs: &[u8]) -> (&[u8], &[u8]) {
//!     xs.split_at(4)
//! }
//! ```
//!
//! ```compile_fail
//! use axiom_zero::axiom_zero;
//!
//! #[axiom_zero(strict_std)]
//! fn bad_clamp(x: f32) -> f32 {
//!     x.clamp(0.0, 1.0)
//! }
//! ```
//!
//! Total code compiles cleanly:
//!
//! ```rust
//! use axiom_zero::{
//!     axiom_zero, sanitize_bounded_f32, total_div_unit_shifted_f32, total_get_copy,
//!     FixedAttractor, Presence,
//! };
//!
//! #[axiom_zero(strict)]
//! fn total_pipeline(xs: &[f32], idx: usize) -> Presence<f32> {
//!     let raw = total_get_copy(xs, idx, 0.0);
//!     let safe = sanitize_bounded_f32(raw, 10.0);
//!     let normalized = total_div_unit_shifted_f32(safe, safe * safe);
//!     if raw.is_finite() && raw.abs() <= 10.0 {
//!         Presence::new(normalized)
//!     } else {
//!         Presence::boundary(0.0)
//!     }
//! }
//!
//! let mut orbit = FixedAttractor::new("IDLE", ["READ", "PROCESS", "EMIT"]);
//! assert_eq!(*orbit.step(), "READ");
//! assert!(matches!(total_pipeline(&[3.0], 0), Presence::Live(_)));
//! assert!(matches!(total_pipeline(&[1e25], 0), Presence::Boundary(_)));
//! ```

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

pub use axiom_zero_macros::axiom_zero;

use core::fmt::Debug;
use core::num::NonZeroUsize;

/// Internal primitive arithmetic kernels (Trusted Computing Base).
///
/// External and `#[axiom_zero]`-validated code calls the total public wrappers below,
/// which enforce finiteness and non-zero lower bounds prior to IEEE-754 division.
mod checked_ops {
    #[inline]
    pub(crate) fn div_f32_checked(num: f32, den: f32) -> f32 {
        num / den
    }

    #[inline]
    pub(crate) fn div_f64_checked(num: f64, den: f64) -> f64 {
        num / den
    }
}

/// Total integer division on `usize`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_div_usize(num: usize, den: usize, fallback: usize) -> usize {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total integer remainder on `usize`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_rem_usize(num: usize, den: usize, fallback: usize) -> usize {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total remainder modulo a statically guaranteed non-zero `NonZeroUsize`.
#[axiom_zero]
#[inline]
pub fn total_rem_nonzero(idx: usize, modulus: NonZeroUsize) -> usize {
    idx.checked_rem(modulus.get()).unwrap_or(0)
}

/// Total integer division by a statically guaranteed non-zero `NonZeroUsize`.
#[axiom_zero]
#[inline]
pub fn total_div_nonzero_usize(num: usize, den: NonZeroUsize) -> usize {
    num.checked_div(den.get()).unwrap_or(0)
}

/// Total integer division on `u32`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_div_u32(num: u32, den: u32, fallback: u32) -> u32 {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total integer remainder on `u32`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_rem_u32(num: u32, den: u32, fallback: u32) -> u32 {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total integer division on `u64`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_div_u64(num: u64, den: u64, fallback: u64) -> u64 {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total integer remainder on `u64`, returning `fallback` when `den == 0`.
#[axiom_zero]
#[inline]
pub fn total_rem_u64(num: u64, den: u64, fallback: u64) -> u64 {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total signed integer division on `i32`, catching both `den == 0` and `i32::MIN / -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_div_i32(num: i32, den: i32, fallback: i32) -> i32 {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total signed integer remainder on `i32`, catching both `den == 0` and `i32::MIN % -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_rem_i32(num: i32, den: i32, fallback: i32) -> i32 {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total signed integer division on `isize`, catching both `den == 0` and `isize::MIN / -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_div_isize(num: isize, den: isize, fallback: isize) -> isize {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total signed integer remainder on `isize`, catching both `den == 0` and `isize::MIN % -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_rem_isize(num: isize, den: isize, fallback: isize) -> isize {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total signed integer division on `i64`, catching both `den == 0` and `i64::MIN / -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_div_i64(num: i64, den: i64, fallback: i64) -> i64 {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total signed integer remainder on `i64`, catching both `den == 0` and `i64::MIN % -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_rem_i64(num: i64, den: i64, fallback: i64) -> i64 {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total signed integer division on `i128`, catching both `den == 0` and `i128::MIN / -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_div_i128(num: i128, den: i128, fallback: i128) -> i128 {
    num.checked_div(den).unwrap_or(fallback)
}

/// Total signed integer remainder on `i128`, catching both `den == 0` and `i128::MIN % -1` overflow.
#[axiom_zero]
#[inline]
pub fn total_rem_i128(num: i128, den: i128, fallback: i128) -> i128 {
    num.checked_rem(den).unwrap_or(fallback)
}

/// Total IEEE-754 `f32` division with an explicit denominator floor `eps`.
///
/// If `eps <= 0.0` or `!eps.is_finite()`, only `den == 0.0`, non-finite inputs, and
/// non-finite quotient overflow trigger `fallback` (preserving sub-`1e-12` physics ratios).
#[axiom_zero]
#[inline]
pub fn total_div_f32_eps(num: f32, den: f32, eps: f32, fallback: f32) -> f32 {
    let safe_fallback = sanitize_f32(fallback);
    if !num.is_finite() || !den.is_finite() || den == 0.0 {
        return safe_fallback;
    }
    if eps.is_finite() && eps > 0.0 && den.abs() <= eps {
        return safe_fallback;
    }
    let q = checked_ops::div_f32_checked(num, den);
    if q.is_finite() {
        q
    } else {
        safe_fallback
    }
}

/// Total IEEE-754 `f64` division with an explicit denominator floor `eps`.
///
/// If `eps <= 0.0` or `!eps.is_finite()`, only `den == 0.0`, non-finite inputs, and
/// non-finite quotient overflow trigger `fallback`.
#[axiom_zero]
#[inline]
pub fn total_div_f64_eps(num: f64, den: f64, eps: f64, fallback: f64) -> f64 {
    let safe_fallback = sanitize_f64(fallback);
    if !num.is_finite() || !den.is_finite() || den == 0.0 {
        return safe_fallback;
    }
    if eps.is_finite() && eps > 0.0 && den.abs() <= eps {
        return safe_fallback;
    }
    let q = checked_ops::div_f64_checked(num, den);
    if q.is_finite() {
        q
    } else {
        safe_fallback
    }
}

/// Total IEEE-754 `f32` division.
///
/// Returns `fallback` (or `0.0` if `fallback` itself is non-finite) whenever inputs are non-finite,
/// `|den| <= 1e-12`, or the quotient fails finiteness checks.
#[axiom_zero]
#[inline]
pub fn total_div_f32(num: f32, den: f32, fallback: f32) -> f32 {
    total_div_f32_eps(num, den, 1e-12, fallback)
}

/// Total IEEE-754 `f64` division.
///
/// Returns `fallback` (or `0.0` if `fallback` itself is non-finite) whenever inputs are non-finite,
/// `|den| <= 1e-15`, or the quotient fails finiteness checks.
#[axiom_zero]
#[inline]
pub fn total_div_f64(num: f64, den: f64, fallback: f64) -> f64 {
    total_div_f64_eps(num, den, 1e-15, fallback)
}

/// Total rational normalization `num / (1.0 + norm_sq.abs())` with denominator guaranteed `>= 1.0`.
///
/// Returns `0.0` if either input is non-finite (`NaN`/`Inf`). Because the denominator is strictly
/// bounded below by `1.0`, division by zero and quotient overflow cannot occur for finite inputs.
#[axiom_zero]
#[inline]
pub fn total_div_unit_shifted_f32(num: f32, norm_sq: f32) -> f32 {
    if !num.is_finite() || !norm_sq.is_finite() {
        return 0.0;
    }
    let den = 1.0_f32 + norm_sq.abs();
    if !den.is_finite() || den < 1.0 {
        return 0.0;
    }
    let q = checked_ops::div_f32_checked(num, den);
    if q.is_finite() {
        q
    } else {
        0.0
    }
}

/// Total `f64` rational normalization `num / (1.0 + norm_sq.abs())` with denominator `>= 1.0`.
#[axiom_zero]
#[inline]
pub fn total_div_unit_shifted_f64(num: f64, norm_sq: f64) -> f64 {
    if !num.is_finite() || !norm_sq.is_finite() {
        return 0.0;
    }
    let den = 1.0_f64 + norm_sq.abs();
    if !den.is_finite() || den < 1.0 {
        return 0.0;
    }
    let q = checked_ops::div_f64_checked(num, den);
    if q.is_finite() {
        q
    } else {
        0.0
    }
}

/// Total 2-step Newton-Raphson `1.0 / sqrt(a)` for `f32` without `.sqrt()` or division.
///
/// Uses an IEEE-754 exponent-halving bit seed (`k = e >> 1`, odd-exponent `181/256` scale) and
/// linear mantissa seed `(5.0 - m) / 4.0`, reaching `< 1.3e-4` relative error for positive finite
/// inputs clamped to `[1e-30, 1e30]`, and returning `0.0` for non-finite or `<= 1e-30` inputs.
#[axiom_zero(strict)]
#[inline]
pub fn inv_sqrt_newton_2step_f32(a: f32) -> f32 {
    if !a.is_finite() || a <= 1e-30 {
        return 0.0;
    }
    let ac = a.min(1e30_f32);
    let bits = ac.to_bits();
    let exp_b = ((bits >> 23) & 0xFF) as i32;
    let e = exp_b - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let k = e >> 1;
    let r = e & 1;
    let pow2_neg_k = f32::from_bits((((127 - k) as u32) & 0xFF) << 23);
    let odd_scale = if r != 0 { 0.70703125_f32 } else { 1.0_f32 };
    let y0 = 0.25_f32 * (5.0_f32 - m) * odd_scale * pow2_neg_k;
    let y1 = 0.5_f32 * y0 * (3.0_f32 - ac * y0 * y0);
    let y2 = 0.5_f32 * y1 * (3.0_f32 - ac * y1 * y1);
    sanitize_f32(y2).max(0.0)
}

/// Full single-precision Newton-Raphson `1.0 / sqrt(a)` (`< 1e-6` relative error) without `.sqrt()` or `/`.
#[axiom_zero(strict)]
#[inline]
pub fn inv_sqrt_newton_f32(a: f32) -> f32 {
    if !a.is_finite() || a <= 1e-30 {
        return 0.0;
    }
    let ac = a.min(1e30_f32);
    let y2 = inv_sqrt_newton_2step_f32(ac);
    let y3 = 0.5_f32 * y2 * (3.0_f32 - ac * y2 * y2);
    sanitize_f32(y3).max(0.0)
}

/// Full single-precision Newton-Raphson `sqrt(a)` (`< 1e-6` relative error) without `.sqrt()` or `/`.
///
/// Computes `a * inv_sqrt_newton_f32(a)` across `[1e-30, 1e30]` and returns `0.0` on `<= 1e-30`,
/// negative values, `NaN`, or `±Inf`.
#[axiom_zero(strict)]
#[inline]
pub fn sqrt_newton_f32(a: f32) -> f32 {
    if !a.is_finite() || a <= 1e-30 {
        return 0.0;
    }
    let ac = a.min(1e30_f32);
    sanitize_f32(ac * inv_sqrt_newton_f32(ac)).max(0.0)
}

/// Total IEEE-754 `f32` clamp that never panics even if `x` is `NaN`/`±Inf` or `lo > hi`.
/// `NaN` projects to `0.0` clamped into `[lo, hi]`, `+Inf` saturates to `hi`, and `-Inf` saturates to `lo`.
#[axiom_zero(strict)]
#[inline]
pub fn total_clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    let l0 = sanitize_f32(lo);
    let h0 = sanitize_f32(hi);
    let (l, h) = if l0 <= h0 { (l0, h0) } else { (h0, l0) };
    if x.is_nan() {
        if 0.0 < l {
            l
        } else if 0.0 > h {
            h
        } else {
            0.0
        }
    } else if x < l {
        l
    } else if x > h {
        h
    } else {
        x
    }
}

/// Total IEEE-754 `f64` clamp that never panics even if `x` is `NaN`/`±Inf` or `lo > hi`.
#[axiom_zero(strict)]
#[inline]
pub fn total_clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    let l0 = sanitize_f64(lo);
    let h0 = sanitize_f64(hi);
    let (l, h) = if l0 <= h0 { (l0, h0) } else { (h0, l0) };
    if x.is_nan() {
        if 0.0 < l {
            l
        } else if 0.0 > h {
            h
        } else {
            0.0
        }
    } else if x < l {
        l
    } else if x > h {
        h
    } else {
        x
    }
}

/// Sanitizes an `f32` value by projecting `NaN` and `±Inf` onto `0.0`.
#[axiom_zero(strict)]
#[inline]
pub fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Sanitizes an `f64` value by projecting `NaN` and `±Inf` onto `0.0`.
#[axiom_zero(strict)]
#[inline]
pub fn sanitize_f64(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Coercive finite amplitude guard for `f32`.
///
/// Absorbs non-finite values (`NaN`, `±Inf`) and single-event extreme finite spikes
/// (`|x| > max_abs`, or invalid `max_abs <= 0`) to `0.0`, preserving uncorrupted values in
/// `[-max_abs, max_abs]` untouched.
#[axiom_zero(strict)]
#[inline]
pub fn sanitize_bounded_f32(x: f32, max_abs: f32) -> f32 {
    if !x.is_finite() || !max_abs.is_finite() || max_abs <= 0.0 || x.abs() > max_abs {
        0.0
    } else {
        x
    }
}

/// Coercive finite amplitude guard for `f64`.
#[axiom_zero(strict)]
#[inline]
pub fn sanitize_bounded_f64(x: f64, max_abs: f64) -> f64 {
    if !x.is_finite() || !max_abs.is_finite() || max_abs <= 0.0 || x.abs() > max_abs {
        0.0
    } else {
        x
    }
}

/// Applies [`sanitize_bounded_f32`] element-wise across a mutable slice without indexing.
#[axiom_zero(strict)]
#[inline]
pub fn sanitize_bounded_slice_f32(data: &mut [f32], max_abs: f32) {
    for val in data.iter_mut() {
        *val = sanitize_bounded_f32(*val, max_abs);
    }
}

/// Bounds-safe slice read with explicit fallback, eliminating out-of-bounds panics.
#[axiom_zero(strict)]
#[inline]
pub fn total_get<'a, T>(slice: &'a [T], idx: usize, fallback: &'a T) -> &'a T {
    slice.get(idx).unwrap_or(fallback)
}

/// Bounds-safe slice read by copy with explicit fallback.
#[axiom_zero(strict)]
#[inline]
pub fn total_get_copy<T: Copy>(slice: &[T], idx: usize, fallback: T) -> T {
    slice.get(idx).copied().unwrap_or(fallback)
}

/// Bounds-safe slice write without panicking. Returns `true` when `idx < slice.len()`.
#[axiom_zero(strict)]
#[inline]
pub fn total_set<T>(slice: &mut [T], idx: usize, value: T) -> bool {
    match slice.get_mut(idx) {
        Some(slot) => {
            *slot = value;
            true
        }
        _ => false,
    }
}

/// Bounds-safe slice copy (`min(dst.len(), src.len())` elements) returning copied count.
///
/// Replaces `dst.copy_from_slice(src)` without panicking when lengths differ.
#[axiom_zero(strict)]
#[inline]
pub fn total_copy_slice<T: Copy>(dst: &mut [T], src: &[T]) -> usize {
    let mut count = 0usize;
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = *s;
        count = count.saturating_add(1);
    }
    count
}

/// Bounds-safe element swap without panicking or `unsafe`.
///
/// Returns `true` when both `a < slice.len()` and `b < slice.len()`, and `false` otherwise.
#[axiom_zero(strict)]
#[inline]
pub fn total_swap<T>(slice: &mut [T], a: usize, b: usize) -> bool {
    let len = slice.len();
    if a >= len || b >= len {
        return false;
    }
    if a == b {
        return true;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if let Some((left, right)) = slice.split_at_mut_checked(hi)
        && let (Some(slot_a), Some(slot_b)) = (left.get_mut(lo), right.get_mut(0))
    {
        core::mem::swap(slot_a, slot_b);
        return true;
    }
    false
}

/// Bounds-safe slice split, clamping `mid` to `slice.len()` instead of panicking.
#[axiom_zero(strict)]
#[inline]
pub fn total_split_at<T>(slice: &[T], mid: usize) -> (&[T], &[T]) {
    let clamped = mid.min(slice.len());
    slice.split_at_checked(clamped).unwrap_or((slice, &[]))
}

/// Total boolean mask lookup, returning `false` on out-of-bounds access.
#[axiom_zero(strict)]
#[inline]
pub fn mask_get(mask: &[bool], idx: usize) -> bool {
    mask.get(idx).copied().unwrap_or(false)
}

/// Total byte-mask lookup (`!= 0`), returning `false` on out-of-bounds access.
#[axiom_zero(strict)]
#[inline]
pub fn mask_byte_get(mask: &[u8], idx: usize) -> bool {
    mask.get(idx).copied().unwrap_or(0) != 0
}

/// Extension trait adding total bounds-safe accessors to slices (`[T]`).
pub trait TotalSliceExt<T> {
    /// Returns the element at `idx`, or `fallback` if out of bounds.
    fn total_get<'a>(&'a self, idx: usize, fallback: &'a T) -> &'a T;

    /// Returns `Presence::Live` when `idx` is in bounds, or `Presence::Boundary(boundary)` otherwise.
    fn presence_get(&self, idx: usize, boundary: T) -> Presence<T>
    where
        T: Clone;

    /// Writes `value` into `idx` if in bounds, returning `true` if written and `false` otherwise.
    fn total_set(&mut self, idx: usize, value: T) -> bool;
}

#[axiom_zero(strict)]
impl<T> TotalSliceExt<T> for [T] {
    #[inline]
    fn total_get<'a>(&'a self, idx: usize, fallback: &'a T) -> &'a T {
        total_get(self, idx, fallback)
    }

    #[inline]
    fn presence_get(&self, idx: usize, boundary: T) -> Presence<T>
    where
        T: Clone,
    {
        match self.get(idx) {
            Some(v) => Presence::new(v.clone()),
            _ => Presence::boundary(boundary),
        }
    }

    #[inline]
    fn total_set(&mut self, idx: usize, value: T) -> bool {
        total_set(self, idx, value)
    }
}

/// Total Presence container replacing nullable `Option<T>`.
///
/// Guarantees a value is never structurally absent; if a primary state fails validation or hits
/// an edge limit, it transitions into an explicit `Boundary(T)` fallback token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Presence<T> {
    /// Live valid state payload.
    Live(T),
    /// Boundary token preventing null cascades and crashes.
    Boundary(T),
}

#[axiom_zero(strict)]
impl<T> Presence<T> {
    /// Wraps a valid payload into `Presence::Live`.
    #[inline]
    pub fn new(value: T) -> Self {
        Presence::Live(value)
    }

    /// Wraps an edge-case fallback into `Presence::Boundary`.
    #[inline]
    pub fn boundary(default_val: T) -> Self {
        Presence::Boundary(default_val)
    }

    /// Converts an external `Option<T>` cleanly into `Presence<T>` without panicking.
    #[inline]
    pub fn from_option(opt: Option<T>, fallback: T) -> Self {
        match opt {
            Some(v) => Presence::Live(v),
            _ => Presence::Boundary(fallback),
        }
    }

    /// Converts an external `Result<T, E>` cleanly into `Presence<T>` without panicking.
    #[inline]
    pub fn from_result<E>(res: Result<T, E>, fallback: T) -> Self {
        match res {
            Ok(v) => Presence::Live(v),
            Err(_) => Presence::Boundary(fallback),
        }
    }

    /// Resolves total presence without branching into failure or unwrapping panics.
    #[inline]
    pub fn resolve<F, B, R>(self, live_op: F, boundary_op: B) -> R
    where
        F: FnOnce(T) -> R,
        B: FnOnce(T) -> R,
    {
        match self {
            Presence::Live(val) => live_op(val),
            Presence::Boundary(val) => boundary_op(val),
        }
    }

    /// Transforms an inner state preserving its boundary topological status.
    #[inline]
    pub fn map<F, U>(self, op: F) -> Presence<U>
    where
        F: FnOnce(T) -> U,
    {
        match self {
            Presence::Live(val) => Presence::Live(op(val)),
            Presence::Boundary(val) => Presence::Boundary(op(val)),
        }
    }

    /// Transforms a `Live` payload without modifying a `Boundary` token.
    #[inline]
    pub fn map_live<F>(self, op: F) -> Self
    where
        F: FnOnce(T) -> T,
    {
        match self {
            Presence::Live(val) => Presence::Live(op(val)),
            Presence::Boundary(val) => Presence::Boundary(val),
        }
    }

    /// Chains two presence-producing computations across both `Live` and `Boundary` branches.
    #[inline]
    pub fn and_then<F, B, U>(self, live_op: F, boundary_op: B) -> Presence<U>
    where
        F: FnOnce(T) -> Presence<U>,
        B: FnOnce(T) -> Presence<U>,
    {
        match self {
            Presence::Live(val) => live_op(val),
            Presence::Boundary(val) => boundary_op(val),
        }
    }

    /// Returns `true` if this container holds a `Live` payload.
    #[inline]
    pub fn is_live(&self) -> bool {
        matches!(self, Presence::Live(_))
    }

    /// Returns `true` if this container holds a `Boundary` fallback token.
    #[inline]
    pub fn is_boundary(&self) -> bool {
        matches!(self, Presence::Boundary(_))
    }

    /// Borrows the contained payload (`Live` or `Boundary`) without panicking.
    #[inline]
    pub fn get(&self) -> &T {
        match self {
            Presence::Live(val) | Presence::Boundary(val) => val,
        }
    }

    /// Mutably borrows the contained payload (`Live` or `Boundary`) without panicking.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        match self {
            Presence::Live(val) | Presence::Boundary(val) => val,
        }
    }

    /// Extracts the underlying payload (whether `Live` or `Boundary`).
    #[inline]
    pub fn into_inner(self) -> T {
        match self {
            Presence::Live(val) | Presence::Boundary(val) => val,
        }
    }
}

/// Constructive Resource Assimilation trait.
///
/// Instead of dropping resources into empty nothingness, objects reintegrate resources
/// explicitly back into an active pool or parent frame.
pub trait Absorb<Target> {
    /// Assimilate `self` safely into `target`.
    fn absorb(self, target: &mut Target);
}

/// Zero-allocation Cyclic Orbital Homeostasis Engine for pure `no_std` targets.
///
/// Encapsulates state transitions as a statically sized closed limit-cycle `(head, [S; N])`,
/// guaranteeing `period = N + 1 >= 1` (`NonZeroUsize`) with zero heap allocations, zero panics,
/// and $\tau = 1$ perturbation absorption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedAttractor<S, const N: usize> {
    head: S,
    tail: [S; N],
    current_phase: usize,
    period: NonZeroUsize,
}

#[axiom_zero(strict)]
impl<S> FixedAttractor<S, 0> {
    /// Initializes a 1-state zero-allocation fixed-point attractor orbit.
    #[inline]
    pub fn singleton(head: S) -> Self {
        Self::new(head, [])
    }
}

#[axiom_zero(strict)]
impl<S, const N: usize> FixedAttractor<S, N> {
    /// Initializes a fixed-size non-empty limit-cycle orbit (`head :: tail`) with period `1 + N >= 1`.
    #[inline]
    pub fn new(head: S, tail: [S; N]) -> Self {
        let len = N.saturating_add(1);
        let period = NonZeroUsize::new(len).unwrap_or(NonZeroUsize::MIN);
        Self {
            head,
            tail,
            current_phase: 0,
            period,
        }
    }

    /// Returns the orbital period (`N + 1 >= 1`).
    #[inline]
    pub fn period(&self) -> usize {
        self.period.get()
    }

    /// Returns the statically guaranteed non-zero orbital period.
    #[inline]
    pub fn period_nonzero(&self) -> NonZeroUsize {
        self.period
    }

    /// Returns the current phase offset within `0..self.period()`.
    #[inline]
    pub fn current_phase(&self) -> usize {
        self.current_phase
    }

    /// Returns the anchor `head` state (phase 0).
    #[inline]
    pub fn head(&self) -> &S {
        &self.head
    }

    /// Returns the remaining orbital tail states (`phases 1..=N`).
    #[inline]
    pub fn tail(&self) -> &[S; N] {
        &self.tail
    }

    /// Totally reads the orbital state at any index via modulo `period >= 1` and bounds-safe access.
    #[inline]
    pub fn get_phase_state(&self, idx: usize) -> &S {
        let rem = total_rem_nonzero(idx, self.period);
        if rem == 0 {
            &self.head
        } else {
            total_get(&self.tail, rem.saturating_sub(1), &self.head)
        }
    }

    /// Returns a reference to the current phase state on the invariant limit cycle.
    #[inline]
    pub fn current_state(&self) -> &S {
        self.get_phase_state(self.current_phase)
    }

    /// Steps cleanly to the next cyclic phase along the fixed attractor orbit.
    #[inline]
    pub fn step(&mut self) -> &S {
        self.current_phase =
            total_rem_nonzero(self.current_phase.saturating_add(1), self.period);
        self.current_state()
    }

    /// Absorbs external perturbations into an orbital phase shift without panicking.
    #[inline]
    pub fn absorb_perturbation(&mut self, distortion_shift: usize) -> &S {
        self.current_phase =
            total_rem_nonzero(self.current_phase.wrapping_add(distortion_shift), self.period);
        self.current_state()
    }
}

/// Cyclic Orbital Homeostasis Engine (dynamically sized via `alloc::vec::Vec`).
///
/// Encapsulates state transitions as a closed cyclical phase orbit guaranteed non-empty by
/// construction (`head` + `tail`), ensuring `period >= 1` (`NonZeroUsize`) without `assert!`,
/// unchecked slice indexing, or raw modulo `%`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attractor<S> {
    head: S,
    tail: Vec<S>,
    current_phase: usize,
    period: NonZeroUsize,
}

#[cfg(feature = "alloc")]
#[axiom_zero(strict)]
impl<S> Attractor<S> {
    /// Initializes an attractor with a guaranteed non-empty limit-cycle orbit (`head :: tail`).
    ///
    /// Because `head` is always present, `period = 1 + tail.len() >= 1` holds statically with zero
    /// assertions.
    #[inline]
    pub fn new(head: S, tail: Vec<S>) -> Self {
        let len = tail.len().saturating_add(1);
        let period = NonZeroUsize::new(len).unwrap_or(NonZeroUsize::MIN);
        Self {
            head,
            tail,
            current_phase: 0,
            period,
        }
    }

    /// Initializes a 1-state fixed-point attractor orbit.
    #[inline]
    pub fn singleton(head: S) -> Self {
        Self::new(head, Vec::new())
    }

    /// Constructively converts a dynamically sized `Vec<S>` into a non-empty `Attractor<S>`,
    /// falling back to `singleton(fallback)` if `orbit` is empty.
    #[inline]
    pub fn from_vec_or(orbit: Vec<S>, fallback: S) -> Self {
        let mut iter = orbit.into_iter();
        match iter.next() {
            Some(head) => Self::new(head, iter.collect()),
            _ => Self::singleton(fallback),
        }
    }

    /// Constructively converts a dynamically sized slice `&[S]` into a non-empty `Attractor<S>`,
    /// falling back to `singleton(fallback)` if `orbit` is empty.
    #[inline]
    pub fn from_slice_or(orbit: &[S], fallback: S) -> Self
    where
        S: Clone,
    {
        match orbit.split_first() {
            Some((head, tail)) => Self::new(head.clone(), tail.to_vec()),
            _ => Self::singleton(fallback),
        }
    }

    /// Returns the orbital period (`>= 1`).
    #[inline]
    pub fn period(&self) -> usize {
        self.period.get()
    }

    /// Returns the statically guaranteed non-zero orbital period.
    #[inline]
    pub fn period_nonzero(&self) -> NonZeroUsize {
        self.period
    }

    /// Returns the current phase offset within `0..self.period()`.
    #[inline]
    pub fn current_phase(&self) -> usize {
        self.current_phase
    }

    /// Returns the anchor `head` state (phase 0).
    #[inline]
    pub fn head(&self) -> &S {
        &self.head
    }

    /// Returns the remaining orbital tail states (`phases 1..period`).
    #[inline]
    pub fn tail(&self) -> &[S] {
        &self.tail
    }

    /// Totally reads the orbital state at any index via modulo `period >= 1` and bounds-safe access.
    #[inline]
    pub fn get_phase_state(&self, idx: usize) -> &S {
        let rem = total_rem_nonzero(idx, self.period);
        if rem == 0 {
            &self.head
        } else {
            total_get(&self.tail, rem.saturating_sub(1), &self.head)
        }
    }

    /// Returns a reference to the current phase state on the invariant limit cycle.
    #[inline]
    pub fn current_state(&self) -> &S {
        self.get_phase_state(self.current_phase)
    }

    /// Steps cleanly to the next cyclic phase along the attractor orbit.
    #[inline]
    pub fn step(&mut self) -> &S {
        self.current_phase =
            total_rem_nonzero(self.current_phase.saturating_add(1), self.period);
        self.current_state()
    }

    /// Absorbs external system disturbances or invalid perturbations into an orbital phase shift,
    /// maintaining invariant stability in tau = 1 step without thread panics.
    #[inline]
    pub fn absorb_perturbation(&mut self, distortion_shift: usize) -> &S {
        self.current_phase =
            total_rem_nonzero(self.current_phase.wrapping_add(distortion_shift), self.period);
        self.current_state()
    }
}

/// Relational Identity Operator measuring equality (`= 0`) vs distinction (`≠ 0`).
pub struct RelationalIdentity<T>(core::marker::PhantomData<T>);

#[axiom_zero(strict)]
impl<T: PartialEq> RelationalIdentity<T> {
    /// Evaluates two entities: returns `Presence::Live(a)` if equal (Zero-Difference),
    /// or `Presence::Boundary(a)` containing an explicit relational separation measure.
    #[inline]
    pub fn measure(a: T, b: T) -> Presence<T> {
        if a == b {
            Presence::new(a)
        } else {
            Presence::boundary(a)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_presence_totality() {
        let live: Presence<i32> = Presence::new(42);
        let bound: Presence<i32> = Presence::boundary(0);

        assert!(live.is_live());
        assert!(!bound.is_live());
        assert_eq!(live.resolve(|x| x + 1, |_| -1), 43);
        assert_eq!(bound.resolve(|x| x + 1, |b| b), 0);
        assert_eq!(Presence::from_option(None, 7), Presence::Boundary(7));
        assert_eq!(
            Presence::<i32>::from_result(Err("boom"), -9),
            Presence::Boundary(-9)
        );
        assert_eq!(live.map_live(|x| x * 2), Presence::Live(84));
        assert_eq!(bound.map_live(|x| x * 2), Presence::Boundary(0));
    }

    #[test]
    fn test_fixed_attractor_no_std_orbit() {
        let mut fixed = FixedAttractor::new(10, [20, 30]);
        assert_eq!(fixed.period(), 3);
        assert_eq!(*fixed.current_state(), 10);
        assert_eq!(*fixed.step(), 20);
        assert_eq!(*fixed.step(), 30);
        assert_eq!(*fixed.absorb_perturbation(4), 10);
        assert_eq!(*fixed.absorb_perturbation(1), 20);

        let single = FixedAttractor::singleton(99);
        assert_eq!(single.period(), 1);
        assert_eq!(*single.current_state(), 99);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn test_attractor_homeostasis_and_nonempty_orbit() {
        let mut attractor = Attractor::new("PHASE_A", alloc::vec!["PHASE_B", "PHASE_C"]);
        assert_eq!(attractor.period(), 3);
        assert_eq!(*attractor.current_state(), "PHASE_A");
        assert_eq!(*attractor.step(), "PHASE_B");
        assert_eq!(*attractor.absorb_perturbation(100), "PHASE_C");
        assert_eq!(
            *attractor.get_phase_state(usize::MAX),
            *attractor.get_phase_state(usize::MAX % 3)
        );

        let empty_fallback = Attractor::from_vec_or(Vec::<i32>::new(), 99);
        assert_eq!(empty_fallback.period(), 1);
        assert_eq!(*empty_fallback.current_state(), 99);
    }

    #[test]
    fn test_total_indexing_copy_swap_split_and_division() {
        let data = [10, 20, 30];
        let fallback = -1;
        assert_eq!(*data.total_get(1, &fallback), 20);
        assert_eq!(*data.total_get(99, &fallback), -1);
        assert_eq!(total_get_copy(&data, 99, 0), 0);

        let mut mut_data = [1, 2, 3];
        assert!(mut_data.total_set(1, 22));
        assert!(!mut_data.total_set(10, 99));
        assert_eq!(mut_data, [1, 22, 3]);
        assert!(total_swap(&mut mut_data, 0, 2));
        assert!(!total_swap(&mut mut_data, 0, 99));
        assert_eq!(mut_data, [3, 22, 1]);

        let mut dst = [0_u8; 2];
        assert_eq!(total_copy_slice(&mut dst, &[7, 8, 9]), 2);
        assert_eq!(dst, [7, 8]);
        assert_eq!(total_split_at(&mut_data, 10), (&[3, 22, 1][..], &[][..]));

        let mask = [true, false];
        assert!(mask_get(&mask, 0));
        assert!(!mask_get(&mask, 1));
        assert!(!mask_get(&mask, 5));

        assert_eq!(total_div_usize(10, 0, 0), 0);
        assert_eq!(total_div_u32(10, 0, 7), 7);
        assert_eq!(total_div_u64(10, 2, 0), 5);
        assert_eq!(total_div_i32(i32::MIN, -1, 0), 0);
        assert_eq!(total_div_isize(isize::MIN, -1, -1), -1);
        assert_eq!(total_div_i64(i64::MIN, -1, 0), 0);
        assert_eq!(total_div_f32(4.0, 0.0, 1.0), 1.0);
        assert_eq!(total_div_f32_eps(1e-15, 1e-15, 0.0, 99.0), 1.0);
        assert_eq!(total_div_f32(f32::NAN, 2.0, -5.0), -5.0);
        assert_eq!(total_clamp_f32(f32::NAN, 2.0, 5.0), 2.0);
        assert_eq!(total_clamp_f64(100.0, 5.0, 1.0), 5.0);
        assert!((total_div_unit_shifted_f32(3.0, 2.0) - 1.0).abs() < 1e-6);
        assert_eq!(total_div_unit_shifted_f32(f32::INFINITY, 1.0), 0.0);
    }

    #[test]
    fn test_newton_sqrt_and_sanitize_bounded_seu_guard() {
        for &val in &[1e-20_f32, 0.25, 1.0, 2.0, 9.0, 1e10, 1e20] {
            let approx = sqrt_newton_f32(val);
            let exact = val.sqrt();
            let rel_err = (approx - exact).abs() / exact;
            assert!(rel_err < 1e-6, "val={val}: approx={approx} exact={exact}");
        }
        assert_eq!(sqrt_newton_f32(0.0), 0.0);
        assert_eq!(sqrt_newton_f32(-4.0), 0.0);
        assert_eq!(sqrt_newton_f32(f32::NAN), 0.0);
        assert_eq!(sqrt_newton_f32(f32::INFINITY), 0.0);

        assert_eq!(sanitize_bounded_f32(0.5, 1.0), 0.5);
        assert_eq!(sanitize_bounded_f32(1e25, 1.0), 0.0);
        assert_eq!(sanitize_bounded_f32(-1e30, 1.0), 0.0);
        assert_eq!(sanitize_bounded_f32(f32::MAX, 10.0), 0.0);
        assert_eq!(sanitize_bounded_f32(f32::NAN, 10.0), 0.0);
        assert_eq!(sanitize_bounded_f32(f32::INFINITY, 10.0), 0.0);

        let mut vec = [0.25_f32, 1e25_f32, -0.5_f32, -1e30_f32];
        sanitize_bounded_slice_f32(&mut vec, 1.0);
        assert_eq!(vec, [0.25, 0.0, -0.5, 0.0]);
    }
}
