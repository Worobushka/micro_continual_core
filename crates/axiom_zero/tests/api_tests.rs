// SPDX-License-Identifier: MIT OR Apache-2.0

use axiom_zero::{
    axiom_zero, inv_sqrt_newton_2step_f32, inv_sqrt_newton_f32, mask_get, sanitize_bounded_f32,
    sqrt_newton_f32, total_clamp_f32, total_clamp_f64, total_copy_slice, total_div_f32,
    total_div_f32_eps, total_div_i32, total_div_u32, total_div_unit_shifted_f32, total_div_usize,
    total_get_copy, total_rem_nonzero, total_split_at, total_swap, Attractor, FixedAttractor,
    Presence, RelationalIdentity, TotalSliceExt,
};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum CustomMode {
    Active,
    None,
}

#[test]
fn test_presence_resolution() {
    let active: Presence<i32> = Presence::new(100);
    let boundary: Presence<i32> = Presence::boundary(-1);

    assert_eq!(active.resolve(|v| v * 2, |_| 0), 200);
    assert_eq!(boundary.resolve(|v| v * 2, |b| b), -1);
    assert_eq!(
        active.and_then(|v| Presence::new(v + 5), Presence::boundary),
        Presence::Live(105)
    );
}

#[test]
fn test_attractor_and_fixed_attractor_homeostasis() {
    let mut fsm = Attractor::new(10, vec![20, 30, 40]);

    assert_eq!(fsm.period(), 4);
    assert_eq!(*fsm.current_state(), 10);
    assert_eq!(*fsm.step(), 20);
    assert_eq!(*fsm.step(), 30);

    let recovered = fsm.absorb_perturbation(1);
    assert_eq!(*recovered, 40);

    let fallback_fsm = Attractor::from_vec_or(Vec::<i32>::new(), 77);
    assert_eq!(fallback_fsm.period(), 1);
    assert_eq!(*fallback_fsm.current_state(), 77);

    let mut fixed = FixedAttractor::new("A", ["B", "C"]);
    assert_eq!(fixed.period(), 3);
    assert_eq!(*fixed.step(), "B");
    assert_eq!(*fixed.absorb_perturbation(2), "A");
}

#[test]
fn test_relational_identity() {
    let same = RelationalIdentity::measure(55, 55);
    let diff = RelationalIdentity::measure(55, 60);

    assert!(same.is_live());
    assert!(!diff.is_live());
}

#[axiom_zero(strict)]
fn validated_strict_pipeline(values: &[f32], mask: &[bool], idx: usize) -> Presence<f32> {
    if !mask_get(mask, idx) {
        return Presence::boundary(0.0);
    }
    let _mode = CustomMode::None;
    let raw = total_get_copy(values, idx, 0.0);
    let guarded = sanitize_bounded_f32(raw, 100.0);
    let clamped = total_clamp_f32(guarded, -50.0, 50.0);
    let root = sqrt_newton_f32(clamped.abs());
    let scaled = total_div_unit_shifted_f32(root, clamped * clamped);
    let fallback_slice = 0.0_f32;
    let check = *values.total_get(idx, &fallback_slice);
    if check.is_finite() && check.abs() <= 100.0 {
        Presence::new(scaled)
    } else {
        Presence::boundary(0.0)
    }
}

#[axiom_zero(allow_math)]
fn explicit_allow_math_fn(x: f32) -> f32 {
    x.sin().sqrt()
}

#[test]
fn test_total_helpers_under_strict_macro() {
    let values = [4.0_f32, 1e25_f32, f32::NAN, f32::MAX];
    let mask = [true, true, true, true];

    assert!(validated_strict_pipeline(&values, &mask, 0).is_live());
    assert_eq!(validated_strict_pipeline(&values, &mask, 1), Presence::Boundary(0.0));
    assert_eq!(validated_strict_pipeline(&values, &mask, 2), Presence::Boundary(0.0));
    assert_eq!(validated_strict_pipeline(&values, &mask, 3), Presence::Boundary(0.0));
    assert_eq!(validated_strict_pipeline(&values, &mask, 99), Presence::Boundary(0.0));

    let nz = NonZeroUsize::new(4).unwrap();
    assert_eq!(total_rem_nonzero(11, nz), 3);
    assert_eq!(total_div_usize(42, 0, 999), 999);
    assert_eq!(total_div_u32(15, 3, 0), 5);
    assert_eq!(total_div_i32(i32::MIN, -1, 0), 0);
    assert_eq!(total_div_f32(10.0, 0.0, -1.0), -1.0);
    assert_eq!(total_div_f32_eps(1e-18, 1e-18, 0.0, 0.0), 1.0);
    assert_eq!(total_clamp_f64(f64::NAN, 1.0, 5.0), 1.0);

    let mut buf = [1, 2, 3, 4];
    assert!(total_swap(&mut buf, 1, 3));
    assert_eq!(buf, [1, 4, 3, 2]);
    let mut dst = [0; 2];
    assert_eq!(total_copy_slice(&mut dst, &buf), 2);
    assert_eq!(dst, [1, 4]);
    assert_eq!(total_split_at(&buf, 2), (&[1, 4][..], &[3, 2][..]));

    assert!((inv_sqrt_newton_2step_f32(4.0) - 0.5).abs() < 1e-4);
    assert!((inv_sqrt_newton_f32(4.0) - 0.5).abs() < 1e-6);
    assert!((explicit_allow_math_fn(0.0) - 0.0).abs() < 1e-6);
}
