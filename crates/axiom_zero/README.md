# `axiom-zero`

[![GitHub](https://img.shields.io/badge/github-Worobushka%2Faxiom--zero-blue.svg)](https://github.com/Worobushka/axiom-zero)
[![Version](https://img.shields.io/badge/version-0.2.0-orange.svg)](#quickstart)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![no_std](https://img.shields.io/badge/no__std-compatible-brightgreen.svg)](#feature-flags)

> **Compile-time totality validation and homeostatic runtime for zero-crash Rust systems.**

`axiom-zero` is a Rust toolkit for high-assurance loops, embedded/WASM targets, and fault-tolerant pipelines where thread panics, out-of-bounds traps, and unhandled empty states are unacceptable.

It pairs a **syntax-level procedural macro guard (`#[axiom_zero]`)** with a **`no_std`-compatible runtime of total containers and arithmetic primitives** (`Presence<T>`, `Attractor<S>`, `FixedAttractor<S, N>`, `total_div_*`, `total_clamp_*`, `total_copy_slice`, `total_swap`, and deterministic Newton-Raphson `sqrt`).

---

## What's New in `v0.2.0`

* **Parameterized Attribute Profiles:** Decoupled base totality (`#[axiom_zero]`) from specialized constraints (`strict_math`, `no_unsafe`, `strict_std`, `strict`, `allow_math`) and added crate-level opt-in `strict_math_by_default`.
* **Spanned Diagnostics (`syn::Error`):** Compiler errors now highlight the exact violating expression/token and aggregate every violation in a single pass instead of attaching one blob to the top attribute.
* **No False Positives on Domain Enums:** `[E007]` now catches bare `None` and `Option::None` (plus match patterns) without flagging custom `MyEnum::None` variants.
* **Expanded Static Rules (`[E001]`–`[E015]`):** Added `[E014]` (`no_unsafe`: `unsafe` blocks/fns/impls, `*_unchecked`, `transmute`), `[E015]` (`.split_at()`, `.chunks()`, `.windows()`, `.borrow_mut()`, plus `.clamp()` / `.copy_from_slice()` / `.swap()` under `strict_std`), `.div()`/`.index()` method-form traps, `dbg!`/`matches!`/`assert_matches!`/`vec![v; len]` macro bodies.
* **Pure `no_std` + `alloc` Split:** Added zero-allocation `FixedAttractor<S, const N: usize>`, moved `Attractor<S>` from `std` to `alloc`, and shipped `total_copy_slice`, `total_swap`, `total_split_at`, `total_clamp_f64`, `total_div_f32_eps`/`f64_eps`, `total_div_{u32,u64,i32,isize}`, and `inv_sqrt_newton_*` / `sqrt_newton_f32`.

---

## Quickstart

```toml
[dependencies]
axiom_zero = "0.2.0"
```

Minimum Supported Rust Version (MSRV): **Rust 1.85** (`edition = "2024"`).

### 1. Attribute Profiles

| Attribute / Feature | Enforced Rules | Typical Use Case |
| :--- | :--- | :--- |
| `#[axiom_zero]` | `[E001]`–`[E011]` + core `[E015]` | General zero-panic application & service code |
| `#[axiom_zero(strict_math)]` | Above + `[E012]` (transcendentals), `[E013]` (`sqrt`) | Deterministic Q-format / algebraic / bit-exact math |
| `#[axiom_zero(no_unsafe)]` | Above + `[E014]` (`unsafe`, `*_unchecked`, `transmute`) | Untrusted logic & strict safe-Rust verification |
| `#[axiom_zero(strict_std)]` | Above + `.clamp()`, `.copy_from_slice()`, `.swap()` | Catching subtle panic-on-mismatch `std` methods |
| `#[axiom_zero(strict)]` | All rules `[E001]`–`[E015]` | Maximum static enforcement |
| `#[axiom_zero(allow_math)]` | Opts out of `[E012]`/`[E013]` locally | Overrides crate feature `strict_math_by_default` |

---

### 2. Total Presence (`Presence<T>`)

```rust
use axiom_zero::{axiom_zero, Presence};

#[derive(Debug, PartialEq, Eq)]
pub struct UserSession {
    pub user_id: u64,
    pub permissions: u8,
}

#[axiom_zero(strict)]
pub fn fetch_session(user_id: u64) -> Presence<UserSession> {
    if user_id == 42 {
        Presence::new(UserSession { user_id: 42, permissions: 0xFF })
    } else {
        Presence::boundary(UserSession { user_id: 0, permissions: 0x00 })
    }
}
```

---

### 3. Homeostatic Attractors (`FixedAttractor` for `no_std`, `Attractor` for `alloc`)

```rust
use axiom_zero::FixedAttractor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Ingest,
    Verify,
    Commit,
}

let mut orbit = FixedAttractor::new(Phase::Ingest, [Phase::Verify, Phase::Commit]);
assert_eq!(*orbit.step(), Phase::Verify);
assert_eq!(*orbit.absorb_perturbation(1), Phase::Commit);
```

---

## Feature Flags

| Feature | Default | Description |
| :--- | :--- | :--- |
| `std` | Yes | Enables standard library support (`std` implies `alloc`) |
| `alloc` | via `std` | Enables dynamic `Attractor<S>` backed by `alloc::vec::Vec` without `std` |
| *none* (`default-features = false`) | No | Pure `#![no_std]` with `FixedAttractor<S, N>`, `Presence<T>`, total math & slice helpers |
| `strict_math_by_default` | No | Makes bare `#[axiom_zero]` enforce `[E012]` and `[E013]` across a crate |

---

## Validation Error Codes (`[E001]`–`[E015]`)

Inside any `#[axiom_zero]` function, `impl`, or module (`#[test]` and `#[cfg(test)]` are exempted):

| Code | Rejected Construct | Replacement in `axiom_zero` |
| :--- | :--- | :--- |
| `[E001]` | `panic!` | `Presence::boundary(...)` or `Attractor::absorb_perturbation` |
| `[E002]`–`[E004]` | `todo!`, `unimplemented!`, `unreachable!` | Total match arms & boundary tokens |
| `[E005]`–`[E006]` | `.unwrap*()`, `.expect*()` (method & UFCS) | `.resolve(...)`, `.unwrap_or(...)`, `Presence::from_option` / `from_result` |
| `[E007]` | Bare `None` and `Option::None` (expr & patterns) | `Presence::boundary(default)` or `_ => ...` wildcard |
| `[E008]` | `assert*!`, `debug_assert*!`, `assert_matches!` | `RelationalIdentity::measure` or `Presence<T>` |
| `[E009]` | `exit`, `abort`, `panic_any`, `libc::exit`/`abort` | Explicit boundary state transition |
| `[E010]` | `arr[i]`, `Index::index`, `.index()` / `.index_mut()` | `total_get`, `total_get_copy`, `total_set`, `mask_get`, `TotalSliceExt` |
| `[E011]` | `/`, `/=`, `%`, `%=`, `Div::div`, `.div()`/`.rem()`, macro exprs (`vec!`, `dbg!`) | `total_div_*`, `total_rem_*`, `total_div_f32_eps`, `total_div_unit_shifted_*` |
| `[E012]` *(opt-in)* | Transcendentals (`exp`, `ln`, `sin`, `cos`, `tanh`, `powf`, `cbrt`, `hypot`) | Bounded rational/algebraic operators |
| `[E013]` *(opt-in)* | `.sqrt()` and UFCS `sqrt` | `inv_sqrt_newton_2step_f32`, `inv_sqrt_newton_f32`, `sqrt_newton_f32` |
| `[E014]` *(opt-in)* | `unsafe` blocks/fns/impls, `*_unchecked`, `transmute` | Safe total wrappers |
| `[E015]` | `.split_at*()`, `.swap_remove()`, `.chunks*()`, `.windows()`, `.borrow_mut()`, plus (`strict_std`) `.clamp()`, `.copy_from_slice()`, `.swap()` | `total_split_at`, `total_copy_slice`, `total_swap`, `total_clamp_f32`/`f64`, `.split_at_checked()`, `.try_borrow_mut()` |

---

## Scope & Honest Limitations

`#[axiom_zero]` operates on Rust **syntax tokens (AST)** at macro-expansion time:

* **No whole-program type/call-graph analysis:** Calls to *unannotated* external functions or trait methods cannot be inspected by a proc-macro. Annotate your own boundaries with `#[axiom_zero]`.
* **Debug integer arithmetic:** Standard `+`, `-`, `*`, `<<`, `>>` on integers are still subject to Rust debug overflow checks unless you use `.saturating_*` / `.wrapping_*` / `.checked_*`.
* **Opaque custom macros:** Custom declarative/proc macros outside the inspected std set (`vec!`, `format*!`, `print*!`, `write*!`, `dbg!`, `matches!`, `assert_matches!`) are not expanded prior to visiting.
* **Host OOM:** Using `alloc` (`Attractor<S>`) still assumes allocator availability; for strict zero-allocation targets, build with `default-features = false` and use `FixedAttractor<S, N>`.

---

## Running Tests & Examples

```bash
cargo test --manifest-path axiom_zero_macros/Cargo.toml
cargo test
cargo test --features strict_math_by_default
cargo check --no-default-features
cargo check --no-default-features --features alloc
cargo run --example 05_strict_profiles_and_fixed_attractor
```

---

## Authors & License

Created by **Adrian Aleksandrovich İşmuhanov** (`adrian@sizf.dev`) and **Sofia Sidorenko** (`devcore@sizf.dev`) — [sizf.dev](https://sizf.dev).

Dual-licensed under either:

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT License ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
