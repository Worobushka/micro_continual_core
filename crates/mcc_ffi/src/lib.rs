//! Panic-safe C ABI (`cdylib` / `rlib`) exposing `MicroContinualCore v0.6.0`.
//!
//! All `extern "C"` functions validate pointers/lengths, wrap execution in
//! `std::panic::catch_unwind`, and return negative error codes instead of unwinding across FFI.

use core::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

use micro_continual_core::modular::config::EngineConfig;
use micro_continual_core::modular::engine::DynamicEngine;
use micro_continual_core::serde_bin::{BankQuant, SerdeError};
use micro_continual_core::FaultInjectable;

pub const MCC_ABI_VERSION: u32 = 1;
pub const MCC_OK: i32 = 0;
pub const MCC_ERR_ARG: i32 = -1;
pub const MCC_ERR_PANIC: i32 = -99;

/// Opaque handle owning a `DynamicEngine` plus reusable scratch buffer (`0` per-call heap allocs).
pub struct MccHandle {
    engine: DynamicEngine,
    out_scratch: Vec<f32>,
}

#[inline]
fn map_serde_err(e: SerdeError) -> i32 {
    match e {
        SerdeError::BufferTooSmall => -2,
        SerdeError::Truncated => -3,
        SerdeError::BadMagic => -4,
        SerdeError::UnsupportedVersion => -5,
        SerdeError::ChecksumMismatch => -6,
        SerdeError::InvalidEnumTag => -7,
        SerdeError::ConfigMismatch => -8,
        SerdeError::CapacityExceeded => -9,
    }
}

#[inline]
unsafe fn slice_from_raw_opt<'a, T>(ptr: *const T, len: i32) -> Option<&'a [T]> {
    if len < 0 {
        return None;
    }
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(ptr, len as usize) })
}

#[inline]
unsafe fn slice_mut_from_raw_opt<'a, T>(ptr: *mut T, len: i32) -> Option<&'a mut [T]> {
    if len < 0 {
        return None;
    }
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts_mut(ptr, len as usize) })
}

#[inline]
fn ffi_i32<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MCC_ERR_PANIC)
}

#[inline]
fn ffi_i64<F: FnOnce() -> i64>(f: F) -> i64 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MCC_ERR_PANIC as i64)
}

fn new_handle_with_cfg(cfg: EngineConfig, scratch_len: usize) -> *mut MccHandle {
    let mut engine = DynamicEngine::new(cfg);
    engine.start_episode();
    let handle = Box::new(MccHandle {
        engine,
        out_scratch: vec![0.0_f32; scratch_len.max(1)],
    });
    Box::into_raw(handle)
}

#[unsafe(no_mangle)]
pub extern "C" fn mcc_abi_version() -> u32 {
    MCC_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn mcc_engine_new_one_config(
    num_classes: i32,
    raw_in_dim: i32,
    seed: u64,
) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if num_classes <= 0 || raw_in_dim <= 0 {
            return core::ptr::null_mut();
        }
        let nc = num_classes as usize;
        let ri = raw_in_dim as usize;
        new_handle_with_cfg(EngineConfig::one_config(nc, ri, seed), nc) as *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn mcc_engine_new_cortical(
    num_classes: i32,
    raw_in_dim: i32,
    max_banks: i32,
    seed: u64,
) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if num_classes <= 0 || raw_in_dim <= 0 || max_banks <= 0 {
            return core::ptr::null_mut();
        }
        let nc = num_classes as usize;
        let ri = raw_in_dim as usize;
        let mb = max_banks as usize;
        new_handle_with_cfg(EngineConfig::cortical_columns(nc, ri, mb, seed), nc) as *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn mcc_engine_new_continuous_rl(
    action_dim: i32,
    raw_in_dim: i32,
    max_banks: i32,
    seed: u64,
) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if action_dim <= 0 || raw_in_dim <= 0 || max_banks <= 0 {
            return core::ptr::null_mut();
        }
        let ad = action_dim as usize;
        let ri = raw_in_dim as usize;
        let mb = max_banks as usize;
        new_handle_with_cfg(EngineConfig::continuous_rl(ad, ri, mb, seed), ad) as *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn mcc_engine_new_multi_reg(
    out_dim: i32,
    raw_in_dim: i32,
    seed: u64,
) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if out_dim <= 0 || raw_in_dim <= 0 {
            return core::ptr::null_mut();
        }
        let od = out_dim as usize;
        let ri = raw_in_dim as usize;
        new_handle_with_cfg(EngineConfig::multi_reg(od, ri, seed), od) as *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

/// Frees an `MccHandle` allocated by any `mcc_engine_new_*` constructor.
///
/// # Safety
/// `handle` must be null or a valid pointer previously returned by `mcc_engine_new_*` that has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_engine_free(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            unsafe { drop(Box::from_raw(handle as *mut MccHandle)) };
        }
    }));
}

/// Resets episode state for `handle`.
///
/// # Safety
/// `handle` must be null or a valid, exclusively mutable pointer to `MccHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_start_episode(handle: *mut c_void) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        h.engine.start_episode();
        MCC_OK
    })
}

/// Runs one online classification step.
///
/// # Safety
/// `handle` must be null or valid; `x_ptr` must be valid for `x_len` `f32` elements; `out_pred` and `out_conf` may be null or valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_step_class(
    handle: *mut c_void,
    x_ptr: *const f32,
    x_len: i32,
    target_class: i32,
    has_target: i32,
    train: i32,
    seu_guard: i32,
    out_pred: *mut i32,
    out_conf: *mut f32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() || target_class < 0 {
            return MCC_ERR_ARG;
        }
        let x = match unsafe { slice_from_raw_opt(x_ptr, x_len) } {
            Some(s) if !s.is_empty() => s,
            _ => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        let (pred, conf) = h.engine.step_supervised_class(
            x,
            target_class as usize,
            has_target != 0,
            train != 0,
            seu_guard != 0,
        );
        if !out_pred.is_null() {
            unsafe { *out_pred = pred as i32 };
        }
        if !out_conf.is_null() {
            unsafe { *out_conf = conf };
        }
        MCC_OK
    })
}

/// Runs one online multi-output regression step.
///
/// # Safety
/// `handle` must be null or valid; `x_ptr`, `y_ptr`, and `out_pred_ptr` must be valid for their respective lengths (or null when len is 0 where permitted).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_step_reg(
    handle: *mut c_void,
    x_ptr: *const f32,
    x_len: i32,
    y_ptr: *const f32,
    y_len: i32,
    has_target: i32,
    train: i32,
    seu_guard: i32,
    out_pred_ptr: *mut f32,
    out_pred_len: i32,
    out_loss: *mut f32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let x = match unsafe { slice_from_raw_opt(x_ptr, x_len) } {
            Some(s) if !s.is_empty() => s,
            _ => return MCC_ERR_ARG,
        };
        let y = match unsafe { slice_from_raw_opt(y_ptr, y_len) } {
            Some(s) => s,
            None => return MCC_ERR_ARG,
        };
        let out_pred = match unsafe { slice_mut_from_raw_opt(out_pred_ptr, out_pred_len) } {
            Some(s) => s,
            None => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        let req_out = h.engine.cfg.head.reg_dim.max(1);
        if h.out_scratch.len() < req_out {
            return MCC_ERR_ARG;
        }
        let pred_dst = if out_pred.is_empty() {
            &mut h.out_scratch[..req_out]
        } else {
            out_pred
        };
        let loss = h.engine.step_supervised_multi_reg(
            x,
            y,
            has_target != 0,
            train != 0,
            seu_guard != 0,
            pred_dst,
        );
        if !out_loss.is_null() {
            unsafe { *out_loss = loss };
        }
        MCC_OK
    })
}

/// Runs one discrete RL policy decision step.
///
/// # Safety
/// `handle` must be null or valid; `x_ptr` must be valid for `x_len` elements; `out_act` and `out_val` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_decide_rl(
    handle: *mut c_void,
    x_ptr: *const f32,
    x_len: i32,
    train: i32,
    inject_seu: i32,
    seu_guard: i32,
    out_act: *mut i32,
    out_val: *mut f32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let x = match unsafe { slice_from_raw_opt(x_ptr, x_len) } {
            Some(s) if !s.is_empty() => s,
            _ => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        let (act, val) = h
            .engine
            .decide_rl(x, train != 0, inject_seu != 0, seu_guard != 0);
        if !out_act.is_null() {
            unsafe { *out_act = act as i32 };
        }
        if !out_val.is_null() {
            unsafe { *out_val = val };
        }
        MCC_OK
    })
}

/// Runs one continuous RL (`ContinuousActorCritic`) decision step.
///
/// # Safety
/// `handle` must be null or valid; `x_ptr` and `out_act_ptr` must be valid for `x_len` and `out_act_len` elements; `out_val` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_decide_continuous_rl(
    handle: *mut c_void,
    x_ptr: *const f32,
    x_len: i32,
    train: i32,
    inject_seu: i32,
    seu_guard: i32,
    out_act_ptr: *mut f32,
    out_act_len: i32,
    out_val: *mut f32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let x = match unsafe { slice_from_raw_opt(x_ptr, x_len) } {
            Some(s) if !s.is_empty() => s,
            _ => return MCC_ERR_ARG,
        };
        let out_act = match unsafe { slice_mut_from_raw_opt(out_act_ptr, out_act_len) } {
            Some(s) if !s.is_empty() => s,
            _ => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        let val = h.engine.decide_continuous_rl(
            x,
            out_act,
            train != 0,
            inject_seu != 0,
            seu_guard != 0,
        );
        if !out_val.is_null() {
            unsafe { *out_val = val };
        }
        MCC_OK
    })
}

/// Delivers an online RL reward transition.
///
/// # Safety
/// `handle` must be null or valid; `next_x_ptr` must be valid for `next_x_len` elements (or null if 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_observe_rl_reward(
    handle: *mut c_void,
    reward: f32,
    next_x_ptr: *const f32,
    next_x_len: i32,
    done: i32,
    train: i32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let next_x = match unsafe { slice_from_raw_opt(next_x_ptr, next_x_len) } {
            Some(s) => s,
            None => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        h.engine
            .observe_rl_reward(reward, next_x, done != 0, train != 0);
        MCC_OK
    })
}

/// Reports episode score in `[0, 1]` to the regime controller.
///
/// # Safety
/// `handle` must be null or valid; `out_drift` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_end_episode(
    handle: *mut c_void,
    score_01: f32,
    train: i32,
    out_drift: *mut i32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        let drift = h.engine.end_episode_score(score_01, train != 0);
        if !out_drift.is_null() {
            unsafe { *out_drift = if drift { 1 } else { 0 } };
        }
        MCC_OK
    })
}

/// Returns total engine memory footprint in bytes.
///
/// # Safety
/// `handle` must be null or a valid pointer to `MccHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_memory_bytes(handle: *const c_void) -> i64 {
    ffi_i64(|| {
        if handle.is_null() {
            return MCC_ERR_ARG as i64;
        }
        let h = unsafe { &*(handle as *const MccHandle) };
        h.engine.memory_footprint_bytes() as i64
    })
}

/// Returns cumulative SEU fault scrub count.
///
/// # Safety
/// `handle` must be null or a valid pointer to `MccHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_seu_faults(handle: *const c_void) -> i64 {
    ffi_i64(|| {
        if handle.is_null() {
            return MCC_ERR_ARG as i64;
        }
        let h = unsafe { &*(handle as *const MccHandle) };
        h.engine.total_seu_faults() as i64
    })
}

/// Returns exact byte length required for an `MCC6` checkpoint.
///
/// # Safety
/// `handle` must be null or a valid pointer to `MccHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_checkpoint_len(handle: *const c_void) -> i64 {
    ffi_i64(|| {
        if handle.is_null() {
            return MCC_ERR_ARG as i64;
        }
        let h = unsafe { &*(handle as *const MccHandle) };
        h.engine.checkpoint_byte_len() as i64
    })
}

/// Writes an `MCC6` checkpoint into caller-owned buffer `dst[..dst_len]`.
///
/// # Safety
/// `handle` must be null or valid; `dst` must be valid for `dst_len` writable bytes (or null if `dst_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_save_checkpoint(
    handle: *const c_void,
    dst: *mut u8,
    dst_len: i32,
) -> i64 {
    ffi_i64(|| {
        if handle.is_null() {
            return MCC_ERR_ARG as i64;
        }
        let buf = match unsafe { slice_mut_from_raw_opt(dst, dst_len) } {
            Some(b) => b,
            None => return MCC_ERR_ARG as i64,
        };
        let h = unsafe { &*(handle as *const MccHandle) };
        match h.engine.write_checkpoint_into(buf) {
            Ok(n) => n as i64,
            Err(e) => map_serde_err(e) as i64,
        }
    })
}

/// Restores engine state from an `MCC6` checkpoint buffer.
///
/// # Safety
/// `handle` must be null or valid; `src` must be valid for `src_len` readable bytes (or null if `src_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_load_checkpoint(
    handle: *mut c_void,
    src: *const u8,
    src_len: i32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() {
            return MCC_ERR_ARG;
        }
        let buf = match unsafe { slice_from_raw_opt(src, src_len) } {
            Some(b) => b,
            None => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        match h.engine.load_checkpoint_in_place(buf) {
            Ok(()) => MCC_OK,
            Err(e) => map_serde_err(e),
        }
    })
}

/// Returns exact byte length required for an `MCB6` bank capsule (`quant`: `0=F32`, `1=Q14`).
///
/// # Safety
/// `handle` must be null or a valid pointer to `MccHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_bank_capsule_len(
    handle: *const c_void,
    bank_idx: i32,
    quant: i32,
) -> i64 {
    ffi_i64(|| {
        if handle.is_null() || bank_idx < 0 {
            return MCC_ERR_ARG as i64;
        }
        let q = match quant {
            0 => BankQuant::F32,
            1 => BankQuant::Q14,
            _ => return MCC_ERR_ARG as i64,
        };
        let h = unsafe { &*(handle as *const MccHandle) };
        h.engine.bank_capsule_byte_len(bank_idx as usize, q) as i64
    })
}

/// Exports one bank as an `MCB6` capsule into `dst[..dst_len]`.
///
/// # Safety
/// `handle` must be null or valid; `dst` must be valid for `dst_len` writable bytes (or null if `dst_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_export_bank(
    handle: *const c_void,
    bank_idx: i32,
    quant: i32,
    dst: *mut u8,
    dst_len: i32,
) -> i64 {
    ffi_i64(|| {
        if handle.is_null() || bank_idx < 0 {
            return MCC_ERR_ARG as i64;
        }
        let q = match quant {
            0 => BankQuant::F32,
            1 => BankQuant::Q14,
            _ => return MCC_ERR_ARG as i64,
        };
        let buf = match unsafe { slice_mut_from_raw_opt(dst, dst_len) } {
            Some(b) => b,
            None => return MCC_ERR_ARG as i64,
        };
        let h = unsafe { &*(handle as *const MccHandle) };
        match h.engine.export_bank_into(bank_idx as usize, q, buf) {
            Ok(n) => n as i64,
            Err(e) => map_serde_err(e) as i64,
        }
    })
}

/// Imports an `MCB6` bank capsule into `dst_bank_idx`.
///
/// # Safety
/// `handle` must be null or valid; `src` must be valid for `src_len` readable bytes (or null if `src_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mcc_import_bank(
    handle: *mut c_void,
    dst_bank_idx: i32,
    src: *const u8,
    src_len: i32,
) -> i32 {
    ffi_i32(|| {
        if handle.is_null() || dst_bank_idx < 0 {
            return MCC_ERR_ARG;
        }
        let buf = match unsafe { slice_from_raw_opt(src, src_len) } {
            Some(b) => b,
            None => return MCC_ERR_ARG,
        };
        let h = unsafe { &mut *(handle as *mut MccHandle) };
        match h.engine.import_bank_from_slice(dst_bank_idx as usize, buf) {
            Ok(()) => MCC_OK,
            Err(e) => map_serde_err(e),
        }
    })
}
