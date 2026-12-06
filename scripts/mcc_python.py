#!/usr/bin/env python3
"""Python ctypes client & self-test for MicroContinualCore v0.6.0 (`mcc_ffi`)."""

import argparse
import ctypes
import math
import os
import sys
from ctypes import POINTER, byref, c_float, c_int32, c_int64, c_uint8, c_uint32, c_uint64, c_void_p
from pathlib import Path


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    if sys.platform.startswith("win"):
        candidates = [
            root / "target" / "release" / "mcc_ffi.dll",
            root / "target" / "debug" / "mcc_ffi.dll",
        ]
    elif sys.platform == "darwin":
        candidates = [
            root / "target" / "release" / "libmcc_ffi.dylib",
            root / "target" / "debug" / "libmcc_ffi.dylib",
        ]
    else:
        candidates = [
            root / "target" / "release" / "libmcc_ffi.so",
            root / "target" / "debug" / "libmcc_ffi.so",
        ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def load_mcc_lib(path: Path | None = None):
    lib_path = path or _default_lib_path()
    if not lib_path.exists():
        raise FileNotFoundError(f"mcc_ffi shared library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))

    lib.mcc_abi_version.argtypes = []
    lib.mcc_abi_version.restype = c_uint32

    lib.mcc_engine_new_one_config.argtypes = [c_int32, c_int32, c_uint64]
    lib.mcc_engine_new_one_config.restype = c_void_p

    lib.mcc_engine_new_cortical.argtypes = [c_int32, c_int32, c_int32, c_uint64]
    lib.mcc_engine_new_cortical.restype = c_void_p

    lib.mcc_engine_new_continuous_rl.argtypes = [c_int32, c_int32, c_int32, c_uint64]
    lib.mcc_engine_new_continuous_rl.restype = c_void_p

    lib.mcc_engine_new_multi_reg.argtypes = [c_int32, c_int32, c_uint64]
    lib.mcc_engine_new_multi_reg.restype = c_void_p

    lib.mcc_engine_free.argtypes = [c_void_p]
    lib.mcc_engine_free.restype = None

    lib.mcc_start_episode.argtypes = [c_void_p]
    lib.mcc_start_episode.restype = c_int32

    lib.mcc_step_class.argtypes = [
        c_void_p,
        POINTER(c_float),
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_int32),
        POINTER(c_float),
    ]
    lib.mcc_step_class.restype = c_int32

    lib.mcc_step_reg.argtypes = [
        c_void_p,
        POINTER(c_float),
        c_int32,
        POINTER(c_float),
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_float),
        c_int32,
        POINTER(c_float),
    ]
    lib.mcc_step_reg.restype = c_int32

    lib.mcc_decide_rl.argtypes = [
        c_void_p,
        POINTER(c_float),
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_int32),
        POINTER(c_float),
    ]
    lib.mcc_decide_rl.restype = c_int32

    lib.mcc_decide_continuous_rl.argtypes = [
        c_void_p,
        POINTER(c_float),
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_float),
        c_int32,
        POINTER(c_float),
    ]
    lib.mcc_decide_continuous_rl.restype = c_int32

    lib.mcc_observe_rl_reward.argtypes = [
        c_void_p,
        c_float,
        POINTER(c_float),
        c_int32,
        c_int32,
        c_int32,
    ]
    lib.mcc_observe_rl_reward.restype = c_int32

    lib.mcc_end_episode.argtypes = [c_void_p, c_float, c_int32, POINTER(c_int32)]
    lib.mcc_end_episode.restype = c_int32

    lib.mcc_memory_bytes.argtypes = [c_void_p]
    lib.mcc_memory_bytes.restype = c_int64

    lib.mcc_seu_faults.argtypes = [c_void_p]
    lib.mcc_seu_faults.restype = c_int64

    lib.mcc_checkpoint_len.argtypes = [c_void_p]
    lib.mcc_checkpoint_len.restype = c_int64

    lib.mcc_save_checkpoint.argtypes = [c_void_p, POINTER(c_uint8), c_int32]
    lib.mcc_save_checkpoint.restype = c_int64

    lib.mcc_load_checkpoint.argtypes = [c_void_p, POINTER(c_uint8), c_int32]
    lib.mcc_load_checkpoint.restype = c_int32

    lib.mcc_bank_capsule_len.argtypes = [c_void_p, c_int32, c_int32]
    lib.mcc_bank_capsule_len.restype = c_int64

    lib.mcc_export_bank.argtypes = [c_void_p, c_int32, c_int32, POINTER(c_uint8), c_int32]
    lib.mcc_export_bank.restype = c_int64

    lib.mcc_import_bank.argtypes = [c_void_p, c_int32, POINTER(c_uint8), c_int32]
    lib.mcc_import_bank.restype = c_int32

    return lib


class MccEngine:
    def __init__(self, lib, handle):
        if not handle:
            raise RuntimeError("Failed to allocate MccHandle")
        self.lib = lib
        self.handle = handle

    def close(self):
        if self.handle:
            self.lib.mcc_engine_free(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def start_episode(self):
        rc = self.lib.mcc_start_episode(self.handle)
        if rc != 0:
            raise RuntimeError(f"mcc_start_episode failed: {rc}")

    def step_class(self, x, target=0, has_target=True, train=True, seu_guard=True):
        arr = (c_float * len(x))(*x)
        pred = c_int32()
        conf = c_float()
        rc = self.lib.mcc_step_class(
            self.handle, arr, len(x), target, int(has_target), int(train), int(seu_guard),
            byref(pred), byref(conf)
        )
        if rc != 0:
            raise RuntimeError(f"mcc_step_class failed: {rc}")
        return int(pred.value), float(conf.value)

    def step_reg(self, x, y, has_target=True, train=True, seu_guard=True):
        ax = (c_float * len(x))(*x)
        ay = (c_float * len(y))(*y)
        out = (c_float * len(y))()
        loss = c_float()
        rc = self.lib.mcc_step_reg(
            self.handle, ax, len(x), ay, len(y), int(has_target), int(train), int(seu_guard),
            out, len(y), byref(loss)
        )
        if rc != 0:
            raise RuntimeError(f"mcc_step_reg failed: {rc}")
        return [float(out[i]) for i in range(len(y))], float(loss.value)

    def decide_continuous_rl(self, x, act_dim, train=True, inject_seu=False, seu_guard=True):
        ax = (c_float * len(x))(*x)
        out = (c_float * act_dim)()
        val = c_float()
        rc = self.lib.mcc_decide_continuous_rl(
            self.handle, ax, len(x), int(train), int(inject_seu), int(seu_guard),
            out, act_dim, byref(val)
        )
        if rc != 0:
            raise RuntimeError(f"mcc_decide_continuous_rl failed: {rc}")
        return [float(out[i]) for i in range(act_dim)], float(val.value)

    def observe_rl_reward(self, reward, next_x, done=False, train=True):
        ax = (c_float * len(next_x))(*next_x)
        rc = self.lib.mcc_observe_rl_reward(
            self.handle, c_float(reward), ax, len(next_x), int(done), int(train)
        )
        if rc != 0:
            raise RuntimeError(f"mcc_observe_rl_reward failed: {rc}")

    def memory_bytes(self) -> int:
        return int(self.lib.mcc_memory_bytes(self.handle))

    def save_checkpoint(self) -> bytes:
        n = int(self.lib.mcc_checkpoint_len(self.handle))
        if n <= 0:
            raise RuntimeError(f"mcc_checkpoint_len failed: {n}")
        buf = (c_uint8 * n)()
        w = int(self.lib.mcc_save_checkpoint(self.handle, buf, n))
        if w != n:
            raise RuntimeError(f"mcc_save_checkpoint failed: {w} != {n}")
        return bytes(buf)

    def load_checkpoint(self, data: bytes) -> int:
        buf = (c_uint8 * len(data)).from_buffer_copy(data)
        return int(self.lib.mcc_load_checkpoint(self.handle, buf, len(data)))

    def export_bank(self, bank_idx: int, quant: int) -> bytes:
        n = int(self.lib.mcc_bank_capsule_len(self.handle, bank_idx, quant))
        if n <= 0:
            raise RuntimeError(f"mcc_bank_capsule_len failed: {n}")
        buf = (c_uint8 * n)()
        w = int(self.lib.mcc_export_bank(self.handle, bank_idx, quant, buf, n))
        if w != n:
            raise RuntimeError(f"mcc_export_bank failed: {w} != {n}")
        return bytes(buf)

    def import_bank(self, dst_bank_idx: int, data: bytes) -> int:
        buf = (c_uint8 * len(data)).from_buffer_copy(data)
        return int(self.lib.mcc_import_bank(self.handle, dst_bank_idx, buf, len(data)))


def run_self_test():
    lib = load_mcc_lib()
    assert lib.mcc_abi_version() == 1

    # 1. Null-pointer safety
    assert lib.mcc_engine_new_one_config(0, 4, 1) is None
    assert lib.mcc_start_episode(None) == -1
    assert lib.mcc_step_class(None, None, 0, 0, 0, 0, 0, None, None) == -1
    assert lib.mcc_memory_bytes(None) == -1

    # 2. Classification convergence + OneConfig RAM check
    with MccEngine(lib, lib.mcc_engine_new_one_config(2, 8, 42)) as cls_eng:
        assert cls_eng.memory_bytes() <= 40 * 1024, f"RAM={cls_eng.memory_bytes()}"
        hits = 0
        for t in range(160):
            y = t % 2
            x = [1.0 if (i % 2 == y) else -0.5 for i in range(8)]
            pred, conf = cls_eng.step_class(x, target=y, has_target=True, train=True)
            assert 0.0 <= conf <= 1.0 and math.isfinite(conf)
            if t >= 100 and pred == y:
                hits += 1
        assert hits >= 50, f"Low late accuracy hits={hits}/60"

        ckpt = cls_eng.save_checkpoint()
        assert ckpt[:4] == b"MCC6"

        # Corruption rejection (-6 = ChecksumMismatch)
        bad = bytearray(ckpt)
        bad[12] ^= 0x33
        assert cls_eng.load_checkpoint(bytes(bad)) == -6

        # Clone restore & bit-identical continuation
        with MccEngine(lib, lib.mcc_engine_new_one_config(2, 8, 999)) as cls_clone:
            assert cls_clone.load_checkpoint(ckpt) == 0
            for t in range(25):
                x = [0.7 * math.sin(t + i) for i in range(8)]
                a = cls_eng.step_class(x, target=t % 2, has_target=True, train=True)
                b = cls_clone.step_class(x, target=t % 2, has_target=True, train=True)
                assert a == b, f"MCC6 continuation diverged: {a} vs {b}"

    # 3. MCB6 F32 vs Q14 2x smaller + faithful import
    with MccEngine(lib, lib.mcc_engine_new_cortical(3, 6, 3, 17)) as cort:
        for t in range(150):
            y = t % 3
            x = [1.2 if (i % 3 == y) else -0.4 for i in range(6)]
            cort.step_class(x, target=y, has_target=True, train=True)
        cap_f32 = cort.export_bank(0, 0)
        cap_q14 = cort.export_bank(0, 1)
        assert cap_f32[:4] == b"MCB6" and cap_q14[:4] == b"MCB6"
        assert len(cap_q14) * 18 < len(cap_f32) * 10
        assert cort.import_bank(0, cap_q14) == 0
        pred_after, conf_after = cort.step_class([1.2, -0.4, -0.4, 1.2, -0.4, -0.4], target=0, has_target=False, train=False)
        assert pred_after == 0 and conf_after > 0.5, f"After Q14 import: pred={pred_after}, conf={conf_after}"

    # 4. Multi-output regression
    with MccEngine(lib, lib.mcc_engine_new_multi_reg(2, 4, 7)) as reg:
        late_losses = []
        for t in range(180):
            s = math.sin(t * 0.15)
            c = math.cos(t * 0.15)
            x = [s, c, s * c, 0.5 * s - 0.5 * c]
            y = [0.7 * s, -0.6 * c]
            pred, loss = reg.step_reg(x, y, has_target=True, train=True)
            assert all(math.isfinite(v) for v in pred) and math.isfinite(loss)
            if t >= 140:
                late_losses.append(loss)
        assert sum(late_losses) / len(late_losses) < 0.08, f"High late reg loss: {late_losses}"

    # 5. Continuous RL
    with MccEngine(lib, lib.mcc_engine_new_continuous_rl(2, 4, 2, 11)) as rl:
        for t in range(60):
            obs = [math.sin(t * 0.2), math.cos(t * 0.2), 0.1, -0.1]
            act, val = rl.decide_continuous_rl(obs, 2, train=True)
            assert len(act) == 2 and all(-1.0 <= a <= 1.0 and math.isfinite(a) for a in act)
            assert math.isfinite(val)
            r = 1.0 - abs(act[0] - obs[0])
            rl.observe_rl_reward(r, obs, done=(t == 59), train=True)

    print("mcc_python.py --self-test PASS (ABI v1, null-safety, OneConfig<=40KB, MCC6 bit-exact, MCB6 Q14, multi-reg, continuous RL)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        print("Use --self-test or import load_mcc_lib / MccEngine.")
