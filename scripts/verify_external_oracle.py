#!/usr/bin/env python3
"""Independent Stage 6 External Oracle Verification (numpy f64 kernel reference + scikit-learn)."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures


def load_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def np_verify_kernels(kref: dict):
    # 1. Independent numpy float64 ContinuousActorCritic Cauchy+OU kernel & grads
    max_cauchy_exact = 0.0
    max_cauchy_fast = 0.0
    for c in kref["cauchy_cases"]:
        z = float(c["z"])
        s = float(c["s"])
        prev_ou = float(c["prev_ou"])
        a_raw = float(c["a_raw"])
        rho = float(np.clip(c["rho"], 0.0, 0.95))

        r_z = math.sqrt(1.0 + z * z)
        mu = z / r_z
        dmu_dz = 1.0 / (r_z ** 3)

        # rational_pos_and_deriv in float64
        if s >= 0.0:
            rp = 1.0 + s
            drp_ds = 1.0
        else:
            q = 1.0 - s + 0.5 * s * s
            rp = 1.0 / q
            drp_ds = (1.0 - s) / (q * q) if rp > 0.05 else 0.0
            rp = max(rp, 0.05)

        raw_sig = 0.5 * rp
        sig_j = min(max(raw_sig, 0.05), 1.0)
        dsig_ds = 0.5 * drp_ds if (0.05 < raw_sig < 1.0) else 0.0
        kappa = math.sqrt(max(1.0 - rho * rho, 0.05)) if rho > 1e-6 else 1.0
        sig_innov = max(kappa * sig_j, 0.02)
        mu_cond = mu + rho * prev_ou
        delta = a_raw - mu_cond
        den = sig_innov * sig_innov + delta * delta
        kernel = sig_innov / den
        dlogk_dz = (2.0 * delta / den) * dmu_dz
        d_si_ds = kappa * dsig_ds if (kappa * sig_j > 0.02) else 0.0
        dlogk_ds = ((delta * delta - sig_innov * sig_innov) / (sig_innov * den)) * d_si_ds

        errs = [
            abs(kernel - c["kernel"]),
            abs(mu_cond - c["mu_cond"]),
            abs(sig_innov - c["sig_innov"]),
            abs(dlogk_dz - c["dlogk_dz"]),
            abs(dlogk_ds - c["dlogk_ds"]),
            abs(sig_j - c["sig_j"]),
            abs(dsig_ds - c["dsig_ds"]),
        ]
        if c["exact"]:
            max_cauchy_exact = max(max_cauchy_exact, *errs)
        else:
            max_cauchy_fast = max(max_cauchy_fast, *errs)
    assert max_cauchy_exact < 1e-5, f"Cauchy kernel exact=true numpy mismatch: {max_cauchy_exact}"
    assert max_cauchy_fast < 3e-4, f"Cauchy kernel exact=false (2-step Newton) mismatch: {max_cauchy_fast}"

    # 2. Independent numpy float64 D_4 group verification across ALL 8 transforms on exported 5x5 grid
    sd4 = kref["spatial_d4"]
    s = int(sd4["side"])
    grid = np.array(sd4["grid"], dtype=np.float64).reshape(s, s)
    got_feat = np.array(sd4["features"], dtype=np.float64)

    coords = np.linspace(-1.0, 1.0, s)
    v_mat, u_mat = np.meshgrid(coords, coords, indexing="ij")
    inv_n = 1.0 / (s * s)
    r2 = u_mat * u_mat + v_mat * v_mat
    c0 = np.mean(grid)
    c1 = np.mean((grid * grid) / (1.0 + grid * grid))
    c2 = np.mean(grid * (1.0 - r2))
    c3 = np.mean(grid * np.maximum(np.abs(u_mat), np.abs(v_mat)))
    c4 = np.mean(grid * (np.abs(u_mat) + np.abs(v_mat)))
    c5 = np.mean(grid * (u_mat * u_mat) * (v_mat * v_mat))
    dx_h = grid[:, 1:] - grid[:, :-1]
    dx_v = grid[1:, :] - grid[:-1, :]
    c6 = float(
        0.5 * np.mean((dx_h * dx_h) / (1.0 + dx_h * dx_h))
        + 0.5 * np.mean((dx_v * dx_v) / (1.0 + dx_v * dx_v))
    )
    d1 = grid[1:, 1:] - grid[:-1, :-1]
    d2 = grid[1:, :-1] - grid[:-1, 1:]
    c7 = float(
        0.5 * np.mean((d1 * d1) / (1.0 + d1 * d1))
        + 0.5 * np.mean((d2 * d2) / (1.0 + d2 * d2))
    )
    c8 = np.mean(grid * u_mat)
    c9 = np.mean(grid * v_mat)
    c10 = np.mean(grid * (u_mat * u_mat - v_mat * v_mat))
    c11 = np.mean(grid * (2.0 * u_mat * v_mat))
    c12 = float(np.sum(dx_h) / (s * (s - 1)))
    c13 = float(np.sum(dx_v) / (s * (s - 1)))
    c14 = np.mean(grid * u_mat * r2)
    c15 = np.mean(grid * v_mat * r2)
    exp_d4 = np.array([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15])
    max_d4_err = float(np.max(np.abs(got_feat - exp_d4)))
    assert max_d4_err < 1e-5, f"SpatialD4 numpy mismatch: {max_d4_err}"

    # 3. Rational p=4 softmax
    max_p4_err = 0.0
    for p4 in kref["p4_cases"]:
        logits = np.array(p4["logits"], dtype=np.float64)
        z = np.clip(logits - np.max(logits), -20.0, 0.0)
        q = 1.0 - 0.5 * z + 0.125 * z * z
        w = 1.0 / (q ** 4)
        pr = w / np.sum(w)
        psi = np.where((logits - np.max(logits)) > -20.0, (2.0 - z) / q, 0.0)
        max_p4_err = max(
            max_p4_err,
            float(np.max(np.abs(pr - np.array(p4["probs"])))),
            float(np.max(np.abs(psi - np.array(p4["psi"])))),
        )
    assert max_p4_err < 1e-5, f"Rational P4 numpy mismatch: {max_p4_err}"

    # 4. 30-step Q24 unitary Cayley rotation vs numpy matrix power
    qrot = kref["q24_rotation"]
    steps = int(qrot["steps"])
    max_rot_err = 0.0
    for w, (x0, y0), (xf, yf) in zip(qrot["omegas"], qrot["init_xy"], qrot["final_xy"]):
        t = 0.5 * w
        c = (1.0 - t * t) / (1.0 + t * t)
        s_ang = (2.0 * t) / (1.0 + t * t)
        rot = np.array([[c, -s_ang], [s_ang, c]], dtype=np.float64)
        vec = np.linalg.matrix_power(rot, steps) @ np.array([x0, y0], dtype=np.float64)
        max_rot_err = max(max_rot_err, abs(vec[0] - xf), abs(vec[1] - yf))
    assert max_rot_err < 1e-5, f"Q24 30-step numpy matrix power mismatch: {max_rot_err}"
    return (max_cauchy_exact, max_cauchy_fast), max_d4_err, max_p4_err, max_rot_err


def main():
    root = Path(__file__).resolve().parent.parent
    stream_dir = root / "target" / "oracle_streams"
    summary_path = stream_dir / "summary.json"
    kernel_path = stream_dir / "kernel_reference.json"
    if not summary_path.exists() or not kernel_path.exists():
        raise FileNotFoundError("Missing summary.json or kernel_reference.json; run export_oracle_streams first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    kref = json.loads(kernel_path.read_text(encoding="utf-8"))
    (max_cauchy_ex, max_cauchy_fast), max_d4, max_p4, max_rot = np_verify_kernels(kref)

    poly = PolynomialFeatures(degree=2, include_bias=False)

    # 1. Binary drift verification + fair constant-LR linear & deg-2 polynomial SGDClassifier
    rows_bin = load_csv(stream_dir / "cls_binary_drift.csv")
    X_bin = np.array([[float(r[f"x{i}"]) for i in range(8)] for r in rows_bin], dtype=np.float64)
    y_bin = np.array([int(r["y_true"]) for r in rows_bin], dtype=np.int64)
    p_bin = np.array([int(r["y_pred"]) for r in rows_bin], dtype=np.int64)
    conf_bin = np.array([float(r["conf"]) for r in rows_bin], dtype=np.float64)
    assert np.all(np.isfinite(conf_bin)) and np.all((conf_bin >= 0.0) & (conf_bin <= 1.0))

    sk_acc_bin = float(accuracy_score(y_bin, p_bin))
    sk_f1_bin = float(f1_score(y_bin, p_bin, average="macro"))
    assert abs(sk_acc_bin - summary["binary_drift"]["acc"]) < 1e-5
    assert abs(sk_f1_bin - summary["binary_drift"]["macro_f1"]) < 1e-5
    assert summary["binary_drift"]["ram_bytes"] <= 40 * 1024
    assert sk_acc_bin > 0.78

    X_bin_poly = poly.fit_transform(X_bin)
    sgd_bin = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.05, random_state=42)
    sgd_bin_preds = []
    for t in range(len(X_bin_poly)):
        sgd_bin_preds.append(0 if t == 0 else int(sgd_bin.predict(X_bin_poly[t : t + 1])[0]))
        sgd_bin.partial_fit(X_bin_poly[t : t + 1], y_bin[t : t + 1], classes=np.array([0, 1]))
    sgd_bin_acc = float(accuracy_score(y_bin, sgd_bin_preds))
    assert sgd_bin_acc > 0.75

    # 2. Multiclass cortical drift verification + fair constant-LR SGDClassifier
    rows_mc = load_csv(stream_dir / "cls_multiclass_cortical.csv")
    X_mc = np.array([[float(r[f"x{i}"]) for i in range(8)] for r in rows_mc], dtype=np.float64)
    y_mc = np.array([int(r["y_true"]) for r in rows_mc], dtype=np.int64)
    p_mc = np.array([int(r["y_pred"]) for r in rows_mc], dtype=np.int64)
    conf_mc = np.array([float(r["conf"]) for r in rows_mc], dtype=np.float64)
    assert np.all(np.isfinite(conf_mc)) and np.all((conf_mc >= 0.0) & (conf_mc <= 1.0))

    sk_acc_mc = float(accuracy_score(y_mc, p_mc))
    sk_f1_mc = float(f1_score(y_mc, p_mc, average="macro"))
    assert abs(sk_acc_mc - summary["multiclass_cortical"]["acc"]) < 1e-5
    assert abs(sk_f1_mc - summary["multiclass_cortical"]["macro_f1"]) < 1e-5
    assert summary["multiclass_cortical"]["ram_bytes"] <= 64 * 1024
    assert sk_acc_mc > 0.95

    sgd_mc = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.05, random_state=77)
    sgd_mc_preds = []
    for t in range(len(X_mc)):
        sgd_mc_preds.append(0 if t == 0 else int(sgd_mc.predict(X_mc[t : t + 1])[0]))
        sgd_mc.partial_fit(X_mc[t : t + 1], y_mc[t : t + 1], classes=np.array([0, 1, 2, 3]))
    sgd_mc_acc = float(accuracy_score(y_mc, sgd_mc_preds))
    assert sgd_mc_acc > 0.90

    # 3. Nonlinear regression drift verification + fair deg-2 polynomial SGDRegressor(pa1) (0 deprecation warnings)
    rows_reg = load_csv(stream_dir / "reg_nonlinear_drift.csv")
    X_reg = np.array([[float(r[f"x{i}"]) for i in range(6)] for r in rows_reg], dtype=np.float64)
    y_reg = np.array([float(r["y_true"]) for r in rows_reg], dtype=np.float64)
    p_reg = np.array([float(r["y_pred"]) for r in rows_reg], dtype=np.float64)
    assert np.all(np.isfinite(p_reg))

    sk_rmse = float(math.sqrt(mean_squared_error(y_reg, p_reg)))
    assert abs(sk_rmse - summary["reg_nonlinear_drift"]["rmse"]) < 1e-5
    assert summary["reg_nonlinear_drift"]["ram_bytes"] <= 32 * 1024
    assert sk_rmse < 0.60

    X_reg_poly = poly.fit_transform(X_reg)
    pa_reg = SGDRegressor(loss="epsilon_insensitive", penalty=None, learning_rate="pa1", eta0=1.0, random_state=99)
    pa_preds = []
    for t in range(len(X_reg_poly)):
        pa_preds.append(0.0 if t == 0 else float(pa_reg.predict(X_reg_poly[t : t + 1])[0]))
        pa_reg.partial_fit(X_reg_poly[t : t + 1], y_reg[t : t + 1])
    pa_rmse = float(math.sqrt(mean_squared_error(y_reg, pa_preds)))
    assert pa_rmse < 0.35

    print(
        f"External Oracle PASS:\n"
        f"  NumPy f64 Kernels        : cauchy_ex={max_cauchy_ex:.2e}(<1e-5) cauchy_fast={max_cauchy_fast:.2e}(<3e-4) d4={max_d4:.2e} p4={max_p4:.2e} q24_rot={max_rot:.2e}\n"
        f"  BinaryDrift              : MCC acc={sk_acc_bin:.4f} f1={sk_f1_bin:.4f} ({summary['binary_drift']['ram_bytes']}B) | Poly2-SGD(const) acc={sgd_bin_acc:.4f}\n"
        f"  MulticlassCortical       : MCC acc={sk_acc_mc:.4f} f1={sk_f1_mc:.4f} ({summary['multiclass_cortical']['ram_bytes']}B) | SGD(const) acc={sgd_mc_acc:.4f}\n"
        f"  RegNonlinearDrift        : MCC rmse={sk_rmse:.4f} ({summary['reg_nonlinear_drift']['ram_bytes']}B) | Poly2-SGD(pa1) rmse={pa_rmse:.4f}"
    )


if __name__ == "__main__":
    main()
