#!/usr/bin/env python3
"""Independent Stage 6 External Oracle Verification (numpy + scikit-learn)."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import PassiveAggressiveRegressor, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error


def load_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows


def main():
    root = Path(__file__).resolve().parent.parent
    stream_dir = root / "target" / "oracle_streams"
    summary_path = stream_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}; run `cargo run --release --bin export_oracle_streams` first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. Binary drift verification + equal-pass SGDClassifier comparison
    rows_bin = load_csv(stream_dir / "cls_binary_drift.csv")
    X_bin = np.array([[float(r[f"x{i}"]) for i in range(8)] for r in rows_bin], dtype=np.float64)
    y_bin = np.array([int(r["y_true"]) for r in rows_bin], dtype=np.int64)
    p_bin = np.array([int(r["y_pred"]) for r in rows_bin], dtype=np.int64)

    sk_acc_bin = float(accuracy_score(y_bin, p_bin))
    sk_f1_bin = float(f1_score(y_bin, p_bin, average="macro"))
    assert abs(sk_acc_bin - summary["binary_drift"]["acc"]) < 1e-5, (
        f"Binary acc mismatch: {sk_acc_bin} vs {summary['binary_drift']['acc']}"
    )
    assert abs(sk_f1_bin - summary["binary_drift"]["macro_f1"]) < 1e-5, (
        f"Binary macro_f1 mismatch: {sk_f1_bin} vs {summary['binary_drift']['macro_f1']}"
    )
    assert summary["binary_drift"]["ram_bytes"] <= 40 * 1024

    sgd_bin = SGDClassifier(loss="log_loss", random_state=42)
    sgd_bin_preds = []
    for t in range(len(X_bin)):
        if t == 0:
            sgd_bin_preds.append(0)
        else:
            sgd_bin_preds.append(int(sgd_bin.predict(X_bin[t : t + 1])[0]))
        sgd_bin.partial_fit(X_bin[t : t + 1], y_bin[t : t + 1], classes=np.array([0, 1]))
    sgd_bin_acc = float(accuracy_score(y_bin, sgd_bin_preds))

    # 2. Multiclass cortical drift verification + equal-pass SGDClassifier comparison
    rows_mc = load_csv(stream_dir / "cls_multiclass_cortical.csv")
    X_mc = np.array([[float(r[f"x{i}"]) for i in range(8)] for r in rows_mc], dtype=np.float64)
    y_mc = np.array([int(r["y_true"]) for r in rows_mc], dtype=np.int64)
    p_mc = np.array([int(r["y_pred"]) for r in rows_mc], dtype=np.int64)

    sk_acc_mc = float(accuracy_score(y_mc, p_mc))
    sk_f1_mc = float(f1_score(y_mc, p_mc, average="macro"))
    assert abs(sk_acc_mc - summary["multiclass_cortical"]["acc"]) < 1e-5
    assert abs(sk_f1_mc - summary["multiclass_cortical"]["macro_f1"]) < 1e-5

    sgd_mc = SGDClassifier(loss="log_loss", random_state=77)
    sgd_mc_preds = []
    for t in range(len(X_mc)):
        if t == 0:
            sgd_mc_preds.append(0)
        else:
            sgd_mc_preds.append(int(sgd_mc.predict(X_mc[t : t + 1])[0]))
        sgd_mc.partial_fit(X_mc[t : t + 1], y_mc[t : t + 1], classes=np.array([0, 1, 2, 3]))
    sgd_mc_acc = float(accuracy_score(y_mc, sgd_mc_preds))

    # 3. Nonlinear regression drift verification + equal-pass PassiveAggressiveRegressor comparison
    rows_reg = load_csv(stream_dir / "reg_nonlinear_drift.csv")
    X_reg = np.array([[float(r[f"x{i}"]) for i in range(6)] for r in rows_reg], dtype=np.float64)
    y_reg = np.array([float(r["y_true"]) for r in rows_reg], dtype=np.float64)
    p_reg = np.array([float(r["y_pred"]) for r in rows_reg], dtype=np.float64)

    sk_rmse = float(math.sqrt(mean_squared_error(y_reg, p_reg)))
    assert abs(sk_rmse - summary["reg_nonlinear_drift"]["rmse"]) < 1e-5, (
        f"RMSE mismatch: {sk_rmse} vs {summary['reg_nonlinear_drift']['rmse']}"
    )

    pa_reg = PassiveAggressiveRegressor(C=0.25, random_state=99)
    pa_preds = []
    for t in range(len(X_reg)):
        if t == 0:
            pa_preds.append(0.0)
        else:
            pa_preds.append(float(pa_reg.predict(X_reg[t : t + 1])[0]))
        pa_reg.partial_fit(X_reg[t : t + 1], y_reg[t : t + 1])
    pa_rmse = float(math.sqrt(mean_squared_error(y_reg, pa_preds)))

    print(
        f"External Oracle PASS (<1e-5 Rust vs sklearn):\n"
        f"  BinaryDrift      : MCC acc={sk_acc_bin:.4f} f1={sk_f1_bin:.4f} (RAM={summary['binary_drift']['ram_bytes']}B) | SGD(1-pass) acc={sgd_bin_acc:.4f}\n"
        f"  MulticlassCortical: MCC acc={sk_acc_mc:.4f} f1={sk_f1_mc:.4f} (RAM={summary['multiclass_cortical']['ram_bytes']}B) | SGD(1-pass) acc={sgd_mc_acc:.4f}\n"
        f"  RegNonlinearDrift: MCC rmse={sk_rmse:.4f} (RAM={summary['reg_nonlinear_drift']['ram_bytes']}B) | PA(1-pass) rmse={pa_rmse:.4f}"
    )


if __name__ == "__main__":
    main()
