#!/usr/bin/env python3
"""Independent Python Oracle for Blind, Mute, and Deaf (`target/bmd_v060_results.csv`)."""

import csv
import math
import statistics
import sys
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent.parent / "target" / "bmd_v060_results.csv"


def summarize(vals):
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    s = sorted(vals)
    med = statistics.median(s)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    return m, sd, med, max(0.0, q3 - q1)


def main():
    if not CSV_PATH.exists():
        print(f"[FAIL] Missing CSV at {CSV_PATH}")
        sys.exit(1)

    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    main_rows = [r for r in rows if r["reward_shuffle"] == "false"]
    shuf_rows = [r for r in rows if r["reward_shuffle"] == "true"]
    if len(main_rows) + len(shuf_rows) != len(rows):
        print("[FAIL] Unexpected reward_shuffle value in CSV rows!")
        sys.exit(1)
    if len(main_rows) < 10 or len(shuf_rows) != len(main_rows):
        print(f"[FAIL] Require >= 10 matched main & shuffle seeds (got main={len(main_rows)}, shuf={len(shuf_rows)})")
        sys.exit(1)
    if {r["seed"] for r in main_rows} != {r["seed"] for r in shuf_rows}:
        print("[FAIL] Main and Reward-Shuffle seed sets do not match!")
        sys.exit(1)

    for row in rows:
        for k, v in row.items():
            if k in ("seed", "reward_shuffle", "any_nan"):
                continue
            fv = float(v)
            if not math.isfinite(fv):
                print(f"[FAIL] Non-finite CSV cell {k}={v} on seed={row['seed']}")
                sys.exit(1)

    n = len(main_rows)
    any_nan = any(r["any_nan"] != "false" for r in rows)
    total_seu = sum(int(r["seu_faults_scrubbed"]) for r in main_rows)
    clean_fp = sum(int(r["clean_seu_false_positives"]) for r in rows)
    all_agents_seu_positive = all(
        int(r["seu_reader_scrubbed"]) > 0
        and int(r["seu_nav_scrubbed"]) > 0
        and int(r["seu_exec_scrubbed"]) > 0
        for r in main_rows
    )
    max_ram_kb = max(float(r["ram_total_kb"]) for r in main_rows)
    max_q14_kb = max(float(r["q14_capsule_kb"]) for r in main_rows)
    mean_nonpal = statistics.mean(float(r["stage1_nonpal_pct"]) for r in main_rows)
    mean_uniq_a = statistics.mean(float(r["reader_unique_chan_a_bytes"]) for r in main_rows)

    print(f"=== Independent Python Oracle Check (n={n} main + {len(shuf_rows)} shuffle) ===")
    print(f"Safety: any_nan={any_nan}, clean_seu_fp={clean_fp}, Bit-30 SEUs scrubbed={total_seu}")
    print(f"Footprint/Protocol: max_ram={max_ram_kb:.2f} KB, max_q14={max_q14_kb:.2f} KB, non_pal={mean_nonpal:.1f}%, uniq_chan_a={mean_uniq_a:.1f}/36")

    cols = [
        ("Stage 1 Reach", "stage1_reach_acc"),
        ("Stage 1 Shuf B", "stage1_shuffled_chan_b"),
        ("Exam Tier 0", "exam_t0"),
        ("Exam Tier 1", "exam_t1"),
        ("Exam Tier 2", "exam_t2"),
        ("T2 Ventral PreMtr", "exam_t2_ventral_acc"),
        ("Exam Tier 3", "exam_t3"),
        ("Exam Tier 4", "exam_t4"),
        ("Exam Tier 5", "exam_t5"),
        ("Exam RU", "exam_ru"),
        ("Exam EN", "exam_en"),
        ("Exam KZ", "exam_kz"),
        ("OOD-Attr", "exam_ood_attr"),
        ("OOD-Len3", "exam_ood_len3"),
        ("OOD-Len4", "exam_ood_len4"),
        ("Clean Map", "exam_map_clean"),
        ("Swapped Map", "exam_swapped_map"),
        ("Clean Chan A", "exam_chan_a_clean"),
        ("Shuf Chan A", "exam_shuffled_chan_a"),
        ("Clean Chan B", "exam_chan_b_clean"),
        ("Shuf Chan B", "exam_shuffled_chan_b"),
        ("Clean Pre-SEU", "exam_seu_clean"),
        ("Live Bit30 SEU", "exam_seu_active"),
        ("Q14 Retention", "q14_roundtrip_retention"),
        ("CrossLang Overlap", "cross_lang_chan_a_overlap"),
        ("Transplant Clean", "transplant_clean_acc"),
        ("Transplant Reader", "transplant_reader_acc"),
        ("Transplant Exec", "transplant_exec_acc"),
    ]
    means = {}
    for label, key in cols:
        m, sd, med, iqr = summarize([float(r[key]) for r in main_rows])
        means[key] = m
        print(f"  {label:18s}: {m*100:6.2f}% +- {sd*100:5.2f}% | med {med*100:6.2f}% [IQR {iqr*100:5.2f}%]")

    shuf_s1 = statistics.mean(float(r["stage1_reach_acc"]) for r in shuf_rows)
    shuf_t0 = statistics.mean(float(r["exam_t0"]) for r in shuf_rows)
    shuf_t2 = statistics.mean(float(r["exam_t2"]) for r in shuf_rows)
    shuf_t2v = statistics.mean(float(r["exam_t2_ventral_acc"]) for r in shuf_rows)
    shuf_t4 = statistics.mean(float(r["exam_t4"]) for r in shuf_rows)
    print(
        f"  Reward-Shuffle    : S1={shuf_s1*100:5.2f}%, T0={shuf_t0*100:5.2f}%, "
        f"T2={shuf_t2*100:5.2f}% (PreMtr={shuf_t2v*100:5.2f}%), T4={shuf_t4*100:5.2f}%"
    )

    lang_accs = [means["exam_ru"], means["exam_en"], means["exam_kz"]]
    checks = [
        ("Zero NaN across all seeds & controls", not any_nan),
        ("Zero Clean-Run SEU False Positives", clean_fp == 0),
        ("All 3 Agents Scrubbed Bit-30 SEUs on Every Seed", total_seu > 0 and all_agents_seu_positive),
        ("Active SEU T2 >= 45% & Drop <= 20 pp", means["exam_seu_active"] >= 0.45 and (means["exam_seu_clean"] - means["exam_seu_active"]) <= 0.20),
        ("Stage 1 Reach - Shuf Stage 1 >= +25 pp", (means["stage1_reach_acc"] - shuf_s1) >= 0.25),
        ("Stage 1 Clean - Stage 1 Shuffled Chan B >= +20 pp", (means["stage1_reach_acc"] - means["stage1_shuffled_chan_b"]) >= 0.20),
        ("Exam Tier 0 - Shuf Tier 0 >= +20 pp", (means["exam_t0"] - shuf_t0) >= 0.20),
        ("Exam Tier 2 - Shuf Tier 2 >= +25 pp", (means["exam_t2"] - shuf_t2) >= 0.25),
        ("Exam T2 Ventral (PreMtr) - Shuf T2 Ventral >= +35 pp", (means["exam_t2_ventral_acc"] - shuf_t2v) >= 0.35),
        ("Exam Tier 4 (Order L=2) - Shuf Tier 4 >= +15 pp", (means["exam_t4"] - shuf_t4) >= 0.15),
        ("Clean Chan A (T4) - Shuf Chan A (T4) >= +10 pp", (means["exam_chan_a_clean"] - means["exam_shuffled_chan_a"]) >= 0.10),
        ("Clean Chan B (T2) - Shuf Chan B (T2) >= +15 pp", (means["exam_chan_b_clean"] - means["exam_shuffled_chan_b"]) >= 0.15),
        ("Clean Map >= 50% & |Clean Map - Swapped Map| <= 10 pp", means["exam_map_clean"] >= 0.50 and abs(means["exam_map_clean"] - means["exam_swapped_map"]) <= 0.10),
        ("OOD-Attr (All 17 Holdouts) >= 50%", means["exam_ood_attr"] >= 0.50),
        ("Multilingual Parity (min >= 45% & max-min <= 15 pp)", min(lang_accs) >= 0.45 and (max(lang_accs) - min(lang_accs)) <= 0.15),
        ("Zero Dictionary Cheat (Cross-Lang Overlap <= 5%)", means["cross_lang_chan_a_overlap"] <= 0.05),
        ("MCB6+FODQ Q14 Retention in [0.90, 1.05]", 0.90 <= means["q14_roundtrip_retention"] <= 1.05),
        ("Emergent Dialect: Transplant Clean - Transplant Reader >= +30 pp", (means["transplant_clean_acc"] - means["transplant_reader_acc"]) >= 0.30),
        ("Emergent Dialect: Transplant Clean - Transplant Exec >= +25 pp", (means["transplant_clean_acc"] - means["transplant_exec_acc"]) >= 0.25),
        ("Exam Tier 1 (2-Axis Hard) >= 55%", means["exam_t1"] >= 0.55),
        ("Exam Tier 3 (Avoid+Take) >= 35%", means["exam_t3"] >= 0.35),
        ("Exam Tier 5 (Mixed Multi) >= 15%", means["exam_t5"] >= 0.15),
        ("OOD-Len L=3 >= 10%", means["exam_ood_len3"] >= 0.10),
        ("Reward-Shuffle Chance Ceilings (S1<=35, T0<=45, T2<=35, PreMtr<=35, T4<=15)", shuf_s1 <= 0.35 and shuf_t0 <= 0.45 and shuf_t2 <= 0.35 and shuf_t2v <= 0.35 and shuf_t4 <= 0.15),
        ("Footprint Bounds (Crew RAM <= 600 KB & Q14 Weights <= 32 KB)", max_ram_kb <= 600.0 and max_q14_kb <= 32.0),
        ("Protocol Non-Degeneracy (Non-Palindromic >= 95% & Chan A Vocab >= 33/36)", mean_nonpal >= 95.0 and mean_uniq_a >= 33.0),
    ]
    all_ok = True
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_ok &= ok

    if not all_ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
