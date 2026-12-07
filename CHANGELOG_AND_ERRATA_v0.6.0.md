# SIZF Littlecore (`MicroContinualCore v0.6.0`) — Complete Changelog, Audit Ledger & Errata

**Repository:** `micro_continual_core_v060` (and companion web showcase `sizf.dev`)  
**Authors:** Adrian Aleksandrovich İşmuhanov (`adrian@sizf.dev`, ORCID [`0009-0002-4761-1952`](https://orcid.org/0009-0002-4761-1952)) & Sofia Sidorenko (`devcore@sizf.dev`, ORCID [`0009-0006-5368-062X`](https://orcid.org/0009-0006-5368-062X))  
**Status:** Final pre-release audit ledger (**`0 CRITICAL / 0 HIGH / 0 MEDIUM`** across core, `bmd_lab`, Python oracles, and `sizf-site`).

This document provides a single, transparent record of **every methodological defect, mathematical bug, benchmark leak, runtime edge case, and UI/WASM issue** discovered across the entire evolution from `v0.3.0` through `v0.6.0`, along with the exact fix and post-fix verification for each item.

---

## Summary Timeline

| Era | Scope | Findings Found | Resolution Status | Primary Record |
| :-: | :--- | :---: | :---: | :--- |
| **Era 1** | `v0.3.0` Retraction → `v0.4.0–v0.5.1` | 6 major methodology flaws + transcendental/NaN gaps | **100% Retracted / Fixed** | [PAPER.md](PAPER.md), [README.md](README.md) |
| **Era 2** | `v0.6.0` Phases M1–M3 (`modular/*`, `fractional_od.rs`) | `7 CRITICAL / 7 HIGH / 10 MEDIUM` (`C1–C7`, `H1–H7`, `M1–M10`) | **0 CRITICAL / 0 HIGH / 0 MEDIUM** | [verification_report_v060_resolved.md](verification_report_v060_resolved.md) |
| **Era 3** | `v0.6.0` Phases M4–M5 & Stage 6 Gate | `0 CRITICAL / 6 HIGH / 10 MEDIUM` | **0 CRITICAL / 0 HIGH / 0 MEDIUM** | [verification_report_v060_full.md](verification_report_v060_full.md) |
| **Era 4** | `v0.6.0` Emergent 3-Agent `bmd_lab` & Oracle | `7 CRITICAL / 18 HIGH` → `0C / 4H` → `0C / 0H / 1M` → **Clean** | **0 CRITICAL / 0 HIGH / 0 MEDIUM** (`26/26` Oracle PASS) | This file, Section 4 |
| **Era 5** | `sizf.dev` WASM Demo, `motor-id.js`, `EN/RU/KZ` UI | Initial JS/WASM bugs → `0C / 0H / 1M` → **Clean** | **0 CRITICAL / 0 HIGH / 0 MEDIUM** (`0` browser errors) | This file, Section 5 |

---

## Section 1. Era 1 — `v0.3.0` Open Retraction → `v0.4.0–v0.5.1` Hardening

### 1.1 Disclosed & Retracted `v0.3.0` Flaws (Zenodo `10.5281/zenodo.24424983`)
1. **$A_5 \le \mathrm{SO}(3)$ Homomorphism Oracle & Voronoi Snapping:** An internal oracle + Voronoi snap artificially held sequence extrapolation at `100%` up to $L=500$. **Fix:** Removed completely; replaced with zero-oracle task-agnostic `enable_so3_proto_metric` (`rational_probs_p4_into`), verified by $S_5 \not\le \mathrm{SO}(3)^M$ falsification collapse (`27.5% → 8.0%`).
2. **Holdout Cloze Vocabulary Leak:** Holdout vocabulary leaked into `UnseenHoldout` Cloze logs. **Fix:** Strictly disjoint splits verified by negative/shuffle controls.
3. **Horizon-Dependent T-Maze Trace Buffers & Cue Gating:** Hardcoded cue gating & horizon-specific trace buffers inflated T-Maze accuracy. **Fix:** Removed hardcoded gating (`0 novelty_gate`); replaced with decoupled Master-Equation gain `g_in = 2/3` and Band RMSNorm.
4. **Asymmetric SEU & Baseline Handicaps:** Baselines lacked uniform IEEE-754 Bit-30 SRAM corruption and matched feature parity (`60D` Lorenz-63, `96D` CartPole). **Fix:** Uniform Knuth-hashed Bit-30 State+Weights SEU, raw vs `SpinorEncoder`-matched `1L/2L LRU` controls, and independent `PyTorch 2.14.0` + `river==0.27.0` controls.
5. **Legacy Future-Target Overlap in Chaos Forecasting:** Earlier `79–90%` `Lorenz-63` numbers reflected lookahead target overlap. **Fix:** Added strictly read-only `&self` $K$-step rollout (`predict_k_ahead_readonly`) with delayed causal labels ($s = t - K$) verified by `6000/6000` Causal Prefix Invariance. *(Honest 1-pass `Lorenz-63 K=8` accuracy sits at `56.1–59.4%` and earlier figures remain retracted.)*
6. **Conflicting `AGPL` File (`v0.3.0` tags):** Conflicted with `PolyForm-Noncommercial-1.0.0` + `MIT OR Apache-2.0`. **Fix:** Removed conflicting `licenses/LICENSE-AGPL-3.0-only.txt`.

### 1.2 `v0.4.0–v0.5.1` Infrastructure Hardening
- **Compile-Time AST Totality (`crates/axiom_zero`):** Added `[E001]–[E013]` checks banning `panic!`, `assert!`, `.unwrap()`, `Option::None`, raw `arr[i]`, raw `/` and `%`, transcendentals (`[E012]`), and `.sqrt()` (`[E013]`), guarded by **20 `compile_fail` doctests**.
- **Integer Zero-FPU Determinism (`Q8.24` / `Q39.24`):** Eliminated FPU/SIMD dependencies in `FixedCayleyCore` (`i32/i64/i128`, Newton `q8_24_inv_sqrt`), yielding bit-identical FNV-1a digests across default release and `--features strict_deterministic`.

---

## Section 2. Era 2 — `v0.6.0` Phases M1–M3 Modularization Audit (`C1–C7`, `H1–H7`, `M1–M10`)

Before Stage 6 acceptance, an architectural audit removed all legacy monoliths (`src/core.rs`, `src/unified.rs`, `src/rtrl.rs`, `src/adaptive_od.rs`, `src/legacy/*`) and resolved **7 CRITICAL**, **7 HIGH**, and **10 MEDIUM** findings (complete file:line evidence in [verification_report_v060_resolved.md](verification_report_v060_resolved.md)):

- **`C1` Factorized $S^3$ Quaternion Gate:** `quat_gate_alpha2` had a discontinuity at $\alpha_2 = 0$ and could bypass gauge saturation at small $\alpha_2$. Replaced with continuous pole-free `q_eff = q_tilt(α₂·sat(v_xy)) · q_z(w_z, z_z)` (`FRAC_TILT_MAX = 1.25`), proved in Lean 4 `step142`.
- **`C2` `M3-B` BIBO Unit-DC-Gain Recurrence:** Eliminated sawtooth hard-reset at `pt_h = 512.0` (`50.7%` RTRL gradient error) by switching to `h_{c,m}(t) = λ_m h_{c,m}(t-1) + (1 - λ_m) u_in` (`PT_ONE_MINUS_LAM`), synchronizing `pt_x_filt` and backward RTRL.
- **`C3` Lean 4 `step140` Tautology & Padé Alignment:** Replaced tautological `hbibo` witness with genuine BIBO contraction (`0 < τ < 1+τ`), convex readout bound, and aligned docs with Padé `[2/2]²` ($r=4, M=7$).
- **`C4` Lifelong Curriculum Test-Oracle & Confounder:** Separated `Oracle-Bank UB` into diagnostics-only (`+3.5–4.7 pp` bias removed from main retention), equalized `learn_norm = true` for `IndepBB`, and enabled live mid-episode active-bank Bit-30 SEU every 20 episodes in `S16`.
- **`C5` 100% Full-Arena SEU Scrubbing:** Extended `inject_bit30_seu` and `scrub_all_seu()` across **every** band/optimizer/RL trace/accumulators (`Band F`, `M3-A FP`, `M3-B PT`, `M2.1 TL`, `opt_bb`, `opt_head`, `FractionalOdCore`, `FixedCayleyCore`).
- **`C6` Holonomy Ring Buffer Continuity:** Replaced gapped step storage when `ep_len > 32` with a contiguous 32-step ring buffer (`ep_hist_pos`, `ep_hist_len`), preventing spurious group relations, and explicitly documented `enable_cycle_consistency` as within-episode holonomy subword-BPTT for faithful finite groups.
- **`C7` Honest LOO Verdict on `M3-A` / `M3-B`:** Re-ran 20 seeds on NASA `FD001`, 10 seeds on `FD004`, and added `M3-A Ctrl p=(1,1,1)` placebo; since thresholds `< 21.5 / < 24.5` were not met and `M3-A Ctrl` tied on `ARFI β=0.90`, **both `M3-A` and `M3-B` remain opt-in (`default: false` in `OneConfig`)**.
- **`H1–H7` & `M1–M10`:** Added hyperplane saddle escape (`H1`), lowered `Band F` `u_min = 0.0` (`H2`), aligned `ThoughtLoop` clamp to `4.5` (`H3`), restricted `IndepBB` cross-bank blending to `Skip + Band 0` (`H4`), closed Lean 4 gaps in `step139/140/142` (`H5`), bounded `plasticity_revival` + continuous LR (`H6`), removed 6 benchmark confounders (`H7`), removed hardcoded `16`/`64`-bank caps (`M1–M2`), eliminated hidden allocs in `predict_class_readonly` up to `16,384` floats (`M3`), zeroed all head weights on LRU eviction (`M4`), fixed `memory_footprint_bytes()` accounting (`M5`), synced `ret_ema >= 0.35` (`M6`), matched `Q1.14` frame logit scaling (`M7`), fixed `XRayTelemetry::effective_dim` (`M8`), removed `u64` generator aliasing & extended `FixedCayleyCore` scrub (`M9`), and synced all docs (`M10`).

---

## Section 3. Era 3 — `v0.6.0` Phases M4–M5 & Stage 6 Master Gate Audit (`0C / 6H / 10M` → Clean)

Four isolated `research` auditors + two independent re-auditors inspected `v0.6.0` Stage 6 (documented in [verification_report_v060_full.md](verification_report_v060_full.md)):
1. **Fixed-Point & Serde (`src/fixed_point.rs`, `src/serde_bin.rs`, `crates/mcc_ffi`):** Fixed `q24_rational_p4_into` intermediate floor via `i128` widening; aligned `FixedCayleyCore::step_supervised_class_q` (`num_actions.min(32)`); rejected sub-`1e-11`/non-normal `q_scale` on `MCB6 Q14` import and non-finite export; enforced zero-dim, config/meta finiteness, `probe_origin_slot`, and `last_action` bounds on `MCC6` deserialization; added pointer overlap checks (`raw_ranges_overlap`), `out_scratch` resizing, and `catch_unwind` across all C-ABI entrypoints.
2. **Kernels, SpatialD4 & Lean `step141` (`src/modular/heads.rs`, `src/math.rs`):** Bounded `delta` in `eval_continuous_cauchy_kernel_and_grads` to `1e15` and tightened `inv_sqrt_newton_guarded_f32` bracket to `[0.85, 1.18]`.
3. **Arena, Thalamus & Kerr Overlay (`src/modular/engine.rs`, `src/modular/kerr_overlay.rs`):** Cleared evicted banks inside `handle_bank_switch` & `KerrEpisodicOverlay` whenever `outcome.evicted_lru` triggers (even if `outcome.switched == false`), gated `set_active_domain` on `train && has_target`, and added `ep_slots_unused.capacity()` to `memory_footprint_bytes()`.
4. **Tests, M4 Benchmarks & External Oracle (`tests/`, `scripts/`):** Added `TEST_LOCK` + RAII `TrackGuard` to `zero_alloc_unified.rs`; added `1,000,000`-step release fuzz + `10,000` corrupt `MCC6`/`MCB6` buffer fuzz + step-by-step prefix causality in `independent_verification_v060.rs`; randomized `end_episode_score` in `RewardShuffle` (`bench_step10_continuous_rl.rs`) and matched SEU/Holdout in `bench_m4_kerr_pomdp.rs`; added direct `numpy float64` verification of Cauchy, `SpatialD4`, `p=4`, and `Q24` kernels (`< 1e-5`) plus `scikit-learn` parity.

---

## Section 4. Era 4 — Emergent 3-Agent `"Blind, Mute, and Deaf"` Lab (`crates/bmd_lab` & Oracle)

Three independent adversarial audit passes caught **7 CRITICAL / 18 HIGH**, then **4 HIGH**, then **1 MEDIUM**, reducing all findings to **0 CRITICAL / 0 HIGH / 0 MEDIUM**:

1. **Removed Channel B Codebook Bypass (`agents.rs`):** Initial prototypes still contained `CHAN_B_PERMS` lookup and `babble_w` inside `BlindExecutor`. **Fix:** Completely removed codebook lookup from `BlindExecutor`; decoding now runs purely through non-Abelian `FractionalOdCore::step_forward_and_rtrl` (`init_u = 1.0`, parity axis `u[6]` exposed), preserving non-commutativity solely via learned motor dynamics (`Clean Chan B 72.83%` vs `Shuf Chan B 18.67%`).
2. **Closed `Reward-Shuffle` PreMotor Leak (`77.33% → 21.00%` in `lib.rs`):** Under `hit_chosen_or_expected || touched_idx == Some(chosen_idx)`, ventral associative learning still updated whenever the Navigator stumbled onto the expected object, leaking reward signal into `Reward-Shuffle`. **Fix:** Restricted ventral learning strictly on-policy (`touched_idx == Some(chosen_idx)`), paired with an exact 1-bit config diff (identical RNG seeds + `ShuffleBuffers`), collapsing `Shuf Exam T2 Ventral (PreMtr)` to **`21.00%`** (chance floor `20%`) while Main achieves **`96.83%`**.
3. **Eliminated Ventral Token Hash Collisions (`agents.rs`):** `2-of-128` token hashing caused unseen function words to collide with learned attributes (`fn_words max = 0.795`). **Fix:** Switched to `8-of-256` orthogonal antipodal quadrant hashing, gentle `!is_attr` decay toward zero on `Good`, and emergent norm gate `thresh = (0.26 * max_norm).max(0.28)` with strict cosine `is_seq_misroute` syntax check.
4. **Trained Previously Frozen `feat[23..30]` (`avoid` & `CayleyBeliefState`) Honestly in Stage 1 (`lib.rs`):** Previously `dorsal_eng` trained only on 1-subgoal Stage 1 episodes (`chosen_avoid = None`, `observe_touch` never called) and froze in Stage 2, leaving `feat[23..30]` as untrained noise. **Fix:** Interleaved `stage1_episodes = 3_600` across `Tier 0 / Tier 2 / Tier 3(avoid) / Tier 4(2-subgoal + observe_touch)` with per-subgoal RL eligibility trace reset while preserving `navigator.belief` across subgoals (`OOD-Attr` rose `64.67% → 70.17%`, `RU/EN/KZ` spread narrowed `4.66 → 1.17 pp`).
5. **Isolated Destructive `LiveBit30Seu` from Post-SEU Diagnostics (`lib.rs`):** Running `LiveBit30Seu` directly on the trained `crew` before reporting corrupted `exec_seq_d_eff` (`3.049` vs `4.000`). **Fix:** Recorded `exec_seq_d_eff` / `exec_seq_r_pr` before SEU, cloned the exact F32 crew via `MCC6` + `.clone()` of `FractionalOdCore`/`CayleyBeliefState`, and ran `CleanGuarded` + `LiveBit30Seu` on the clone (`Clean 76.83% → Live SEU 61.83%`, `60,111` scrubbed, `0` clean FP, `any_nan = false`).
6. **Atomic `BmdCrew::import_capsules_q14` & Non-Vacuous Rollback Test (`agents.rs`, `invariants.rs`):** Non-atomic sequential field writes could leave earlier agents mutated if the 11th capsule (`nav_belief_q14`) failed checksum validation. **Fix:** Stage all 11 loads into a temporary `BmdCrew` (`*self = staged` only after all 11 succeed) + verified in `invariants.rs` with explicit pre-import `assert_ne!` across all 7 submodules.
7. **Complete 11-File Capsule Export & `FODQ` v2 Header (`agents.rs`, `bench_blind_mute_deaf.rs`):** `--export-capsules` previously omitted the 4 `*.mcc6` backbone checkpoints. **Fix:** Added `CrewCapsules::write_to_dir` / `read_from_dir` covering all 11 blobs (`4 MCC6 + 4 MCB6 Q14 + 2 FODQ + 1 CBLQ`), bumped `FODQ` to `v2` storing/checking `cfg.max_dim`, removed `.clamp(0.0, 1.0)` on `gate_u` (`clamp(-4.0, 4.0)`), and tested corrupted `MCC6` + tampered `max_dim` rejection in `invariants.rs`.
8. **Physics, Grammar, SEU Coverage, Architecture Portability & Python Oracle (`world.rs`, `grammar.rs`, `agents.rs`, `verify_bmd_oracle.py`):** Fixed `wrap_angle_pi` (`rem_euclid`), sanitized `WorldObject::new`, preserved `Solid` bounce after touch, prioritized `avoid_idx` first on simultaneous contact, guarded empty `target_seq`, synchronized KZ `"ал"` across `L=1..4`, uniformly sampled all 17 `OOD-Attr` holdouts, fixed `belief.state[0]` & `rotor_gauge[0]` Bit-30 `[1e-6, 2.0)` flip guard, scrubbed `BlindReader` on empty strings, switched `encode_word_chars` modulo from `(h as usize) % 48` to cross-arch `(h % 48) as usize`, logged matched-RNG `transplant_clean_acc`, fixed console `Clean SEU FP` summation across main+shuffle, and expanded [verify_bmd_oracle.py](file:///d:/Задачи/micro_continual_core_v060/scripts/verify_bmd_oracle.py) to **26 gates (26/26 PASS)**.

---

## Section 5. Era 5 — `sizf.dev` WASM Demo, Motor-ID & Localization Fixes

1. **`web_demo/src/lib.rs` Parity & Recovery:** Pinned compile/unit-tested `GOLDEN_Q824_DIGEST = 0xBF42_B7DA_9203_1CE3`; initialized `chan_b` non-zero on `new_episode`; fixed `reader_dirty` being cleared unconditionally when `seu_guard == false` (guarded clearing in **both** `step_macro` and `new_episode`, verified by `test_reader_dirty_preserved_across_new_episode_until_guarded`); added post-physics `world.body` finiteness check.
2. **`motor-id.js` Fixes Caught During Live Browser Testing:** Fixed `Uncaught ReferenceError: currentLang is not defined` inside `updateDrawerInfo()` (`import { getLang, t }` → `getLang()`); memoized `#mdProfilesList` DOM rebuilds via `lastProfListSig` so buttons are not recreated every 180 ms; gated `samples_seen` / `last_seen` updates inside `zActive <= 2.4`.
3. **UI / Localization / Meta Cleanup (`demo.js`, `index.html`, `i18n.js`, `pkg/`):** Replaced invalid `var(--sans)` in canvas `ctx.font` with explicit system font stack; fixed premature status coloring during `+Train (600)`; localized RAM unit (`t("m_kb")`) across all 5 tabs; synchronized all BMD metrics across `index.html` and all **238** matching keys across `EN / RU / KZ` in `i18n.js`; changed `og:image` from missing `og-logo.png` to `https://sizf.dev/logo.svg`; deleted auto-generated `pkg/.gitignore` after every `wasm-pack build`.

---

## Section 6. Honest Known Limitations (Retained Intentionally Without Masking)

1. **`bmd_lab` Seed Variance (`9/10 >= 50%`):** After exposing Stage 1 to multi-subgoal `Tier 4` and `-2.0` `avoid` penalties (`Tier 3`), seed `20261473` remained at `18.33%` Stage 1 / `26.67%` Tier 2 while raising `OOD-Attr` to `70.17%` (`9/10`, med `72.50%`) and tightening `RU/EN/KZ` parity to `1.17 pp` spread (`74.83 / 73.83 / 75.00%`). All 10 seeds are reported transparently with Mean±Std and Median [IQR].
2. **Causal 1D `Lorenz-63 K=8`:** Without future-target overlap, single-pass causal sign prediction sits near `56.1–59.4%` (`KappaT < 0`, sign persistence `73.92%`).
3. **Single `OneConfig` vs Specialized Models on `NASA C-MAPSS`:** `OneConfig` prioritizes multi-domain portability within `≤ 40 KB` (`24.99 / 28.75` RMSE) over specialized `PURE 2L` (`19.51 / 23.33`) and offline full-trajectory `PyTorch GRU-60` (`15.57–18.98`).
4. **`M3-A` & `M3-B` Strictly Opt-In:** Both remain `default: false` per anti-placebo LOO rules.
5. **Toolchain Stability Note:** `cargo miri` is unavailable on the Windows MSVC stable toolchain (`1.98.1`), mitigated by `0` `unsafe` blocks in the `#![no_std]`/`strict_deterministic` core and explicit FFI aliasing/bounds/unwind hardening in `crates/mcc_ffi`.
