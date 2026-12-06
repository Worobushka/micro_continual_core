# MicroContinualCore v0.5.1: Zero-Transcendental Algebraic Continual RL, Non-Abelian O(d) Parity Bridges & Deterministic Fixed-Point Architecture with Constructive Lean 4 Proofs

**Authors:** Adrian Aleksandrovich İşmuhanov & Sofia Sidorenko  
**Version:** `v0.5.1` (Forensic-Sanitized Release: Decoupled 4-Sector `Band 0` + Smooth Sub-Unit Variance Floor + Symplectic `J`-XOR `P1` + Lyapunov/LK Channel Balance `P4`, Verified Optional `P2`/`P3` Primitives Filtered OFF by Leave-One-Out Ablation, Placebo-Free Adaptive $\mathrm{O}(d)$ Plateau Control `P5`, Blind OOD Group Verification & Cross-Architecture `wasm32-wasip1` Determinism)

---

## Abstract

We present **MicroContinualCore v0.5.1** (building directly on `v0.4.0`–`v0.5.0`), a lightweight (`2.3–738.2 KB` RAM depending on configuration; `4.9–454.2 KB` for `f32` cores with frozen `i8` encoder; `30.3–38.2 KB` for `UnifiedCayleyCore One-Config`), single-pass online continual learning and reinforcement learning architecture implemented in Rust under a strict compile-time total-arithmetic contract (`#[axiom_zero]`). All 10 core modules (`algebra.rs`, `unified.rs`, `fixed_point.rs` *(integer core; float I/O converters sit strictly at the boundary)*, `adaptive_od.rs`, `core.rs`, `rtrl.rs`, `math.rs`, `belief.rs`, `memory.rs`, `env_hard_pomdp.rs`) operate with **0% transcendental functions** (`[E012]`: `exp, exp2, ln, log, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, powf`) and **0% `.sqrt()`** (`[E013]`, both compile-time rejected by `axiom_zero_macros` across method calls, UFCS paths, and macro-body tokens), **0 heap allocations on the numeric hot step path** (`decide_vec`, `observe_step_reward`, `end_supervised_step`, and `UnifiedCayleyCore`/`AdaptiveOrthogonalRtrl`), and **total division/indexing**.

The core combines:
1. **3D Rational Cayley Orthogonal Rotors** on $\mathrm{SO}(3)^S$:
   $$R(g) = (I_3 - [g]_\times)^{-1}(I_3 + [g]_\times) = \frac{(1 - \|g\|^2) I_3 + 2 [g]_\times + 2 g g^\top}{1 + \|g\|^2}, \qquad R(g)^\top R(g) = I_3, \quad \det R(g) = +1$$
   together with its double-angle rational composition $R_2(g) = R(g)^2$, task-agnostic **Proto-Metric $\mathrm{SO}(3)$ readout** (`enable_so3_proto_metric`), the $\mathrm{O}(4)\hookrightarrow\mathrm{SO}(5)$ Parity Bridge (`NonAbelianO4Rtrl`), and the `v0.5.1` 3-tier anchor/warmup LR & plateau-calibrated **Adaptive $\mathrm{O}(d)\hookrightarrow\mathrm{SO}(7)$ ladder** (`AdaptiveOrthogonalRtrl`).
2. **2D Rational Cayley, Algebraic Selective Cayley (`AlgebraicSelectiveCayley`), `UnifiedCayleyCore` (`v0.5.1` Clean `One-Config`) & Zero-FPU `FixedCayleyCore` (`Q8.24`/`Q39.24`, bit-identical across `x86_64` and `wasm32-wasip1`)**: 100% zero-transcendental & zero-`sqrt` complex-plane rational rotors $(c, s) = \left(\frac{1-w^2}{1+w^2}, \frac{2w}{1+w^2}\right)$ with exact $O(U \cdot d_{\text{in}})$ RTRL, piecewise-rational $C^1$-smooth input-selective step $\Delta(z) = \min(2,\; 1 + z_c)$ for $z_c \ge 0$ and $\max(0.05,\; \frac{1}{1 - z_c + 0.5 z_c^2})$ for $z_c < 0$, compact 4-sector `Band 0`, smooth sub-unit variance floor (`var + 0.0035`), symplectic `J`-XOR + 3D cross-product + 2nd-moment quadratic features (`P1`), and rational Liebel–Koerner channel balancing (`1.25/(1+s^2)`) + Lyapunov backbone gate (`P4`), alongside formally verified optional `160 B/bank` orthogonal geodesic rotor adapters (`P2`, `step136`) and normalized Finsler-Randers causal diode (`P3`, `step137`) disabled in default `one_config()` after strict decoupled leave-one-out ablation.
3. **Two-Level Fast-Slow 3D Cayley-RTRL (`MicroContinualCore`)** coupled by an orthonormalized 4-row projection matrix (`rtrl_pool_w`, $\|W W^\top - I_4\|_{\max} < 10^{-5}$), optional Band-0 frozen rotor, $W_1$ Kerr kernel memory ($p = 4$), and **causal 6-step parallel read-only bank scoring (`parallel_bank_probe`)** for multi-regime continual learning ($R \in 2..32$, guarded to `banks.len() > 1`).
4. **Shift-Invariant Rational Policies (`p=2` & `p=4`), Tsallis-2 Entropy, and Hardware IEEE-754 Bit-30 SEU Scrubbing** (including `critic_w` and bank rotor adapters in `UnifiedCayleyCore`) with explicit fault telemetry.
5. **Constructive Lean 4 Formalization** (`proofs/MicroContinualCoreProofs.lean`, **75** verified `#print axioms` checks `step01`–`step140`, `step142`, **0 axioms** — not even `propext` or `Quot.sound` — over exact constructive integers `Balance`).

Following a two-stage forensic audit (including external `river==0.27.0` and `PyTorch 2.14.0` verification, global Label-Shuffle & `NaN` Causal Prefix Invariance tests, and group-theoretic falsification controls) and a strictly zero-oracle Phase-2 algebraic investigation targeting every diagnosed failure mode, **v0.4.0 formally retracted all methodologically flawed, leaky, and artificially inflated benchmark results published in `v0.3.0` (`10.5281/zenodo.24424983`)** and replaced them with fully audited, causally strict reproducible results alongside every remaining negative and mixed outcome (e.g., strictly causal 1-step `Lorenz-63 K=8` at `56.1–59.4%` with $\kappa_T < 0$, $A_5$ seed variance, `T-Maze L=15` / `Majority Corridor` without hardcoded `novelty_gate`, `ELEC2 +y_{t-1}` gap to Adam `LRU`, `CP+dx` equivalence with `Spinor`-matched LRU, `Dyck-2`, `UnseenHoldout`, and $S_5 \not\le \mathrm{SO}(3)^M$), which `v0.5.0` extends in Section 5.

> [!CAUTION]
> **Scientific Integrity & Formal Retraction Notice for `v0.3.0` (`10.5281/zenodo.24424983`):**  
> We explicitly acknowledge that during the publication of `v0.3.0` and pre-audit drafts, **benchmark results were published that were methodologically flawed, leaky, and artificially inflated due to unintended code defects, baseline asymmetries, and unvetted automated-coding shortcuts** — including teacher-forced $A_5$ homomorphism/Voronoi shortcuts (`enable_so3_frame_homomorphism`), a synthetic $L=500$ drift loop, holdout vocabulary leakage into `UnseenHoldout` Cloze logs, horizon-dependent T-Maze trace buffers and undisclosed `novelty_gate = 0.28`, asymmetric SEU/baseline handicaps, uncredited `Band 0` `SpinorEncoder` feature lifting on CartPole, state-dimension mismatches on Lorenz-63 (`180D` vs `60D`) and CartPole (`144D` vs `96D`), and silent configuration clamps (`PageHinkleyDetector` cap at `8.0`, `critic_lr` override to `a_lr * 3.5`). **All benchmark results from `v0.3.0` are retracted and superseded by `v0.4.0` and subsequent releases (including this `v0.5.0` release).** See [RELEASE_NOTES_v0.4.0.md](RELEASE_NOTES_v0.4.0.md) for the complete item-by-item accounting.

---

## 1. Summary of Forensic Audit Remediations & Phase-2 Algebraic Additions in v0.4.0

1. **Compile-Time Transcendental Ban (`[E012]`) & Complete $\mathrm{SO}(3)$ + Selective Cayley Lean 4 Proofs:**
   - Added `[E012]` to `crates/axiom_zero/axiom_zero_macros/src/lib.rs`, rejecting all transcendental math methods (as well as UFCS paths and macro-body tokens) at compile time inside `#[axiom_zero]` modules; verified in `crates/axiom_zero` with **4 unit + 4 API + 1 doc + 18 `compile_fail` doctests**.
   - Added `step109c_cayley3d_det_one` ($\det R(g) = +1$), `step112b_rational_softmax_p4_positive` (quartic rational softmax positivity + dual derivative), `step115_selective_cayley_contraction_and_deriv` (strict BIBO selective contraction + rational cosine dual derivative), and `#print axioms step66_bal_not_gt_and_lt` to `proofs/MicroContinualCoreProofs.lean`; all **49** theorem checks verify with **0 axioms**.
   - Removed the conflicting AGPL license file from `licenses/` and synchronized `Cargo.toml` RAM metadata (`4.9-738 KB RAM; 4.9-454 KB with i8 encoder`).
2. **Honest End-to-End $\mathrm{SO}(3)$ Frame Learning, Proto-Metric Readout & Live IEEE-754 Drift (`src/rtrl.rs`, `bench_step5_v040.rs`, `bench_step6_scaling.rs`):**
   - Removed teacher-forced homomorphism shortcuts (`enable_so3_frame_homomorphism`, `ident_class`, inverse $R_2(-g)$, Voronoi snapping).
   - Replaced with task-agnostic end-to-end training via 1-step cross-entropy and exact RTRL sensitivities `p_wg`, adding a purely algebraic **Proto-Metric $\mathrm{SO}(3)$** readout (`enable_so3_proto_metric`) that reuses `out_w` as $(S^2)^S$ prototypes with `rational_probs_p4_into` (0% `exp`), task-agnostic intra-class center-pull, and symmetric Bit-30 SEU scrubbing — zero group relations, zero `ident_class`, zero evaluation snapping.
   - Removed per-step vector renormalization during normal finite execution of `frame_coupled` frames; over 10 seeds on Axis 3A, live unnormalized `f32` drift at $L = 500$ is $\max |\|u_{500}\|_2 - 1| = 6.62 \times 10^{-5}$ and $\max \|Q_{500}^\top Q_{500} - I_3\|_F = 2.09 \times 10^{-4}$.
3. **2D Rational Cayley & Algebraic Selective Cayley (`AlgebraicSelectiveCayley`, `src/rtrl.rs`, `src/math.rs`):**
   - Added a 100% `#[axiom_zero]` 2D rational oscillator engine supporting both LTI (`selective = false`) and input-selective (`selective = true`) modes via piecewise-rational $C^1$-smooth step `rational_pos_and_deriv` ($\Delta(z) = \min(2,\; 1+z_c)$ for $z_c \ge 0$ and $\max(0.05,\; \frac{1}{1 - z_c + 0.5 z_c^2})$ for $z_c < 0$, 0% `exp` and 0% `sqrt`), exact $O(U \cdot d_{\text{in}})$ RTRL, causal online Welford standardization, Bit-30 State/Weight SEU scrubbing, supervised classification & continuous regression (`decide_regression` / `learn_regression`), and online TD($\lambda$) RL.
4. **Causal 6-Step Parallel Bank Probing (`parallel_bank_probe`, `src/core.rs`), Read-Only $K$-Step Rollouts & Config Integrity (`src/belief.rs`, `src/core.rs`, `src/baselines.rs`):**
   - Added zero-allocation causal read-only parallel scoring across up to 32 archived banks on Page-Hinkley drift detection (`CoreScratch::parallel_bank_hits` / `parallel_bank_margins`, 6 steps `Par6`), delegating directly to bank switching when $\le 1$ mature candidate exists and causally predicting with the running leader on steps 2..6 before committing, eliminating $O(R)$ sequential probe waste.
   - Removed silent `PageHinkleyDetector::new` upper threshold clamp at `8.0` (raised to `1_000_000.0`, so `ph_threshold = 99.0` genuinely disables PH), guarded multi-bank drift/freezing (`bank_suspect_drift`, `end_episode_inner`, `end_supervised_step`) with `self.banks.len() > 1`, and removed silent `critic_lr` override (`a_lr * 3.5`) when `cfg.critic_lr > 0.0` in `MicroContinualCore::apply_online_rtrl_td`.
   - Eliminated horizon-overlap state mutation in multi-step forecasting via non-mutating `&self` rollout methods (`MicroContinualCore::predict_vec_k_ahead_readonly`, `CayleyBeliefState::step_state_readonly`, `PlasticCayleyState::step_state_readonly`, and `predict_k_ahead_readonly` across all baseline structs and `OnlineLruStream`) paired with strictly causal delayed-label training ($s = t - K$, verified `6000/6000` invariant to `xs[t+1..] = f32::NAN`).
5. **Symmetric Physical-SRAM Weight-SEU & 2-Layer State-SEU (`src/core.rs`, `src/rtrl.rs`, `src/baselines.rs`, `bench_step2_streams.rs`, `bench_step3_pomdp_rl.rs`, `bench_step5_v040.rs`):**
   - Replaced asymmetric modular weight targeting with uniform physical SRAM Knuth-hashed indexing (`flip_weight_in_slices`) across all live learnable weight arrays in both `MicroContinualCore` (14 slices) and all baselines, and preconditioned `probe.h_re[0] = 1.25` in stream/POMDP SEU probes so Bit-30 flips reliably trigger IEEE-754 `NaN` in unguarded LRU baselines.
   - Extended `MicroContinualCore::inject_register_bit_flip`, `HierarchicalCayleyRtrl::inject_register_bit_flip`, and `bench_step5_v040` Suite 2 preconditioning/checks to hit both Band 1 (`rtrl_state.u`) and Band 2 (`rtrl_slow_state.u`) symmetrically with `DeepRtrrlLruBank`.
   - Fixed runtime Welford normalization freeze in `MicroContinualCore::decide_vec` to detect raw non-finite/spike inputs (`!input_corrupted`) instead of checking benchmark test flags.
6. **Elimination of All Baseline Bugs, Dead RAM, and Per-Step Allocations (`src/baselines.rs`, `src/stream_baselines.rs`, `src/math.rs`):**
   - Added `fast_dot_raw` (AVX2+FMA without NaN sanitization) so baselines achieve full SIMD throughput while faithfully propagating `NaN`/`Inf` when SEU guards are disabled (fixing the `use_simd = true` bug in supervised `GruPerStepBank`).
   - Fixed loop-carried gradient clobber (`dh_prev[i] = ...` instead of `+=`, missing `dh_prev_buf.fill(0.0)`) and `bptt_len == 1` pre-update Jacobian capture order across GRU BPTT paths (`OnlineGruBaseline::end_episode`, `GruPerStepBank::step_and_learn_supervised`, `GruPerStepBank::decide_vec`), verified by finite-difference unit test `test_gru_per_step_bptt_exact_gradients`.
   - Added `OnlineGruBaseline::end_episode_truncated` (bootstrapping $V(s_T)$ on time-limit truncation instead of treating survival as death) and zero-allocation online truncated BPTT(1, 4) + safe `set_bptt_len` to RL `GruPerStepBank`.
   - Eliminated dead RL-head RAM (~25%) and dead-weight SEU hits in `DeepRtrrlLruBank` via `RtrrlLruBaseline::new_backbone` and supervised `SelectiveSsmBank::new_supervised`; fixed `SelectiveSsmBank::memory_footprint_bytes` (`* 19 -> * 22`), `OnlineGruBaseline::memory_footprint_bytes` (`+ h_cur.len() * 4`), `CoreScratch::memory_footprint_bytes` (`+ ep_slots_unused.capacity() * 16`), `DeepRtrrlLruBank::scrub_state_and_weights()` fault double-counting, `DeepRtrrlLruPhBaseline::set_state_weight_guard` / `had_nan`, and preserved `retired_had_nan` and `retired_seu_faults` on bank resets across all `*PhBaseline` wrappers.
   - Converted `OnlineMlpAdam`, `OnlineLruStream`, `RtrrlLruBaseline`, `SelectiveSsmBank`, `DeepRtrrlLruBank`, `CayleyBlockSupervised`, `DeepCayleyStack`, and `DeepNonAbelianStack` to **0 heap allocations per step**.
7. **Strict State-Dimension Parity, Apples-to-Apples CartPole Audit & Fair `HardPOMDP v2` Ablation (`bench_step1.rs`, `bench_step5_v040.rs`):**
   - Fixed hidden 3× state-dimension mismatch in Suite 3B Lorenz-63 (`MicroCore` matched to exact **60D**: `half_sectors=0, rtrl_sectors=10, rtrl_slow_sectors=10`) and 1.5× mismatch in Suite 3C CartPole (`MicroCore` matched to exact **96D**), adding explicit raw-input `MicroCore PURE 2L+Skip (B0=0, 96D)`, `SpinorEncoder`-matched `1L/Deep 2L LRU (+Spinor 48D)`, frozen deterministic evaluation (`train_mode = false`), physics sanity ceilings, and independent `PyTorch 2.14.0` controls (`scripts/bench_cartpole_pytorch.py`, `scripts/bench_elec2_river.py`).
   - Added a fair `MFEC + PH (fair 0.78+EMA)` control row and honest `N/A (str)` SEU labels in `bench_step1.rs`, and verified zero holdout leakage in `unlabeled_domain_cloze_logs_noisy()`.

---

## 2. Constructive Lean 4 Formalization (75 Checks, 0 Axioms) & Table 1A Epistemic Audit

All **75** `#print axioms` checks (`step01`–`step140`, `step142`) in `proofs/MicroContinualCoreProofs.lean` compile under Lean 4 (`lean proofs/MicroContinualCoreProofs.lean`, exit code 0) with **0 axioms** (`does not depend on any axioms` for every theorem):

| Theorem ID | Formal Statement & Scope | Axioms |
| :--- | :--- | :---: |
| `step01`..`step25` | Constructive Peano arithmetic (`PosNat`) and signed `Balance` ring foundations | 0 |
| `step41`..`step43` | Complex / triphase algebraic neutrality identities | 0 |
| `step62`..`step66` | Dual numbers ($\varepsilon^2 = 0$), algebraic differentiation, and constructive `Balance` strict-order trichotomy (`step66_bal_not_gt_and_lt`) | 0 |
| `step103`..`step106` | Exact 4-point and 3-point DFT orthogonality, inversion, Parseval, and shift theorems | 0 |
| `step107_rational_circle_cayley` | Rational Cayley circle identity $s_2^2 + c_2^2 = 1$ | 0 |
| `step108_su2_lie_laws` | $\mathfrak{su}(2)$ commutator bilinearity, skew-symmetry, and Jacobi identity | 0 |
| `step109_cayley3d_exact_orthogonality` | Exact 3D Cayley rotor orthogonality $R(g)^\top R(g) = I_3$ over exact rationals | 0 |
| `step109b_cayley_rot3_equiv` | Equivalence of vector cross-product form `cayley_rot3_vec` and matrix $R(g)u$ | 0 |
| `step109c_cayley3d_det_one` | Exact determinant $\det(R_{\text{num}}(g)) = (1 + \lVert g \rVert^2)^3 \implies \det R(g) = +1$ (strictly $\mathrm{SO}(3)$) | 0 |
| `step110_so3_noncommutativity` | Explicit non-commutativity $R(e_1)R(e_2) \neq R(e_2)R(e_1)$ in $\mathrm{SO}(3)$ | 0 |
| `step111_rtrl_decay_strict_contraction` | Strict contraction $0 < \lambda(\alpha) = \frac{199}{200(1+\alpha^2)} < 1$ | 0 |
| `step112_rational_softmax_positive` | Positivity of shift-invariant rational policy weights $1 - z + \frac{1}{2}z^2 = \frac{1}{2}(1 + (z-1)^2) \ge \frac{1}{2} > 0$ | 0 |
| `step112b_rational_softmax_p4_positive` | Quartic rational softmax positivity $(8 - 4z + z^2)^4 = (4 + (z-2)^2)^4 > 0$ & exact dual derivative $2z - 4$ (`rational_probs_p4_into`) | 0 |
| `step113_kerr_w1_total_denom` | Quadratic ($p = 2$) Kerr denominator totality $\varepsilon + \sum g_i^2 \ge \varepsilon > 0$ and $g_k^2 < \text{den}$ | 0 |
| `step113b_kerr_w1_p4_total_denom` | Quartic ($p = 4$, `KerrKernelBank`) denominator totality $\varepsilon + \sum g_i^4 \ge \varepsilon > 0$ and $g_k^4 < \text{den}$ | 0 |
| `step114_rtrl_exact_derivatives_dual` | Exact dual-number derivatives of $c_1(\omega) = \frac{2\omega}{1+\omega^2}$, $c_2(\omega) = \frac{2\omega^2}{1+\omega^2}$, and $\lambda(\alpha)$ (`src/rtrl.rs`) | 0 |
| `step115_selective_cayley_contraction_and_deriv` | Strict BIBO selective contraction $0 < 998 < 1000(1 + \Delta\alpha^2)$ for any $\Delta > 0$ & exact dual derivative of $c(w) = \frac{1-w^2}{1+w^2}$ (`AlgebraicSelectiveCayley`) | 0 |
| `step116_rational_pos_gate_c1_and_bounds` | $C^1$ continuity at $z = 0$ and strict positivity/bounds of the piecewise-rational selective step `rational_pos_and_deriv` | 0 |
| `step117`..`step119` | Rational unit quaternion & $\mathrm{SO}(4)$ double-rotor identities (`step117`), gated 4D Householder BIBO/parity (`step118`, algebraic companion to `math.rs` helpers), and two-reflection orthogonality + $S_5$ odd-permutation witness (`step119`) | 0 |
| `step120`..`step124` | Convex Master-Equation BIBO bound (`step120`), dual derivatives (`step121`), Newton RMSNorm & Bartlett PH denominator totality (`step122`), bounded polynomial repulsion (`step123`), and fixed-point `Q8.24`/`Q39.24` bounds (`step124`) | 0 |
| `step125`..`step128` | Householder cascade isometric embedding (`step125`, algebraic model; Rust `AdaptiveOrthogonalRtrl` uses 15-plane Givens + parity), adaptive update algebra (`step126`), nested $\mathrm{SO}(2)\subset\mathrm{SO}(3)\subset\mathrm{SO}(4)\subset\mathrm{O}(4)$ parity & derivatives (`step127`), saddle escape & `Q8.24` product bounds (`step128`) | 0 |
| `step129`..`step130` | Exponent-bracketed Newton inverse-square-root contraction (`step129`) and `sqrt` error transfer (`step130`) | 0 |
| `step131`..`step134` | Bank-head swap preservation & 4-band IDBD stability (`step131`; note `shared_backbone=true` mutates shared `slots[0]` dynamics across banks), `Q1.14` hypersphere argmax margin preservation (`step132`), 3D Givens-parity fusion exactness (`step133`), and non-degenerate `Q8.24` 4-HH $\mathrm{SO}(5)$ watershed isometry (`step134`) | 0 |
| `step135` (`v0.5.1 P1`) | `step135_symplectic_j_xor_and_rational_sat_totality`: antisymmetry $\Omega_{\text{XOR}}(u,v) + \Omega_{\text{XOR}}(v,u) = 0$, diagonal vanishing $\Omega_{\text{XOR}}(u,u) = 0$, $J^2 = -I_2$ isometry, and rational saturation denominator totality $1 + z^2 \ge 1 > 0$ | 0 |
| `step136` (`v0.5.1 P2`, opt.) | `step136_bank_rotor_adapter_composition_isometry`: exact norm preservation, orthogonality, and $\det = +1$ under composition of backbone rotor and per-bank 2D/3D Cayley geodesic rotor adapter ($R_{\text{adapt}}^\top R_{\text{adapt}} = I$; optional primitive, OFF in default `One-Config`) | 0 |
| `step137` (`v0.5.1 P3`, opt.) | `step137_finsler_randers_diode_positivity_and_asymmetry`: strict positivity $\tau(\delta) > 0$ via constructive Cauchy–Schwarz ($\|\beta\|^2 < 1 \land \mu_0 > 0 \implies \langle \beta, \delta \rangle^2 < \|\delta\|^2 + \mu_0^2$), directional asymmetry $\tau(+\delta) - \tau(-\delta) = 2\langle \beta, \delta \rangle$, and strict contrast denominator positivity $\tau(+\delta) + \tau(-\delta) = 2\rho > 0 \implies |c(v,\delta)| < 1$ (matching `finsler_randers_contrast`; optional primitive, OFF in default `One-Config`) | 0 |
| `step138` (`v0.5.1 P4`) | `step138_lyapunov_gate_and_rational_lk_balance`: strict Lyapunov gate bounds $0 < g_{\text{Lyap}} \le 1$, monotonic damping under error surge, exact `5/4 = 1.25 / (1+s^2)` rational Liebel–Koerner weight positivity, cleared-denominator objective $5L + 2\lambda s^2(1+s^2) \ge 0$, and exact `DualBalance` derivative numerator matching `src/algebra.rs:829` | 0 |
| `step139` (`v0.6.0 M2`) | `step139_fractional_dim_gate_and_unitarity`: fractional dimension gate $0 \le \alpha(u) < 1$ (`1+u1, 1+u2 > 0`), linked radial saturation $|t| \le \alpha(u)\theta_{\max} < \theta_{\max}$, exact $\det(W\cdot G) = C^2+S^2 = W^2$ ($\det G = +1$), `DualBalance` derivative $\psi'(\theta) > 0$, exact adjoint $G^\top G = I$, and zero rotation/readout at $u = 0$ (`src/fractional_od.rs`) | 0 |
| `step140` (`v0.6.0 M3`) | `step140_fractional_cayley_power_and_powerlaw_kernel`: `DualBalance` Lie derivatives on `cayley2_num(t)^p` ($p \in \{1,2,3\}$), Padé $[2/2]^2$ derivative strict negativity ($-\mathrm{pder} > 0$), strict positivity of all 7 Padé-linked weights $P_0,\dots,P_6 > 0$ ($\sum P_m = q_d^6$, `DualBalance` $\sum p_m = 1, \sum dp_m/dq = 0$), and genuine unit-DC-gain BIBO recurrence invariance $|\tau h_{\text{prev}} + u| \le (1+\tau)M$ & 7-scale readout $|\sum P_m h_m| \le q_d^6 M$ (`src/modular/powerlaw.rs`, `src/modular/rotor_band.rs`) | 0 |
| `step142` (`v0.6.0 M2`) | `step142_rational_quat_retraction_isometry`: factorized $S^3$ gate $q_{\text{eff}} = q_{\text{tilt}}(a_2\,\mathrm{sat}(v)) \otimes q_z(w_z, z_z)$ (`d_tilt > 0`, $\|q_{\text{eff}}\|^2 > 0$, radial saturation $\|\tilde v\| < t_{\max}$), exact $\mathrm{SO}(3)$ anti-gauge theorem, continuous $a_2 = 0 \to \mathrm{SO}(2)$ reduction, finite $180^\circ$ flip witness, $\det(R_{\text{num}}(q)) = (\|q\|^2)^3$, all 6 tangent orthogonality pairs, and `DualBalance` derivation of left-tangent basis (`src/fractional_od.rs`) | 0 |

*Scope Note:* Theorems in `MicroContinualCoreProofs.lean` prove exact algebraic identities over constructive unbounded integers/rationals (`Balance ≅ ℤ`), not IEEE-754 `f32` or bounded two's-complement machine integers; several theorems (`step117`, `step118`, `step120`, `step125`, `step131`, `step133`) formalize idealized algebraic companions rather than full Rust memory/floating-point execution. In `f32` hardware execution, orthogonal matrices experience standard IEEE-754 rounding drift ($\sim 2.09 \times 10^{-4}$ Frobenius error after 500 unnormalized steps over 10 seeds).

### Table 1A: Epistemic Status of All MicroContinualCore Primitives (`v0.4.0`–`v0.5.1`)

| Mathematical Primitive | Lean 4 Status (0 axioms) | Multi-Seed Empirical + Anti-Leakage | Honest Limits & Boundaries |
| :--- | :--- | :--- | :--- |
| **3D Rational Cayley Rotor $\mathrm{SO}(3)$ & Proto-Metric Readout** (`src/rtrl.rs`, `src/algebra.rs`) | **Proven** (`step108`, `step109`, `step109b`, `step109c`, `step110`, `step112b`): $R^\top R = I_3$, $\det R = +1$, non-commutativity, $p=4$ positivity | 10-seed $A_5$: `99.2%→93.3%→49.0%` (`SO(3)+Pillar2`: `100%→99.3%→59.1% @ L=500`); live drift `2.09e-4`; `Label-Shuffle 2.5%`; `Add mod 997/9973`: `74.4% / 71.4%` (`Shuf 49.1%/53.2%`) | Non-convex seed variance (`±10–38%`); cannot faithfully embed odd-permutation groups ($S_5 \not\le \mathrm{SO}(3)^M$ collapses at `L=30..50`). |
| **$\mathrm{O}(4)\hookrightarrow\mathrm{SO}(5)$ 4-HH Parity Bridge** (`NonAbelianO4Rtrl`, `src/rtrl.rs`) | **Proven** (`step117`–`step119`, `step132`, `step134`): 4-HH isometry, non-degenerate watershed $\|u_3\|^2 = 2(\beta-1)^2+2 \ge 2$, `Q1.14` margin preservation | 10-seed $S_5$ (`62.7 KB`): `99.5%→87.5%→77.2%→54.0% @ L=500` (Track 2 Unitary: `62.8%`); oracle-free parity `odd=1.788 / even=0.162`; Bit-30 SEU `71.9% (any_nan=false)`; $A_5$: `92.8% @ L=500`; `Label-Shuffle 0.7–1.4%` | High seed variance on $S_5$ (`±33–40%` at $L \ge 100$); fixed dimension `d = 4` (cannot embed $S_6$ without `AdaptiveO(d)`). |
| **2D Rational & Algebraic Selective Cayley** (`AlgebraicSelectiveCayley`, `src/rtrl.rs`) | **Proven** (`step107`, `step111`, `step114`, `step115`, `step116`): circle identity, BIBO contraction, $C^1$ step $\Delta(z) \in [0.05, 2.0]$, dual derivatives | 5-seed `RepeatPrev K=4..24` (`36D, 4.9 KB`): `99.7% / 85.1% / 66.2% / 53.1% / 36.6%` (beats `Selective SSM` at every $K$); `ELEC2 +y_{t-1} = 92.0%` (`Shuf 53.1%`); `NASA Flight-SEU`: `248/248` finite | `-1.4 pp` behind transcendental Adam `Online LRU-RTRL` (`93.4%`, no SEU) on `ELEC2 +y_{t-1}`; does not solve high-noise `T-Maze L=15` (`53.8%`) or `Majority L=20` (`48.9%`) on its own. |
| **BIBO Master Equation + Newton `inv_sqrt` / RMSNorm** (`src/unified.rs`, `src/algebra.rs`, `src/math.rs`) | **Proven** (`step120`, `step122`, `step129`, `step130`): convex invariant ball, unitary limit $\sigma=0$, exponent-bracketed Newton contraction (`0% .sqrt()` `[E013]`) | Solves zero-gate `T-Maze L=15` already in `B1 Base` (`94.2%`, Clean `B3`: `93.6/93.5%`, `L=5`: `97.8/99.2%`); `6000/6000` Causal Prefix Invariance; `0` heap allocs (`zero_alloc_unified`) | Uncoupled `MasterEq` alone leaves `ELEC2` at `85.5%` and `CartPole 2D` at `44.9` until `Band 0`, `smooth_var_norm`, `P1`, and `P4` are enabled. |
| **4-Sector Frozen `Band 0` Rotor** (`use_band0`, `b0_sectors=4`, `src/unified.rs`) | **Proven** (`step109`, `step111`): exact rational $\mathrm{SO}(3)$ rotation + strict decay contraction | Independent decoupled flag in `v0.5.1`: stabilizes `NASA C-MAPSS` (`+2.7–3.3` cyc RMSE degradation when ablated) and adds `+1.7 pp` on `RepeatPrev K=8` (`66.3% → 68.0%` in LOO) at `+1.7–2.3 KB` RAM | Neutral on `ELEC2` (`-0.08 pp`) and `CartPole 2D` (`+0.4 st`); causes a `-3.8 pp` drag on bit-serial `Add mod 997` (`65.31% → 61.53%` in 3-seed LOO) vs no `Band 0`. |
| **Smooth Sub-Unit Variance Floor (`var + 0.0035`)** (`enable_smooth_var_norm`, `src/unified.rs`) | **Proven** (`step122`, `step129`): strictly positive denominator $\sigma^2 + 0.0035 \ge 0.0035 > 0$, Newton `inv_sqrt` contraction | Independent decoupled flag (`0 B` RAM): prevents `v0.5.0`'s `var + 1.0` floor from crushing sub-unit `[0,1]` sensors by `~10×`; accounts for **`+3.55 pp`** on `ELEC2` (`85.72% → 89.27%` in LOO; full 5-seed **`89.36%` raw / `89.75%` `+y_{t-1}`**), `+4.2 pp` on `RepeatPrev K=8`, and `+3.4 pp` on `Add mod 997` | Pure input normalization (not a recurrent mechanism); slightly lowers `CartPole 2D` in LOO (`140.7 → 131.1 st`) where larger raw angular velocities benefit from softer scaling. |
| **Symplectic `J`-XOR + `cross_3d` + 2nd Moment (`v0.5.1 P1`)** (`enable_j_xor`, `src/algebra.rs`, `src/unified.rs`) | **Proven** (`step135`): antisymmetry, diagonal zeroing, $J^2 = -I_2$, total rational saturation | Primary algebraic workhorse of `Clean v0.5.1`: in decoupled LOO drives **`+61.6` steps** on `CartPole 2D` (`69.5 → 131.1`; full 10-seed **`135.4`**, Frozen Eval **`176.0/161.2`**), **`+9.80 pp`** on bit-serial `Add mod 997` (`51.73% → 61.53%`; full 5-seed **`65.67±3.12%`**, **`+12.7 pp`** vs `v0.5.0`, `Shuf 48.5%`), `Add mod 9973` (`57.05±4.42%`, `Shuf 52.4%`), and `Dyck-2` (`87.8%`, `d≥3: 88.5%`); FD test PASS | Still below input-multiplicative `NonAbelian SO(3)` (`74.4%/71.4%`) on `Add mod p` and hits the cryptographic chance wall on `Mul/PowG/PowAB/DLog` (`49.4–53.3%`). |
| **`160 B/bank` Geodesic Rotor Adapter (`v0.5.1 P2`, Optional — OFF in `One-Config`)** (`enable_bank_rotor_adapter`, `src/algebra.rs`, `src/unified.rs`) | **Proven** (`step136`): composition orthogonality & $\det = +1$ (zero BIBO amplification) | FD, Bit-30 SEU, and 0-alloc verified (`tests/zero_alloc_unified.rs`); **honestly filtered OFF** from default `one_config()` after decoupled LOO showed `0.00` effect on single-bank tasks (`ELEC2`, `RepeatPrev`, `Add mod 997`) | Adds `+1.2–1.3 KB` (exceeding `RepeatPrev` `32 KB` ceiling: `32.9 KB`) and degraded `CartPole 2D` in isolation; retained strictly as an optional verified multi-bank primitive. |
| **Rational Finsler-Randers Contrast Diode (`v0.5.1 P3`, Optional — OFF in `One-Config`)** (`enable_finsler_diode`, `src/algebra.rs`, `src/unified.rs`) | **Proven** (`step137`): Cauchy–Schwarz positivity $\tau(\delta) > 0$, asymmetry $2\langle\beta,\delta\rangle$, contrast totality $\tau_+ + \tau_- = 2\rho > 0 \implies |c| < 1$ | Exact FD RTRL Jacobian, Bit-30 SEU, and 0-alloc verified; **honestly filtered OFF** from default `one_config()` after decoupled LOO showed `-3.7 pp` drop on `RepeatPrev K=8` (`68.0% → 64.3%`) | Saddle-locked near `v_drift = 0` on `NASA`/`CartPole`, increases RAM to `33.1 KB > 32 KB` on `RepeatPrev`; retained strictly as an optional verified primitive. |
| **Lyapunov Backbone Gate + Rational Liebel–Koerner Balance (`v0.5.1 P4`)** (`enable_lyap_lk`, `src/algebra.rs`, `src/unified.rs`) | **Proven** (`step138`): $0 < g_{\text{Lyap}} \le 1$, monotonic surge damping, exact `w(s) = 1.25/(1+s^2)` positivity & `DualBalance` gradient | Contributes **`+4.8 pp`** on `RepeatPrev K=8` in decoupled LOO (`63.2% → 68.0%`; full 10-seed **`64.6%`**, `K=16: 40.3%`, `K=24: 31.0%`, `31.6 KB ≤ 32 KB`), stabilizes `Waves` (`90.8% ZS / 89.7% Flip / 75.7% Ret12`) and `NASA FD004` (`28.90` vs `31.48` without P4; `SEU 27.26`, `EW-Rec 49.6%`, `any_nan=false`) | Does not close the `NASA C-MAPSS One-Config` gap to specialized `v0.4.1 PURE 2L` (`24.46/28.90` vs `19.51/23.33` RMSE); slightly lowers `CartPole 2D` (`142.8 → 131.1`) in LOO. |
| **No-FPU Fixed-Point `Q8.24` / `Q39.24` (`FixedCayleyCore`, `FixedO4Rotor`)** (`src/fixed_point.rs`) | **Proven** (`step124`, `step128`, `step129`, `step134`): bounded norm drift, product bounds, Newton bracket, non-degenerate `Q8.24` 4-HH | **4/4 bit-identical 64-bit FNV-1a digests** across `x86_64` default, `x86_64 strict_deterministic`, **and `wasm32-wasip1`** (`ELEC2 74.65%`, `FD001 27.20`, `q8_24_inv_sqrt max_rel_err 2.02e-4`, `1.64–4.09 µs/step`) | Lower accuracy than `f32` cores (`74.65%` vs `89.36%` on `ELEC2`; `27.20` vs `19.51–24.46` on `FD001`) due to fixed `Q8.24` quantization and compact 1L dynamics. |
| **Adaptive $\mathrm{O}(d)\hookrightarrow\mathrm{SO}(7)$ Ladder (`v0.5.1 P5`, Placebo-Free)** (`AdaptiveOrthogonalRtrl`, `src/adaptive_od.rs`) | **Proven (companion)** (`step125`–`step127`, `step133`): isometric embedding, nested parity/derivatives, fused 3D Givens-parity (`Rust` uses 15-plane Givens) | Placebo `lambda_delta_rank` removed. 10-seed `Label-Shuffle d=2.00±0.00` (0 esc); `C_5 d=2.00` (`99.0% @ L=500`); `A_5 d=3.10` (`9/10` exact `d=3`, `85.2% @ L=30, 63.2% @ L=100`); **`S_5 d=4.20` (`8/10` exact `d=4`!)**; `S_6 d=5.50` (`246.6 KB`, `93.0/42.7/4.5%`). **Blind OOD (5 seeds):** `D_5 d=2.20` (`99.1% @ L=500`), **`A_4 d=3.00 [5/5!]`** (`86.0% @ L=500`), `S_4 d=2.80` (`46.9% @ L=500`); `0` allocs | Honest remaining limits: (a) on $S_5$ `12k`, `2→3→4` $V_4$-irreducibility hysteresis trails fixed `O(4)` (`8.8%→0.8%` vs `87.5%→54.0%`), and at `24k` eps `d` reaches `5.00 [4..6]` (proving `min_dwell` partially caps `d` at `12k`) with `22.4% @ L=500`; (b) blind OOD 2-gen `C_7` (`d=2.40`) drifts to `0.0% @ L=500` from inverse-angle random walk. |
| **Causal Parallel Bank Probe (`Par6`) & Bartlett Page-Hinkley** (`src/core.rs`, `src/unified.rs`) | **Proven** (`step122`, `step131`): Bartlett $\kappa \in [1/9, 9]$ totality, bank-head swap preservation | Recovers `+8.3–9.5 pp` on Axis 4B ($R=8..32$, `5.05–5.57 µs`); `T-Maze L=5/15` retention `99.2% / 93.5%`; zero single-bank false freeze | Trails true 1-bank learner by `-1.0..-3.9 pp` on fast linear hyperplanes ($R=4..32$); `shared_backbone=true` shares `slots[0]` dynamics across banks (mitigated by `P4` Lyapunov gate, or optional `P2` adapters). |
| **Hardware Bit-30 SEU Scrubbing (`scrub_slice_seu`)** (`src/algebra.rs`, `src/core.rs`, `src/unified.rs`) | **Compile-time enforced** (`#[axiom_zero]` total arithmetic + finite sanitization; runtime bounds) | `10/10` & `248/248` finite survival across all State-, Sensor-, and SRAM Weight-SEU benchmarks (incl. `critic_w` & adapters in `v0.5.1`) | Survival requires explicit finite/bound scrubbing (baselines equipped with identical `+FinGuard` also survive `248/248`, whereas `(+Clamp)` crashes `0/248`). |

---

## 3. Empirical Benchmark Results (All Release Suites + Independent External Audit)

All benchmarks were executed sequentially on a single machine in `--release` mode (`cargo run --release --bin ...`), with **46/46** core unit & finite-difference gradient tests passing in both default and `--features strict_deterministic` builds (`cargo test --release --lib`), **2/2** zero-allocation hot-path integration tests (`tests/zero_alloc_unified.rs`), and **4 unit + 4 API + 1 doc + 20 `compile_fail` doctests** passing in `crates/axiom_zero`.

### 3.1 Step 1: HardPOMDP v2 Textual Continual RL (`bench_step1`)

3 sequential regimes (`Alpha -> Beta -> Gamma -> Alpha Retent.`), 10 seeds, with holdout vocabulary removed from `unlabeled_domain_cloze_logs_noisy()` and an explicit fair-threshold EMA MFEC control (`cos=0.78 + EMA`):

| Suite / Glitch | Model | Score (mean±sd, Holdout) | Retent. | Recovery | RAM (KB) | Latency | SEU-Safe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict Dense (15% glitch, 240 ep/reg)** | `MicroContinualCore` (no Cloze) | **53.3±10.5%** (H: 0.3%) | 47.6% | **112.5 ep** | 738.2 KB | 29.32 µs | YES |
| | `MicroCore (+Can. Cloze)` | **58.7± 7.5%** (H: 0.0%) | **57.6%** | 126.5 ep | 454.2 KB | 16.74 µs | YES |
| | `MFEC + PH (orig 0.94)` | 0.6± 0.5% (H: 0.0%) | 1.0% | 240.0 ep | 40.7 KB | 8.82 µs | N/A (str) |
| | `MFEC + PH (fair 0.78+EMA)` | 2.7± 2.3% (H: 0.0%) | 3.2% | 240.0 ep | 18.9 KB | 4.55 µs | N/A (str) |
| | `Tabular + PH` | 0.0± 0.1% (H: 0.0%) | 0.2% | 240.0 ep | 70.2 KB | 0.22 µs | N/A (str) |
| | `Online GRU + A2C` | 0.0± 0.0% (H: 0.0%) | 0.0% | 240.0 ep | 114.3 KB | 16.77 µs | NO (NaN) |
| **Strict Sparse (15% glitch, 400 ep/reg)** | `MicroContinualCore` (no Cloze) | **47.2±10.0%** (H: 0.0%) | 25.2% | 235.4 ep | 738.2 KB | 30.88 µs | YES |
| | `MicroCore (+Can. Cloze)` | **54.9±12.0%** (H: 0.0%) | **40.6%** | **197.9 ep** | 454.2 KB | 17.09 µs | YES |
| | `MFEC + PH (orig 0.94)` | 1.0± 1.1% (H: 0.0%) | 0.4% | 400.0 ep | 40.7 KB | 9.15 µs | N/A (str) |
| | `MFEC + PH (fair 0.78+EMA)` | 1.5± 1.3% (H: 0.0%) | 3.0% | 400.0 ep | 17.1 KB | 3.98 µs | N/A (str) |
| | `Online GRU + A2C` | 0.9± 1.0% (H: 0.0%) | 1.9% | 400.0 ep | 114.3 KB | 16.84 µs | NO (NaN) |
| **Strict Sparse (25% glitch, 400 ep/reg)** | `MicroContinualCore` (no Cloze) | **44.7± 8.7%** (H: 0.0%) | **24.4%** | **215.2 ep** | 738.2 KB | 31.82 µs | YES |
| | `MicroCore (+Can. Cloze)` | **48.5±10.4%** (H: 0.0%) | 17.2% | 252.5 ep | 454.2 KB | 17.15 µs | YES |
| | `MFEC + PH (fair 0.78+EMA)` | 1.4± 0.9% (H: 0.3%) | 0.9% | 400.0 ep | 16.7 KB | 3.81 µs | N/A (str) |

*Methodology Note:* Adding fair numeric downweighting, `cos=0.78` coalescing, and EMA belief memory raises `MFEC + PH` from `0.6%` to `2.7%` (dense). The remaining gap to `53.3%` is driven primarily by `MicroCore`'s structured exploration stack (`explore_ucb = 0.48`, `intra_ep_fatigue`, `intrinsic_curiosity = 0.18`, and `KerrKernelBank` aliasing gate) on a 12-action lethal-trap 3-step chain (random chance $1/12^3 \approx 0.058\%$) rather than by Cayley rotors alone. Without Cloze exposure to holdout words, `UnseenHoldout` is `0.0–0.3%`.

---

### 3.2 Step 2: Concept-Drift Data Streams, ELEC2 & External `river` Verification (`bench_step2_streams`)

1-pass Test-then-Train evaluation (10 seeds on synthetic streams; 3 seeds × 45,312 rows on real Electricity `ELEC2`), including Phase-2 zero-transcendental models (`MicroCore+2L-RTRL (PH=8)`, `2D Rat. Cayley`, `Alg.Sel.Cayley`) and an independent benchmark against untouched third-party `river==0.27.0` (`scripts/bench_elec2_river.py`):

| Benchmark | `MicroContinualCore` | `MicroCore+2L-RTRL` | `Online MLP (H=32)+Adam` | `Online Gaussian NB` | `No-Change` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SEA Concepts (5k, 10% noise)** | 82.6±0.3% ($\kappa_T +0.627$) | — | **85.9±0.3%** ($\kappa_T +0.699$) | 84.4±0.3% | 53.4% |
| **STAGGER (3k, A->B->C->A->B)** | 96.1±0.4% ($\kappa_T +0.893$) | — | **97.2±0.3%** ($\kappa_T +0.923$) | 84.0±0.6% | 63.7% |
| **Rotating Hyperplane 10D (5k)** | 77.3±0.9% ($\kappa_T +0.548$) | — | **82.0±0.8%** ($\kappa_T +0.641$) | 77.8±1.1% | 49.8% |
| **Uncorrelated 4-Class RBF (8k)** | **92.8±0.8%** ($\kappa_T +0.905$) | — | 92.6±0.6% ($\kappa_T +0.902$) | 90.7±0.6% | 24.9% |

**Electricity `ELEC2` Real Stream (45,312 rows, 1-pass Test-then-Train, 3 seeds):**

| Model | Raw Acc ($\kappa_T$) | Raw Tail20% | $+y_{t-1}$ Acc ($\kappa_T$) | $+y_{t-1}$ Tail20% | RAM (raw / $+y$) | Lat. (raw / $+y$) | SEU-Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MicroCore+2L-RTRL (PH=8)` (0% exp) | **91.5±0.3%** (**$+0.422$**) | **92.5%** | 91.7±0.1% ($+0.431$) | 92.9% | 27.0 / 28.1 KB | 6.96 / 7.14 µs | **YES** |
| `Alg.Sel.Cayley` (0% exp) | 90.5±0.2% ($+0.355$) | 92.3% | **92.0±0.1%** ($+0.457$) | **93.2%** | 16.0 / 17.5 KB | 11.11 / 12.19 µs | **YES** |
| `2D Rat. Cayley` (0% exp) | 89.4±0.1% ($+0.276$) | 90.4% | 91.0±0.0% ($+0.387$) | 91.5% | 11.5 / 12.5 KB | 8.00 / 8.59 µs | **YES** |
| `MicroCore+2L-RTRL (PH=3.6, orig)` | 89.5±0.3% ($+0.283$) | 91.0% | 90.7±0.2% ($+0.367$) | 92.3% | 27.0 / 28.1 KB | 6.80 / 7.09 µs | **YES** |
| `Online LRU-RTRL` (Adam + `exp`) | 89.3±0.1% ($+0.274$) | 90.5% | **93.4±0.1%** (**$+0.547$**) | **94.6%** | 10.5 / 11.3 KB | 4.09 / 4.22 µs | NO (NaN) |
| `Online MLP (H=32) + Adam` | 87.3±0.1% ($+0.136$) | 88.9% | 91.0±0.0% ($+0.389$) | 91.6% | 5.9 / 6.4 KB | 1.44 / 1.45 µs | NO (NaN) |
| `No-Change (Persist)` | 85.3±0.0% ($+0.000$) | 84.8% | 85.3±0.0% ($+0.000$) | 84.8% | 0.0 KB | 0.00 µs | YES |

**Independent Third-Party `river==0.27.0` Benchmark on Identical `electricity-normalized.arff` (45,312 rows, 1-pass Test-then-Train):**
- `River ARFClassifier (n=10, default)`: **`88.26%`** ($\kappa_T = +0.200$, `75.0 µs/step`) | With $+y_{t-1}$: **`88.65%`** ($\kappa_T = +0.226$, `74.1 µs/step`) | Shuffled $y$: **`54.19%`**
- `River HoeffdingAdaptiveTreeClassifier`: **`83.19%`** ($\kappa_T = -0.146$, `88.2 µs/step`) | With $+y_{t-1}$: **`87.15%`** ($\kappa_T = +0.124$, `82.3 µs/step`)
- `River StandardScaler + LogisticRegression`: **`83.73%`** ($\kappa_T = -0.109$, `10.9 µs/step`)
- Raising Page-Hinkley threshold to suppress volatility false alarms (`PH=8`) brings zero-transcendental `MicroCore+2L-RTRL` to **`91.5%`** raw (**+2.2 pp** over `Online LRU-RTRL` `89.3%`, **+3.2 pp** over `river ARFClassifier` `88.26%` at **10× lower latency**), while zero-transcendental `Alg.Sel.Cayley` reaches **`92.0%`** on $+y_{t-1}$ (still `-1.4 pp` behind transcendental Adam `Online LRU-RTRL` `93.4%`, which lacks SEU safety).

---

### 3.3 Steps 3 & 4: Partially Observable Continual RL & Wave Superposition (`bench_step3_pomdp_rl`, `bench_step4_waves`)

#### A. Non-Stationary Corridor T-Maze ($L \in \{5, 15, 30, 50\}$, Drift $A \to B \to A$, Fixed `trace_capacity = 64`, 10 seeds)

| Horizon / Noise | `MicroCore (ng=0.0)` | `Alg.Sel.Cayley (RL, ng=0.0)` | `MicroCore (+gate=0.28 Abl.)` | `RTRRL-LRU (AAAI'25)` | `Online GRU + A2C` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$L = 5$ ($\pm 0.06$)** | 49.0±4.5% (Ret 49.5%) | **65.1±9.8%** (Ret **66.8%**, `5.6 KB`, `3.23 µs`, SEU=YES) | **99.6±0.8%** (Ret 99.5%) | 56.6±6.4% (Ret 61.2%) | 76.8±10.5% (Ret 45.8%) |
| **$L = 15$ ($\pm 0.35$)** | 49.8±2.7% (Ret 51.0%) | **53.8±5.5%** (Ret **56.2%**, `5.6 KB`, `3.20 µs`, SEU=YES) | **93.1±3.6%** (Ret 94.8%) | 51.1±5.8% (Ret 51.0%) | 47.5±4.1% (Ret 47.0%) |
| **$L = 30$ ($\pm 0.35$)** | 54.2±6.9% (Ret 55.8%) | — | **79.1±6.6%** (Ret 80.2%) | 48.9±5.6% (Ret 55.0%) | 52.8±4.2% (Ret 47.8%) |
| **$L = 50$ ($\pm 0.35$)** | 48.6±5.0% (Ret 48.5%) | — | **58.4±10.7%** (Ret 59.0%) | 48.6±4.0% (Ret 53.2%) | 50.4±7.3% (Ret 52.0%) |

*Honest Assessment:* Without any hardcoded `novelty_gate`, `Alg.Sel.Cayley (RL, ng=0.0)` delivers a genuine **+16.1 pp** gain over `MicroCore (ng=0.0)` at $L=5$ (`65.1%` vs `49.0%`, beating `RTRRL-LRU` by `+8.5 pp` and outperforming `GRU+A2C` on continual retention by `+21.0 pp`), and posts the highest `ng=0.0` score at $L=15$ (`53.8%`, Ret `56.2%`), **but does not solve high-noise $L=15$ sparse-reward T-Maze** (nor `Majority Corridor L=20` in Suite 3A: `48.9±3.9%`). Solving noisy sparse corridors $L \ge 15$ without domain-tuned gating remains an open problem for all pure-RL online models tested.

#### B. POPGym RepeatPrevious ($K \in \{2, 4, 6, 8\}$, 4 Symbols, Pure Bandit/RL $+1/-1$, `novelty_gate = 0.0`)

| Delay $K$ | `Hierarchical 2L Cayley` | `Split-Band 1L Cayley` | `MicroContinualCore (Band-0)` | `RTRRL-LRU (AAAI'25)` | `Online GRU + A2C` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$K = 2$** | **99.5±0.3%** (13.2 KB) | 83.6±3.3% (29.6 KB) | 67.2±3.1% (13.3 KB) | 90.8±8.0% (13.6 KB) | 52.6±11.1% (43.7 KB) |
| **$K = 4$** | **85.7±4.1%** (13.2 KB) | 64.7±8.8% (29.6 KB) | 53.3±7.6% (13.3 KB) | 63.4±6.0% (13.6 KB) | 29.6±4.3% (43.7 KB) |
| **$K = 6$** | **74.3±4.8%** (13.2 KB) | — | 54.0±2.8% (15.7 KB) | 59.3±6.0% (13.6 KB) | 29.0±3.1% (43.7 KB) |
| **$K = 8$** | **62.7±4.0%** (13.2 KB) | — | 47.3±6.9% (15.7 KB) | 44.6±3.6% (13.6 KB) | 27.4±2.5% (43.7 KB) |

#### C. POPGym Position-Only CartPole ($A \to B \to A$ Actuator Inversion) & Wave-Superposition Zero-Shot Transfer

- **Position-Only CartPole (`bench_step3_pomdp_rl`):**
  - Pure 2D $(x, \theta)$: `Cayley-RTRL (pure 2D)` reaches **77.5±11.8 steps** (Retent 109.7 st) vs `Online GRU` 57.3±15.6 st and `RTRRL-LRU` 32.7±2.6 st.
  - With first-difference velocity proxy $(+\Delta x)$: `Cayley-RTRL (+dx)` reaches **183.4±6.0 steps** (Retent 183.1 st, 4.19 µs) vs `MicroCore (Branch B)` 140.9±17.7 st, `Online GRU (+dx)` 93.4±8.2 st (Retent 174.8 st, 42.9 KB), and `RTRRL-LRU (+dx)` 91.0±20.3 st.
- **Wave-Superposition Zero-Shot Transfer (`bench_step4_waves`):**
  - `Hierarchical 2L Cayley`: **93.0%** on $A+B+C$ and **85.0±2.3%** mean zero-shot sub-wave transfer (`8.2 KB`, `3.57 µs`), outperforming `RTRRL-LRU` (`83.2±2.9%`), `Sign(x_t)` heuristic (`75.0±0.1%`), `1L Cayley-RTRL` (`64.7±0.7%`), and `Online GRU + A2C` (`63.7±2.8%`, `39.5 KB`).

---

### 3.4 Unified 7-Stage Internal Ablation (`bench_unified_ablation`)

All stages `[A0]..[A4]` run inside the single `MicroContinualCore` struct with constant `max_regimes` and explicit `[A3+Skip]` separation:

| Stage / Architecture | RepeatPrev $K=4$ | RepeatPrev $K=6$ | CartPole 2D | CartPole $+\Delta x$ | Wave ZS Mean | ELEC2 Acc ($\kappa_T$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[A0] Frozen Rotor Only (no RTRL)` | 58.0±3.9% | 50.1±7.9% | 27.4±4.9 st | 162.4±18.7 st | 63.8±6.1% | 80.6±0.9% ($-0.321$) |
| `[A1] +1L RTRL Frozen (rtrl_lr=0)` | 56.8±8.9% | 51.0±7.6% | 55.8±9.6 st | 172.4±6.4 st | 65.7±2.0% | 85.3±0.2% ($-0.003$) |
| `[A2] +1L RTRL Trained (coupled)` | 58.7±9.1% | 51.6±7.8% | 77.5±11.8 st | 183.4±6.0 st | 64.7±1.0% | 88.1±0.5% ($+0.189$) |
| `[A3-Frozen] +1L Frozen (dec Qxw)` | 71.2±14.7% | 62.8±14.9% | 35.2±7.7 st | 173.5±4.9 st | **91.0±1.1%** | 85.1±0.1% ($-0.014$) |
| `[A3] +1L RTRL Trained (dec Qxw)` | 76.7±10.0% | 66.3±11.1% | 50.3±5.5 st | 180.9±5.5 st | 88.8±1.8% | 88.3±0.6% ($+0.204$) |
| `[A3+Skip] +1L RTRL + SkipX` | 74.5±8.5% | 65.9±10.3% | 48.0±8.7 st | 180.8±4.2 st | 86.5±3.1% | 89.2±0.2% ($+0.261$) |
| `[A4] Unified 2L Fast-Slow + PH` | **85.8±1.7%** | **77.5±3.4%** | **125.6±22.9 st** | **187.7±4.3 st** | 82.7±3.2% | **89.9±0.2%** (**$+0.314$**) |

---

### 3.5 Step 5: Critique-Response, Matched-Dimension Controls & Symmetric Hardware SEU (`bench_step5_v040`)

#### Suite 1: Non-Abelian Group $A_5 \le \mathrm{SO}(3)$ Word Tracking (End-to-End Supervised, 0% `exp`, Zero Group Oracle)

**Exact Formulation of Task-Agnostic Proto-Metric $\mathrm{SO}(3)$ (`enable_so3_proto_metric`, `src/rtrl.rs`):**
- *Frame & Prototype Initialization ($W_c$):* The state consists of $M$ orthogonal 3D frames ($S = 3M$ coupled unit vectors $u_{t,s} \in S^2$ evolved by $u_{t,s} = R_2(g_{t,m}) u_{t-1,s}$ with $g_{t,m} = (W_g)_m x_t$ and initial generator scale $0.35 + 0.18 m$). Class prototypes $W_c = (w_{c,1}, \dots, w_{c,S}) \in (S^2)^S$ are stored in-place inside `out_w` (normalized onto $(S^2)^S$ at init). On the **first training encounter** of any label $y$ (`proto_seen[y] == 0`), $W_y$ is lazily initialized to the current normalized state $w_{y,s} \leftarrow u_{t,s}/\|u_{t,s}\|_2$ — using **no** hardcoded `ident_class`, **no** group multiplication table, and **no** inverse rotation $R_2(-g)$.
- *Zero-Transcendental Readout & Evaluation:* Logits and quartic rational probabilities (`rational_probs_p4_into`, 0% `exp`, Lean 4 `step112b`) are:
  $$\ell_c(u_t) = \frac{\tau}{S} \sum_{s=1}^{S} w_{c,s}^\top u_{t,s}, \qquad p_c = \frac{\phi_4(\ell_c - \ell_{\max})}{\sum_k \phi_4(\ell_k - \ell_{\max})}, \qquad \phi_4(z) = \left(1 - \frac{z}{2} + \frac{z^2}{8}\right)^{-4}$$
  with shift-invariant rational derivative factor $\psi_c = \frac{4 - 2(\ell_c - \ell_{\max})}{8 - 4(\ell_c - \ell_{\max}) + (\ell_c - \ell_{\max})^2}$. Evaluation uses purely $\hat{y} = \arg\max_c \ell_c(u_t)$ with **zero Voronoi snapping** and **zero state projection/renormalization**.
- *Composite Loss & Prototype / Generator Updates ($W_c, g_t$):* During training (`target = Some(y)`), combining rational cross-entropy with task-agnostic intra-class center-pull $\frac{\beta}{2}\|W_y - u_t\|_2^2$ gives per-class error $e_c = \mathrm{clip}_{[-3,3]}(\psi_c(\mathbf{1}_{c=y} - p_c))$ and state ascent gradient:
  $$\delta_{u_t} = \frac{\tau}{S}\sum_{c=1}^{C} e_c W_c + \beta (W_y - u_t)$$
  Prototypes update by gradient ascent + target-class EMA + $(S^2)^S$ re-projection (training only):
  $$W_c \leftarrow W_c + \eta_{\text{ro}} \frac{\tau}{S} e_c u_t, \qquad W_y \leftarrow (1 - \alpha_{\text{ema}}) W_y + \alpha_{\text{ema}} u_t, \qquad w_{c,s} \leftarrow \frac{w_{c,s}}{\max(\|w_{c,s}\|_2, 10^{-6})}$$
  Generator weights $(W_g)_{m,k,j}$ (determining $g_{t,m} = (W_g)_m x_t$) update via tangent-space projection $\tilde{\delta}_{u_{t,s}} = \delta_{u_{t,s}} - (\delta_{u_{t,s}}^\top u_{t,s}) u_{t,s}$ contracted with exact RTRL sensitivities $\frac{\partial u_{t,s}}{\partial (W_g)_{m,k,j}}$ across the 3 frame columns $a \in \{0,1,2\}$:
  $$\Delta (W_g)_{m,k,j} = \sum_{a=0}^{2} \tilde{\delta}_{u_{t,3m+a}}^\top \frac{\partial u_{t,3m+a}}{\partial (W_g)_{m,k,j}}, \qquad m \leftarrow 0.85\, m + 0.15\,\Delta, \quad v \leftarrow 0.99\, v + 0.01\,\Delta^2$$
  $$(W_g)_{m,k,j} \leftarrow \mathrm{clip}_{[-3.5, 3.5]}\!\left((W_g)_{m,k,j} + \eta_{\text{rtrl}} \,\mathrm{clip}_{[-2.5, 2.5]}\!\left(\frac{m}{\sqrt{v + 10^{-4}}}\right)\right)$$

Trained strictly on word lengths $L \in 1..8$ (4,000 episodes, 10 seeds), evaluated on 60-class exact state / 5-point orbit $p_t(0) \in \{0..4\}$ without any group relations, identity anchor, or Voronoi snapping:

| Model (9D–36D / H=32) | $L = 6$ (60 / 5) | $L = 12$ (60 / 5) | $L = 18$ (60 / 5) | $L = 30$ (60 / 5) | RAM | Latency | Bit-30 SEU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NonAbelian Cayley SO(3) Proto M=4` | **97.5% / 97.5%** | **88.6% / 89.3%** | **81.8% / 82.7%** | **74.3% / 75.8%** | 26.1 KB | 12.28 µs | **YES** |
| `NonAbelian Cayley SO(3) Proto M=1` | 78.4% / 81.9% | 73.3% / 78.5% | 70.2% / 75.2% | 64.7% / 69.9% | **7.6 KB** | **4.32 µs** | **YES** |
| `NonAbelian 3D Cayley (SO(3) Lin.)` | 27.4% / 38.9% | 8.1% / 24.1% | 5.0% / 22.0% | 3.0% / 18.8% | 25.3 KB | 17.79 µs | **YES** |
| `Fixed-Axis Cayley-RTRL (v0.3.0)` | 5.5% / 21.4% | 2.5% / 18.1% | 1.9% / 20.0% | 1.6% / 18.3% | 20.5 KB | 8.93 µs | NO |
| `Online Selective SSM (Mamba 36D)` | 39.2% / 50.2% | 6.9% / 23.0% | 2.0% / 18.6% | 2.8% / 20.1% | 25.5 KB | 12.48 µs | NO |
| `Online LRU-RTRL (Diagonal 36D)` | 12.2% / 29.4% | 2.5% / 19.2% | 1.6% / 20.1% | 1.7% / 20.7% | 41.9 KB | 7.72 µs | NO |
| `Online GRU + BPTT (H=32)` | 48.8% / 55.7% | 10.1% / 25.1% | 3.2% / 21.0% | 1.6% / 20.4% | 64.8 KB | 13.03 µs | NO |
| `Random Floor (1/60 / 1/5)` | 1.7% / 20.0% | 1.7% / 20.0% | 1.7% / 20.0% | 1.7% / 20.0% | 0.0 KB | 0.01 µs | YES |

*Variance & Purity Note:* At $L = 30$ (Exact-60), `Proto M=4` achieves **`74.3 ± 28.3%`** (`max = 100.0%`, `4/10` seeds $\ge 95\%$) and `Proto M=1` (`9D`, `7.6 KB`) achieves **`64.7 ± 41.4%`** (`max = 100.0%`, `4/10` seeds $\ge 95\%$), while every baseline (`Lin.`, `SSM`, `LRU`, `GRU+BPTT`) collapses to chance (`1.6–3.0%`). The high inter-seed standard deviation reflects genuine non-convex local-minima sensitivity of 1-step online optimization on $\mathrm{SO}(3)$ without a group oracle. See Section 4.1 for Label-Shuffle (`3.50%`) and $S_5 \not\le \mathrm{SO}(3)^M$ contrast verification.

#### Suite 2A & 2B: Symmetric Physical-SRAM Bit-30 State & Weight SEU Injection (`+Clamp` vs `+FinGuard`)

Bit 30 flipped every 25 steps across all live state registers (both Band 1 & Band 2) and uniformly across all live SRAM weights (exact `153.0/153.0` faults in 2A and `345.0/345.0` faults in 2B for every guarded model, 0 double-counting, 0 dead-weight hits):

| Model | Suite 2A: Clean $K=4$ | 2A: State-SEU | 2A: Weight-SEU | Suite 2B: Clean(A,B,C) | 2B: State-SEU | 2B: Weight-SEU | 2B: Ret-C (Cl/St/Wt) | Finite Seeds (St/Wt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MicroContinualCore [A4]` | **84.6±4.2%** | **83.4±6.0%** | **79.7±5.8%** | **59.6±3.7%** | **60.8±2.4%** | **55.7±2.9%** | **61.1% / 64.3% / 53.1%** | **10/10 / 10/10** |
| `Deep 2L RTRRL-LRU + PH (+Clamp)` | 71.3±2.2% | 33.6±3.6% | 24.9±1.4% | 52.8±2.4% | 33.9±2.3% | 25.9±1.1% | 40.0% / 36.5% / 25.9% | 0/10 / 0/10 |
| `Deep 2L RTRRL-LRU + PH (+FinGuard)` | 71.3±2.2% | 72.2±4.2% | 69.2±5.0% | 52.8±2.4% | 51.7±1.4% | 50.2±1.4% | 40.0% / 38.7% / 35.3% | **10/10 / 10/10** |
| `Online Selective SSM + PH (+Clamp)` | 34.1±5.6% | 25.5±1.6% | 24.9±1.4% | 35.9±1.9% | 25.9±1.0% | 25.9±1.1% | 40.6% / 25.9% / 25.9% | 0/10 / 0/10 |
| `Online Selective SSM + PH (+FinGuard)` | 34.1±5.6% | 34.4±5.9% | 33.0±6.6% | 35.9±1.9% | 35.5±1.6% | 35.5±2.4% | 40.6% / 40.0% / 39.1% | **10/10 / 10/10** |
| `Online Per-Step GRU + PH (+Clamp)` | 25.3±1.0% | 24.6±1.4% | 24.9±1.4% | 24.9±0.7% | 25.8±1.5% | 25.9±1.1% | 25.6% / 26.0% / 25.9% | 0/10 / 0/10 |
| `Online Per-Step GRU + PH (+FinGuard)` | 25.3±1.0% | 25.9±2.1% | 26.0±1.5% | 24.9±0.7% | 25.2±1.2% | 25.3±1.0% | 25.6% / 25.7% / 25.1% | **10/10 / 10/10** |
| `1L RTRRL-LRU Single (+Clamp)` | 62.1±8.1% | 31.7±3.6% | 24.9±1.9% | 52.5±1.7% | 30.9±1.1% | 24.5±0.8% | 56.8% / 34.2% / 24.2% | 0/10 / 0/10 |
| `1L RTRRL-LRU Single (+FinGuard)` | 62.1±8.1% | 62.6±8.7% | 60.3±8.4% | 52.5±1.7% | 52.2±1.8% | 49.9±1.6% | 56.8% / 56.2% / 53.0% | **10/10 / 10/10** |

#### Suite 3A, 3B, 3C: Hard Continual RL, Chaotic Lorenz-63 & Independently Audited Position-Only CartPole

- **Suite 3A — Multi-Cue Balanced Majority Corridor $L = 20$ ($A \to B \to A$, noise $\pm 0.35$, matched `probe_accept_threshold = 0.45`):**
  - `MicroCore (Cayley-RTRL, gate=0.0)`: `51.4±7.8%` (Ret `45.8±7.0%`, `27.2 KB`)
  - `Alg. Sel. Cayley (0% exp, gate=0.0)`: `48.9±3.9%` (Ret `51.0±6.1%`, `5.6 KB`) — *honest negative: chance level (`50%`), confirming sparse terminal RL over 20 noisy steps remains unsolved without explicit gating*
  - `MicroCore [Band-0 + gate=0.28 Abl.]`: **`62.2±8.4%`** (Ret **`73.0±8.2%`**, `75.7 KB`)
  - `Online Selective SSM + PH + Clamp`: `53.2±4.4%` (Ret `50.5±7.5%`, `43.8 KB`)
  - `Online Per-Step GRU + PH + Clamp`: `50.4±6.4%` (Ret `45.8±10.6%`, `291.2 KB`)
  - `1L RTRRL-LRU + Matched PH + Clamp`: `49.0±2.9%` (Ret `51.2±7.5%`, `21.6 KB`)
  - `Deep 2L RTRRL-LRU + PH + Clamp`: `48.5±4.8%` (Ret `48.8±3.8%`, `38.0 KB`)
- **Suite 3B — Chaotic RK4 Lorenz-63 1D-Projection Stream ($\text{sign}(x_{t+8})$, $\Delta t = 0.06$, canonical params, shared causal Welford std, `win_len = 1`, strictly causal delayed-label $s = t-8$ + read-only `&self` rollout, strictly matched 60D state across all models):**
  - `MicroContinualCore (+PH, 60D)`: `56.1±2.0%` Stream Acc, `56.8±5.6%` Return Acc ($\kappa_T = -0.568$, **`12.4 KB`** RAM)
  - `Deep 2L RTRRL-LRU + PH + Clamp (60D)`: `56.2±1.6%` Stream Acc, `56.5±4.1%` Return Acc ($\kappa_T = -0.568$, `28.3 KB` RAM)
  - `Online Selective SSM + PH (60D)`: `56.2±2.2%` Stream Acc, `56.6±5.3%` Return Acc ($\kappa_T = -0.567$, `26.8 KB` RAM)
  - `Online Per-Step GRU + PH (60D, BPTT4)`: `57.1±1.3%` Stream Acc, `57.3±3.8%` Return Acc ($\kappa_T = -0.535$, `729.8 KB` RAM)
  - `Online LRU-RTRL Single-Bank (60D)`: **`59.4±1.3%`** Stream Acc, `53.1±4.3%` Return Acc ($\kappa_T = -0.452$, `4.7 KB` RAM)
  *(Honest Finding: Once horizon-overlap label timing is removed and evaluation uses non-mutating `&self` rollouts `predict_vec_k_ahead_readonly` / `predict_k_ahead_readonly`, Lorenz-63 sign persistence over its average 30.7-step lobes [`73.92%` at lag 8] makes `win_len = 1` 1-pass causal forecasting challenging for every tested online model [`56.1–59.4%`, $\kappa_T < 0$], superseding the retracted `79.3%` horizon-overlap values.)*
- **Suite 3C — Position-Only CartPole $A \to B \to A$ (Matched 96D + Raw/Spinor Feature-Lifting Controls + Frozen Deterministic Eval + Independent PyTorch Verification, 10 seeds; standalone reproduction script `scripts/bench_cartpole_pytorch.py`):**
  - *Physics Sanity Ceilings (500 eps):* `Random = 22.3 st`, memoryless `sign(theta) = 42.5 st`, memoryless `PyTorch MLP (H=32, 2D Phase A) = 50.8±4.0 st`, Oracle 4D-PD (with hidden velocities) `= 200.0 st`.

| Model | 2D Train Sc | 2D Train Ret | 2D Frozen Ev (S/R) | $+dx$ Train Sc | $+dx$ Train Ret | $+dx$ Frozen Ev (S/R) | RAM (4D) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MicroCore (B0+2L, +PH, 96D)` | **117.6±25.9** | **135.0±37.8** | **168.7 / 198.7** | **187.4±3.2** | **190.0±5.4** | 196.2 / 194.5 | **15.9 KB** |
| `MicroCore PURE 2L+Skip (B0=0, 96D)` | 73.4±7.3 | 81.6±16.9 | 149.7 / 151.4 | 127.1±15.0 | 103.7±35.0 | 178.6 / 171.8 | 23.9 KB |
| `Deep 2L RTRRL-LRU + PH (96D)` | 63.3±10.4 | 77.3±14.5 | 137.4 / 159.0 | 138.1±9.6 | 137.8±11.4 | 193.7 / 194.2 | 63.7 KB |
| `Deep 2L LRU + PH (+Spinor 48D)` | 64.8±6.5 | 110.8±12.2 | 94.5 / 169.6 | 184.4±5.4 | 187.7±4.3 | 196.6 / **200.0** | 333.9 KB |
| `1L RTRRL-LRU + PH (96D)` | 50.8±4.4 | 67.4±10.9 | 61.4 / 105.5 | 139.4±5.8 | 146.0±9.0 | 192.2 / 193.9 | 48.3 KB |
| `1L LRU + PH (+Spinor 48D)` | 49.0±3.3 | 60.7±5.1 | 45.3 / 57.6 | 182.9±4.3 | 183.0±6.8 | **200.0** / 198.9 | 317.8 KB |
| `Online Selective SSM + PH (96D)` | 31.3±4.8 | 25.5±6.4 | 33.3 / 30.7 | 115.8±7.0 | 131.4±8.5 | 188.8 / 189.3 | 76.4 KB |
| `Online Episodic GRU + A2C (32D)` | 54.9±16.1 | 108.8±51.6 | 87.4 / 115.9 | 92.8±8.7 | 161.8±52.1 | 109.4 / 171.4 | 42.9 KB |
| `Online Per-Step GRU + PH (32D)` | 43.1±17.1 | 43.5±16.3 | 44.1 / 65.7 | 67.4±21.6 | 71.2±46.1 | 89.0 / 90.9 | 298.8 KB |
| `1L RTRRL-LRU Single-Bank (96D)` | 36.6±3.8 | 37.4±13.6 | 36.2 / 51.9 | 81.0±12.1 | 107.5±59.6 | 122.1 / 161.7 | 12.0 KB |
| *Ext. Control: PyTorch `GRU+A2C+GAE+PH` (H=32, 5 seeds)* | *74.8±26.5* | *76.4±64.2* | *130.7 / 98.9* | *168.6±14.6* | *179.2±18.1* | *174.2 / 194.7* | *PyTorch* |
| *Ext. Control: PyTorch `GRU+A2C+GAE+PH` (H=96, 5 seeds)* | *44.1±16.8* | *44.6±19.8* | *77.0 / 80.5* | *158.5±10.4* | *182.2±13.2* | *184.1 / 187.8* | *PyTorch* |

*Forensic Attribution of Suite 3C:*
1. On **pure position-only `CP-2D`** (memoryless ceiling `42.5–50.8 st`), `MicroCore (B0+2L)` genuinely leads (`117.6` Train / `168.7 / 198.7` Frozen Eval in `15.9 KB`), driven by the synergy between Band-0 (`SpinorEncoder` + fast `CayleyBeliefState` $\lambda = 0.60$) and Band 1+2 Cayley-RTRL — outperforming `MicroCore PURE 2L+Skip` (`73.4` / Ev `149.7/151.4`), `Deep 2L LRU` (`63.3` / Ev `137.4/159.0`), `Deep 2L LRU (+Spinor 48D)` (`64.8` / Ev `94.5/169.6`, `333.9 KB`), and independent `PyTorch GRU+A2C+GAE+PH` (`74.8` / Ev `130.7/98.9`).
2. On **`CP+dx`**, the apparent `+48 st` stochastic-training margin over raw `1L/Deep 2L LRU` (`187.4` vs `138.1–139.4`) is **attributable to `Band 0`'s `SpinorEncoder` + training exploration noise**: on Frozen Eval, raw `Deep 2L LRU` (`193.7/194.2`) and `1L LRU` (`192.2/193.9`) nearly match `MicroCore` (`196.2/194.5`), and `Spinor`-matched `1L/Deep 2L LRU` tie `MicroCore` on both Train (`182.9–184.4`) and Frozen Eval (`196.6–200.0`) — while `MicroCore` uses **20–21× less RAM** (`15.9 KB` vs `317.8–333.9 KB`). Without `Band 0`, `MicroCore PURE 2L+Skip` scores `127.1` Train / `178.6/171.8` Eval on `CP+dx`, slightly trailing raw `Deep 2L LRU`.

---

### 3.6 Step 6: 5-Axis Architectural & Systemic Scalability Suite (`bench_step6_scaling`)

1. **Axis 1A — Width Compute & Memory Scaling ($S \in 4..256$, $D = 3S \in 12..768$, 0 heap allocs/step across all models):**
   - At $D = 768$ ($S = 256$):
     - `Cayley-RTRL`: **`100.1 KB`** RAM, `51.79 µs` step latency
     - `Online LRU-RTRL`: `146.2 KB` RAM, **`51.58 µs`** step latency
     - `Selective SSM`: `240.5 KB` RAM (`4.2, 8.0, 15.5, 30.5, 60.5, 120.5, 240.5 KB` across $D=12..768$), `91.00 µs` step latency
     - `Supervised GRU (BPTT1)`: `21,042.1 KB` (`20.5 MB`) RAM, `1,590.91 µs` step latency (**$210\times$ larger RAM, $30.7\times$ slower** than Cayley-RTRL).
   - Empirical power-law exponents ($D = 12 \to 768$):
     - RAM: `Cayley` $D^{0.99}$, `SSM` $D^{0.97}$, `LRU` $D^{0.94}$ vs `GRU` $D^{1.85}$.
     - Latency: `Cayley` $D^{0.96}$, `SSM` $D^{0.97}$, `LRU` $D^{0.95}$ vs `GRU` $D^{1.56}$.
2. **Axis 1B — Accuracy vs Width (5 seeds on 1B-1/2; 10 seeds on 1B-3; Equal Step Budgets):**
   - **1B-1 ($A_5 \le \mathrm{SO}(3)$ at $L = 30$, Train $L \le 8$, Linear vs Proto-$\mathrm{SO}(3)$):**
     - `S=3 (M=1, 7.6 KB)`: `Lin 1.6±0.3%` $\to$ **`Proto 98.4±2.3%`**
     - `S=6 (M=2, 13.8 KB)`: `Lin 1.5±1.2%` $\to$ `Proto 60.2±33.1%`
     - `S=12 (M=4, 26.1 KB)`: `Lin 3.5±1.7%` $\to$ **`Proto 87.9±20.7%`**
     - `S=24 (M=8, 50.7 KB)`: `Lin 2.8±1.3%` $\to$ `Proto 70.8±26.1%`
     - `S=48 (M=16, 99.9 KB)`: `Lin 5.4±1.9%` $\to$ **`Proto 96.5±6.7%`**
   - **1B-2 & 1B-3 ($S \in 4..64$):** `RepeatPrevious K=8` scales from `34.3±4.7%` ($S=4$) to **`50.6±4.7%`** ($S=64, 19.1\text{ KB}$); strictly causal delayed-label `Chaotic RK4 Lorenz-63 K=8` (`&self` rollout) saturates near chance/persistence across widths: `54.5±2.7%` (`1.3 KB`), `55.0±2.4%` (`2.5 KB`), `55.2±2.2%` (`4.8 KB`), `55.0±2.7%` (`9.6 KB`), and `53.9±1.9%` (`19.1 KB`, $S=64$).
3. **Axis 2 — Depth Without BPTT (`1L..4L` Local RTRL):**
   - On strictly causal delayed-label **Spatiotemporal Lorenz-96 ($N=16, F=8.0, K=6$, eval $t \ge 1500$, `&self` rollout)**: `1L..4L Local-RTRL` achieves **`64.8±1.4% / 64.9±2.2% / 63.4±0.9% / 65.0±2.5%`** (`4.3–23.5 KB`, `5.03–25.42 µs`) and width-matched `1L (S=36)` reaches **`66.3±3.4%`** (`12.5 KB`, `14.08 µs`), cleanly outperforming fixed-BPTT `Online Per-Step GRU (H=48, BPTT4)` at **`59.9±1.9%`** (`134.8 KB`, `36.26 µs`).
   - On **Hierarchical Dyck-2 Bracket Matching**, `Online Per-Step GRU (H=48, BPTT4)` achieves **`91.5±1.7%`** (`95.6%` at depth $\ge 3$), outperforming local-RTRL stacks (`72.2–72.9%`).
4. **Axis 3A — $A_5 \le \mathrm{SO}(3)$ Ultra-Long Horizon Extrapolation (Train strictly $L \le 8 \to$ Eval $L = 6..500$, 10 seeds, 60-elem Exact `mean±sd`, 0% `exp`, 0 Oracle):**

   | Model | $L=6$ | $L=12$ | $L=18$ | $L=30$ | $L=50$ | $L=100$ | $L=200$ | $L=500$ |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | `NonAbelian Cayley SO(3) Proto M=4` | **99.2±1.2%** | **96.8±5.7%** | **94.3±9.9%** | **93.3±10.4%** | **92.1±12.4%** | **86.5±16.1%** | **79.3±22.0%** | 49.0±21.8% |
   | `NonAbelian Cayley SO(3) Proto M=8` | 97.5±3.6% | 92.6±9.6% | 89.6±13.0% | 87.9±14.0% | 87.0±17.7% | 82.4±22.5% | 75.7±28.8% | **56.8±31.5%** |
   | `NonAbelian Cayley SO(3) Proto M=1` | 76.7±36.8% | 71.5±43.0% | 70.1±44.0% | 66.5±43.1% | 57.3±38.3% | 38.5±29.1% | 22.3±14.5% | 7.5±6.1% |
   | `NonAbelian Cayley SO(3) (Lin.)` | 30.0±10.5% | 9.1±5.2% | 4.8±2.2% | 3.1±1.9% | 2.6±1.7% | 1.7±2.0% | 1.7±1.3% | 2.5±2.6% |
   | `Online Selective SSM (36D)` | 36.2±9.6% | 4.4±2.1% | 2.6±1.6% | 1.0±1.3% | 2.4±1.2% | 2.0±0.8% | 2.2±1.7% | 1.3±1.2% |
   | `Online GRU + BPTT (H=32)` | 52.9±6.6% | 9.6±2.5% | 3.3±2.0% | 1.6±1.2% | 2.4±1.5% | 1.5±1.0% | 1.8±2.0% | 1.8±1.6% |

   *Live Unnormalized `f32` Drift at $L = 500$ (10 seeds):* $\max |\|u_{500}\|_2 - 1| = 6.62 \times 10^{-5}$, $\max \|Q_{500}^\top Q_{500} - I_3\|_F = 2.09 \times 10^{-4}$.

5. **Axis 3B — RepeatPrevious Deep Delay Horizon ($K \in 2..24$, 5 seeds, Strictly Matched 36D incl. `s_cay=12`, 0% `exp` vs Transcendental):**

   | Delay $K$ | `2D Rat. Cayley (36D, 0% exp)` | `Alg.Sel.Cayley (36D, 0% exp)` | `3D Cayley b=1 (36D)` | `Selective SSM (36D, exp)` | `GRU (H32, BPTT4)` | `2D` RAM |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **$K = 2$** | **100.0±0.0%** | **100.0±0.0%** | 89.4±2.3% | **100.0±0.0%** | **100.0±0.0%** | 4.9 KB |
   | **$K = 4$** | **99.7±0.2%** | 98.9±0.5% | 73.7±2.8% | 96.8±1.5% | 33.2±5.0% | 4.9 KB |
   | **$K = 8$** | **85.1±2.7%** | 71.8±5.8% | 66.3±2.7% | 69.9±2.6% | 25.2±1.8% | 4.9 KB |
   | **$K = 12$** | **66.2±1.6%** | 55.6±3.8% | 29.2±4.0% | 53.2±4.0% | 25.2±1.3% | 4.9 KB |
   | **$K = 16$** | **53.1±4.4%** | 42.8±3.8% | 27.6±1.8% | 39.3±4.0% | 25.4±1.0% | 4.9 KB |
   | **$K = 24$** | **36.6±2.5%** | 33.5±3.5% | 25.4±1.9% | 33.1±2.5% | 24.6±2.2% | 4.9 KB |

   Both zero-transcendental 2D rational models (`2D Rat. Cayley` and `Alg.Sel.Cayley`, **`4.9 KB`** RAM) **outperform transcendental `Selective SSM (36D)` at every delay $K = 4..24$**, with `2D Rat. Cayley` leading by up to **+15.2 pp** ($K=8$).

6. **Axis 4A — True $N = d_{\text{in}}$ Chaotic Lorenz-96 Input Dimensionality Scaling ($d_{\text{in}} \in 4..256$, Strictly Causal Delayed-Label $K=4$ & `&self` Rollout):**
   - `Direct Cayley S=16`: `86.7%` (`4.0 KB, 4.2 µs` at $d=4$), **`78.3%`** (`8.5 KB, 7.4 µs` at $d=16$), **`76.1%`** (`14.5 KB, 12.0 µs` at $d=32$), **`73.5%`** (`26.5 KB, 21.9 µs` at $d=64$), **`70.7%`** (`50.5 KB, 40.0 µs` at $d=128$), and **`72.1%`** (`98.5 KB, 76.1 µs` at $d=256$).
   - `Count-Sketch Proj(d->8) Cayley S=16`: **`87.1%`** (`5.6 KB, 5.3 µs` at $d=4$) to **`63.5%`** at $d_{\text{in}} = 256$ in **`9.5 KB`** RAM and **`5.6 µs`** latency (**$13.6\times$ faster** than direct $d=256$).
   - `Online GRU (H=32, BPTT4)`: **`91.0%`** (`59.9 KB, 18.4 µs` at $d=4$), then `74.3%` ($16$), `73.2%` ($32$), `68.0%` ($64$), `68.4%` ($128$), and `66.1%` (`442.8 KB, 47.6 µs` at $d_{\text{in}} = 256$) — `Direct Cayley S=16` outperforms `Online GRU` at every dimension $d_{\text{in}} \ge 16$ (`70.7–78.3%` vs `66.1–74.3%`, **4.5× smaller RAM** at $d=256$).

7. **Axis 4B — Continual Regime Count Scaling ($R \in 2..32$, Cyclical Regimes, 5 seeds — Sequential vs Causal Parallel `Par6` Probing):**

   | Regimes $R$ | `Core(Seq) Stream` | `Core(Seq) Return` | `Core(Par6) Return` | `1-Bank Return` | Core RAM | Latency |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **$R = 2$** | 91.6±5.8% | **86.0±3.3%** | **86.0±3.3%** | 83.8±5.7% | 17.7 KB | 5.57 µs |
   | **$R = 4$** | 89.5±4.3% | 82.5±5.1% | 83.5±5.5% | **85.1±5.1%** | 27.6 KB | 5.14 µs |
   | **$R = 8$** | 86.7±2.6% | 75.0±4.5% | 84.5±3.7% | **85.5±4.0%** | 47.4 KB | 5.05 µs |
   | **$R = 16$** | 87.0±3.4% | 77.2±5.6% | 85.5±2.2% | **88.0±3.1%** | 86.9 KB | 5.12 µs |
   | **$R = 32$** | 87.0±2.6% | 75.8±5.1% | 84.1±5.4% | **88.0±4.0%** | 166.0 KB | 5.12 µs |

   Causal 6-step parallel read-only bank scoring (`Par6`) recovers **+8.3 to +9.5 pp** over sequential probing at $R \in \{8, 16, 32\}$ while preserving `O(1)` step latency (`5.05–5.57 µs`), beating a true 1-bank learner (with PH genuinely disabled) at $R = 2$ and narrowing the $R = 4..32$ gap to `-1.0..-3.9 pp`.

8. **Axis 5 — Systemic Swarm Scaling ($N = 1..10,000$ Agents, $D = 48$) & 16-Thread Throughput (All 0-Alloc/Step):**
   - `Selective SSM` scales linearly at `15.5 KB/agent` (`61.94 MB @ 4,096`, `151.21 MB @ 10,000`, `6.90 µs`).
   - 16-Thread Multi-Core Throughput ($N = 4,096$ agents): `Cayley-RTRL` reaches **`2.33 M steps/s`** (**`25.3 MB`**), `Online LRU` reaches `2.33 M steps/s` (`39.2 MB`, 1.55× higher RAM), `Selective SSM` reaches `1.37 M steps/s` (`61.9 MB`), and `Supervised GRU` reaches `0.18 M steps/s` (`400.9 MB`) — a **$12.9\times$ throughput advantage** (`15.8×` smaller RAM) for `Cayley-RTRL` over `Supervised GRU`.

---

### 3.7 Step 7: NASA C-MAPSS Aviation Fleet Prognostics, Flight-SEU & Digital Twin Swarm (`bench_step7_nasa_fleet`, `scripts/bench_nasa_external.py`)

Official NASA C-MAPSS turbofan degradation datasets (`FD001–FD004`, standard piecewise-linear $\mathrm{RUL}_{\max}=125$ cap applied symmetrically to train & test targets across all Rust and Python models, strictly causal train-only 6-regime farthest-point K-means normalization with zero test/RUL bits, strict **60D** state parity across all recurrent models, zero dead RL/critic weights, bias-symmetric regression without intercept weight decay, 5 seeds Rust / 3 seeds external PyTorch):

#### Block 1: Streaming RUL (`3-pass`, Frozen Final-Cycle Evaluation) & Anti-Leakage Controls

| Model (`State = 60D`) | `FD001` RMSE / S-Scr / Rec | `FD002` RMSE / S-Scr / Rec | `FD003` RMSE / S-Scr / Rec | `FD004` RMSE / S-Scr / Rec | `FD004` Raw 24D | `FD004` RUL-Shuf | RAM | Lat (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MicroCore PURE 2L+Skip (B0=0, 0% exp)` | **19.51±1.22** / 1,479 / 49.6% | **20.89±0.88** / 3,516 / 60.7% | 20.26±1.40 / 1,491 / 54.0% | 23.33±0.62 / 5,255 / 63.0% | 28.16±1.63 | 46.82 (`PASS`) | **14.6 KB** | 9.6–10.4 |
| `Alg.Sel.Cayley (60D, 0% exp)` | 22.28±2.55 / 2,443 / 40.0% | 24.46±4.19 / 8,517 / 57.0% | 23.94±2.96 / 3,920 / 53.0% | 25.33±2.01 / 5,998 / 66.4% | 33.21±8.11 | 45.22 (`PASS`) | 33.0 KB | 24.6–26.6 |
| `2D Rat. Cayley (60D, 0% exp)` | 23.96±2.66 / 3,123 / 45.6% | 25.32±5.42 / 16,724 / 61.6% | 23.03±2.57 / 2,631 / 56.0% | 25.18±1.81 / 6,248 / 60.8% | **27.91±1.55** | 46.40 (`PASS`) | 22.7 KB | 16.6–17.8 |
| `Deep 2L RTRRL-LRU (60D)` | 20.72±3.81 / 2,686 / 52.0% | 22.58±3.30 / 5,868 / 59.0% | **19.85±0.62** / 1,327 / 62.0% | **23.27±0.69** / 4,115 / 70.2% | 28.03±2.10 | 46.87 (`PASS`) | 25.0 KB | **5.2–5.9** |
| `Selective SSM (60D)` | 22.66±4.46 / 1,723 / 29.6% | 25.74±5.36 / 38,920 / 51.1% | 25.42±5.12 / 26,415 / 53.0% | 24.43±0.87 / 5,111 / 50.9% | 34.98±3.18 | 46.45 (`PASS`) | 40.7 KB | 11.6–12.5 |
| `Online GRU BPTT4 (60D)` | 36.19±11.0 / 51,171 / 64.8% | 31.22±7.15 / 31,616 / 66.2% | 32.61±10.1 / 8,103 / 63.0% | 30.79±4.08 / 23,955 / 49.8% | 36.53±6.94 | 46.51 (`PASS`) | 238.1 KB | 31.6–33.9 |
| `Online MLP H=32 + Adam` | 25.54±3.30 / 5,301 / 72.0% | 23.61±3.90 / 12,360 / 76.4% | 24.99±5.93 / 2,116 / 72.0% | 26.62±6.22 / 78,168 / 59.6% | 29.74±3.61 | 47.00 (`PASS`) | 12.0 KB | 2.0–2.1 |
| *External `PyTorch 2.14.0 GRU-60` (full-seq BPTT)* | *17.29±1.74 / 565 / 90.7%* | *15.57±1.02 / 961 / 95.6%* | *18.98±1.56 / 918 / 76.7%* | *17.95±0.40 / 1,584 / 86.2%* | *25.86±1.14* | *44.94 (`PASS`)* | *Python* | *153* |
| *External `river==0.27.0 ARFRegressor`* | *25.70 / 1,855 / 68.0%* | *28.66 / 45,022 / 11.5%* | *23.23 / 1,432 / 5.0%* | *33.39 / 9,414 / 37.7%* | — | — | *Python* | *915–1188* |
| *External `river==0.27.0 HATR`* | *35.10 / 4,177 / 60.0%* | *30.33 / 5,493 / 91.8%* | *24.45 / 2,335 / 80.0%* | *28.40 / 6,559 / 81.1%* | — | — | *Python* | *332–390* |

*Honest Attribution Note:* `MicroCore PURE 2L+Skip (14.6 KB, 0% exp)` ranks #1 in RMSE among all per-cycle online Rust models on `FD001` (`19.51`) and `FD002` (`20.89`), is statistically tied with `Deep 2L LRU` on `FD003` (`20.26` vs `19.85`) and `FD004` (`23.33` vs `23.27`; beats LRU in 1-pass `23.78` vs `24.02`) at **42% less RAM**, and beats external `river ARF/HATR` at 30–100× lower latency; `RUL-Shuffle` passes for all 7 Rust models + external `PyTorch GRU-60` (`44.94–47.00` RMSE); however, all 1-step online streaming models trail offline-style full-trajectory `PyTorch GRU-60` (`15.57–18.98` RMSE at `153 µs/cyc`), which backpropagates through entire 200+ cycle flights per optimizer step.

#### Block 2 (`Flight SEU`, `test_FD004`, 248 Engines, 3 Seeds) & Block 3 (`Fleet Swarm`, $N = 248 \to 4,096$, 16 Threads)
- **Flight SEU (`Sensor-SEU T30=NaN/+1e30` / `State-SEU Bit-30 / 25 cyc` / `Weight-SEU SRAM / 25 cyc`):**
  - `MicroCore PURE 2L+Skip (60D)`: `Clean 23.01 / Sens 22.99 / State 23.00 / Weight 22.98` RMSE, **`248/248`** finite (`1,692 / 1,692` faults = 1,683 injections + 9 real $>8\sigma$ sensor outliers). `Alg.Sel.Cayley (60D, 0% exp)`: `24.05 / 24.05 / 24.04 / 24.04` RMSE, **`248/248`** finite (`1,683 / 1,683` faults).
  - Every `(+Clamp)` baseline crashes to **`0/248`** finite (`NaN`) under State-SEU & Weight-SEU (`Deep 2L LRU`, `Selective SSM`, `Online GRU BPTT4`; stateless `Online MLP` is `N/A` on State-SEU and `0/248` on Weight-SEU). Every `(+FinGuard)` baseline survives **`248/248`** (`1,683 / 1,683` exact faults; e.g., `Deep 2L LRU +FinGuard`: `22.82 / 22.81 / 22.79 / 22.85` RMSE).
- **Fleet Digital Twin Swarm ($N = 4,096$ online-adapting personal twins, 16 threads, 0-alloc):**
  - `MicroCore PURE 2L+Skip (60D)`: **`58.56 MB`** RAM (**16.3× smaller** than `Online GRU BPTT4`'s `952.36 MB`, **1.7× smaller** than `Deep 2L LRU`'s `99.89 MB`), **`0.91 M cycles/s`** (**3.54×** faster than GRU's `0.26 M/s`; `Selective SSM` uses **`162.64 MB`** at `0.83 M/s`; slower in raw throughput than `Deep 2L LRU`'s `1.84 M/s` due to 3D vs 2D rotor FLOPs; note Block-3 single-thread latency pools `min(N, 64)` active instances). See `assets/nasa_cmapss_4panel.png` and `assets/nasa_fleet_mission_control.gif`.

---

## 4. Independent Leakage Verification, Phase-2 Diagnostic Resolutions & Honest Remaining Limitations (`bench_forensic_audit`)

### 4.1 Zero Future-Leakage & Group-Theory Contrast Verification

Shuffling labels globally (preserving class proportions while destroying feature-label and temporal alignment) collapses every evaluated model — including every Phase-2 model — to chance / majority-class floor:

| Dataset & Model | Original Acc | Shuffled-$y$ Acc | Expected Chance / Majority Floor |
| :--- | :---: | :---: | :---: |
| **ELEC2 (45,312 rows):** `MicroCore+2L-RTRL (raw)` | 88.24% | **52.29%** | 57.55% majority (DOWN) |
| **ELEC2 ($+y_{t-1}$):** `MicroCore+2L-RTRL (+y_{t-1})` | 89.96% | **52.07%** | 57.55% majority |
| **ELEC2 (raw):** `2D Rat. Cayley (0% exp)` | 89.38% | **53.44%** | 57.55% majority |
| **ELEC2 (raw / $+y_{t-1}$):** `Alg.Sel.Cayley (0% exp)` | 90.43% / 92.10% | **53.37% / 53.05%** | 57.55% majority |
| **ELEC2 (raw / $+y_{t-1}$):** `Online LRU-RTRL` | 89.31% / 93.29% | **55.09% / 54.64%** | 57.55% majority |
| **ELEC2 (raw):** `River ARFClassifier (v0.27.0)` | 88.26% | **54.19%** | 57.55% majority |
| **ELEC2:** `No-Change Persistent` | 85.33% | **51.17%** | 51.14% ($p^2 + (1-p)^2$) |
| **Causal Chaos `Lorenz-63` (`60D`, 3-regime, $K=8$):** `MicroCore` / `Deep 2L LRU` | 57.72% / 58.05% | **48.67% / 49.37%** | 50.0% (Causal Prefix Invariance: **6000/6000**) |
| **Causal `Lorenz-96` ($N=16 / 256$, $K=4$):** `Cayley (S=16)` | 71.73% / 62.47% | **50.33% / 48.07%** | 50.0% |
| **Causal `Lorenz-96` ($N=16 / 256$, $K=4$):** `Sup-GRU` | 71.60% / 62.60% | **52.67% / 50.07%** | 50.0% |
| **$A_5 \le \mathrm{SO}(3)$ ($L=6$, 60-class):** `Proto-Metric SO(3)` | 97.5% | **2.50%** | 1.67% ($1/60$, 200 eps) |

**Group-Theory Falsification Control ($S_5 \not\le \mathrm{SO}(3)^M$, `DIAG 4`):** Running the identical zero-oracle `Proto-Metric SO(3)` model on the 120-element symmetric group $S_5$ (which contains odd permutations and has **no** faithful homomorphism into $\mathrm{SO}(3)^M$, trained on $L \le 8$) yields `L=6: 96.5% -> L=12: 80.5% -> L=18: 60.0% -> L=30: 28.0% -> L=50: 8.5%` (with $A_5$ relation error $\lVert R(b)^5 - I \rVert_F$ dropping `0.6637 -> 0.1910`). This confirms that $A_5$'s `92–94%` extrapolation at $L = 30..50$ (`49–57%` at $L = 500$) arises genuinely from discovering the faithful $\mathrm{SO}(3)$ representation — and fails exactly where group theory predicts it must fail.

### 4.2 Phase-2 Root-Cause Resolutions vs Remaining Open Limitations

| Diagnosed Failure Axis | Phase-1 Baseline | Phase-2 Zero-Oracle Algebraic Fix | Measured Outcome & Remaining Limitation |
| :--- | :--- | :--- | :--- |
| **1. $A_5 \le \mathrm{SO}(3)$ Extrapolation ($L=30..500$)** | Linear readout: `3.0%` at $L=30$, $\lVert R(b)^5 - I \rVert_F = 0.996$ | Task-agnostic **Proto-Metric $\mathrm{SO}(3)$** (`rational_probs_p4_into` + intra-class center-pull, 0% `exp`, 0 group oracle) | **Resolved (with variance):** $\lVert R(b)^5 - I \rVert_F$ drops **5.7×** (`0.996 -> 0.175`); Suite 1 `L=30` jumps `3.0% -> 74.3±28.3%` (`M=4`, `4/10` seeds $\ge 95\%$, max `100%`) and Axis 3A (10 seeds) sustains `93.3±10.4%` ($L=30$), `79.3±22.0%` ($L=200$), `49.0–56.8%` ($L=500$). *Open:* non-convex seed variance (`±10–44%`) and non-embeddability of $S_5 \not\le \mathrm{SO}(3)^M$. |
| **2. Axis 3B `RepeatPrevious` ($K=2..24$)** | 3D slow `band=2`: `60.9%` ($K=4$), `26.7%` ($K=8$) vs `Sel-SSM 96.8% / 69.9%` | `band=1` fix + **`AlgebraicSelectiveCayley` (2D Rational & Selective, 36D, `4.9 KB`, 0% `exp`)** | **Fully Resolved:** `2D Rat. Cayley` reaches `99.7% / 85.1% / 66.2% / 53.1% / 36.6%` ($K=4..24$), beating transcendental `Selective SSM` at every delay by up to **+15.2 pp**; `Alg.Sel.Cayley` also beats `Sel-SSM` at every delay (`98.9%..33.5%`). |
| **3. Real `ELEC2` (Raw & $+y_{t-1}$)** | `MicroCore (PH=3.6)`: `89.5%` raw / `90.7%` $+y_{t-1}$ | Volatility-calibrated `PH=8` + **`Alg.Sel.Cayley (0% exp)`** | **Mostly Resolved:** `MicroCore (PH=8)` reaches **`91.5%`** raw (**+2.2 pp** over `LRU` `89.3%`, **+3.2 pp** over `river ARF` `88.26%`, SEU-Safe = YES); `Alg.Sel.Cayley` reaches **`92.0%`** on $+y_{t-1}$ (SEU-Safe = YES). *Open:* `-1.4 pp` behind transcendental Adam `Online LRU-RTRL` (`93.4%`, SEU-Safe = NO) on $+y_{t-1}$. |
| **4. Axis 4B Continual Regimes ($R=2..32$)** | `Core(Seq)`: `75.0–77.2%` at $R=8..32$ vs `1-Bank 85.5–88.0%` | **Causal 6-step parallel read-only bank scoring (`Par6`)** | **Mostly Resolved:** Recovers **+8.3–9.5 pp** (`84.5% / 85.5% / 84.1%` at $R=8/16/32$) in `O(1)` step latency (`5.05–5.57 µs`), beating `1-Bank` at $R=2$ (`86.0%` vs `83.8%`). *Open:* `-1.0` to `-3.9 pp` below true 1-Bank on fast linear hyperplanes at $R=4..32$. |
| **5. `T-Maze` & `Majority Corridor` without `novelty_gate`** | `MicroCore (ng=0.0)`: `49.0%` ($L=5$), `49.8%` ($L=15$), `48.0%` (Maj. $L=20$) | **`Alg.Sel.Cayley` (RL, `ng=0.0`, 0% `exp`, `5.6 KB`)** | **Partial / Honest Mixed:** Gains **+16.1 pp** at T-Maze $L=5$ (`65.1%`, Ret `66.8%`, beating `RTRRL-LRU` `56.6%` and `GRU` Ret `45.8%`) and leads all `ng=0.0` models at $L=15$ (`53.8%`), **but does not solve high-noise $L=15$ T-Maze or Majority Corridor $L=20$ (`48.9%`)**. |

**Additional Unchanged Architectural Boundaries:**
- **Strictly Causal 1-Step `Lorenz-63 K=8` (`56.1–59.4%` in Suite 3B; `53.9–55.2%` in Axis 1B-3; $\kappa_T < 0$):** Under strictly causal delayed-label supervision ($s = t - 8$, `6000/6000` invariant to future `NaN`) and non-mutating `&self` rollouts (`predict_vec_k_ahead_readonly`), Lorenz-63's long lobe sign persistence (`73.92%` at lag 8) causes single-pass `win_len=1` online models (`MicroCore`, `Deep 2L LRU`, `Sel-SSM`, `Per-Step GRU`, `1L LRU`) to trail persistence (`KappaT -0.452` to `-0.568`; prior horizon-overlap `79–90%` figures are retracted). On multi-dimensional causal `Lorenz-96` (`Axis 2C` & `Axis 4A`), `Cayley-RTRL` cleanly beats `Online GRU` (`64.8–66.3%` vs `59.9%` in `Axis 2C`; `70.7–78.3%` vs `66.1–74.3%` for $d_{\text{in}} \ge 16$ in `Axis 4A`).
- **Zero-Shot `UnseenHoldout` (`0.0–0.3%`, `bench_step1`):** FNV-1a token hashing maps disjoint unseen words to orthogonal random hash slots; without lexical overlap or shared co-occurrence, zero-shot semantic transfer is information-theoretically impossible.
- **i.i.d. Static Tabular Drift (`SEA`, `STAGGER`, `Rotating Hyperplane`):** Fixed random `SpinorEncoder` + linear Delta-Rule (`rtrl_sectors = 0`) still trails a trainable 2-layer ReLU `OnlineMlpAdam` (`-1.1` to `-4.7 pp`).
- **Hierarchical `Dyck-2` Bracket Stack (`72.9%` in v0.4.0; lifted to `86.9%` in v0.5.0 `UnifiedCayleyCore`):** In `v0.5.0`, `UnifiedCayleyCore` reaches **`86.9%`** (`87.8%` at depth $\ge 3$) under `B3 One-Config` (`B1 Base` already achieves `87.2%` / `88.4%` via decoupled Master-Equation gain, Band RMSNorm, mixed `16×2D + 8×3D` rotors, and the causal `dx_t` channel, while `B2 +Select+LocalZ` is `86.1%`, confirming the lift stems from the `B1` backbone rather than $z_{t,k}(u_{t-1})$). *Floor Note:* because 50.0% of all tokens (and 55.65% at depth $\ge 3$) are push steps whose target matches the current open-bracket type, a memoryless 0-step baseline already scores `71.8%` overall (`77.8%` at depth $\ge 3$).
- **SEU Resilience Attribution:** Hardware bit-flip survival in floating-point recurrent networks requires explicit non-finite/bound scrubbing (`scrub_state_seu`/`scrub_weight_seu` in `MicroContinualCore`/`AlgebraicSelectiveCayley`, or `+FinGuard` on baselines) alongside bounded rational dynamics.

---

## 5. MicroContinualCore v0.5.0: Parity Bridge, Unified One-Config, No-FPU `Q8.24`, Adaptive $\mathrm{O}(d)$ Ladder & Prime-Field Benchmarks

Every `v0.5.0` kernel (`src/algebra.rs`, `src/unified.rs`, `src/fixed_point.rs` *(integer core)*, `src/adaptive_od.rs`, and `NonAbelianO4Rtrl` in `src/rtrl.rs`) obeys strict `#[axiom_zero]` compilation with compile-time transcendental (`[E012]`) **and `.sqrt()` (`[E013]`, 20/20 `compile_fail` doctests)** bans, passes `scripts/audit_v050_invariants.py` (`0` forbidden math/panic calls across all 10 core modules), passes **0-heap-allocation** runtime verification for both `UnifiedCayleyCore` and `AdaptiveOrthogonalRtrl` (`tests/zero_alloc_unified.rs`), and extends constructive `proofs/MicroContinualCoreProofs.lean` from **49** to **68** 0-axiom theorems (`step116`–`step134`, zero `propext`/`Quot.sound`/`sorry`):

1. **Non-Abelian $\mathrm{O}(4)\hookrightarrow\mathrm{SO}(5)$ Parity Bridge (`NonAbelianO4Rtrl`, `bench_step8_v050 --suite a`):**
   - Four-Householder $\mathrm{SO}(5)$ cascades ($H_3(u_3)\cdots H_0(u_0)$ with $u_3 = ((2-\beta)v_3, \beta)$ initialized at the symmetric watershed $\beta = 1.00$, continuously spanning $\det=+1$ at $\beta=0$ and $\det=-1$ at $\beta=2$ with $\|u_3\|^2 = 2(\beta-1)^2 + 2 \ge 2$) overcome $S_5 \not\le \mathrm{SO}(3)^M$ (`v0.4.0`: `14.5%` @ $L=30$, `1.6%` @ $L=100..500$) without task or group oracles.
   - Prototype-mode memory layout (`62.7 KB` for $S_5$ `M=3`, or `45.1 KB` with `Q1.14` `i16` exported prototypes, `step132`), paired with lazy dirty-class reprojection and fused `5×5` sensitivity transport. Across 10 seeds ($L_{\text{train}} \in 1..=10$): `99.5±1.4%` ($L=6$), `96.8±8.1%` ($L=12$), `87.5±25.5%` ($L=30$), `77.2±33.2%` ($L=100$), `67.9±34.7%` ($L=250$), `54.0±39.7%` ($L=500$) (Track 2 Unitary $S_5$: **`99.3% → 86.3% → 78.6% → 62.8%`**); oracle-free parity gap `odd_beta=1.788±0.617` vs `even_beta=0.162±0.502`; Bit-30 SEU @ $L=100$ = `71.9±32.7%` (`any_nan=false`); `Label-Shuffle` = `0.7–1.4%`. On $A_5$, `NonAbelianO4Rtrl M=3` (`43.2 KB`) reaches **`100.0% → 99.9% → 98.0% → 92.8±8.7%`** @ $L=500$, while `SO(3)+Pillar2 v0.5.0` (`26.8 KB`) lifts $L=500$ from `23.6% -> 59.1±38.2%` (`100.0% / 99.3% / 91.0%` at $L=6,30,100$).

2. **Unified Continual Engine (`UnifiedCayleyCore`, `src/unified.rs`, `tests/zero_alloc_unified.rs`):**
   - Ablation ladder `B1 -> B2 -> B3 One-Config`: combines BIBO Master Equation (`g_in = Δ/(1 + 0.5Δ)`), mixed `16×2D + 8×3D` bands (`shared_backbone` in `slots[0]` with lightweight banks `1..3`, `use_band0=false` in `B3 One-Config` vs `true` in `B1`/`B2`), selectivity $\beta_k$, local feedback $q_{\text{fb}} \cdot u_{t-1}$, 2-step Newton RMSNorm, 4-scalar per-band rational IDBD, damped RMSProp/NLMS readouts, Bartlett-adjusted Page-Hinkley, and 4-slot Probe-Before-Allocate recall with **0 heap allocations** and **`6000/6000`** Causal Prefix Invariance (`34.6 KB` on `ELEC2`, `26.2 KB` on `RepeatPrev`).
   - Under a **single `One-Config`** hyperparameter preset (`B3`): `NASA FD001/FD004 = 23.89 / 26.94` (`SEU 26.15`, `EW-Rec 53.0%`, `any_nan=false`, `RUL-Shuffle 40.83`; note `inject_weight_bit30_seu` targets `b1_alpha`/`b2_in_w`/`actor_w` rather than `critic_w`), zero-gate `T-Maze` (`L=5, noise=±0.06`: **`98.1% / Ret 98.5%`**; `L=15, noise=±0.35`: **`94.9% / Ret 97.2%`**, **zero `novelty_gate` or norm threshold**), `ELEC2 = 84.96%` (`+y_{t-1} 85.24%`, `Shuffled 55.61%`), `CartPole 2D/+dx = 64.2 (Ev 79.1/86.3) / 91.0 (Ev 124.0/89.0)`, `RepeatPrev K=4/8/16/24 = 76.8% / 58.0% / 33.1% / 27.4%`, `Dyck-2 = 86.9%` (`Depth>=3: 87.8%`, memoryless floor `71.8% / 77.8%`), `Waves ABC/ZS/Flip/Ret12 = 90.0% / 89.7% / 89.2% / 72.3%`. Crucially, `T-Maze L=15` is already solved in `B1 Base` (`94.2%`, with `selectivity=false, local_feedback=false`) via decoupled Master-Equation gain ($g_{\text{in}} = 2/3$ instead of LRU's $\sqrt{1-\lambda^2}$) + uncapped decay ($\lambda = 0.9983$) + per-band RMSNorm, while `B3` Bartlett PH bank switching raises $A \to B \to A$ retention (`84.2% -> 97.2%` at $L=15$, `66.0% -> 98.5%` at $L=5$).
   - *Honest Price of Universality & Remaining Limitations:* While `One-Config` delivers strong cross-domain generality in `26–35 KB` (notably `Dyck-2 86.9%`, `Waves ZS 89.7%`, `NASA 23.89/26.94`, and zero-gate `T-Maze L=15 94.9%/Ret 97.2%`), it still trails specialized `v0.4.1` task configurations on `ELEC2` (`84.96%` vs `91.5%`), `NASA C-MAPSS` (`23.89 / 26.94` vs `19.51 / 23.33` RMSE), `CartPole 2D/+dx` (`64.2 / 91.0` vs `117.6 / 187.4`), and `RepeatPrev K=8` (`58.0%` vs `85.1%`). Furthermore, without an episodic `KerrKernelBank`, pure continuous A2C leaves `HardPOMDP v2` Cloze near chance (`0.2–0.9%`).

3. **Zero-FPU Fixed-Point Core `Q8.24` / `Q39.24` (`src/fixed_point.rs`):**
   - `Q8_24(i32)` paired with 64-bit `Q39_24(i64)` Welford/PH accumulators (`no 128.0 cap`), precomputed `lc_cache`/`ls_cache` (`1.68–2.05 µs/step` on `FD001`), normalized integer 3-step Newton `q8_24_inv_sqrt` (`max_rel_err=2.021e-4` over `1/16000..1e6`), and a non-degenerate 4-Householder $\mathrm{SO}(5)$ `FixedO4Rotor` (`step134`, 10k-step drift at watershed $\beta = 1.0$: `unnorm = 4.687e-3 | renorm = 0.000e0`). Produces deterministic 64-bit FNV-1a integer digests identical across default release and `--features strict_deterministic` builds on Windows `x86_64` (`0x38030f12b5509866`, `0xe89e5db12b6719d2` on `ELEC2 74.65±0.22%`, `0x614d2e87b5a2d524` on `FD001 27.20±4.65`, `0x285502bbee2b296d` on amplitude `125..175` stress). *Scope note:* `--features strict_deterministic` disables `x86_64` AVX2+FMA on the `f32` path, while Suite C's `Q8.24`/`Q39.24` kernels are pure integer and never invoke FPU/SIMD; independent cross-architecture verification (e.g., `--target wasm32-wasip1` in `wasmtime` against the same 4 FNV-1a digests) remains an open next step.

4. **Adaptive $\mathrm{O}(d)\hookrightarrow\mathrm{SO}(7)$ Dimensional Ladder (`AdaptiveOrthogonalRtrl`, `src/adaptive_od.rs`):**
   - Multi-column orthonormal frame (`4` spatial probes + parity probe) eliminating $\mathrm{SO}(d-1)$ stabilizer collisions, unitary two-step parity rotation $R_v(p)^2$ (`lr_par = 0.35 * lr_rot`), zero-alloc stack rollout in `predict_k_ahead_readonly`, fused `GivensParityOp` (`step133`), `Q1.14` (`i16`) 2× prototype deployment (`step132`), isometric `d -> d+1` upgrade (`<1e-6` prob drift), and 2-timescale shuffle-immune plateau escalation (`fast_ema`/`slow_ema` + 5-sigma $Z^2$):
   - Demonstrates autonomous rank escalation without false triggers (`Label-Shuffle 2.00±0.00 -> C_5 2.20±0.63 -> A_5 4.80±1.32 -> S_5 5.80±0.42 -> S_6 6.00±0.00`, `0` false escalations on `Label-Shuffle`, `0.5–1.2%` chance): `C_5` (`15.3 KB`) achieves `97.2% -> 88.8% @ L=500`; `A_5` (`44.8 KB`) achieves `78.8% -> 21.4%`; `S_5` (`63.1 KB`) achieves `81.3% @ L=6 -> 11.8% @ L=30 -> 2.8% @ L=500`; and `S_6` (`720` classes, `48k` eps, `245.9 KB`, `min_step_visits=33`) captures **`77.2±18.0%` @ $L=6$** (`25.8±19.7%` @ $L=12$, vs `0.14%` chance), collapsing at long horizons (`0.7% @ L=30 -> 0.1% @ L=500`).
   - *Honest Interpretation of the Adaptive Ladder:* Two limitations remain: (a) $A_5$ and $S_5$ slightly over-escalate beyond their minimal faithful dimensions $d = 3, 4$ (to mean `4.80` and `5.80`), and (b) on long-horizon extrapolation ($L = 30..500$), self-escalating Givens towers substantially trail fixed-architecture `NonAbelianO4Rtrl` (on $S_5$: `11.8%` vs `87.5%` at $L=30$, and `2.8%` vs `54.0–62.8%` at $L=500$; on $S_6$: `0.7% -> 0.1%`) because late-stage dimension transitions consume early annealing budget.

5. **Prime-Field Modular Arithmetic ($\mathbb{F}_{997}$ & $\mathbb{F}_{9973}$, `bench_step9_prime_arith`, `v0.4.0` vs `v0.4.1` vs `v0.5.0`):**
   - Strictly zero-oracle (`0% sin/cos/Fourier`, `0% mod p` features), disjoint 80/20 holdout evaluation across `Add` ($(a+b)\bmod p$), `Mul` ($(a\cdot b)\bmod p$), `PowG` ($g^k\bmod p$, programmatically verified smallest primitive roots $g=7$ for $p=997$ and $g=11$ for $p=9973$), `PowAB` ($a^b\bmod p$), and `DLog` ($\log_g(x)\bmod (p-1)$) over 5 seeds:
   - *Bit-serial streaming (`LSB -> MSB`, $B=10$ / $14$ bits; 6D step vector includes normalized `(a/p, b/p)` alongside current bits):* On `Add (a+b) mod p`, input-dependent bilinear rotations (`v0.4.1 NonAbelian SO(3)`, `10.7 KB`) break the XOR carry/wrap barrier (**`74.39±1.05%`** on $\mathbb{F}_{997}$ [`Shuf 49.1%`], **`71.35±1.31%`** on $\mathbb{F}_{9973}$ [`Shuf 53.2%`], `Bit-0 72.87% / 75.60%`, beating both the zero-carry floor `69.3% / 65.5%` and stateless `OnlineMlpAdam H=32` `54.23% / 54.65%`), outperforming `v0.4.1 MicroCore PURE 2L` (`56.79% / 59.98%`), `v0.5.0 NonAbelian O(4) M=1` (`56.03% / 53.12%`, `Shuf 48.3% / 52.7%`), and `v0.4.0 Alg.Sel.Cayley 2D` (`6.6 KB`, `52.33% / 55.57%`), whereas additive-input linear-readout cores (`Unified One-Config`, `Fixed Q8.24`) remain at the bit-majority floor (`50.2–53.5%`; note $\mathbb{F}_{9973}$ has a `53.87%` per-bit majority floor since bit 13 is `82.14%` zero).
   - *Honest Cryptographic & Modular-Folding Wall (`Mul`, `PowG`, `PowAB`, `DLog`):* Across both $\mathbb{F}_{997}$ and $\mathbb{F}_{9973}$, every single model (`v0.4.0`, `v0.4.1`, `v0.5.0`, `Q8.24`, `OnlineMlpAdam`) sits strictly at the chance / majority / `Label-Shuffle` floor (`49.0–52.0%` on $\mathbb{F}_{997}$, `50.8–54.2%` on $\mathbb{F}_{9973}$; direct 16-feature residue regression RMSE `0.2865–0.3595` vs uniform $\sigma = 1/\sqrt{12} = 0.2887$; Bit-30 SEU `any_nan=false`), confirming zero oracle leakage or hidden shortcuts.
   - *Dynamic Order-12 Multiplicative Subgroup ($\langle 906 \rangle \le \mathbb{F}_{997}^\times$ & $\langle 1942 \rangle \le \mathbb{F}_{9973}^\times$, isomorphic to $C_{12}$ under `[1,0]/[0,1]` generator actions, distinct per-prime RNG seeds, train $L \in 1..=8 \to L=6,30,100,500$):* Clear generational progression across architectures: `v0.4.0 Alg.Sel.Cayley 2D` (`7.1 KB`: `69.6% → 9.6%` / `57.1% → 7.5%` at $L=6 \to 30$) $\to$ `v0.5.0 SO(3)+Pillar2 M=3` (`6.5 KB`: `96.7% → 39.6%` / `97.5% → 45.4%`) $\to$ **`v0.5.0 NonAbelianO4Rtrl M=2` (`11.1 KB`: `100.0±0.0% → 68.3±34.5%` on $\mathbb{F}_{997}$ seeds; `99.6±0.8% → 90.0±12.9% → 36.7±30.7%` on $\mathbb{F}_{9973}$ seeds)**, with **100% exact `Q1.14` (`i16`) deployment parity** (`9.9 KB`, `Label-Shuffle = 7.1–13.3%`).

---

## 6. MicroContinualCore v0.5.1: Forensic-Sanitized Algebraic Upgrades, Decoupled Leave-One-Out Filtering, Blind OOD Group Verification & `wasm32-wasip1` Determinism

Guided by the bottlenecks diagnosed in `v0.5.0` (`ROADMAP_v0.5.1.md`) and subjected to a full post-implementation scientific forensic audit, **`v0.5.1`** introduces four new constructive 0-axiom Lean 4 proofs (`step135`–`step138`, total **72/72**, `0 axioms`), five new finite-difference & SEU unit tests (**46/46** passing under both default and `--features strict_deterministic`), verified **0 heap allocations** on hot paths across default, legacy `v0.5.0`, and optional `P2+P3` configurations (`tests/zero_alloc_unified.rs`), strict decoupled leave-one-out pruning of non-contributing primitives, blind out-of-distribution (OOD) group tests, and true **cross-architecture `wasm32-wasip1` determinism** for `Suite C`.

![v0.5.1 Orbits, O(4)->SO(5) Watershed & Rational Primitives](assets/v051_o4_orbits_and_watershed.png)

### 6.1 UnifiedCayleyCore Clean `One-Config` & Strict Decoupled Leave-One-Out Pruning (`src/algebra.rs`, `src/unified.rs`)

An internal forensic audit of our first `v0.5.1` draft exposed two methodological defects that were completely sanitized before release: (i) `enable_lyap_lk` had bundled auxiliary behaviors (the smooth sub-unit variance floor, shared actor RMS accumulator, binary IDBD `c==0` fix, and a `b == 4` regression damping branch), obscuring true attribution; and (ii) in strict decoupled leave-one-out testing, `P2` and `P3` failed `ROADMAP_v0.5.1.md`'s mandatory keep-rule.

We therefore **decoupled every flag in `UnifiedCayleyConfig`** (`use_band0`, `enable_smooth_var_norm`, `enable_shared_actor_rms`, `enable_idbd_binary_fix`, `enable_j_xor`, `enable_bank_rotor_adapter`, `enable_finsler_diode`, `enable_lyap_lk`), removed the `b == 4` regression scaling heuristic, and **strictly disabled `P2` and `P3` in default `UnifiedCayleyConfig::one_config()`**. The clean default `One-Config` retains strictly the four empirically verified mechanisms:
1. **4-Sector Frozen `Band 0` (`use_band0 = true`, `b0_sectors = 4`, `12D`):** Compact multi-timescale $\mathrm{SO}(3)$ reservoir stabilizing continuous degradation (`NASA C-MAPSS`) and short-horizon RL working memory (`RepeatPrev K=8`).
2. **Smooth Sub-Unit Variance Floor (`enable_smooth_var_norm = true`, `var + 0.0035`, `0 B` RAM):** In `v0.5.0`, causal Welford standardization used `var + 1.0`, compressing sub-unit sensors (e.g., `ELEC2` features in `[0, 1]` with variance `~0.01–0.08`) by `~10×`. Lowering the regularization floor to `0.0035` preserves sub-unit SNR with a strictly bounded denominator (Lean 4 `step122`/`step129`) — transparently attributed here as input normalization rather than a recurrent module.
3. **P1 — Symplectic `J`-XOR (`symplectic_j_xor_2d`) + `cross_3d_pair` + 2nd Moment (`enable_j_xor = true`, `step135`, `16D` Band 4):** Antisymmetric pairwise interaction $\Omega_{\text{XOR}}(u,v) = u \odot \sigma_{\text{rat}}(Jv) - v \odot \sigma_{\text{rat}}(Ju)$ ($\sigma_{\text{rat}}(z) = z \cdot \mathrm{inv\_sqrt\_newton}(1+z^2)$), pairwise `Band 2` 3D cross-products, and squared-envelope 2nd-moment channels with exact chain-rule transport into RTRL traces.
4. **P4 — Lyapunov Backbone Gate + Rational Liebel–Koerner Balance (`enable_lyap_lk = true`, `step138`):** Strictly positive rational channel weights $w(s) = \mathrm{clamp}(1.25 / (1 + s^2), w_{\min}, w_{\max})$ with barrier $\frac{1}{2}\lambda_{\text{bar}} s^2$ (exact `5/4` scaling synced between `src/algebra.rs:825` and `step138`) plus monotonic backbone spike damping $g_{\text{Lyap}} = \frac{1}{1 + \kappa \max(0, e_t^2/(\sigma_{\text{ema}}^2 + \varepsilon) - \tau)}$ during regime transitions. (`enable_idbd_binary_fix = true` fixes a binary-classification `c==0` gradient asymmetry; `enable_shared_actor_rms = false`; `inject_weight_bit30_seu` now symmetrically covers `critic_w`.)
5. **Formally Verified Optional Primitives Filtered OFF by LOO (`P2` `step136`, `P3` `step137`):** `160 B/bank` orthogonal geodesic rotor adapters (`P2`, `enable_bank_rotor_adapter = false`) and the normalized Finsler-Randers causal diode contrast $c(v, \delta) = \frac{\tau(+\delta) - \tau(-\delta)}{\tau(+\delta) + \tau(-\delta)} = \frac{\langle \beta(v), \delta \rangle}{\sqrt{\|\delta\|^2 + \mu_0^2}} \in (-1, 1)$ (`P3`, `enable_finsler_diode = false`) remain compiled, Lean-proven, FD-tested, SEU-tested, and 0-alloc-verified in `src/algebra.rs`/`src/unified.rs`, but are excluded from default `one_config()` per the table below.

#### Table 6.1A: Decoupled Leave-One-Out Ablation (3–5 Seeds, Explaining Why `P2` & `P3` Were Filtered Out)

| Configuration (`UnifiedCayleyConfig`) | `ELEC2` Raw | `CartPole 2D` | `RepeatPrev K=8` | `Add mod 997` | RAM (`ELEC2` / `RPrev`) | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0.5.0 B3 Base` (`one_config_v050`) | `85.07%` | `60.5 st` | `58.3%` | `51.94%` | `32.2 / 26.4 KB` | Baseline |
| **`v0.5.1 CLEAN One-Config`** (`Band0 + smooth_var + idbd_fix + P1 + P4`) | **`89.27%`** | **`131.1 st`** | **`68.0%`** | **`61.53%`** | **`35.6 / 31.6 KB`** | **Shipped default (`≤32 KB` RP)** |
| `  - Band0(4)` (`use_band0 = false`) | `89.35%` (`+0.08`) | `130.7 st` (`-0.4`) | `66.3%` (`-1.7`) | `65.31%` (`+3.78`) | `33.9 / 29.3 KB` | Keep: `+1.7 pp` RP, stabilizes NASA (`-2.7..3.3` RMSE w/o) |
| `  - smooth_var_norm` (`var + 1.0`) | **`85.72%` (`-3.55`)** | `140.7 st` (`+9.6`) | `63.8%` (`-4.2`) | `58.14%` (`-3.39`) | `35.6 / 31.6 KB` | Keep (honestly attributed): main `ELEC2` & SNR driver |
| `  - idbd_binary_fix` | `89.29%` (`+0.02`) | `131.1 st` (`0.0`) | `68.0%` (`0.0`) | `63.89%` (`+2.36`) | `35.6 / 31.6 KB` | Keep: algebraic binary-class symmetry fix |
| `  - P1 (J-XOR)` (`enable_j_xor = false`) | `89.28%` (`+0.01`) | **`69.5 st` (`-61.6`)** | `66.2%` (`-1.8`) | **`51.73%` (`-9.80`)** | `33.8 / 28.8 KB` | **Keep: huge `CP-2D` & `Add mod 997` engine** |
| `  - P4 (Lyap/LK)` (`enable_lyap_lk = false`) | `89.59%` (`+0.32`) | `142.8 st` (`+11.7`) | **`63.2%` (`-4.8`)** | `60.84%` (`-0.69`) | `35.6 / 31.6 KB` | **Keep: `+4.8 pp` RP & stabilizes `FD004` (`-2.8` RMSE w/o)** |
| `  + P2 (Adapter, optional)` | `89.27%` (`0.00!`) | `136.4 st` (`+5.3`) | `68.0%` (`0.00!`) | `61.53%` (`0.00!`) | `36.8 / 32.9 KB` | **FILTERED OFF:** dead on 1-bank tasks, `>32 KB` RP cap |
| `  + P3 (Finsler, optional)` | `89.50%` (`+0.23`) | `135.4 st` (`+4.3`) | **`64.3%` (`-3.7`)** | `67.62%` (`+6.09`) | `37.0 / 33.1 KB` | **FILTERED OFF:** hurts `RPrev K=8`, `>32 KB` RP cap |

#### Table 6.1B: Full Multi-Seed Suite B, Step 9 & Step 2 Evaluation (`Clean v0.5.1 One-Config`, ONE Preset!)

| Benchmark (`One-Config B3`, ONE preset!) | `v0.5.0 B3` | **`Clean v0.5.1 One-Config`** | Delta vs `v0.5.0` | Anti-Leakage / SEU / RAM Contract |
| :--- | :---: | :---: | :---: | :--- |
| **`ELEC2` Raw (45,312 rows, 5 seeds)** | `84.96%` | **`89.36%`** | **`+4.40 pp`** | `Shuf = 54.48±0.17%`, **`RAM = 35.6 KB ≤ 40 KB`** |
| **`ELEC2` `+y_{t-1}` (45,312 rows, 5 seeds)** | `85.24%` | **`89.75±0.50%`** | **`+4.51 pp`** | **`RAM = 38.2 KB ≤ 40 KB`**, `0` allocs, `6000/6000` Causal Prefix |
| **`CartPole 2D` Train / Frozen Ev(S/R)** | `64.2 (79.1 / 86.3)` | **`135.4 (176.0 / 161.2)`** | **`+71.2` (`+96.9/+74.9`)** | A→B→A actuator flip, 10 seeds (`P1 J-XOR` driven) |
| **`CartPole +dx` Train / Frozen Ev(S/R)** | `91.0 (124.0 / 89.0)` | **`123.8 (163.7 / 94.4)`** | **`+32.8` (`+39.7/+5.4`)** | A→B→A actuator flip, 10 seeds |
| **`RepeatPrev` `K=4 / 8 / 16 / 24` (RL)** | `76.8 / 58.0 / 33.1 / 27.4%` | **`77.8 / 64.6 / 40.3 / 31.0%`** | **`+6.6 / +7.2 / +3.6 pp`** | **`RAM = 31.6 KB ≤ 32 KB`**, 10 seeds |
| **`Dyck-2` All / `Depth >= 3`** | `86.9% / 87.8%` | **`87.8% / 88.5%`** | **`+0.9 / +0.7 pp`** | `Dyck-2 Shuf = 33.1%` (chance `33.3%`) |
| **`Waves` ABC / ZS / Flip / Ret12** | `90.0 / 89.7 / 89.2 / 72.3%` | **`90.5 / 90.8 / 89.7 / 75.7%`** | **`+0.5 / +1.1 / +0.5 / +3.4 pp`** | 10 seeds, A→B→A flip retention |
| **`T-Maze` `L=15` (±0.35, 0 gate) / `L=5`** | `94.9/97.2%` / `98.1/98.5%` | **`93.6/93.5%`** / **`97.8/99.2%`** | `-1.3 pp` (still `>93%`) | **0 `novelty_gate`**, sparse reward, 10 seeds |
| **Bit-Serial `Add mod 997 / 9973`** (`Step 9`) | `53.0% / 53.5%` | **`65.67±3.12% / 57.05±4.42%`** | **`+12.7 / +3.6 pp`** | `Shuf = 48.5% / 52.4%`, **`RAM = 30.3 KB ≤ 40 KB`** (`Mul/Pow/DLog` at chance) |
| **`NASA C-MAPSS` `FD001 / FD004` (3-pass)** | `23.89 / 26.94` | **`24.46 / 28.90`** | `+0.57 / +1.96` cyc | `FD004 SEU = 27.26±1.35` (`EW-Rec 49.6%, any_nan=false`), `RUL-Shuf = 41.27±0.97` |
| **Step 2 Streams (`STAGGER / SEA / Hyp / RBF`)** | `91.6 / 81.4 / 77.6 / 91.4%` | **`93.4 / 80.8 / 77.2 / 91.1%`** | **`+1.8`** / `-0.6 / -0.4 / -0.3 pp` | 10 seeds, 1-pass Test-then-Train, SEU-Safe = YES |

*Honest Remaining Limits:* Disabling `P2`/`P3` and removing the `b == 4` regression scaling hack produces a strictly cleaner, leaner (`30.3–38.2 KB`) universal preset that actually **improves** `Add mod 997` (`65.67%`), `Waves` (`90.8% ZS / 75.7% Ret12`), `RepeatPrev K=4/24` (`77.8% / 31.0%`), and `ELEC2 +y_{t-1}` (`89.75%`), while honestly conceding `+0.57 / +1.96` cycles on `NASA FD001/FD004` (`24.46 / 28.90`, well short of the `<21.5/24.5` stretch target; specialized `v0.4.1 MicroCore PURE 2L+Skip` at `19.51 / 23.33` in `14.6 KB` remains the C-MAPSS leader), `-0.3..-0.6 pp` on `SEA`/`Hyperplane`/`RBF` (`OnlineMlpAdam` still leads static tabular streams), and `0.0–1.0%` on `HardPOMDP v2` Cloze without `KerrKernelBank`.

![v0.5.1 UnifiedCayleyCore One-Config Ablation Ladder](assets/v051_unified_ablation_ladder.png)

### 6.2 Adaptive $\mathrm{O}(d)\hookrightarrow\mathrm{SO}(7)$ Placebo-Free Calibration, Blind OOD Groups & `24k` Clock-Runout Check (`P5`, `src/adaptive_od.rs`)

Root-cause ablation of `v0.5.0`'s `AdaptiveOrthogonalRtrl` — followed by our forensic ablation of the first `v0.5.1` draft — established two key findings:
1. `v0.5.0`'s `80×` overly aggressive parity penalty (`lambda_par = 0.8` at `ep = 200`) snapped $A_5$'s even generators into $\det = -1$ before 3D convergence, forcing spurious escalation to `d = 4.80`.
2. In our initial `v0.5.1` draft, the `lambda_delta_rank` penalty proved to be a **placebo** (`0.0` gain on `A_5`, and removing it improved `S_5`). We therefore **deleted `lambda_delta_rank` and `plane_anchor`** completely (`S_6` RAM drops `247.1 → 246.6 KB`), and name the real working mechanism honestly: **3-Tier Anchor/Warmup LR + Shell Utilization + 2-Block Plateau/Climbing Gating + Smooth `center_ramp` + CE/Center-Pull + Momentum `m_theta`**:
   - **3-tier anchor/warmup LR:** `0.55×` old / `2.20×` new planes for `<400` eps, `0.85×` / `1.35×` for `<1200` eps;
   - **Shell-utilization & plateau/climbing gating:** `current_shell_utilization()` blocks escalation while newly unlocked planes are idle; `still_climbing = fast_ema > slow_ema + 0.015` prevents upgrading while loss is still actively dropping; `need_streak = 2` in `d = 2` guards against single-block noise kickouts;
   - **CE prototype separation + smooth `center_ramp` (`eps_in_dim / 400` for `d >= 3`, `0` for `d <= 2`) + momentum `m_theta`**, paired with gentle parity ramp for `d >= 3` while keeping `d <= 2` strictly `O(2)`.

#### Table 6.2A: Suite D Core Ladder (10 Seeds, Zero Heap Allocs)

| Group (`Suite D`, 10 seeds) | `d_min` | `v0.5.0` Final `d` | **`Clean v0.5.1 P5` Final `d`** | RAM | `v0.5.0` `[L=6, 12, 30, 100, 250, 500]` | **`Clean v0.5.1 P5` `[L=6, 12, 30, 100, 250, 500]`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Label-Shuffle` Control** | `2` | `2.00±0.00` | **`2.00±0.00 [2..2]`** | `63.8 KB` | `0.5–1.2%` (`0` esc) | **`0.2 | 0.8 | 1.1 | 0.8 | 0.8 | 0.9%`** (**`0` esc**) |
| **$C_5$** (`5 cls, 2.5k eps`) | `2` | `2.20±0.63` | **`2.00±0.00 [2..2]`** | `15.7 KB` | `97.2 | 95.3 | 93.4 | 92.2 | 91.0 | 88.8%` | **`99.6 | 98.5 | 97.3 | 98.5 | 99.1 | 99.0±2.0%`** (**`+10.2 pp`**) |
| **$A_5$** (`60 cls, 6k eps`) | `3` | `4.80±1.32` | **`3.10±0.32 [3..4]`** (`9/10` exact!) | `45.6 KB` | `78.8 | 57.6 | 40.7 | 25.2 | 21.7 | 21.4%` | **`94.9 | 90.8 | 85.2 | 63.2 | 38.4 | 20.6%`** (**`+44.5 pp @ L=30`**) |
| **$S_5$** (`120 cls, 12k eps`) | `4` | `5.80±0.42` | **`4.20±0.42 [4..5]`** (**`8/10` exact!**) | `63.8 KB` | `81.3 | 38.1 | 11.8 | 3.8 | 2.9 | 2.8%` | **`82.2 | 46.9 (+8.8 pp) | 8.8 | 1.3 | 1.4 | 0.8%`** |
| **$S_6$** (`720 cls, 48k eps`) | `5` | `6.00±0.00` | **`5.50±0.53 [5..6]`** (`5/10` exact!) | `246.6 KB` | `77.2 | 25.8 | 0.7 | 0.2 | 0.1 | 0.1%` | **`93.0 | 42.7 | 4.5 | 0.6 | 0.1 | 0.2%`** (**`+16.9 pp @ L=12`, `6.4× @ L=30`**) |

*(Note: on `A_5`, 9/10 seeds hit `100.0% @ L=6` and 6/10 hit `96–100% @ L=30`, while 1 outlier seed stalled at `49%` after a delayed 2-block upgrade. On `Step 9` Section 3 `C_12` subgroups, `AdaptiveOrthogonalRtrl` [`26.4 KB`, `d=2.8`] reaches `61.7±38.7% @ L=6` on $\mathbb{F}_{997}^\times$ and `83.3±15.8% @ L=6` on $\mathbb{F}_{9973}^\times$, `Label-Shuffle = 5.4–14.6%`.)*

#### Table 6.2B: Blind OOD Finite-Group Verification (5 Seeds, Never Seen During Tuning) & `S_5` `24k` Clock-Runout Audit

To falsify overfitting to `{C_5, A_5, S_5, S_6}`, we evaluated the identical unmodified `AdaptiveOrthogonalRtrl` on **four held-out unseen groups** ($D_5 \le \mathrm{O}(2)$ with reflections, $A_4 \le \mathrm{SO}(3)$, $S_4 \le \mathrm{O}(3)$ with odd permutations, and 2-generator $C_7 \le \mathrm{SO}(2)$) plus a **`2×`-budget `24k`-episode clock-runout check on $S_5$**:

| Unseen OOD Group / Clock Test (5 seeds) | Faithful $d_{\min}$ | Final `d` `[min..max]` | `L=6` | `L=12` | `L=30` | `L=100` | `L=500` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`D_5` (`ord=10`, $\mathrm{O}(2)$ w/ reflections)** | `2` | **`2.20 [2..3]`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`99.1%`** | Strong OOD pass (learns $\det=-1$ in `O(2)`) |
| **`A_4` (`ord=12`, $\mathrm{SO}(3)$)** | `3` | **`3.00 [3..3]` (`5/5`!)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`99.4%`** | **`86.0%`** | Exact minimal rank on every seed |
| **`S_4` (`ord=24`, $\mathrm{O}(3)$ w/ odd perms)** | `3` | **`2.80 [2..3]`** | **`96.6%`** | **`90.3%`** | **`82.9%`** | **`76.3%`** | **`46.9%`** | Strong OOD non-Abelian odd-perm capture |
| **`C_7` (`2-gen`, `ord=7`, $\mathrm{SO}(2)$)** | `2` | `2.40 [2..3]` | `100.0%` | `96.7%` | `56.5%` | `57.6%` | **`0.0%`** | **Honest limit:** `51.4°` inverse-angle random-walk drift |
| **`S_5` `24k`-ep Clock-Runout (`2×` budget)** | `4` | `5.00 [4..6]` | **`92.3%`** | **`58.3%`** | **`40.8%`** | **`39.2%`** | **`22.4%`** | **Honest check:** `min_dwell` partially caps `d` at `12k`, while extra budget lifts `L=500` `0.8%→22.4%` |

*Honest Diagnosis of Remaining P5 Limits:* (1) On `S_5` at `12k` eps, `d = 4.20` (`8/10` exact `d=4`) is aided in part by `min_dwell` before the `12k` budget ends (as exposed by the `24k` runout climbing to `d = 5.00 [4..6]`), and sequential `2 → 3 → 4` escalation across $S_5$'s irreducible 4D irrep $V_4$ still trails fixed `NonAbelianO4Rtrl` (`8.8%→0.8%` at `12k`, `40.8%→22.4%` at `24k` vs `87.5%→54.0%`). (2) On 2-generator $C_7$ (`+1` and `-1` mod 7), tighter `51.4°` angular spacing lets 2/5 seeds upgrade to `d = 3` and accumulates tiny $\theta(+1) + \theta(-1) \neq 0$ random-walk drift that collapses accuracy by `L = 500`.

![v0.5.1 AdaptiveOrthogonalRtrl Live 10-Seed Trajectories](assets/v051_adaptive_od_trajectories.png)

### 6.3 Cross-Architecture `wasm32-wasip1` Determinism (`P6.1`, `scripts/run_wasm_suite_c.mjs`)

Compiling `bench_step8_v050` for `--target wasm32-wasip1` and running `Suite C` (`Q8.24`/`Q39.24`, 100% integer) under Node.js WASI (`node scripts/run_wasm_suite_c.mjs`) exposed and eliminated a genuine 32/64-bit platform portability bug in the benchmark's Fisher–Yates shuffle (`(rng as usize) % (i + 1)` truncated `u64` to 32-bit on `wasm32`; fixed to `(rng % ((i + 1) as u64)) as usize`). After this fix, **all 4 64-bit FNV-1a hashes match bit-for-bit across all 3 targets/builds**:

| Suite C Check (`Q8.24` / `Q39.24`, 0 FPU) | `x86_64` Default Release | `x86_64` `strict_deterministic` | **`wasm32-wasip1` (Node WASI)** | Parity |
| :--- | :---: | :---: | :---: | :---: |
| **`[C-1]` `q8_24_inv_sqrt` (`max_rel_err=2.021e-4`)** | `0x38030f12b5509866` | `0x38030f12b5509866` | **`0x38030f12b5509866`** | **EXACT** |
| **`[C-2]` `ELEC2` (`45,312` rows, 5 seeds, `74.65±0.22%`)** | `0xe89e5db12b6719d2` | `0xe89e5db12b6719d2` | **`0xe89e5db12b6719d2`** | **EXACT** |
| **`[C-3]` `NASA FD001` (3-pass, 5 seeds, `RMSE=27.20±4.65`)** | `0x614d2e87b5a2d524` | `0x614d2e87b5a2d524` | **`0x614d2e87b5a2d524`** | **EXACT** |
| **`[C-4]` Raw Amplitude Stress (`125..175` in `Q39.24`)** | `0x285502bbee2b296d` | `0x285502bbee2b296d` | **`0x285502bbee2b296d`** | **EXACT** |

---

### 6.4 Easy-to-Hard Continual Curriculum Without Memory Wipe: Positive Forward Transfer vs. Geometric Subspace Lock-In (`exp_continual_curriculum`)

To test whether training a single persistent `v0.5.1` model sequentially from easy to hard tasks **without ever erasing weights, prototypes, Welford statistics, or optimizer buffers** accelerates learning on harder tasks, we executed a controlled 10-seed (`1..=10`) 4-track continual curriculum benchmark (`src/bin/exp_continual_curriculum.rs`, `scripts/plot_curriculum_experiment.py`) against matched cold From-Scratch controls sharing identical seeds, task streams, and Stage-4 learning-rate schedules (canonical `v0.5.1` `dec_k = 5.0` on `S_5`).

#### Table 6.4A: 4-Track Easy $\to$ Hard Continual Curriculum (No-Wipe) vs. Cold From-Scratch Control (10 Seeds)

| Track & Architecture (`v0.5.1`, 10 seeds) | Curriculum Schedule (Zero Memory Wipe) | Learning Speed (Eps to Threshold) | Final Performance: **Curriculum vs. Scratch** | Retention / PH Switches | Regime |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Track 2 — Working Memory RL** (`UnifiedCayleyCore`, `21 KB`) | `RepeatPrev K=2 → 4 → 6 → 8` (`+1/-1` RL) | **`49` vs. `99` eps** (`50%`) — **`2.02×` faster** | **`71.3%` vs. `60.2%`** (**`+11.1 pp`**) | PH sw: `6.0` vs. `0.0` | **Positive Transfer** |
| **Track 4 — Physics Sensor Cut** (`UnifiedCayleyCore`, `20 KB`) | `CartPole 4D` (`[x, θ, ẋ, θ̇]`) $\to$ velocity severed $\to$ `2D` (`[x, θ, 0, 0]`) | **`91` vs. `136` eps** (`120 st`) — **`1.49×` faster** | **`131.8` vs. `115.7 st`** (**`+16.1 st`** online; Ev `161.1 vs. 179.6`) | **4D Ret: `152.8 st`**; PH sw: `1.4` vs. `0.5` | **Positive Transfer** |
| **Track 3 — Sparse Corridor POMDP** (`UnifiedCayleyCore`, `20 KB`) | `T-Maze L=5 (±0.06) → L=15 (±0.35) → L=30 (±0.35)` | `54` vs. `51` eps (`80%`) — `0.94×` | `84.0%` vs. `88.5%` (`-4.5 pp`) | Ret `L=5/15`: `79.5% / 71.2%`; PH sw: `5.6` vs. `0.9` | **Neutral** |
| **Track 1A — $S_5$ Length Curriculum** (`NonAbelianO4Rtrl`, `62.7 KB`) | $S_5$ `L≤3 (2k) → L≤6 (2k) → L≤10 (8k)` (`12k` total) | `0.20×` (`70% @ L=30`) | `L=30: 77.0% vs. 86.2%` \| `L=500: 59.9% vs. 64.4%` (`-4.5 pp`) | Monolithic (0 banks) | **Mild Slowdown** |
| **Track 1B — $S_5$ Subgroup Curriculum** (`NonAbelianO4Rtrl`, `62.7 KB`) | $C_5$ (`1k`) $\to S_3$ (`1.5k`) $\to A_5$ (`3k`) $\to S_5$ (`12k`) | **`20×` zero-shot start** (`25.8% vs. 1.3% @ L=6`), then `0.20×` stall | `L=30: 69.2% vs. 86.2%` \| `L=500: 44.6% vs. 64.4%` (**`-19.8 pp`**) | Holds $C_5/S_3/A_5$ (`100/98.8/65.5%`) | **Subspace Lock-In** |

#### Table 6.4B: Track 1B Subgroup Retention Matrix (`NonAbelianO4Rtrl`, `L=30` Eval, 10 Seeds, No-Wipe)

| Stage Completed | $C_5$ (`5` elem, Abelian) | $S_3$ (`6` elem, Parity) | $A_5$ (`60` elem, Even) | $S_5$ (`120` elem, Full) |
| :--- | :---: | :---: | :---: | :---: |
| **After Stage 1: $C_5$ (`1k` eps)** | **`100.0%`** | `0.5%` | `1.1%` | `1.0%` |
| **After Stage 2: $S_3$ (`+1.5k` eps)** | `14.4%` | **`100.0%`** | `2.1%` | `1.2%` |
| **After Stage 3: $A_5$ (`+3k` eps)** | **`94.4%`** | **`100.0%`** | **`94.6%`** | `5.4%` (`25.8% @ L=6`!) |
| **After Stage 4: $S_5$ (`+12k` eps)** | **`100.0%`** | **`98.8%`** | `65.5%` | `69.2%` (`L=500: 44.6%`) |

#### Mechanistic Diagnosis & Architectural Takeaways

1. **Two Strong Demonstrations of Zero-Wipe *Positive Forward Transfer* in `UnifiedCayleyCore`:**
   - On **`RepeatPrevious K=2 → 4 → 6 → 8`**, preserving learned Cayley phase rotors across progressively longer delays cuts episodes to `50%` by **`2.02×`** (`49` vs. `99` eps) and lifts the final accuracy ceiling by **`+11.1 pp`** (`71.3%` vs. `60.2%`) — reaching a performance regime unattainable from scratch within the same `K=8` budget.
   - On **`CartPole 4D → Velocity Cut → 2D`**, a single `20 KB` flight controller first masters balancing with full `[x, θ, ẋ, θ̇]` telemetry, then suffers an in-flight loss of velocity sensors (`[x, θ, 0, 0]`). Without erasing memory, it re-adapts to pure position-only control **`1.49×` faster** (`91` vs. `136` eps to `120` steps), achieves **`+16.1` higher online survival** (`131.8` vs. `115.7` steps), and **retains the original 4D control skill (`152.8` steps)** — a direct robotics/avionics fault-recovery demonstration.
   - On **`T-Maze L=5 → 15 → 30`**, `UnifiedCayleyCore` already solves `L=30` trivially from scratch (`51` eps) via frozen `Band 0` clocks and slow `Band 1` rotors, so the corridor noise jump (`±0.06 → ±0.35`) triggers `5.6` `Bartlett PH` switches with mild overhead (`84.0%` vs. `88.5%`) while keeping `79.5% / 71.2%` retention on `L=5 / L=15`.

2. **Independent Geometric Reproduction of *Loss of Plasticity* (Dohare, Sutton et al., *Nature* 2024) on Monolithic `NonAbelianO4Rtrl`:**
   - After Stages 1–3, the persistent `O(4) → SO(5)` model **simultaneously retains all three nested subgroups (`C_5 = 94.4%`, `S_3 = 100.0%`, `A_5 = 94.6%`)** and begins full $S_5$ with a **`20×` zero-shot head start** (`25.8%` vs. `1.3%` at `L=6`, `R_q = 0.872` vs. `0.547`) — proving genuine forward representation transfer.
   - Yet over Stage 4 it stalls (`-19.8 pp @ L=500` below cold scratch) due to **Geometric Subspace Lock-In**, traced precisely to three code-level mechanisms in `src/rtrl.rs`:
     1. *Prototype ossification:* high `proto_seen[c]` counts accumulated during `A_5` shrink `ema_eff = max(0.08, 0.8 / (1 + seen))`, freezing all 60 even prototypes inside an $A_5$-only subspace that never reserved an orthogonal parity axis;
     2. *Optimizer ossification:* accumulated RMSProp second moments `v_wv` damp effective step sizes before full $S_5$ begins;
     3. *Global regularizer clock:* the global `train_learn_steps` counter exhausts `parity_warmup_steps = 32,000` during Stages 1–3, firing `λ_par = 0.04` immediately on episode 1 of $S_5$ without warmup.
   - **Direct Architectural Contrast:** `UnifiedCayleyCore` completely avoids *Loss of Plasticity* and delivers **`1.5×–2.0×` speedup** specifically because it pairs a **shared continuous Cayley rotor backbone** with **`Bartlett PH` multi-bank head switching**, allocating fresh readout plasticity on regime shifts without overwriting shared physics.

3. **Structural Minimality Rule from `L≤3 → L≤6 → L≤10` (Lesson for Symbolic & Language Curricula):**
   - Starting $S_5$ with `L ≤ 3` words (`-4.5 pp @ L=500`) slows convergence for a deep algebraic reason: **a commutator $[a, b] = a b a^{-1} b^{-1}$ has length 4, and a 5-cycle relation has length 5**. On words of length `L ≤ 3`, $S_5$ looks locally almost free/commutative, allowing the network to harden into a false geometry during its highest-LR phase before encountering true non-abelian group relations.
   - **Design Principle:** the opening stage of any continual symbolic or linguistic curriculum must be *structurally minimal-complete* — simple enough to ease credit assignment, yet rich enough not to degenerate the underlying algebra into a false symmetry.

4. **Testable `v0.6.0 M2` Hypothesis (*Local Plasticity Revival*):**
   - In `v0.6.0 M2` (`FractionalOdCore`, where $\alpha'(0^+) = 2$ and $S^3$ Cayley retraction remove discrete escalation barriers), equipping `FractionalOdCore` with **local plasticity revival** triggered by unseen-class arrival or loss surges — gentle exponential decay of `v_wv` and `proto_seen` plus a local per-regime `λ_par` warmup counter instead of global `train_learn_steps` — directly targets all three lock-in causes and is scheduled to test whether `C_5 → S_3 → A_5 → S_5` flips from `-19.8 pp` lock-in to positive algebraic forward transfer.

![v0.5.1 Continual Easy-to-Hard Curriculum Transfer Experiment](assets/v051_curriculum_transfer_experiment.png)

---

## 7. `v0.6.0` Clean Modular Core & Audit Resolution Addendum

The standalone `v0.6.0` repository removes all legacy `v0.4`/`v0.5` monoliths (`src/core.rs`, `src/unified.rs`, `src/rtrl.rs`, `src/adaptive_od.rs`, `src/legacy/*`) in favor of the `#[axiom_zero]` SoA Slice/Arena `CayleyEngine` (`src/modular/*`), continuous fractional-dimension `FractionalOdCore` (`src/fractional_od.rs`), and deterministic `Q8.24` `FixedCayleyCore` (`src/fixed_point.rs`). All 24 findings from the M3 forensic audit (`C1`–`C7`, `H1`–`H7`, `M1`–`M10`) have been resolved and verified:
- **Constructive Formal Proofs:** **75/75** zero-axiom Lean 4 theorems (`step01`–`step140`, `step142`), with strengthened linked anti-gauge bounds & $\det(G) = +1$ (`step139`), factorized $S^3$ quaternion anti-gauge theorem & full 6-pair `DualBalance` tangent orthogonality (`step142`), and genuine unit-DC-gain Padé $[2/2]^2$ BIBO contraction & recurrence/readout invariance (`step140`).
- **Empirical `M2`/`M3`/Lifelong Summary (`--release`):**
  - `bench_m1_suite`: `6000/6000` Causal Prefix Invariance, `ELEC2 = 89.43% raw / 89.82% +y_{t-1}` (`Shuf 54.54%`), `FD001 (20s) = 24.99±3.69` (`FD004 Active-Bank Bit-30 SEU = 32.11, any_nan=false`), `CartPole 2D Ev = 178.5/147.9`, `RepeatPrev K=4/8/16 = 75.2/63.8/39.0%`, `Dyck-2 = 87.83% (D>=3: 89.45%)`.
  - `bench_m2_curriculum` (**10 seeds**, zero-boundary continuous LR + bounded soft revival): `Givens Revival` reaches `AUC@L30 = 26.8±23.8%` (`1.74×` Scratch `15.4%`) and `AUC@L100 = 13.0±17.2%` (`3.9×` Scratch `3.3%`, `L=100: 31.4%`, `L=500: 13.2%`, `Ret@L30 C5/S3/A5/S5 = 69.0/74.5/43.5/46.2%`); gauge-proof factorized `S^3 Quat Revival` reaches `AUC@L30 = 35.1±25.6%` (`+4.0 pp` over Curriculum OFF, `4.7×` faster early ramp `ep=1200: 33.0%` vs `7.0%` Scratch) and `AUC@L100 = 13.0±11.6%` (`Ret@L30 = 55.9/65.1/53.1/50.9%`, `revivals = 11.7`).
  - `bench_m2_fractional` (**10 seeds**, genuine Frozen `r_PR`, 7 blind OOD groups, live SEU): `Label-Shuffle d=2.10–2.18 (0.7–1.2% acc)`; `A_5`: Givens `d=2.91, L=30/100/500 = 95.8/78.3/30.6%`; `S_5 12k`: `S^3 Quat` `d=3.54, L=30/100/500 = 78.1/56.9/14.7%` (beating Frozen `d=4` `59.5/35.0%` at `L=30/100`); Blind OOD: `D_7` Givens `100.0/99.8/90.8%`, `D_5` `S^3 Quat` `97.8/93.0/81.7%`, `S_4` Givens `99.3/83.9/36.0%` (honest limit: 2-gen `A_4` under-opens `d=2.10` when `revival=OFF`); live Bit-30 SEU: `79/89 scrubbed, any_nan=false`.
  - `bench_m3_fractional_ops` (post-`C2` unit-DC-gain BIBO fix): `M3-B Frozen` improves RMSE over `OneConfig` across all 4 NASA C-MAPSS fleets (`FD001 20s: 23.94 vs 24.99`, `FD002: 29.89 vs 31.43`, `FD003: 23.22 vs 25.00`, `FD004 10s: 28.68 vs 31.22`), while `Learn beta` trails `Frozen` and neither hits `< 21.5 / < 24.5` — therefore both `M3-A` and `M3-B` remain **strictly opt-in (`default: false` in `OneConfig`)**.
  - `bench_v060_lifelong_curriculum` (zero-oracle Auto-Route with equalized `learn_norm = true` + live mid-episode Boss SEU): `IndepBB` genuinely leads zero-oracle Cls+RL retention (`41.87%` vs `SharedBB 34.24%` vs `OneCfg 33.14%` vs `1-Bank 30.73%`; separated `Oracle-Bank UB` diag: `+3.5–4.7 pp`), with `SEU_Fix = 145.8–366.0` and `any_nan = false`.
- See [verification_report_v060_resolved.md](verification_report_v060_resolved.md) for the complete defect-by-defect audit resolution ledger.
