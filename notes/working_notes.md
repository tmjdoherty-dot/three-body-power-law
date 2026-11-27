# The chaotic three-body problem under other force laws

Pair potential V_ij = −m_i m_j / rⁿ with 0 < n < 2 (Newtonian gravity is n = 1; n = 2 is the "strong force").
Planar, zero total angular momentum, Agekyan–Anosova cold starts rescaled to E = −1. 668,000 integrations in total
(20 core-hours on Modal). Code, data and logs are in this folder; the run-by-run record is `logbook_threebody.md`.

## Why this question
Statistical (ergodic) theories of the non-hierarchical three-body problem (Monaghan 1976; Stone & Leigh, Nature 2019;
Kol's flux-based theory, CeMDA 2021; tests by Manwadkar, Trani, Leigh and others) predict outcome and lifetime
distributions of gravitational three-body encounters. All tests to date use Newtonian gravity. The most recent planar
study (Dandekar, Springer, Zard, Trani, Kol, Birnholtz, arXiv:2608.30414, Aug 2026) closes with, verbatim:
"Other possible directions for future research include: (a) performing simulations in the regime L≤L0 and comparing
the results with theoretical predictions, and (b) extending the analysis to general power-law interaction potentials
rather than restricting it to Newtonian gravity to test the robustness of the predictive power of statistical theories."
This work does both: L = 0 throughout, and n is varied from ¼ to 1.9. Two rounds of literature search (general, then
focused on force-law dependence of escape, lifetimes and Lyapunov times) found no prior study.

## Numerics
- Plain integration fails for n ≳ 1.5: pericentres scale as L^(2/(2−n)) and reach 1e-20, and energy errors reach 1e25.
- Fix: a generalized Levi-Civita map for the closest pair, r = w^p with p = 2/(2−n), plus the time change dt = |r|ⁿ dτ.
  This turns the singular pair term into the constant m_j m_k. The map is single-valued only for integer p, i.e.
  n = 2 − 2/p. That is the same set on which McGehee (1981) showed binary collisions are regularizable.
  Exponents used: n = 1, 4/3, 3/2, 1.6, 5/3, 1.75, 1.8, 1.9 (p = 2…20) with the regularized integrator, and n = ¼, ½, ¾
  with a plain Jacobi-coordinate integrator. Both use Dormand–Prince 5(4) in Jacobi coordinates, re-chosen whenever
  the closest pair changes.
- Energy is conserved to ~1e-10 (regularized, rtol 1e-12); > 99% of runs have |ΔE/E| < 1e-5, and the rest are dropped.
- Escape means the outer body is beyond 20 system sizes, moving outward, with positive outer energy and a bound pair.
  Lifetime τ is the last time the escaper was within 3 system sizes of the pair's centre of mass, in crossing times
  t_cr = R^((n+2)/2), R = 3^(1/n).

## Results

### 1. Lifetime tail: P(τ > t) ∝ t^(−2n/(n+2)) ✅ (written down before the runs)
Long lifetimes come from bound excursions of the outer body with energy ε → 0⁻. The outer radial period scales as
|ε|^(−(n+2)/(2n)). So if the density of ε is finite at 0, the survival function falls as t^(−2n/(n+2)). Newton gives
the known 2/3 (differential −5/3).
- The assumption was checked: the escaper-energy density near 0⁺ is flat (power γ between −0.11 and +0.05 at every n).
- Late-time local slopes of S(t), against the prediction:

| n | ½ | ¾ | 1 | 4/3 | 3/2 | 1.6 | 5/3 | 1.75 | 1.8 | 1.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| predicted | 0.400 | 0.545 | 0.667 | 0.800 | 0.857 | 0.889 | 0.909 | 0.933 | 0.947 | 0.974 |
| measured | 0.44±0.03 | 0.61±0.09 | 0.73±0.17 | 0.63±0.36 | 0.85±0.09 | 0.89±0.12 | 0.75±0.12 | 0.93±0.16 | 0.85±0.15 | 1.11±0.20 |

The n ≤ 4/3 values come from 3,000 runs each to t = 10⁴ t_cr ([3000, 9000] window). The n ≥ 3/2 values come from
20,000 runs each to 10³ ([300, 900] window). Errors are bootstrap. Each value alone is weak, but pooled:
χ² = 5.5 for 10 points against the predicted law, versus χ² = 63 against Newton's 2/3 for every n (recomputed uniformly in `a10_checks.py`; an earlier version quoted the wrong window for n = 4/3 and gave 75). The sharpest
single point is n = ½, which is 6.6σ from 2/3. Small n approaches the
tail slowly: the exponential "democratic" phase lasts hundreds of crossing times (median τ = 344 at n = ½), and the
local slope comes down from above (n = ½: 0.53 → 0.48 → 0.44).
- Status: the derivation is short and an expert would likely find it obvious. Its value is that the n-dependence
  is confirmed, which pins the long-lifetime mechanism (marginal excursions) as force-law independent.

### 2. Who escapes: the light-body rule weakens as n grows ✅ in sign, ❌ in size
> **Correction (round 3).** The μ_out factor below came from dropping the velocity factor p/μ in the outgoing flux.
> Done correctly, the escaper's flux at fixed angular momentum is mass-independent, so the emissivity-blind 2D formula
> is the paper's Eq. 16 (no μ_out). The |E_b|^(−2/n) prediction is unaffected. The "predicted" escape probabilities
> in this section use the uncorrected formula. Result 8 redoes the comparison properly on resonant runs.

The emissivity-blind flux argument, written down for planar L = 0 before the runs, gives:
- the escaper's outgoing flux at fixed L_out = −L_b is ∝ μ_out (wrong; see correction above);
- the binary's phase volume at fixed (E_b, L_b) equals its radial period, and ∫dL_b gives μ_b k_b^(2/n) |E_b|^(−2/n).

Hence P(i escapes) ∝ m_i^(−2/n) and f(|E_b|) ∝ |E_b|^(−2/n). Masses (1, 1, μ) were run with 4,000 starts each:
- **Sign is right.** A mass-4 body never escapes at n = ½ (0 of 452 escapes), but escapes 2–6% of the time at
  n ≥ 4/3. The light-body preference weakens monotonically with n.
- **Size is wrong for n ≥ ¾.** The heavy body escapes 2–5× less often than predicted, and the effective exponent
  differs between mass ratios at the same n (n = 1: 2.4, 2.8, 4.1, 2.7 for μ = ¼, ½, 2, 4). So the mass dependence
  is not a single power law. Keeping only long lifetimes (τ > 30) or many exchanges (≥ 20) does not fix it.
  At n = ½ the formula is close (μ = 2: 0.031 measured vs 0.030 predicted).
- **Binary energies are steeper than predicted.** At every n the measured |E_b| distribution falls faster than
  |E_b|^(−2/n), by a nearly constant +0.9 to +1.6 in the exponent (MLE on [1.2, 50]). Measured exponents run from
  5.6 at n = ½ to 2.0 at n = 1.9.
- The published Newtonian formulas don't fit L = 0 either. Kol's 3D emissivity-blind formula, which matches planar
  runs with L ≥ L₀ to 1% (arXiv:2608.30414), predicts 0.039 for μ = 2 at n = 1; measured is 0.022. **A working
  outcome theory for planar L = 0 is missing at every n.** That is the (a) direction of the paper above, and here it
  fails.

### 3. Predictability collapses approaching the strong force ✅ (after a control)
Each start was rerun with the third body moved by 10⁻⁷. "Regular" means the same escaper and |ΔE_b/E_b| < 10⁻³.
- The raw regular fraction is **non-monotonic** in n: 4% (½), 16% (¾), 20% (1), 38–41% (4/3 to 1.6), 35% (5/3),
  22% (1.75), 13.5% (1.8), 2.7% (1.9).
- **The hump is a mixing artifact.** Lifetimes shrink with n, and quick ejections stay regular. At a fixed lifetime,
  or a fixed number of pair exchanges, the regular fraction falls monotonically with n. After 5–10 exchanges it is
  ~50% for every n from ½ to 4/3, then 24% (3/2), 16% (5/3), 4% (1.75), 1.2% (1.8), 0.1% (1.9).
- **Amplification per pair exchange**, from how far the 50% point moves between nudges of 10⁻⁷ and 10⁻¹⁰
  (20k + 5k starts per n): Λ ≈ 2.3 (n = ¾ and 1), 2.7 (4/3), 4.9 (3/2), ~9–10 (5/3 to 1.9; the top values are
  floor-limited, so read them as "at least ~9").
- This fits Montgomery's result: the zero-energy strong-force (n = 2) three-body metric is negatively curved almost
  everywhere, which means hyperbolic chaos. The new information is that the approach is **not gradual**. Chaos per
  encounter is flat up to about n = 4/3 and then climbs steeply.
- Candidate mechanism (tested in rounds 2 and 3 and **ruled out**; see results 7 and 10): a close pair passage sweeps an angle that, for a pure 1/r² pair, is
  π/√(1 − 2μk/L²). That is extremely sensitive to the pair's angular momentum. For Newton the near-collision sweep
  is a fixed 2π (a clean bounce-back) and carries little sensitivity.
- Related but different: post-Newtonian corrections *reduce* chaos in three-body runs (A&A 2025, arXiv:2410.15410).
  Those terms are velocity-dependent, not a power-law change of the static potential.

### 4. Side observations
- Median lifetime collapses with n: 344 (½), 50 (¾), 34 (1), 8.4 (4/3), 4.8 (3/2), ≈3.6 (≥ 1.6) crossing times.
  This fits the broadening binary-energy spectrum, since hard binaries give fast ejections.
- At n = ¼ only 0.5% of starts escape within 10³ crossing times; the predicted tail exponent there is just 0.22.

## Round 2: the three follow-ups (E5–E7, 17 core-hours)

### 5. The binary-energy law at low spin is |E_b|^−(1+2/n) ✅ (empirical); theory still missing
- The local slopes of the |E_b| distribution at large |E_b| are flat (a clean power law), with exponents ≈ 2/n + 1:
  3.0 (n = 1; rule 3.00), 2.5 (4/3; 2.50), 2.3 (3/2; 2.33), 2.2 (1.6; 2.25), 2.1–2.2 (5/3 to 1.8; 2.20–2.11),
  2.0 (1.9; 2.05). So it is exactly one power of |E_b| beyond the flux prediction at every n (n = ½ sits a little high).
- Not from the spin range: at fixed E_b the binary's |L_b|/L_max(E_b) has the same median in every energy bin
  (0.6 at n = 1, ~0.4 for n ≥ 3/2). The L-integration scaling assumed by the theory is right.
- Not a zero-spin singularity: tiny spins (rigid rotation with kinetic/|potential| = 0.001 and 0.01, 8,000 starts each
  at n = 1, 3/2, 1.8) give the same 2/n + 1 slopes. At n = 1, q = 0.01 a hard-end cutoff starts to appear.
- Larger spin steepens the distribution further (n = 1: 3.2 at q = 0 → ~7 at q = 0.1), because with total L fixed a
  very hard binary cannot hold the angular momentum and the escaper must carry it.
- Open: which factor ∝ 1/|E_b| the low-spin flux theory misses. Candidates are an energy-dependent absorptivity, or
  the rate of reaching the small configurations that make hard binaries.

### 6. Who escapes, with spin: no single formula, even for Newton
> **Superseded by result 8.** These comparisons used all runs, including prompt (non-resonant) ones, and the
> "2D × μ_out" formula is not a derivation (see the correction in result 2). On resonant runs only, the generalized
> 3D formula fits both n = 1 and n = 3/2 at L/L₀ = 0.3–0.7. The "fails away from Newton" bullet below is withdrawn.

Spinning starts were run at q = 0.1 and 0.5, masses (1, 1, μ), μ = ½, 2, 4,000 starts each. The planar 2D formula of
arXiv:2608.30414 (Eq. 16, P_s ∝ L₀², with L₀² = μ_B α_B²/(−2E) of the remaining binary) has no escaper mass factor.
The formula derived here multiplies it by the escaper's reduced mass μ_out.

| Ensemble | their 2D | 2D × μ_out | their 3D (Eq. 17) | measured |
|---|---|---|---|---|
| Their planar scattering runs, L ≈ 1.1–1.5 L₀, escaper 12.5 of (12.5, 15, 17.5) | 0.486 | 0.454 | **0.562** | 0.559 (quoted from their table summary; that table was not checked here) |
| Rotating cold starts, n = 1, q = 0.1 (L ≈ 3 L₀), μ = ½ escapes | 0.750 | **0.667** | 0.880 | 0.658 ± 0.008 |
| same, μ = 2 escapes | 0.086 | **0.111** | 0.039 | 0.102 ± 0.005 |
| Cold starts, n = 1, L = 0, μ = 2 escapes | 0.086 | 0.111 | 0.039 | 0.028 ± 0.003 |

- For Newton, the formula that fits depends on the starting ensemble: the 3D form near L₀, 2D × μ_out at ~3 L₀, and
  neither at L = 0. The two ensembles also differ in preparation (scattering vs collapsing rotation), so this points
  to, but does not prove, a missing L-dependence in the planar theory.
- **Away from Newton the formula fails even where it works for Newton.** At q = 0.1, P(μ = 2 escapes) is 0.072, 0.098,
  0.089, 0.098 for n = 4/3, 3/2, 5/3, 1.8, against predictions of 0.150, 0.166, 0.179, 0.188. That is about half.
  This answers direction (b) of arXiv:2608.30414 in the negative for the emissivity-blind flux theory.
- At q = 0.5 the light body escapes *less* than a third of the time (~0.25 for μ = ½ at every n ≥ 4/3). Angular
  momentum has to leave with the escaper, which no formula above includes.

### 7. Bertrand-dip prediction: falsified ❌
- Prediction, written down before the run: if the amplification per exchange comes from orbit-precession shear
  |2π/(2−n) − 2π/√(2−n)| (zero only at n = 1, Bertrand's theorem), then Λ(n) should dip at Newton.
- Measured (8,000 starts per n, nudges 1e-6, 1e-8 and 1e-10, bootstrap 16–84%): Λ = 2.55 [2.42, 2.66] (½),
  2.30 [2.21, 2.35] (0.6), 2.46 [2.39, 2.52] (¾), 2.56 [2.52, 2.62] (0.9), **2.41 [2.37, 2.43] (1)**,
  2.72 [2.69, 2.77] (4/3), 5.03 [4.89, 5.18] (3/2). No dip: Λ is flat within ~±0.15 from n = ½ to 4/3, so closed orbits
  buy no extra predictability.
- Empirical only (3 points, 2 parameters): above a shear of ~1.5 rad, Λ ≈ 2.4 + (shear − 1.5). That gives 4.6 vs 5.0
  measured at 3/2 and 8.9 vs 9.6 at 5/3. The steep rise needs a different explanation.

## Round 3 (E8, E9; 3.2 core-hours)
Each run now also records the smallest moment of inertia it reaches (ρ_min = √I_min) and a histogram of closest-pair
pericentres by ℓ = |L|/L_max(E_pair).

### 8. Who escapes: on resonant encounters, the 3D flux formula generalizes to other force laws ✅
- **Preparation memory lives only in prompt encounters.** Matched ensembles had identical E = −1, L/L₀ (0.3 or 0.7)
  and masses ((1,1,1), (1,1,½), (1,1,2)) at n = 1 and 3/2, 6,000 starts each. They were prepared two ways: a rotating
  triangle, or a binary plus a single body falling in from rest (the paper's set-up).
  - All runs: escape probabilities differ strongly between preparations (χ² = 938 for 12 cells; e.g. n = 3/2,
    L = 0.7 L₀, equal masses: 0.318 vs 0.175).
  - ≥ 10 pair exchanges: χ² = 71. ≥ 30 exchanges: **χ² = 6.0 for 9 cells**, with equal-mass escape → ⅓ as symmetry
    requires.
  - So resonant outcomes depend only on the conserved quantities, at both n = 1 and n = 3/2.
- **Formula test on resonant runs (≥ 30 exchanges) across every dataset** (39 cells). The candidates, with binary B left
  by escaper s and k_B = m_a m_b:
  - '2D': P_s ∝ μ_B k_B^(2/n);
  - '3D': P_s ∝ (μ_B k_B^(2/n))^(3/2), i.e. arXiv:2608.30414 Eq. 17 with k² → k^(2/n);
  - the round-1 μ_out variant.

| Spin class | cells | χ² 2D | χ² 3D | χ² μ_out variant |
|---|---|---|---|---|
| L/L₀ = 0.3 (n = 1 and 3/2, both preparations) | 8 | 257 | **17** | 618 |
| L/L₀ = 0.7 (same) | 7 | 235 | **18** | 489 |
| L ≈ 3 L₀ (rotating, q = 0.1, n = 1 and 4/3) | 4 | 61 | 546 | **22** |
| L = 0 (cold starts, n = ½ to 1.8) | 20 | 830 | 16,025 | 665 |

- At moderate spin the generalized 3D formula fits at about χ² ≈ 1 per cell, at n = 1 *and* n = 3/2 and for both
  preparations. That answers direction (b) of arXiv:2608.30414 positively in this regime: the emissivity-blind
  prediction survives the change of force law once k² becomes k^(2/n). (At n = 1, the paper found the same 3D form
  fits its planar runs, which it flagged as unexpected; that puzzle now extends to n = 3/2.)
- It fails at both spin extremes. At L = 0 nothing fits for n ≤ 1. The light body escapes less often than the 3D
  form says (n = ½: 0.828 vs 0.983 for μ = ½), while for n ≥ 4/3 the 3D form is close again. At L ≈ 3 L₀ the light-body
  preference weakens and only the μ_out variant fits. So what's missing is an L-dependence at the two ends
  (direction (a)), not a breakdown away from Newton.

### 9. The missing 1/|E_b|: hard binaries come from near-total collapse, reached with ρ² probability ✅
Pre-registered: (i) |E_b| tracks ρ_min⁻ⁿ; (ii) P(ρ_min < ρ) ∝ ρ² at every n. A trajectory in the 3D reduced (size +
shape) space at L = 0 misses the total-collapse point by less than ρ with probability ∝ ρ², with no focusing. If the
flux theory's |E_b|^(−2/n) came from this route, it would need ρ^(2−n).
- (i) Rank correlation of |E_b| with ρ_min⁻ⁿ is 0.70–0.77 for hard binaries (|E_b| > 3) at every n. The product
  |E_b|·ρ_minⁿ is flat across energy bins (e.g. 0.35–0.43 at n = 3/2), so the binary's binding is set by the deepest
  collapse. ✅
- (ii) Local log-slopes of P(ρ_min < ρ) below 0.3 × the median: 2.1–2.9 (n = ¾), 2.5–2.8 (1), 2.0–3.1 (4/3), 1.8–2.4
  (3/2), 1.6–1.9 (5/3), 1.7–2.0 (1.8). That is about 2 with no trend in n, far from 2 − n (0.2 at n = 1.8). ✅ within
  the noise (10–190 runs per point at the small end).
- Together, |E_b| ∝ ρ_min⁻ⁿ and P ∝ ρ² give f(|E_b|) ∝ |E_b|^−(1 + 2/n), the measured law.
- Spin: with q = 0.01 the smallest collapse at n = 1 is 3× larger (min ρ/median 0.10 vs 0.034), the Sundman floor.
  That is the hard-end cutoff seen in result 5.
- Reading: hard binaries are made in near-total-collapse events, and the dynamics reaches small configurations with
  plain geometric probability rather than with the extra weight the ergodic measure gives them. Why the ergodic
  measure overweights them by a factor ρ^(−n) is not derived here.

### 10. The chaos jump is in the exchanges, not in close pair passes ❌ for the pair-passage mechanism
- The share of near-head-on pericentres (ℓ < 0.03) is 2.8%, 3.8%, 6.1%, 2.4% at n = ¾, 1, 4/3, 3/2, then collapses to
  0.07% and 0.03% at n = 5/3 and 1.8. Near-head-on passes get *rarer* exactly where chaos grows.
- Logistic regression within each n (regular ~ exchanges + head-on pericentres + other pericentres, ~8,000 starts,
  nudge 10⁻⁸): head-on passes cost about as much predictability as ordinary pericentres (−0.02 per passage vs −0.01
  to −0.03). The per-exchange coefficient carries the n-dependence: −0.30, −0.29 (¾, 1), −0.47 (4/3), −0.87 (3/2),
  −1.23 (5/3), −1.37 (1.8).
- So amplification happens in the democratic exchanges themselves. That points back to the global geometry of the
  shape dynamics (Montgomery's negative curvature at n = 2) rather than to two-body near-collisions.

### 11. Map of the generalized 3D formula over spin and force law (E10; 6.2 core-hours) ✅
Rotating starts at L/L₀ = 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0 were run for n = 1, 4/3, 3/2, 5/3, 1.8 and masses
(1,1,½), (1,1,2). That is 6,000 starts per cell (10,000 for n ≥ 5/3), plus scattering starts at 0.3 and 0.7 for
n = 4/3, 5/3, 1.8. Only resonant runs (≥ 30 exchanges) are used. χ² of the 3D formula, per spin band (cells):

| n | L/L₀ ≈ 0.1 | 0.3–0.7 | 1.0 | 1.5–2.0 |
|---|---|---|---|---|
| 1 | 82 (2) | 17 (6) | 44 (2) | 722 (4) |
| 4/3 | 1 (2) | 17 (6) | 77 (2) | 20 (3) |
| 3/2 | 21 (2) | 39 (6) | 13 (2) | 2 (2) |
| 5/3 | 2 (2) | 7 (6) | 5 (2) | 4 (2) |
| 1.8 | 0.5 (2) | 14 (6) | 0 (1) | 1 (2) |

- **The formula works best for steep force laws and worst for Newton.** For n ≥ 5/3 it fits across L/L₀ = 0.1–2
  (χ² ≈ 1 per cell). For n = 1 it holds only in a middle window and fails badly at high spin: the light body
  escapes 0.67 vs 0.88 predicted at L = 2 L₀.
- At moderate spin the fit is approximate rather than exact: χ² ≈ 2–6 per cell, deviations up to ~0.05 in
  probability (n = 3/2).
- This fits result 3/10: chaos per exchange is strongest near n = 2, and stronger mixing is what statistical
  theories assume. Newton sits at the weakly mixing end.
- Preparation check at the new n (rotating vs scattering, resonant): χ² ≈ 24 for 19 cells, max |z| 2.8, so
  there is no preparation memory there either.
- The threshold matters: with ≥ 20 exchanges instead of 30, χ² rises everywhere (prompt contamination), and the
  pattern is the same.

## Verdicts
- **New** (nothing in the literature; the leading group lists it as future work): force-law dependence of the
  lifetime tail, of escape preferences and of predictability, plus the integer-p regularization as a practical
  integrator for the McGehee family.
- **Known but neat:** the n = 1 values (tail 2/3, Λ ≈ 2.3) agree with the Newtonian literature, which validates the setup.
- **New, round 3:** on resonant encounters the generalized 3D emissivity-blind formula fits n = 1 and n = 3/2 at
  moderate spin; preparation memory sits entirely in prompt encounters; the low-spin |E_b|^−(1+2/n) law is explained
  by hard binaries forming in near-total collapses reached with ρ² probability; per-exchange chaos, not pair passes,
  carries the n-dependence.
- **Open:** the derivation of the ρ² approach law; escape probabilities at L = 0 (n ≤ 1) and at L ≈ 3 L₀; the
  origin of the per-exchange chaos growth.
- **Withdrawn:** the round-1 "μ_out" flux factor (an algebra slip) and the round-2 claim that the flux theory fails
  away from Newton (it compared the wrong formula against prompt-contaminated runs).

## Next steps (after round 3)
1. Derive the ρ² approach law, or equivalently why the ergodic measure overweights near-collapse configurations by
   ρ^(−n). This is the one missing piece behind the |E_b|^−(1+2/n) law, and McGehee's blow-up of triple collision is
   the natural tool.
2. Map where the generalized 3D formula holds as a function of L/L₀ (0 to 3) and n. Both ends fail, so a theory with
   explicit L-dependence is needed, and this would give its target data.
3. Compute the curvature of the reduced (shape-sphere) dynamics as a function of n. The per-exchange chaos grows with
   n while pair passages don't matter, and Montgomery's n = 2 negative curvature is the natural candidate. It is
   a calculation, not a simulation.
