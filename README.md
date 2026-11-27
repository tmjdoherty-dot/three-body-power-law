# The chaotic three-body problem under power-law forces

Author: Thomas Doherty, with computational and Theory assistance from Claude (Anthropic)

**Lifetimes, escapes and chaos for V = −m_i m_j / rⁿ, 0 < n < 2** (Newtonian gravity is n = 1).

Planar three-body problem, about 2 million regularized integrations (46 core-hours). Code, compact run data and
working notes are in this repository.

## Summary

Statistical (ergodic) theories of the non-hierarchical three-body problem, from Monaghan (1976) through Stone & Leigh
(2019) to Kol's flux-based theory (2021), have only been tested for Newtonian gravity. A recent planar study
(Dandekar, Springer, Zard, Trani, Kol & Birnholtz, arXiv:2608.30414) lists two open directions: simulations with
total angular momentum L ≤ L₀, and "extending the analysis to general power-law interaction potentials rather than
restricting it to Newtonian gravity to test the robustness of the predictive power of statistical theories."
This work does both:

1. **Lifetime tail.** The probability of surviving past time t falls as **t^(−2n/(n+2))**. The Newtonian 2/3 is the
   n = 1 case. Confirmed from n = ½ to 1.9: χ² = 5.5 for 10 points against the law, 63 against a constant 2/3.
2. **Binary energies at low spin.** The leftover binary's energies follow **|E_b|^−(1+2/n)**, one power steeper than
   ergodic theory, at every n. Cause: hard binaries form in near-total collapses (|E_b| ∝ ρ_min⁻ⁿ), and the
   probability of collapsing below size ρ scales as **ρ²** at every n. The ergodic measure would require ρ^(2−n).
3. **Who escapes.** For resonant encounters (≥ 30 pair exchanges), outcomes do not depend on how the system was
   prepared: two preparations with identical E, L and masses agree (χ² = 6.0 for 9 cells, against 938 when prompt
   encounters are included). For them, Kol's 3D emissivity-blind formula with k² → k^(2/n),
   **P_s ∝ [μ_B (m_a m_b)^(2/n)]^(3/2)**, describes the escape probabilities. It works **best for steep force laws**
   (n ≥ 5/3, across L/L₀ = 0.1–2) and **worst for Newton**, where it fails at low and high spin.
4. **Chaos per encounter.** The amplification of a small perturbation per pair exchange is flat (Λ ≈ 2.3–2.7) from
   n = ½ to 4/3, then rises steeply: 5.0 at n = 3/2 and at least ~9 for n ≥ 5/3, approaching Montgomery's
   negatively curved strong force (n = 2). Two candidate mechanisms were tested and ruled out: a dip at Newton (closed
   orbits, Bertrand's theorem) and near-head-on pair passages.

## Set-up

- **Dynamics.** Three point masses in a plane, pair potential −m_i m_j / rⁿ, units with the coupling 1. Masses
  (1, 1, μ).
- **Initial conditions.** All starts are rescaled to total energy E = −1 (for a homogeneous potential this fixes the
  units):
  - Cold Agekyan–Anosova starts: two bodies at (∓½, 0), the third uniform in the Agekyan–Anosova region, all at rest
    (L = 0).
  - The same triangles in rigid rotation, with kinetic/|potential| = q or with L/L₀ set exactly.
  - "Scattering" starts in the style of arXiv:2608.30414: a binary at separation 1 with the circular-orbit speed, and
    a third body at rest at distance 10, with L/L₀ set exactly.
  - L₀ is the largest angular momentum of the (m₁, m₂) pair at the total energy.
- **Units of time.** Crossing time t_cr = R^((n+2)/2), with R = 3^(1/n).
- **Escape** means the outer body is beyond 20 R, moving outward, with positive outer (monopole) energy, a bound pair,
  and pair separation below ¼ of the distance. Lifetime τ is the last time the escaper was within 3 R of the pair's
  centre of mass.
- **Resonant** runs are those with ≥ 30 changes of the closest pair (exchanges).

### Integrator
Plain integration fails for n ≳ 1.5. Pair pericentres scale as L^(2/(2−n)), go below 10⁻²⁰, and energy errors reach 10²⁵.
- The closest pair is regularized with a generalized Levi-Civita map, r = w^p with p = 2/(2−n), plus the Poincaré
  time change dt = |r|ⁿ dτ. The pair's singular term becomes the constant m_j m_k.
- The map is single-valued only for integer p, i.e. n = 2 − 2/p. That is the same family for which McGehee (1981)
  showed binary collisions are regularizable. Exponents used: n = 1, 4/3, 3/2, 1.6, 5/3, 1.75, 1.8, 1.9 (p = 2…20).
- For n < 1 (¼, ½, 0.6, ¾, 0.9) a plain Jacobi-coordinate integrator is accurate (|ΔE/E| ~ 10⁻⁸).
- Both use Dormand–Prince 5(4) in Jacobi coordinates, re-chosen whenever the closest pair changes. Energy is
  conserved to ~10⁻¹⁰ (rtol 10⁻¹²). Runs with |ΔE/E| > 10⁻⁵ are dropped (1.2% at n = ¾, ≤ 0.3% elsewhere).
- At n = 1 the statistics agree between the plain and regularized integrators.

## Results

### 1. Lifetime tail: P(τ > t) ∝ t^(−2n/(n+2))
Long lifetimes come from bound excursions of the outer body with energy ε → 0⁻ (Lévy flights). The outer radial period
scales as |ε|^(−(n+2)/(2n)), so if the density of ε is finite at 0 the survival function falls as t^(−2n/(n+2)). This
was written down before the runs. Its assumption was checked: the density of escape energies near 0⁺ is flat at every
n (power between −0.11 and +0.05).

| n | ½ | ¾ | 1 | 4/3 | 3/2 | 1.6 | 5/3 | 1.75 | 1.8 | 1.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| predicted | 0.400 | 0.545 | 0.667 | 0.800 | 0.857 | 0.889 | 0.909 | 0.933 | 0.947 | 0.974 |
| measured | 0.44±0.03 | 0.61±0.09 | 0.73±0.17 | 0.63±0.36 | 0.85±0.09 | 0.89±0.12 | 0.75±0.12 | 0.93±0.16 | 0.85±0.14 | 1.11±0.19 |

- Late-time local slopes of S(t), with bootstrap errors. n ≤ 4/3: 3,000 runs to 10⁴ t_cr, window [3000, 9000].
  n ≥ 3/2: 20,000 runs to 10³ t_cr, window [300, 900].
- Pooled: χ² = 5.5 for 10 points against the law, 63 against 2/3. n = ½ alone is 6.6σ from 2/3.
- For small n the tail is approached from above, because the democratic phase lasts hundreds of crossing times
  (median τ = 344 at n = ½).

### 2. Binary energies at low spin: |E_b|^−(1+2/n), from collapses reached with probability ρ²
- **The law.** At L = 0 the density of the final binary's |E_b| is a clean power law at large |E_b|. Local slopes,
  against 2/n + 1:

| n | ¾ | 1 | 4/3 | 3/2 | 1.6 | 5/3 | 1.75 | 1.8 | 1.9 |
|---|---|---|---|---|---|---|---|---|---|
| 2/n + 1 | 3.67 | 3.00 | 2.50 | 2.33 | 2.25 | 2.20 | 2.14 | 2.11 | 2.05 |
| measured (bins centred at |E_b| ≈ 7, 14, 32) | 4.0–4.1 | 2.9–3.5 | 2.4–2.6 | 2.1–2.4 | 2.1–2.3 | 1.9–2.2 | 2.0–2.3 | 2.1–2.2 | 2.0–2.1 |

  (n = ½ sits a little high, at 5.0–5.5.) The flux theory predicts |E_b|^(−2/n): at fixed (E_b, L_b) the binary's
  phase volume is its radial period, and ∫dL_b gives μ_b k_b^(2/n) |E_b|^(−2/n).
- **Ruled out as causes:**
  - The angular-momentum range: at fixed E_b, the median of |L_b|/L_max(E_b) is the same in every energy bin.
  - A zero-spin singularity: tiny spins (q = 0.001, 0.01; 8,000 starts at n = 1, 3/2, 1.8) give the same slopes.
- **Cause.**
  - |E_b| tracks the system's smallest size: rank correlation of |E_b| with ρ_min⁻ⁿ is 0.70–0.77 for hard binaries,
    with ρ_min = √I_min and I the moment of inertia. |E_b|·ρ_minⁿ is flat across energy bins.
  - P(ρ_min < ρ) has local log-slope ≈ 2 at every n: 1.6–2.9, no trend in n, against 2 − n = 0.2 at n = 1.8. At L = 0
    the reduced motion lives in a 3D size-and-shape space, and ρ² is the geometric probability of a line passing
    within ρ of a point there.
  - The two facts give |E_b|^−(1+2/n). The ergodic weight of near-collapse configurations corresponds to ρ^(2−n), so
    the dynamics reaches them less often than the ergodic measure says, by a factor ρⁿ. A derivation of the ρ² law
    is not given here.
- **Spin** imposes a Sundman floor on ρ_min (3× larger at q = 0.01, n = 1) and cuts off the hard end. Larger spin
  steepens the spectrum further.

### 3. Who escapes
- **Trend.** The light body escapes less preferentially as n grows. A body of mass 4 with two unit masses never
  escapes at n = ½ (0 of 452 escapes), but escapes 2–6% of the time for n ≥ 4/3.
- **Preparation memory is confined to prompt encounters.** Matched ensembles had identical E = −1, L/L₀ = 0.3 or 0.7,
  masses (1,1,1), (1,1,½), (1,1,2), and n = 1, 3/2 (6,000 starts each), prepared both as rotating triangles and as
  scattering starts:

| Subset | χ² between preparations |
|---|---|
| all runs | 938 (12 cells) |
| ≥ 10 exchanges | 71 (12) |
| ≥ 30 exchanges | **6.0 (9)** |

  With ≥ 30 exchanges, equal-mass escape probabilities are ⅓ as symmetry requires. The same holds at n = 4/3, 5/3, 1.8
  (χ² ≈ 24 for 19 cells). Resonant outcomes depend only on the conserved quantities.
- **Formulas.** With binary B = (a, b) left by escaper s, the candidates are:
  - 2D: P_s ∝ μ_B (m_a m_b)^(2/n) (arXiv:2608.30414 Eq. 16 for n = 1);
  - 3D: P_s ∝ [μ_B (m_a m_b)^(2/n)]^(3/2) (Eq. 17 for n = 1).

  On resonant runs the 3D form fits at moderate spin and the 2D form does not: at L/L₀ = 0.3 and 0.7 over n = 1 and
  3/2, χ² is 17 (8 cells) and 18 (7) for 3D, against 257 and 235 for 2D. At n = 1 the paper found the same for its own
  planar runs; here it carries over to other n.
- **Map over spin and n** (rotating starts, resonant runs, masses (1,1,½) and (1,1,2); χ² of the 3D form, cells in
  brackets):

| n | L/L₀ ≈ 0.1 | 0.3–0.7 | 1.0 | 1.5–2.0 |
|---|---|---|---|---|
| 1 | 82 (2) | 17 (6) | 44 (2) | 722 (4) |
| 4/3 | 1 (2) | 17 (6) | 77 (2) | 20 (3) |
| 3/2 | 21 (2) | 39 (6) | 13 (2) | 2 (2) |
| 5/3 | 2 (2) | 7 (6) | 5 (2) | 4 (2) |
| 1.8 | 0.5 (2) | 14 (6) | 0 (1) | 1 (2) |

  - The formula holds across L/L₀ = 0.1–2 for n ≥ 5/3.
  - For Newton it holds only in a middle window. At L = 2 L₀ the light body escapes with probability 0.67, against
    0.88 predicted.
  - At L = 0 no formula fits for n ≤ 1.
  - Where it fits, it is approximate: χ² ≈ 2–6 per cell, deviations up to ~0.05 in probability.
  - Steeper force laws mix more per encounter (result 4), which is what statistical theories assume.

### 4. Chaos per encounter
- **Method.** Each start was rerun with the third body moved by δ. A run counts as "regular" if it has the same
  escaper and |ΔE_b/E_b| < 10⁻³. k*(δ) is the number of pair exchanges at which half the runs are regular
  (logistic fit). The per-exchange amplification is Λ = exp(−1/(dk*/d ln δ)).
- **Results** (8,000 starts per n, δ = 10⁻⁶, 10⁻⁸, 10⁻¹⁰, bootstrap 16–84%; values for n ≥ 5/3 from δ = 10⁻⁷, 10⁻¹⁰
  with 5,000–20,000 starts):

| n | ½ | 0.6 | ¾ | 0.9 | 1 | 4/3 | 3/2 | 5/3 | 1.8 | 1.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Λ | 2.55 [2.42, 2.66] | 2.30 [2.21, 2.35] | 2.46 [2.39, 2.52] | 2.56 [2.52, 2.62] | 2.41 [2.37, 2.43] | 2.72 [2.69, 2.77] | 5.03 [4.89, 5.18] | ~9.6 | ≳9 | ≳9 |

  (the top values are limited by k* reaching ~1, so read them as lower bounds).
- **The raw regular fraction is non-monotonic** in n: 4% (½), 20% (1), ~41% (3/2–1.6), 2.7% (1.9). That is a mixing
  effect, because lifetimes shrink with n. At a fixed number of exchanges it falls monotonically: after 5–10
  exchanges ~50% for n ≤ 4/3, then 24% (3/2), 16% (5/3), 4% (1.75), 1.2% (1.8), 0.1% (1.9).
- **Mechanisms ruled out:**
  - *Bertrand dip.* Orbit-precession shear |2π/(2−n) − 2π/√(2−n)| vanishes only at n = 1 (closed Kepler orbits).
    The predicted minimum of Λ at n = 1 is absent; Λ is flat within ±0.15 for n = ½–4/3.
  - *Near-head-on pair passages.* Pericentres with ℓ = |L|/L_max < 0.03 make up 2–6% of passes for n ≤ 3/2 but only
    0.03–0.07% for n ≥ 5/3, exactly where chaos grows. Within each n (logistic regression, ~8,000 starts), a head-on
    pass costs no more predictability than an ordinary pericentre. The n-dependence sits in the per-exchange term
    (coefficients −0.30, −0.29, −0.47, −0.87, −1.23, −1.37 for n = ¾, 1, 4/3, 3/2, 5/3, 1.8).
- This points to the global geometry of the size-and-shape dynamics. At n = 2 the zero-energy Jacobi–Maupertuis metric
  on the shape sphere is negatively curved almost everywhere (Montgomery). The curvature as a function of n has not
  been computed here.

### 5. Other observations
- Median lifetime falls with n: 344 (½), 50 (¾), 34 (1), 8.4 (4/3), 4.8 (3/2), ≈ 3.6 (≥ 1.6) crossing times.
- At n = ¼ only 0.5% of starts escape within 10³ crossing times (predicted tail exponent 0.22).

## Limitations
- Planar motion only.
- For n > 1, only the McGehee exponents n = 2 − 2/p are covered. n = 1.1–1.25 could not be integrated reliably
  without regularization.
- Cold, rotating and scattering ensembles from fixed families. "Resonant" is a threshold choice (≥ 30 exchanges;
  results at ≥ 20 show the same pattern with larger χ²).
- Lifetimes are censored at 10³ (10⁴) crossing times.
- "Regular" is an outcome-based proxy for predictability, not a Lyapunov exponent.
- The 3D formula's success in a planar problem is empirical here, as it was in arXiv:2608.30414 at n = 1.

## Corrections made during the work
- An early derivation multiplied the 2D escape formula by the escaper's reduced mass. That was an algebra slip (a
  dropped velocity factor), and it led to the claim that the theory fails away from Newton. That claim was also based
  on runs that included prompt encounters, and it was withdrawn once only resonant runs were compared.
- One lifetime-tail value (n = 4/3) was first quoted from the wrong time window. All tail numbers above come from one
  script (`a10_checks.py`).
- Both are recorded in `notes/logbook.md`.

## Related work
- J. J. Monaghan, MNRAS 176, 63 (1976): statistical theory of three-body disruption.
- N. C. Stone & N. W. C. Leigh, Nature 576, 406 (2019): ergodic closed-form solution.
- B. Kol, arXiv:2002.11496: flux-based statistical theory.
- Manwadkar, Trani & Leigh, MNRAS 497, 3694 (2020): Lévy flights and lifetime tails.
- Manwadkar, Kol, Trani & Leigh, MNRAS 506, 692 (2021): tests of the flux theory.
- arXiv:1004.2506 and arXiv:0907.1773: −5/3 lifetime tails (differential) and Lévy flights.
- Trani et al., arXiv:2403.03247: isles of regularity.
- Dandekar et al., arXiv:2608.30414: planar three-body problem, theory vs simulation, including the future-work
  directions quoted above.
- arXiv:2410.15410: post-Newtonian terms reduce three-body chaos. Those terms are velocity-dependent, not a power-law
  change.
- R. Montgomery, strong-force (1/r²) three-body problem and the negatively curved shape sphere.
- R. McGehee, Comment. Math. Helv. 56 (1981): regularizability of binary collisions for power-law forces.

## Reproducing
Python 3.11, NumPy 1.26, Numba (0.60 on Modal, 0.68 locally), SciPy for the KS tests. Run everything from `code/`.
The production runs used Modal (`python -m modal run modal_jobs/<job>.py --exp <name>`). Each job writes raw results
to `code/results/<exp>.jsonl` (~600 MB in total; not in the repository). The analysis scripts read those files.
The printed output of every analysis script is kept in `code/results/A*.txt`; every number quoted above comes from
those files. The per-integration data (~2M rows, ~79 MB as compressed CSV; columns listed in `make_compact.py`) is
not in the repository and is available on request.

| Exp. | What | Job | Analysis | Integrations | Core-h | Wall |
|---|---|---|---|---|---|---|
| B0–B3 | integrator checks (energy, tolerance, regularization, matched starts) | `b0_bench.py` … `b3_check.py` (local) | printed | ~1k | <0.5 | ~25 min |
| E1 | equal masses, L = 0, 11 exponents, 20k starts + 10⁻⁷ nudge | `tb_modal.py --exp E1` | `a1_analyse.py`, `a3_controls.py`, `a10_checks.py`, `a5_EbLb.py` | 404k | 11.6 | 4.4 min |
| E2 | masses (1,1,μ), μ = ¼…4, L = 0 | `tb_modal.py --exp E2` | `a1_analyse.py`, `a2_e2_split.py`, `a8_formulas.py` | 112k | 3.2 | ~5 min |
| E3 | long tails to 10⁴ t_cr | `tb_modal.py --exp E3` | `a4_tails_lyap.py`, `a10_checks.py` | 12k | 3.0 | 2.8 min |
| E4 | nudge sizes 10⁻⁴, 10⁻¹⁰ | `tb_modal.py --exp E4` | `a4_tails_lyap.py` | 140k | 2.3 | 2.7 min |
| E5 | Bertrand-dip test, Λ(n) | `tb_modal2.py --exp E5` | `a6_round2.py` | 224k | 8.4 | 4.2 min |
| E6 | rotating starts q = 0.1, 0.5 | `tb_modal2.py --exp E6` | `a6_round2.py e6`, `a8_formulas.py` | 144k | 7.7 | 4.1 min |
| E7 | tiny spins q = 0, 10⁻³, 10⁻² | `tb_modal2.py --exp E7` | `a10_checks.py` | 72k | 0.9 | 0.7 min |
| E8 | instrumented L = 0 runs (ρ_min, pericentres) | `tb_modal3.py --exp E8` | `a7_round3.py` | 112k | 1.9 | 1.4 min |
| E9 | matched ensembles, n = 1, 3/2 | `tb_modal3.py --exp E9` | `a7_round3.py`, `a8_formulas.py`, `a9_formula_map.py` | 144k | 1.3 | 0.8 min |
| E10 | formula map over L/L₀ and n | `tb_modal3.py --exp E10` | `a9_formula_map.py` | 632k | 6.2 | 2.1 min |

The analysis outputs quoted above are in `code/results/A*.txt`. `notes/working_notes.md` is the full chronological
write-up, including superseded results. `notes/logbook.md` is the run-by-run log with estimated vs actual run times.

## Open questions
1. A derivation of the ρ² law for approaches to total collapse, or equivalently why the dynamics underweights
   near-collapse configurations by ρⁿ relative to the ergodic measure. McGehee's blow-up of triple collision is the
   natural tool.
2. An outcome theory with explicit L-dependence. The 3D form fails at both spin extremes for Newton but holds
   throughout for steep forces.
3. The curvature of the reduced dynamics as a function of n, to test whether the rise of Λ above n ≈ 4/3 is geometric.
4. The 3D (non-planar) problem under the same force laws.
