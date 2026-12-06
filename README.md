# Sophia-173M: Multi-Scale Phase-Burst Biomechanics for NFL Receiver Separation & Draft Scouting

**Official Analytical Submission Pipeline for [NFL Big Data Bowl 2027](https://kaggle.com)**

Full manuscript: [`paper/WRITEUP_FINAL.md`](paper/WRITEUP_FINAL.md) | PDF: [`Sophia_173M.pdf`](Sophia_173M.pdf)

---

## Key Scientific Findings

### 1. In-Game Man-Coverage Separation (N = 895 Isolated 1-on-1 Duels, 2023–2024 Seasons)
* **Decisive Predictive Signal:** The **Sophia Phase-Burst Index** (Echo<sub>high</sub> / Echo<sub>inertial</sub>) exhibits a statistically decisive correlation with receiver separation at pass forward (`separation_at_pass_forward`): **r = +0.2644 (p = 8.75 × 10⁻¹⁶)** — outperforming peak linear route speed (`max_s`, r = -0.010, p = 0.754) by more than an order of magnitude while remaining **>98% orthogonal** to traditional peak velocity metrics.
* **Verified Early-Horizon Forecast (*t*<sub>pass</sub> − 1.0 s, N = 199 Held-Out Duels):** Truncating trajectories 10 frames (1.0 second) prior to quarterback release proves true lead-time forecasting: while pre-break speed correlates negatively with final separation (`early_s_max`: r = -0.1747, p = 0.0136) and acceleration shows zero signal (`early_a_max`: r = +0.0264, p = 0.7113), the **Sophia Phase-Burst Index** surges to **r = +0.3229 (p = 3.2 × 10⁻⁶)** and reduces out-of-sample separation RMSE across 10 game-grouped splits from **1.2015 yds to 1.1568 yds (+0.0447 yds improvement)**.
* **Year-over-Year Biomarker Stability (n = 37 Repeat Receivers, 2023 vs. 2024):** Individual player Phase-Burst profiles demonstrate consistent cross-season reproducibility (r = +0.30).

![Correlation Proof Across 895 Man-Coverage Duels](assets/fig1_correlation_proof_895.png)

---

### 2. Pre-Draft Scouting Contour (N = 136 Drafted Prospects, 2023–2024 Combine Agility Drills)
* **Complementary Explanatory Power:** Evaluated across directional change drills (`THREE_CONE_DRILL`, `SHORT_SHUTTLE`), combining normalized **Sophia Cut-Z** with the official **NGS Athleticism Score** improves rank correlation with NFL **Career Scrimmage Snaps** from **ρ = 0.2924 to ρ = 0.3052** and increases explained variance (R²) of log(1 + Snaps) by **1.14× (+14%)**.
* **Statistical Scope & Power Boundary:** Controlling for `NGS Athleticism Score` in OLS yields a partial p = 0.2673 (N = 136). Accordingly, `Sophia Cut-Z` is positioned strictly as a **complementary biomechanical filter** for identifying late-round *draft steals* (e.g., *Beaux Limmer*, *Calen Bullock*, *Myles Harden*) as additional draft classes accumulate career snaps.

![Star Route Anatomy](assets/fig2_star_route_anatomy.png)

![Cross-Season Biomarker Stability](assets/fig3_season_stability_2023_2024.png)

---

## Repository Structure

```text
sophia-phase-burst/
├── README.md
├── Sophia_173M.pdf                        # Compiled competition manuscript (English)
├── build_reproducible_release.py          # Safe cache exporter (weights_only=True) & -1.0s benchmark
├── requirements.txt                       # Python & PyTorch dependencies
├── src/                                   # Core 14-octave coupled oscillator reservoir (172.92M nodes)
├── scripts/                               # Feature extraction, Combine & Man-Coverage benchmarks
├── caches_safe/                           # Pickle-free primitive tensor caches (weights_only=True)
│   ├── man_coverage_895_safe.pt
│   └── combine_1219_safe.pt
├── examples/                              # Lightweight Quick-Start slice (CSV & Parquet)
├── paper/                                 # Manuscript Markdown & LaTeX source files
│   └── WRITEUP_FINAL.md
└── assets/                                # 300-DPI publication figures (fig1..fig3)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify PyTorch 2.6+ safe caches (weights_only=True), build examples/, and run the -1.0s early-horizon test
python build_reproducible_release.py

# 3. Reproduce the 300-DPI publication figures in assets/
python generate_nfl2027_figures.py
```
