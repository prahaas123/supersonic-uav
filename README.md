# Aerodynamic Design of a Small-Scale Supersonic UAV

## Overview

- Goal: aerodynamic design of a 20 kg UAV cruising at **Mach 1.5, 15 km altitude**, powered by an air-breathing rotating detonation engine (RDE).
- Process: engine scaling → weight estimate → constraint analysis → parametric geometry → supersonic CFD setup and verification → design space exploration → surrogate-based optimization → detail design.
- Tools: OpenVSP (geometry), OpenFOAM (CFD), Python / scikit-learn / SciPy (sampling, surrogates, optimization), Nibi HPC cluster.

## 1. Propulsion

- Baseline engine: the air-breathing RDE of [doi:10.1007/s00193-024-01185-2](https://doi.org/10.1007/s00193-024-01185-2), burning Jet-A1 fuel.
  - OD 141 mm, ID 110 mm, chamber length 125 / 276 mm.
  - 1014 g/s air + 86.2 g/s fuel (equivalence ratio 1.25) → 1375 N thrust.
- Scaled down for this UAV: 263.5 g/s air + 21.6 g/s fuel → **343.75 N estimated thrust**.
- Engine-only thrust-to-weight of 5–12 → engine mass of 2.9–7.0 kg (4.38 kg used below).

## 2. Weight estimation

- MTOW = engine + structure + payload + fuel = **20 kg**.
- Structure plus systems (excluding engine) taken as 5.62 kg: 3.37 kg of structure (2.22 kg airframe from the structural model, 0.70 kg inlet and S-duct, 0.45 kg engine mounts) and 2.25 kg of systems → 10.0 kg available for payload and fuel.
- Fuel mass chosen as 7 kg (8.75 L of Jet-A1), leaving 3 kg for payload → approx. 365 km range and 15 min endurance, including the climb from launch to Mach 1.5 at 15 km (2.17 kg of fuel, 109 s, 17 km).

![Weight estimate](0-results/0-initial-sizing/weight-estimate-charts.png)

## 3. Constraint analysis

- Fixed-thrust constraint diagram for a rail-launched vehicle: thrust-to-weight fixed at 1.75 (343.75 N for 20 kg).
- Allowable wing loading: 50–3500 N/m² → allowable wing area of 0.056–3.92 m².
  - Very broad range due to how the requirements were set.

![Constraint diagram](0-results/0-initial-sizing/constraint-analysis-supersonic.png)

## 4. Parametric geometry

- Fixed fuselage (2.3 m) with a two-segment (cranked) wing built in OpenVSP and generated automatically for each CFD case ([create_uav.py](0-tools/create_uav.py)).
- The Mach cone half-angle at Mach 1.5 is 48.2°, so the wing leading edge is swept at least 50° to stay inside it.
- 14 design variables

## 5. Supersonic CFD setup

- Solver: OpenFOAM `rhoCentralFoam` (density-based, compressible), RANS with the k-ω SST turbulence model.
- Mesh: `snappyHexMesh` on a half model with a symmetry plane, with a refinement box enclosing the shocks and wake.
- Forces are averaged over the final 10 % of each run; a run counts as converged when drift over that window is below 0.2 %.
- Core scaling: 50 cores per case chosen as the best trade-off between wall time and allocation.

![Core scaling](0-results/1-optimization/core_scaling.png)

- Grid independence: refinement level 4 (1.23 M cells) chosen.

![Grid independence](0-results/1-optimization/grid_independence.png)

## 6. Design space exploration

- 512 designs sampled by Latin hypercube over the 14 variables ([dse.py](2-optimization/dse.py)).
- Outputs per design: lift, drag, pitching moment about the CG, force coefficients, y⁺ and flow visualisations. All results are in [dse_results.csv](0-results/1-optimization/dse_results.csv).

## 7. Surrogate modelling and optimization

- Separate Gaussian process surrogates for lift, drag and pitching moment ([surrogate.py](2-optimization/surrogate.py)).
- Validated with 5-fold cross-validation.
- Optimization ([optimize.py](2-optimization/optimize.py)): differential evolution on the surrogates minimizes drag, subject to:
  - lift ≥ weight (196.2 N)
  - drag ≤ 80 % of available thrust (275 N)
  - trimmed CG between 0.25 and 0.45 of the mean aerodynamic chord
  - trailing-edge sweep ≤ 35° on each wing segment (for manufacturability)
- Constraints must hold at the surrogate mean ± 2σ to guard against surrogate error.
- Each round proposes 5 well-spaced candidates. These are run in CFD, added to the data set, and the surrogates are refit. The loop was run 7 times, until R² ≥ 98.5 % for all three surrogates.

![Surrogate cross-validation](0-results/1-optimization/surrogate_cv.png)

- Sobol total-order indices (S_T) on the final surrogates: the fraction of each output's variance caused by each variable, including interactions.
  - Lift and pitching moment are dominated by incidence and twist.
  - Drag is driven by the planform (taper, root chord, span and outer-panel sweep).
  - Thickness affects only drag, mainly through `tc_break`.

| Variable | S_T lift | S_T drag | S_T Cm | Max S_T |
| --- | --- | --- | --- | --- |
| y_rotation | 0.812 | 0.081 | 0.732 | 0.812 |
| seg1_taper | 0.020 | 0.283 | 0.016 | 0.283 |
| seg1root_chord | 0.017 | 0.208 | 0.020 | 0.208 |
| seg1_twist | 0.134 | 0.024 | 0.145 | 0.145 |
| seg1_span | 0.039 | 0.137 | 0.047 | 0.137 |
| seg2_sweep | 0.002 | 0.122 | 0.011 | 0.122 |
| seg2_span | 0.020 | 0.093 | 0.037 | 0.093 |
| seg2_twist | 0.021 | 0.005 | 0.089 | 0.089 |
| tc_break | 0.000 | 0.061 | 0.000 | 0.061 |
| seg1_sweep | 0.002 | 0.020 | 0.056 | 0.056 |
| seg2_taper | 0.003 | 0.027 | 0.019 | 0.027 |
| tc_tip | 0.000 | 0.013 | 0.000 | 0.013 |
| tc_root | 0.000 | 0.010 | 0.001 | 0.010 |
| thick_loc | 0.000 | 0.008 | 0.002 | 0.008 |

## 8. Chosen Design

- Design 543 has the lowest drag of the designs that meet every constraint.
- Drag of 173.0 N (50 % of available thrust), lift of 209.6 N, trimmed CG at 0.362 MAC.

![Design 543](0-results/1-optimization/design543/geometry-diagonal.png)

## 9. Inlet Optimization & Design

- Parametric S-duct model in Python ([build_inlet.py](3-inlet-design/build_inlet.py)), 5 design variables and an automatic geometry validity check.
- CFD case template ([run_inlet.py](3-inlet-design/run_inlet.py)): OpenFOAM `rhoSimpleFoam`, RANS k-ω SST with wall functions. Validated using a baseline design
- Design space exploration: 60 designs sampled by Latin hypercube over the 5 variables ([dse.py](3-inlet-design/dse.py)). No seperate optimizer becuase the design space is small enough.
- Design 39 picked: highest pressure recovery with a mass flow ratio of above 95% (will minimize drag from spillage at the inlet), minimal seperation, and small wetted area (will be lighter structurally)

![Design 39 pressure side view](0-results/2-inlet-design/inlet_design_39/slice-pressure-side.png)

## 10. Detail Aerodynamic Design

- Final aerodynamic surface design.
- Checks on the final design:
  - multiple mach numbers and AoAs
  - static margin from the Cm slope

## Next Steps

- Component placement (fuel tanks, engine, inlet) and a CG envelope with a valid static margin in both subsonic and supersonic flight.

## Repository structure

| Folder | Contents |
| --- | --- |
| [0-tools/](0-tools/) | geometry generation, force metrics, post-processing, core-scaling and grid-independence studies |
| [0-results/](0-results/) | figures, DSE results, trained surrogates and flow images |
| [1-initial-sizing/](1-initial-sizing/) | weight estimate, constraint analysis and performance analysis |
| [2-optimization/](2-optimization/) | low-resoltion supersonic case template, DSE driver, surrogates and optimizer |
| [3-inlet-design/](3-inlet-design/) | inlet design optimization based on RDE requirements |
| [4-detail-design/](4-detail-design/) | higher-resolution subsonic & supersonic case templates, detail aerodynamic validation |
