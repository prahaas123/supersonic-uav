# Aerodynamic Design of a Small-Scale Supersonic UAV

Scripts, OpenFOAM templates, and outputs for the aerodynamic design of a 20 kg Mach 1.5 supersonic UAV.

## Repository Structure

### [0-tools/](0-tools/)

Shared geometry, post-processing, and verification utilities.

- `create_uav.py` — Parametric OpenVSP UAV geometry and STL generator.
- `metrics.py` — Parses OpenFOAM force/moment logs and checks convergence.
- `post_process.py` — Generates ParaView flow visuals and convergence plots for optimization cases.
- `cores.py` — Core-scaling benchmark and plotting script.
- `grid_independence.py` / `grid_independence.sh` — Mesh refinement study driver and Slurm script.

### [0-results/](0-results/)

Collected outputs, CSVs, trained surrogates, and plots from each design stage.

- `0-initial-sizing/` — Weight estimate and constraint diagram plots.
- `1-optimization/` — Core scaling, grid independence, and optimization-round results and plots.
- `2-inlet-design/` — S-duct DSE results and selected inlet plots/metrics.
- `3-detail-design/` — Detail-design CFD polar CSV and grid-independence results.
- `4-structural design/` — VSPAERO vs. CFD comparison plot.

### [1-initial-sizing/](1-initial-sizing/)

Preliminary sizing and mission estimation.

- `constraint-analysis.py` — Fixed-thrust, rail-launch constraint diagram.
- `weight-estimate.py` — Interactive mass budget, climb, and range/endurance estimator.

### [2-optimization/](2-optimization/)

Surrogate-based supersonic wing planform optimization.

- `dse.py` / `dse_run.sh` — Latin hypercube sampling over 14 wing variables and Slurm array launcher.
- `supersonic_run.py` / `supersonic_run.sh` — Single-case `rhoCentralFoam` runner and Slurm script.
- `surrogate.py` — Fits Gaussian process surrogates (lift, drag, pitching moment) with 5-fold CV.
- `optimize.py` — Differential evolution on the surrogates to propose constrained infill candidates.
- `surrogate_round.sh` — Automated loop running surrogate fitting, optimization, and infill CFD rounds.
- `case_template_supersonic/` — OpenFOAM `rhoCentralFoam` case template.

### [3-inlet-design/](3-inlet-design/)

Dorsal S-duct inlet design space exploration.

- `build_inlet.py` — Parametric 5-variable S-duct geometry generator with validity checks.
- `run_inlet.py` / `run_inlet.sh` — Single-case `rhoSimpleFoam` runner and Slurm script.
- `dse.py` / `dse_run.sh` — Latin hypercube sampling driver and Slurm array launcher.
- `case_template_inlet/` — OpenFOAM `rhoSimpleFoam` case template.

### [4-detail-design/](4-detail-design/)

Full-configuration subsonic and supersonic aerodynamic analysis.

- `build_uav.py` — Builds the detailed UAV geometry (wing, fin, inlet, area-ruled fuselage, choked plug).
- `subsonic_run.py` / `subsonic_detail_run.sh` — Subsonic/transonic `rhoSimpleFoam` runner and Slurm script.
- `supersonic_detail_run.py` / `supersonic_detail_run.sh` — Supersonic `rhoCentralFoam` runner and Slurm script.
- `detail_post.py` — ParaView visualization and post-processing for detail-design cases.
- `case_template_subsonic/` — OpenFOAM `rhoSimpleFoam` case template.
- `detail_template_supersonic/` — OpenFOAM `rhoCentralFoam` case template.
