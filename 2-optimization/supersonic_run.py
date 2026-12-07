import os
import sys
import subprocess
import shutil
import re
import json
import math
import time
from PyFoam.RunDictionary.SolutionDirectory import SolutionDirectory
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile
from PyFoam.Execution.BasicRunner import BasicRunner

TOOLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "0-tools")
sys.path.insert(0, TOOLS_DIR)

import metrics
from create_uav import create_uav_model, reference_values, FUSELAGE_X_LOCATION

CASE_TEMPLATE = "case_template_supersonic"
ALTITUDE_M    = 15000.0     # [m]
MACH          = 1.5
NP            = 50           # MPI processes
END_TIME      = 0.02        # [s]
WRITE_INTERVAL = END_TIME    # [s] fields written only at the final time

HALF_MODEL    = True
SYMMETRY      = 2.0 if HALF_MODEL else 1.0

GAMMA         = 1.4
R_GAS         = 8314.46 / 28.96  # molWeight of thermophysicalProperties
SUTHERLAND_AS = 1.458e-6
SUTHERLAND_TS = 110.0

# Exhaust: supersonic mass-flow inlet on the flat fuselage base delivering THRUST_N (notes.md engine data)
THRUST_N      = 343.75           # [N] mdot U + (p - p_inf) A
MDOT_EXHAUST  = 0.2635 + 0.0216  # [kg/s] air + fuel
T0_EXHAUST    = 2250.0           # [K]
EXHAUST_TURB_INTENSITY = 0.01
EXHAUST_VISC_RATIO     = 10.0
EXHAUST_BOX   = (0.05, 1.0, 0.15)    # plume box: [m] ahead of the base, behind it, half width

UAV_PARAMS = dict(
    x_location=0.0,
    y_rotation=1.5,
    seg1root_chord=1.6,
    seg1_taper=0.5,
    seg1_span=0.3,
    seg1_sweep=70.0,
    seg1_twist=-0.75,
    seg1_dihedral=0.0,
    seg2_taper=0.2,
    seg2_span=0.5,
    seg2_sweep=48.0,
    seg2_twist=-2.5,
    seg2_dihedral=0.0,
    # Airfoils (double wedge)
    tc_root=0.025,
    tc_break=0.035,
    tc_tip=0.050,
    thick_loc=0.5,
    wing_tess_w=101,
    seg1_tess_u=35,
    seg2_tess_u=35,
)

def main():
    atm   = isa_atmosphere(ALTITUDE_M)
    u_inf = MACH * atm["a"]

    print(f"Mach {MACH} | {ALTITUDE_M/1000:.0f} km ISA | U={u_inf:.1f} m/s | "
          f"p={atm['p']} Pa | T={atm['T']} K | rho={atm['rho']} kg/m3")

    results = design_point(atm, u_inf)
    if results is None:
        print("Run did not produce metrics.")
        return 1
    return 0 if results.get("converged") else 2

def design_point(atm, u_inf, uav_params=UAV_PARAMS, job_directory="./design_baseline"):
    job_id = os.path.basename(os.path.normpath(job_directory))

    print(f"\n{'='*40}")
    print(f"Starting Simulation: {job_id}")
    print(f"{'='*40}")

    print("[1/6] Preparing case from template and generating UAV STL (OpenVSP)...")
    refs = prepare(job_directory, atm, u_inf, uav_params)
    if refs is None:
        print(f"Error: Failed to prepare case for {job_id}. Skipping...")
        return write_failure(job_directory, "prepare_failed")

    print("[2/6] Generating mesh (snappyHexMesh)...")
    t_start = time.perf_counter()
    try:
        if not mesh(job_directory):
            print(f"Error: Meshing failed to produce polyMesh for {job_id}. Skipping...")
            return write_failure(job_directory, "mesh_failed", refs)
    except Exception as e:
        print(f"Exception during meshing: {e}")
        return write_failure(job_directory, "mesh_failed", refs)
    t_meshed = time.perf_counter()

    print("[3/6] Solving (rhoCentralFoam)...")
    try:
        if not solve(job_directory):
            print(f"Error: Solver failed to complete for {job_id}. Skipping...")
            return write_failure(job_directory, "solve_failed", refs)
    except Exception as e:
        print(f"Exception during solving: {e}")
        return write_failure(job_directory, "solve_failed", refs)
    t_solved = time.perf_counter()

    timings = {
        "mesh_time_s":  round(t_meshed - t_start, 1),
        "solve_time_s": round(t_solved - t_meshed, 1),
        "total_time_s": round(t_solved - t_start, 1),
    }

    print("[4/6] Extracting converged metrics...")
    results = metrics.write_metrics(job_directory, symmetry_factor=SYMMETRY,
                                    extra={**refs, **timings, "flow": flow_conditions(atm, u_inf, refs)})
    results.update(exhaust_thrust(job_directory))
    write_json(job_directory, results)

    if not results.get("converged"):
        print(f"WARNING: {job_id} did not meet the convergence tolerance "
              f"(drag drift {results.get('drag_drift_pct')} %). "
              f"Treat this result as unusable.")

    print("[5/6] Post processing (monitor plots, Paraview scenes, summary)...")
    try:
        plot_monitors(job_directory, results)
        plot_residuals(job_directory)
    except Exception as e:
        print(f"Monitor plots failed: {e}")
    post_process(job_directory)
    text = summary(read_json(job_directory))
    print(text)
    with open(os.path.join(job_directory, "summary.txt"), "w") as fh:
        fh.write(text)
    results = read_json(job_directory)

    print("[6/6] Cleaning up mesh/processor files...")
    cleanup(job_directory)

    print(f"Successfully completed {job_id}!")
    return results

def write_failure(job_directory, status, refs=None):
    os.makedirs(job_directory, exist_ok=True)
    with open(os.path.join(job_directory, "metrics.json"), "w") as fh:
        json.dump({"case": os.path.abspath(job_directory), "status": status,
                   "converged": False, **(refs or {})}, fh, indent=2)
    cleanup(job_directory)
    return None

def isa_atmosphere(altitude_m):
    g0 = 9.80665;  R = 287.058;  gamma = 1.4
    T0 = 288.15;   p0 = 101325.0
    L  = -0.0065;  h_tp = 11000.0

    if altitude_m <= h_tp:
        T = T0 + L * altitude_m
        p = p0 * (T / T0) ** (-g0 / (L * R))
    else:
        T_tp = T0 + L * h_tp
        p_tp = p0 * (T_tp / T0) ** (-g0 / (L * R))
        T    = T_tp
        p    = p_tp * math.exp(-g0 * (altitude_m - h_tp) / (R * T_tp))

    rho = p / (R * T)
    a   = math.sqrt(gamma * R * T)
    mu  = 1.458e-6 * T**1.5 / (T + 110.4)
    nu  = mu / rho
    return dict(T=round(T,4), p=round(p,2), rho=round(rho,6), a=round(a,4), mu=mu, nu=nu)

def exhaust_conditions(atm, area):
    # Supersonic exit at T0_EXHAUST with mdot U + (p - p_inf) A = THRUST_N (U, p and T all fixed at the inlet)
    cp = GAMMA * R_GAS / (GAMMA - 1.0)
    mdot, p_inf = MDOT_EXHAUST, atm["p"]
    thrust = lambda U: mdot * U + mdot * R_GAS * (T0_EXHAUST - U * U / (2.0 * cp)) / U - p_inf * area
    lo, hi = math.sqrt(2.0 * GAMMA * R_GAS * T0_EXHAUST / (GAMMA + 1.0)), math.sqrt(2.0 * cp * T0_EXHAUST)
    if not thrust(lo) <= THRUST_N < thrust(hi * (1.0 - 1e-9)):
        raise ValueError(f"no supersonic exhaust gives {THRUST_N} N from {area * 1e4:.2f} cm2 "
                         f"(sonic exit {thrust(lo):.1f} N)")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if thrust(mid) < THRUST_N else (lo, mid)
    U = 0.5 * (lo + hi)
    T = T0_EXHAUST - U * U / (2.0 * cp)
    p = mdot * R_GAS * T / (U * area)
    rho = p / (R_GAS * T)
    k = 1.5 * (EXHAUST_TURB_INTENSITY * U) ** 2
    nut = EXHAUST_VISC_RATIO * SUTHERLAND_AS * T ** 1.5 / (T + SUTHERLAND_TS) / rho
    return dict(exhaust_area=area, mdot_exhaust=mdot, T0_exhaust=T0_EXHAUST, U_exhaust=U, T_exhaust=T,
                p_exhaust=p, rho_exhaust=rho, mach_exhaust=U / math.sqrt(GAMMA * R_GAS * T),
                k_exhaust=k, omega_exhaust=k / nut, thrust_target=THRUST_N)

def flow_conditions(atm, u_inf, refs):
    # Freestream, geometry and exhaust values for post_process.py (metrics.json "flow")
    p, T = atm["p"], atm["T"]
    mach = u_inf / math.sqrt(GAMMA * R_GAS * T)
    iso = 1.0 + 0.5 * (GAMMA - 1.0) * mach ** 2
    return dict(mach=mach, altitude_m=ALTITUDE_M, half_model=HALF_MODEL, symmetry_factor=SYMMETRY,
                gamma=GAMMA, R=R_GAS, sutherland_As=SUTHERLAND_AS, sutherland_Ts=SUTHERLAND_TS,
                p_inf=p, T_inf=T, rho_inf=atm["rho"], V_inf=u_inf, q_inf=0.5 * atm["rho"] * u_inf ** 2,
                p0_inf=p * iso ** (GAMMA / (GAMMA - 1.0)), T0_inf=T * iso,
                x_nose=FUSELAGE_X_LOCATION, cg=[refs["cg_x"], 0.0, 0.0], exhaust_box=exhaust_box(refs),
                **{k: refs[k] for k in ("fuselage_end_x", "root_te_x", "tip_te_x", "semi_span", "wing_z")},
                **exhaust_conditions(atm, refs["exhaust_area"]))

def exhaust_box(refs):
    up, down, hw = EXHAUST_BOX
    x = refs["fuselage_end_x"]
    return [[x - up, -hw, -hw], [x + down, hw, hw]]

def prepare(job_directory, atm, u_inf, uav_params):
    try:
        refs = reference_values(uav_params)

        if os.path.exists(job_directory):
            shutil.rmtree(job_directory)
        SolutionDirectory(CASE_TEMPLATE).cloneCase(job_directory)

        dpd = ParsedParameterFile(f"{job_directory}/system/decomposeParDict")
        dpd["numberOfSubdomains"] = NP
        dpd.writeFile()

        cd = ParsedParameterFile(f"{job_directory}/system/controlDict")
        cd["endTime"]       = END_TIME
        cd["writeInterval"] = WRITE_INTERVAL
        fc = cd["functions"]["forceCoeffs"]
        cofr = f"({refs['cg_x']:.6g} 0 0)"
        fc["magUInf"]   = u_inf
        fc["lRef"]      = refs["ref_chord"]
        fc["Aref"]      = refs["ref_area"]
        fc["rhoInf"]    = atm["rho"]
        fc["pRef"]      = atm["p"]
        fc["CofR"]      = cofr
        for name in ("forces", "forces_exhaust"):
            cd["functions"][name]["CofR"]   = cofr
            cd["functions"][name]["rhoInf"] = atm["rho"]
            cd["functions"][name]["pRef"]   = atm["p"]
        cd.writeFile()

        TI, L_mix, Cmu = 0.001, 0.02, 0.09
        k_inf     = 1.5 * (TI * u_inf) ** 2
        omega_inf = k_inf**0.5 / (Cmu**0.25 * L_mix)
        ex = exhaust_conditions(atm, refs["exhaust_area"])
        os.makedirs(os.path.join(job_directory, "0", "include"), exist_ok=True)
        vars_path = os.path.join(job_directory, "0", "include", "freeStreamVars")
        with open(vars_path, "w") as f:
            f.write(f"Uinf  ({u_inf:.6g} 0.0 0.0);\n")
            f.write(f"pInf  {atm['p']:.6g};\n")
            f.write(f"Tinf  {atm['T']:.6g};\n")
            f.write(f"rhoInf {atm['rho']:.6g};\n")
            f.write(f"kinf  {k_inf:.6g};\n")
            f.write(f"omegaInf {omega_inf:.6g};\n")
            f.write(f"mdotExhaust {ex['mdot_exhaust'] / SYMMETRY:.8g};\n")
            f.write(f"UExhaust ({ex['U_exhaust']:.8g} 0 0);\n")
            f.write(f"pExhaust {ex['p_exhaust']:.8g};\n")
            f.write(f"TExhaust {ex['T_exhaust']:.8g};\n")
            f.write(f"rhoExhaust {ex['rho_exhaust']:.8g};\n")
            f.write(f"kExhaust {ex['k_exhaust']:.8g};\n")
            f.write(f"omegaExhaust {ex['omega_exhaust']:.8g};\n")

        lo, hi = exhaust_box(refs)
        os.makedirs(os.path.join(job_directory, "system", "include"), exist_ok=True)
        with open(os.path.join(job_directory, "system", "include", "exhaustBox"), "w") as f:
            f.write("exhaustBox { type searchableBox; min (%.6g %.6g %.6g); max (%.6g %.6g %.6g); }\n"
                    % (*lo, *hi))
        open(os.path.join(job_directory, f"{os.path.basename(os.path.normpath(job_directory))}.foam"), "w").close()

        # Geometry: generate the UAV STL into the case
        stl_path = os.path.join(job_directory, "constant", "triSurface", "uav.stl")
        if not create_uav_model(stl_path=stl_path, **uav_params):
            return None

        return refs
    except Exception as e:
        print(f"Exception during preparation: {e}")
        return None

def mesh(job_directory):
    COMMANDS = [
        f"surfaceFeatureExtract -case {job_directory}",
        f"blockMesh -case {job_directory}",
        f"decomposePar -case {job_directory}",
        f"mpirun -np {NP} snappyHexMesh -parallel -overwrite -case {job_directory}",
        f"reconstructParMesh -constant -case {job_directory}",
        f"rm -rf {job_directory}/processor*",
    ]
    
    for command in COMMANDS:
        print(f"  -> Executing: {command}")
        result = subprocess.run(command, shell=True, executable='/bin/bash')
        if result.returncode != 0:
            print(f"Meshing step failed on command: {command}")
            return False

    return os.path.isdir(f"{job_directory}/constant/polyMesh")

def solve(job_directory):
    COMMANDS = [
        f"decomposePar -case {job_directory}",
        f"mpirun -np {NP} rhoCentralFoam -parallel -case {job_directory}",
        f"reconstructPar -latestTime -case {job_directory}",
    ]

    for command in COMMANDS:
        runner = BasicRunner(argv=command.split())
        runner.start()
        if not runner.runOK():
            raise Exception(f"{command} failed")

    subprocess.run(f"rm -rf {job_directory}/processor*", shell=True)

    # Check at least one time dir beyond 0 was written
    time_dirs = [d for d in os.listdir(job_directory)
                 if os.path.isdir(f"{job_directory}/{d}") and _is_float(d) and float(d) > 0]
    return len(time_dirs) > 0

def _is_float(s):
    try: float(s); return True
    except ValueError: return False

def read_json(job_directory):
    try:
        with open(os.path.join(job_directory, "metrics.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}

def write_json(job_directory, data):
    with open(os.path.join(job_directory, "metrics.json"), "w") as fh:
        json.dump(data, fh, indent=2)

def exhaust_thrust(job_directory):
    # Gross thrust delivered by the exhaust: -(pressure force + momentum flux) along x, complete aircraft
    import numpy as np
    tf, F = metrics._read_dat(job_directory, "forces_exhaust", "force.dat", 4)
    tm, M = metrics._read_dat(job_directory, "exhaust_momentum", "surfaceFieldValue.dat", 2)
    if tf is None or tm is None:
        return {}
    st = metrics.window_stats(tf, -SYMMETRY * (F[:, 3] + np.interp(tf, tm, M[:, 0])))
    return {"exhaust_thrust_N": st["value"], "exhaust_thrust_std_N": st["std"]} if st else {}

def histories(job_directory):
    import numpy as np
    out = {}
    t, F = metrics._read_dat(job_directory, "forces", "force.dat", 4)
    if t is not None:
        out["Drag [N]"] = (t, SYMMETRY * F[:, 0])
        out["Lift [N]"] = (t, SYMMETRY * F[:, 2])
        out["L over D"] = (t, F[:, 2] / np.where(F[:, 0] == 0.0, np.nan, F[:, 0]))
    t, M = metrics._read_dat(job_directory, "forces", "moment.dat", 4)
    if t is not None:
        out["Pitch moment [N m]"] = (t, SYMMETRY * M[:, 1])
    t, C = metrics._read_dat(job_directory, "forceCoeffs", "coefficient.dat", 8)
    if t is not None:
        for name, col in metrics.COEFF_COLS.items():
            out[name] = (t, SYMMETRY * C[:, col - 1])
    tf, F = metrics._read_dat(job_directory, "forces_exhaust", "force.dat", 4)
    tm, M = metrics._read_dat(job_directory, "exhaust_momentum", "surfaceFieldValue.dat", 2)
    if tf is not None and tm is not None:
        out["Exhaust thrust [N]"] = (tf, -SYMMETRY * (F[:, 3] + np.interp(tf, tm, M[:, 0])))
    return out

def plot_monitors(job_directory, m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(job_directory, "plots"), exist_ok=True)
    for title, (t, y) in histories(job_directory).items():
        t_cut = t[0] + (1.0 - metrics.TAIL_FRACTION) * (t[-1] - t[0])
        window = t >= t_cut
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(t, y, linewidth=1.0, label=f"mean {float(y[window].mean()):.5g}")
        ax.axvspan(t_cut, t[-1], color="0.6", alpha=0.25,
                   label=f"averaging window (last {100 * metrics.TAIL_FRACTION:.0f} %)")
        if title.startswith("Exhaust") and m.get("flow"):
            ax.axhline(m["flow"]["thrust_target"], color="k", linestyle="--", linewidth=1.0,
                       label=f"target {m['flow']['thrust_target']:g} N")
        lo, hi = float(y[window].min()), float(y[window].max())
        pad = max(8.0 * (hi - lo), 0.05 * max(abs(lo), abs(hi)), 1e-9)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title)
        ax.set_xlabel("Time [s]")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=8)
        fig.savefig(os.path.join(job_directory, "plots", "plot_" + re.sub(r"[^A-Za-z0-9_+-]", "_", title) + ".png"),
                    dpi=160, bbox_inches="tight")
        plt.close(fig)

def plot_residuals(job_directory):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(job_directory, "postProcessing", "residuals", "*", "solverInfo.dat")),
                   key=metrics._start_time)
    res = {}
    for path in files:
        lines = open(path).read().splitlines()
        head = next((l for l in lines if l.startswith("# Time")), None)
        if head is None:
            continue
        cols = head[1:].split()
        for l in lines:
            w = l.split()
            if l.startswith("#") or len(w) != len(cols):
                continue
            for i, c in enumerate(cols):
                if c.endswith("_initial"):
                    ts, vs = res.setdefault(c[:-len("_initial")], ([], []))
                    if not ts or float(w[0]) > ts[-1]:
                        ts.append(float(w[0]))
                        vs.append(float(w[i]))
    if not res:
        return
    os.makedirs(os.path.join(job_directory, "plots"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (ts, vs) in sorted(res.items()):
        ax.semilogy(ts, vs, linewidth=0.8, label=name)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Initial residual"); ax.set_title("Residuals")
    ax.grid(True, which="both", linestyle="--", alpha=0.5); ax.legend()
    fig.savefig(os.path.join(job_directory, "plots", "residuals.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

def post_process(job_directory):
    job_id = os.path.basename(os.path.normpath(job_directory))
    log = os.path.join(job_directory, "log.pvbatch")
    command = (f"LIBGL_ALWAYS_SOFTWARE=1 pvbatch --force-offscreen-rendering "
               f"{os.path.join(TOOLS_DIR, 'post_process.py')} {job_directory}/{job_id}.foam "
               f"{job_directory}/images > {log} 2>&1")
    if subprocess.run(command, shell=True, executable='/bin/bash').returncode != 0:
        print(f"Post-processing failed, last lines of {log}:")
        subprocess.run(f"tail -n 30 {log}", shell=True)

def summary(m):
    lines = [metrics.format_summary(m)]
    f = m.get("flow", {})
    if "exhaust_thrust_N" in m and f:
        lines += ["== Exhaust (fixed mass-flow supersonic inlet on the flat base) ==",
                  f"  {f['mdot_exhaust']:.4f} kg/s, T0 {f['T0_exhaust']:g} K -> U {f['U_exhaust']:.1f} m/s, "
                  f"Mach {f['mach_exhaust']:.3f}, p {f['p_exhaust']:.0f} Pa, T {f['T_exhaust']:.1f} K",
                  f"  gross thrust {m['exhaust_thrust_N']:.2f} N +/- {m['exhaust_thrust_std_N']:.2f} "
                  f"(target {f['thrust_target']:g} N, {100 * (m['exhaust_thrust_N'] / f['thrust_target'] - 1):+.2f} %)",
                  f"  net axial force (drag - thrust) {m.get('drag_N', float('nan')) - m['exhaust_thrust_N']:.2f} N", ""]
    post = m.get("post")
    if post:
        lines += ["== Wall y+ (latest time) =="]
        lines += [f"  {k:<14s} area avg {v['avg']:8.2f}   max {v['max']:9.2f}" for k, v in post["yplus"].items()]
        lines += ["", "== Field extremes (fluid volume) =="]
        lines += [f"  {k:<26s} min {lo:14.6g}   max {hi:14.6g}" for k, (lo, hi) in post["field_range"].items()]
        lp = post.get("low_pressure_cells")
        if lp:
            b = lp["bounds"]
            lines += ["", f"== Cells with p < {lp['limit']:g} Pa: {lp['count']} ==",
                      f"  bounds x {b[0]:.4f} .. {b[1]:.4f}, y {b[2]:.4f} .. {b[3]:.4f}, z {b[4]:.4f} .. {b[5]:.4f} m"
                      if lp["count"] else "  none"]
        lines.append("")
    return "\n".join(lines)

def cleanup(job_directory):
    COMMANDS = [
        f"rm -rf {job_directory}/processor*",
        f"rm -rf {job_directory}/PyFoam*",
    ]
    for command in COMMANDS:
        subprocess.run(command, shell=True, capture_output=True, text=True)

if __name__ == "__main__":
    sys.exit(main())