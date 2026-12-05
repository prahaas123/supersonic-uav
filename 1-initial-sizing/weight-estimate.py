import csv
import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

MTOW = 20.0              # Maximum Takeoff Weight (kg)
ENGINE_WEIGHT = 4.38     # Engine weight (kg)
FUEL_FLOW = 0.00615      # Cruise fuel flow rate (kg/s)
U_CRUISE = 442.6         # Cruise speed (m/s) -- M 1.5 at 15,000 m

INIT_STRUCT_WEIGHT = 5.0 # Default structural weight (kg)

G = 9.80665
S_REF = 0.494            # m^2
ENGINE_THRUST = 343.75   # N at M 1.5, 15 km
TSFC = 0.0216 / ENGINE_THRUST
M_DD, M_PEAK = 0.95, 1.10
H_TRANS, H_CRUISE, M_CRUISE = 11000.0, 15000.0, 1.5

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "0-results", "3-detail-design")

def isa(h):
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** (G / (0.0065 * 287.05))
    else:
        T = 216.65
        p = 22632.06 * np.exp(-G * (h - 11000.0) / (287.05 * T))
    return p / (287.05 * T), np.sqrt(1.4 * 287.05 * T)

def load_polars():
    offset = {}
    for f in glob.glob(os.path.join(RESULTS, "*", "*", "metrics.json")):
        d = json.load(open(f))
        if abs(d["flow"]["alpha_deg"]) < 1e-9:
            offset[round(d["flow"]["mach"], 1)] = d["reports"]["CD"] - d["reports"]["CD_airframe"]
    rows = {}
    with open(os.path.join(RESULTS, "results.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(round(float(r["Mach"]), 1), []).append((float(r["CL"]), float(r["CD"])))
    polars = {}
    for m, pts in rows.items():
        cl, cd = np.array(pts).T
        polars[m] = np.polyfit(cl, cd - offset[m], 2)
    return polars

POLARS = load_polars()
SUB_M = sorted(m for m in POLARS if m < 1.0)
SUP_M = sorted(m for m in POLARS if m > 1.0)

def cd_interp(machs, m, cl):
    m = min(max(m, machs[0]), machs[-1])
    i = max(min(np.searchsorted(machs, m), len(machs) - 1), 1)
    m0, m1 = machs[i - 1], machs[i]
    w = (m - m0) / (m1 - m0)
    return (1 - w) * np.polyval(POLARS[m0], cl) + w * np.polyval(POLARS[m1], cl)

def cd_airframe(m, cl):
    if m <= M_DD:
        return cd_interp(SUB_M, m, cl)
    if m >= M_PEAK:
        return cd_interp(SUP_M, m, cl)
    t = (m - M_DD) / (M_PEAK - M_DD)
    w = t * t * (3 - 2 * t)
    return (1 - w) * cd_interp(SUB_M, min(m, 0.9), cl) + w * cd_interp(SUP_M, M_PEAK, cl)

def thrust_avail(h, m):
    return ENGINE_THRUST * (isa(h)[0] / isa(H_CRUISE)[0]) * (m / M_CRUISE)

def envelope(n=200):
    m1 = np.linspace(0.1, 0.9, n)
    m2 = np.linspace(0.9, 1.2, n)[1:]
    m3 = np.linspace(1.2, M_CRUISE, n)[1:]
    h1 = H_TRANS * (m1 - 0.1) / 0.8
    h2 = np.full(len(m2), H_TRANS)
    h3 = H_TRANS + (H_CRUISE - H_TRANS) * (m3 - 1.2) / (M_CRUISE - 1.2)
    return np.concatenate([m1, m2, m3]), np.concatenate([h1, h2, h3])

def fly_climb():
    machs, alts = envelope()
    mass, t, x, fuel = MTOW, 0.0, 0.0, 0.0
    log = [(0.0, 0.0, 0.0, machs[0], alts[0])]
    for i in range(len(machs) - 1):
        mm, hh = 0.5 * (machs[i] + machs[i + 1]), 0.5 * (alts[i] + alts[i + 1])
        rho, a = isa(hh)
        V = mm * a
        q = 0.5 * rho * V * V
        W = mass * G
        D = q * S_REF * cd_airframe(mm, W / (q * S_REF))
        T = thrust_avail(hh, mm)
        ps = (T - D) * V / W
        if ps <= 0:
            raise RuntimeError(f"no excess power at M {mm:.2f}, h {hh:.0f} m")
        v0, v1 = machs[i] * isa(alts[i])[1], machs[i + 1] * isa(alts[i + 1])[1]
        dt = ((alts[i + 1] - alts[i]) + (v1 * v1 - v0 * v0) / (2 * G)) / ps
        dm = TSFC * T * dt
        t += dt; x += V * dt; fuel += dm; mass -= dm
        log.append((fuel, t, x, machs[i + 1], alts[i + 1]))
    return np.array(log)

CLIMB = fly_climb()
CLIMB_FUEL, CLIMB_TIME, CLIMB_DIST = CLIMB[-1, 0], CLIMB[-1, 1], CLIMB[-1, 2]

def mission(fuel_weights):
    in_climb = fuel_weights < CLIMB_FUEL
    cruise_fuel = np.clip(fuel_weights - CLIMB_FUEL, 0.0, None)
    t_cruise = cruise_fuel / FUEL_FLOW
    endurance_s = np.where(in_climb, np.interp(fuel_weights, CLIMB[:, 0], CLIMB[:, 1]), CLIMB_TIME + t_cruise)
    range_m = np.where(in_climb, np.interp(fuel_weights, CLIMB[:, 0], CLIMB[:, 2]), CLIMB_DIST + t_cruise * U_CRUISE)
    return endurance_s / 60.0, range_m / 1000.0

def calculate_available_mass(struct_wt):
    return MTOW - ENGINE_WEIGHT - struct_wt

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))
plt.subplots_adjust(left=0.1, bottom=0.1, right=0.72, top=0.82, hspace=0.6)
ax_slider = plt.axes([0.85, 0.15, 0.04, 0.7])

struct_slider = Slider(
    ax=ax_slider,
    label='Structural\nWeight (kg)',
    valmin=2.0,
    valmax=15.0,
    valinit=INIT_STRUCT_WEIGHT,
    orientation='vertical'
)

top_axes = []

def payload_axis(ax, available_mass):
    sec = ax.secondary_xaxis('top', functions=(lambda f: available_mass - f, lambda p: available_mass - p))
    sec.set_xlabel("Payload Mass (kg)")
    top_axes.append(sec)

def update(val):
    struct_wt = struct_slider.val
    available_mass = calculate_available_mass(struct_wt)

    for sec in top_axes:
        sec.remove()
    top_axes.clear()
    ax1.clear()
    ax2.clear()

    if available_mass <= 0:
        ax1.text(0.5, 0.5, "MTOW Exceeded by Structure/Engine", ha='center', va='center', color='red', fontsize=12)
        ax2.text(0.5, 0.5, "MTOW Exceeded", ha='center', va='center', color='red', fontsize=12)
    else:
        fuel_weights = np.linspace(0, available_mass, 400)
        endurance_mins, range_km = mission(fuel_weights)
        climb_x = min(CLIMB_FUEL, available_mass)

        for ax, y, color, ylabel, title in (
            (ax1, endurance_mins, 'green', "Endurance (minutes)", "Endurance vs. Fuel Mass"),
            (ax2, range_km, 'darkred', "Range (km)", "Range vs. Fuel Mass"),
        ):
            ax.plot(fuel_weights, y, linewidth=2, color=color)
            ax.fill_between(fuel_weights, y, alpha=0.1, color=color)
            ax.axvspan(0, climb_x, color='grey', alpha=0.15)
            ax.set_xlabel("Fuel Mass (kg)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=42)
            ax.grid(True, linestyle='--', alpha=0.7)
            ax.set_xlim([0, available_mass])
            ax.set_ylim([0, max(y.max(), 1)])
            payload_axis(ax, available_mass)

        ax1.text(climb_x / 2, ax1.get_ylim()[1] * 0.5, "climb\nnot completed", ha='center', va='center', fontsize=8, color='dimgrey')
        fig.suptitle(f"MTOW {MTOW} kg | Engine {ENGINE_WEIGHT} kg | Structure {struct_wt:.1f} kg | Fuel + Payload = {available_mass:.2f} kg\n"
                     f"Launch M 0.1 -> M {M_CRUISE} at {H_CRUISE / 1000:.0f} km: {CLIMB_FUEL:.2f} kg fuel, {CLIMB_TIME:.0f} s, {CLIMB_DIST / 1000:.1f} km",
                     fontsize=10)

    fig.canvas.draw_idle()

struct_slider.on_changed(update)
update(INIT_STRUCT_WEIGHT)
plt.show()