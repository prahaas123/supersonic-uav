"""LIBGL_ALWAYS_SOFTWARE=1 pvbatch --force-offscreen-rendering post_process.py <case.foam> <images_dir>"""

import json
import os
import sys

from paraview import servermanager
from paraview.simple import (OpenFOAMReader, Calculator, Slice, Clip, Reflect, Threshold, IntegrateVariables,
                             Text, CreateView, Show, ColorBy, GetColorTransferFunction, GetScalarBar, Render,
                             SaveScreenshot, Delete)

IMAGE_SIZE = [1920, 1080]
COLORMAP = "Turbo"                   # ParaView preset for the scalar scenes
GREY = [0.55, 0.57, 0.60]            # vehicle surface for context
MESH_COLOUR = [0.93, 0.93, 0.90]
Y_SLICE = 1e-4                       # centreline cut just off the y = 0 symmetry plane
LOW_P_LIMIT = 2000.0                 # [Pa] cells below this are reported
WALLS = ["uav", "base"]
UPZ = [0, 0, 1]

foam, images = sys.argv[1], sys.argv[2]
case = os.path.dirname(os.path.abspath(foam))
os.makedirs(images, exist_ok=True)
with open(os.path.join(case, "metrics.json")) as fh:
    M = json.load(fh)
F = M["flow"]
G, R = F["gamma"], F["R"]
HALF = F["half_model"]

# cameras from the size of the design: focal point, camera position, view up, parallel scale (half height, m)
X0, X1 = F["x_nose"], F["fuselage_end_x"]
XT = max(X1, F["tip_te_x"])
B = F["semi_span"]
XC, LV = 0.5 * (X0 + XT), XT - X0
ZW = F["wing_z"]
SIDE = ([XC, 0, 0.1], [XC, -8, 0.1], UPZ, 0.8 * LV)
SIDE_FAR = ([XC + 0.6, 0, 0], [XC + 0.6, -12, 0], UPZ, 1.8 * LV)
TOP = ([XC, 0, 0], [XC, 0, 8], [-1, 0, 0], max(0.85 * LV, 0.7 * B))
TAIL = ([X1 + 0.25, 0, 0], [X1 + 0.25, -8, 0], UPZ, 0.30)
NOSE = ([X0 + 0.1, 0, 0], [X0 + 0.1, -8, 0], UPZ, 0.14)
ISO_SCALE = 0.45 * max(LV, 1.6 * B)
ISO_TOP = ([XC, 0, 0.05], [XC - 3.2, -3.4, 2.6], UPZ, ISO_SCALE)
ISO_BOTTOM = ([XC, 0, 0.05], [XC - 3.2, -3.4, -2.6], UPZ, ISO_SCALE)
ISO_AFT = ([XC + 0.3, 0, 0.05], [XC + 3.4, -3.2, 2.4], UPZ, ISO_SCALE)
ISO_STN = ([XC + 0.3, 0, 0.08], [XC - 1.6, -4.6, 1.5], UPZ, 0.85 * ISO_SCALE)
STATIONS = [X0 + f * (X1 - X0) for f in (0.35, 0.6, 0.85)] + [X1 + 0.3]
NEAR_BOX = {"y": (-B - 0.1, B + 0.1), "z": (-0.3, 0.4)}   # station cuts trimmed to the near field

def reader(regions):
    r = OpenFOAMReader(FileName=foam)
    r.MeshRegions = regions
    r.UpdatePipelineInformation()
    return r

def latest(r):
    times = r.TimestepValues
    return times[-1] if hasattr(times, "__len__") and len(times) else (times or 0.0)

def derived(src):
    src.UpdatePipeline(T_LATEST)
    names = set(src.PointData.keys())
    defs = [("Mach", f"mag(U)/sqrt({G}*{R}*T)"),
            ("VelocityRatio", f"mag(U)/{F['V_inf']}"),
            ("Cp", f"(p-{F['p_inf']})/{F['q_inf']}"),
            ("PressureRatio", f"p/{F['p_inf']}"),
            ("p0", f"p*(1+{0.5 * (G - 1)}*Mach^2)^{G / (G - 1)}"),
            ("PressureRecovery", f"p0/{F['p0_inf']}")]
    if "rho" in names and "nut" in names:
        defs.append(("TurbulentViscosityRatio",
                     f"nut*rho*(T+{F['sutherland_Ts']})/({F['sutherland_As']}*T^1.5)"))
    if "grad(rho)" in names:
        defs.append(("Schlieren", 'mag("grad(rho)")+1e-12'))   # > 0 everywhere for the log colour scale
    if "wallShearStress" in names:
        defs.append(("Cf", f"mag(wallShearStress)/{F['q_inf']}"))
    for name, fn in defs:
        src = Calculator(Input=src)
        src.AttributeType = "Point Data"
        src.ResultArrayName = name
        src.Function = fn
    src.UpdatePipeline(T_LATEST)
    return src

def mirror(src):
    if not HALF:
        return src
    r = Reflect(Input=src)
    r.Plane = "Y"
    r.Center = 0.0
    r.CopyInput = 1
    r.UpdatePipeline(T_LATEST)
    return r

def plane(src, origin, normal, triangulate=True):
    s = Slice(Input=src)
    s.SliceType = "Plane"
    s.SliceType.Origin = origin
    s.SliceType.Normal = normal
    try:
        s.Triangulatetheslice = 1 if triangulate else 0
    except AttributeError:
        pass
    s.UpdatePipeline(T_LATEST)
    return s

def near_field(src, x):
    c = Clip(Input=src)
    c.ClipType = "Box"
    c.ClipType.Position = [x - 0.05, NEAR_BOX["y"][0], NEAR_BOX["z"][0]]
    c.ClipType.Length = [0.1, NEAR_BOX["y"][1] - NEAR_BOX["y"][0], NEAR_BOX["z"][1] - NEAR_BOX["z"][0]]
    c.Invert = 1                     # keep the inside of the box
    c.UpdatePipeline(T_LATEST)
    return c

def view(cam):
    rv = CreateView("RenderView")
    rv.ViewSize = IMAGE_SIZE
    rv.ViewTime = T_LATEST
    rv.OrientationAxesVisibility = 0
    try:
        rv.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    rv.Background = [1, 1, 1]
    rv.CameraFocalPoint, rv.CameraPosition, rv.CameraViewUp = cam[0], cam[1], cam[2]
    rv.CameraParallelProjection = 1
    rv.CameraParallelScale = cam[3]
    return rv

def solid(d, colour, edges=False):
    ColorBy(d, None)
    d.AmbientColor = colour
    d.DiffuseColor = colour
    if edges:
        d.Representation = "Surface With Edges"
        d.EdgeColor = [0.1, 0.1, 0.12]

def invert(lut):
    try:
        lut.InvertTransferFunction()
    except AttributeError:
        p = list(lut.RGBPoints)
        cols = [p[i + 1:i + 4] for i in range(0, len(p), 4)][::-1]
        lut.RGBPoints = [v for x, c in zip(p[0::4], cols) for v in [x] + c]

def colour(d, rv, array, lo, hi, cmap=None, title=None, log=False, inverted=False):
    ColorBy(d, ("POINTS", array))
    lut = GetColorTransferFunction(array)
    lut.ApplyPreset(cmap or COLORMAP, True)
    if inverted:
        invert(lut)
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RescaleTransferFunction(lo, hi)
    if log:                                      # lo must be > 0
        lut.MapControlPointsToLogSpace()
        lut.UseLogScale = 1
    lut.NumberOfTableValues = 64
    lut.Discretize = 1
    d.SetScalarBarVisibility(rv, True)
    bar = GetScalarBar(lut, rv)
    bar.Title = title or array
    bar.ComponentTitle = ""
    bar.WindowLocation = "Any Location"
    bar.Orientation = "Vertical"
    bar.Position = [0.92, 0.1]
    bar.ScalarBarLength = 0.8
    bar.TitleColor = [0, 0, 0]
    bar.LabelColor = [0, 0, 0]
    bar.TitleFontSize = 20
    bar.LabelFontSize = 18
    bar.RangeLabelFormat = "%-#.4g"

def save(rv, name):
    t = Show(Text(Text=name), rv)
    t.WindowLocation = "Upper Left Corner"
    t.FontSize = 22
    t.Color = [0, 0, 0]
    Render(rv)
    fname = "scene_" + "".join(c if c.isalnum() or c in "+-" else "_" for c in name.replace(" - ", " ")) + ".png"
    SaveScreenshot(os.path.join(images, fname), rv, ImageResolution=IMAGE_SIZE)
    Delete(rv)
    print("  wrote", fname, flush=True)

def mesh_scene(name, parts, cam):
    rv = view(cam)
    if parts:
        for p in parts:
            solid(Show(p, rv), MESH_COLOUR, edges=True)
    else:
        for v in VEHICLE:
            solid(Show(v, rv), GREY, edges=True)
    save(rv, name)

def scalar_scene(name, array, lo, hi, parts, cam, cmap=None, vehicle=False, title=None, log=False, inverted=False):
    rv = view(cam)
    for p in parts:
        if array not in p.PointData.keys():
            print(f"  skipped {name}: no {array}")
            Delete(rv)
            return
        colour(Show(p, rv), rv, array, lo, hi, cmap, title, log, inverted)
    if vehicle:
        for v in VEHICLE:
            solid(Show(v, rv), GREY)
    save(rv, name)

def lic_scene(name, cam):
    # Wall shear stress line integral convolution: surface streamlines, separation and attachment lines
    rv = view(cam)
    d = Show(SURF, rv)
    try:
        d.Representation = "Surface LIC"
        d.SelectInputVectors = ["POINTS", "wallShearStress"]
        colour(d, rv, "Cf", 0.0, 0.006, title="Cf")
        d.EnhanceContrast = "Color Only"
    except Exception as e:                       # no Surface LIC in this ParaView build
        print(f"  {name}: Surface LIC unavailable ({e}), showing Cf only")
        colour(d, rv, "Cf", 0.0, 0.006, title="Cf")
    save(rv, name)

def integrate(src):
    i = IntegrateVariables(Input=src)
    i.DivideCellDataByVolume = 0
    i.UpdatePipeline(T_LATEST)
    cd = servermanager.Fetch(i).GetCellData()
    out = {cd.GetArrayName(k): cd.GetArray(k).GetValue(0) for k in range(cd.GetNumberOfArrays())}
    Delete(i)
    return out

def checks():
    post = {"time": T_LATEST, "yplus": {}, "field_range": {}}
    for patch in WALLS:
        r = reader([f"patch/{patch}"])
        r.UpdatePipeline(T_LATEST)
        if "yPlus" not in r.CellData.keys():
            continue
        I = integrate(r)
        post["yplus"][patch] = {"avg": I["yPlus"] / I["Area"], "max": r.CellData["yPlus"].GetRange()[1],
                                "area_m2": I["Area"]}
    for name in ("p", "T", "Mach", "TurbulentViscosityRatio", "rho", "PressureRecovery"):
        if name in VOL.PointData.keys():
            post["field_range"][name] = list(VOL.PointData[name].GetRange())
    try:
        th = Threshold(Input=VOL_RAW)
        th.Scalars = ["CELLS", "p"]
        try:
            th.LowerThreshold, th.UpperThreshold = 0.0, LOW_P_LIMIT
            th.ThresholdMethod = "Between"
        except AttributeError:
            th.ThresholdRange = [0.0, LOW_P_LIMIT]
        th.UpdatePipeline(T_LATEST)
        info = th.GetDataInformation()
        post["low_pressure_cells"] = {"limit": LOW_P_LIMIT, "count": info.GetNumberOfCells(),
                                      "bounds": list(info.GetBounds())}
    except Exception as e:
        print("  low-pressure check failed:", e)
    return post

VOL_RAW = reader(["internalMesh"])
T_LATEST = latest(VOL_RAW)
VOL = derived(VOL_RAW)
SURF = mirror(derived(reader([f"patch/{p}" for p in WALLS])))
VEHICLE = [mirror(reader([f"patch/{p}" for p in WALLS] + ["patch/exhaust"]))]

print("checks ...", flush=True)
M = json.load(open(os.path.join(case, "metrics.json")))
M["post"] = checks()
with open(os.path.join(case, "metrics.json"), "w") as fh:
    json.dump(M, fh, indent=2)

print("derived parts ...", flush=True)
pY0 = plane(VOL, [0, Y_SLICE, 0], [0, 1, 0])
pY0_mesh = plane(VOL, [0, Y_SLICE, 0], [0, 1, 0], triangulate=False)
pZ0 = mirror(plane(VOL, [0, 0, ZW], [0, 0, 1]))                  # wing root plane
pZ0_mesh = mirror(plane(VOL, [0, 0, ZW], [0, 0, 1], triangulate=False))
stations = [near_field(mirror(plane(VOL, [x, 0, 0], [1, 0, 0])), x) for x in STATIONS]
WING_PLANE = f"z={ZW:g}"

print("scenes ...", flush=True)
# mesh
mesh_scene("01 Mesh - centreline (whole)", [pY0_mesh], SIDE_FAR)
mesh_scene("02 Mesh - centreline (near body)", [pY0_mesh], SIDE)
mesh_scene("04 Mesh - nose prism layers", [pY0_mesh], NOSE)
mesh_scene("05 Mesh - base and plume", [pY0_mesh], TAIL)
mesh_scene(f"06 Mesh - wing plane {WING_PLANE}", [pZ0_mesh], TOP)
mesh_scene("07 Mesh - surface", [], ISO_TOP)

# numerical Schlieren: |grad rho| on a log scale, white (uniform flow) to black (shocks, shear layers)
SCHLIEREN = dict(cmap="Grayscale", inverted=True, log=True, title="|grad rho| [kg/m4]")

# centreline
scalar_scene("10 Mach - centreline", "Mach", 0.0, 2.4, [pY0], SIDE)
scalar_scene("11 Mach - centreline (far)", "Mach", 0.0, 2.4, [pY0], SIDE_FAR)
scalar_scene("12 Schlieren - centreline", "Schlieren", 0.1, 100.0, [pY0], SIDE, **SCHLIEREN)
scalar_scene("13 Pressure ratio - centreline", "PressureRatio", 0.4, 2.0, [pY0], SIDE, title="p / p_inf")
scalar_scene("14 Temperature - centreline", "T", 200.0, 340.0, [pY0], SIDE, title="T [K]")
scalar_scene("15 Total pressure recovery - centreline", "PressureRecovery", 0.3, 1.0, [pY0], SIDE,
             title="p0 / p0_inf")
scalar_scene("16 Turbulent viscosity ratio - centreline", "TurbulentViscosityRatio", 1.0, 3000.0, [pY0], SIDE,
             title="mu_t / mu", log=True)

# planform
scalar_scene(f"20 Mach - wing plane {WING_PLANE}", "Mach", 0.0, 2.4, [pZ0], TOP)
scalar_scene(f"21 Schlieren - wing plane {WING_PLANE}", "Schlieren", 0.1, 100.0, [pZ0], TOP, **SCHLIEREN)
scalar_scene(f"22 Pressure ratio - wing plane {WING_PLANE}", "PressureRatio", 0.4, 2.0, [pZ0], TOP,
             title="p / p_inf")

# cross-sections
scalar_scene("30 Mach - x stations", "Mach", 0.0, 2.4, stations, ISO_STN, vehicle=True)
scalar_scene("31 Total pressure recovery - x stations", "PressureRecovery", 0.3, 1.0, stations, ISO_STN,
             vehicle=True, title="p0 / p0_inf")
for i, x in enumerate(STATIONS):     # each station head-on, looking forward from behind
    aft = ([x, 0, 0.05], [x + 6.0, 0, 0.05], UPZ, 0.6 * B + 0.1)
    scalar_scene(f"3{i + 2} Station x={x:.2f} - total pressure recovery", "PressureRecovery", 0.3, 1.0,
                 [stations[i]], aft, title="p0 / p0_inf")

# exhaust plume
scalar_scene("50 Plume - velocity ratio", "VelocityRatio", 0.0, 2.6, [pY0], TAIL, title="U / U_inf")
scalar_scene("51 Plume - temperature", "T", 200.0, 2300.0, [pY0], TAIL, title="T [K]")
scalar_scene("52 Plume - pressure ratio", "PressureRatio", 0.0, 2.0, [pY0], TAIL, title="p / p_inf")
scalar_scene("53 Plume - Schlieren", "Schlieren", 0.1, 100.0, [pY0], TAIL, **SCHLIEREN)

# surface quantities
scalar_scene("60 Surface - Cp (top)", "Cp", -0.5, 0.5, [SURF], ISO_TOP)
scalar_scene("61 Surface - Cp (bottom)", "Cp", -0.5, 0.5, [SURF], ISO_BOTTOM)
scalar_scene("62 Surface - Cp (aft)", "Cp", -0.5, 0.5, [SURF], ISO_AFT)
scalar_scene("63 Surface - wall y+ (top)", "yPlus", 0.0, 300.0, [SURF], ISO_TOP, title="y+")
scalar_scene("64 Surface - wall y+ (bottom)", "yPlus", 0.0, 300.0, [SURF], ISO_BOTTOM, title="y+")
scalar_scene("65 Surface - skin friction Cf (top)", "Cf", 0.0, 0.006, [SURF], ISO_TOP)
scalar_scene("66 Surface - skin friction Cf (bottom)", "Cf", 0.0, 0.006, [SURF], ISO_BOTTOM)
scalar_scene("67 Surface - temperature", "T", 200.0, 340.0, [SURF], ISO_TOP, title="T [K]")
lic_scene("68 Surface - shear lines (top)", ISO_TOP)
lic_scene("69 Surface - shear lines (bottom)", ISO_BOTTOM)
print("post_process finished OK", flush=True)
