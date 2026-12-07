import subprocess
import os
import math
import tempfile

CG_MAC_FRACTION = 0.35   # CG position aft of the MAC leading edge
FUSELAGE_X_LOCATION = -0.246
WING_Z_LOCATION = 0.05

FUSELAGE_DIAMETER = 0.14
NOSE_LENGTH = 0.469698189368074   # von Karman (LD-Haack) nose, as in 4-detail-design/build_uav.py
NOSE_INTERVALS = 12
NOSE_TIP_ANGLE = 80.0             # [deg]
NOSE_TIP_STRENGTH = 0.35
BASE_DIAMETER = 0.10              # flat base = exhaust face
TAIL_LENGTH = 0.18                # wing root trailing edge -> base (boattail)
FUSELAGE_TESS_W = 41

def reference_values(p):
    break_chord = p["seg1root_chord"] * p["seg1_taper"]
    tip_chord = break_chord * p["seg2_taper"]
    x_le = p["x_location"]
    seg_area, seg_mac, seg_x_mac = [], [], []
    for c_r, c_t, span, sweep, dihedral in (
        (p["seg1root_chord"], break_chord, p["seg1_span"], p["seg1_sweep"], p["seg1_dihedral"]),
        (break_chord,         tip_chord,   p["seg2_span"], p["seg2_sweep"], p["seg2_dihedral"]),
    ):
        b = span * math.cos(math.radians(dihedral))     # projected span
        tan_sweep = math.tan(math.radians(sweep))
        y_mac = b / 3.0 * (c_r + 2.0 * c_t) / (c_r + c_t)
        seg_area.append(0.5 * b * (c_r + c_t))
        seg_mac.append(2.0 / 3.0 * (c_r + c_t - c_r * c_t / (c_r + c_t)))
        seg_x_mac.append(x_le + y_mac * tan_sweep)
        x_le += b * tan_sweep

    half_area = sum(seg_area)
    mac = sum(a * c for a, c in zip(seg_area, seg_mac)) / half_area
    x_mac_le = sum(a * x for a, x in zip(seg_area, seg_x_mac)) / half_area
    root_te_x = p["x_location"] + p["seg1root_chord"] * math.cos(math.radians(p["y_rotation"]))
    return {
        "ref_area": 2.0 * half_area,
        "ref_chord": mac,
        "cg_x": x_mac_le + CG_MAC_FRACTION * mac,
        "semi_span": (p["seg1_span"] * math.cos(math.radians(p["seg1_dihedral"]))
                      + p["seg2_span"] * math.cos(math.radians(p["seg2_dihedral"]))),
        "tip_te_x": x_le + tip_chord,
        "root_te_x": root_te_x,
        "fuselage_end_x": root_te_x + TAIL_LENGTH,
        "exhaust_area": 0.5 * (FUSELAGE_TESS_W - 1) * (0.5 * BASE_DIAMETER) ** 2 * math.sin(2.0 * math.pi / (FUSELAGE_TESS_W - 1)),
        "wing_z": WING_Z_LOCATION,
    }

def fuselage_sections(fuselage_end_x):
    # (x from the nose tip, diameter, tangent angle [deg], tangent strength, segment tessellation)
    r = 0.5 * FUSELAGE_DIAMETER
    rows = [(0.0, 0.0, NOSE_TIP_ANGLE, NOSE_TIP_STRENGTH, 0)]
    for i in range(1, NOSE_INTERVALS + 1):
        th = math.pi * i / NOSE_INTERVALS
        f = th - 0.5 * math.sin(2.0 * th)
        slope = 2.0 * r * math.sin(th) / (NOSE_LENGTH * math.sqrt(math.pi * f))
        rows.append((0.5 * NOSE_LENGTH * (1.0 - math.cos(th)), 2.0 * r * math.sqrt(f / math.pi),
                     math.degrees(math.atan(slope)), 1.0, 4))
    length = fuselage_end_x - FUSELAGE_X_LOCATION
    x_tail = length - TAIL_LENGTH
    if x_tail <= NOSE_LENGTH + 0.05:
        raise ValueError(f"wing root trailing edge at x {fuselage_end_x - TAIL_LENGTH:.3f} m is too close to the nose")
    tail_angle = -math.degrees(math.atan(0.5 * (FUSELAGE_DIAMETER - BASE_DIAMETER) / TAIL_LENGTH))
    rows.append((x_tail, FUSELAGE_DIAMETER, 0.0, 1.0, max(8, round((x_tail - NOSE_LENGTH) / 0.03))))
    rows.append((length, BASE_DIAMETER, tail_angle, 1.0, 12))
    return rows

def vspscript_text(stl_path, x_location, y_rotation, seg1root_chord, seg1_taper, seg1_span, seg1_sweep,
                   seg1_twist, seg1_dihedral, seg2_taper, seg2_span, seg2_sweep, seg2_twist, seg2_dihedral,
                   tc_root, tc_break, tc_tip, thick_loc, wing_tess_w, seg1_tess_u, seg2_tess_u):
    refs = reference_values(dict(x_location=x_location, y_rotation=y_rotation, seg1root_chord=seg1root_chord,
                                 seg1_taper=seg1_taper, seg1_span=seg1_span, seg1_sweep=seg1_sweep,
                                 seg1_dihedral=seg1_dihedral, seg2_taper=seg2_taper, seg2_span=seg2_span,
                                 seg2_sweep=seg2_sweep, seg2_dihedral=seg2_dihedral))
    rows = fuselage_sections(refs["fuselage_end_x"])
    length = rows[-1][0]
    arr = lambda k, fmt=".10g": ", ".join(format(r[k] / length if k == 0 else r[k], fmt) for r in rows)
    stl_path_vsp = stl_path.replace("\\", "/")
    return f"""
void main() {{
    VSPCheckSetup();
    ClearVSPModel();

    // 1. WING GEOMETRY
    string wing_id = AddGeom("WING", "");
    SetGeomName(wing_id, "WingGeom");

    // Placement, pitch (Y Rotation) and planar symmetry (XZ plane)
    SetParmVal(wing_id, "X_Rel_Location", "XForm", {x_location});
    SetParmVal(wing_id, "Z_Rel_Location", "XForm", {WING_Z_LOCATION});
    SetParmVal(wing_id, "Y_Rel_Rotation", "XForm", {y_rotation});
    SetParmVal(wing_id, "Sym_Planar_Flag", "Sym", 2.0);

    // Insert a cross-section to create 2 segments
    InsertXSec(wing_id, 1, XS_WEDGE);
    Update();

    // --- Wing Airfoils (Double Wedge) ---
    // Shapes are set before the driver groups, ChangeXSecShape resets them
    string wing_xsec_surf = GetXSecSurf(wing_id, 0);
    for (int i = 0; i < 3; i++) {{
        ChangeXSecShape(wing_xsec_surf, i, XS_WEDGE);
    }}
    Update();

    // Both segments driven by Span, Root Chord and Taper (as in uav.vsp3)
    for (int i = 1; i < 3; i++) {{
        SetDriverGroup(wing_id, i, SPAN_WSECT_DRIVER, ROOTC_WSECT_DRIVER, TAPER_WSECT_DRIVER);
    }}
    Update();

    // --- Wing Segment 1 (Root to Break) ---
    SetParmVal(wing_id, "Root_Chord", "XSec_1", {seg1root_chord});
    SetParmVal(wing_id, "Taper", "XSec_1", {seg1_taper});
    SetParmVal(wing_id, "Span", "XSec_1", {seg1_span});
    SetParmVal(wing_id, "Sweep", "XSec_1", {seg1_sweep});
    SetParmVal(wing_id, "Sweep_Location", "XSec_1", 0.0); // Sweep Location kept static
    SetParmVal(wing_id, "Twist", "XSec_1", {seg1_twist});
    SetParmVal(wing_id, "Dihedral", "XSec_1", {seg1_dihedral});
    SetParmVal(wing_id, "SectTess_U", "XSec_1", {seg1_tess_u});
    Update();

    // --- Wing Segment 2 (Break to Tip) ---
    SetParmVal(wing_id, "Taper", "XSec_2", {seg2_taper});
    SetParmVal(wing_id, "Span", "XSec_2", {seg2_span});
    SetParmVal(wing_id, "Sweep", "XSec_2", {seg2_sweep});
    SetParmVal(wing_id, "Sweep_Location", "XSec_2", 0.0); // Sweep Location kept static
    SetParmVal(wing_id, "Twist", "XSec_2", {seg2_twist});
    SetParmVal(wing_id, "Dihedral", "XSec_2", {seg2_dihedral});
    SetParmVal(wing_id, "SectTess_U", "XSec_2", {seg2_tess_u});

    SetParmVal(wing_id, "Tess_W", "Shape", {wing_tess_w});
    Update();

    // Set Thickness-to-Chord ratio and thickness location for each curve
    SetParmVal(wing_id, "ThickChord", "XSecCurve_0", {tc_root});
    SetParmVal(wing_id, "ThickChord", "XSecCurve_1", {tc_break});
    SetParmVal(wing_id, "ThickChord", "XSecCurve_2", {tc_tip});
    for (int i = 0; i < 3; i++) {{
        SetParmVal(wing_id, "ThickLoc", "XSecCurve_" + i, {thick_loc});
    }}

    // 2. FUSELAGE: von Karman nose, cylinder, boattail behind the wing root to a flat base (exhaust)
    string fuse_id = AddGeom("FUSELAGE", "");
    SetGeomName(fuse_id, "FuselageGeom");
    SetParmVal(fuse_id, "Length", "Design", {length:.10g});
    SetParmVal(fuse_id, "X_Rel_Location", "XForm", {FUSELAGE_X_LOCATION});
    SetParmVal(fuse_id, "Tess_W", "Shape", {FUSELAGE_TESS_W});
    Update();

    array<double> fx = {{{arr(0)}}};
    array<double> fd = {{{arr(1)}}};
    array<double> fa = {{{arr(2)}}};
    array<double> fs = {{{arr(3)}}};
    array<int> ft = {{{arr(4, "d")}}};
    int n = fx.length();

    string fuse_xsec_surf = GetXSecSurf(fuse_id, 0);
    while (GetNumXSec(fuse_xsec_surf) > 2) {{
        CutXSec(fuse_id, 1);
    }}
    Update();
    for (int i = 1; i < n - 1; i++) {{
        InsertXSec(fuse_id, i - 1, XS_CIRCLE);
        Update();
        SetParmVal(fuse_id, "XLocPercent", "XSec_" + i, fx[i]);
        Update();
    }}
    ChangeXSecShape(fuse_xsec_surf, 0, XS_POINT);
    ChangeXSecShape(fuse_xsec_surf, n - 1, XS_CIRCLE);
    Update();
    array<string> sides = {{"Top", "Right", "Bottom", "Left"}};
    for (int i = 0; i < n; i++) {{
        string sec = "XSec_" + i;
        if (i > 0) {{
            SetParmVal(fuse_id, "Circle_Diameter", "XSecCurve_" + i, fd[i]);
            SetParmVal(fuse_id, "SectTess_U", sec, ft[i]);
        }}
        SetParmVal(fuse_id, "RLSym", sec, 1.0);
        SetParmVal(fuse_id, "TBSym", sec, 1.0);
        for (int k = 0; k < 4; k++) {{
            SetParmVal(fuse_id, sides[k] + "LAngle", sec, fa[i]);
            SetParmVal(fuse_id, sides[k] + "RAngle", sec, fa[i]);
            SetParmVal(fuse_id, sides[k] + "LStrength", sec, fs[i]);
            SetParmVal(fuse_id, sides[k] + "RStrength", sec, fs[i]);
        }}
    }}
    SetParmVal(fuse_id, "CapUMaxOption", "EndCap", FLAT_END_CAP);

    // 3. FINALIZE AND EXPORT
    Update();
    ExportFile("{stl_path_vsp}", SET_ALL, EXPORT_STL);
}}
"""

def split_exhaust(stl_path, fuselage_end_x, tol=1e-5):
    # Rewrites the OpenVSP STL as solids "exhaust" (flat base), "base" (last boattail strip, no prism layers) and "uav"
    tris, cur = [], []
    with open(stl_path) as fh:
        for line in fh:
            w = line.split()
            if w and w[0] == "vertex":
                cur.append(tuple(float(v) for v in w[1:4]))
                if len(cur) == 3:
                    tris.append(cur)
                    cur = []
    r_base = 0.5 * BASE_DIAMETER
    parts = {"uav": [], "base": [], "exhaust": []}
    area = 0.0
    rest = []
    for t in tris:
        a, b, c = t
        u = [b[k] - a[k] for k in range(3)]
        v = [c[k] - a[k] for k in range(3)]
        n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        mag = math.sqrt(sum(x * x for x in n))
        n = [x / mag for x in n] if mag > 0 else [0.0, 0.0, 0.0]
        base = (all(abs(p[0] - fuselage_end_x) < tol and math.hypot(p[1], p[2]) < r_base + tol for p in t)
                and n[0] > 0.999)
        if base:
            parts["exhaust"].append((n, t))
            area += 0.5 * mag
        else:
            rest.append((n, t))
    if not parts["exhaust"]:
        raise ValueError(f"{stl_path}: no flat base found at x {fuselage_end_x:.6f} m")
    rim = {p for _, t in parts["exhaust"] for p in t if math.hypot(p[1], p[2]) > r_base - tol}
    for n, t in rest:
        parts["base" if any(p in rim for p in t) else "uav"].append((n, t))
    if not parts["base"]:
        raise ValueError(f"{stl_path}: no boattail strip found next to the base")
    with open(stl_path, "w") as fh:
        for name, facets in parts.items():
            fh.write(f"solid {name}\n")
            for n, t in facets:
                fh.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n    outer loop\n")
                for p in t:
                    fh.write(f"      vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}\n")
                fh.write("    endloop\n  endfacet\n")
            fh.write(f"endsolid {name}\n")
    return area

def create_uav_model(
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
    thick_loc=0.5,   # max-thickness location
    wing_tess_w=101,
    seg1_tess_u=35,
    seg2_tess_u=35,
    stl_path="recreated_uav.stl"
):
    params = dict(x_location=x_location, y_rotation=y_rotation, seg1root_chord=seg1root_chord,
                  seg1_taper=seg1_taper, seg1_span=seg1_span, seg1_sweep=seg1_sweep, seg1_twist=seg1_twist,
                  seg1_dihedral=seg1_dihedral, seg2_taper=seg2_taper, seg2_span=seg2_span,
                  seg2_sweep=seg2_sweep, seg2_twist=seg2_twist, seg2_dihedral=seg2_dihedral, tc_root=tc_root,
                  tc_break=tc_break, tc_tip=tc_tip, thick_loc=thick_loc, wing_tess_w=wing_tess_w,
                  seg1_tess_u=seg1_tess_u, seg2_tess_u=seg2_tess_u)

    stl_path = os.path.abspath(stl_path)
    os.makedirs(os.path.dirname(stl_path), exist_ok=True)

    output_name = os.path.splitext(os.path.basename(stl_path))[0]
    script_filename = f"{output_name}_script.vspscript"
    vspscript_content = vspscript_text(stl_path, **params)

    # Remove any stale STL so success can be checked by the file existing
    if os.path.exists(stl_path):
        os.remove(stl_path)

    # Script lives in a temp dir so nothing is left behind and parallel runs don't collide
    with tempfile.TemporaryDirectory() as tmp_dir:
        script_path = os.path.join(tmp_dir, script_filename)
        with open(script_path, "w") as f:
            f.write(vspscript_content)

        vsp_command = (
            "module swap gcc/12.3 gcc/13.3 ; "
            f"module use \"$HOME/modulefiles\" ; "
            "module load openvsp/3.51.0-headless ; "
            f"vspscript -script {script_path}"
        )
        result = subprocess.run(vsp_command, shell=True, executable='/bin/bash')

    if not os.path.isfile(stl_path) or os.path.getsize(stl_path) == 0:
        print(f"Error: OpenVSP did not create {stl_path} (vspscript exit code {result.returncode})")
        return False

    area = split_exhaust(stl_path, reference_values(params)["fuselage_end_x"])
    print(f"Model created. Exported {stl_path} (exhaust {area * 1e4:.2f} cm2)")
    return True

if __name__ == "__main__":
    create_uav_model()
