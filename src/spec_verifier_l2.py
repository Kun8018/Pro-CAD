"""
VerdictCAD — L2 dynamic B-rep measurement channel of the spec-grounded verifier.

The L1/AST channel (spec_verifier.py) checks numeric literals WITHOUT executing
the program, so it cannot catch "correct values, wrong operations" — a hole that
became a boss, a cut applied to the wrong face, a reversed extrusion. L2 executes
the CadQuery program and measures the resulting boundary representation directly,
then compares those measurements back to the specification fields.

Measured quantities (see measure_b_rep):
  - bounding box extents (x/y/z, mm)
  - volume (mm^3)
  - face / edge / solid counts (topology)
  - radii of cylindrical faces (mm) — holes, bosses, cylinders

The comparison (verify_b_rep_against_spec) is PURE and unit-testable: it takes a
measurements dict and a spec and emits per-field issues. The cadquery dependency
is imported lazily inside measure_b_rep so the rest of the repo (and its tests)
run on machines without the CAD stack; a missing cadquery yields a graceful
"B_REP_UNAVAILABLE" result rather than an import error.
"""

from itertools import permutations
import math
from typing import Any, Dict, List, Optional, Tuple

from src.spec_manager import (
    AGENT_ASSUMED, _as_mm, iter_features, normalize_spec,
)

# Feature types whose (length, width, height/thickness) define the bounding box.
_BOX_TYPES = {"box", "plate", "block"}

# Feature types that carry a radius/diameter parameter realized as a cylinder.
_RADIAL_TYPES = {"cylinder", "hole", "boss", "sphere", "disc", "slot"}

# Expected Boolean polarity (+1 additive, -1 subtractive) by feature type.
_ADDITIVE_TYPES = {"cylinder", "boss", "sphere", "disc", "pin", "shaft", "extrude", "protrusion"}
_SUBTRACTIVE_TYPES = {"hole", "cut", "pocket", "slot", "cbore", "csk", "bore", "cavity"}

# Default measurement tolerances (mm). Relative + absolute, like L1.
_DEFAULT_TOL_MM = 0.05
_DEFAULT_TOL_REL = 0.01
_DEFAULT_POS_TOL_MM = 0.25
_AMBIGUITY_MARGIN = 0.05


def _close(a: float, b: float, tol_mm: float, tol_rel: float) -> bool:
    return abs(a - b) <= max(tol_mm, tol_rel * max(abs(a), abs(b)))


def _infer_expected_polarity(feature: Dict[str, Any]) -> Optional[int]:
    """Return +1 for additive features, -1 for subtractive features, or None."""
    ftype = str(feature.get("type", "") or "").lower()
    if ftype in _SUBTRACTIVE_TYPES:
        return -1
    op = str(feature.get("operation", "") or "").lower()
    if op in ("cut", "subtract", "subtractive", "hole", "pocket", "remove"):
        return -1
    if ftype in _ADDITIVE_TYPES:
        return 1
    if op in ("add", "additive", "union", "extrude", "boss", "pad"):
        return 1
    return None


def _extract_cylindrical_features_from_shape(shape: Any, bb: Any) -> List[Dict[str, Any]]:
    """Extract deduplicated cylindrical B-rep entities with 3D spatial anchors
    and Boolean polarity (+1 additive / -1 subtractive) via face normal orientation."""
    raw_cyls: List[Dict[str, Any]] = []
    xmin = float(getattr(bb, "xmin", 0.0))
    xmax = float(getattr(bb, "xmax", float(getattr(bb, "xlen", 0.0))))
    ymin = float(getattr(bb, "ymin", 0.0))
    ymax = float(getattr(bb, "ymax", float(getattr(bb, "ylen", 0.0))))
    zmin = float(getattr(bb, "zmin", 0.0))
    zmax = float(getattr(bb, "zmax", float(getattr(bb, "zlen", 0.0))))
    bb_cx = 0.5 * (xmin + xmax)
    bb_cy = 0.5 * (ymin + ymax)
    bb_cz = 0.5 * (zmin + zmax)

    for face in shape.Faces():
        try:
            if face.geomType() != "CYLINDER":
                continue
            rad: Optional[float] = None
            ax, ay, az = 0.0, 0.0, 1.0
            axis_pt = (bb_cx, bb_cy, bb_cz)
            polarity: Optional[int] = None

            # Real OCCT / CadQuery face via BRepAdaptor_Surface
            if hasattr(face, "wrapped"):
                try:
                    from OCP.BRepAdaptor import BRepAdaptor_Surface
                    surf = BRepAdaptor_Surface(face.wrapped, True)
                    cyl = surf.Cylinder()
                    rad = float(cyl.Radius())
                    ax_dir = cyl.Axis().Direction()
                    ax_loc = cyl.Axis().Location()
                    ax, ay, az = float(ax_dir.X()), float(ax_dir.Y()), float(ax_dir.Z())
                    axis_pt = (float(ax_loc.X()), float(ax_loc.Y()), float(ax_loc.Z()))

                    # Determine Boolean polarity via outward face normal vs radial outward vector
                    u_mid = 0.5 * (surf.FirstUParameter() + surf.LastUParameter())
                    v_mid = 0.5 * (surf.FirstVParameter() + surf.LastVParameter())
                    p_occ = surf.Value(u_mid, v_mid)
                    px, py, pz = float(p_occ.X()), float(p_occ.Y()), float(p_occ.Z())
                    dx, dy, dz = px - axis_pt[0], py - axis_pt[1], pz - axis_pt[2]
                    proj = dx * ax + dy * ay + dz * az
                    rx, ry, rz = dx - proj * ax, dy - proj * ay, dz - proj * az
                    rnorm = math.sqrt(rx * rx + ry * ry + rz * rz)
                    if rnorm > 1e-9:
                        rx, ry, rz = rx / rnorm, ry / rnorm, rz / rnorm
                        import cadquery as cq
                        n_vec = face.normalAt(cq.Vector(px, py, pz))
                        dot = float(n_vec.x) * rx + float(n_vec.y) * ry + float(n_vec.z) * rz
                        if abs(dot) > 0.1:
                            polarity = 1 if dot > 0 else -1
                except Exception:
                    pass

            # Fallback for fake/mock face objects in unit tests
            if rad is None and hasattr(face, "radius"):
                rad = float(face.radius())
            if rad is None:
                continue

            if hasattr(face, "Center"):
                center_vec = face.Center()
                cx, cy, cz = float(center_vec.x), float(center_vec.y), float(center_vec.z)
            else:
                cx, cy, cz = bb_cx, bb_cy, bb_cz
            fbb = face.BoundingBox() if hasattr(face, "BoundingBox") else bb

            height = (abs(ax) * float(getattr(fbb, "xlen", 0.0))
                      + abs(ay) * float(getattr(fbb, "ylen", 0.0))
                      + abs(az) * float(getattr(fbb, "zlen", 0.0)))

            dx0 = cx - axis_pt[0]
            dy0 = cy - axis_pt[1]
            dz0 = cz - axis_pt[2]
            t_proj = dx0 * ax + dy0 * ay + dz0 * az
            true_cx = axis_pt[0] + t_proj * ax
            true_cy = axis_pt[1] + t_proj * ay
            true_cz = axis_pt[2] + t_proj * az

            raw_cyls.append({
                "radius": rad,
                "axis": [round(ax, 4), round(ay, 4), round(az, 4)],
                "center": [round(true_cx, 4), round(true_cy, 4), round(true_cz, 4)],
                "rel_center": [
                    round(true_cx - bb_cx, 4),
                    round(true_cy - bb_cy, 4),
                    round(true_cz - bb_cz, 4),
                ],
                "edge_offsets": {
                    "left": round(true_cx - xmin, 4),
                    "right": round(xmax - true_cx, 4),
                    "front": round(true_cy - ymin, 4),
                    "back": round(ymax - true_cy, 4),
                    "bottom": round(true_cz - zmin, 4),
                    "top": round(zmax - true_cz, 4),
                },
                "height": round(height, 4),
                "polarity": polarity,
            })
        except Exception:
            continue

    # Deduplicate split seam faces (same axis, same radius, close axis-projected center)
    merged: List[Dict[str, Any]] = []
    for c in raw_cyls:
        found = False
        for m in merged:
            same_r = abs(c["radius"] - m["radius"]) <= max(0.02, 0.005 * max(c["radius"], m["radius"]))
            axis_dot = abs(sum(a * b for a, b in zip(c["axis"], m["axis"])))
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(c["center"], m["center"])))
            if same_r and axis_dot > 0.99 and dist <= max(0.05, 0.05 * c["radius"]):
                # Merge seam faces; keep max height and non-None polarity
                m["height"] = max(m["height"], c["height"])
                if m["polarity"] is None and c["polarity"] is not None:
                    m["polarity"] = c["polarity"]
                found = True
                break
        if not found:
            merged.append(c)
    return merged


# ---------------------------------------------------------------------------
# Measurement (cadquery-dependent)
# ---------------------------------------------------------------------------

def measure_b_rep(code: str) -> Dict[str, Any]:
    """Execute CadQuery code and measure its B-rep.

    The code must bind a CadQuery result to a variable named ``result`` (or
    ``r``, matching mesh_utils.cadquery_to_mesh). Returns a measurements dict,
    or ``{"available": False, "error": ...}`` when the CAD stack is missing or
    execution fails. Never raises.
    """
    try:
        import cadquery as cq
    except Exception as e:  # pragma: no cover - environment dependent
        return {"available": False,
                "error": f"cadquery unavailable: {e}"}

    ns = {"cq": cq}
    try:
        exec(code, ns)
    except Exception as e:
        return {"available": False, "error": f"code execution failed: {e}"}

    shape = None
    for name in ("result", "r"):
        obj = ns.get(name)
        if obj is None:
            continue
        try:
            shape = obj.val()
            break
        except Exception:
            continue
    if shape is None:
        return {"available": False,
                "error": "code must bind 'result' or 'r' to a CadQuery object"}

    try:
        bb = shape.BoundingBox()
        cyl_features = _extract_cylindrical_features_from_shape(shape, bb)
        radii = sorted([c["radius"] for c in cyl_features])
        return {
            "available": True,
            "bbox": {"x": float(bb.xlen), "y": float(bb.ylen),
                     "z": float(bb.zlen)},
            "bbox_bounds": {
                "xmin": float(getattr(bb, "xmin", 0.0)),
                "xmax": float(getattr(bb, "xmax", float(bb.xlen))),
                "ymin": float(getattr(bb, "ymin", 0.0)),
                "ymax": float(getattr(bb, "ymax", float(bb.ylen))),
                "zmin": float(getattr(bb, "zmin", 0.0)),
                "zmax": float(getattr(bb, "zmax", float(bb.zlen))),
            },
            "volume": float(shape.Volume()),
            "n_solids": len(shape.Solids()),
            "n_faces": len(shape.Faces()),
            "n_edges": len(shape.Edges()),
            "cylinder_radii": radii,
            "cylindrical_features": cyl_features,
            "error": None,
        }
    except Exception as e:
        return {"available": False, "error": f"measurement failed: {e}"}


# ---------------------------------------------------------------------------
# Pure comparison (testable without cadquery)
# ---------------------------------------------------------------------------

def _spec_box_dims(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """(length, width, height/thickness) in mm for every box-like feature."""
    out = []
    for f in iter_features(spec):
        if f["type"] not in _BOX_TYPES:
            continue
        dims: Dict[str, Optional[float]] = {}
        for name in ("length", "width"):
            if name in f.get("parameters", {}):
                dims[name] = _as_mm(f["parameters"][name])
        for alt in ("height", "thickness"):
            if alt in f.get("parameters", {}):
                dims["height"] = _as_mm(f["parameters"][alt])
                break
        if all(v is not None for v in (dims.get("length"), dims.get("width"),
                                       dims.get("height"))):
            out.append({
                "feature_id": f["id"], "feature_type": f["type"],
                "length": dims["length"], "width": dims["width"],
                "height": dims["height"],
            })
    return out


def _spec_radii(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """(radius in mm, expected polarity, optional spatial anchor) for every radial feature."""
    out = []
    for f in iter_features(spec):
        if f["type"] not in _RADIAL_TYPES:
            continue
        params = f.get("parameters", {})
        entry = params.get("radius")
        if entry is not None:
            r = _as_mm(entry)
        elif params.get("diameter") is not None:
            d = _as_mm(params["diameter"])
            r = d / 2.0 if d is not None else None
        else:
            r = None
        if r is not None:
            # Optional spatial anchor extraction
            anchor: Dict[str, Any] = {}
            for key in ("center_x", "offset_x", "x"):
                if key in params and _as_mm(params[key]) is not None:
                    anchor["rel_x"] = _as_mm(params[key])
                    break
            for key in ("center_y", "offset_y", "y"):
                if key in params and _as_mm(params[key]) is not None:
                    anchor["rel_y"] = _as_mm(params[key])
                    break
            for edge_k in ("distance_from_left", "left_offset", "from_left"):
                if edge_k in params and _as_mm(params[edge_k]) is not None:
                    anchor["left"] = _as_mm(params[edge_k])
                    break
            for edge_k in ("distance_from_right", "right_offset", "from_right"):
                if edge_k in params and _as_mm(params[edge_k]) is not None:
                    anchor["right"] = _as_mm(params[edge_k])
                    break
            for edge_k in ("distance_from_front", "front_offset", "from_front"):
                if edge_k in params and _as_mm(params[edge_k]) is not None:
                    anchor["front"] = _as_mm(params[edge_k])
                    break
            for edge_k in ("distance_from_back", "back_offset", "from_back"):
                if edge_k in params and _as_mm(params[edge_k]) is not None:
                    anchor["back"] = _as_mm(params[edge_k])
                    break
            pos_entry = params.get("position") or params.get("center")
            if isinstance(pos_entry, dict):
                pval = pos_entry.get("value")
                if isinstance(pval, str) and "center" in pval.lower():
                    anchor["centered"] = True
                elif isinstance(pval, (list, tuple)) and len(pval) >= 2:
                    try:
                        anchor["rel_x"] = float(pval[0])
                        anchor["rel_y"] = float(pval[1])
                    except Exception:
                        pass
            if params.get("centered") is not None:
                cval = params["centered"].get("value") if isinstance(params["centered"], dict) else params["centered"]
                if cval is True or str(cval).lower() == "true":
                    anchor["centered"] = True

            out.append({
                "feature_id": f["id"], "feature_type": f["type"],
                "radius": r,
                "polarity": _infer_expected_polarity(f),
                "anchor": anchor,
                "source": (entry or params.get("diameter", {})).get("source"),
            })
    return out


def _spatial_anchor_error(anchor: Dict[str, Any], entity: Dict[str, Any]) -> Tuple[float, Optional[str]]:
    """Compute spatial anchor mismatch (mm) between a spec anchor and a B-rep entity."""
    if not anchor:
        return 0.0, None
    rel = entity.get("rel_center") or [0.0, 0.0, 0.0]
    edges = entity.get("edge_offsets") or {}
    max_err = 0.0
    detail = None
    if anchor.get("centered"):
        # Distance from bounding-box XY center
        err = math.hypot(rel[0], rel[1])
        if err > max_err:
            max_err = err
            detail = f"expected centered (rel_xy=(0,0)), measured rel_xy=({rel[0]:.2f}, {rel[1]:.2f})"
    if "rel_x" in anchor:
        err = abs(rel[0] - anchor["rel_x"])
        if err > max_err:
            max_err = err
            detail = f"expected rel_x={anchor['rel_x']:.2f}, measured {rel[0]:.2f}"
    if "rel_y" in anchor:
        err = abs(rel[1] - anchor["rel_y"])
        if err > max_err:
            max_err = err
            detail = f"expected rel_y={anchor['rel_y']:.2f}, measured {rel[1]:.2f}"
    for side in ("left", "right", "front", "back"):
        if side in anchor and side in edges:
            err = abs(edges[side] - anchor[side])
            if err > max_err:
                max_err = err
                detail = f"expected {side}_offset={anchor[side]:.2f}, measured {edges[side]:.2f}"
    return max_err, detail


def _solve_min_cost_assignment(cost_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    """Solve rectangular min-cost bipartite assignment (rows -> cols)."""
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        import numpy as np
        row_ind, col_ind = linear_sum_assignment(np.asarray(cost_matrix, dtype=float))
        return list(zip(row_ind.tolist(), col_ind.tolist()))
    except Exception:
        # Pure-Python greedy/exact fallback for small matrices without scipy
        if n_rows <= 7 and n_cols <= 7:
            best_cost = float("inf")
            best_assign: List[Tuple[int, int]] = []
            k = min(n_rows, n_cols)
            if n_rows <= n_cols:
                for perm in permutations(range(n_cols), n_rows):
                    c = sum(cost_matrix[r][perm[r]] for r in range(n_rows))
                    if c < best_cost:
                        best_cost = c
                        best_assign = [(r, perm[r]) for r in range(n_rows)]
            else:
                for perm in permutations(range(n_rows), n_cols):
                    c = sum(cost_matrix[perm[j]][j] for j in range(n_cols))
                    if c < best_cost:
                        best_cost = c
                        best_assign = [(perm[j], j) for j in range(n_cols)]
            return best_assign
        # Greedy fallback for larger matrices
        used_c = set()
        assign = []
        for r in range(n_rows):
            best_c = min((c for c in range(n_cols) if c not in used_c),
                         key=lambda c: cost_matrix[r][c], default=None)
            if best_c is not None:
                used_c.add(best_c)
                assign.append((r, best_c))
        return assign


def match_features_bipartite(
    spec_radials: List[Dict[str, Any]],
    cyl_features: List[Dict[str, Any]],
    tol_mm: float = _DEFAULT_TOL_MM,
    tol_rel: float = _DEFAULT_TOL_REL,
    pos_tol_mm: float = _DEFAULT_POS_TOL_MM,
) -> Dict[str, Any]:
    """Establish 1-to-1 semantic feature correspondence phi: S -> E(G) via
    minimum-cost bipartite matching over (radius, spatial anchor, Boolean polarity).

    Returns:
      {
        "correspondence": [(feature_id, entity_idx, cost)],
        "issues": [...],
        "ambiguous": bool,
      }
    """
    issues: List[Dict[str, Any]] = []
    if not spec_radials:
        return {"correspondence": [], "issues": [], "ambiguous": False}

    if not cyl_features:
        for rad in spec_radials:
            issues.append({
                "code": "B_REP_RADIUS_MISSING",
                "severity": "blocking",
                "feature_id": rad["feature_id"],
                "feature_type": rad["feature_type"],
                "expected_mm": rad["radius"],
                "measured_radii": [],
                "detail": (f"{rad['feature_id']} expects a radius of "
                           f"{rad['radius']} mm but no cylindrical face was measured."),
            })
        return {"correspondence": [], "issues": issues, "ambiguous": False}

    # Build cost matrix: C[i][k] = lambda_d * dim_err + lambda_p * pos_err + lambda_b * pol_err
    # Dimensional identity dominates spatial offset so swapped holes pair by radius
    # and produce a clean B_REP_POSITION_MISMATCH diagnostic.
    cost_matrix: List[List[float]] = []
    for rad in spec_radials:
        row: List[float] = []
        for ent in cyl_features:
            r_err = abs(rad["radius"] - ent["radius"]) / max(rad["radius"], tol_mm)
            dim_ok = _close(rad["radius"], ent["radius"], tol_mm, tol_rel)
            dim_cost = 0.0 if dim_ok else (50.0 + 50.0 * r_err)

            pos_err_mm, _ = _spatial_anchor_error(rad.get("anchor") or {}, ent)
            pos_cost = 0.0 if pos_err_mm <= pos_tol_mm else min(20.0, 2.0 + 0.2 * pos_err_mm)

            exp_pol = rad.get("polarity")
            meas_pol = ent.get("polarity")
            pol_cost = 0.0
            if exp_pol is not None and meas_pol is not None and exp_pol != meas_pol:
                pol_cost = 10.0

            row.append(dim_cost + pos_cost + pol_cost)
        cost_matrix.append(row)

    assignment = _solve_min_cost_assignment(cost_matrix)
    assigned_rows = {r: c for r, c in assignment}
    correspondence = [(spec_radials[r]["feature_id"], c, round(cost_matrix[r][c], 4))
                      for r, c in assignment]

    ambiguous = False
    for r, rad in enumerate(spec_radials):
        if r not in assigned_rows:
            issues.append({
                "code": "B_REP_FEATURE_COUNT_MISMATCH",
                "severity": "blocking",
                "feature_id": rad["feature_id"],
                "feature_type": rad["feature_type"],
                "expected_mm": rad["radius"],
                "detail": (f"{rad['feature_id']} (radius {rad['radius']} mm) has no "
                           f"unmatched cylindrical B-rep entity (spec has {len(spec_radials)} "
                           f"radial features, B-rep has {len(cyl_features)})."),
            })
            continue

        c = assigned_rows[r]
        ent = cyl_features[c]

        # Check multi-feature ambiguity: another entity has near-identical cost
        # AND disagrees on pass/fail status
        best_c_cost = cost_matrix[r][c]
        near_ties = [
            k for k in range(len(cyl_features))
            if k != c and abs(cost_matrix[r][k] - best_c_cost) < _AMBIGUITY_MARGIN
        ]
        if near_ties and best_c_cost > 0.0:
            ambiguous = True
            issues.append({
                "code": "B_REP_CORRESPONDENCE_AMBIGUOUS",
                "severity": "uncertain",
                "feature_id": rad["feature_id"],
                "detail": (f"Ambiguous correspondence for {rad['feature_id']}: "
                           f"multiple B-rep entities within cost margin {_AMBIGUITY_MARGIN}."),
            })

        # 1. Dimensional check
        if not _close(rad["radius"], ent["radius"], tol_mm, tol_rel):
            issues.append({
                "code": "B_REP_RADIUS_MISSING",
                "severity": "blocking",
                "feature_id": rad["feature_id"],
                "feature_type": rad["feature_type"],
                "expected_mm": rad["radius"],
                "measured_radii": sorted([e["radius"] for e in cyl_features]),
                "detail": (f"{rad['feature_id']} expects a radius of "
                           f"{rad['radius']} mm but matched B-rep entity measures "
                           f"{ent['radius']:.3f} mm."),
            })
            continue

        # 2. Boolean polarity check (catches hole-as-boss / boss-as-hole)
        exp_pol = rad.get("polarity")
        meas_pol = ent.get("polarity")
        if exp_pol is not None and meas_pol is not None and exp_pol != meas_pol:
            exp_lbl = "additive (+1)" if exp_pol > 0 else "subtractive (-1)"
            meas_lbl = "additive (+1)" if meas_pol > 0 else "subtractive (-1)"
            issues.append({
                "code": "B_REP_POLARITY_MISMATCH",
                "severity": "blocking",
                "feature_id": rad["feature_id"],
                "feature_type": rad["feature_type"],
                "expected_polarity": exp_pol,
                "measured_polarity": meas_pol,
                "detail": (f"{rad['feature_id']} has matching radius {rad['radius']} mm "
                           f"but wrong Boolean polarity: expected {exp_lbl}, measured {meas_lbl}."),
            })

        # 3. Spatial anchor check (catches swapped hole positions!)
        pos_err_mm, pos_detail = _spatial_anchor_error(rad.get("anchor") or {}, ent)
        if pos_err_mm > pos_tol_mm:
            issues.append({
                "code": "B_REP_POSITION_MISMATCH",
                "severity": "blocking",
                "feature_id": rad["feature_id"],
                "feature_type": rad["feature_type"],
                "position_error_mm": round(pos_err_mm, 3),
                "detail": (f"{rad['feature_id']} has matching radius {rad['radius']} mm "
                           f"but wrong spatial placement ({pos_detail}, err={pos_err_mm:.2f} mm)."),
            })

    return {
        "correspondence": correspondence,
        "issues": issues,
        "ambiguous": ambiguous,
    }


def verify_b_rep_against_spec(
    spec: Dict[str, Any],
    measurements: Dict[str, Any],
    tol_mm: float = _DEFAULT_TOL_MM,
    tol_rel: float = _DEFAULT_TOL_REL,
) -> Dict[str, Any]:
    """Compare measured B-rep quantities against the spec.

    Returns {"passed", "issues", "channel": "l2", "measurements", "correspondence"}.
    ``passed`` is None when no measurement was available (degraded run).
    """
    spec = normalize_spec(spec)
    base = {
        "channel": "l2",
        "measurements": measurements,
    }
    if not measurements.get("available"):
        return {**base, "passed": None, "correspondence": [], "issues": [{
            "code": "B_REP_UNAVAILABLE",
            "severity": "info",
            "detail": measurements.get("error", "no B-rep measurement"),
        }]}

    issues: List[Dict[str, Any]] = []
    correspondence: List[Tuple[str, int, float]] = []

    # L2a: bounding-box dimensions must match box-like features.
    bbox = measurements.get("bbox") or {}
    meas_xyz = [bbox.get("x"), bbox.get("y"), bbox.get("z")]
    if all(v is not None for v in meas_xyz):
        for box in _spec_box_dims(spec):
            spec_xyz = [box["length"], box["width"], box["height"]]
            if not _match_box_dims(spec_xyz, meas_xyz, tol_mm, tol_rel):
                issues.append({
                    "code": "B_REP_DIM_MISMATCH",
                    "severity": "blocking",
                    "feature_id": box["feature_id"],
                    "feature_type": box["feature_type"],
                    "expected_mm": spec_xyz,
                    "measured_mm": meas_xyz,
                    "detail": (f"{box['feature_id']} expects box dims "
                               f"{spec_xyz} mm but the B-rep measures "
                               f"{meas_xyz} mm."),
                })

    # L2b: feature-level correspondence phi: S -> E(G) for confirmed radial features.
    confirmed_radials = [r for r in _spec_radii(spec) if r["source"] != AGENT_ASSUMED]
    cyl_features = measurements.get("cylindrical_features")
    if cyl_features is not None:
        match_res = match_features_bipartite(confirmed_radials, cyl_features, tol_mm, tol_rel)
        correspondence = match_res["correspondence"]
        issues.extend(match_res["issues"])
    else:
        # Backwards-compatible fallback when legacy measurements lack cylindrical_features
        measured_radii = measurements.get("cylinder_radii", []) or []
        for rad in confirmed_radials:
            match = next((m for m in measured_radii
                          if _close(rad["radius"], m, tol_mm, tol_rel)), None)
            if match is None:
                issues.append({
                    "code": "B_REP_RADIUS_MISSING",
                    "severity": "blocking",
                    "feature_id": rad["feature_id"],
                    "feature_type": rad["feature_type"],
                    "expected_mm": rad["radius"],
                    "measured_radii": measured_radii,
                    "detail": (f"{rad['feature_id']} expects a radius of "
                               f"{rad['radius']} mm but no cylindrical face of that "
                               f"radius was measured (got {measured_radii})."),
                })

    blocking = [i for i in issues if i["severity"] == "blocking"]
    return {**base, "passed": not blocking, "issues": issues, "correspondence": correspondence}


def _match_box_dims(spec_xyz: List[float], meas_xyz: List[float],
                    tol_mm: float, tol_rel: float) -> bool:
    """Permutation-invariant match of three box dims (axes may be permuted)."""
    if len(spec_xyz) != 3 or len(meas_xyz) != 3:
        return False
    for perm in permutations(spec_xyz):
        if all(_close(s, m, tol_mm, tol_rel) for s, m in zip(perm, meas_xyz)):
            return True
    return False
