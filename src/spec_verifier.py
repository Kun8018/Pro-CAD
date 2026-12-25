"""
VerdictCAD — L1 spec-grounded Verifier (static AST channel).

Unlike a geometric/visual self-check (CADCodeVerify-style), this verifier aligns
the generated CadQuery code back to the STRUCTURED SPEC produced by the Spec
Manager, field by field. It runs WITHOUT executing the code (pure AST analysis),
so it needs no cadquery install, no GPU and no GT mesh, and it provides the
test-time signal that Chamfer distance cannot (no GT exists at deployment).

Three deterministic checks:

  V1 CONFIRMED_VALUE_MISSING
        a value tagged user-stated / answer-confirmed in the spec has no
        matching numeric literal in the code -> the Coder dropped or guessed it.

  V2 UNSUPPORTED_LITERAL
        a dimensional numeric literal in the code matches no value in the spec
        and is not a structural constant (0/1, angles 90/180/360, segment counts,
        ...) -> a dimension the Coder invented.

  V3 ASSUMED_FIELD_USED
        the code implements a feature whose only spec value is agent-assumed.
        These are not failures by themselves; they are the set of fields that
        must be routed back to the Clarifier for another question round rather
        than silently accepted.

An optional LLM semantic channel (config/spec_verification.py) handles
non-numeric facts (feature types, boolean operations, placement) and is invoked
through verify_with_llm().
"""

import ast
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.spec_manager import (
    AGENT_ASSUMED, ANSWER_CONFIRMED, USER_STATED,
    _as_mm, iter_features, normalize_spec,
)

CONFIRMED_SOURCES = {USER_STATED, ANSWER_CONFIRMED}

# Numeric constants that are structural, not geometric dimensions.
# angles, segment counts, booleans-as-ints, small offsets, selector strings are
# handled separately (string selectors carry no number here).
_STRUCTURAL_NUMBERS = {0.0, 1.0, -1.0, 2.0, 90.0, 180.0, 270.0, 360.0, 45.0,
                       30.0, 60.0, 120.0, 15.0, 75.0}

# Call attribute names whose arguments are dimensional (mm) values.
_DIMENSIONAL_CALLS = {
    "Workplane", "workplane", "box", "circle", "extrude", "rect", "sphere",
    "cylinder", "fillet", "chamfer", "moveTo", "lineTo", "spline", "close",
    "hLine", "vLine", "threePointArc", "sagittaArc", "tangentArc", "radiusArc",
    "segment", "arc", "polygon", "ellipse", "slot2D",
    "offset", "center", "hole", "cboreHole", "cskHole",
    "pushPoints", "polarArray", "polarLocations", "rarray",
    "split", "thickness", "shell", "wedge", "loft", "revolve",
}

# keyword names that are counts/angles/quality, not mm dimensions
_NONDIM_KW = {"angle", "count", "n", "combine", "clean", "tolerance",
              "forConstruction", "centered", "both", "direct", "type",
              "wires", "kind", "rule", "mode", "reverse", "weld", "filled"}

# Call attribute names whose numeric argument is a radius/diameter (not a
# linear dimension). The radius<->diameter duality (value*2 / value/2) is ONLY
# legal against literals in these calls; a plate length 15 must not ground a
# hole radius 30 merely because 30 == 2*15.
_RADIAL_CALLS = {"circle", "hole", "cboreHole", "cskHole", "cylinder",
                 "sphere", "ellipse", "revolve", "radiusArc", "threePointArc",
                 "sagittaArc", "tangentArc"}


_SAFE_MATH_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "float": float,
    "int": int,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "radians": math.radians,
    "degrees": math.degrees,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_MATH_CONSTS = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
}


class _LiteralCollector(ast.NodeVisitor):
    """Collects numeric values that flow into dimensional CadQuery calls.

    Upgraded with lightweight intra-procedural data-flow & constant folding:
    - Direct numeric literals & unary +/-
    - Variable bindings (`r = 5; circle(r)`), tuple unpacking (`w, h = 10, 20`),
      augmented assignment (`x += 2`)
    - Arithmetic expressions (`hole_d = plate_w / 8`, `r = d / 2.0`)
    - Pure math builtins (`math.sqrt`, `abs`, `min`, `max`, `round`, `math.pi`)
    - Simple pure helper functions (`def hole_r(w): return w / 16`)
    - Explicit telemetry of unresolved expressions (loops, conditionals,
      dynamic calls, attribute chains) for coverage & Uncertain-verdict reporting.
    """

    def __init__(self):
        # (value, call_name, positional_index_or_keyword)
        self.literals: List[Tuple[float, str, str]] = []
        # every resolved numeric value anywhere (used as a weaker fallback check)
        self.all_literals: Set[float] = set()
        self._call_stack: List[Tuple[str, str]] = []
        # name -> resolved float value
        self._bindings: Dict[str, float] = {}
        # simple pure helper functions: name -> (arg_names, default_map, return_expr)
        self._helpers: Dict[str, Tuple[List[str], Dict[str, float], ast.AST]] = {}
        # control-flow context flags for uncertainty classification
        self._in_loop: int = 0
        self._in_branch: int = 0
        self._loop_vars: Set[str] = set()
        # AST coverage & uncertainty telemetry
        self.telemetry: Dict[str, Any] = {
            "total_dim_args": 0,
            "resolved_literal": 0,
            "resolved_dataflow": 0,
            "unresolved_uncertain": 0,
            "unresolved_by_cause": {
                "loop_var": 0,
                "conditional_branch": 0,
                "dynamic_call": 0,
                "attribute_expr": 0,
                "unknown_var": 0,
                "other_expr": 0,
            },
            "has_loops": False,
            "has_conditionals": False,
            "has_helpers": False,
        }

    # --- Symbolic constant-folding & intra-procedural expression evaluator ---

    def _eval_expr(self, node: Optional[ast.AST],
                   local_env: Optional[Dict[str, float]] = None,
                   depth: int = 0) -> Tuple[Optional[float], Optional[str]]:
        """Evaluate an AST expression statically.

        Returns (value, kind) where kind is 'literal' or 'dataflow', or
        (None, unresolved_cause) if the expression cannot be resolved statically.
        """
        if node is None or depth > 12:
            return None, "other_expr"

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return None, None  # non-numeric literal (string selector, bool, None)
            return float(node.value), "literal"

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            val, kind = self._eval_expr(node.operand, local_env, depth + 1)
            if val is None:
                return None, kind
            out = -val if isinstance(node.op, ast.USub) else val
            return out, kind

        if isinstance(node, ast.Name):
            if local_env and node.id in local_env:
                return local_env[node.id], "dataflow"
            if node.id in self._bindings:
                return self._bindings[node.id], "dataflow"
            if node.id in self._loop_vars:
                return None, "loop_var"
            return None, "unknown_var"

        if isinstance(node, ast.Attribute):
            if node.attr in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.attr], "dataflow"
            return None, "attribute_expr"

        if isinstance(node, ast.BinOp):
            lval, lcause = self._eval_expr(node.left, local_env, depth + 1)
            rval, rcause = self._eval_expr(node.right, local_env, depth + 1)
            if lval is None:
                return None, lcause or "other_expr"
            if rval is None:
                return None, rcause or "other_expr"
            try:
                if isinstance(node.op, ast.Add):
                    return lval + rval, "dataflow"
                if isinstance(node.op, ast.Sub):
                    return lval - rval, "dataflow"
                if isinstance(node.op, ast.Mult):
                    return lval * rval, "dataflow"
                if isinstance(node.op, ast.Div):
                    return (lval / rval, "dataflow") if abs(rval) > 1e-12 else (None, "other_expr")
                if isinstance(node.op, ast.FloorDiv):
                    return (float(lval // rval), "dataflow") if abs(rval) > 1e-12 else (None, "other_expr")
                if isinstance(node.op, ast.Mod):
                    return (lval % rval, "dataflow") if abs(rval) > 1e-12 else (None, "other_expr")
                if isinstance(node.op, ast.Pow) and abs(rval) <= 10:
                    return float(lval ** rval), "dataflow"
            except Exception:
                return None, "other_expr"
            return None, "other_expr"

        if isinstance(node, ast.Call):
            fname = self._call_name(node.func)
            if fname in _SAFE_MATH_FUNCS:
                arg_vals = []
                for a in node.args:
                    av, ac = self._eval_expr(a, local_env, depth + 1)
                    if av is None:
                        return None, ac or "dynamic_call"
                    arg_vals.append(av)
                try:
                    return float(_SAFE_MATH_FUNCS[fname](*arg_vals)), "dataflow"
                except Exception:
                    return None, "dynamic_call"
            if fname in self._helpers:
                arg_names, defaults, ret_expr = self._helpers[fname]
                call_env = dict(defaults)
                for aname, anode in zip(arg_names, node.args):
                    av, ac = self._eval_expr(anode, local_env, depth + 1)
                    if av is None:
                        return None, ac or "dynamic_call"
                    call_env[aname] = av
                for kw in node.keywords:
                    if kw.arg:
                        av, ac = self._eval_expr(kw.value, local_env, depth + 1)
                        if av is None:
                            return None, ac or "dynamic_call"
                        call_env[kw.arg] = av
                val, kind = self._eval_expr(ret_expr, call_env, depth + 1)
                return (val, "dataflow") if val is not None else (None, kind or "dynamic_call")
            return None, "dynamic_call"

        if isinstance(node, ast.IfExp):
            return None, "conditional_branch"

        return None, "other_expr"

    def _record_dim_arg(self, node: ast.AST, call_name: str, kw: str) -> None:
        """Analyze a single argument passed to a dimensional CadQuery call."""
        # Handle tuple/list of points e.g. pushPoints([(10, 5), (-10, 5)])
        if isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                self._record_dim_arg(elt, call_name, kw)
            return

        # Non-numeric constants (selectors like ">Z", booleans, None) are skipped
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            return

        self.telemetry["total_dim_args"] += 1
        val, kind = self._eval_expr(node)
        if val is not None:
            if kind == "literal":
                self.telemetry["resolved_literal"] += 1
            else:
                self.telemetry["resolved_dataflow"] += 1
            self.all_literals.add(val)
            self.all_literals.add(abs(val))
            self.literals.append((val, call_name, kw))
        else:
            cause = kind or "other_expr"
            if self._in_branch > 0 and cause == "unknown_var":
                cause = "conditional_branch"
            if self._in_loop > 0 and cause == "unknown_var":
                cause = "loop_var"
            self.telemetry["unresolved_uncertain"] += 1
            causes = self.telemetry["unresolved_by_cause"]
            causes[cause] = causes.get(cause, 0) + 1
            # Still walk sub-expressions to collect any raw numeric constants
            # as weaker fallback evidence in all_literals.
            self.visit(node)

    # --- Statement visitors ---

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.telemetry["has_helpers"] = True
        # Register pure single-return helper functions for symbolic inlining
        arg_names = [a.arg for a in node.args.args]
        defaults: Dict[str, float] = {}
        if node.args.defaults:
            offset = len(arg_names) - len(node.args.defaults)
            for aname, dnode in zip(arg_names[offset:], node.args.defaults):
                dval, _ = self._eval_expr(dnode)
                if dval is not None:
                    defaults[aname] = dval
        # Check if function body has a simple return expression (optionally after simple assignments)
        local_env = dict(defaults)
        ret_expr = None
        for stmt in node.body:
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                ret_expr = stmt.value
                break
        if ret_expr is not None and len(node.body) <= 3:
            self._helpers[node.name] = (arg_names, local_env, ret_expr)
        # Also visit body so literals inside helper functions are still captured
        saved_bindings = dict(self._bindings)
        self._bindings.update(defaults)
        for stmt in node.body:
            self.visit(stmt)
        self._bindings = saved_bindings

    def visit_For(self, node: ast.For) -> None:
        self.telemetry["has_loops"] = True
        self._in_loop += 1
        added_vars: List[str] = []
        if isinstance(node.target, ast.Name):
            self._loop_vars.add(node.target.id)
            self._bindings.pop(node.target.id, None)
            added_vars.append(node.target.id)
        self.generic_visit(node)
        for v in added_vars:
            self._loop_vars.discard(v)
        self._in_loop -= 1

    def visit_If(self, node: ast.If) -> None:
        self.telemetry["has_conditionals"] = True
        self._in_branch += 1
        saved = dict(self._bindings)
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        body_bindings = dict(self._bindings)
        self._bindings = dict(saved)
        for stmt in node.orelse:
            self.visit(stmt)
        else_bindings = dict(self._bindings)
        # Keep only bindings that agree across branches (or were unchanged)
        merged: Dict[str, float] = {}
        for k in set(body_bindings) & set(else_bindings):
            if body_bindings[k] == else_bindings[k]:
                merged[k] = body_bindings[k]
        for k, v in saved.items():
            if k not in body_bindings and k not in else_bindings:
                merged[k] = v
        self._bindings = merged
        self._in_branch -= 1

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        val, _ = self._eval_expr(node)
        if val is not None:
            self.all_literals.add(val)
            self.all_literals.add(abs(val))
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return
        self.all_literals.add(float(node.value))

    def _record_binding(self, target: ast.AST, value_node: Optional[ast.AST]) -> None:
        if isinstance(target, ast.Name):
            val, _ = self._eval_expr(value_node)
            if val is not None:
                self._bindings[target.id] = val
                self.all_literals.add(val)
            else:
                self._bindings.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value_node, (ast.Tuple, ast.List)):
            for t_elt, v_elt in zip(target.elts, value_node.elts):
                self._record_binding(t_elt, v_elt)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            self._record_binding(t, node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name) and node.target.id in self._bindings:
            cur = self._bindings[node.target.id]
            rhs, _ = self._eval_expr(node.value)
            if rhs is not None:
                synth = ast.BinOp(left=ast.Constant(value=cur), op=node.op, right=ast.Constant(value=rhs))
                val, _ = self._eval_expr(synth)
                if val is not None:
                    self._bindings[node.target.id] = val
                    self.all_literals.add(val)
                    return
            self._bindings.pop(node.target.id, None)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._record_binding(node.target, node.value)

    def visit_Call(self, node: ast.Call) -> None:
        name = self._call_name(node.func)
        is_dim = name in _DIMENSIONAL_CALLS
        # Walk chained receiver first so definitions execute in chain order
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        # Positional args
        for arg in node.args:
            if is_dim:
                self._record_dim_arg(arg, name, "")
            else:
                self.visit(arg)
        # Keyword args
        for kw in node.keywords:
            kw_name = kw.arg or ""
            if is_dim and kw_name not in _NONDIM_KW:
                self._record_dim_arg(kw.value, name, kw_name)
            else:
                self.visit(kw.value)

    @staticmethod
    def _call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Attribute):
            return func.attr
        if isinstance(func, ast.Name):
            return func.id
        return ""


def extract_code_literals(code: str) -> Dict[str, Any]:
    """Parse CadQuery source (without executing it) and pull dimensional
    numeric values (including data-flow resolved expressions) plus coverage
    and uncertainty telemetry."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "parse_error": str(e),
            "literals": [],
            "all_literals": set(),
            "telemetry": {
                "total_dim_args": 0,
                "resolved_literal": 0,
                "resolved_dataflow": 0,
                "unresolved_uncertain": 0,
                "coverage_rate": 0.0,
                "unresolved_by_cause": {},
                "has_loops": False,
                "has_conditionals": False,
                "has_helpers": False,
            },
        }
    collector = _LiteralCollector()
    collector.visit(tree)
    tel = collector.telemetry
    tot = tel["total_dim_args"]
    tel["coverage_rate"] = (
        (tel["resolved_literal"] + tel["resolved_dataflow"]) / tot
        if tot > 0 else 1.0
    )
    return {
        "parse_error": None,
        "literals": collector.literals,
        "all_literals": collector.all_literals,
        "telemetry": tel,
    }


def _numbers_close(a: float, b: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= max(1e-3, 0.005 * max(abs(a), abs(b)))


def _extract_nested_numbers(val: Any) -> List[float]:
    out: List[float] = []
    if isinstance(val, bool):
        return out
    if isinstance(val, (int, float)):
        out.append(float(val))
    elif isinstance(val, (list, tuple)):
        for x in val:
            out.extend(_extract_nested_numbers(x))
    return out


def _spec_numeric_values(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All numeric parameter values in the spec, with provenance."""
    out = []
    for f in iter_features(spec):
        for name, entry in f.get("parameters", {}).items():
            # Skip boolean flags (e.g., centered=True) since bool subclasses int in Python
            if isinstance(entry, dict) and isinstance(entry.get("value"), bool):
                continue
            if isinstance(entry, bool):
                continue
            v = _as_mm(entry)
            if v is not None:
                out.append({
                    "feature_id": f["id"], "feature_type": f["type"],
                    "param": name, "value": v,
                    "source": entry.get("source"),
                    "unit": entry.get("unit") or spec.get("unit", "mm"),
                })
            elif isinstance(entry, dict) and isinstance(entry.get("value"), (list, tuple)):
                for nv in _extract_nested_numbers(entry.get("value")):
                    out.append({
                        "feature_id": f["id"], "feature_type": f["type"],
                        "param": name, "value": nv,
                        "source": entry.get("source"),
                        "unit": entry.get("unit") or spec.get("unit", "mm"),
                    })
    return out


def verify_code_against_spec(spec: Dict[str, Any], code: str,
                             strict_all_literals: bool = False) -> Dict[str, Any]:
    """
    Deterministic spec-grounded verification of generated CadQuery code.

    Returns:
        {
          "passed": bool,                 # True if no blocking issue
          "issues": [ {code, severity, feature_id, param, ...} ],
          "assumed_to_reclarify": [...],  # V3 fields routed to the Clarifier
          "checked_fields": int,
        }
    """
    spec = normalize_spec(spec)
    parsed = extract_code_literals(code)
    if parsed["parse_error"]:
        return {
            "passed": False,
            "issues": [{
                "code": "CODE_SYNTAX_ERROR",
                "severity": "blocking",
                "detail": parsed["parse_error"],
            }],
            "assumed_to_reclarify": [],
            "checked_fields": 0,
        }

    dim_literals = [v for v, _, _ in parsed["literals"]]
    pool = dim_literals if dim_literals or not strict_all_literals \
        else sorted(parsed["all_literals"])
    # when no dimensional call was recognized at all, fall back to all literals
    if not dim_literals:
        pool = sorted(parsed["all_literals"])

    # literals inside radius/diameter-taking calls; duality is only allowed
    # against these (otherwise plate thickness 10 could ground hole radius 5).
    radial_pool = [v for v, call_name, _ in parsed["literals"]
                   if call_name in _RADIAL_CALLS]

    issues: List[Dict[str, Any]] = []
    assumed: List[Dict[str, Any]] = []
    numeric_fields = _spec_numeric_values(spec)

    # V1: every confirmed value must appear in the code.
    for field in numeric_fields:
        if field["source"] not in CONFIRMED_SOURCES:
            continue

        def _grounded(lit: float) -> bool:
            if _numbers_close(field["value"], lit):
                return True
            if field["value"] >= 0 and _numbers_close(field["value"], abs(lit)):
                return True
            # radius <-> diameter duality (circle() takes radius; hole() takes
            # diameter), applied only to literals in radial call contexts
            if field["param"] in ("radius", "diameter") and radial_pool:
                return any(
                    _numbers_close(field["value"], rlit)
                    or _numbers_close(field["value"], rlit * 2.0)
                    or _numbers_close(field["value"], rlit / 2.0)
                    for rlit in radial_pool)
            return False

        if not any(_grounded(lit) for lit in pool):
            issues.append({
                "code": "CONFIRMED_VALUE_MISSING",
                "severity": "blocking",
                "feature_id": field["feature_id"],
                "feature_type": field["feature_type"],
                "param": field["param"],
                "expected_mm": field["value"],
                "detail": (f"{field['feature_id']}.{field['param']}="
                           f"{field['value']} mm is {field['source']} in the "
                           f"spec but no matching value appears in the code."),
            })
        if field["source"] == AGENT_ASSUMED:
            assumed.append(field)

    # V3: assumed fields actually realized in code
    for field in numeric_fields:
        if field["source"] != AGENT_ASSUMED:
            continue
        if any(_numbers_close(field["value"], lit) for lit in pool):
            assumed.append(field)

    # V2: dimensional code literals must be supported by some spec value
    spec_values = [f["value"] for f in numeric_fields]
    for value, call_name, where in parsed["literals"]:
        if value in _STRUCTURAL_NUMBERS or abs(value) < 1e-9:
            continue
        if any(_numbers_close(value, sv) or _numbers_close(abs(value), abs(sv)) for sv in spec_values):
            continue
        # radius/diameter duality applies ONLY to radial call contexts
        # (circle/hole/...); a plate length must not be grounded by 2*length.
        if call_name in _RADIAL_CALLS:
            dual = value * 2.0
            dual_inv = value / 2.0
            if any(_numbers_close(dual, sv) or _numbers_close(dual_inv, sv)
                   for sv in spec_values):
                continue
        issues.append({
            "code": "UNSUPPORTED_LITERAL",
            "severity": "warning",
            "call": f".{call_name}({where})".replace("()", ""),
            "literal_mm": value,
            "detail": (f"Code uses {value} in .{call_name}() but no spec "
                       f"parameter supports that value."),
        })

    blocking = [i for i in issues if i["severity"] == "blocking"]
    # de-duplicate assumed fields
    seen = set()
    assumed_unique = []
    for a in assumed:
        key = (a["feature_id"], a["param"])
        if key not in seen:
            seen.add(key)
            assumed_unique.append(a)

    tel = parsed.get("telemetry", {})
    has_unresolved = tel.get("unresolved_uncertain", 0) > 0
    uncertain_verdict = bool(blocking and has_unresolved)

    return {
        "passed": not blocking,
        "issues": issues,
        "assumed_to_reclarify": assumed_unique,
        "checked_fields": len([f for f in numeric_fields
                               if f["source"] in CONFIRMED_SOURCES]),
        "ast_telemetry": tel,
        "uncertain_verdict": uncertain_verdict,
    }


def build_reclarify_request(verification: Dict[str, Any]) -> Optional[str]:
    """
    Route verification failures back to the Clarifier (NOT a code patch).

    Returns a question prompt covering blocking issues and unconfirmed assumed
    fields, or None when the code is fully grounded.
    """
    issues = verification.get("issues", [])
    missing = [i for i in issues if i["code"] == "CONFIRMED_VALUE_MISSING"]
    assumed = verification.get("assumed_to_reclarify", [])
    if not missing and not assumed:
        return None

    lines = ["The structured specification could not be grounded in the "
             "generated code. Please clarify the following before regenerating:"]
    for i, item in enumerate(missing, 1):
        lines.append(f"{i}. {item['detail']}")
    for j, item in enumerate(assumed, len(missing) + 1):
        lines.append(
            f"{j}. The value of {item['feature_id']}.{item['param']} "
            f"({item['value']} mm) is an unconfirmed default. "
            f"Please confirm it or give the intended value.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional LLM semantic channel (non-numeric facts)
# ---------------------------------------------------------------------------

def verify_with_llm(spec: Dict[str, Any], code: str, llm: Any,
                    model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Semantic per-field verification: feature types, boolean operations,
    placement — facts the numeric channel cannot see. The judge must cite the
    spec field each finding relates to; it has no access to the original prompt.
    """
    import json
    from config.spec_verification import (
        SPEC_VERIFIER_SYSTEM_PROMPT,
        SPEC_VERIFIER_USER_TEMPLATE,
    )

    messages = [
        {"role": "system", "content": SPEC_VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": SPEC_VERIFIER_USER_TEMPLATE.format(
            spec_json=json.dumps(normalize_spec(spec), indent=2),
            code=code)},
    ]
    resp = llm.inference(messages, max_new_tokens=1024, temperature=0)
    m = re.search(r"\{.*\}", resp, re.DOTALL)
    if not m:
        return {"passed": None, "issues": [], "error": "unparseable judge response"}
    import json as _json
    parsed = _json.loads(m.group(0))
    parsed.setdefault("issues", [])
    parsed["passed"] = not any(
        i.get("severity") == "blocking" for i in parsed["issues"])
    parsed["channel"] = "llm"
    return parsed
