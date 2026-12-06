"""Restricted, vectorized expressions for triangle assignments and seam edges."""

import ast
import re

import numpy as np
import shapely

from .weighted_seamline import (
    _ARRAY_FUNCTIONS, _ArrayRankExpression, _EXPRESSION_NODES, _SAFE_FUNCTIONS,
    _SUMMARY_FUNCTIONS,
)

DEFAULT_EDGE_COST = ('{stat:edge_length} * (laplacian_difference(gsds=["native"], bands=[1]) + '
                     '0.25 * laplacian_magnitude(gsds=[100], bands=[1]))')
TRIANGLE_STATS = {"triangle_area", "center_distance", "polygon_area", "seed_distance",
                  "has_seed", "boundary_clearance", "coverage_count"}
RASTER_FUNCTIONS = {
    "laplacian_difference", "laplacian_magnitude", "raster_cost",
    "brightness_difference", "edge_mismatch", "local_texture",
}


class CostExpression:
    """Compile once. Raster calls become cached scalar cost arrays, never Python callbacks per pixel."""

    def __init__(self, expression, scope):
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError(f"{scope}_cost must be a nonempty expression string")
        self.expression, self.scope = expression, scope
        self.fields, self.stats, self.summaries, self.specifications = {}, {}, {}, []

        def field(match):
            parts = match.group(1).split(":", 1)
            if len(parts) != 2:
                raise ValueError("Cost fields require {var:name}, {stat:name}, or {summary:name}")
            kind, name = (part.strip() for part in parts)
            symbol = f"_field_{len(self.fields) + len(self.stats) + len(self.summaries)}"
            if kind == "stat" and name in (TRIANGLE_STATS if scope == "triangle" else {"edge_length"}):
                self.stats[symbol] = name
            elif scope == "triangle" and kind == "var" and name:
                self.fields[symbol] = name
            elif scope == "triangle" and kind in _SUMMARY_FUNCTIONS and name:
                self.summaries[symbol] = (kind, name)
            else:
                raise ValueError(f"Unsupported {scope} cost field: {match.group(0)}")
            return symbol

        try:
            tree = ast.parse(re.sub(r"\{([A-Za-z_][A-Za-z_0-9]*\s*:\s*[A-Za-z_][A-Za-z_0-9 ]*)\}", field, expression), mode="eval")
        except SyntaxError as error:
            raise ValueError(f"Invalid {scope}_cost expression") from error
        owner = self

        class RasterCalls(ast.NodeTransformer):
            def visit_Call(self, node):
                if not isinstance(node.func, ast.Name) or node.func.id not in RASTER_FUNCTIONS:
                    return self.generic_visit(node)
                if scope != "edge":
                    raise ValueError("Raster cost functions are only allowed in edge_cost")
                name = node.func.id
                try:
                    options = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
                    if len(options) != len(node.keywords) or None in options:
                        raise ValueError("Duplicate/expanded raster arguments")
                    if name == "raster_cost":
                        if len(node.args) != 1:
                            raise ValueError("raster_cost requires one literal raster path")
                        variable = ast.literal_eval(node.args[0])
                    else:
                        if node.args:
                            raise ValueError("Use gsds= and bands= keyword arguments")
                        variable = name
                    gsds, bands = options.pop("gsds", ["native"]), options.pop("bands", [1])
                    if options:
                        raise ValueError("Unknown raster cost arguments")
                    specification = [variable, 1.0, gsds, bands]
                    from .markov_triangles import _variables
                    _variables([specification])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid {name} call: {error}") from error
                if specification not in owner.specifications:
                    owner.specifications.append(specification)
                return ast.copy_location(ast.Name(
                    id=f"_raster_{owner.specifications.index(specification)}", ctx=ast.Load()), node)

        tree = RasterCalls().visit(tree)
        permitted = {*self.fields, *self.stats, *self.summaries,
                     *(f"_raster_{i}" for i in range(len(self.specifications))), *_SAFE_FUNCTIONS}
        for node in ast.walk(tree):
            if not isinstance(node, _EXPRESSION_NODES):
                raise ValueError(f"Unsupported cost expression syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id not in permitted:
                raise ValueError(f"Unknown cost expression name: {node.id}")
            if isinstance(node, ast.Call) and (
                not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS
            ):
                raise ValueError("Only the documented cost functions are allowed")
            if isinstance(node, ast.Constant) and not isinstance(node.value, (float, int, bool)):
                raise ValueError("Only numeric constants are allowed outside raster arguments")
        # Arbitrary nonnegative symmetric costs are supported by swap moves.
        # Positive sums/scalings of metric terms can use faster alpha expansion.
        def metric(node):
            if isinstance(node, ast.Expression):
                return metric(node.body)
            if isinstance(node, ast.Constant):
                return node.value >= 0
            if isinstance(node, ast.Name):
                return node.id.startswith("_raster_") or self.stats.get(node.id) == "edge_length"
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Add):
                    return metric(node.left) and metric(node.right)
                if isinstance(node.op, ast.Mult):
                    def scale(value):
                        return ((isinstance(value, ast.Constant) and value.value >= 0)
                                or (isinstance(value, ast.Name) and self.stats.get(value.id) == 'edge_length'))
                    return ((scale(node.left) and metric(node.right))
                            or (scale(node.right) and metric(node.left)))
            return False
        self.metric = scope == "edge" and metric(tree) and not any(
            spec[0] == "local_texture"
            or any(isinstance(selection, dict) and "smallest" in selection for selection in spec[2:])
            for spec in self.specifications
        )

        def length_power(node):
            """Recognize homogeneous length scaling without changing the expression.

            Raster statistics are held constant for estimates, not for measured
            costs. Mixed/nonhomogeneous expressions deliberately have no scaling.
            """
            if isinstance(node, ast.Expression):
                return length_power(node.body)
            if isinstance(node, ast.Constant):
                return 0
            if isinstance(node, ast.Name):
                return int(self.stats.get(node.id) == "edge_length")
            if isinstance(node, ast.UnaryOp):
                return length_power(node.operand)
            if isinstance(node, ast.BinOp):
                left, right = length_power(node.left), length_power(node.right)
                if left is None or right is None:
                    return None
                if isinstance(node.op, (ast.Add, ast.Sub)):
                    return left if left == right else None
                if isinstance(node.op, ast.Mult):
                    return left + right
                if isinstance(node.op, ast.Div):
                    return left - right
                if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                    return left * node.right.value
            # Functions independent of edge length also have degree zero.
            if not any(isinstance(n, ast.Name) and self.stats.get(n.id) == "edge_length"
                       for n in ast.walk(node)):
                return 0
            return None

        self.length_power = length_power(tree)
        self.code = compile(ast.fix_missing_locations(_ArrayRankExpression().visit(tree)),
                            f"<{scope}_cost>", "eval")

    def evaluate(self, size, *, attributes=None, stats=None, summaries=None, raster_values=()):
        attributes, stats, summaries = attributes or {}, stats or {}, summaries or {}
        try:
            values = {symbol: attributes[field] for symbol, field in self.fields.items()}
            values.update({symbol: np.asarray(stats[name]) for symbol, name in self.stats.items()})
            values.update({symbol: summaries[symbol] for symbol in self.summaries})
            values.update({f"_raster_{i}": value for i, value in enumerate(raster_values)})
            with np.errstate(all="ignore"):
                result = eval(self.code, {"__builtins__": {}, **_ARRAY_FUNCTIONS}, values)
            result = np.broadcast_to(np.asarray(result, dtype=float), (size,)).copy()
        except (KeyError, TypeError, ValueError, ArithmeticError) as error:
            raise ValueError(f"Cannot evaluate {self.scope}_cost: {error}") from error
        if not np.isfinite(result).all() or (self.scope == "edge" and np.any(result < 0)):
            raise ValueError(f"{self.scope}_cost must return finite"
                             + (" nonnegative values" if self.scope == "edge" else " values"))
        return result

    def context(self, frame, image_field_name):
        """Freeze metadata and summaries before workers are launched."""
        summaries = {}
        for symbol, (function, field) in self.summaries.items():
            if field not in frame:
                raise ValueError(f"Missing cost attribute: {field}")
            summaries[symbol] = _SUMMARY_FUNCTIONS[function](frame[field].tolist())
        missing = set(self.fields.values()) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing cost attributes: {sorted(missing)}")
        centers = {}
        for _, row in frame.iterrows():
            center = row.geometry.centroid
            if not row.geometry.covers(center):
                center = shapely.get_point(shapely.shortest_line(center, row.geometry), -1)
            centers[row[image_field_name]] = np.asarray(center.coords)[0]
        return {"expression": self.expression, "summaries": summaries,
                "centers": centers,
                "areas": dict(zip(frame[image_field_name], frame.geometry.area)),
                "attributes": {row[image_field_name]: {field: row[field] for field in self.fields.values()}
                               for _, row in frame.iterrows()}}
