# -*- coding: utf-8 -*-

"""
Generate random CAD parts with 24 common machining features on box, cylinder,
and hex-prism bases.

This script is intentionally geometry-rule based. It produces STEP files plus
a manifest that records the intended machining feature labels and parameters.
The generated STEP files can be fed into lesson_5_v1.py / run_v1.py.
"""

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.GeomAbs import GeomAbs_Line
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Extend.TopologyUtils import TopologyExplorer


OUTPUT_STEP_DIR = "data/step_24_features"
OUTPUT_MANIFEST_PATH = os.path.join(OUTPUT_STEP_DIR, "dataset_manifest_24_features.json")
OUTPUT_SPLIT_DIR = "data/splits_24_features"

TOTAL_PARTS = 2400
RANDOM_SEED = 20260429
MAX_RETRY_PER_PART = 18
MAX_EXTRA_FEATURES = 2

BASE_TYPES = ["box", "cylinder", "hex_prism"]

MACHINING_FEATURES = [
    "chamfer",
    "through_hole",
    "triangular_through_channel",
    "rectangular_through_channel",
    "hexagonal_through_channel",
    "triangular_through_slot",
    "rectangular_through_slot",
    "circular_through_slot",
    "rectangular_through_hole_step",
    "double_sided_through_slot",
    "inclined_through_slot",
    "o_ring_groove",
    "blind_hole",
    "triangular_pocket",
    "rectangular_pocket",
    "hexagonal_pocket",
    "round_end_pocket",
    "rectangular_blind_slot",
    "vertical_round_end_blind_slot",
    "horizontal_round_end_blind_slot",
    "triangular_blind_step",
    "circular_blind_step",
    "rectangular_blind_step",
    "fillet",
]

FEATURE_CN_NAME = {
    "chamfer": "倒角",
    "through_hole": "通孔",
    "triangular_through_channel": "三角形通道",
    "rectangular_through_channel": "矩形通道",
    "hexagonal_through_channel": "六边形通道",
    "triangular_through_slot": "三角形通槽",
    "rectangular_through_slot": "矩形通槽",
    "circular_through_slot": "圆形通槽",
    "rectangular_through_hole_step": "矩形通孔台阶",
    "double_sided_through_slot": "双侧通槽",
    "inclined_through_slot": "斜向通槽",
    "o_ring_groove": "O形环槽",
    "blind_hole": "盲孔",
    "triangular_pocket": "三角形凹槽",
    "rectangular_pocket": "矩形凹槽",
    "hexagonal_pocket": "六边形凹槽",
    "round_end_pocket": "圆形端凹槽",
    "rectangular_blind_slot": "矩形盲槽",
    "vertical_round_end_blind_slot": "垂直圆形端盲槽",
    "horizontal_round_end_blind_slot": "水平圆形端盲槽",
    "triangular_blind_step": "三角形盲台阶",
    "circular_blind_step": "圆形盲台阶",
    "rectangular_blind_step": "矩形盲台阶",
    "fillet": "圆角",
}


@dataclass
class FeatureRecord:
    label_name: str
    label_name_cn: str
    success: bool
    params: Dict[str, float]
    note: str = ""


@dataclass
class PartRecord:
    part_name: str
    step_path: str
    base_type: str
    primary_feature: str
    primary_feature_cn: str
    base_dx: float
    base_dy: float
    base_dz: float
    features: List[Dict]
    success: bool
    retry_count: int
    error: str = ""


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_lines(lines: List[str], path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def write_step(shape, path: str):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed: {path}")


def get_bbox(shape):
    box = Bnd_Box()
    box.SetGap(0.0)
    brepbndlib.Add(shape, box)
    return box.Get()


def bbox_dims(shape):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    return xmax - xmin, ymax - ymin, zmax - zmin


def center_xy(dx, dy, margin):
    x = random.uniform(margin, max(margin, dx - margin))
    y = random.uniform(margin, max(margin, dy - margin))
    return x, y


def boolean_cut(shape, tool):
    op = BRepAlgoAPI_Cut(shape, tool)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("boolean cut failed")
    return op.Shape()


def boolean_fuse(shape_a, shape_b):
    op = BRepAlgoAPI_Fuse(shape_a, shape_b)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("boolean fuse failed")
    return op.Shape()


def make_box_base():
    dx = random.uniform(70.0, 150.0)
    dy = random.uniform(55.0, 130.0)
    dz = random.uniform(35.0, 95.0)
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape(), dx, dy, dz


def make_cylinder_base():
    length = random.uniform(80.0, 170.0)
    radius = random.uniform(28.0, 65.0)
    shape = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, radius * 1.35, radius * 1.35), gp_Dir(1, 0, 0)),
        radius,
        length,
    ).Shape()
    return shape, length, radius * 2.7, radius * 2.7


def make_hex_prism_base():
    length = random.uniform(80.0, 170.0)
    radius = random.uniform(30.0, 65.0)
    cy = radius * 1.25
    cz = radius * 1.25

    poly = BRepBuilderAPI_MakePolygon()
    for k in range(6):
        angle = math.radians(60.0 * k + 30.0)
        poly.Add(gp_Pnt(0.0, cy + radius * math.cos(angle), cz + radius * math.sin(angle)))
    poly.Close()

    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    shape = BRepPrimAPI_MakePrism(face, gp_Vec(length, 0.0, 0.0)).Shape()
    return shape, length, radius * 2.5, radius * 2.5


def make_base(base_type=None):
    base_type = base_type or random.choice(BASE_TYPES)
    if base_type == "box":
        return (base_type, *make_box_base())
    if base_type == "cylinder":
        return (base_type, *make_cylinder_base())
    if base_type == "hex_prism":
        return (base_type, *make_hex_prism_base())
    raise ValueError(f"unknown base_type: {base_type}")


def make_polygon_prism_z(points_xy: List[Tuple[float, float]], z0: float, height: float):
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in points_xy:
        poly.Add(gp_Pnt(x, y, z0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, height)).Shape()


def make_regular_polygon(cx, cy, radius, n, rotation=0.0):
    return [
        (
            cx + radius * math.cos(rotation + 2.0 * math.pi * k / n),
            cy + radius * math.sin(rotation + 2.0 * math.pi * k / n),
        )
        for k in range(n)
    ]


def make_rect_tool(cx, cy, z0, sx, sy, height, angle=0.0):
    ca = math.cos(angle)
    sa = math.sin(angle)
    pts = []
    for px, py in [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]:
        pts.append((cx + px * ca - py * sa, cy + px * sa + py * ca))
    return make_polygon_prism_z(pts, z0, height)


def make_cylinder_z(cx, cy, z0, radius, height):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(cx, cy, z0), gp_Dir(0, 0, 1)),
        radius,
        height,
    ).Shape()


def make_cylinder_x(x0, y, z, radius, length):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(x0, y, z), gp_Dir(1, 0, 0)),
        radius,
        length,
    ).Shape()


def make_cylinder_y(x, y0, z, radius, length):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(x, y0, z), gp_Dir(0, 1, 0)),
        radius,
        length,
    ).Shape()


def edge_midpoint(edge):
    adaptor = BRepAdaptor_Curve(edge)
    first = adaptor.FirstParameter()
    last = adaptor.LastParameter()
    return adaptor.Value(0.5 * (first + last))


def edge_length(edge):
    adaptor = BRepAdaptor_Curve(edge)
    p1 = adaptor.Value(adaptor.FirstParameter())
    p2 = adaptor.Value(adaptor.LastParameter())
    return p1.Distance(p2)


def is_line_edge(edge):
    return BRepAdaptor_Curve(edge).GetType() == GeomAbs_Line


def collect_long_edges(shape, min_length):
    edges = []
    for edge in TopologyExplorer(shape, ignore_orientation=True).edges():
        if is_line_edge(edge) and edge_length(edge) >= min_length:
            edges.append(edge)
    random.shuffle(edges)
    return edges


def apply_chamfer(shape, dims):
    dx, dy, dz = dims
    size = random.uniform(1.0, min(dx, dy, dz) * 0.055)
    edges = collect_long_edges(shape, min(dx, dy, dz) * 0.25)
    if not edges:
        return shape, FeatureRecord("chamfer", FEATURE_CN_NAME["chamfer"], False, {"size": size}, "no candidate edge")

    for edge_count in [random.randint(1, min(4, len(edges))), 1]:
        for scale in [1.0, 0.75, 0.55, 0.40]:
            try:
                mk = BRepFilletAPI_MakeChamfer(shape)
                for edge in edges[:edge_count]:
                    mk.Add(size * scale, edge)
                mk.Build()
                if mk.IsDone():
                    return mk.Shape(), FeatureRecord("chamfer", FEATURE_CN_NAME["chamfer"], True, {"size": size * scale, "edge_count": edge_count})
            except Exception:
                pass
    return shape, FeatureRecord("chamfer", FEATURE_CN_NAME["chamfer"], False, {"size": size}, "chamfer failed")


def apply_fillet(shape, dims):
    dx, dy, dz = dims
    radius = random.uniform(1.0, min(dx, dy, dz) * 0.05)
    edges = collect_long_edges(shape, min(dx, dy, dz) * 0.25)
    if not edges:
        return shape, FeatureRecord("fillet", FEATURE_CN_NAME["fillet"], False, {"radius": radius}, "no candidate edge")

    for edge_count in [random.randint(1, min(4, len(edges))), 1]:
        for scale in [1.0, 0.75, 0.55, 0.40]:
            try:
                mk = BRepFilletAPI_MakeFillet(shape)
                for edge in edges[:edge_count]:
                    mk.Add(radius * scale, edge)
                mk.Build()
                if mk.IsDone():
                    return mk.Shape(), FeatureRecord("fillet", FEATURE_CN_NAME["fillet"], True, {"radius": radius * scale, "edge_count": edge_count})
            except Exception:
                pass
    return shape, FeatureRecord("fillet", FEATURE_CN_NAME["fillet"], False, {"radius": radius}, "fillet failed")


def apply_through_hole(shape, dims):
    dx, dy, dz = dims
    radius = random.uniform(min(dx, dy) * 0.045, min(dx, dy) * 0.11)
    cx, cy = center_xy(dx, dy, radius * 3.0)
    tool = make_cylinder_z(cx, cy, -dz * 0.2, radius, dz * 1.6)
    return boolean_cut(shape, tool), FeatureRecord("through_hole", FEATURE_CN_NAME["through_hole"], True, {"cx": cx, "cy": cy, "radius": radius})


def apply_blind_hole(shape, dims):
    dx, dy, dz = dims
    radius = random.uniform(min(dx, dy) * 0.045, min(dx, dy) * 0.10)
    depth = random.uniform(dz * 0.30, dz * 0.72)
    cx, cy = center_xy(dx, dy, radius * 3.0)
    tool = make_cylinder_z(cx, cy, dz - depth, radius, depth * 1.4)
    return boolean_cut(shape, tool), FeatureRecord("blind_hole", FEATURE_CN_NAME["blind_hole"], True, {"cx": cx, "cy": cy, "radius": radius, "depth": depth})


def apply_polygon_channel(shape, dims, label, n):
    dx, dy, dz = dims
    radius = random.uniform(min(dy, dz) * 0.08, min(dy, dz) * 0.18)
    cx = dx * 0.50
    cy = random.uniform(dy * 0.35, dy * 0.65)
    z0 = -dz * 0.20
    points = make_regular_polygon(cx, cy, radius, n, rotation=random.uniform(0.0, math.pi))
    tool = make_polygon_prism_z(points, z0, dz * 1.45)
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, {"cx": cx, "cy": cy, "radius": radius, "sides": n})


def apply_rect_channel(shape, dims, label="rectangular_through_channel"):
    dx, dy, dz = dims
    sx = random.uniform(dx * 0.18, dx * 0.38)
    sy = random.uniform(dy * 0.12, dy * 0.28)
    cx, cy = center_xy(dx, dy, max(sx, sy) * 0.8)
    tool = make_rect_tool(cx, cy, -dz * 0.25, sx, sy, dz * 1.5, angle=random.choice([0.0, math.pi / 2]))
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, {"cx": cx, "cy": cy, "sx": sx, "sy": sy})


def apply_through_slot(shape, dims, label="rectangular_through_slot", circular=False, triangular=False):
    dx, dy, dz = dims
    length = random.uniform(dx * 0.45, dx * 0.82)
    width = random.uniform(min(dx, dy) * 0.07, min(dx, dy) * 0.16)
    cx, cy = center_xy(dx, dy, max(width * 3.0, length * 0.55))
    if triangular:
        return apply_polygon_channel(shape, dims, label, 3)
    if circular:
        rect = make_rect_tool(cx, cy, -dz * 0.25, length, width, dz * 1.5)
        c1 = make_cylinder_z(cx - length / 2, cy, -dz * 0.25, width / 2, dz * 1.5)
        c2 = make_cylinder_z(cx + length / 2, cy, -dz * 0.25, width / 2, dz * 1.5)
        tool = boolean_fuse(boolean_fuse(rect, c1), c2)
    else:
        tool = make_rect_tool(cx, cy, -dz * 0.25, length, width, dz * 1.5)
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, {"cx": cx, "cy": cy, "length": length, "width": width})


def apply_double_sided_slot(shape, dims):
    dx, dy, dz = dims
    width = random.uniform(min(dx, dy) * 0.06, min(dx, dy) * 0.13)
    length = dx * 1.25
    y1 = dy * random.uniform(0.20, 0.32)
    y2 = dy * random.uniform(0.68, 0.80)
    tool1 = make_rect_tool(dx * 0.5, y1, -dz * 0.20, length, width, dz * 1.4)
    tool2 = make_rect_tool(dx * 0.5, y2, -dz * 0.20, length, width, dz * 1.4)
    return boolean_cut(boolean_cut(shape, tool1), tool2), FeatureRecord("double_sided_through_slot", FEATURE_CN_NAME["double_sided_through_slot"], True, {"width": width, "y1": y1, "y2": y2})


def apply_inclined_slot(shape, dims):
    dx, dy, dz = dims
    length = random.uniform(dx * 0.42, dx * 0.78)
    width = random.uniform(min(dx, dy) * 0.07, min(dx, dy) * 0.14)
    cx, cy = center_xy(dx, dy, length * 0.45)
    angle = random.choice([math.radians(25), math.radians(-25), math.radians(35), math.radians(-35)])
    tool = make_rect_tool(cx, cy, -dz * 0.25, length, width, dz * 1.5, angle=angle)
    return boolean_cut(shape, tool), FeatureRecord("inclined_through_slot", FEATURE_CN_NAME["inclined_through_slot"], True, {"cx": cx, "cy": cy, "length": length, "width": width, "angle_deg": math.degrees(angle)})


def apply_pocket(shape, dims, label, n=None, round_end=False):
    dx, dy, dz = dims
    depth = random.uniform(dz * 0.16, dz * 0.42)
    cx, cy = center_xy(dx, dy, min(dx, dy) * 0.22)
    z0 = dz - depth
    if round_end:
        length = random.uniform(dx * 0.24, dx * 0.45)
        width = random.uniform(min(dx, dy) * 0.08, min(dx, dy) * 0.15)
        rect = make_rect_tool(cx, cy, z0, length, width, depth * 1.4)
        c1 = make_cylinder_z(cx - length / 2, cy, z0, width / 2, depth * 1.4)
        c2 = make_cylinder_z(cx + length / 2, cy, z0, width / 2, depth * 1.4)
        tool = boolean_fuse(boolean_fuse(rect, c1), c2)
        params = {"cx": cx, "cy": cy, "depth": depth, "length": length, "width": width}
    elif n is not None:
        radius = random.uniform(min(dx, dy) * 0.08, min(dx, dy) * 0.18)
        tool = make_polygon_prism_z(make_regular_polygon(cx, cy, radius, n, rotation=random.uniform(0, math.pi)), z0, depth * 1.4)
        params = {"cx": cx, "cy": cy, "depth": depth, "radius": radius, "sides": n}
    else:
        sx = random.uniform(dx * 0.18, dx * 0.36)
        sy = random.uniform(dy * 0.14, dy * 0.34)
        tool = make_rect_tool(cx, cy, z0, sx, sy, depth * 1.4)
        params = {"cx": cx, "cy": cy, "depth": depth, "sx": sx, "sy": sy}
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, params)


def apply_blind_slot(shape, dims, label, round_end=False, vertical=False):
    dx, dy, dz = dims
    depth = random.uniform(dz * 0.18, dz * 0.46)
    length = random.uniform(dx * 0.34, dx * 0.70)
    width = random.uniform(min(dx, dy) * 0.07, min(dx, dy) * 0.15)
    cx, cy = center_xy(dx, dy, length * 0.45)
    angle = math.pi / 2 if vertical else 0.0
    z0 = dz - depth
    if round_end:
        rect = make_rect_tool(cx, cy, z0, length, width, depth * 1.4, angle=angle)
        if vertical:
            c1 = make_cylinder_z(cx, cy - length / 2, z0, width / 2, depth * 1.4)
            c2 = make_cylinder_z(cx, cy + length / 2, z0, width / 2, depth * 1.4)
        else:
            c1 = make_cylinder_z(cx - length / 2, cy, z0, width / 2, depth * 1.4)
            c2 = make_cylinder_z(cx + length / 2, cy, z0, width / 2, depth * 1.4)
        tool = boolean_fuse(boolean_fuse(rect, c1), c2)
    else:
        tool = make_rect_tool(cx, cy, z0, length, width, depth * 1.4, angle=angle)
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, {"cx": cx, "cy": cy, "depth": depth, "length": length, "width": width})


def apply_blind_step(shape, dims, label, n=None, circular=False):
    dx, dy, dz = dims
    depth = random.uniform(dz * 0.10, dz * 0.30)
    cx, cy = center_xy(dx, dy, min(dx, dy) * 0.22)
    z0 = dz - depth
    if circular:
        radius = random.uniform(min(dx, dy) * 0.09, min(dx, dy) * 0.20)
        tool = make_cylinder_z(cx, cy, z0, radius, depth * 1.4)
        params = {"cx": cx, "cy": cy, "depth": depth, "radius": radius}
    elif n is not None:
        radius = random.uniform(min(dx, dy) * 0.10, min(dx, dy) * 0.20)
        tool = make_polygon_prism_z(make_regular_polygon(cx, cy, radius, n, rotation=random.uniform(0, math.pi)), z0, depth * 1.4)
        params = {"cx": cx, "cy": cy, "depth": depth, "radius": radius, "sides": n}
    else:
        sx = random.uniform(dx * 0.20, dx * 0.42)
        sy = random.uniform(dy * 0.18, dy * 0.38)
        tool = make_rect_tool(cx, cy, z0, sx, sy, depth * 1.4)
        params = {"cx": cx, "cy": cy, "depth": depth, "sx": sx, "sy": sy}
    return boolean_cut(shape, tool), FeatureRecord(label, FEATURE_CN_NAME[label], True, params)


def apply_o_ring_groove(shape, dims):
    dx, dy, dz = dims
    major = random.uniform(min(dx, dy) * 0.11, min(dx, dy) * 0.22)
    minor = random.uniform(min(dx, dy) * 0.018, min(dx, dy) * 0.045)
    cx, cy = center_xy(dx, dy, (major + minor) * 1.4)
    # The torus is placed close to the top surface so its subtraction leaves an annular groove.
    tool = BRepPrimAPI_MakeTorus(
        gp_Ax2(gp_Pnt(cx, cy, dz - minor * 0.25), gp_Dir(0, 0, 1)),
        major,
        minor,
    ).Shape()
    return boolean_cut(shape, tool), FeatureRecord("o_ring_groove", FEATURE_CN_NAME["o_ring_groove"], True, {"cx": cx, "cy": cy, "major_radius": major, "minor_radius": minor})


def apply_rectangular_through_hole_step(shape, dims):
    shape, rec1 = apply_rect_channel(shape, dims, label="rectangular_through_hole_step")
    shape, rec2 = apply_through_hole(shape, dims)
    params = dict(rec1.params)
    params["hole_radius"] = rec2.params.get("radius", 0.0)
    return shape, FeatureRecord("rectangular_through_hole_step", FEATURE_CN_NAME["rectangular_through_hole_step"], True, params)


def apply_feature(shape, dims, label):
    if label == "chamfer":
        return apply_chamfer(shape, dims)
    if label == "fillet":
        return apply_fillet(shape, dims)
    if label == "through_hole":
        return apply_through_hole(shape, dims)
    if label == "blind_hole":
        return apply_blind_hole(shape, dims)
    if label == "triangular_through_channel":
        return apply_polygon_channel(shape, dims, label, 3)
    if label == "rectangular_through_channel":
        return apply_rect_channel(shape, dims, label)
    if label == "hexagonal_through_channel":
        return apply_polygon_channel(shape, dims, label, 6)
    if label == "triangular_through_slot":
        return apply_through_slot(shape, dims, label, triangular=True)
    if label == "rectangular_through_slot":
        return apply_through_slot(shape, dims, label)
    if label == "circular_through_slot":
        return apply_through_slot(shape, dims, label, circular=True)
    if label == "rectangular_through_hole_step":
        return apply_rectangular_through_hole_step(shape, dims)
    if label == "double_sided_through_slot":
        return apply_double_sided_slot(shape, dims)
    if label == "inclined_through_slot":
        return apply_inclined_slot(shape, dims)
    if label == "o_ring_groove":
        return apply_o_ring_groove(shape, dims)
    if label == "triangular_pocket":
        return apply_pocket(shape, dims, label, n=3)
    if label == "rectangular_pocket":
        return apply_pocket(shape, dims, label)
    if label == "hexagonal_pocket":
        return apply_pocket(shape, dims, label, n=6)
    if label == "round_end_pocket":
        return apply_pocket(shape, dims, label, round_end=True)
    if label == "rectangular_blind_slot":
        return apply_blind_slot(shape, dims, label)
    if label == "vertical_round_end_blind_slot":
        return apply_blind_slot(shape, dims, label, round_end=True, vertical=True)
    if label == "horizontal_round_end_blind_slot":
        return apply_blind_slot(shape, dims, label, round_end=True, vertical=False)
    if label == "triangular_blind_step":
        return apply_blind_step(shape, dims, label, n=3)
    if label == "circular_blind_step":
        return apply_blind_step(shape, dims, label, circular=True)
    if label == "rectangular_blind_step":
        return apply_blind_step(shape, dims, label)
    raise ValueError(f"unsupported feature label: {label}")


def make_task_plan(total_parts):
    labels = []
    while len(labels) < total_parts:
        labels.extend(MACHINING_FEATURES)
    labels = labels[:total_parts]
    random.shuffle(labels)
    return labels


def try_generate_one(part_name, primary_feature):
    base_type, shape, dx, dy, dz = make_base()
    features = []
    retry_note = ""

    shape, record = apply_feature(shape, (dx, dy, dz), primary_feature)
    features.append(asdict(record))
    if not record.success:
        raise RuntimeError(f"primary feature failed: {primary_feature}: {record.note}")

    extra_count = random.randint(0, MAX_EXTRA_FEATURES)
    extra_candidates = [f for f in MACHINING_FEATURES if f != primary_feature]
    random.shuffle(extra_candidates)
    for label in extra_candidates[:extra_count]:
        try:
            shape, record = apply_feature(shape, (dx, dy, dz), label)
            features.append(asdict(record))
        except Exception as exc:
            features.append(asdict(FeatureRecord(label, FEATURE_CN_NAME[label], False, {}, f"extra failed: {exc}")))

    step_path = os.path.join(OUTPUT_STEP_DIR, f"{part_name}.step")
    write_step(shape, step_path)

    return PartRecord(
        part_name=part_name,
        step_path=step_path,
        base_type=base_type,
        primary_feature=primary_feature,
        primary_feature_cn=FEATURE_CN_NAME[primary_feature],
        base_dx=round(dx, 6),
        base_dy=round(dy, 6),
        base_dz=round(dz, 6),
        features=features,
        success=True,
        retry_count=0,
        error=retry_note,
    )


def generate_one_part(part_index, primary_feature):
    for retry in range(1, MAX_RETRY_PER_PART + 1):
        part_name = f"m24_{part_index:05d}_{primary_feature}"
        try:
            record = try_generate_one(part_name, primary_feature)
            record.retry_count = retry
            return record
        except Exception as exc:
            last_error = str(exc)

    return PartRecord(
        part_name=f"m24_{part_index:05d}_{primary_feature}",
        step_path="",
        base_type="",
        primary_feature=primary_feature,
        primary_feature_cn=FEATURE_CN_NAME[primary_feature],
        base_dx=0.0,
        base_dy=0.0,
        base_dz=0.0,
        features=[],
        success=False,
        retry_count=MAX_RETRY_PER_PART,
        error=last_error,
    )


def write_splits(records):
    names = [r.part_name for r in records if r.success]
    random.shuffle(names)
    n = len(names)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train = sorted(names[:n_train])
    val = sorted(names[n_train:n_train + n_val])
    test = sorted(names[n_train + n_val:])
    save_lines(train, os.path.join(OUTPUT_SPLIT_DIR, "train.txt"))
    save_lines(val, os.path.join(OUTPUT_SPLIT_DIR, "val.txt"))
    save_lines(test, os.path.join(OUTPUT_SPLIT_DIR, "test.txt"))
    return train, val, test


def parse_args():
    parser = argparse.ArgumentParser(description="Generate STEP dataset with 24 machining features on box/cylinder/hex-prism bases.")
    parser.add_argument("--total", type=int, default=TOTAL_PARTS, help="number of parts to generate")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="random seed")
    parser.add_argument("--output", default=OUTPUT_STEP_DIR, help="output STEP directory")
    parser.add_argument("--manifest", default=None, help="manifest JSON path")
    parser.add_argument("--no-split", action="store_true", help="do not write train/val/test split files")
    parser.add_argument("--max-extra", type=int, default=MAX_EXTRA_FEATURES, help="max random extra features per part")
    return parser.parse_args()


def main():
    global OUTPUT_STEP_DIR, OUTPUT_MANIFEST_PATH, MAX_EXTRA_FEATURES

    args = parse_args()
    OUTPUT_STEP_DIR = args.output
    OUTPUT_MANIFEST_PATH = args.manifest or os.path.join(OUTPUT_STEP_DIR, "dataset_manifest_24_features.json")
    MAX_EXTRA_FEATURES = max(0, int(args.max_extra))

    ensure_dir(OUTPUT_STEP_DIR)
    random.seed(args.seed)

    tasks = make_task_plan(args.total)
    records = []
    success_count = 0
    feature_success_counter = {label: 0 for label in MACHINING_FEATURES}

    for idx, primary_feature in enumerate(tasks, start=1):
        record = generate_one_part(idx, primary_feature)
        records.append(record)
        if record.success:
            success_count += 1
            feature_success_counter[record.primary_feature] += 1
        status = "ok" if record.success else "failed"
        print(f"[{idx}/{len(tasks)}] {record.part_name} {status}")

    train, val, test = [], [], []
    if not args.no_split:
        train, val, test = write_splits(records)

    manifest = {
        "generator": "gen_24_machining_features.py",
        "random_seed": args.seed,
        "total_requested": args.total,
        "num_success": success_count,
        "num_failed": len(records) - success_count,
        "base_types": BASE_TYPES,
        "feature_labels": MACHINING_FEATURES,
        "feature_cn_name": FEATURE_CN_NAME,
        "feature_success_counter": feature_success_counter,
        "output_step_dir": OUTPUT_STEP_DIR,
        "split_dir": OUTPUT_SPLIT_DIR if not args.no_split else None,
        "num_train": len(train),
        "num_val": len(val),
        "num_test": len(test),
        "records": [asdict(r) for r in records],
    }
    save_json(manifest, OUTPUT_MANIFEST_PATH)

    print("\n========== 生成完成 ==========")
    print(f"STEP 输出目录: {OUTPUT_STEP_DIR}")
    print(f"manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"成功: {success_count}, 失败: {len(records) - success_count}")
    if not args.no_split:
        print(f"split: train={len(train)}, val={len(val)}, test={len(test)} -> {OUTPUT_SPLIT_DIR}")


if __name__ == "__main__":
    main()
