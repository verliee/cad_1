# -*- coding: utf-8 -*-
"""
生成测试集 STEP：每个模型都包含 box + hex + cyl 三种基底原语。

生成逻辑：
- box 是主基底
- hex 是六棱柱凸台，cyl 是圆柱凸台，每个模型至少各有一个
- 随机改变 hex/cyl 的数量、位置、大小和叠加顺序，形成简单组合体
- 每个模型都加入 chamfer、fillet、hole
- chamfer / fillet 半径覆盖 0.5 到 10
- hole 半径覆盖 0.5 到 20
- 主体大小按特征半径的相对比例反推，保证同一绝对半径会出现在不同相对大小的模型里

输出：
- data/step_test/testpart_0001.step ...
- data/step_test/test_manifest.json
- data/splits_test/test_combo.txt
"""

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Extend.TopologyUtils import TopologyExplorer


# ============================================================
# 1. 配置
# ============================================================
OUTPUT_STEP_DIR = "data/step_test"
OUTPUT_MANIFEST_PATH = os.path.join(OUTPUT_STEP_DIR, "test_manifest.json")
OUTPUT_SPLIT_DIR = "data/splits_test"
OUTPUT_SPLIT_PATH = os.path.join(OUTPUT_SPLIT_DIR, "test_combo.txt")

TOTAL_PARTS = 3000
RANDOM_SEED = 42
PART_NAME_PREFIX = "testpart"

EDGE_SIZE_LEVELS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
HOLE_SIZE_LEVELS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0]

# 这些是“特征尺寸 / 主体最小尺寸”的目标区间。
# 生成器会按这些相对比例反推 box 尺寸，而不是只用固定绝对尺寸。
EDGE_RELATIVE_RATIO_BINS = [
    (0.015, 0.030),
    (0.030, 0.055),
    (0.055, 0.085),
    (0.085, 0.120),
]
HOLE_RELATIVE_RATIO_BINS = [
    (0.012, 0.025),
    (0.025, 0.045),
    (0.045, 0.075),
    (0.075, 0.110),
]

MAX_RETRY_PER_PART = 30
EDGE_FEATURE_MIN_LEN_RATIO = 0.07
MAX_EDGE_FEATURE_CANDIDATES = 36


@dataclass
class PartRecord:
    part_name: str
    step_path: str

    base_dx: float
    base_dy: float
    base_dz: float
    bbox_dx: float
    bbox_dy: float
    bbox_dz: float
    min_bbox_dim: float

    primitive_types: List[str]
    primitive_order: List[str]
    num_hex_bosses: int
    num_cyl_bosses: int

    chamfer_size: float
    chamfer_relative: float
    chamfer_edge_count: int
    chamfer_candidate_edges: int

    fillet_size: float
    fillet_relative: float
    fillet_edge_count: int
    fillet_candidate_edges: int

    hole_radius: float
    hole_relative: float
    hole_axis: str
    num_holes: int

    edge_relative_target: float
    hole_relative_target: float
    notes: str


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


def set_seed(seed: int):
    random.seed(seed)


def write_step(shape, path: str):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 写出失败: {path}")


def get_bbox(shape):
    box = Bnd_Box()
    box.SetGap(0.0)
    brepbndlib.Add(shape, box)
    return box.Get()


def get_bbox_dims(shape):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    return xmax - xmin, ymax - ymin, zmax - zmin


def fuse_shapes(shape_a, shape_b):
    op = BRepAlgoAPI_Fuse(shape_a, shape_b)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("布尔融合失败")
    return op.Shape()


def cut_shapes(shape_a, shape_b):
    op = BRepAlgoAPI_Cut(shape_a, shape_b)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("布尔切除失败")
    return op.Shape()


def edge_length(edge):
    adaptor = BRepAdaptor_Curve(edge)
    if adaptor.GetType() == GeomAbs_Circle:
        return 2.0 * math.pi * adaptor.Circle().Radius()

    p1 = adaptor.Value(adaptor.FirstParameter())
    p2 = adaptor.Value(adaptor.LastParameter())
    return p1.Distance(p2)


def edge_midpoint(edge):
    adaptor = BRepAdaptor_Curve(edge)
    first = adaptor.FirstParameter()
    last = adaptor.LastParameter()
    return adaptor.Value(0.5 * (first + last))


def is_feature_edge(edge):
    edge_type = BRepAdaptor_Curve(edge).GetType()
    return edge_type in {GeomAbs_Line, GeomAbs_Circle}


def make_task_plan(total_parts: int) -> List[Tuple[float, float, float, float, float]]:
    tasks = []
    for i in range(total_parts):
        chamfer_size = EDGE_SIZE_LEVELS[i % len(EDGE_SIZE_LEVELS)]
        fillet_size = EDGE_SIZE_LEVELS[(i // len(EDGE_SIZE_LEVELS)) % len(EDGE_SIZE_LEVELS)]
        hole_radius = HOLE_SIZE_LEVELS[i % len(HOLE_SIZE_LEVELS)]

        edge_bin = EDGE_RELATIVE_RATIO_BINS[(i // len(HOLE_SIZE_LEVELS)) % len(EDGE_RELATIVE_RATIO_BINS)]
        hole_bin = HOLE_RELATIVE_RATIO_BINS[(i // len(EDGE_SIZE_LEVELS)) % len(HOLE_RELATIVE_RATIO_BINS)]
        edge_relative = random.uniform(edge_bin[0], edge_bin[1])
        hole_relative = random.uniform(hole_bin[0], hole_bin[1])

        tasks.append((chamfer_size, fillet_size, hole_radius, edge_relative, hole_relative))

    random.shuffle(tasks)
    return tasks


# ============================================================
# 2. box + hex + cyl 组合体
# ============================================================
def choose_base_dimensions(chamfer_size: float, fillet_size: float, hole_radius: float, edge_rel: float, hole_rel: float):
    target_min_dim = max(chamfer_size / edge_rel, fillet_size / edge_rel, hole_radius / hole_rel)
    target_min_dim = max(35.0, min(target_min_dim, 520.0))

    dims = [
        target_min_dim * random.uniform(1.25, 2.25),
        target_min_dim * random.uniform(1.10, 1.95),
        target_min_dim * random.uniform(1.00, 1.55),
    ]
    random.shuffle(dims)

    dx, dy, dz = dims
    dz = max(dz, target_min_dim * 0.85)
    return dx, dy, dz


def make_base_box(dx: float, dy: float, dz: float):
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape()


def make_hex_prism_z(cx: float, cy: float, z0: float, radius: float, height: float):
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(6):
        angle = math.radians(60.0 * k + 30.0)
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        poly.Add(gp_Pnt(x, y, z0))
    poly.Close()

    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, height)).Shape()


def make_cylinder_z(cx: float, cy: float, z0: float, radius: float, height: float):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(cx, cy, z0), gp_Dir(0, 0, 1)),
        radius,
        height,
    ).Shape()


def choose_top_center(dx: float, dy: float, radius: float):
    margin = max(radius * 1.25, min(dx, dy) * 0.14)
    if margin >= dx * 0.45:
        margin = dx * 0.25
    if margin >= dy * 0.45:
        margin = dy * 0.25
    return random.uniform(margin, dx - margin), random.uniform(margin, dy - margin)


def add_hex_boss(shape, dx: float, dy: float, dz: float):
    radius = min(dx, dy) * random.uniform(0.08, 0.18)
    height = dz * random.uniform(0.16, 0.45)
    overlap = max(0.8, height * 0.08)
    cx, cy = choose_top_center(dx, dy, radius)
    boss = make_hex_prism_z(cx, cy, dz - overlap, radius, height + overlap)
    return fuse_shapes(shape, boss)


def add_cylinder_boss(shape, dx: float, dy: float, dz: float):
    radius = min(dx, dy) * random.uniform(0.07, 0.17)
    height = dz * random.uniform(0.16, 0.42)
    overlap = max(0.8, height * 0.08)
    cx, cy = choose_top_center(dx, dy, radius)
    boss = make_cylinder_z(cx, cy, dz - overlap, radius, height + overlap)
    return fuse_shapes(shape, boss)


def build_composite_shape(dx: float, dy: float, dz: float):
    shape = make_base_box(dx, dy, dz)

    num_hex = random.choice([1, 1, 1, 2])
    num_cyl = random.choice([1, 1, 1, 2])
    primitive_order = ["hex"] * num_hex + ["cyl"] * num_cyl
    random.shuffle(primitive_order)

    for primitive in primitive_order:
        if primitive == "hex":
            shape = add_hex_boss(shape, dx, dy, dz)
        elif primitive == "cyl":
            shape = add_cylinder_boss(shape, dx, dy, dz)

    primitive_types = ["box"] + ["hex"] * num_hex + ["cyl"] * num_cyl
    return shape, primitive_types, primitive_order, num_hex, num_cyl


# ============================================================
# 3. hole / chamfer / fillet
# ============================================================
def collect_feature_edges(shape, prefer: str):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    min_dim = min(xmax - xmin, ymax - ymin, zmax - zmin)
    min_length = min_dim * EDGE_FEATURE_MIN_LEN_RATIO
    height = zmax - zmin

    edges = []
    topo = TopologyExplorer(shape, ignore_orientation=True)
    for edge in topo.edges():
        if not is_feature_edge(edge):
            continue
        length = edge_length(edge)
        if length < min_length:
            continue

        mid = edge_midpoint(edge)
        if prefer == "top" and mid.Z() < zmin + height * 0.54:
            continue
        if prefer == "bottom" and mid.Z() > zmin + height * 0.58:
            continue
        edges.append(edge)

    random.shuffle(edges)
    edges.sort(key=edge_length, reverse=True)
    return edges[:MAX_EDGE_FEATURE_CANDIDATES]


def apply_chamfers(shape, chamfer_size: float):
    edges = collect_feature_edges(shape, prefer="top")
    if not edges:
        edges = collect_feature_edges(shape, prefer="any")

    candidate_count = len(edges)
    if candidate_count == 0:
        return shape, 0, 0

    target_count = random.choice([1, 1, 2, 2, 3])
    for scale in [1.0, 0.85, 0.70, 0.55, 0.40]:
        try:
            mk = BRepFilletAPI_MakeChamfer(shape)
            real_count = 0
            for edge in edges[: min(target_count, len(edges), 4)]:
                try:
                    mk.Add(chamfer_size * scale, edge)
                    real_count += 1
                except Exception:
                    pass
            if real_count == 0:
                continue
            mk.Build()
            if mk.IsDone():
                return mk.Shape(), real_count, candidate_count
        except Exception:
            pass

    for edge in edges[:12]:
        for scale in [0.70, 0.55, 0.40]:
            try:
                mk = BRepFilletAPI_MakeChamfer(shape)
                mk.Add(chamfer_size * scale, edge)
                mk.Build()
                if mk.IsDone():
                    return mk.Shape(), 1, candidate_count
            except Exception:
                pass

    return shape, 0, candidate_count


def apply_fillets(shape, fillet_size: float):
    edges = collect_feature_edges(shape, prefer="bottom")
    if not edges:
        edges = collect_feature_edges(shape, prefer="any")

    candidate_count = len(edges)
    if candidate_count == 0:
        return shape, 0, 0

    target_count = random.choice([1, 1, 2, 2, 3])
    for scale in [1.0, 0.85, 0.70, 0.55, 0.40]:
        try:
            mk = BRepFilletAPI_MakeFillet(shape)
            real_count = 0
            for edge in edges[: min(target_count, len(edges), 4)]:
                try:
                    mk.Add(fillet_size * scale, edge)
                    real_count += 1
                except Exception:
                    pass
            if real_count == 0:
                continue
            mk.Build()
            if mk.IsDone():
                return mk.Shape(), real_count, candidate_count
        except Exception:
            pass

    for edge in edges[:12]:
        for scale in [0.70, 0.55, 0.40]:
            try:
                mk = BRepFilletAPI_MakeFillet(shape)
                mk.Add(fillet_size * scale, edge)
                mk.Build()
                if mk.IsDone():
                    return mk.Shape(), 1, candidate_count
            except Exception:
                pass

    return shape, 0, candidate_count


def add_through_hole(shape, hole_radius: float):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    dx = xmax - xmin
    dy = ymax - ymin
    dz = zmax - zmin
    axis = random.choice(["x", "y", "z"])

    if axis == "x":
        cy = random.uniform(ymin + dy * 0.30, ymax - dy * 0.30)
        cz = random.uniform(zmin + dz * 0.20, zmin + dz * 0.58)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(xmin - 2.0, cy, cz), gp_Dir(1, 0, 0)),
            hole_radius,
            dx + 4.0,
        ).Shape()
    elif axis == "y":
        cx = random.uniform(xmin + dx * 0.30, xmax - dx * 0.30)
        cz = random.uniform(zmin + dz * 0.20, zmin + dz * 0.58)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(cx, ymin - 2.0, cz), gp_Dir(0, 1, 0)),
            hole_radius,
            dy + 4.0,
        ).Shape()
    else:
        cx = random.uniform(xmin + dx * 0.28, xmax - dx * 0.28)
        cy = random.uniform(ymin + dy * 0.28, ymax - dy * 0.28)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(cx, cy, zmin - 2.0), gp_Dir(0, 0, 1)),
            hole_radius,
            dz + 4.0,
        ).Shape()

    return cut_shapes(shape, tool), axis


# ============================================================
# 4. 单零件生成
# ============================================================
def try_generate_one(
    part_name: str,
    chamfer_size: float,
    fillet_size: float,
    hole_radius: float,
    edge_relative_target: float,
    hole_relative_target: float,
):
    dx, dy, dz = choose_base_dimensions(
        chamfer_size,
        fillet_size,
        hole_radius,
        edge_relative_target,
        hole_relative_target,
    )
    shape, primitive_types, primitive_order, num_hex, num_cyl = build_composite_shape(dx, dy, dz)

    shape, chamfer_edge_count, chamfer_candidate_edges = apply_chamfers(shape, chamfer_size)
    if chamfer_edge_count <= 0:
        return None

    shape, fillet_edge_count, fillet_candidate_edges = apply_fillets(shape, fillet_size)
    if fillet_edge_count <= 0:
        return None

    shape, hole_axis = add_through_hole(shape, hole_radius)

    bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
    min_dim = min(bbox_dx, bbox_dy, bbox_dz)

    step_path = os.path.join(OUTPUT_STEP_DIR, f"{part_name}.step")
    write_step(shape, step_path)

    return PartRecord(
        part_name=part_name,
        step_path=step_path,
        base_dx=round(dx, 6),
        base_dy=round(dy, 6),
        base_dz=round(dz, 6),
        bbox_dx=round(bbox_dx, 6),
        bbox_dy=round(bbox_dy, 6),
        bbox_dz=round(bbox_dz, 6),
        min_bbox_dim=round(min_dim, 6),
        primitive_types=primitive_types,
        primitive_order=primitive_order,
        num_hex_bosses=num_hex,
        num_cyl_bosses=num_cyl,
        chamfer_size=round(chamfer_size, 6),
        chamfer_relative=round(chamfer_size / min_dim, 6),
        chamfer_edge_count=chamfer_edge_count,
        chamfer_candidate_edges=chamfer_candidate_edges,
        fillet_size=round(fillet_size, 6),
        fillet_relative=round(fillet_size / min_dim, 6),
        fillet_edge_count=fillet_edge_count,
        fillet_candidate_edges=fillet_candidate_edges,
        hole_radius=round(hole_radius, 6),
        hole_relative=round(hole_radius / min_dim, 6),
        hole_axis=hole_axis,
        num_holes=1,
        edge_relative_target=round(edge_relative_target, 6),
        hole_relative_target=round(hole_relative_target, 6),
        notes="required_box_hex_cyl_with_chamfer_fillet_hole",
    )


def generate_one_part(
    part_name: str,
    chamfer_size: float,
    fillet_size: float,
    hole_radius: float,
    edge_relative_target: float,
    hole_relative_target: float,
):
    last_error = ""
    for _ in range(MAX_RETRY_PER_PART):
        try:
            rec = try_generate_one(
                part_name,
                chamfer_size,
                fillet_size,
                hole_radius,
                edge_relative_target,
                hole_relative_target,
            )
            if rec is not None:
                return rec
        except Exception as e:
            last_error = str(e)

    raise RuntimeError(f"{part_name} 连续重试仍未满足 box+hex+cyl/chamfer/fillet/hole 要求: {last_error}")


# ============================================================
# 5. 数据集生成
# ============================================================
def counter_from_records(records: List[PartRecord], field_name: str) -> Dict[str, int]:
    counter: Dict[str, int] = {}
    for rec in records:
        key = str(getattr(rec, field_name))
        counter[key] = counter.get(key, 0) + 1
    return counter


def print_counter(title: str, counter: Dict[str, int], total: int):
    print(title)
    for name, count in sorted(counter.items(), key=lambda item: float(item[0]) if item[0].replace(".", "", 1).isdigit() else item[0]):
        print(f"  {name:>8s}: {count:5d}  ratio={count / total:.4f}")


def generate_dataset(total_parts: int = TOTAL_PARTS):
    ensure_dir(OUTPUT_STEP_DIR)
    ensure_dir(OUTPUT_SPLIT_DIR)
    set_seed(RANDOM_SEED)

    tasks = make_task_plan(total_parts)
    records: List[PartRecord] = []
    failures: List[Dict] = []

    for i, (chamfer_size, fillet_size, hole_radius, edge_rel, hole_rel) in enumerate(tasks, start=1):
        part_name = f"{PART_NAME_PREFIX}_{i:04d}"
        try:
            rec = generate_one_part(part_name, chamfer_size, fillet_size, hole_radius, edge_rel, hole_rel)
            records.append(rec)
        except Exception as e:
            failures.append(
                {
                    "part_name": part_name,
                    "chamfer_size": chamfer_size,
                    "fillet_size": fillet_size,
                    "hole_radius": hole_radius,
                    "edge_relative_target": edge_rel,
                    "hole_relative_target": hole_rel,
                    "error": str(e),
                }
            )

        if i % 25 == 0 or i == total_parts:
            print(f"进度: {i}/{total_parts}, 成功: {len(records)}, 失败: {len(failures)}")

    if len(records) == 0:
        raise RuntimeError("没有成功生成任何 STEP，请先把 TOTAL_PARTS 改小检查。")

    if len(records) < total_parts:
        print(f"[警告] 目标 {total_parts} 个，只成功生成 {len(records)} 个，失败 {len(failures)} 个。")
        for item in failures[:5]:
            print("失败示例:", item)

    names = sorted([rec.part_name for rec in records])
    save_lines(names, OUTPUT_SPLIT_PATH)

    total_success = len(records)
    chamfer_counter = counter_from_records(records, "chamfer_size")
    fillet_counter = counter_from_records(records, "fillet_size")
    hole_counter = counter_from_records(records, "hole_radius")
    hole_axis_counter = counter_from_records(records, "hole_axis")

    summary = {
        "total_target": total_parts,
        "total_success": total_success,
        "total_failures": len(failures),
        "random_seed": RANDOM_SEED,
        "output_step_dir": OUTPUT_STEP_DIR,
        "split_path": OUTPUT_SPLIT_PATH,
        "required_primitives": ["box", "hex", "cyl"],
        "required_features": ["chamfer", "fillet", "hole"],
        "feature_presence_ratio": {
            "chamfer": 1.0,
            "fillet": 1.0,
            "hole": 1.0,
        },
        "edge_size_levels": EDGE_SIZE_LEVELS,
        "hole_size_levels": HOLE_SIZE_LEVELS,
        "edge_relative_ratio_bins": EDGE_RELATIVE_RATIO_BINS,
        "hole_relative_ratio_bins": HOLE_RELATIVE_RATIO_BINS,
        "chamfer_size_counter": chamfer_counter,
        "fillet_size_counter": fillet_counter,
        "hole_radius_counter": hole_counter,
        "hole_axis_counter": hole_axis_counter,
        "max_retry_per_part": MAX_RETRY_PER_PART,
        "records": [asdict(rec) for rec in records],
        "failures_preview": failures[:100],
    }
    save_json(summary, OUTPUT_MANIFEST_PATH)

    print("生成完成")
    print(f"STEP 输出目录: {OUTPUT_STEP_DIR}")
    print(f"Manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"test split: {OUTPUT_SPLIT_PATH} ({len(names)})")
    print_counter("chamfer 半径分布:", chamfer_counter, total_success)
    print_counter("fillet 半径分布:", fillet_counter, total_success)
    print_counter("hole 半径分布:", hole_counter, total_success)
    print_counter("hole 方向分布:", hole_axis_counter, total_success)


if __name__ == "__main__":
    generate_dataset(TOTAL_PARTS)
