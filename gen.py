# -*- coding: utf-8 -*-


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
OUTPUT_STEP_DIR = "data/step"
OUTPUT_MANIFEST_PATH = os.path.join(OUTPUT_STEP_DIR, "dataset_manifest_gen_combo.json")
OUTPUT_SPLIT_DIR = "data/splits"

TOTAL_PARTS = 3000
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

PART_NAME_PREFIX = "gpart"

# 组合体比例：box 是每个零件的主基底，hex/cyl 以凸台形式随机组合上去。
COMPOSITION_WEIGHTS = {
    "box_hex": 0.28,
    "box_cyl": 0.28,
    "box_hex_cyl": 0.34,
    "box_hex_multi_cyl": 0.10,
}

# 特征家族比例：用于控制 chamfer / fillet / hole 的出现组合。
FAMILY_WEIGHTS = {
    "chamfer_only": 0.22,
    "fillet_only": 0.16,
    "hole_only": 0.12,
    "hole_chamfer": 0.20,
    "hole_fillet": 0.10,
    "fillet_chamfer": 0.12,
    "all_three": 0.08,
}

MIN_REQUIRED = {
    "chamfer_only": {"chamfer_edges": 1, "fillet_edges": 0, "holes": 0},
    "fillet_only": {"chamfer_edges": 0, "fillet_edges": 1, "holes": 0},
    "hole_only": {"chamfer_edges": 0, "fillet_edges": 0, "holes": 1},
    "hole_chamfer": {"chamfer_edges": 1, "fillet_edges": 0, "holes": 1},
    "hole_fillet": {"chamfer_edges": 0, "fillet_edges": 1, "holes": 1},
    "fillet_chamfer": {"chamfer_edges": 1, "fillet_edges": 1, "holes": 0},
    "all_three": {"chamfer_edges": 1, "fillet_edges": 1, "holes": 1},
}

SIZE_LEVELS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
MAX_RETRY_PER_PART = 25


# ============================================================
# 2. 数据结构
# ============================================================
@dataclass
class PartRecord:
    part_name: str
    composition: str
    family: str
    step_path: str

    base_dx: float
    base_dy: float
    base_dz: float
    bbox_dx: float
    bbox_dy: float
    bbox_dz: float
    min_bbox_dim: float

    primitive_types: List[str]
    num_hex_bosses: int
    num_cyl_bosses: int

    num_holes: int
    hole_radius: float
    hole_axis: str
    hole_relative: float

    chamfer_size: float
    chamfer_relative: float
    chamfer_edge_count: int
    chamfer_candidate_edges: int
    chamfer_success: bool

    fillet_size: float
    fillet_relative: float
    fillet_edge_count: int
    fillet_candidate_edges: int
    fillet_success: bool

    chamfer_anchor: float
    fillet_anchor: float


# ============================================================
# 3. 基础工具
# ============================================================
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


def weighted_counts(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    keys = list(weights.keys())
    raw = {k: total * weights[k] for k in keys}
    counts = {k: int(math.floor(v)) for k, v in raw.items()}
    remain = total - sum(counts.values())
    frac_order = sorted(keys, key=lambda k: raw[k] - counts[k], reverse=True)
    for i in range(remain):
        counts[frac_order[i % len(frac_order)]] += 1
    return counts


def make_task_plan(total_parts: int) -> List[Tuple[str, str, float, float]]:
    composition_counts = weighted_counts(total_parts, COMPOSITION_WEIGHTS)
    family_counts = weighted_counts(total_parts, FAMILY_WEIGHTS)

    compositions = []
    for composition, count in composition_counts.items():
        compositions.extend([composition] * count)

    families = []
    for family, count in family_counts.items():
        families.extend([family] * count)

    random.shuffle(compositions)
    random.shuffle(families)

    tasks = []
    for i in range(total_parts):
        chamfer_anchor = SIZE_LEVELS[i % len(SIZE_LEVELS)]
        fillet_anchor = SIZE_LEVELS[(i // len(SIZE_LEVELS)) % len(SIZE_LEVELS)]
        tasks.append((compositions[i], families[i], chamfer_anchor, fillet_anchor))

    random.shuffle(tasks)
    return tasks


def get_bbox(shape):
    box = Bnd_Box()
    box.SetGap(0.0)
    brepbndlib.Add(shape, box)
    return box.Get()


def get_bbox_dims(shape):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    return xmax - xmin, ymax - ymin, zmax - zmin


def write_step(shape, path: str):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 写出失败: {path}")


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
    return adaptor.Value(0.5 * (adaptor.FirstParameter() + adaptor.LastParameter()))


def is_supported_feature_edge(edge):
    edge_type = BRepAdaptor_Curve(edge).GetType()
    return edge_type in {GeomAbs_Line, GeomAbs_Circle}


# ============================================================
# 4. 基础几何原语
# ============================================================
def make_base_box():
    dx = random.uniform(45.0, 140.0)
    dy = random.uniform(35.0, 105.0)
    dz = random.uniform(20.0, 70.0)
    shape = BRepPrimAPI_MakeBox(dx, dy, dz).Shape()
    return shape, dx, dy, dz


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


def add_hex_boss(shape, dx: float, dy: float, dz: float):
    margin = min(dx, dy) * 0.22
    if margin >= min(dx, dy) * 0.45:
        margin = min(dx, dy) * 0.18

    radius = min(dx, dy) * random.uniform(0.10, 0.22)
    height = dz * random.uniform(0.22, 0.55)
    overlap = max(0.5, height * 0.08)

    cx = random.uniform(margin, dx - margin)
    cy = random.uniform(margin, dy - margin)
    boss = make_hex_prism_z(cx, cy, dz - overlap, radius, height + overlap)
    return fuse_shapes(shape, boss)


def add_cylinder_boss(shape, dx: float, dy: float, dz: float):
    margin = min(dx, dy) * 0.22
    if margin >= min(dx, dy) * 0.45:
        margin = min(dx, dy) * 0.18

    radius = min(dx, dy) * random.uniform(0.09, 0.20)
    height = dz * random.uniform(0.18, 0.50)
    overlap = max(0.5, height * 0.08)

    cx = random.uniform(margin, dx - margin)
    cy = random.uniform(margin, dy - margin)
    boss = make_cylinder_z(cx, cy, dz - overlap, radius, height + overlap)
    return fuse_shapes(shape, boss)


def build_composite_shape(composition: str):
    shape, dx, dy, dz = make_base_box()
    num_hex = 0
    num_cyl = 0

    if composition == "box_hex":
        shape = add_hex_boss(shape, dx, dy, dz)
        num_hex += 1
    elif composition == "box_cyl":
        shape = add_cylinder_boss(shape, dx, dy, dz)
        num_cyl += 1
    elif composition == "box_hex_cyl":
        ops = ["hex", "cyl"]
        random.shuffle(ops)
        for op_name in ops:
            if op_name == "hex":
                shape = add_hex_boss(shape, dx, dy, dz)
                num_hex += 1
            else:
                shape = add_cylinder_boss(shape, dx, dy, dz)
                num_cyl += 1
    elif composition == "box_hex_multi_cyl":
        shape = add_hex_boss(shape, dx, dy, dz)
        num_hex += 1
        for _ in range(random.choice([2, 2, 3])):
            shape = add_cylinder_boss(shape, dx, dy, dz)
            num_cyl += 1
    else:
        raise ValueError(f"未知 composition: {composition}")

    primitive_types = ["box"] + ["hex"] * num_hex + ["cyl"] * num_cyl
    return shape, dx, dy, dz, primitive_types, num_hex, num_cyl


# ============================================================
# 5. hole / chamfer / fillet
# ============================================================
def choose_feature_size(anchor: float, min_dim: float):
    size = anchor * random.uniform(0.90, 1.10)
    lower = min_dim * 0.012
    upper = min_dim * 0.11
    return max(lower, min(size, upper))


def choose_hole_radius(min_dim: float):
    radius = min_dim * random.uniform(0.025, 0.065)
    return max(0.6, min(radius, 5.0))


def add_through_hole(shape, radius: float):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    dx = xmax - xmin
    dy = ymax - ymin
    dz = zmax - zmin
    axis = random.choice(["x", "y", "z"])

    if axis == "x":
        cy = random.uniform(ymin + dy * 0.28, ymax - dy * 0.28)
        cz = random.uniform(zmin + dz * 0.24, zmin + dz * 0.62)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(xmin - 1.0, cy, cz), gp_Dir(1, 0, 0)),
            radius,
            dx + 2.0,
        ).Shape()
    elif axis == "y":
        cx = random.uniform(xmin + dx * 0.28, xmax - dx * 0.28)
        cz = random.uniform(zmin + dz * 0.24, zmin + dz * 0.62)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(cx, ymin - 1.0, cz), gp_Dir(0, 1, 0)),
            radius,
            dy + 2.0,
        ).Shape()
    else:
        cx = random.uniform(xmin + dx * 0.25, xmax - dx * 0.25)
        cy = random.uniform(ymin + dy * 0.25, ymax - dy * 0.25)
        tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(cx, cy, zmin - 1.0), gp_Dir(0, 0, 1)),
            radius,
            dz + 2.0,
        ).Shape()

    return cut_shapes(shape, tool), axis


def collect_feature_edges(shape, prefer: str, min_length: float):
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    dz = zmax - zmin

    edges = []
    topo = TopologyExplorer(shape, ignore_orientation=True)
    for edge in topo.edges():
        if not is_supported_feature_edge(edge):
            continue

        length = edge_length(edge)
        if length < min_length:
            continue

        mid = edge_midpoint(edge)
        if prefer == "top" and mid.Z() < zmin + dz * 0.58:
            continue
        if prefer == "bottom" and mid.Z() > zmin + dz * 0.55:
            continue

        edges.append(edge)

    random.shuffle(edges)
    edges.sort(key=edge_length, reverse=True)
    return edges


def apply_chamfers(shape, chamfer_size: float, target_count: int):
    if target_count <= 0:
        return shape, 0, 0

    bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
    min_length = min(bbox_dx, bbox_dy, bbox_dz) * 0.08
    edges = collect_feature_edges(shape, prefer="top", min_length=min_length)
    if not edges:
        edges = collect_feature_edges(shape, prefer="any", min_length=min_length)

    candidate_count = len(edges)
    if candidate_count == 0:
        return shape, 0, 0

    for scale in [1.00, 0.85, 0.70, 0.55, 0.40]:
        selected = edges[: min(target_count, len(edges), 4)]
        try:
            mk = BRepFilletAPI_MakeChamfer(shape)
            real_count = 0
            for edge in selected:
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

    for edge in edges[:10]:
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


def apply_fillets(shape, fillet_size: float, target_count: int):
    if target_count <= 0:
        return shape, 0, 0

    bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
    min_length = min(bbox_dx, bbox_dy, bbox_dz) * 0.08
    edges = collect_feature_edges(shape, prefer="bottom", min_length=min_length)
    if not edges:
        edges = collect_feature_edges(shape, prefer="any", min_length=min_length)

    candidate_count = len(edges)
    if candidate_count == 0:
        return shape, 0, 0

    for scale in [1.00, 0.85, 0.70, 0.55, 0.40]:
        selected = edges[: min(target_count, len(edges), 4)]
        try:
            mk = BRepFilletAPI_MakeFillet(shape)
            real_count = 0
            for edge in selected:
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

    for edge in edges[:10]:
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


def family_requirements_ok(family: str, chamfer_edge_count: int, fillet_edge_count: int, num_holes: int):
    req = MIN_REQUIRED[family]
    if chamfer_edge_count < req["chamfer_edges"]:
        return False
    if fillet_edge_count < req["fillet_edges"]:
        return False
    if num_holes < req["holes"]:
        return False
    return True


# ============================================================
# 6. 单零件生成
# ============================================================
def try_generate_one(part_name: str, composition: str, family: str, chamfer_anchor: float, fillet_anchor: float):
    shape, base_dx, base_dy, base_dz, primitive_types, num_hex, num_cyl = build_composite_shape(composition)

    bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
    min_dim = min(bbox_dx, bbox_dy, bbox_dz)

    chamfer_size = 0.0
    fillet_size = 0.0
    hole_radius = 0.0
    hole_axis = ""

    chamfer_edge_count = 0
    chamfer_candidate_edges = 0
    fillet_edge_count = 0
    fillet_candidate_edges = 0
    num_holes = 0

    if family in {"chamfer_only", "hole_chamfer", "fillet_chamfer", "all_three"}:
        chamfer_size = choose_feature_size(chamfer_anchor, min_dim)
        target_chamfers = random.choice([1, 1, 2, 2, 3])
        shape, chamfer_edge_count, chamfer_candidate_edges = apply_chamfers(
            shape, chamfer_size, target_chamfers
        )

    if family in {"fillet_only", "hole_fillet", "fillet_chamfer", "all_three"}:
        bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
        min_dim = min(bbox_dx, bbox_dy, bbox_dz)
        fillet_size = choose_feature_size(fillet_anchor, min_dim)
        target_fillets = random.choice([1, 1, 2, 2, 3])
        shape, fillet_edge_count, fillet_candidate_edges = apply_fillets(
            shape, fillet_size, target_fillets
        )

    if family in {"hole_only", "hole_chamfer", "hole_fillet", "all_three"}:
        bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
        min_dim = min(bbox_dx, bbox_dy, bbox_dz)
        hole_radius = choose_hole_radius(min_dim)
        shape, hole_axis = add_through_hole(shape, hole_radius)
        num_holes = 1

    if not family_requirements_ok(family, chamfer_edge_count, fillet_edge_count, num_holes):
        return None

    bbox_dx, bbox_dy, bbox_dz = get_bbox_dims(shape)
    min_dim = min(bbox_dx, bbox_dy, bbox_dz)

    step_path = os.path.join(OUTPUT_STEP_DIR, f"{part_name}.step")
    write_step(shape, step_path)

    return PartRecord(
        part_name=part_name,
        composition=composition,
        family=family,
        step_path=step_path,
        base_dx=round(base_dx, 6),
        base_dy=round(base_dy, 6),
        base_dz=round(base_dz, 6),
        bbox_dx=round(bbox_dx, 6),
        bbox_dy=round(bbox_dy, 6),
        bbox_dz=round(bbox_dz, 6),
        min_bbox_dim=round(min_dim, 6),
        primitive_types=primitive_types,
        num_hex_bosses=num_hex,
        num_cyl_bosses=num_cyl,
        num_holes=num_holes,
        hole_radius=round(hole_radius, 6),
        hole_axis=hole_axis,
        hole_relative=round(hole_radius / min_dim, 6) if hole_radius > 0 else 0.0,
        chamfer_size=round(chamfer_size, 6),
        chamfer_relative=round(chamfer_size / min_dim, 6) if chamfer_size > 0 else 0.0,
        chamfer_edge_count=chamfer_edge_count,
        chamfer_candidate_edges=chamfer_candidate_edges,
        chamfer_success=(chamfer_edge_count > 0),
        fillet_size=round(fillet_size, 6),
        fillet_relative=round(fillet_size / min_dim, 6) if fillet_size > 0 else 0.0,
        fillet_edge_count=fillet_edge_count,
        fillet_candidate_edges=fillet_candidate_edges,
        fillet_success=(fillet_edge_count > 0),
        chamfer_anchor=chamfer_anchor,
        fillet_anchor=fillet_anchor,
    )


def generate_one_part(part_name: str, composition: str, family: str, chamfer_anchor: float, fillet_anchor: float):
    last_error = ""
    for _ in range(MAX_RETRY_PER_PART):
        try:
            rec = try_generate_one(part_name, composition, family, chamfer_anchor, fillet_anchor)
            if rec is not None:
                return rec
        except Exception as e:
            last_error = str(e)

    raise RuntimeError(
        f"{part_name} composition={composition}, family={family} 连续重试仍未满足要求: {last_error}"
    )


# ============================================================
# 7. 数据集生成
# ============================================================
def generate_dataset(total_parts: int = TOTAL_PARTS):
    ensure_dir(OUTPUT_STEP_DIR)
    ensure_dir(OUTPUT_SPLIT_DIR)
    set_seed(RANDOM_SEED)

    ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO 必须等于 1.0")

    tasks = make_task_plan(total_parts)
    records: List[PartRecord] = []
    failures: List[Dict] = []

    for i, (composition, family, chamfer_anchor, fillet_anchor) in enumerate(tasks, start=1):
        part_name = f"{PART_NAME_PREFIX}_{i:04d}"
        try:
            rec = generate_one_part(part_name, composition, family, chamfer_anchor, fillet_anchor)
            records.append(rec)
        except Exception as e:
            failures.append(
                {
                    "part_name": part_name,
                    "composition": composition,
                    "family": family,
                    "chamfer_anchor": chamfer_anchor,
                    "fillet_anchor": fillet_anchor,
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

    names = [r.part_name for r in records]
    random.shuffle(names)
    n_train = int(len(names) * TRAIN_RATIO)
    n_val = int(len(names) * VAL_RATIO)

    train_names = sorted(names[:n_train])
    val_names = sorted(names[n_train:n_train + n_val])
    test_names = sorted(names[n_train + n_val:])

    train_path = os.path.join(OUTPUT_SPLIT_DIR, "train_gen_combo.txt")
    val_path = os.path.join(OUTPUT_SPLIT_DIR, "val_gen_combo.txt")
    test_path = os.path.join(OUTPUT_SPLIT_DIR, "test_gen_combo.txt")

    save_lines(train_names, train_path)
    save_lines(val_names, val_path)
    save_lines(test_names, test_path)

    composition_counter: Dict[str, int] = {}
    family_counter: Dict[str, int] = {}
    feature_counter = {"hole": 0, "chamfer": 0, "fillet": 0}

    for rec in records:
        composition_counter[rec.composition] = composition_counter.get(rec.composition, 0) + 1
        family_counter[rec.family] = family_counter.get(rec.family, 0) + 1
        if rec.num_holes > 0:
            feature_counter["hole"] += 1
        if rec.chamfer_success:
            feature_counter["chamfer"] += 1
        if rec.fillet_success:
            feature_counter["fillet"] += 1

    total_success = len(records)
    feature_ratio = {
        name: round(count / total_success, 6)
        for name, count in feature_counter.items()
    }

    summary = {
        "total_target": total_parts,
        "total_success": total_success,
        "total_failures": len(failures),
        "random_seed": RANDOM_SEED,
        "output_step_dir": OUTPUT_STEP_DIR,
        "composition_weights": COMPOSITION_WEIGHTS,
        "composition_counter": composition_counter,
        "family_weights": FAMILY_WEIGHTS,
        "family_counter": family_counter,
        "feature_counter": feature_counter,
        "feature_ratio": feature_ratio,
        "size_levels": SIZE_LEVELS,
        "min_required": MIN_REQUIRED,
        "max_retry_per_part": MAX_RETRY_PER_PART,
        "split": {
            "train": train_path,
            "val": val_path,
            "test": test_path,
            "train_count": len(train_names),
            "val_count": len(val_names),
            "test_count": len(test_names),
        },
        "records": [asdict(r) for r in records],
        "failures_preview": failures[:100],
    }
    save_json(summary, OUTPUT_MANIFEST_PATH)

    print("生成完成")
    print(f"STEP 输出目录: {OUTPUT_STEP_DIR}")
    print(f"Manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"train: {train_path} ({len(train_names)})")
    print(f"val  : {val_path} ({len(val_names)})")
    print(f"test : {test_path} ({len(test_names)})")
    print("组合体比例:")
    for name, count in sorted(composition_counter.items()):
        print(f"  {name:18s}: {count:5d}  ratio={count / total_success:.4f}")
    print("特征家族比例:")
    for name, count in sorted(family_counter.items()):
        print(f"  {name:18s}: {count:5d}  ratio={count / total_success:.4f}")
    print("单特征实际出现比例:")
    for name, count in sorted(feature_counter.items()):
        print(f"  {name:18s}: {count:5d}  ratio={count / total_success:.4f}")


if __name__ == "__main__":
    generate_dataset(TOTAL_PARTS)
