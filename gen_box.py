# -*- coding: utf-8 -*-

import json
import math
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IFSelect import IFSelect_RetDone

from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax2
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
from OCC.Core.Bnd import Bnd_Box
try:
    from OCC.Core.BRepBndLib import brepbndlib
except ImportError:
    brepbndlib = None
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.BRepGProp import brepgprop_SurfaceProperties
try:
    from OCC.Core.BRepGProp import brepgprop
except ImportError:
    brepgprop = None
from OCC.Core.GProp import GProp_GProps
from OCC.Core.GeomAbs import GeomAbs_Plane, GeomAbs_Line
from OCC.Extend.TopologyUtils import TopologyExplorer

# ============================================================
# 1. 配置
# ============================================================
OUTPUT_STEP_DIR = "data/step"
OUTPUT_MANIFEST_PATH = os.path.join(OUTPUT_STEP_DIR, "dataset_manifest_box.json")

TOTAL_PARTS = 3000
RANDOM_SEED = 42

FEATURE_LEVELS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]

RELATIVE_RATIO_BINS = [
    (0.03, 0.05),
    (0.05, 0.08),
    (0.08, 0.12),
    (0.12, 0.16),
]


FAMILY_WEIGHTS = {
    "chamfer_only": 0.22,
    "fillet_only": 0.16,
    "hole_only": 0.12,
    "hole_chamfer": 0.20,
    "hole_fillet": 0.10,
    "fillet_chamfer": 0.12,
    "all_three": 0.08,
}

GENERATE_SIMPLE_SPLIT = True
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


MIN_REQUIRED = {
    "chamfer_only": {"chamfer_edges": 2, "fillet_edges": 0, "holes": 0},
    "fillet_only": {"chamfer_edges": 0, "fillet_edges": 2, "holes": 0},
    "hole_only": {"chamfer_edges": 0, "fillet_edges": 0, "holes": 1},
    "hole_chamfer": {"chamfer_edges": 2, "fillet_edges": 0, "holes": 1},
    "hole_fillet": {"chamfer_edges": 0, "fillet_edges": 2, "holes": 1},
    "fillet_chamfer": {"chamfer_edges": 1, "fillet_edges": 1, "holes": 0},
    "all_three": {"chamfer_edges": 1, "fillet_edges": 1, "holes": 1},
}

MAX_RETRY_PER_PART = 12


@dataclass
class PartRecord:
    part_name: str
    family: str
    step_path: str
    box_dx: float
    box_dy: float
    box_dz: float
    min_box_dim: float
    size_anchor: float
    size_anchor_relative: float
    chamfer_size: float
    chamfer_relative: float
    fillet_size: float
    fillet_relative: float
    hole_radius: float
    hole_relative: float
    num_holes: int
    top_edge_count: int
    chamfer_edge_count: int
    fillet_edge_count: int
    chamfer_success: bool
    fillet_success: bool
    hole_success: bool


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def set_seed(seed: int):
    random.seed(seed)


def save_lines(lines: List[str], path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def weighted_counts(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    keys = list(weights.keys())
    raw = {k: total * weights[k] for k in keys}
    counts = {k: int(math.floor(v)) for k, v in raw.items()}
    remain = total - sum(counts.values())
    frac_order = sorted(keys, key=lambda k: raw[k] - counts[k], reverse=True)
    for i in range(remain):
        counts[frac_order[i % len(frac_order)]] += 1
    return counts


def make_task_plan(total_parts: int) -> List[Tuple[str, float, Tuple[float, float]]]:
    family_counts = weighted_counts(total_parts, FAMILY_WEIGHTS)
    tasks = []
    for family, count in family_counts.items():
        for i in range(count):
            size_anchor = FEATURE_LEVELS[i % len(FEATURE_LEVELS)]
            ratio_bin = RELATIVE_RATIO_BINS[(i // len(FEATURE_LEVELS)) % len(RELATIVE_RATIO_BINS)]
            tasks.append((family, size_anchor, ratio_bin))
    random.shuffle(tasks)
    return tasks[:total_parts]


def get_shape_bbox(shape):
    bbox = Bnd_Box()
    bbox.SetGap(0.0)
    add_to_bbox(shape, bbox)
    return bbox.Get()


def get_face_area(face):
    props = GProp_GProps()
    compute_surface_properties(face, props)
    return props.Mass()


def add_to_bbox(shape, bbox):
    if brepbndlib is not None:
        brepbndlib.Add(shape, bbox)
        return

    from OCC.Core.BRepBndLib import brepbndlib_Add

    brepbndlib_Add(shape, bbox)


def compute_surface_properties(face, props):
    if brepgprop is not None:
        brepgprop.SurfaceProperties(face, props)
        return

    brepgprop_SurfaceProperties(face, props)


def get_curve_midpoint(edge):
    adaptor = BRepAdaptor_Curve(edge)
    first = adaptor.FirstParameter()
    last = adaptor.LastParameter()
    return adaptor.Value(0.5 * (first + last))


def get_curve_length(edge):
    adaptor = BRepAdaptor_Curve(edge)
    p1 = adaptor.Value(adaptor.FirstParameter())
    p2 = adaptor.Value(adaptor.LastParameter())
    return p1.Distance(p2)


def is_line_edge(edge):
    adaptor = BRepAdaptor_Curve(edge)
    return adaptor.GetType() == GeomAbs_Line


def find_top_plane_face(shape):
    topo = TopologyExplorer(shape, ignore_orientation=True)
    best_face = None
    best_score = None
    for face in topo.faces():
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() != GeomAbs_Plane:
            continue
        fb = Bnd_Box()
        fb.SetGap(0.0)
        add_to_bbox(face, fb)
        fxmin, fymin, fzmin, fxmax, fymax, fzmax = fb.Get()
        fz_center = 0.5 * (fzmin + fzmax)
        area = get_face_area(face)
        score = (fz_center, area)
        if best_face is None or score > best_score:
            best_face = face
            best_score = score
    return best_face


def find_top_outer_edges(shape, min_length_threshold: float):
    _, _, _, _, _, zmax = get_shape_bbox(shape)
    topo = TopologyExplorer(shape, ignore_orientation=True)
    edges = []
    for edge in topo.edges():
        if not is_line_edge(edge):
            continue
        mid = get_curve_midpoint(edge)
        if abs(mid.Z() - zmax) > 1e-5:
            continue
        length = get_curve_length(edge)
        if length < min_length_threshold:
            continue
        edges.append(edge)
    edges.sort(key=lambda e: get_curve_length(e), reverse=True)
    return list(edges)


def write_step(shape, path: str):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 写出失败: {path}")


def make_base_box_from_relative_rule(size_anchor: float, ratio_range: Tuple[float, float]):
    rmin, rmax = ratio_range
    rel = random.uniform(rmin, rmax)
    min_dim = size_anchor / rel

    dims = [
        min_dim * random.uniform(1.00, 1.70),
        min_dim * random.uniform(1.10, 2.40),
        min_dim * random.uniform(0.90, 1.90),
    ]
    random.shuffle(dims)
    dx, dy, dz = dims

    max_dim_cap = 220.0
    scale = min(1.0, max_dim_cap / max(dx, dy, dz))
    dx *= scale
    dy *= scale
    dz *= scale

    dx = max(dx, 18.0)
    dy = max(dy, 18.0)
    dz = max(dz, 12.0)

    return dx, dy, dz, min(dx, dy, dz)


def choose_feature_size(size_anchor: float, min_box_dim: float):
    size = size_anchor * random.uniform(0.92, 1.08)
    upper = min_box_dim * 0.16
    lower = min_box_dim * 0.02
    return max(lower, min(size, upper))


def choose_small_hole_radius(min_box_dim: float):
    r = min_box_dim * random.uniform(0.018, 0.040)
    r = max(0.6, min(r, 4.0))
    return r


def add_small_through_holes(shape, dx: float, dy: float, dz: float, hole_radius: float, num_holes: int = 1):
    current = shape
    margin = max(3.2 * hole_radius, 0.18 * min(dx, dy))
    if margin >= dx * 0.4 or margin >= dy * 0.4:
        margin = min(dx, dy) * 0.22

    centers = []
    tries = 0
    while len(centers) < num_holes and tries < 100:
        tries += 1
        cx = random.uniform(margin, dx - margin)
        cy = random.uniform(margin, dy - margin)
        ok = True
        for px, py in centers:
            if math.hypot(cx - px, cy - py) < 4.8 * hole_radius:
                ok = False
                break
        if ok:
            centers.append((cx, cy))

    for cx, cy in centers:
        cyl = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(cx, cy, -1.0), gp_Dir(0, 0, 1)),
            hole_radius,
            dz + 2.0
        ).Shape()
        cut = BRepAlgoAPI_Cut(current, cyl)
        cut.Build()
        current = cut.Shape()

    return current, len(centers)


def apply_chamfers(shape, chamfer_size: float, target_count: int):
    if target_count <= 0 or chamfer_size <= 0:
        return shape, 0

    xmin, ymin, zmin, xmax, ymax, zmax = get_shape_bbox(shape)
    min_len = min(xmax - xmin, ymax - ymin) * 0.22
    edges = find_top_outer_edges(shape, min_length_threshold=min_len)
    if not edges:
        return shape, 0

    # 长边优先，避免选到太短的残余边
    selected = edges[: min(target_count, len(edges), 4)]

    for scale in [1.00, 0.85, 0.70, 0.55, 0.40]:
        try:
            builder = BRepFilletAPI_MakeChamfer(shape)
            real_count = 0
            for edge in selected:
                try:
                    builder.Add(chamfer_size * scale, edge)
                    real_count += 1
                except Exception:
                    pass

            if real_count == 0:
                continue

            builder.Build()
            if builder.IsDone():
                return builder.Shape(), real_count
        except Exception:
            pass

    return shape, 0


def apply_fillets(shape, fillet_size: float, target_count: int):
    if target_count <= 0 or fillet_size <= 0:
        return shape, 0

    xmin, ymin, zmin, xmax, ymax, zmax = get_shape_bbox(shape)
    min_len = min(xmax - xmin, ymax - ymin) * 0.22
    edges = find_top_outer_edges(shape, min_length_threshold=min_len)
    if not edges:
        return shape, 0

    selected = edges[: min(target_count, len(edges), 4)]

    for scale in [1.00, 0.85, 0.70, 0.55, 0.40]:
        try:
            builder = BRepFilletAPI_MakeFillet(shape)
            real_count = 0
            for edge in selected:
                try:
                    builder.Add(fillet_size * scale, edge)
                    real_count += 1
                except Exception:
                    pass

            if real_count == 0:
                continue

            builder.Build()
            if builder.IsDone():
                return builder.Shape(), real_count
        except Exception:
            pass

    return shape, 0


def family_requirements_ok(family: str, chamfer_edge_count: int, fillet_edge_count: int, num_holes: int):
    req = MIN_REQUIRED[family]
    if chamfer_edge_count < req["chamfer_edges"]:
        return False
    if fillet_edge_count < req["fillet_edges"]:
        return False
    if num_holes < req["holes"]:
        return False
    return True


def try_generate_part_once(part_name: str, family: str, size_anchor: float, ratio_range: Tuple[float, float]):
    dx, dy, dz, min_box_dim = make_base_box_from_relative_rule(size_anchor, ratio_range)
    shape = BRepPrimAPI_MakeBox(dx, dy, dz).Shape()

    size_anchor_relative = size_anchor / min_box_dim

    chamfer_size = 0.0
    fillet_size = 0.0
    hole_radius = 0.0
    num_holes = 0

    chamfer_relative = 0.0
    fillet_relative = 0.0
    hole_relative = 0.0

    # 先 chamfer
    chamfer_edge_count = 0
    if family in {"chamfer_only", "hole_chamfer", "fillet_chamfer", "all_three"}:
        chamfer_size = choose_feature_size(size_anchor, min_box_dim)
        chamfer_relative = chamfer_size / min_box_dim
        target_chamfer_edges = random.choice([2, 2, 3, 4, 4])
        shape, chamfer_edge_count = apply_chamfers(shape, chamfer_size, target_chamfer_edges)

    # 再 fillet
    fillet_edge_count = 0
    if family in {"fillet_only", "hole_fillet", "fillet_chamfer", "all_three"}:
        fillet_size = choose_feature_size(size_anchor, min_box_dim)
        fillet_relative = fillet_size / min_box_dim
        target_fillet_edges = random.choice([2, 2, 3, 4]) if chamfer_edge_count == 0 else random.choice([1, 2, 2])
        shape, fillet_edge_count = apply_fillets(shape, fillet_size, target_fillet_edges)

    # 最后打小孔
    hole_success_count = 0
    if family in {"hole_only", "hole_chamfer", "hole_fillet", "all_three"}:
        hole_radius = choose_small_hole_radius(min_box_dim)
        hole_relative = hole_radius / min_box_dim
        desired_holes = random.choice([1, 1, 2])
        shape, hole_success_count = add_small_through_holes(shape, dx, dy, dz, hole_radius, num_holes=desired_holes)
        num_holes = hole_success_count

    xmin, ymin, zmin, xmax, ymax, zmax = get_shape_bbox(shape)
    top_edges_now = find_top_outer_edges(shape, min_length_threshold=min(xmax - xmin, ymax - ymin) * 0.22)
    top_edge_count = len(top_edges_now)

    if not family_requirements_ok(family, chamfer_edge_count, fillet_edge_count, num_holes):
        return None

    step_path = os.path.join(OUTPUT_STEP_DIR, f"{part_name}.step")
    write_step(shape, step_path)

    return PartRecord(
        part_name=part_name,
        family=family,
        step_path=step_path,
        box_dx=round(dx, 6),
        box_dy=round(dy, 6),
        box_dz=round(dz, 6),
        min_box_dim=round(min_box_dim, 6),
        size_anchor=round(size_anchor, 6),
        size_anchor_relative=round(size_anchor_relative, 6),
        chamfer_size=round(chamfer_size, 6),
        chamfer_relative=round(chamfer_relative, 6),
        fillet_size=round(fillet_size, 6),
        fillet_relative=round(fillet_relative, 6),
        hole_radius=round(hole_radius, 6),
        hole_relative=round(hole_relative, 6),
        num_holes=num_holes,
        top_edge_count=top_edge_count,
        chamfer_edge_count=chamfer_edge_count,
        fillet_edge_count=fillet_edge_count,
        chamfer_success=(chamfer_edge_count > 0),
        fillet_success=(fillet_edge_count > 0),
        hole_success=(num_holes > 0),
    )


def generate_one_part(part_name: str, family: str, size_anchor: float, ratio_range: Tuple[float, float]):
    for _ in range(MAX_RETRY_PER_PART):
        rec = try_generate_part_once(part_name, family, size_anchor, ratio_range)
        if rec is not None:
            return rec
    raise RuntimeError(f"{part_name} 在 family={family} 下连续重试仍未满足特征要求")


def generate_dataset(total_parts: int = TOTAL_PARTS):
    ensure_dir(OUTPUT_STEP_DIR)
    set_seed(RANDOM_SEED)

    tasks = make_task_plan(total_parts)
    records: List[PartRecord] = []
    failures: List[Dict] = []

    for i, (family, size_anchor, ratio_range) in enumerate(tasks, start=1):
        part_name = f"bpart_{i:04d}"
        try:
            rec = generate_one_part(part_name, family, size_anchor, ratio_range)
            records.append(rec)
        except Exception as e:
            failures.append({
                "part_name": part_name,
                "family": family,
                "size_anchor": size_anchor,
                "ratio_range": ratio_range,
                "error": str(e),
            })

        if i % 25 == 0 or i == total_parts:
            print(f"进度: {i}/{total_parts}")

    if len(records) < total_parts:
        raise RuntimeError(
            f"只成功生成了 {len(records)} 个零件，未达到目标 {total_parts} 个。"
            f"\n失败数: {len(failures)}"
        )

    split_info = {}
    if GENERATE_SIMPLE_SPLIT:
        ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
        if abs(ratio_sum - 1.0) > 1e-8:
            raise ValueError(
                f"TRAIN_RATIO + VAL_RATIO + TEST_RATIO 必须等于 1.0，当前为 {ratio_sum}"
            )

        names = [r.part_name for r in records]
        random.shuffle(names)
        n_total = len(names)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)

        if n_total >= 3:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            if n_train + n_val >= n_total:
                n_val = max(1, n_total - n_train - 1)
            if n_train + n_val >= n_total:
                n_train = max(1, n_total - n_val - 1)

        train_names = sorted(names[:n_train])
        val_names = sorted(names[n_train:n_train + n_val])
        test_names = sorted(names[n_train + n_val:])

        split_dir = os.path.normpath(os.path.join(OUTPUT_STEP_DIR, "..", "splits"))
        ensure_dir(split_dir)

        train_txt = os.path.join(split_dir, "train_box.txt")
        val_txt = os.path.join(split_dir, "val_box.txt")
        test_txt = os.path.join(split_dir, "test_box.txt")
        save_lines(train_names, train_txt)
        save_lines(val_names, val_txt)
        save_lines(test_names, test_txt)

        split_info = {
            "train_count": len(train_names),
            "val_count": len(val_names),
            "test_count": len(test_names),
            "train_txt": train_txt,
            "val_txt": val_txt,
            "test_txt": test_txt,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,
        }

    family_counter = {}
    chamfer_parts = 0
    fillet_parts = 0
    hole_parts = 0
    for r in records:
        family_counter[r.family] = family_counter.get(r.family, 0) + 1
        if r.chamfer_success:
            chamfer_parts += 1
        if r.fillet_success:
            fillet_parts += 1
        if r.hole_success:
            hole_parts += 1

    summary = {
        "total_parts": len(records),
        "output_step_dir": OUTPUT_STEP_DIR,
        "feature_levels": FEATURE_LEVELS,
        "relative_ratio_bins": RELATIVE_RATIO_BINS,
        "family_weights": FAMILY_WEIGHTS,
        "family_counter": family_counter,
        "parts_with_chamfer": chamfer_parts,
        "parts_with_fillet": fillet_parts,
        "parts_with_hole": hole_parts,
        "records": [asdict(r) for r in records],
        "num_failures": len(failures),
        "failures_preview": failures[:50],
        "split_info": split_info,
    }
    save_json(summary, OUTPUT_MANIFEST_PATH)

    print("生成完成")
    print(f"STEP 输出目录: {OUTPUT_STEP_DIR}")
    print(f"Manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"含 chamfer 的零件数: {chamfer_parts}")
    print(f"含 fillet 的零件数 : {fillet_parts}")
    print(f"含 hole 的零件数   : {hole_parts}")
    if split_info:
        print(f"train.txt: {split_info['train_txt']}")
        print(f"val.txt  : {split_info['val_txt']}")
        print(f"test.txt : {split_info['test_txt']}")


if __name__ == "__main__":
    generate_dataset(TOTAL_PARTS)
