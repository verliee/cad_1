import json
import math
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

from OCC.Core.gp import gp_Pnt, gp_Ax2, gp_Dir
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.GeomAbs import GeomAbs_Circle
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Extend.TopologyUtils import TopologyExplorer


# ============================================================
# 1. 配置
# ============================================================
OUTPUT_STEP_DIR = "data/step"
OUTPUT_MANIFEST_PATH = os.path.join(
    OUTPUT_STEP_DIR, "dataset_manifest_cylinder.json"
)
OUTPUT_SPLIT_DIR = "data/splits"

TOTAL_PARTS = 3000
RANDOM_SEED = 42

# 倒角 / 圆角尺寸锚点
SIZE_LEVELS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]

# 尺寸锚点相对于圆柱直径的大概比例范围
RELATIVE_RATIO_BINS = [
    (0.025, 0.045),
    (0.045, 0.070),
    (0.070, 0.100),
    (0.100, 0.140),
]

TRAIN_RATIO = 0.80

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

MAX_RETRY_PER_PART = 12


# ============================================================
# 2. 数据结构
# ============================================================
@dataclass
class PartRecord:
    part_name: str
    family: str
    step_path: str

    # 主体尺寸
    length_x: float
    outer_radius: float
    cross_min_dim: float

    # 孔
    hole_radius: float
    hole_center_y: float
    hole_center_z: float
    hole_relative: float
    hole_success: bool

    # 倒角
    chamfer_size: float
    chamfer_relative: float
    chamfer_edge_count: int
    chamfer_success: bool

    # 圆角
    fillet_size: float
    fillet_relative: float
    fillet_edge_count: int
    fillet_success: bool

    # 尺寸锚点
    chamfer_anchor: float
    fillet_anchor: float

    # 候选边统计
    left_candidate_edges: int
    right_candidate_edges: int


# ============================================================
# 3. 基础工具函数
# ============================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def set_seed(seed: int):
    random.seed(seed)


def weighted_cycle_values(n: int, values: List[float]) -> List[float]:
    out = []
    i = 0
    while len(out) < n:
        out.append(values[i % len(values)])
        i += 1
    random.shuffle(out)
    return out


def weighted_counts(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    keys = list(weights.keys())
    raw = {k: total * weights[k] for k in keys}
    counts = {k: int(math.floor(v)) for k, v in raw.items()}
    remain = total - sum(counts.values())
    frac_order = sorted(keys, key=lambda k: raw[k] - counts[k], reverse=True)
    for i in range(remain):
        counts[frac_order[i % len(frac_order)]] += 1
    return counts


def make_task_plan(total_parts: int) -> List[Tuple[str, float, float]]:
    family_counts = weighted_counts(total_parts, FAMILY_WEIGHTS)
    tasks = []
    for family, count in family_counts.items():
        for i in range(count):
            chamfer_anchor = SIZE_LEVELS[i % len(SIZE_LEVELS)]
            fillet_anchor = SIZE_LEVELS[(i // len(SIZE_LEVELS)) % len(SIZE_LEVELS)]
            tasks.append((family, chamfer_anchor, fillet_anchor))
    random.shuffle(tasks)
    return tasks[:total_parts]


def choose_ratio_bin():
    return random.choice(RELATIVE_RATIO_BINS)


def get_bbox(shape):
    box = Bnd_Box()
    box.SetGap(0.0)
    brepbndlib.Add(shape, box)
    return box.Get()


def write_step(shape, path: str):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP 写出失败: {path}")


def edge_midpoint(edge):
    adaptor = BRepAdaptor_Curve(edge)
    first = adaptor.FirstParameter()
    last = adaptor.LastParameter()
    return adaptor.Value(0.5 * (first + last))


def edge_length(edge):
    adaptor = BRepAdaptor_Curve(edge)
    if adaptor.GetType() == GeomAbs_Circle:
        return 2.0 * math.pi * adaptor.Circle().Radius()
    p1 = adaptor.Value(adaptor.FirstParameter())
    p2 = adaptor.Value(adaptor.LastParameter())
    return p1.Distance(p2)


def is_circle_edge(edge):
    adaptor = BRepAdaptor_Curve(edge)
    return adaptor.GetType() == GeomAbs_Circle


# ============================================================
# 4. 几何生成
# ============================================================
def make_cylinder_along_x(length_x: float, outer_radius: float):
    """
    沿 X 方向生成实心圆柱。
    左端面位于 x=0，右端面位于 x=length_x。
    """
    cyl = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1, 0, 0)),
        outer_radius,
        length_x
    ).Shape()
    return cyl


def add_small_hole_along_x(shape, length_x: float, outer_radius: float, hole_radius: float):
    """
    加一个沿 X 方向的同轴小通孔。
    孔轴线与圆柱轴线重合，也就是圆心在 (y=0, z=0)。
    """
    if hole_radius >= outer_radius:
        raise RuntimeError("孔半径不能大于或等于圆柱外半径")

    tool = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(-1.0, 0.0, 0.0), gp_Dir(1, 0, 0)),
        hole_radius,
        length_x + 2.0
    ).Shape()

    cut = BRepAlgoAPI_Cut(shape, tool)
    cut.Build()
    return cut.Shape(), 0.0, 0.0


def classify_end_rim_edges(shape, min_length_threshold: float):
    """
    找圆柱两端端面轮廓边：
    - 左端：x 最小端面上的圆边
    - 右端：x 最大端面上的圆边
    """
    topo = TopologyExplorer(shape, ignore_orientation=True)
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    tol = 1e-5

    left_edges = []
    right_edges = []

    for edge in topo.edges():
        if not is_circle_edge(edge):
            continue

        length = edge_length(edge)
        if length < min_length_threshold:
            continue

        mid = edge_midpoint(edge)

        if abs(mid.X() - xmin) <= tol:
            left_edges.append(edge)
        elif abs(mid.X() - xmax) <= tol:
            right_edges.append(edge)

    left_edges.sort(key=edge_length, reverse=True)
    right_edges.sort(key=edge_length, reverse=True)
    return left_edges, right_edges


def apply_left_chamfer(shape, chamfer_size: float):
    """
    对左端端面轮廓边加倒角。
    """
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    diameter_est = min(ymax - ymin, zmax - zmin)
    min_len = diameter_est * 0.8

    left_edges, right_edges = classify_end_rim_edges(shape, min_len)
    if not left_edges:
        return shape, 0, len(left_edges), len(right_edges)

    selected = left_edges[:1]

    for scale in [1.0, 0.85, 0.70, 0.55]:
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
                return mk.Shape(), real_count, len(left_edges), len(right_edges)
        except Exception:
            pass

    return shape, 0, len(left_edges), len(right_edges)


def apply_right_fillet(shape, fillet_size: float):
    """
    对右端端面轮廓边加圆角。
    """
    xmin, ymin, zmin, xmax, ymax, zmax = get_bbox(shape)
    diameter_est = min(ymax - ymin, zmax - zmin)
    min_len = diameter_est * 0.8

    left_edges, right_edges = classify_end_rim_edges(shape, min_len)
    if not right_edges:
        return shape, 0, len(left_edges), len(right_edges)

    selected = right_edges[:1]

    for scale in [1.0, 0.85, 0.70, 0.55]:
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
                return mk.Shape(), real_count, len(left_edges), len(right_edges)
        except Exception:
            pass

    return shape, 0, len(left_edges), len(right_edges)


# ============================================================
# 5. 尺寸策略
# ============================================================
def choose_main_dimensions(chamfer_anchor: float, fillet_anchor: float):
    """
    按相对尺寸反推主体尺寸。
    对圆柱来说，横向最小尺寸就是直径 2R。
    """
    feature_anchor = max(chamfer_anchor, fillet_anchor)
    rmin, rmax = choose_ratio_bin()
    rel = random.uniform(rmin, rmax)

    outer_radius = feature_anchor / rel
    outer_radius = max(6.0, min(outer_radius, 70.0))

    length_x = outer_radius * random.uniform(4.0, 9.0)
    length_x = max(40.0, min(length_x, 300.0))

    cross_min_dim = 2.0 * outer_radius
    return length_x, outer_radius, cross_min_dim


def clamp_feature_size(anchor: float, cross_min_dim: float):
    """
    将锚点尺寸限制在合理范围内。
    """
    size = anchor * random.uniform(0.92, 1.08)
    lower = cross_min_dim * 0.02
    upper = cross_min_dim * 0.18
    return max(lower, min(size, upper))


def choose_hole_radius(cross_min_dim: float):
    r = cross_min_dim * random.uniform(0.02, 0.045)
    r = max(0.5, min(r, 4.0))
    return r


# ============================================================
# 6. 单零件生成
# ============================================================
def family_requirements_ok(family: str, chamfer_edge_count: int, fillet_edge_count: int, hole_success: bool):
    req = MIN_REQUIRED[family]
    if chamfer_edge_count < req["chamfer_edges"]:
        return False
    if fillet_edge_count < req["fillet_edges"]:
        return False
    if int(hole_success) < req["holes"]:
        return False
    return True


def try_generate_one(part_name: str, family: str, chamfer_anchor: float, fillet_anchor: float):
    length_x, outer_radius, cross_min_dim = choose_main_dimensions(
        chamfer_anchor, fillet_anchor
    )

    chamfer_size = clamp_feature_size(chamfer_anchor, cross_min_dim)
    fillet_size = clamp_feature_size(fillet_anchor, cross_min_dim)
    hole_radius = choose_hole_radius(cross_min_dim)

    shape = make_cylinder_along_x(length_x, outer_radius)

    # 先左端倒角
    chamfer_edge_count = 0
    left_n = 0
    right_n = 0
    if family in {"chamfer_only", "hole_chamfer", "fillet_chamfer", "all_three"}:
        shape, chamfer_edge_count, left_n, right_n = apply_left_chamfer(
            shape, chamfer_size
        )

    # 再右端圆角
    fillet_edge_count = 0
    right_n2 = 0
    if family in {"fillet_only", "hole_fillet", "fillet_chamfer", "all_three"}:
        shape, fillet_edge_count, left_n2, right_n2 = apply_right_fillet(
            shape, fillet_size
        )

    # 最后打一个沿 X 的偏心小通孔
    hole_success = False
    hole_center_y = 0.0
    hole_center_z = 0.0
    if family in {"hole_only", "hole_chamfer", "hole_fillet", "all_three"}:
        try:
            shape, hole_center_y, hole_center_z = add_small_hole_along_x(
                shape, length_x, outer_radius, hole_radius
            )
            hole_success = True
        except Exception:
            hole_success = False

    if not family_requirements_ok(family, chamfer_edge_count, fillet_edge_count, hole_success):
        return None

    step_path = os.path.join(OUTPUT_STEP_DIR, f"{part_name}.step")
    write_step(shape, step_path)

    return PartRecord(
        part_name=part_name,
        family=family,
        step_path=step_path,
        length_x=round(length_x, 6),
        outer_radius=round(outer_radius, 6),
        cross_min_dim=round(cross_min_dim, 6),
        hole_radius=round(hole_radius, 6),
        hole_center_y=round(hole_center_y, 6),
        hole_center_z=round(hole_center_z, 6),
        hole_relative=round(hole_radius / cross_min_dim, 6),
        hole_success=hole_success,
        chamfer_size=round(chamfer_size, 6),
        chamfer_relative=round(chamfer_size / cross_min_dim, 6),
        chamfer_edge_count=chamfer_edge_count,
        chamfer_success=(chamfer_edge_count > 0),
        fillet_size=round(fillet_size, 6),
        fillet_relative=round(fillet_size / cross_min_dim, 6),
        fillet_edge_count=fillet_edge_count,
        fillet_success=(fillet_edge_count > 0),
        chamfer_anchor=chamfer_anchor,
        fillet_anchor=fillet_anchor,
        left_candidate_edges=left_n,
        right_candidate_edges=right_n2,
    )


def generate_one_part(part_name: str, family: str, chamfer_anchor: float, fillet_anchor: float):
    for _ in range(MAX_RETRY_PER_PART):
        rec = try_generate_one(part_name, family, chamfer_anchor, fillet_anchor)
        if rec is not None:
            return rec
    raise RuntimeError(
        f"{part_name} 在 family={family} 下连续重试 {MAX_RETRY_PER_PART} 次仍未满足特征要求"
    )


# ============================================================
# 7. 数据集生成
# ============================================================
def generate_dataset(total_parts: int = TOTAL_PARTS):
    ensure_dir(OUTPUT_STEP_DIR)
    ensure_dir(OUTPUT_SPLIT_DIR)
    set_seed(RANDOM_SEED)

    tasks = make_task_plan(total_parts)

    records: List[PartRecord] = []
    failures: List[Dict] = []

    for i, (family, c_anchor, f_anchor) in enumerate(tasks, start=1):
        part_name = f"cpart_{i:04d}"

        try:
            rec = generate_one_part(part_name, family, c_anchor, f_anchor)
            records.append(rec)
        except Exception as e:
            failures.append(
                {
                    "part_name": part_name,
                    "family": family,
                    "chamfer_anchor": c_anchor,
                    "fillet_anchor": f_anchor,
                    "error": str(e),
                }
            )

        if i % 25 == 0 or i == total_parts:
            print(f"进度: {i}/{total_parts}")

    if len(records) < total_parts:
        if failures:
            print("失败示例:")
            for item in failures[:5]:
                print(item)
        raise RuntimeError(
            f"只成功生成了 {len(records)} 个零件，未达到目标 {total_parts} 个。\n"
            f"失败数: {len(failures)}"
        )

    # 写 split
    names = [r.part_name for r in records]
    random.shuffle(names)
    n_train = int(len(names) * TRAIN_RATIO)
    train_names = sorted(names[:n_train])
    val_names = sorted(names[n_train:])

    with open(os.path.join(OUTPUT_SPLIT_DIR, "train_cylinder.txt"), "w", encoding="utf-8") as f:
        for x in train_names:
            f.write(x + "\n")

    with open(os.path.join(OUTPUT_SPLIT_DIR, "val_cylinder.txt"), "w", encoding="utf-8") as f:
        for x in val_names:
            f.write(x + "\n")

    summary = {
        "total_parts": len(records),
        "output_step_dir": OUTPUT_STEP_DIR,
        "output_split_dir": OUTPUT_SPLIT_DIR,
        "family_weights": FAMILY_WEIGHTS,
        "min_required": MIN_REQUIRED,
        "size_levels": SIZE_LEVELS,
        "records": [asdict(r) for r in records],
        "num_failures": len(failures),
        "failures_preview": failures[:50],
        "train_count": len(train_names),
        "val_count": len(val_names),
    }

    save_json(summary, OUTPUT_MANIFEST_PATH)

    print("生成完成")
    print(f"STEP 输出目录: {OUTPUT_STEP_DIR}")
    print(f"Manifest: {OUTPUT_MANIFEST_PATH}")
    print(f"train.txt: {os.path.join(OUTPUT_SPLIT_DIR, 'train_cylinder.txt')}")
    print(f"val.txt  : {os.path.join(OUTPUT_SPLIT_DIR, 'val_cylinder.txt')}")


if __name__ == "__main__":
    generate_dataset(TOTAL_PARTS)
