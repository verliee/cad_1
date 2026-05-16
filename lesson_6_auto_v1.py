
import json
import math
import os
import sys
from collections import Counter, deque
from glob import glob
from statistics import median

# =========================================================
# 1) 路径配置
# =========================================================
GRAPH_DIR = "data/graphs_v1"
ANNOTATION_DIR = "data/annotations_v1"

# 默认不覆盖已有 annotation，避免误伤你已经手工改过的数据
OVERWRITE = True

# 输出后缀：
# part_001_graph.json  ->  part_001_annotation.json
OUTPUT_SUFFIX = "_annotation.json"

MACHINING_LABEL_VOCAB = {
    "background": 0,
    "chamfer": 1,
    "through_hole": 2,
    "triangular_through_channel": 3,
    "rectangular_through_channel": 4,
    "hexagonal_through_channel": 5,
    "triangular_through_slot": 6,
    "rectangular_through_slot": 7,
    "circular_through_slot": 8,
    "rectangular_through_hole_step": 9,
    "double_sided_through_slot": 10,
    "inclined_through_slot": 11,
    "o_ring_groove": 12,
    "blind_hole": 13,
    "triangular_pocket": 14,
    "rectangular_pocket": 15,
    "hexagonal_pocket": 16,
    "round_end_pocket": 17,
    "rectangular_blind_slot": 18,
    "vertical_round_end_blind_slot": 19,
    "horizontal_round_end_blind_slot": 20,
    "triangular_blind_step": 21,
    "circular_blind_step": 22,
    "rectangular_blind_step": 23,
    "fillet": 24,
}

LABEL_CN_NAME = {
    "background": "背景",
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


# =========================================================
# 2) 通用工具函数
# =========================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存: {path}")


def safe_float(x, default=0.0):
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def safe_list3(v):
    if not isinstance(v, list) or len(v) != 3:
        return [0.0, 0.0, 0.0]
    return [safe_float(v[0]), safe_float(v[1]), safe_float(v[2])]


def vector_norm(v):
    return math.sqrt(sum(float(x) * float(x) for x in v))


def angle_deg(v1, v2):
    """
    计算两个法向之间的夹角（0~180 度）。
    """
    a = safe_list3(v1)
    b = safe_list3(v2)

    na = vector_norm(a)
    nb = vector_norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None

    dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def normalize_face_adjacency(face_adjacency_raw):
    """
    JSON 读回来以后，dict 的 key 会变成字符串。
    这里统一转成 int，方便后面计算。
    """
    result = {}
    for k, v in face_adjacency_raw.items():
        result[int(k)] = [int(x) for x in v]
    return result


def curve_hist_order(graph):
    """
    注意：
    你现在 lesson_5.py 里构造 edge_attr 的时候，
    curve histogram 是按 sorted(curve_type_vocab.keys()) 排的，
    不是按 value/id 排的。

    所以后面解码 edge_attr 时，也必须用相同顺序。
    """
    curve_type_vocab = graph["meta"].get("curve_type_vocab", {})
    return sorted(curve_type_vocab.keys())


def graph_edge_base_dim():
    """
    当前 lesson_5.py 的 edge_attr 结构是：
    [
        shared_edge_count,
        log(shared_edge_total_length),
        same_surface_type,
        log(shared_edge_total_length / bbox_diag),
        normal_angle / 180,
        line_ratio,
        log(mean_circle_radius),
    ] + curve_hist
    所以前 7 维是固定基础维度。
    """
    return 7


def edge_attr_value(edge_attr, index, default=0.0):
    if not isinstance(edge_attr, list) or index >= len(edge_attr):
        return float(default)
    return safe_float(edge_attr[index], default)


# =========================================================
# 3) 从 graph 里恢复“面-面无向邻接对”的辅助信息
# =========================================================
def build_pair_feature_map(graph):
    """
    你现在 graph["edges"] 是双向存的：
    f1->f2 和 f2->f1 都有一条。
    这里把它们恢复成无向 pair，方便做规则判断。
    """
    pair_map = {}
    hist_names = curve_hist_order(graph)
    base_dim = graph_edge_base_dim()

    for edge in graph["edges"]:
        src = int(edge["src"])
        dst = int(edge["dst"])
        key = (min(src, dst), max(src, dst))

        if key in pair_map:
            continue

        edge_attr = edge.get("edge_attr", [])
        curve_hist = edge_attr[base_dim:] if len(edge_attr) >= base_dim else []
        curve_hist_map = {}

        for i, name in enumerate(hist_names):
            curve_hist_map[name] = safe_float(curve_hist[i], 0.0) if i < len(curve_hist) else 0.0

        decoded_shared_edge_count = edge_attr_value(edge_attr, 0, edge.get("shared_edge_count", 0))
        decoded_length_log = edge_attr_value(edge_attr, 1, 0.0)
        decoded_length_rel = math.expm1(edge_attr_value(edge_attr, 3, 0.0))
        decoded_normal_angle_deg = edge_attr_value(
            edge_attr,
            4,
            safe_float(edge.get("normal_angle_deg", 0.0)) / 180.0,
        ) * 180.0
        decoded_line_ratio = edge_attr_value(edge_attr, 5, edge.get("line_ratio", 0.0))
        decoded_mean_circle_radius = math.expm1(edge_attr_value(edge_attr, 6, 0.0))

        pair_map[key] = {
            "shared_edge_ids": edge.get("shared_edge_ids", []),
            "shared_edge_count": int(edge.get("shared_edge_count", 0)),
            "shared_edge_total_length": safe_float(edge.get("shared_edge_total_length", 0.0)),
            "same_surface_type": bool(edge.get("same_surface_type", 0.0) > 0.5),
            "edge_attr_shared_edge_count": decoded_shared_edge_count,
            "edge_attr_length_log": decoded_length_log,
            "edge_attr_length_rel": decoded_length_rel,
            "edge_attr_normal_angle_deg": decoded_normal_angle_deg,
            "edge_attr_line_ratio": decoded_line_ratio,
            "edge_attr_mean_circle_radius": decoded_mean_circle_radius,
            "signed_dihedral_angle_deg": safe_float(edge.get("signed_dihedral_angle_deg", 0.0)),
            "abs_dihedral_angle_deg": safe_float(edge.get("abs_dihedral_angle_deg", edge.get("normal_angle_deg", 0.0))),
            "convexity": edge.get("convexity", "unknown"),
            "convex_edge_count": int(edge.get("convex_edge_count", 0)),
            "concave_edge_count": int(edge.get("concave_edge_count", 0)),
            "smooth_edge_count": int(edge.get("smooth_edge_count", 0)),
            "unknown_edge_count": int(edge.get("unknown_edge_count", 0)),
            "shared_edge_raw": edge.get("shared_edge_raw", []),
            "curve_hist_map": curve_hist_map,
        }

    return pair_map


# =========================================================
# 4) 统计每个 face 的上下文特征
# =========================================================
def build_face_context(graph):
    nodes = {int(node["face_id"]): node for node in graph["nodes"]}
    face_adjacency = normalize_face_adjacency(graph["face_adjacency"])
    pair_map = build_pair_feature_map(graph)

    all_areas = [safe_float(node.get("area", 0.0)) for node in graph["nodes"]]
    total_area = sum(all_areas)
    mean_area = total_area / max(1, len(all_areas))
    median_area = median(all_areas) if all_areas else 0.0

    context = {}

    for face_id, node in nodes.items():
        area = safe_float(node.get("area", 0.0))
        boundary_length = safe_float(node.get("boundary_length", 0.0))
        normal = node.get("sample_normal", None)
        neighbors = face_adjacency.get(face_id, [])

        neighbor_nodes = [nodes[nid] for nid in neighbors if nid in nodes]
        neighbor_areas = [safe_float(n.get("area", 0.0)) for n in neighbor_nodes]

        neighbor_surface_counter = Counter(n.get("surface_type", "Unknown") for n in neighbor_nodes)
        plane_neighbor_count = neighbor_surface_counter.get("Plane", 0)
        cylinder_neighbor_count = neighbor_surface_counter.get("Cylinder", 0)
        cone_neighbor_count = neighbor_surface_counter.get("Cone", 0)
        torus_neighbor_count = neighbor_surface_counter.get("Torus", 0)

        large_neighbor_count = 0
        much_larger_neighbor_count = 0
        for na in neighbor_areas:
            if na > area * 1.5:
                large_neighbor_count += 1
            if na > area * 3.0:
                much_larger_neighbor_count += 1

        neighbor_angles = []
        line_link_count = 0.0
        circle_link_count = 0.0
        other_curve_link_count = 0.0
        capped_cylinder_end_neighbor_count = 0
        edge_normal_angles = []
        shared_edge_length_rels = []
        circle_radius_values = []
        line_dominant_link_count = 0
        circle_dominant_link_count = 0
        orthogonal_edge_link_count = 0
        diagonal_edge_link_count = 0
        tangent_edge_link_count = 0
        signed_dihedral_angles = []
        abs_dihedral_angles = []
        convex_link_count = 0
        concave_link_count = 0
        smooth_link_count = 0
        unknown_convexity_link_count = 0

        for nid in neighbors:
            pair_key = (min(face_id, nid), max(face_id, nid))
            pair_feat = pair_map.get(pair_key, None)
            if pair_feat is None:
                continue

            curve_hist = pair_feat["curve_hist_map"]
            pair_circle_count = safe_float(curve_hist.get("Circle", 0.0))
            pair_line_count = safe_float(curve_hist.get("Line", 0.0))
            circle_link_count += pair_circle_count
            line_link_count += pair_line_count

            pair_line_ratio = safe_float(pair_feat.get("edge_attr_line_ratio", 0.0))
            pair_normal_angle = safe_float(pair_feat.get("edge_attr_normal_angle_deg", 0.0))
            pair_length_rel = safe_float(pair_feat.get("edge_attr_length_rel", 0.0))
            pair_circle_radius = safe_float(pair_feat.get("edge_attr_mean_circle_radius", 0.0))
            pair_signed_dihedral = safe_float(pair_feat.get("signed_dihedral_angle_deg", 0.0))
            pair_abs_dihedral = safe_float(pair_feat.get("abs_dihedral_angle_deg", pair_normal_angle))

            edge_normal_angles.append(pair_normal_angle)
            signed_dihedral_angles.append(pair_signed_dihedral)
            abs_dihedral_angles.append(pair_abs_dihedral)
            shared_edge_length_rels.append(pair_length_rel)
            if pair_circle_radius > 0.0:
                circle_radius_values.append(pair_circle_radius)

            convexity = pair_feat.get("convexity", "unknown")
            if convexity == "convex":
                convex_link_count += 1
            elif convexity == "concave":
                concave_link_count += 1
            elif convexity == "smooth_or_tangent":
                smooth_link_count += 1
            else:
                unknown_convexity_link_count += 1

            if pair_line_ratio >= 0.75:
                line_dominant_link_count += 1
            if pair_circle_count >= 1.0 and pair_line_ratio <= 0.25:
                circle_dominant_link_count += 1
            if 80.0 <= pair_normal_angle <= 100.0:
                orthogonal_edge_link_count += 1
            elif 20.0 <= pair_normal_angle <= 75.0:
                diagonal_edge_link_count += 1
            elif pair_normal_angle <= 10.0 or pair_normal_angle >= 170.0:
                tangent_edge_link_count += 1

            neigh_node = nodes.get(nid, {})
            if node.get("surface_type", "Unknown") in ("Cylinder", "Cone") and neigh_node.get("surface_type") == "Plane":
                # 圆柱/圆锥只接一个圆形小平面端盖时，更常见是凸台/封闭柱的端面，
                # 不是通孔侧壁。这个信号用于压制 side_boss/top_boss 被误标成 hole。
                if (
                    int(neigh_node.get("adjacency_degree", 0)) <= 1 and
                    int(neigh_node.get("unique_edge_count", 0)) <= 2 and
                    pair_circle_count >= 1.0 and
                    pair_line_count < 1.0
                ):
                    capped_cylinder_end_neighbor_count += 1

            for k, v in curve_hist.items():
                if k not in ("Circle", "Line"):
                    other_curve_link_count += safe_float(v, 0.0)

            neigh_normal = nodes[nid].get("sample_normal", None)
            ang = angle_deg(normal, neigh_normal)
            if ang is not None:
                neighbor_angles.append(ang)

        sorted_neighbor_areas = sorted(neighbor_areas, reverse=True)

        area_rel_mean = area / max(mean_area, 1e-12)
        area_rel_median = area / max(median_area, 1e-12)
        area_rel_to_largest_neighbor = (
            area / max(sorted_neighbor_areas[0], 1e-12) if sorted_neighbor_areas else 0.0
        )
        area_rel_to_two_largest = (
            area / max(sum(sorted_neighbor_areas[:2]) / 2.0, 1e-12)
            if len(sorted_neighbor_areas) >= 2 else area_rel_to_largest_neighbor
        )

        context[face_id] = {
            "neighbors": neighbors,
            "neighbor_surface_counter": dict(neighbor_surface_counter),
            "plane_neighbor_count": plane_neighbor_count,
            "cylinder_neighbor_count": cylinder_neighbor_count,
            "cone_neighbor_count": cone_neighbor_count,
            "torus_neighbor_count": torus_neighbor_count,
            "large_neighbor_count": large_neighbor_count,
            "much_larger_neighbor_count": much_larger_neighbor_count,
            "neighbor_angles": neighbor_angles,
            "mean_neighbor_angle": (sum(neighbor_angles) / len(neighbor_angles)) if neighbor_angles else None,
            "min_neighbor_angle": min(neighbor_angles) if neighbor_angles else None,
            "max_neighbor_angle": max(neighbor_angles) if neighbor_angles else None,
            "line_link_count": line_link_count,
            "circle_link_count": circle_link_count,
            "other_curve_link_count": other_curve_link_count,
            "capped_cylinder_end_neighbor_count": capped_cylinder_end_neighbor_count,
            "line_dominant_link_count": line_dominant_link_count,
            "circle_dominant_link_count": circle_dominant_link_count,
            "orthogonal_edge_link_count": orthogonal_edge_link_count,
            "diagonal_edge_link_count": diagonal_edge_link_count,
            "tangent_edge_link_count": tangent_edge_link_count,
            "convex_link_count": convex_link_count,
            "concave_link_count": concave_link_count,
            "smooth_link_count": smooth_link_count,
            "unknown_convexity_link_count": unknown_convexity_link_count,
            "mean_signed_dihedral_angle": (
                sum(signed_dihedral_angles) / len(signed_dihedral_angles)
                if signed_dihedral_angles else None
            ),
            "min_signed_dihedral_angle": min(signed_dihedral_angles) if signed_dihedral_angles else None,
            "max_signed_dihedral_angle": max(signed_dihedral_angles) if signed_dihedral_angles else None,
            "mean_abs_dihedral_angle": (
                sum(abs_dihedral_angles) / len(abs_dihedral_angles)
                if abs_dihedral_angles else None
            ),
            "min_abs_dihedral_angle": min(abs_dihedral_angles) if abs_dihedral_angles else None,
            "max_abs_dihedral_angle": max(abs_dihedral_angles) if abs_dihedral_angles else None,
            "mean_edge_normal_angle": (
                sum(edge_normal_angles) / len(edge_normal_angles) if edge_normal_angles else None
            ),
            "min_edge_normal_angle": min(edge_normal_angles) if edge_normal_angles else None,
            "max_edge_normal_angle": max(edge_normal_angles) if edge_normal_angles else None,
            "mean_shared_edge_length_rel": (
                sum(shared_edge_length_rels) / len(shared_edge_length_rels)
                if shared_edge_length_rels else 0.0
            ),
            "max_shared_edge_length_rel": max(shared_edge_length_rels) if shared_edge_length_rels else 0.0,
            "mean_circle_radius": (
                sum(circle_radius_values) / len(circle_radius_values)
                if circle_radius_values else 0.0
            ),
            "max_circle_radius": max(circle_radius_values) if circle_radius_values else 0.0,
            "total_area": total_area,
            "mean_area": mean_area,
            "median_area": median_area,
            "area_rel_mean": area_rel_mean,
            "area_rel_median": area_rel_median,
            "area_rel_to_largest_neighbor": area_rel_to_largest_neighbor,
            "area_rel_to_two_largest": area_rel_to_two_largest,
            "boundary_length": boundary_length,
        }

    return nodes, face_adjacency, context


# =========================================================
# 5) 三类核心规则评分
# =========================================================
def score_hole_seed(node, ctx):
    """
    hole 主要先用“圆柱/圆锥侧壁面”做种子。
    纯几何规则下，这一类最稳。

    关键直觉：
    - Cylinder / Cone
    - 常常有 >= 2 个边界环
    - 邻居通常以 Plane 为主
    - 面积通常不会像外轮廓那种大圆柱面一样特别大
    """
    surface_type = node.get("surface_type", "Unknown")
    wire_count = int(node.get("wire_count", 0))
    inner_wire_count = int(node.get("inner_wire_count", 0))
    adjacency_degree = int(node.get("adjacency_degree", 0))
    area_rel_mean = safe_float(ctx["area_rel_mean"])
    area_rel_to_two_largest = safe_float(ctx["area_rel_to_two_largest"])

    score = 0.0
    reasons = []

    if surface_type == "Cylinder":
        score += 3.0
        reasons.append("圆柱面")
    elif surface_type == "Cone":
        score += 2.0
        reasons.append("圆锥面")

    if wire_count >= 2:
        score += 3.0
        reasons.append("边界环数量>=2")
    if inner_wire_count >= 1:
        score += 2.0
        reasons.append("存在内环")
    if adjacency_degree >= 2:
        score += 1.0
        reasons.append("邻接面数量>=2")
    if ctx["plane_neighbor_count"] >= 1:
        score += 1.0
        reasons.append("邻居中有平面")
    if ctx["circle_link_count"] >= 1:
        score += 1.0
        reasons.append("邻接关系里出现圆边")
    if (
        surface_type in ("Cylinder", "Cone") and
        ctx["circle_dominant_link_count"] >= 2 and
        ctx["line_dominant_link_count"] == 0
    ):
        score += 1.0
        reasons.append("共享边由圆边主导，像孔侧壁两端")

    if surface_type in ("Cylinder", "Cone") and ctx.get("concave_link_count", 0) >= 1:
        score += 1.0
        reasons.append("v1: 存在凹连接边，像切入实体的孔/槽侧壁")

    min_angle = ctx["min_neighbor_angle"]
    max_angle = ctx["max_neighbor_angle"]
    if (
        surface_type in ("Cylinder", "Cone") and
        adjacency_degree == 2 and
        ctx["plane_neighbor_count"] == 2
    ):
        score += 2.0
        reasons.append("只连接两个平面，像孔侧壁")
    if min_angle is not None and max_angle is not None:
        if 80.0 <= min_angle <= 100.0 and 80.0 <= max_angle <= 100.0:
            score += 1.5
            reasons.append("与邻居近似正交，像孔壁连接端面")

    # 外轮廓大圆柱面/大圆锥面常见误判，这里压一压
    if area_rel_mean > 3.5:
        score -= 2.0
        reasons.append("面积相对整体过大，像外轮廓")
    if area_rel_to_two_largest > 0.95 and ctx["plane_neighbor_count"] == 0:
        score -= 2.0
        reasons.append("与邻居面积接近且无平面邻居，不像孔侧壁")
    if (
        surface_type in ("Cylinder", "Cone") and
        ctx["line_dominant_link_count"] >= 2 and
        ctx["circle_dominant_link_count"] == 0
    ):
        score -= 2.0
        reasons.append("共享边由线边主导，更像圆角/外轮廓而非孔")

    if is_capped_cylindrical_side_candidate(node, ctx):
        score -= 5.0
        reasons.append("带独立圆形端盖，更像凸台侧壁而非孔")

    return score, reasons


def score_fillet_seed(node, ctx):
    """
    fillet 的典型几何模式：
    - 常见为 Cylinder / Torus / SurfaceOfRevolution / BSplineSurface
    - 一般没有内环
    - 常连接两个或多个更大的邻面
    - 自身面积相对偏小
    """
    surface_type = node.get("surface_type", "Unknown")
    wire_count = int(node.get("wire_count", 0))
    inner_wire_count = int(node.get("inner_wire_count", 0))
    adjacency_degree = int(node.get("adjacency_degree", 0))
    area_rel_mean = safe_float(ctx["area_rel_mean"])
    min_angle = ctx["min_neighbor_angle"]
    max_angle = ctx["max_neighbor_angle"]

    score = 0.0
    reasons = []

    if surface_type == "Torus":
        score += 4.0
        reasons.append("环面，强烈像圆角")
    elif surface_type == "Cylinder":
        score += 2.5
        reasons.append("圆柱面")
    elif surface_type in ("SurfaceOfRevolution", "BSplineSurface", "BezierSurface", "OtherSurface"):
        score += 1.5
        reasons.append("过渡型曲面")
    elif surface_type == "Cone":
        score += 1.0
        reasons.append("圆锥面，可能是过渡倒圆")

    if wire_count == 1:
        score += 1.0
        reasons.append("只有一个外环")
    if inner_wire_count == 0:
        score += 1.0
        reasons.append("没有内环")
    if 2 <= adjacency_degree <= 4:
        score += 1.0
        reasons.append("邻接度处于小过渡面常见范围")
    if ctx["large_neighbor_count"] >= 2:
        score += 1.0
        reasons.append("至少连接两个更大的邻面")
    if ctx["line_dominant_link_count"] >= 1:
        score += 1.0
        reasons.append("存在线边主导连接，像沿边圆角")

    if ctx.get("concave_link_count", 0) >= 1 or ctx.get("smooth_link_count", 0) >= 1:
        score += 1.0
        reasons.append("v1: 存在凹/切向连接边，像圆角过渡")

    if area_rel_mean < 0.60:
        score += 2.0
        reasons.append("面积明显偏小")
    elif area_rel_mean < 1.00:
        score += 1.0
        reasons.append("面积偏小")

    # 中点法向如果能和邻居形成中等角度，说明它像“过渡面”
    if min_angle is not None and max_angle is not None:
        if 10.0 <= min_angle <= 85.0 and 20.0 <= max_angle <= 170.0:
            score += 1.0
            reasons.append("与邻居法向夹角像过渡面")
        if 80.0 <= min_angle <= 100.0 and 80.0 <= max_angle <= 100.0:
            score -= 2.5
            reasons.append("与邻居几乎全正交，更像孔壁而非圆角")

    # 和 hole 做区分：有两个环的圆柱面更像孔侧壁，不像 fillet
    if surface_type in ("Cylinder", "Cone") and wire_count >= 2:
        score -= 3.0
        reasons.append("双环圆柱/圆锥更像孔侧壁")

    if (
        surface_type in ("Cylinder", "Cone") and
        adjacency_degree == 2 and
        ctx["plane_neighbor_count"] == 2 and
        ctx["cylinder_neighbor_count"] == 0 and
        ctx["cone_neighbor_count"] == 0 and
        ctx["torus_neighbor_count"] == 0
    ):
        score -= 3.0
        reasons.append("只连接两个平面，更像孔侧壁")

    # 超大面积的曲面通常不是小圆角
    if area_rel_mean > 2.5:
        score -= 2.0
        reasons.append("面积过大，不像小圆角")

    return score, reasons


def score_chamfer_seed(node, ctx):
    """
    chamfer 的典型几何模式：
    - 平面
    - 小面积
    - 一般没有内环
    - 经常连接两个更大的平面/背景面
    - 法向通常既不平行也不垂直于两个主要邻面，而是一个“斜平面”
    """
    surface_type = node.get("surface_type", "Unknown")
    wire_count = int(node.get("wire_count", 0))
    inner_wire_count = int(node.get("inner_wire_count", 0))
    unique_edge_count = int(node.get("unique_edge_count", 0))
    adjacency_degree = int(node.get("adjacency_degree", 0))
    area_rel_mean = safe_float(ctx["area_rel_mean"])
    min_angle = ctx["min_neighbor_angle"]
    max_angle = ctx["max_neighbor_angle"]

    score = 0.0
    reasons = []

    if surface_type == "Plane":
        score += 3.0
        reasons.append("平面")
    else:
        return score, reasons

    if ctx.get("convex_link_count", 0) >= 1 or ctx.get("concave_link_count", 0) >= 1:
        score += 1.0
        reasons.append("v1: signed dihedral 显示有明确凹凸边，像加工倒角面")

    if inner_wire_count == 0:
        score += 1.0
        reasons.append("没有内环")
    if wire_count == 1:
        score += 1.0
        reasons.append("只有一个外环")
    if 2 <= adjacency_degree <= 3:
        score += 2.0
        reasons.append("邻接度接近倒角常见范围")
    elif adjacency_degree == 4:
        score += 0.5
        reasons.append("邻接度略高，弱符合倒角")
    if 4 <= unique_edge_count <= 5:
        score += 1.0
        reasons.append("边数像小斜平面")

    tiny_plane = area_rel_mean < 0.20
    small_plane = area_rel_mean < 0.60
    chamfer_like_angle = (
        min_angle is not None and max_angle is not None and
        20.0 <= min_angle <= 75.0 and 35.0 <= max_angle <= 135.0
    )
    strong_chamfer_like_angle = (
        min_angle is not None and max_angle is not None and
        35.0 <= min_angle <= 60.0 and 45.0 <= max_angle <= 75.0
    )

    narrow_tiny_chamfer_like_angle = (
        min_angle is not None and max_angle is not None and
        35.0 <= min_angle <= 60.0 and 45.0 <= max_angle <= 80.0
    )

    if 1 <= ctx["plane_neighbor_count"] <= 2:
        score += 2.0
        reasons.append("主要连接 1~2 个平面邻居")
    elif ctx["plane_neighbor_count"] >= 3:
        if tiny_plane and narrow_tiny_chamfer_like_angle:
            score += 1.0
            reasons.append("虽连接多个平面，但很小且夹角像倒角")
        elif small_plane and strong_chamfer_like_angle:
            score += 1.5
            reasons.append("虽连接多个平面，但面积偏小且角度很像倒角")
        else:
            score -= 2.5
            reasons.append("连接平面邻居过多，更像背景外表面")

    if ctx["large_neighbor_count"] >= 2:
        score += 1.5
        reasons.append("至少连接两个更大的邻面")
    elif ctx["large_neighbor_count"] == 0:
        score -= 1.0
        reasons.append("没有明显更大的邻面，不像小倒角")

    if area_rel_mean < 0.35:
        score += 3.0
        reasons.append("面积明显偏小")
    elif area_rel_mean < 0.60:
        score += 2.0
        reasons.append("面积偏小")
    elif area_rel_mean < 0.85:
        score += 0.5
        reasons.append("面积略偏小")
    else:
        score -= 2.0
        reasons.append("面积不够小，不像倒角面")

    # 倒角面中点法向通常对至少两个主要邻面都呈中等夹角
    if min_angle is not None and max_angle is not None:
        if 20.0 <= min_angle <= 75.0:
            score += 1.5
            reasons.append("最小夹角像斜平面")
        if 35.0 <= max_angle <= 135.0:
            score += 1.0
            reasons.append("最大夹角像过渡连接")
        if min_angle >= 85.0:
            score -= 2.0
            reasons.append("最小夹角过大，更像正交背景面")
        if max_angle > 150.0:
            score -= 1.0
            reasons.append("最大夹角过大，不像简单倒角")

    # 有内环的大平面，很容易是带孔的背景面，不应该误判倒角
    if inner_wire_count >= 1:
        score -= 3.0
        reasons.append("存在内环，更像背景大平面/孔口所在面")

    if ctx["line_link_count"] < 1.0:
        score -= 1.5
        reasons.append("缺少线边连接，不像典型平面倒角")
    elif ctx["line_dominant_link_count"] >= 2:
        score += 1.0
        reasons.append("共享边由线边主导，符合平面倒角")

    if ctx["circle_dominant_link_count"] >= 1 and adjacency_degree <= 1:
        score -= 3.0
        reasons.append("单圆边端盖，更像凸台端面而非倒角")

    if ctx["circle_link_count"] >= 3.0 and ctx["plane_neighbor_count"] >= 3:
        score -= 2.0
        reasons.append("圆边和平面邻居都很多，更像外轮廓背景面")

    if (
        ctx["plane_neighbor_count"] >= 3 and
        safe_float(ctx["area_rel_mean"]) < 0.05 and
        (
            min_angle is None or max_angle is None or
            min_angle < 35.0 or max_angle > 80.0
        )
    ):
        score -= 2.0
        reasons.append("面积极小但角度不够典型，防止把小背景面误判成倒角")

    if area_rel_mean > 1.2:
        score -= 3.0
        reasons.append("面积过大，不像倒角小面")

    return score, reasons


# =========================================================
# 6) 规则融合与二次传播
# =========================================================
def choose_initial_label(node, ctx):
    hole_score, hole_reasons = score_hole_seed(node, ctx)
    fillet_score, fillet_reasons = score_fillet_seed(node, ctx)
    chamfer_score, chamfer_reasons = score_chamfer_seed(node, ctx)

    candidates = {
        "hole": (hole_score, hole_reasons, 5.0),
        "fillet": (fillet_score, fillet_reasons, 5.0),
        "chamfer": (chamfer_score, chamfer_reasons, 6.0),
    }

    best_label = "background"
    best_score = 0.0
    best_reasons = ["默认背景"]

    # 先找超过阈值的最高分
    for label, (score, reasons, threshold) in candidates.items():
        if score >= threshold and score > best_score:
            best_label = label
            best_score = score
            best_reasons = reasons

    # 如果一个都没过阈值，就留 background
    return best_label, best_score, best_reasons, {
        "hole": hole_score,
        "fillet": fillet_score,
        "chamfer": chamfer_score,
    }


def is_capped_cylindrical_side_candidate(node, ctx):
    """
    侧向/顶部凸台常见模式：
    - 圆柱/圆锥侧面
    - 一端接主体平面，另一端接独立圆形端盖
    这种形态和“只接两个平面的通孔侧壁”很像，必须单独压制。
    """
    return (
        node.get("surface_type") in ("Cylinder", "Cone") and
        int(node.get("adjacency_degree", 0)) == 2 and
        int(ctx.get("plane_neighbor_count", 0)) == 2 and
        safe_float(ctx.get("circle_link_count", 0.0)) >= 2.0 and
        int(ctx.get("capped_cylinder_end_neighbor_count", 0)) >= 1
    )


def is_cylindrical_end_cap_candidate(node, ctx):
    """
    只有一个圆边、只邻接一个圆柱/圆锥面的平面端盖。
    在当前组合体数据里这通常是 boss 的外端面，不应从 hole 侧壁传播成孔。
    """
    return (
        node.get("surface_type") == "Plane" and
        int(node.get("adjacency_degree", 0)) <= 1 and
        int(node.get("unique_edge_count", 0)) <= 2 and
        int(node.get("inner_wire_count", 0)) == 0 and
        int(ctx.get("cylinder_neighbor_count", 0)) + int(ctx.get("cone_neighbor_count", 0)) >= 1 and
        safe_float(ctx.get("circle_link_count", 0.0)) >= 1.0 and
        safe_float(ctx.get("line_link_count", 0.0)) < 1.0
    )


def is_strong_chamfer_candidate(node, ctx, scores):
    if node.get("surface_type") != "Plane":
        return False

    area_rel_mean = safe_float(ctx["area_rel_mean"])
    min_angle = ctx["min_neighbor_angle"]
    max_angle = ctx["max_neighbor_angle"]
    adjacency_degree = int(node.get("adjacency_degree", 0))
    plane_neighbor_count = int(ctx["plane_neighbor_count"])
    line_link_count = safe_float(ctx["line_link_count"])
    unique_edge_count = int(node.get("unique_edge_count", 0))

    if min_angle is None or max_angle is None:
        return False

    return (
        scores.get("chamfer", 0.0) >= 7.5 and
        area_rel_mean < 0.30 and
        3 <= plane_neighbor_count <= 4 and
        3 <= adjacency_degree <= 4 and
        4 <= unique_edge_count <= 5 and
        line_link_count >= 2.0 and
        20.0 <= min_angle <= 75.0 and
        40.0 <= max_angle <= 100.0
    )


def is_strong_fillet_candidate(node, ctx, scores):
    surface_type = node.get("surface_type")
    area_rel_mean = safe_float(ctx["area_rel_mean"])
    min_angle = ctx["min_neighbor_angle"]
    max_angle = ctx["max_neighbor_angle"]

    if surface_type not in ("Cylinder", "Cone", "Torus", "SurfaceOfRevolution"):
        return False
    if min_angle is None or max_angle is None:
        return False

    return (
        scores.get("fillet", 0.0) >= 7.5 and
        area_rel_mean < 0.25 and
        int(node.get("inner_wire_count", 0)) == 0 and
        int(node.get("wire_count", 0)) == 1 and
        int(node.get("adjacency_degree", 0)) >= 3 and
        int(ctx["plane_neighbor_count"]) >= 3 and
        10.0 <= min_angle <= 85.0 and
        20.0 <= max_angle <= 120.0
    )


def refine_labels(nodes, face_adjacency, context, initial_result):
    """
    第二轮规则：
    1) hole 扩张到“盲孔底面”这类小平面
    2) fillet / chamfer 做简单邻域一致性修正
    """
    result = {fid: dict(info) for fid, info in initial_result.items()}

    # ---------- A. hole 扩张：小平面 + 邻接 hole seed ----------
    for face_id, node in nodes.items():
        if result[face_id]["label_name"] != "background":
            continue

        if node.get("surface_type") != "Plane":
            continue

        ctx = context[face_id]
        neighbors = face_adjacency.get(face_id, [])
        hole_neighbors = [
            nid for nid in neighbors
            if (
                result[nid]["label_name"] == "hole" and
                not is_capped_cylindrical_side_candidate(nodes[nid], context[nid])
            )
        ]

        # 典型盲孔底面：
        # - 自己是小平面
        # - 一般只接 1~2 个邻面
        # - 至少有一个 hole 种子邻居
        if (
            len(hole_neighbors) >= 1 and
            int(node.get("adjacency_degree", 0)) <= 2 and
            safe_float(ctx["area_rel_mean"]) < 0.60 and
            int(node.get("inner_wire_count", 0)) == 0 and
            not is_cylindrical_end_cap_candidate(node, ctx)
        ):
            result[face_id]["label_name"] = "hole"
            result[face_id]["auto_score"] = max(result[face_id]["auto_score"], 4.6)
            result[face_id]["auto_reasons"].append("二次传播：像盲孔底面")
            result[face_id]["note"] = "auto_expand_from_hole_seed"

    # ---------- B. 邻域一致性微调 ----------
    for face_id, node in nodes.items():
        label = result[face_id]["label_name"]
        if label == "background":
            continue

        neighbors = face_adjacency.get(face_id, [])
        same_label_neighbors = sum(1 for nid in neighbors if result[nid]["label_name"] == label)
        ctx = context[face_id]

        # 如果某个特征面完全没有同类邻居，又不满足强特征条件，降回 background
        if same_label_neighbors == 0:
            if label == "fillet":
                if (
                    ctx["area_rel_mean"] > 0.9 or
                    node.get("surface_type") not in ("Cylinder", "Cone", "Torus", "SurfaceOfRevolution")
                ) and not is_strong_fillet_candidate(node, ctx, result[face_id]["all_scores"]):
                    result[face_id]["label_name"] = "background"
                    result[face_id]["auto_reasons"].append("修正：孤立 fillet 候选且面积偏大")
            elif label == "chamfer":
                if (
                    int(node.get("adjacency_degree", 0)) < 2 or
                    safe_float(ctx["area_rel_mean"]) > 0.75 or
                    ctx["plane_neighbor_count"] >= 3 or
                    ctx["line_link_count"] < 1.0
                ) and not is_strong_chamfer_candidate(node, ctx, result[face_id]["all_scores"]):
                    result[face_id]["label_name"] = "background"
                    result[face_id]["auto_reasons"].append("修正：孤立 chamfer 候选且不像小斜平面")
            elif label == "hole":
                if (
                    node.get("surface_type") not in ("Cylinder", "Cone") or
                    (
                        int(node.get("wire_count", 0)) < 2 and
                        int(node.get("inner_wire_count", 0)) == 0 and
                        ctx["plane_neighbor_count"] < 2
                    )
                ):
                    result[face_id]["label_name"] = "background"
                    result[face_id]["auto_reasons"].append("修正：孤立 hole 候选且不像孔侧壁")

        # 再做一轮按标签类型的强约束，拦截高频误报
        label = result[face_id]["label_name"]
        if label == "chamfer":
            if (
                safe_float(ctx["area_rel_mean"]) > 0.65 or
                ctx["line_link_count"] < 1.0
            ):
                result[face_id]["label_name"] = "background"
                result[face_id]["auto_reasons"].append("修正：chamfer 强约束未通过")
            elif (
                ctx["plane_neighbor_count"] >= 3 and
                not is_strong_chamfer_candidate(node, ctx, result[face_id]["all_scores"]) and
                not (
                    (
                        safe_float(ctx["area_rel_mean"]) < 0.20 and
                        ctx["min_neighbor_angle"] is not None and
                        ctx["max_neighbor_angle"] is not None and
                        35.0 <= ctx["min_neighbor_angle"] <= 60.0 and
                        45.0 <= ctx["max_neighbor_angle"] <= 80.0
                    ) or (
                        safe_float(ctx["area_rel_mean"]) < 0.60 and
                        ctx["min_neighbor_angle"] is not None and
                        ctx["max_neighbor_angle"] is not None and
                        35.0 <= ctx["min_neighbor_angle"] <= 60.0 and
                        45.0 <= ctx["max_neighbor_angle"] <= 75.0
                    )
                )
            ):
                result[face_id]["label_name"] = "background"
                result[face_id]["auto_reasons"].append("修正：多平面邻居但不够像小倒角")
        elif label == "fillet":
            if (
                node.get("surface_type") not in ("Cylinder", "Cone", "Torus", "SurfaceOfRevolution") or
                (
                    ctx["large_neighbor_count"] < 2 and
                    not is_strong_fillet_candidate(node, ctx, result[face_id]["all_scores"])
                ) or
                safe_float(ctx["area_rel_mean"]) > 1.0
            ):
                result[face_id]["label_name"] = "background"
                result[face_id]["auto_reasons"].append("修正：fillet 强约束未通过")
            elif (
                node.get("surface_type") in ("Cylinder", "Cone") and
                int(node.get("adjacency_degree", 0)) == 2 and
                ctx["plane_neighbor_count"] == 2 and
                ctx["cylinder_neighbor_count"] == 0 and
                ctx["cone_neighbor_count"] == 0 and
                ctx["torus_neighbor_count"] == 0
            ):
                result[face_id]["label_name"] = "hole"
                result[face_id]["auto_reasons"].append("修正：双平面夹持的圆柱/圆锥更像 hole")
        elif label == "hole":
            if node.get("surface_type") in ("Cylinder", "Cone"):
                if is_capped_cylindrical_side_candidate(node, ctx):
                    result[face_id]["label_name"] = "background"
                    result[face_id]["auto_reasons"].append("修正：带独立圆形端盖，更像凸台侧壁")
                elif (
                    int(node.get("wire_count", 0)) < 2 and
                    int(node.get("inner_wire_count", 0)) == 0 and
                    ctx["plane_neighbor_count"] < 2
                ):
                    result[face_id]["label_name"] = "background"
                    result[face_id]["auto_reasons"].append("修正：hole 强约束未通过")
            elif is_cylindrical_end_cap_candidate(node, ctx):
                result[face_id]["label_name"] = "background"
                result[face_id]["auto_reasons"].append("修正：独立圆形端盖不传播为 hole")
            elif result[face_id]["note"] != "auto_expand_from_hole_seed":
                result[face_id]["label_name"] = "background"
                result[face_id]["auto_reasons"].append("修正：非孔传播平面不保留为 hole")

    return result


# =========================================================
# 7) feature_instance_id：按标签连通分量分组
# =========================================================
def node_primary_loop_edge_count(node):
    loops = node.get("ordered_loops", [])
    if not loops:
        return int(node.get("unique_edge_count", 0))
    return max(int(loop.get("edge_count", 0)) for loop in loops)


def node_bbox_axis_info(node):
    bbox = node.get("bbox", {})
    size = bbox.get("bbox_size", [0.0, 0.0, 0.0])
    if not isinstance(size, list) or len(size) != 3:
        size = [0.0, 0.0, 0.0]
    size = [safe_float(v, 0.0) for v in size]
    sorted_size = sorted([abs(v) for v in size], reverse=True)
    return {
        "size": size,
        "major_axis": max(range(3), key=lambda i: abs(size[i])),
        "minor_axis": min(range(3), key=lambda i: abs(size[i])),
        "slenderness": safe_float(sorted_size[0]) / max(safe_float(sorted_size[1]), 1e-12),
        "flatness": safe_float(sorted_size[2]) / max(safe_float(sorted_size[0]), 1e-12),
    }


def normal_is_axis_aligned(node):
    normal = safe_list3(node.get("sample_normal", [0.0, 0.0, 0.0]))
    return max(abs(x) for x in normal) >= 0.92


def infer_polygon_family(node):
    n = max(node_primary_loop_edge_count(node), int(node.get("unique_edge_count", 0)))
    if n <= 3:
        return "triangular"
    if n >= 6:
        return "hexagonal"
    return "rectangular"


def is_cut_like_plane(node, ctx):
    if node.get("surface_type") != "Plane":
        return False
    return (
        int(ctx.get("concave_link_count", 0)) >= 1 or
        int(ctx.get("diagonal_edge_link_count", 0)) >= 1 or
        safe_float(ctx.get("area_rel_mean", 0.0)) < 0.75
    )


def classify_hole_like_face(node, ctx, base_label):
    surface_type = node.get("surface_type")
    if surface_type in ("Torus", "SurfaceOfRevolution") and int(ctx.get("concave_link_count", 0)) >= 1:
        return "o_ring_groove", "v1_24: ring-like concave surface"
    if surface_type not in ("Cylinder", "Cone") and base_label == "hole":
        return "blind_hole", "v1_24: propagated planar blind-hole cap"

    surface_range = node.get("surface_range", {})
    surface_params = node.get("surface_params_raw", {})
    is_full_360 = bool(surface_range.get("is_full_360_u", False) or surface_params.get("is_full_360", False))
    wire_count = int(node.get("wire_count", 0))
    plane_neighbors = int(ctx.get("plane_neighbor_count", 0))
    capped = int(ctx.get("capped_cylinder_end_neighbor_count", 0))
    if wire_count >= 2 and plane_neighbors >= 2 and capped == 0:
        return "through_hole", "v1_24: cylindrical side has two plane openings"
    if is_full_360 and plane_neighbors >= 2 and capped == 0:
        return "through_hole", "v1_24: full cylindrical/conical through wall"
    return "blind_hole", "v1_24: cylindrical/conical blind-hole-like wall"


def classify_plane_cut_feature(node, ctx):
    family = infer_polygon_family(node)
    axis_info = node_bbox_axis_info(node)
    slender = axis_info["slenderness"] >= 2.2
    axis_aligned = normal_is_axis_aligned(node)
    has_circle = safe_float(ctx.get("circle_link_count", 0.0)) >= 1.0
    has_cylinder = int(ctx.get("cylinder_neighbor_count", 0)) + int(ctx.get("cone_neighbor_count", 0)) >= 1
    concave_count = int(ctx.get("concave_link_count", 0))
    convex_count = int(ctx.get("convex_link_count", 0))
    diagonal_count = int(ctx.get("diagonal_edge_link_count", 0))
    orthogonal_count = int(ctx.get("orthogonal_edge_link_count", 0))
    plane_neighbor_count = int(ctx.get("plane_neighbor_count", 0))
    loop_edges = node_primary_loop_edge_count(node)
    area_rel_mean = safe_float(ctx.get("area_rel_mean", 0.0))

    if diagonal_count >= 1 and not axis_aligned:
        return "inclined_through_slot", "v1_24: non-axis-aligned slanted slot face"
    if has_cylinder and has_circle and concave_count >= 1:
        if slender:
            if axis_info["major_axis"] == 2:
                return "vertical_round_end_blind_slot", "v1_24: round-end blind slot, major axis vertical"
            if axis_info["major_axis"] in (0, 1):
                return "horizontal_round_end_blind_slot", "v1_24: round-end blind slot, major axis horizontal"
            return "horizontal_round_end_blind_slot", "v1_24: round-end blind slot"
        return "round_end_pocket", "v1_24: circular/round-end concave pocket"
    if int(node.get("inner_wire_count", 0)) >= 1 and has_circle:
        return "rectangular_through_hole_step", "v1_24: planar step face with inner through-hole loop"
    if slender and plane_neighbor_count >= 2:
        if concave_count >= 2:
            if plane_neighbor_count >= 4:
                return "double_sided_through_slot", "v1_24: long slot with two-sided/open neighbors"
            if family == "triangular":
                return "triangular_through_slot", "v1_24: long triangular through-slot"
            if has_circle:
                return "circular_through_slot", "v1_24: long slot with circular end/edge"
            return "rectangular_through_slot", "v1_24: long rectangular through-slot"
        if has_circle:
            if axis_info["major_axis"] == 2:
                return "vertical_round_end_blind_slot", "v1_24: long blind slot with circular end"
            return "horizontal_round_end_blind_slot", "v1_24: long blind slot with circular end"
        return "rectangular_blind_slot", "v1_24: long rectangular blind slot"
    if concave_count >= 2 and orthogonal_count >= 2:
        if family == "triangular":
            return "triangular_through_channel", "v1_24: concave triangular through-channel"
        if family == "hexagonal":
            return "hexagonal_through_channel", "v1_24: concave hexagonal through-channel"
        return "rectangular_through_channel", "v1_24: concave rectangular through-channel"
    if concave_count >= 1:
        if family == "triangular":
            return "triangular_pocket", "v1_24: triangular concave pocket"
        if family == "hexagonal":
            return "hexagonal_pocket", "v1_24: hexagonal concave pocket"
        if loop_edges <= 4 and area_rel_mean < 0.45:
            return "rectangular_pocket", "v1_24: small rectangular concave pocket"
        return "rectangular_pocket", "v1_24: rectangular concave pocket"
    if convex_count >= 1:
        if family == "triangular":
            return "triangular_blind_step", "v1_24: triangular blind step"
        if has_circle:
            return "circular_blind_step", "v1_24: circular blind step"
        return "rectangular_blind_step", "v1_24: rectangular blind step"
    return "background", "v1_24: insufficient evidence"


def label_hint_from_graph_name(graph_file_name):
    name = graph_file_name.lower()
    hints = {
        "triangular_through_channel": ["triangular_through_channel", "triangle_channel", "tri_channel"],
        "rectangular_through_channel": ["rectangular_through_channel", "rect_channel"],
        "hexagonal_through_channel": ["hexagonal_through_channel", "hex_channel"],
        "triangular_through_slot": ["triangular_through_slot", "triangle_slot"],
        "rectangular_through_slot": ["rectangular_through_slot", "rect_slot"],
        "circular_through_slot": ["circular_through_slot", "circle_slot", "round_slot"],
        "double_sided_through_slot": ["double_sided_through_slot", "double_slot"],
        "inclined_through_slot": ["inclined_through_slot", "inclined_slot", "slant_slot"],
        "o_ring_groove": ["o_ring_groove", "oring", "o_groove"],
        "blind_hole": ["blind_hole"],
        "through_hole": ["through_hole"],
        "triangular_pocket": ["triangular_pocket", "triangle_pocket"],
        "rectangular_pocket": ["rectangular_pocket", "rect_pocket"],
        "hexagonal_pocket": ["hexagonal_pocket", "hex_pocket"],
        "round_end_pocket": ["round_end_pocket"],
        "rectangular_blind_slot": ["rectangular_blind_slot"],
        "vertical_round_end_blind_slot": ["vertical_round_end_blind_slot"],
        "horizontal_round_end_blind_slot": ["horizontal_round_end_blind_slot"],
        "triangular_blind_step": ["triangular_blind_step"],
        "circular_blind_step": ["circular_blind_step"],
        "rectangular_blind_step": ["rectangular_blind_step"],
    }
    for label, tokens in hints.items():
        if any(token in name for token in tokens):
            return label
    return None


def expand_to_24_feature_labels(nodes, face_adjacency, context, refined_result, graph_file_name):
    _ = face_adjacency
    result = {fid: dict(info) for fid, info in refined_result.items()}
    file_hint = label_hint_from_graph_name(graph_file_name)

    for face_id, node in nodes.items():
        ctx = context[face_id]
        base_label = refined_result[face_id]["label_name"]
        new_label = "background"
        reason = "v1_24: background"

        if base_label == "chamfer":
            new_label = "chamfer"
            reason = "v1_24: base chamfer rule"
        elif base_label == "fillet":
            new_label = "fillet"
            reason = "v1_24: base fillet rule"
        elif base_label == "hole":
            new_label, reason = classify_hole_like_face(node, ctx, base_label)
        elif node.get("surface_type") in ("Torus", "SurfaceOfRevolution") and int(ctx.get("concave_link_count", 0)) >= 1:
            new_label = "o_ring_groove"
            reason = "v1_24: ring-like concave surface"
        elif is_cut_like_plane(node, ctx):
            new_label, reason = classify_plane_cut_feature(node, ctx)

        if file_hint is not None and new_label not in ("background", "chamfer", "fillet", "through_hole", "blind_hole"):
            new_label = file_hint
            reason = f"v1_24: graph filename hint -> {file_hint}"

        result[face_id]["label_name"] = new_label
        result[face_id]["auto_reasons"].append(reason)
        result[face_id]["label_name_cn"] = LABEL_CN_NAME.get(new_label, new_label)

    return result


def assign_feature_instance_ids(face_adjacency, label_result):
    feature_labels = set(MACHINING_LABEL_VOCAB.keys()) - {"background"}
    feature_instance_id = {fid: -1 for fid in label_result.keys()}

    current_instance_id = 0
    visited = set()

    for fid in sorted(label_result.keys()):
        label = label_result[fid]["label_name"]
        if label not in feature_labels:
            continue
        if fid in visited:
            continue

        # 同标签连通分量
        q = deque([fid])
        visited.add(fid)
        component = []

        while q:
            cur = q.popleft()
            component.append(cur)

            for nei in face_adjacency.get(cur, []):
                if nei in visited:
                    continue
                if label_result[nei]["label_name"] != label:
                    continue
                visited.add(nei)
                q.append(nei)

        for x in component:
            feature_instance_id[x] = current_instance_id

        current_instance_id += 1

    return feature_instance_id


# =========================================================
# 8) 构建 annotation 输出
# =========================================================
def build_auto_annotation(graph, graph_file_name):
    label_vocab = MACHINING_LABEL_VOCAB

    nodes, face_adjacency, context = build_face_context(graph)

    # ---------- 第一轮：种子打分 ----------
    initial_result = {}
    for face_id, node in nodes.items():
        label_name, best_score, best_reasons, all_scores = choose_initial_label(node, context[face_id])

        initial_result[face_id] = {
            "label_name": label_name,
            "auto_score": round(best_score, 4),
            "auto_reasons": list(best_reasons),
            "all_scores": all_scores,
            "note": "auto_seed",
        }

    # ---------- 第二轮：二次传播/修正 ----------
    refined_result = refine_labels(nodes, face_adjacency, context, initial_result)
    refined_result = expand_to_24_feature_labels(
        nodes,
        face_adjacency,
        context,
        refined_result,
        graph_file_name,
    )

    # ---------- 实例分组 ----------
    feature_instance_id = assign_feature_instance_ids(face_adjacency, refined_result)

    # ---------- 输出 faces ----------
    faces = []
    label_counter = Counter()

    for face_id in sorted(nodes.keys()):
        node = nodes[face_id]
        ctx = context[face_id]
        res = refined_result[face_id]
        label_counter[res["label_name"]] += 1

        face_info = {
            "face_id": face_id,

            # 原始几何/拓扑提示
            "surface_type": node.get("surface_type"),
            "area": safe_float(node.get("area", 0.0)),
            "boundary_length": safe_float(node.get("boundary_length", 0.0)),
            "wire_count": int(node.get("wire_count", 0)),
            "inner_wire_count": int(node.get("inner_wire_count", 0)),
            "unique_edge_count": int(node.get("unique_edge_count", 0)),
            "unique_vertex_count": int(node.get("unique_vertex_count", 0)),
            "adjacency_degree": int(node.get("adjacency_degree", 0)),
            "sample_point": node.get("sample_point", None),
            "sample_normal": node.get("sample_normal", None),
            "surface_params_raw": node.get("surface_params_raw", {}),
            "bbox": node.get("bbox", {}),
            "centroid": node.get("centroid", None),
            "uv_bounds": node.get("uv_bounds", {}),
            "surface_range": node.get("surface_range", {}),
            "curvature_stats": node.get("curvature_stats", {}),
            "ordered_loops": node.get("ordered_loops", []),

            # 新增辅助字段，方便你排错
            "neighbor_surface_counter": ctx["neighbor_surface_counter"],
            "line_link_count": round(ctx["line_link_count"], 4),
            "circle_link_count": round(ctx["circle_link_count"], 4),
            "line_dominant_link_count": int(ctx["line_dominant_link_count"]),
            "circle_dominant_link_count": int(ctx["circle_dominant_link_count"]),
            "orthogonal_edge_link_count": int(ctx["orthogonal_edge_link_count"]),
            "diagonal_edge_link_count": int(ctx["diagonal_edge_link_count"]),
            "convex_link_count": int(ctx.get("convex_link_count", 0)),
            "concave_link_count": int(ctx.get("concave_link_count", 0)),
            "smooth_link_count": int(ctx.get("smooth_link_count", 0)),
            "mean_signed_dihedral_angle": (
                round(ctx["mean_signed_dihedral_angle"], 4)
                if ctx.get("mean_signed_dihedral_angle") is not None else None
            ),
            "mean_abs_dihedral_angle": (
                round(ctx["mean_abs_dihedral_angle"], 4)
                if ctx.get("mean_abs_dihedral_angle") is not None else None
            ),
            "mean_edge_normal_angle": (
                round(ctx["mean_edge_normal_angle"], 4) if ctx["mean_edge_normal_angle"] is not None else None
            ),
            "mean_shared_edge_length_rel": round(ctx["mean_shared_edge_length_rel"], 6),
            "mean_circle_radius": round(ctx["mean_circle_radius"], 6),
            "area_rel_mean": round(ctx["area_rel_mean"], 6),
            "area_rel_median": round(ctx["area_rel_median"], 6),
            "area_rel_to_largest_neighbor": round(ctx["area_rel_to_largest_neighbor"], 6),
            "mean_neighbor_angle": (
                round(ctx["mean_neighbor_angle"], 4) if ctx["mean_neighbor_angle"] is not None else None
            ),
            "min_neighbor_angle": (
                round(ctx["min_neighbor_angle"], 4) if ctx["min_neighbor_angle"] is not None else None
            ),
            "max_neighbor_angle": (
                round(ctx["max_neighbor_angle"], 4) if ctx["max_neighbor_angle"] is not None else None
            ),

            # 真正供 lesson_6_build_training_sample.py 使用的标签
            "label_name": res["label_name"],
            "label_name_cn": res.get("label_name_cn", LABEL_CN_NAME.get(res["label_name"], res["label_name"])),
            "feature_instance_id": int(feature_instance_id[face_id]),

            # 额外保留 auto 信息，方便你手工查错
            "auto_label_name": res["label_name"],
            "auto_score": res["auto_score"],
            "auto_reasons": res["auto_reasons"],
            "all_scores": res["all_scores"],
            "note": res["note"],
        }

        faces.append(face_info)

    annotation = {
        "graph_file": graph_file_name,
        "task_name": "face_classification_for_cad_features",
        "label_vocab": label_vocab,
        "generator": "smart_auto_annotation_v1_geometry",
        "generator_note": (
            "纯图几何规则自动标注；优先利用 surface_type / area / wire_count / inner_wire_count / "
            "adjacency_degree / sample_normal / 邻域关系 / edge_attr 共享边长度、法向角、线边比例、"
            "圆边半径和曲线类型做 hole, fillet, chamfer 识别。"
        ),
        "label_count_summary": dict(label_counter),
        "faces": faces,
    }

    return annotation


# =========================================================
# 9) 批处理
# =========================================================
def find_graph_files(graph_dir):
    return sorted(glob(os.path.join(graph_dir, "*_graph.json")))


def make_output_path(graph_path):
    base_name = os.path.splitext(os.path.basename(graph_path))[0]
    if base_name.endswith("_graph"):
        base_name = base_name[:-6]
    return os.path.join(ANNOTATION_DIR, f"{base_name}{OUTPUT_SUFFIX}")


def process_one_graph(graph_path):
    graph = load_json(graph_path)
    graph_file_name = os.path.basename(graph_path)

    out_path = make_output_path(graph_path)

    if os.path.exists(out_path) and not OVERWRITE:
        print(f"[跳过] 已存在: {out_path}")
        return {
            "graph_path": graph_path,
            "annotation_path": out_path,
            "status": "skipped_exists",
        }

    annotation = build_auto_annotation(graph, graph_file_name)
    save_json(annotation, out_path)

    return {
        "graph_path": graph_path,
        "annotation_path": out_path,
        "status": "ok",
        "label_count_summary": annotation["label_count_summary"],
    }


def main():
    # 用法 1：
    #   python lesson_6_make_annotation_template_auto_v2.py
    # -> 批量处理 data/graphs 下所有 *_graph.json
    #
    # 用法 2：
    #   python lesson_6_make_annotation_template_auto_v2.py data/graphs/part_001_graph.json
    # -> 只处理一个 graph

    if len(sys.argv) > 1:
        graph_paths = [sys.argv[1]]
    else:
        graph_paths = find_graph_files(GRAPH_DIR)

    if len(graph_paths) == 0:
        raise RuntimeError(f"在目录 {GRAPH_DIR} 下没有找到任何 *_graph.json")

    ensure_dir(ANNOTATION_DIR)

    summary = []
    for graph_path in graph_paths:
        try:
            print("\n====================================")
            print(f"处理 graph: {graph_path}")
            result = process_one_graph(graph_path)
            summary.append(result)
        except Exception as e:
            print(f"[失败] {graph_path}")
            print(f"原因: {e}")
            summary.append({
                "graph_path": graph_path,
                "status": "failed",
                "error": str(e),
            })

    summary_path = os.path.join(ANNOTATION_DIR, "auto_annotation_summary.json")
    save_json(summary, summary_path)

    print("\n自动 annotation 生成完成。")
    print("如果你还想继续提高准确率，下一步最有效的是：")
    print("1) 在 lesson_5 里补 surface_params_raw / radius / semi_angle / edge convexity")
    print("2) 对少量错分 face 再做人工修订")


if __name__ == "__main__":
    main()
