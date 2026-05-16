import json
import math
import os
from glob import glob
from collections import Counter


GRAPH_DIR = "data/graphs_v1"
ANNOTATION_DIR = "data/annotations_v1"
SAMPLE_DIR = "data/samples_v1"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存: {path}")


def find_graph_files(graph_dir):
    return sorted(glob(os.path.join(graph_dir, "*_graph.json")))


def safe_float(value, default=0.0):
    try:
        if value is None:
            return float(default)
        value = float(value)
        if not math.isfinite(value):
            return float(default)
        return value
    except Exception:
        return float(default)


def safe_list(values, length, default=0.0):
    if not isinstance(values, list):
        return [float(default)] * length
    result = [safe_float(v, default) for v in values[:length]]
    while len(result) < length:
        result.append(float(default))
    return result


def safe_log1p(value):
    return math.log1p(max(0.0, safe_float(value, 0.0)))


def signed_log1p(value):
    value = safe_float(value, 0.0)
    return math.copysign(math.log1p(abs(value)), value)


def safe_div(a, b, default=0.0):
    a = safe_float(a, 0.0)
    b = safe_float(b, 0.0)
    if abs(b) < 1e-12:
        return float(default)
    return a / b


def get_nested(data, keys, default=None):
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def normalize_face_adjacency(face_adjacency_raw):
    return {
        int(k): [int(x) for x in v]
        for k, v in face_adjacency_raw.items()
    }


def validate_annotation(graph, annotation):
    graph_num_faces = graph["meta"]["num_faces"]
    anno_faces = annotation["faces"]
    label_vocab = annotation["label_vocab"]

    if len(anno_faces) != graph_num_faces:
        raise ValueError(
            f"annotation face 数量不对: graph={graph_num_faces}, annotation={len(anno_faces)}"
        )

    anno_faces_sorted = sorted(anno_faces, key=lambda x: x["face_id"])

    for expected_face_id, face_item in enumerate(anno_faces_sorted):
        real_face_id = face_item["face_id"]
        if real_face_id != expected_face_id:
            raise ValueError(f"face_id 不连续或不匹配: expected={expected_face_id}, actual={real_face_id}")

        label_name = face_item["label_name"]
        if label_name not in label_vocab:
            raise ValueError(f"face_id={real_face_id} 的 label_name='{label_name}' 不在 label_vocab 中")

    return anno_faces_sorted


def summarize_numbers(values):
    values = [safe_float(v, None) for v in values]
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return [0.0, 0.0, 0.0]
    return [min(values), max(values), sum(values) / len(values)]


def build_incident_edge_context(graph):
    context = {int(node["face_id"]): [] for node in graph["nodes"]}
    for edge in graph.get("edges", []):
        src = int(edge["src"])
        context.setdefault(src, []).append(edge)
    return context


def build_node_extra_features(node, graph, incident_edges):
    bbox_diag = safe_float(graph["meta"].get("bbox_diag", 0.0), 0.0)
    bbox_size = safe_list(graph["meta"].get("bbox_size", []), 3)
    bbox_min = safe_list(graph["meta"].get("bbox_min", []), 3)
    bbox_max = safe_list(graph["meta"].get("bbox_max", []), 3)
    bbox_center = [(bbox_min[i] + bbox_max[i]) * 0.5 for i in range(3)]
    bbox_half = [max(abs(bbox_size[i]) * 0.5, 1e-9) for i in range(3)]

    face_bbox = node.get("bbox", {})
    face_bbox_size = safe_list(face_bbox.get("bbox_size", []), 3)
    face_bbox_diag = safe_float(face_bbox.get("bbox_diag", 0.0), 0.0)
    centroid = safe_list(node.get("centroid", node.get("sample_point", [])), 3)
    centroid_rel = [
        (centroid[i] - bbox_center[i]) / bbox_half[i]
        for i in range(3)
    ]

    surface_range = node.get("surface_range", {})
    surface_params = node.get("surface_params_raw", {})
    axis_location = safe_list(surface_params.get("axis_location", []), 3)
    axis_location_rel = [
        (axis_location[i] - bbox_center[i]) / bbox_half[i]
        for i in range(3)
    ]

    curvature = node.get("curvature_stats", {})
    curvature_values = []
    for key in ["mean_curvature", "gaussian_curvature", "max_curvature", "min_curvature"]:
        stats = curvature.get(key, {})
        curvature_values.extend([
            signed_log1p(stats.get("min", 0.0)),
            signed_log1p(stats.get("max", 0.0)),
            signed_log1p(stats.get("mean", 0.0)),
        ])

    loops = node.get("ordered_loops", [])
    loop_count = len(loops)
    max_loop_edge_count = max([int(loop.get("edge_count", 0)) for loop in loops] or [0])
    coedges = []
    for loop in loops:
        coedges.extend(loop.get("coedges", []))
    seam_count = sum(1 for c in coedges if c.get("is_seam_on_face", False))
    degenerated_count = sum(1 for c in coedges if c.get("is_degenerated", False))
    reversed_count = sum(1 for c in coedges if c.get("is_reversed", False))

    signed_angles = [safe_float(e.get("signed_dihedral_angle_deg", 0.0)) for e in incident_edges]
    abs_angles = [safe_float(e.get("abs_dihedral_angle_deg", e.get("normal_angle_deg", 0.0))) for e in incident_edges]
    shared_lengths = [safe_float(e.get("shared_edge_total_length", 0.0)) for e in incident_edges]
    convex_count = sum(int(e.get("convex_edge_count", 0)) for e in incident_edges)
    concave_count = sum(int(e.get("concave_edge_count", 0)) for e in incident_edges)
    smooth_count = sum(int(e.get("smooth_edge_count", 0)) for e in incident_edges)
    unknown_count = sum(int(e.get("unknown_edge_count", 0)) for e in incident_edges)

    signed_min, signed_max, signed_mean = summarize_numbers(signed_angles)
    abs_min, abs_max, abs_mean = summarize_numbers(abs_angles)
    length_min, length_max, length_mean = summarize_numbers(shared_lengths)

    extra = [
        safe_log1p(face_bbox_size[0]),
        safe_log1p(face_bbox_size[1]),
        safe_log1p(face_bbox_size[2]),
        safe_log1p(safe_div(face_bbox_diag, bbox_diag)),
        centroid_rel[0],
        centroid_rel[1],
        centroid_rel[2],
        safe_log1p(surface_range.get("u_span", 0.0)),
        safe_log1p(surface_range.get("v_span", 0.0)),
        1.0 if surface_range.get("is_full_360_u", False) else 0.0,
        1.0 if surface_range.get("is_u_closed", False) else 0.0,
        1.0 if surface_range.get("is_v_closed", False) else 0.0,
        1.0 if surface_range.get("is_u_periodic", False) else 0.0,
        1.0 if surface_range.get("is_v_periodic", False) else 0.0,
        axis_location_rel[0],
        axis_location_rel[1],
        axis_location_rel[2],
        safe_log1p(safe_div(surface_params.get("height_estimate", 0.0), bbox_diag)),
        1.0 if surface_params.get("is_full_360", False) else 0.0,
        float(loop_count),
        float(max_loop_edge_count),
        float(seam_count),
        float(degenerated_count),
        float(reversed_count),
        signed_min / 180.0,
        signed_max / 180.0,
        signed_mean / 180.0,
        abs_min / 180.0,
        abs_max / 180.0,
        abs_mean / 180.0,
        safe_log1p(safe_div(length_min, bbox_diag)),
        safe_log1p(safe_div(length_max, bbox_diag)),
        safe_log1p(safe_div(length_mean, bbox_diag)),
        float(convex_count),
        float(concave_count),
        float(smooth_count),
        float(unknown_count),
    ] + curvature_values

    return extra


NODE_EXTRA_FEATURE_NAMES = [
    "face_bbox_size_x_log",
    "face_bbox_size_y_log",
    "face_bbox_size_z_log",
    "face_bbox_diag_rel_log",
    "centroid_rel_x",
    "centroid_rel_y",
    "centroid_rel_z",
    "surface_u_span_log",
    "surface_v_span_log",
    "surface_is_full_360_u",
    "surface_is_u_closed",
    "surface_is_v_closed",
    "surface_is_u_periodic",
    "surface_is_v_periodic",
    "axis_location_rel_x",
    "axis_location_rel_y",
    "axis_location_rel_z",
    "axis_height_rel_log",
    "axis_is_full_360",
    "ordered_loop_count",
    "ordered_loop_max_edge_count",
    "coedge_seam_count",
    "coedge_degenerated_count",
    "coedge_reversed_count",
    "incident_signed_dihedral_min",
    "incident_signed_dihedral_max",
    "incident_signed_dihedral_mean",
    "incident_abs_dihedral_min",
    "incident_abs_dihedral_max",
    "incident_abs_dihedral_mean",
    "incident_shared_length_rel_min_log",
    "incident_shared_length_rel_max_log",
    "incident_shared_length_rel_mean_log",
    "incident_convex_count",
    "incident_concave_count",
    "incident_smooth_count",
    "incident_unknown_convexity_count",
    "mean_curvature_min_signed_log",
    "mean_curvature_max_signed_log",
    "mean_curvature_mean_signed_log",
    "gaussian_curvature_min_signed_log",
    "gaussian_curvature_max_signed_log",
    "gaussian_curvature_mean_signed_log",
    "max_curvature_min_signed_log",
    "max_curvature_max_signed_log",
    "max_curvature_mean_signed_log",
    "min_curvature_min_signed_log",
    "min_curvature_max_signed_log",
    "min_curvature_mean_signed_log",
]


def build_edge_extra_features(edge, graph):
    bbox_diag = safe_float(graph["meta"].get("bbox_diag", 0.0), 0.0)
    convexity = edge.get("convexity", "unknown")
    shared_raw = edge.get("shared_edge_raw", [])
    degenerated_count = sum(1 for item in shared_raw if item.get("is_degenerated", False))
    closed_count = sum(1 for item in shared_raw if item.get("is_closed", False))
    raw_lengths = [safe_float(item.get("length", 0.0)) for item in shared_raw]
    raw_length_min, raw_length_max, raw_length_mean = summarize_numbers(raw_lengths)

    return [
        safe_float(edge.get("signed_dihedral_angle_deg", 0.0)) / 180.0,
        safe_float(edge.get("abs_dihedral_angle_deg", edge.get("normal_angle_deg", 0.0))) / 180.0,
        1.0 if convexity == "convex" else 0.0,
        1.0 if convexity == "concave" else 0.0,
        1.0 if convexity == "smooth_or_tangent" else 0.0,
        1.0 if convexity == "unknown" else 0.0,
        float(edge.get("convex_edge_count", 0)),
        float(edge.get("concave_edge_count", 0)),
        float(edge.get("smooth_edge_count", 0)),
        float(edge.get("unknown_edge_count", 0)),
        float(degenerated_count),
        float(closed_count),
        safe_log1p(safe_div(raw_length_min, bbox_diag)),
        safe_log1p(safe_div(raw_length_max, bbox_diag)),
        safe_log1p(safe_div(raw_length_mean, bbox_diag)),
    ]


EDGE_EXTRA_FEATURE_NAMES = [
    "signed_dihedral_angle",
    "abs_dihedral_angle",
    "convexity_is_convex",
    "convexity_is_concave",
    "convexity_is_smooth",
    "convexity_is_unknown",
    "convex_edge_count",
    "concave_edge_count",
    "smooth_edge_count",
    "unknown_edge_count",
    "shared_degenerated_edge_count",
    "shared_closed_edge_count",
    "shared_raw_length_rel_min_log",
    "shared_raw_length_rel_max_log",
    "shared_raw_length_rel_mean_log",
]


def build_augmented_features(graph):
    incident_context = build_incident_edge_context(graph)

    x = []
    for node in graph["nodes"]:
        face_id = int(node["face_id"])
        base_x = [safe_float(v) for v in node["x"]]
        extra_x = build_node_extra_features(node, graph, incident_context.get(face_id, []))
        x.append(base_x + extra_x)

    edge_attr = []
    for edge in graph["edges"]:
        base_edge_attr = [safe_float(v) for v in edge["edge_attr"]]
        extra_edge_attr = build_edge_extra_features(edge, graph)
        edge_attr.append(base_edge_attr + extra_edge_attr)

    return x, edge_attr


def build_training_sample(graph, annotation, sample_name):
    anno_faces_sorted = validate_annotation(graph, annotation)
    label_vocab = annotation["label_vocab"]
    graph_nodes_by_id = {int(node["face_id"]): node for node in graph["nodes"]}

    x, edge_attr = build_augmented_features(graph)
    edge_index = [
        [edge["src"] for edge in graph["edges"]],
        [edge["dst"] for edge in graph["edges"]],
    ]

    y_face = []
    feature_instance_id = []
    face_metadata = []

    for face_item in anno_faces_sorted:
        face_id = int(face_item["face_id"])
        label_name = face_item["label_name"]
        label_id = label_vocab[label_name]
        node = graph_nodes_by_id[face_id]

        y_face.append(label_id)
        feature_instance_id.append(int(face_item.get("feature_instance_id", -1)))

        face_metadata.append({
            "face_id": face_id,
            "label_name": label_name,
            "label_name_cn": face_item.get("label_name_cn", label_name),
            "surface_type": node.get("surface_type"),
            "surface_params_raw": node.get("surface_params_raw", {}),
            "area": node.get("area", 0.0),
            "boundary_length": node.get("boundary_length", 0.0),
            "mean_edge_length": node.get("mean_edge_length", 0.0),
            "wire_count": node.get("wire_count", 0),
            "inner_wire_count": node.get("inner_wire_count", 0),
            "adjacency_degree": node.get("adjacency_degree", 0),
            "bbox": node.get("bbox", {}),
            "centroid": node.get("centroid"),
            "uv_bounds": node.get("uv_bounds", {}),
            "surface_range": node.get("surface_range", {}),
            "curvature_stats": node.get("curvature_stats", {}),
            "ordered_loops": node.get("ordered_loops", []),
            "rel_area_to_total": node.get("rel_area_to_total", 0.0),
            "rel_area_to_mean_face": node.get("rel_area_to_mean_face", 0.0),
            "rel_boundary_to_bbox": node.get("rel_boundary_to_bbox", 0.0),
            "rel_mean_edge_to_bbox": node.get("rel_mean_edge_to_bbox", 0.0),
            "rel_area_to_neighbors": node.get("rel_area_to_neighbors", 0.0),
            "rel_boundary_to_neighbors": node.get("rel_boundary_to_neighbors", 0.0),
            "neighbor_angle_mean": node.get("neighbor_angle_mean", 0.0),
            "neighbor_angle_max": node.get("neighbor_angle_max", 0.0),
            "note": face_item.get("note", ""),
            "auto_scores": face_item.get("auto_scores", {}),
            "auto_reasons": face_item.get("auto_reasons", []),
        })

    class_count = Counter(y_face)

    sample = {
        "sample_name": sample_name,
        "task_name": annotation["task_name"],
        "meta": {
            "extractor_version": graph["meta"].get("extractor_version", "lesson_5_v1"),
            "sample_builder_version": "lesson_6_v1_build_training_sample",
            "num_faces": graph["meta"]["num_faces"],
            "num_topo_edges": graph["meta"]["num_topo_edges"],
            "num_graph_edges": len(graph["edges"]),
            "node_feature_dim": len(x[0]) if x else 0,
            "edge_feature_dim": len(edge_attr[0]) if edge_attr else 0,
            "base_node_feature_dim": graph["meta"]["node_feature_dim"],
            "base_edge_feature_dim": graph["meta"]["edge_feature_dim"],
            "node_extra_feature_names": NODE_EXTRA_FEATURE_NAMES,
            "edge_extra_feature_names": EDGE_EXTRA_FEATURE_NAMES,
            "surface_type_vocab": graph["meta"]["surface_type_vocab"],
            "curve_type_vocab": graph["meta"]["curve_type_vocab"],
            "bbox_diag": graph["meta"].get("bbox_diag", 0.0),
            "bbox_size": graph["meta"].get("bbox_size", [0.0, 0.0, 0.0]),
            "label_vocab": label_vocab,
            "label_count_summary": dict(class_count),
        },
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "y_face": y_face,
        "feature_instance_id": feature_instance_id,
        "face_metadata": face_metadata,
        "edge_metadata": graph.get("edges", []),
        "raw_edges": graph.get("raw_edges", []),
        "face_adjacency": graph.get("face_adjacency", {}),
        "face_to_edges": graph.get("face_to_edges", {}),
        "edge_to_faces": graph.get("edge_to_faces", {}),
    }

    return sample


def process_one_pair(graph_path):
    graph_file_name = os.path.basename(graph_path)
    base_name = graph_file_name.replace("_graph.json", "")

    annotation_path = os.path.join(ANNOTATION_DIR, f"{base_name}_annotation.json")
    sample_path = os.path.join(SAMPLE_DIR, f"{base_name}_sample.json")

    if not os.path.exists(annotation_path):
        print(f"[跳过] 找不到标注文件: {annotation_path}")
        return

    graph = load_json(graph_path)
    annotation = load_json(annotation_path)
    sample = build_training_sample(graph, annotation, base_name)
    save_json(sample, sample_path)


def main():
    ensure_dir(SAMPLE_DIR)

    graph_files = find_graph_files(GRAPH_DIR)
    if len(graph_files) == 0:
        raise RuntimeError(f"在目录 {GRAPH_DIR} 下没有找到任何 *_graph.json")

    for graph_path in graph_files:
        process_one_pair(graph_path)

    print("\n全部 v1 训练样本构建完成。")


if __name__ == "__main__":
    main()
