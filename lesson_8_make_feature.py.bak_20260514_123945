import argparse
import json
import math
import os
from collections import Counter, deque
from glob import glob

FEATURE_LABELS = {"hole", "fillet", "chamfer"}
DEFAULT_CONFIG = {
    # chamfer/fillet are relative-size features in this project: delete all
    # detected instances by default. Hole deletion is controlled by absolute
    # diameter below.
    "delete_all_chamfer_and_fillet": True,
    "hole_delete_max_diameter_abs": 5.0,
    "min_confidence_delete": 0.60,
    "min_confidence_manual_review": 0.45,
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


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


def merge_config(config):
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    if not config:
        return merged
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def normalize_face_adjacency(sample):
    raw = sample.get("face_adjacency")
    if isinstance(raw, dict) and raw:
        return {int(k): sorted({int(x) for x in v}) for k, v in raw.items()}

    num_faces = len(sample.get("face_metadata", []))
    adjacency = {i: set() for i in range(num_faces)}
    edge_index = sample.get("edge_index", [])
    if len(edge_index) == 2:
        srcs, dsts = edge_index
        for src, dst in zip(srcs, dsts):
            src = int(src)
            dst = int(dst)
            adjacency.setdefault(src, set()).add(dst)
            adjacency.setdefault(dst, set()).add(src)
    else:
        for pair in edge_index:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            src = int(pair[0])
            dst = int(pair[1])
            adjacency.setdefault(src, set()).add(dst)
            adjacency.setdefault(dst, set()).add(src)
    return {fid: sorted(neis) for fid, neis in adjacency.items()}


def build_id_to_label_name(label_vocab):
    return {int(idx): str(name) for name, idx in label_vocab.items()}


def face_labels_from_sample(sample):
    id_to_label = build_id_to_label_name(sample.get("meta", {}).get("label_vocab", {}))
    labels = {}
    y_face = sample.get("y_face", [])
    for idx, face_meta in enumerate(sample.get("face_metadata", [])):
        face_id = int(face_meta.get("face_id", idx))
        label_name = face_meta.get("label_name")
        if idx < len(y_face):
            label_name = id_to_label.get(int(y_face[idx]), label_name)
        labels[face_id] = {
            "face_id": face_id,
            "label_name": label_name or "background",
            "confidence": 1.0,
            "source": "sample_y_face",
        }
    return labels


def face_labels_from_prediction_report(prediction_report):
    labels = {}
    for item in prediction_report.get("predictions", []):
        face_id = int(item["face_id"])
        labels[face_id] = {
            "face_id": face_id,
            "label_name": item.get("pred_label_name", item.get("label_name", "background")),
            "confidence": safe_float(item.get("confidence", 0.0)),
            "source": "model_prediction",
        }
    return labels


def group_feature_instances(face_labels, face_adjacency, feature_labels=None):
    feature_labels = set(feature_labels or FEATURE_LABELS)
    visited = set()
    instances = []

    for face_id in sorted(face_labels.keys()):
        label = face_labels[face_id].get("label_name", "background")
        if label not in feature_labels or face_id in visited:
            continue

        q = deque([face_id])
        visited.add(face_id)
        component = []

        while q:
            cur = q.popleft()
            component.append(cur)
            for nei in face_adjacency.get(cur, []):
                if nei in visited:
                    continue
                if face_labels.get(nei, {}).get("label_name") != label:
                    continue
                visited.add(nei)
                q.append(nei)

        instances.append({
            "instance_id": len(instances),
            "feature_type": label,
            "face_ids": sorted(component),
        })

    return instances


def vector_mean(vectors):
    vectors = [v for v in vectors if isinstance(v, list) and len(v) == 3]
    if not vectors:
        return None
    return [sum(v[i] for v in vectors) / len(vectors) for i in range(3)]


def estimate_hole_diameter(metas):
    diameters = []
    for meta in metas:
        params = meta.get("surface_params_raw", {}) or {}
        radius = safe_float(params.get("radius"), None)
        if radius is not None and radius > 0.0:
            diameters.append(radius * 2.0)
    if not diameters:
        return None
    return min(diameters)


def summarize_instance(instance, sample, face_labels, total_area):
    face_meta_by_id = {
        int(item.get("face_id", idx)): item
        for idx, item in enumerate(sample.get("face_metadata", []))
    }
    face_ids = instance["face_ids"]
    metas = [face_meta_by_id.get(fid, {}) for fid in face_ids]
    areas = [safe_float(meta.get("area", 0.0)) for meta in metas]
    confidences = [safe_float(face_labels.get(fid, {}).get("confidence", 0.0)) for fid in face_ids]
    surface_counter = Counter(str(meta.get("surface_type", "Unknown")) for meta in metas)
    sample_points = [meta.get("sample_point", meta.get("centroid")) for meta in metas]

    area = sum(areas)
    confidence_min = min(confidences) if confidences else 0.0
    confidence_mean = sum(confidences) / len(confidences) if confidences else 0.0
    estimated_diameter = estimate_hole_diameter(metas) if instance["feature_type"] == "hole" else None

    result = dict(instance)
    result.update({
        "face_count": len(face_ids),
        "area": area,
        "rel_area_to_model": area / max(total_area, 1e-12),
        "estimated_diameter_abs": estimated_diameter,
        "confidence_min": confidence_min,
        "confidence_mean": confidence_mean,
        "surface_type_summary": dict(surface_counter),
        "center_point_estimate": vector_mean(sample_points),
    })
    return result


def decide_instance(instance, config):
    feature_type = instance["feature_type"]
    confidence_min = safe_float(instance.get("confidence_min", 0.0))
    min_review_conf = safe_float(config.get("min_confidence_manual_review", 0.45))

    reasons = []
    if confidence_min < min_review_conf:
        reasons.append("low minimum face confidence")
        return "keep", reasons

    if feature_type in {"chamfer", "fillet"} and config.get("delete_all_chamfer_and_fillet", True):
        reasons.append("chamfer/fillet use relative-size policy: delete every detected instance")
        return "delete", reasons

    if feature_type == "hole":
        max_diameter = safe_float(config.get("hole_delete_max_diameter_abs", 5.0), 5.0)
        diameter = instance.get("estimated_diameter_abs")
        if diameter is None:
            reasons.append("hole diameter is unavailable; keep for manual review")
            return "manual_review", reasons
        diameter = safe_float(diameter)
        reasons.append(f"hole estimated diameter={diameter:.6g}; delete threshold is <= {max_diameter:.6g}")
        if diameter <= max_diameter:
            return "delete", reasons
        return "keep", reasons

    reasons.append("unsupported feature type")
    return "keep", reasons


def operation_template(instance):
    feature_type = instance["feature_type"]
    if feature_type == "hole":
        op_type = "remove_hole_faces_and_cap_opening"
    elif feature_type == "fillet":
        op_type = "suppress_fillet_transition_faces_and_extend_neighbors"
    elif feature_type == "chamfer":
        op_type = "suppress_chamfer_faces_and_extend_neighbors"
    else:
        op_type = "unsupported"
    return {
        "operation_type": op_type,
        "status": "planned_only",
        "input_face_ids": instance["face_ids"],
        "note": "Geometry editing is intentionally not executed here; this is the operation plan for the CAD repair stage.",
    }


def build_postprocess_report(sample, face_labels, config=None, source_path=None):
    config = merge_config(config)
    face_adjacency = normalize_face_adjacency(sample)
    total_area = sum(safe_float(item.get("area", 0.0)) for item in sample.get("face_metadata", []))

    instances = group_feature_instances(face_labels, face_adjacency)
    summarized = []
    decision_counter = Counter()
    type_counter = Counter()

    for instance in instances:
        item = summarize_instance(instance, sample, face_labels, total_area)
        decision, reasons = decide_instance(item, config)
        item["delete_decision"] = decision
        item["decision_reasons"] = reasons
        item["operation_plan"] = operation_template(item)
        summarized.append(item)
        decision_counter[decision] += 1
        type_counter[item["feature_type"]] += 1

    return {
        "sample_name": sample.get("sample_name"),
        "source_path": source_path,
        "task_name": "feature_instance_grouping_and_delete_decision",
        "supported_feature_types": sorted(FEATURE_LABELS),
        "config": config,
        "summary": {
            "num_faces": len(sample.get("face_metadata", [])),
            "num_feature_instances": len(summarized),
            "feature_type_count": dict(type_counter),
            "delete_decision_count": dict(decision_counter),
            "total_face_area": total_area,
        },
        "feature_instances": summarized,
    }


def infer_sample_path_from_prediction(prediction_report, sample_dir):
    sample_name = prediction_report.get("sample_name")
    if not sample_name:
        return None
    candidates = [
        os.path.join(sample_dir, f"{sample_name}_sample.json"),
        os.path.join(sample_dir, f"{sample_name}.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    matches = glob(os.path.join(sample_dir, f"*{sample_name}*_sample.json"))
    return sorted(matches)[0] if matches else None


def parse_args():
    parser = argparse.ArgumentParser(description="Group face labels into feature instances and produce delete decisions.")
    parser.add_argument("--sample", help="Input *_sample.json. Required unless --prediction can be mapped to --sample-dir.")
    parser.add_argument("--prediction", help="Prediction JSON produced by lesson_7_infer_face_gnn.py.")
    parser.add_argument("--sample-dir", default="data/samples", help="Directory used to locate samples from prediction sample_name.")
    parser.add_argument("--config", help="Optional JSON file overriding delete decision thresholds.")
    parser.add_argument("--output", help="Output JSON path. Defaults to runs/feature_postprocess/<sample>_features.json.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_json(args.config) if args.config else None
    prediction_report = load_json(args.prediction) if args.prediction else None

    sample_path = args.sample
    if sample_path is None and prediction_report is not None:
        sample_path = infer_sample_path_from_prediction(prediction_report, args.sample_dir)
    if sample_path is None:
        raise RuntimeError("Please provide --sample, or provide --prediction with a matching sample in --sample-dir.")

    sample = load_json(sample_path)
    if prediction_report is not None:
        face_labels = face_labels_from_prediction_report(prediction_report)
        source_path = args.prediction
    else:
        face_labels = face_labels_from_sample(sample)
        source_path = sample_path

    report = build_postprocess_report(sample, face_labels, config=config, source_path=source_path)
    output = args.output
    if output is None:
        sample_name = sample.get("sample_name") or os.path.basename(sample_path).replace("_sample.json", "")
        output = os.path.join("runs", "feature_postprocess", f"{sample_name}_features.json")
    save_json(report, output)
    print(f"saved: {output}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()




