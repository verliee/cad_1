import json
import os
from glob import glob
from collections import Counter

GRAPH_DIR = "data/graphs"
ANNOTATION_DIR = "data/annotations"
SAMPLE_DIR = "data/samples"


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


def validate_annotation(graph, annotation):
    graph_num_faces = graph["meta"]["num_faces"]
    anno_faces = annotation["faces"]
    label_vocab = annotation["label_vocab"]

    if len(anno_faces) != graph_num_faces:
        raise ValueError(
            f"标注 face 数量不对：graph 有 {graph_num_faces} 个 face，annotation 有 {len(anno_faces)} 个 face"
        )

    anno_faces_sorted = sorted(anno_faces, key=lambda x: x["face_id"])

    for expected_face_id, face_item in enumerate(anno_faces_sorted):
        real_face_id = face_item["face_id"]
        if real_face_id != expected_face_id:
            raise ValueError(
                f"face_id 不连续或不匹配：期望 {expected_face_id}，实际 {real_face_id}"
            )

        label_name = face_item["label_name"]
        if label_name not in label_vocab:
            raise ValueError(
                f"face_id={real_face_id} 的 label_name='{label_name}' 不在 label_vocab 里"
            )

    return anno_faces_sorted


def build_training_sample(graph, annotation, sample_name):
    anno_faces_sorted = validate_annotation(graph, annotation)
    label_vocab = annotation["label_vocab"]

    x = [node["x"] for node in graph["nodes"]]
    edge_index = [
        [edge["src"] for edge in graph["edges"]],
        [edge["dst"] for edge in graph["edges"]],
    ]
    edge_attr = [edge["edge_attr"] for edge in graph["edges"]]

    y_face = []
    feature_instance_id = []
    face_metadata = []

    for face_item in anno_faces_sorted:
        label_name = face_item["label_name"]
        label_id = label_vocab[label_name]

        y_face.append(label_id)
        feature_instance_id.append(int(face_item["feature_instance_id"]))

        face_metadata.append({
            "face_id": face_item["face_id"],
            "label_name": label_name,
            "surface_type": face_item["surface_type"],
            "surface_params_raw": face_item.get("surface_params_raw", {}),
            "area": face_item["area"],
            "boundary_length": face_item["boundary_length"],
            "mean_edge_length": face_item.get("mean_edge_length", 0.0),
            "wire_count": face_item["wire_count"],
            "inner_wire_count": face_item["inner_wire_count"],
            "adjacency_degree": face_item["adjacency_degree"],
            "rel_area_to_total": face_item.get("rel_area_to_total", 0.0),
            "rel_area_to_mean_face": face_item.get("rel_area_to_mean_face", 0.0),
            "rel_boundary_to_bbox": face_item.get("rel_boundary_to_bbox", 0.0),
            "rel_mean_edge_to_bbox": face_item.get("rel_mean_edge_to_bbox", 0.0),
            "rel_area_to_neighbors": face_item.get("rel_area_to_neighbors", 0.0),
            "rel_boundary_to_neighbors": face_item.get("rel_boundary_to_neighbors", 0.0),
            "neighbor_angle_mean": face_item.get("neighbor_angle_mean", 0.0),
            "neighbor_angle_max": face_item.get("neighbor_angle_max", 0.0),
            "note": face_item.get("note", ""),
        })

    class_count = Counter(y_face)

    sample = {
        "sample_name": sample_name,
        "task_name": annotation["task_name"],
        "meta": {
            "num_faces": graph["meta"]["num_faces"],
            "num_topo_edges": graph["meta"]["num_topo_edges"],
            "num_graph_edges": len(graph["edges"]),
            "node_feature_dim": graph["meta"]["node_feature_dim"],
            "edge_feature_dim": graph["meta"]["edge_feature_dim"],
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
        raise RuntimeError(f"在目录 {GRAPH_DIR} 下没有找到任何 *_graph.json 文件")

    for graph_path in graph_files:
        process_one_pair(graph_path)

    print("\n全部训练样本构建完成。")


if __name__ == "__main__":
    main()
