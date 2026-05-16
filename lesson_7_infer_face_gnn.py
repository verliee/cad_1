import argparse
import json
import os
from glob import glob

import torch

import lesson_7_train_face_gnn as train_impl
from lesson_8_make_feature import (
    build_postprocess_report,
    face_labels_from_prediction_report,
    save_json as save_postprocess_json,
)

MODEL_DIR = "runs/lesson7_face_gnn"
MODEL_NAME = "best_face_gnn.pt"
DEFAULT_SAMPLE_PATH = "data/samples/part_0048_sample.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"saved: {path}")


def normalize_edge_index(edge_index):
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[0] == 2:
        return edge_index_tensor
    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[1] == 2:
        return edge_index_tensor.t().contiguous()
    raise ValueError(f"invalid edge_index shape: {tuple(edge_index_tensor.shape)}")


def build_id_to_label_name(label_vocab):
    return {int(idx): name for name, idx in label_vocab.items()}


def resolve_sample_path(sample_path, sample_dir):
    if sample_path:
        return sample_path
    if os.path.exists(DEFAULT_SAMPLE_PATH):
        return DEFAULT_SAMPLE_PATH
    candidates = sorted(glob(os.path.join(sample_dir, "*_sample.json")))
    if candidates:
        return candidates[0]
    raise RuntimeError(f"no sample json found. Provide --sample or put *_sample.json under {sample_dir}")


def load_norm_stats(model_dir):
    norm_stats_path = os.path.join(model_dir, "feature_norm_stats.json")
    if not os.path.exists(norm_stats_path):
        return None
    data = load_json(norm_stats_path)
    return {
        "x_mean": torch.tensor(data["x_mean"], dtype=torch.float32),
        "x_std": torch.tensor(data["x_std"], dtype=torch.float32),
        "edge_mean": torch.tensor(data["edge_mean"], dtype=torch.float32),
        "edge_std": torch.tensor(data["edge_std"], dtype=torch.float32),
    }


def prepare_tensors(sample, config, device, model_dir):
    feature_mode = config.get("feature_mode", train_impl.FEATURE_MODE_RAW)
    x = torch.tensor(sample["x"], dtype=torch.float32)
    x = train_impl.transform_node_features(x, feature_mode)
    edge_index = normalize_edge_index(sample["edge_index"])
    edge_attr = torch.tensor(sample["edge_attr"], dtype=torch.float32)

    if config.get("use_feature_normalization", False):
        norm_stats = load_norm_stats(model_dir)
        if norm_stats is not None:
            x = train_impl.apply_tensor_norm(x, norm_stats["x_mean"], norm_stats["x_std"])
            edge_attr = train_impl.apply_tensor_norm(edge_attr, norm_stats["edge_mean"], norm_stats["edge_std"])

    return x.to(device), edge_index.to(device), edge_attr.to(device), feature_mode


def build_model(config, device):
    model = train_impl.FaceGNNClassifier(
        in_dim=config["node_feature_dim"],
        edge_dim=config["edge_feature_dim"],
        hidden_dim=config["hidden_dim"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    ).to(device)
    return model


def load_model_weights(model, model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return "checkpoint"
    model.load_state_dict(checkpoint)
    return "state_dict"


def run_inference(sample_path, model_dir, model_path):
    meta_path = os.path.join(model_dir, "training_meta.json")
    filter_config_path = os.path.join(model_dir, "decision_filter_config.json")

    meta = load_json(meta_path)
    config = meta["config"]
    label_vocab = meta["label_vocab"]
    id_to_label_name = build_id_to_label_name(label_vocab)

    sample = load_json(sample_path)
    node_dim = len(sample.get("x", [[]])[0]) if sample.get("x") else 0
    edge_dim = len(sample.get("edge_attr", [[]])[0]) if sample.get("edge_attr") else 0
    if node_dim != int(config["node_feature_dim"]):
        raise RuntimeError(f"sample node_feature_dim={node_dim}, model expects {config['node_feature_dim']}")
    if edge_dim != int(config["edge_feature_dim"]):
        raise RuntimeError(f"sample edge_feature_dim={edge_dim}, model expects {config['edge_feature_dim']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    model_format = load_model_weights(model, model_path, device)
    model.eval()

    x, edge_index, edge_attr, feature_mode = prepare_tensors(sample, config, device, model_dir)
    filter_config = load_json(filter_config_path) if os.path.exists(filter_config_path) else None

    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        probs = torch.softmax(logits, dim=1)
        raw_preds = logits.argmax(dim=1)
        preds = train_impl.apply_feature_decision_filter(logits, label_vocab, filter_config=filter_config)

    raw_preds_cpu = raw_preds.cpu().tolist()
    preds_cpu = preds.cpu().tolist()
    probs_cpu = probs.cpu().tolist()
    y_true_cpu = sample.get("y_face")

    results = {
        "sample_name": sample.get("sample_name"),
        "sample_path": sample_path,
        "model_path": model_path,
        "model_format": model_format,
        "feature_mode": feature_mode,
        "label_vocab": label_vocab,
        "decision_filter_config_path": filter_config_path if os.path.exists(filter_config_path) else None,
        "decision_filter_config": filter_config,
        "predictions": [],
    }

    for i, face_meta in enumerate(sample.get("face_metadata", [])):
        pred_id = int(preds_cpu[i])
        pred_name = id_to_label_name[pred_id]
        raw_pred_id = int(raw_preds_cpu[i])
        raw_pred_name = id_to_label_name[raw_pred_id]
        prob_vector = probs_cpu[i]
        final_confidence = float(prob_vector[pred_id])
        raw_confidence = float(prob_vector[raw_pred_id])
        item = {
            "face_id": int(face_meta.get("face_id", i)),
            "pred_label_id": pred_id,
            "pred_label_name": pred_name,
            "confidence": final_confidence,
            "raw_pred_label_id": raw_pred_id,
            "raw_pred_label_name": raw_pred_name,
            "raw_confidence": raw_confidence,
            "raw_max_probability": float(max(prob_vector)),
            "decision_filter_changed": bool(pred_id != raw_pred_id),
            "probabilities": {
                id_to_label_name[class_id]: float(prob)
                for class_id, prob in enumerate(prob_vector)
                if class_id in id_to_label_name
            },
            "surface_type": face_meta.get("surface_type"),
            "surface_params_raw": face_meta.get("surface_params_raw", {}),
            "area": face_meta.get("area", 0.0),
            "boundary_length": face_meta.get("boundary_length", 0.0),
            "mean_edge_length": face_meta.get("mean_edge_length", 0.0),
            "wire_count": face_meta.get("wire_count", 0),
            "inner_wire_count": face_meta.get("inner_wire_count", 0),
            "adjacency_degree": face_meta.get("adjacency_degree", 0),
            "sample_point": face_meta.get("sample_point", face_meta.get("centroid")),
            "note": face_meta.get("note", ""),
        }
        if y_true_cpu is not None and i < len(y_true_cpu):
            true_id = int(y_true_cpu[i])
            item["true_label_id"] = true_id
            item["true_label_name"] = id_to_label_name.get(true_id, str(true_id))
        results["predictions"].append(item)

    if y_true_cpu is not None and len(y_true_cpu) == len(preds_cpu):
        filtered_correct = sum(int(p) == int(t) for p, t in zip(preds_cpu, y_true_cpu))
        raw_correct = sum(int(p) == int(t) for p, t in zip(raw_preds_cpu, y_true_cpu))
        total = len(y_true_cpu)
        results["metrics"] = {
            "face_accuracy": filtered_correct / total if total else 0.0,
            "filtered_face_accuracy": filtered_correct / total if total else 0.0,
            "raw_face_accuracy": raw_correct / total if total else 0.0,
            "correct_faces": filtered_correct,
            "filtered_correct_faces": filtered_correct,
            "raw_correct_faces": raw_correct,
            "total_faces": total,
        }

    return sample, results


def parse_args():
    parser = argparse.ArgumentParser(description="Infer face labels and build feature-instance delete decisions.")
    parser.add_argument("--sample", help="Path to a *_sample.json file.")
    parser.add_argument("--sample-dir", default="data/samples", help="Default directory searched when --sample is omitted.")
    parser.add_argument("--model-dir", default=MODEL_DIR, help="Directory containing best_face_gnn.pt and training_meta.json.")
    parser.add_argument("--model", help="Model path. Defaults to <model-dir>/best_face_gnn.pt.")
    parser.add_argument("--output", help="Prediction JSON output path.")
    parser.add_argument("--feature-output", help="Feature instance report output path.")
    parser.add_argument("--no-postprocess", action="store_true", help="Only write face predictions; skip instance grouping and delete decisions.")
    parser.add_argument("--decision-config", help="Optional JSON file overriding postprocess delete decision thresholds.")
    return parser.parse_args()


def main():
    args = parse_args()
    sample_path = resolve_sample_path(args.sample, args.sample_dir)
    model_path = args.model or os.path.join(args.model_dir, MODEL_NAME)

    sample, results = run_inference(sample_path, args.model_dir, model_path)

    output = args.output
    if output is None:
        sample_name = sample.get("sample_name") or os.path.basename(sample_path).replace("_sample.json", "")
        output = os.path.join(args.model_dir, f"{sample_name}_pred.json")
    save_json(results, output)

    if "metrics" in results:
        metrics = results["metrics"]
        print(f"face_accuracy: {metrics['correct_faces']}/{metrics['total_faces']} = {metrics['face_accuracy']:.2%}")

    if not args.no_postprocess:
        config = load_json(args.decision_config) if args.decision_config else None
        face_labels = face_labels_from_prediction_report(results)
        feature_report = build_postprocess_report(sample, face_labels, config=config, source_path=output)
        feature_output = args.feature_output
        if feature_output is None:
            sample_name = sample.get("sample_name") or os.path.basename(sample_path).replace("_sample.json", "")
            feature_output = os.path.join(args.model_dir, f"{sample_name}_features.json")
        save_postprocess_json(feature_report, feature_output)
        print(f"saved: {feature_output}")
        print(json.dumps(feature_report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
