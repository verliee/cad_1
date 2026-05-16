import argparse
import importlib.util
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout

from lesson_7_infer_face_gnn import run_inference, save_json as save_prediction_json
from lesson_8_make_feature import (
    build_postprocess_report,
    face_labels_from_prediction_report,
    face_labels_from_sample,
    save_json,
)
from lesson_9_defeature import run_defeaturing
from lesson_10_validate_defeaturing import build_validation_report

GRAPH_DIR = "data/graphs"
ANNOTATION_DIR = "data/annotations"
SAMPLE_DIR = "data/samples"
RUN_DIR = "runs/defeature_pipeline"
MODEL_DIR = "runs/lesson7_face_gnn"
MODEL_NAME = "best_face_gnn.pt"


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def silent_call(func, *args, **kwargs):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        return func(*args, **kwargs)


def base_name_from_step(step_path):
    return os.path.splitext(os.path.basename(step_path))[0]


def configure_modules(lesson5, lesson6_auto, lesson6_build):
    lesson5.GRAPH_DIR = GRAPH_DIR
    lesson6_auto.GRAPH_DIR = GRAPH_DIR
    lesson6_auto.ANNOTATION_DIR = ANNOTATION_DIR
    lesson6_auto.OVERWRITE = True
    lesson6_build.GRAPH_DIR = GRAPH_DIR
    lesson6_build.ANNOTATION_DIR = ANNOTATION_DIR
    lesson6_build.SAMPLE_DIR = SAMPLE_DIR


def build_sample_from_step(step_path):
    lesson5 = load_module_from_path("lesson5_pipeline", "lesson_5.py")
    lesson6_auto = load_module_from_path("lesson6_auto_pipeline", "lesson_6_auto.py")
    lesson6_build = load_module_from_path("lesson6_build_pipeline", "lesson_6_build_training_sample.py")
    configure_modules(lesson5, lesson6_auto, lesson6_build)

    ensure_dir(GRAPH_DIR)
    ensure_dir(ANNOTATION_DIR)
    ensure_dir(SAMPLE_DIR)

    graph_result = silent_call(lesson5.process_one_step, step_path)
    graph_path = graph_result["graph_file"]
    silent_call(lesson6_auto.process_one_graph, graph_path)
    silent_call(lesson6_build.process_one_pair, graph_path)

    base_name = base_name_from_step(step_path)
    annotation_path = os.path.join(ANNOTATION_DIR, f"{base_name}_annotation.json")
    sample_path = os.path.join(SAMPLE_DIR, f"{base_name}_sample.json")
    if not os.path.exists(sample_path):
        raise RuntimeError(f"sample was not generated: {sample_path}")
    return graph_path, annotation_path, sample_path


def model_is_compatible(sample_path, model_dir):
    meta_path = os.path.join(model_dir, "training_meta.json")
    model_path = os.path.join(model_dir, MODEL_NAME)
    if not os.path.exists(meta_path) or not os.path.exists(model_path):
        return False, "model files are missing"
    meta = load_json(meta_path)
    sample = load_json(sample_path)
    node_dim = len(sample.get("x", [[]])[0]) if sample.get("x") else 0
    edge_dim = len(sample.get("edge_attr", [[]])[0]) if sample.get("edge_attr") else 0
    config = meta.get("config", {})
    if int(config.get("node_feature_dim", -1)) != node_dim:
        return False, f"node_feature_dim mismatch: sample={node_dim}, model={config.get('node_feature_dim')}"
    if int(config.get("edge_feature_dim", -1)) != edge_dim:
        return False, f"edge_feature_dim mismatch: sample={edge_dim}, model={config.get('edge_feature_dim')}"
    return True, "ok"


def build_feature_report(sample_path, model_dir, pred_output, feature_output, force_auto_labels=False, decision_config=None):
    sample = load_json(sample_path)
    compatible, reason = model_is_compatible(sample_path, model_dir)
    if compatible and not force_auto_labels:
        model_path = os.path.join(model_dir, MODEL_NAME)
        _, prediction_report = run_inference(sample_path, model_dir, model_path)
        save_prediction_json(prediction_report, pred_output)
        face_labels = face_labels_from_prediction_report(prediction_report)
        source = pred_output
        mode = "model_prediction"
    else:
        prediction_report = {
            "sample_name": sample.get("sample_name"),
            "sample_path": sample_path,
            "mode": "auto_annotation_fallback",
            "fallback_reason": reason,
            "predictions": [],
        }
        for item in sample.get("face_metadata", []):
            prediction_report["predictions"].append({
                "face_id": item.get("face_id"),
                "pred_label_name": item.get("label_name", "background"),
                "confidence": 1.0,
                "surface_type": item.get("surface_type"),
                "area": item.get("area", 0.0),
            })
        save_prediction_json(prediction_report, pred_output)
        face_labels = face_labels_from_sample(sample)
        source = sample_path
        mode = "auto_annotation_fallback"

    config = load_json(decision_config) if decision_config else None
    feature_report = build_postprocess_report(sample, face_labels, config=config, source_path=source)
    feature_report["recognition_mode"] = mode
    save_json(feature_report, feature_output)
    return feature_report


def parse_args():
    parser = argparse.ArgumentParser(description="Full CAD defeaturing pipeline for hole/fillet/chamfer.")
    parser.add_argument("step", help="Input STEP file.")
    parser.add_argument("--model-dir", default=MODEL_DIR, help="Model directory containing training_meta.json and best_face_gnn.pt.")
    parser.add_argument("--run-dir", default=RUN_DIR, help="Directory for reports and output STEP files.")
    parser.add_argument("--output-step", help="Output defeatured STEP path.")
    parser.add_argument("--decision-config", help="Optional postprocess threshold JSON.")
    parser.add_argument("--decisions", default="delete", help="Decisions executed by geometry stage. Default: delete")
    parser.add_argument("--auto-labels-only", action="store_true", help="Skip model inference and use auto annotation labels.")
    parser.add_argument("--no-geometry", action="store_true", help="Stop after feature report; do not write defeatured STEP.")
    parser.add_argument("--dry-run", action="store_true", help="Plan geometry deletion but copy original STEP instead of modifying geometry.")
    parser.add_argument("--no-validation", action="store_true", help="Skip geometry validation report after writing STEP.")
    parser.add_argument("--max-volume-rel-error", type=float, default=0.05, help="Validation target for volume relative error. Default: 0.05")
    return parser.parse_args()


def main():
    args = parse_args()
    step_path = os.path.abspath(args.step)
    base_name = base_name_from_step(step_path)
    ensure_dir(args.run_dir)

    graph_path, annotation_path, sample_path = build_sample_from_step(step_path)

    pred_output = os.path.join(args.run_dir, f"{base_name}_pred.json")
    feature_output = os.path.join(args.run_dir, f"{base_name}_features.json")
    feature_report = build_feature_report(
        sample_path=sample_path,
        model_dir=args.model_dir,
        pred_output=pred_output,
        feature_output=feature_output,
        force_auto_labels=args.auto_labels_only,
        decision_config=args.decision_config,
    )

    output_step = args.output_step or os.path.join(args.run_dir, f"{base_name}_defeatured.step")
    log_path = os.path.join(args.run_dir, f"{base_name}_defeature_log.json")
    validation_path = os.path.join(args.run_dir, f"{base_name}_validation.json")
    defeature_log = None
    validation_report = None

    if not args.no_geometry:
        decisions = {x.strip() for x in args.decisions.split(",") if x.strip()}
        defeature_log = run_defeaturing(
            step_path=step_path,
            feature_report_path=feature_output,
            output_step_path=output_step,
            log_path=log_path,
            decisions=decisions,
            dry_run=args.dry_run,
        )
        if not args.no_validation:
            validation_report = build_validation_report(
                original_step=step_path,
                defeatured_step=output_step,
                feature_report_path=feature_output,
                max_volume_rel_error=args.max_volume_rel_error,
            )
            save_json(validation_report, validation_path)

    summary = {
        "step_path": step_path,
        "graph_path": graph_path,
        "annotation_path": annotation_path,
        "sample_path": sample_path,
        "prediction_path": pred_output,
        "feature_report_path": feature_output,
        "output_step_path": output_step if not args.no_geometry else None,
        "defeature_log_path": log_path if not args.no_geometry else None,
        "validation_report_path": validation_path if validation_report else None,
        "feature_summary": feature_report.get("summary", {}),
        "geometry_status": defeature_log.get("status") if defeature_log else "skipped",
        "validation_status": validation_report.get("status") if validation_report else "skipped",
    }
    summary_path = os.path.join(args.run_dir, f"{base_name}_pipeline_summary.json")
    save_json(summary, summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
