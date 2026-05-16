import argparse
import importlib.util
import io
import json
import math
import os
import random
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from glob import glob


STEP_DIR = "data/step"
GRAPH_DIR = "data/graphs_v1"
ANNOTATION_DIR = "data/annotations_v1"
SAMPLE_DIR = "data/samples_v1"
SPLIT_DIR = "data/splits_v1"

LESSON5_PATH = "lesson_5_v1.py"
LESSON6_AUTO_PATH = "lesson_6_auto_v1.py"
LESSON6_BUILD_PATH = "lesson_6_v1_build_training_sample.py"
LESSON7_TRAIN_PATH = "lesson_7_train_face_gnn_v1.py"

STEP_PATTERNS = ["*.step", "*.stp", "*.STEP", "*.STP"]
TRAIN_RATIO = 0.75
VAL_RATIO_FROM_REMAINDER = 0.5
SPLIT_SEED = 42

SUMMARY_PATH = os.path.join(SAMPLE_DIR, "batch_step_to_sample_summary_v1.json")
TRAIN_TXT_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT_PATH = os.path.join(SPLIT_DIR, "test.txt")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json_quiet(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_lines_quiet(lines, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line).strip() + "\n")


def load_existing_split(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_step_files(step_dir: str, limit=None):
    files = []
    for pattern in STEP_PATTERNS:
        files.extend(glob(os.path.join(step_dir, pattern)))
    files = sorted(set(files))
    if limit is not None:
        files = files[:max(0, int(limit))]
    if len(files) == 0:
        raise RuntimeError(f"在目录 {step_dir} 下没有找到任何 STEP 文件")
    return files


def base_name_from_step(step_path: str):
    return os.path.splitext(os.path.basename(step_path))[0]


def silent_call(func, *args, **kwargs):
    fake_out = io.StringIO()
    with redirect_stdout(fake_out), redirect_stderr(fake_out):
        return func(*args, **kwargs)


def progress(message: str):
    print(message, flush=True)


def split_sample_names(sample_names, train_ratio=0.75, val_ratio_from_remainder=0.5, seed=42):
    names = sorted(set(sample_names))
    if len(names) == 0:
        raise RuntimeError("没有成功生成任何 sample，无法创建数据划分")

    rng = random.Random(seed)
    rng.shuffle(names)

    if len(names) == 1:
        return names[:], [], []
    if len(names) == 2:
        return sorted(names[:1]), sorted(names[1:]), []

    train_count = int(math.floor(len(names) * train_ratio))
    train_count = max(1, min(train_count, len(names) - 2))

    remainder = names[train_count:]
    val_count = int(round(len(remainder) * val_ratio_from_remainder))
    val_count = max(1, min(val_count, len(remainder) - 1))

    train_names = sorted(names[:train_count])
    val_names = sorted(remainder[:val_count])
    test_names = sorted(remainder[val_count:])
    return train_names, val_names, test_names


def step_to_graph(lesson5_module, step_path: str):
    base_name = base_name_from_step(step_path)

    if hasattr(lesson5_module, "GRAPH_DIR"):
        lesson5_module.GRAPH_DIR = GRAPH_DIR
    if hasattr(lesson5_module, "STEP_DIR"):
        lesson5_module.STEP_DIR = STEP_DIR

    ensure_dir(GRAPH_DIR)

    result = silent_call(lesson5_module.process_one_step, step_path)
    graph_path = result.get("graph_file", os.path.join(GRAPH_DIR, f"{base_name}_graph.json"))
    pyg_path = result.get("pyg_like_file", os.path.join(GRAPH_DIR, f"{base_name}_pyg_like.json"))

    return {
        "base_name": base_name,
        "graph_path": graph_path,
        "pyg_like_path": pyg_path,
    }


def graph_to_annotation(auto_module, graph_path: str, force_rebuild=True):
    base_name = os.path.basename(graph_path).replace("_graph.json", "")
    annotation_path = os.path.join(ANNOTATION_DIR, f"{base_name}_annotation.json")

    if hasattr(auto_module, "GRAPH_DIR"):
        auto_module.GRAPH_DIR = GRAPH_DIR
    if hasattr(auto_module, "ANNOTATION_DIR"):
        auto_module.ANNOTATION_DIR = ANNOTATION_DIR
    if hasattr(auto_module, "OVERWRITE"):
        auto_module.OVERWRITE = force_rebuild

    ensure_dir(ANNOTATION_DIR)

    if (not force_rebuild) and os.path.exists(annotation_path):
        return annotation_path

    if not hasattr(auto_module, "process_one_graph"):
        raise RuntimeError("lesson_6_auto_v1.py 中没有 process_one_graph(graph_path)")

    silent_call(auto_module.process_one_graph, graph_path)

    if not os.path.exists(annotation_path):
        raise RuntimeError(f"auto annotation 运行后未找到输出文件: {annotation_path}")

    return annotation_path


def graph_and_annotation_to_sample(build_module, graph_path: str):
    base_name = os.path.basename(graph_path).replace("_graph.json", "")
    sample_path = os.path.join(SAMPLE_DIR, f"{base_name}_sample.json")

    if hasattr(build_module, "GRAPH_DIR"):
        build_module.GRAPH_DIR = GRAPH_DIR
    if hasattr(build_module, "ANNOTATION_DIR"):
        build_module.ANNOTATION_DIR = ANNOTATION_DIR
    if hasattr(build_module, "SAMPLE_DIR"):
        build_module.SAMPLE_DIR = SAMPLE_DIR

    ensure_dir(SAMPLE_DIR)

    if not hasattr(build_module, "process_one_pair"):
        raise RuntimeError("lesson_6_v1_build_training_sample.py 中没有 process_one_pair(graph_path)")

    silent_call(build_module.process_one_pair, graph_path)

    if not os.path.exists(sample_path):
        raise RuntimeError(f"sample 构建后未找到输出文件: {sample_path}")

    return sample_path


def configure_train_module(train_module):
    if hasattr(train_module, "SAMPLES_DIR"):
        train_module.SAMPLES_DIR = os.path.abspath(SAMPLE_DIR)
    if hasattr(train_module, "SPLIT_DIR"):
        train_module.SPLIT_DIR = os.path.abspath(SPLIT_DIR)
    if hasattr(train_module, "TRAIN_SPLIT_PATH"):
        train_module.TRAIN_SPLIT_PATH = os.path.abspath(TRAIN_TXT_PATH)
    if hasattr(train_module, "VAL_SPLIT_PATH"):
        train_module.VAL_SPLIT_PATH = os.path.abspath(VAL_TXT_PATH)
    if hasattr(train_module, "TEST_SPLIT_PATH"):
        train_module.TEST_SPLIT_PATH = os.path.abspath(TEST_TXT_PATH)


def run_training():
    progress("开始训练 lesson_7_train_face_gnn_v1.py")
    train_module = load_module_from_path("lesson7_train_v1_module", LESSON7_TRAIN_PATH)
    configure_train_module(train_module)
    train_module.main()


def parse_args():
    parser = argparse.ArgumentParser(description="Run v1 CAD feature pipeline: STEP -> graph_v1 -> annotation_v1 -> sample_v1 -> optional train.")
    parser.add_argument("step_dir", nargs="?", default=STEP_DIR, help="STEP 文件目录，默认 data/step")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个 STEP，用于快速验证")
    parser.add_argument("--reuse-annotation", action="store_true", help="已有 annotation_v1 时不覆盖")
    parser.add_argument("--reuse-split", action="store_true", help="如果 splits_v1 已存在，则复用 train/val/test")
    parser.add_argument("--train", action="store_true", help="样本生成后直接启动 lesson_7_train_face_gnn_v1.py")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO, help="训练集比例，默认 0.75")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="划分随机种子，默认 42")
    return parser.parse_args()


def main():
    args = parse_args()
    step_dir = os.path.abspath(args.step_dir)

    lesson5 = load_module_from_path("lesson5_v1_module", LESSON5_PATH)
    lesson6_auto = load_module_from_path("lesson6_auto_v1_module", LESSON6_AUTO_PATH)
    lesson6_build = load_module_from_path("lesson6_build_v1_module", LESSON6_BUILD_PATH)

    step_files = find_step_files(step_dir, limit=args.limit)

    summary = {
        "pipeline": "run_v1",
        "step_dir": step_dir,
        "graph_dir": GRAPH_DIR,
        "annotation_dir": ANNOTATION_DIR,
        "sample_dir": SAMPLE_DIR,
        "split_dir": SPLIT_DIR,
        "num_total": len(step_files),
        "num_success": 0,
        "num_failed": 0,
        "train_ratio": args.train_ratio,
        "split_seed": args.seed,
        "train_txt_path": TRAIN_TXT_PATH,
        "val_txt_path": VAL_TXT_PATH,
        "test_txt_path": TEST_TXT_PATH,
        "items": [],
    }

    successful_sample_names = []

    total = len(step_files)
    progress(f"开始 v1 批量处理，共 {total} 个 STEP 文件")

    for idx, step_path in enumerate(step_files, start=1):
        base_name = base_name_from_step(step_path)
        progress(f"[{idx}/{total}] {base_name}")

        item = {
            "step_path": step_path,
            "base_name": base_name,
            "status": "unknown",
            "graph_path": "",
            "annotation_path": "",
            "sample_path": "",
            "error": "",
        }

        try:
            graph_result = step_to_graph(lesson5, step_path)
            graph_path = graph_result["graph_path"]
            annotation_path = graph_to_annotation(
                lesson6_auto,
                graph_path,
                force_rebuild=not args.reuse_annotation,
            )
            sample_path = graph_and_annotation_to_sample(lesson6_build, graph_path)

            item["status"] = "success"
            item["graph_path"] = graph_path
            item["annotation_path"] = annotation_path
            item["sample_path"] = sample_path
            summary["num_success"] += 1
            successful_sample_names.append(base_name)

        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)
            summary["num_failed"] += 1
            progress(f"[{idx}/{total}] 失败: {base_name}: {exc}")

        summary["items"].append(item)

    existing_train = load_existing_split(TRAIN_TXT_PATH)
    existing_val = load_existing_split(VAL_TXT_PATH)
    existing_test = load_existing_split(TEST_TXT_PATH)

    if args.reuse_split and existing_train is not None and existing_val is not None and existing_test is not None:
        train_names = existing_train
        val_names = existing_val
        test_names = existing_test
        summary["split_source"] = "reused_existing_train_val_test"
    else:
        train_names, val_names, test_names = split_sample_names(
            successful_sample_names,
            train_ratio=args.train_ratio,
            seed=args.seed,
        )
        save_lines_quiet(train_names, TRAIN_TXT_PATH)
        save_lines_quiet(val_names, VAL_TXT_PATH)
        save_lines_quiet(test_names, TEST_TXT_PATH)
        summary["split_source"] = "generated_train_val_test"

    summary["num_train"] = len(train_names)
    summary["num_val"] = len(val_names)
    summary["num_test"] = len(test_names)
    summary["train_names"] = train_names
    summary["val_names"] = val_names
    summary["test_names"] = test_names
    summary["train_requested"] = bool(args.train)

    save_json_quiet(summary, SUMMARY_PATH)

    progress(f"已生成 v1 划分: train {len(train_names)}, val {len(val_names)}, test {len(test_names)}")
    progress(f"处理完成: 成功 {summary['num_success']}, 失败 {summary['num_failed']}, 总数 {summary['num_total']}")
    progress(f"summary: {SUMMARY_PATH}")

    if args.train:
        run_training()
    else:
        progress("未启动训练；如需训练请加 --train")


if __name__ == "__main__":
    main()
