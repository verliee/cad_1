import argparse
import json
import math
import os
from collections import Counter, deque #找相同的face
from glob import glob

#确定删除实例 chamfer fillet hole
FEATURE_LABELS = {"hole", "fillet", "chamfer"}

#设定删除阈值 chamfer fillet -> all delete  hole 就使用直径来判断
DEFAULT_CONFIG = {
    "delete_all_chamfer_and_fillet": True,
    "hole_delete_max_diameter_abs": 5.0,
    "min_confidence_delete": 0.60,
    "min_confidence_manual_review": 0.45,
}

#加载所需的json文件，sample和prediction
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

#输出 后面删除步骤所需要的决策文件
def save_json(data, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

#过滤掉无效数值，同时转化为float类型的数值
def safe_float(value, default=0.0):
    try:
        #none转化为0.0
        if value is None:
            return float(default)
        value = float(value)
        #检查是不是有限数 inf和NaN要过滤
        if not math.isfinite(value):
            return float(default)
        return value
    except Exception:
        return float(default)

#将输入的config和默认的config合并，优先输入的config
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

#从sample中拿到face的邻接面
def normalize_face_adjacency(sample):
    raw = sample.get("face_adjacency")
    if isinstance(raw, dict) and raw:
        return {int(k): sorted({int(x) for x in v}) for k, v in raw.items()}

    #没有现有的adj，使用edge_index 来生成adj
    num_faces = len(sample.get("face_metadata", []))
    adjacency = {i: set() for i in range(num_faces)}
    edge_index = sample.get("edge_index", [])
    #src， dst列表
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
    #将原来的set形式，转化为list列表形式返回，更加稳定
    return {fid: sorted(neis) for fid, neis in adjacency.items()}

#将 label_name和 label_vocal转翻转映射
def build_id_to_label_name(label_vocab):
    return {int(idx): str(name) for name, idx in label_vocab.items()}

#从sample中直接读取face的标签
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

#从gnn模型预测结果中读取每个face的预测标签
def face_labels_from_prediction_report(prediction_report):
    labels = {}
    for item in prediction_report.get("predictions", []):
        face_id = int(item["face_id"])
        labels[face_id] = {
            "face_id": face_id,
            "label_name": item.get("pred_label_name", item.get("label_name", "background")),
            "confidence": safe_float(item.get("confidence", 0.0)),
            #保留原始的label_name和confidence方便后续
            "raw_label_name": item.get("raw_pred_label_name"),
            "raw_confidence": safe_float(item.get("raw_confidence", item.get("confidence", 0.0))),
            #查看face的预测结果是否被后处理规则修改过
            "decision_filter_changed": bool(item.get("decision_filter_changed", False)),
            "source": "model_prediction",
        }
    return labels

#把相邻并且一类的face合并为一个face instance
def group_feature_instances(face_labels, face_adjacency, feature_labels=None):
    #使用外部传入的face_label或者默认的label
    feature_labels = set(feature_labels or FEATURE_LABELS)
    #每个face只能在一个face_instance
    visited = set()
    instances = []

    for face_id in sorted(face_labels.keys()):
        label = face_labels[face_id].get("label_name", "background")
        #如果是background或者是别的instance就跳过
        if label not in feature_labels or face_id in visited:
            continue

        q = deque([face_id])
        visited.add(face_id)
        component = []

        #bfs的主循环，只要不是空的就取face，然后遍历它的邻接面，放到component中
        while q:
            cur = q.popleft()
            component.append(cur)
            for nei in face_adjacency.get(cur, []):
                #已经访问，跳
                if nei in visited:
                    continue
                #标签不同，跳
                if face_labels.get(nei, {}).get("label_name") != label:
                    continue
                #把邻居加到visited继续扩散
                visited.add(nei)
                q.append(nei)

        instances.append({
            "instance_id": len(instances),
            "feature_type": label,
            "face_ids": sorted(component),
        })

    #返回instance的id，label，face_ids
    return instances

#计算多个三维点的平均坐标，主要是用来计算face_instance的中心点
def vector_mean(vectors):
    vectors = [v for v in vectors if isinstance(v, list) and len(v) == 3]
    #如果是none或者不是三个坐标值，丢
    if not vectors:
        return None
    return [sum(v[i] for v in vectors) / len(vectors) for i in range(3)]

#计算hole的直径
def estimate_hole_diameter(metas):
    diameters = []
    for meta in metas:
        params = meta.get("surface_params_raw", {}) or {}
        #读取元数据来计算直径，dafault传参为none要修
        radius = safe_float(params.get("radius"), None)
        if radius is not None and radius > 0.0:
            diameters.append(radius * 2.0)
    if not diameters:
        return None
        
    #多个曲面去最小的直径，但是instance的分组一定要干净，后面修改为人工复核    
    return min(diameters)

#统计face_instance的属性
def summarize_instance(instance, sample, face_labels, total_area):
    face_meta_by_id = {
        int(item.get("face_id", idx)): item
        for idx, item in enumerate(sample.get("face_metadata", []))
    }
    #把所有的metadata都添加到组成的face_instance
    face_ids = instance["face_ids"]
    metas = [face_meta_by_id.get(fid, {}) for fid in face_ids]
    areas = [safe_float(meta.get("area", 0.0)) for meta in metas]
    confidences = [safe_float(face_labels.get(fid, {}).get("confidence", 0.0)) for fid in face_ids]
    raw_confidences = [safe_float(face_labels.get(fid, {}).get("raw_confidence", face_labels.get(fid, {}).get("confidence", 0.0))) for fid in face_ids]
    
    #计算一个instance中的face被修改的数量，来判断这个instance是否是安全的
    filter_changed_count = sum(1 for fid in face_ids if face_labels.get(fid, {}).get("decision_filter_changed", False))
    
    #统计特征的组成曲面，判断instance是否是合理的
    surface_counter = Counter(str(meta.get("surface_type", "Unknown")) for meta in metas)

    #上面中心点的估计，instance
    sample_points = [meta.get("sample_point", meta.get("centroid")) for meta in metas]

    #计算相关数据
    area = sum(areas)
    #最小置信度，只要有一个face的置信度小就要判断，不能删除
    confidence_min = min(confidences) if confidences else 0.0
    confidence_mean = sum(confidences) / len(confidences) if confidences else 0.0
    #原始最小置信度，首先使用
    raw_confidence_min = min(raw_confidences) if raw_confidences else 0.0
    raw_confidence_mean = sum(raw_confidences) / len(raw_confidences) if raw_confidences else 0.0

    estimated_diameter = estimate_hole_diameter(metas) if instance["feature_type"] == "hole" else None

    result = dict(instance)
    result.update({
        "face_count": len(face_ids),
        "area": area,
        "rel_area_to_model": area / max(total_area, 1e-12),
        "estimated_diameter_abs": estimated_diameter,
        "confidence_min": confidence_min,
        "confidence_mean": confidence_mean,
        "raw_confidence_min": raw_confidence_min,
        "raw_confidence_mean": raw_confidence_mean,
        "decision_filter_changed_face_count": filter_changed_count,
        "surface_type_summary": dict(surface_counter),
        "center_point_estimate": vector_mean(sample_points),
    })

    return result

#删除决策
def decide_instance(instance, config):
    feature_type = instance["feature_type"]
    confidence_min = safe_float(instance.get("confidence_min", 0.0))
    #人工复查的最小置信度，默认0.45
    min_review_conf = safe_float(config.get("min_confidence_manual_review", 0.45))

    reasons = []
    if confidence_min < min_review_conf:
        reasons.append("低置信度")
        #后面修改为人工复核
        return "manual_review", reasons
    
    #只用是type是chamfer和fillet，同时得到原始的config是全部删除这两类特征，返回delete的命令
    if feature_type in {"chamfer", "fillet"} and config.get("delete_all_chamfer_and_fillet", True):
        reasons.append("chamfer和fillet都删")
        return "delete", reasons

    if feature_type == "hole":
        max_diameter = safe_float(config.get("hole_delete_max_diameter_abs", 5.0), 5.0)
        diameter = instance.get("estimated_diameter_abs")
        if diameter is None:
            reasons.append("直径无效，人工复核")
            return "manual_review", reasons
        diameter = safe_float(diameter)
        #.6g精度
        reasons.append(f"孔的直径={diameter:.6g}; 删除的阈值 <= {max_diameter:.6g}")
        if diameter <= max_diameter:
            return "delete", reasons
        return "keep", reasons

    reasons.append("无法处理的类型")
    return "keep", reasons

#为后面的defeature生成操作计划
def operation_template(instance):
    feature_type = instance["feature_type"]
    if feature_type == "hole":
        #删除孔面，并封闭孔洞
        op_type = "remove_hole_faces_and_cap_opening"
    elif feature_type == "fillet":
        #抑制圆角过渡面，并通过延伸邻面来修复几何
        op_type = "suppress_fillet_transition_faces_and_extend_neighbors"
    elif feature_type == "chamfer":
        #抑制倒角面，并通过延伸邻面来修复几何
        op_type = "suppress_chamfer_faces_and_extend_neighbors"
    else:
        op_type = "unsupported"
    return {
        "operation_type": op_type,
        "status": "planned_only",
        "input_face_ids": instance["face_ids"],
        "note": "这里只是生成计划，下一步进行修复",
    }

#构建总的后处理计划
def build_postprocess_report(sample, face_labels, config=None, source_path=None):
    config = merge_config(config)
    face_adjacency = normalize_face_adjacency(sample)
    total_area = sum(safe_float(item.get("area", 0.0)) for item in sample.get("face_metadata", []))

    instances = group_feature_instances(face_labels, face_adjacency)

    #创建结果容器和计数器
    summarized = []
    #delete，keep，manual_review
    decision_counter = Counter()
    type_counter = Counter()
    #遍历每个instance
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

#从prediction文件找sample文件，一般就是None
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

#命令行的操作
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




