import json
from pathlib import Path
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_coco_predictions(
    gt_json_path: str,
    predictions: list,
    out_dir: str,
    exp_name: str,
    avg_latency_ms: float = None,
):
    """.
    predictions: list các dict {'image_id', 'category_id', 'bbox': [x, y, w, h], 'score'}
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pred_file = out_path / f"{exp_name}_predictions.json"
    with open(pred_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f)

    coco_gt = COCO(str(gt_json_path))
    if len(predictions) == 0:
        print(f"[Cảnh báo] {exp_name}: Không có dự đoán nào được sinh ra!")
        return {}

    coco_dt = coco_gt.loadRes(str(pred_file))
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # 1. Chỉ số tổng quan
    stats = coco_eval.stats
    summary = {
        "experiment": exp_name,
        "mAP_50_95": round(float(stats[0]) * 100, 2),
        "AP50": round(float(stats[1]) * 100, 2),
        "AP75": round(float(stats[2]) * 100, 2),
        "AP_small": round(float(stats[3]) * 100, 2),
        "AP_medium": round(float(stats[4]) * 100, 2),
        "AP_large": round(float(stats[5]) * 100, 2),
        "AR_100": round(float(stats[8]) * 100, 2),
    }
    if avg_latency_ms is not None and avg_latency_ms > 0:
        summary["latency_ms"] = round(avg_latency_ms, 2)
        summary["FPS"] = round(1000.0 / avg_latency_ms, 2)

    # 2. Tính AP@[0.5:0.95] và AP50 theo từng lớp (lớp hiếm)
    precisions = coco_eval.eval["precision"]  # shape: [T, R, K, A, M]
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)

    per_class_rows = []
    for k_idx, cat in enumerate(cats):
        # areaIdx=0 (all), maxDetIdx=2 (100)
        p_all = precisions[:, :, k_idx, 0, 2]
        p_all = p_all[p_all > -1]
        ap_50_95 = float(np.mean(p_all)) * 100 if p_all.size > 0 else 0.0
        # iouThrIdx=0 tương ứng IoU=0.50
        p_50 = precisions[0, :, k_idx, 0, 2]
        p_50 = p_50[p_50 > -1]
        ap_50 = float(np.mean(p_50)) * 100 if p_50.size > 0 else 0.0

        per_class_rows.append({
            "category_id": cat["id"],
            "class_name": cat["name"],
            "AP50": round(ap_50, 2),
            "mAP_50_95": round(ap_50_95, 2),
        })

    summary_df = pd.DataFrame([summary])
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(out_path / f"{exp_name}_summary.csv", index=False, encoding="utf-8-sig")
    per_class_df.to_csv(out_path / f"{exp_name}_per_class.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"KẾT QUẢ TỔNG QUAN: {exp_name}")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print("\nCHI TIẾT THEO TỪNG LỚP BIỂN BÁO:")
    print(per_class_df.to_string(index=False))
    print("=" * 72 + "\n")

    return summary