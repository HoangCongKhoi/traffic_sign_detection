import argparse
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.eval_coco import evaluate_coco_predictions


def compute_tile_offsets(dim: int, tile_size: int = 640, min_overlap: int = 128):
    if dim <= tile_size:
        return [0]
    n_tiles = math.ceil((dim - min_overlap) / (tile_size - min_overlap))
    step = (dim - tile_size) / (n_tiles - 1)
    return [int(round(i * step)) for i in range(n_tiles)]


def greedy_iou_ios_merge(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                         iou_thr: float = 0.50, ios_thr: float = 0.75, max_det: int = 100):
    """
    Hợp nhất dự đoán từ các mảnh SAHI theo từng lớp:
    Loại bỏ box trùng lặp nếu IoU > iou_thr HOẶC IoS (giao / diện tích box nhỏ hơn) > ios_thr.
    """
    if len(boxes) == 0:
        return boxes, scores, classes

    keep_indices = []
    for cls_id in np.unique(classes):
        cls_mask = np.where(classes == cls_id)[0]
        order = cls_mask[np.argsort(-scores[cls_mask])]

        while order.size > 0:
            i = order[0]
            keep_indices.append(i)
            if order.size == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])

            iou = inter / np.maximum(area_i + area_rest - inter, 1e-6)
            ios = inter / np.maximum(np.minimum(area_i, area_rest), 1e-6)

            keep_rest = np.where((iou <= iou_thr) & (ios <= ios_thr))[0]
            order = rest[keep_rest]

    keep_indices = np.array(keep_indices, dtype=int)
    # Giới hạn tối đa 100 box/ảnh
    final_order = keep_indices[np.argsort(-scores[keep_indices])[:max_det]]
    return boxes[final_order], scores[final_order], classes[final_order]


def predict_single_image_sahi(
    model: YOLO,
    img_bgr: np.ndarray,
    tile_size: int,
    min_overlap: int,
    conf_thres: float,
    nms_iou: float,
    merge_iou: float,
    merge_ios: float,
    include_full: bool,
    device: str,
):
    H, W = img_bgr.shape[:2]
    pad_b = max(0, tile_size - H)
    pad_r = max(0, tile_size - W)
    img_pad = (
        cv2.copyMakeBorder(img_bgr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if (pad_b > 0 or pad_r > 0)
        else img_bgr
    )
    pH, pW = img_pad.shape[:2]
    x_offs = compute_tile_offsets(pW, tile_size, min_overlap)
    y_offs = compute_tile_offsets(pH, tile_size, min_overlap)

    tiles, offsets = [], []
    for y_off in y_offs:
        for x_off in x_offs:
            tiles.append(img_pad[y_off : y_off + tile_size, x_off : x_off + tile_size])
            offsets.append((x_off, y_off))

    # Chạy batch toàn bộ các mảnh cắt trong 1 lần gọi GPU
    results = model.predict(
        source=tiles, imgsz=tile_size, conf=conf_thres, iou=nms_iou,
        device=device, verbose=False, max_det=100
    )

    all_boxes, all_scores, all_classes = [], [], []
    for res, (x_off, y_off) in zip(results, offsets):
        if len(res.boxes) == 0:
            continue
        b = res.boxes.xyxy.cpu().numpy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]] + x_off, 0, W)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]] + y_off, 0, H)
        all_boxes.append(b)
        all_scores.append(res.boxes.conf.cpu().numpy())
        all_classes.append(res.boxes.cls.cpu().numpy().astype(int))

    # Tùy chọn ghép thêm dự đoán toàn ảnh để bắt tốt cả biển báo cỡ lớn
    if include_full:
        res_full = model.predict(
            source=img_bgr, imgsz=tile_size, conf=conf_thres, iou=nms_iou,
            device=device, verbose=False, max_det=100
        )[0]
        if len(res_full.boxes) > 0:
            all_boxes.append(res_full.boxes.xyxy.cpu().numpy())
            all_scores.append(res_full.boxes.conf.cpu().numpy())
            all_classes.append(res_full.boxes.cls.cpu().numpy().astype(int))

    if not all_boxes:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)
    return greedy_iou_ios_merge(boxes, scores, classes, iou_thr=merge_iou, ios_thr=merge_ios)


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá YOLOv8 trên test_raw bằng pycocotools")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn tới best.pt")
    parser.add_argument("--data_dir", type=str, required=True, help="Đường dẫn tới dataset_processed")
    parser.add_argument("--split", type=str, default="test_raw", choices=["val_raw", "test_raw"])
    parser.add_argument("--sahi", action="store_true", help="Bật suy luận cắt lưới SAHI")
    parser.add_argument("--include_full", action="store_true", help="Ghép thêm dự đoán toàn ảnh vào SAHI")
    parser.add_argument("--tile_size", type=int, default=640)
    parser.add_argument("--min_overlap", type=int, default=128)
    parser.add_argument("--conf", type=float, default=0.005, help="Ngưỡng thấp để tính chuẩn COCO mAP")
    parser.add_argument("--nms_iou", type=float, default=0.60)
    parser.add_argument("--merge_iou", type=float, default=0.50)
    parser.add_argument("--merge_ios", type=float, default=0.75)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--out_dir", type=str, default="runs/eval")
    parser.add_argument("--exp_name", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    gt_json = data_dir / f"{args.split}_coco.json"
    img_dir = data_dir / "images" / args.split

    with open(gt_json, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # Ánh xạ ngược chính xác từ YOLO class index (0..6) về COCO category_id (1..7)
    cats_sorted = sorted(coco_data["categories"], key=lambda x: x["id"])
    yolo_to_cat_id = {idx: c["id"] for idx, c in enumerate(cats_sorted)}

    model = YOLO(args.weights)

    # Warm-up GPU
    dummy = np.zeros((args.tile_size, args.tile_size, 3), dtype=np.uint8)
    _ = model.predict(source=dummy, imgsz=args.tile_size, device=args.device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    predictions = []
    total_time = 0.0

    for img_info in tqdm(coco_data["images"], desc=f"Eval {args.exp_name}"):
        img_path = img_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if args.sahi:
            boxes, scores, classes = predict_single_image_sahi(
                model=model,
                img_bgr=img,
                tile_size=args.tile_size,
                min_overlap=args.min_overlap,
                conf_thres=args.conf,
                nms_iou=args.nms_iou,
                merge_iou=args.merge_iou,
                merge_ios=args.merge_ios,
                include_full=args.include_full,
                device=args.device,
            )
        else:
            res = model.predict(
                source=img, imgsz=args.tile_size, conf=args.conf, iou=args.nms_iou,
                device=args.device, verbose=False, max_det=100
            )[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.empty((0, 4))
            scores = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.empty((0,))
            classes = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) > 0 else np.empty((0,), dtype=int)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time += time.perf_counter() - t0

        for box, score, cls_idx in zip(boxes, scores, classes):
            x1, y1, x2, y2 = box.tolist()
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            predictions.append({
                "image_id": int(img_info["id"]),
                "category_id": int(yolo_to_cat_id[int(cls_idx)]),
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "score": round(float(score), 5),
            })

    avg_latency_ms = (total_time / max(1, len(coco_data["images"]))) * 1000.0
    evaluate_coco_predictions(
        gt_json_path=str(gt_json),
        predictions=predictions,
        out_dir=args.out_dir,
        exp_name=args.exp_name,
        avg_latency_ms=avg_latency_ms,
    )


if __name__ == "__main__":
    main()