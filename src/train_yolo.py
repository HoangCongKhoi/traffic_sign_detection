import argparse
import json
from pathlib import Path
import yaml
from ultralytics import YOLO


def build_runtime_yaml(data_dir: Path, mode: str, out_dir: Path) -> Path:
    """Tạo file YAML tại thời điểm chạy để tương thích cả Windows local và Kaggle Linux."""
    coco_json = data_dir / "test_raw_coco.json"
    with open(coco_json, "r", encoding="utf-8") as f:
        cats = sorted(json.load(f)["categories"], key=lambda x: x["id"])
    names = {idx: c["name"] for idx, c in enumerate(cats)}

    if mode == "raw":
        train_rel, val_rel = "images/train_raw", "images/val_raw"
    elif mode == "tiled":
        train_rel, val_rel = "images/train_tiled", "images/val_tiled"
    else:
        raise ValueError(f"Mode không hợp lệ: {mode}. Chọn 'raw' hoặc 'tiled'.")

    cfg = {
        "path": str(data_dir.resolve()),
        "train": train_rel,
        "val": val_rel,
        "test": "images/test_raw",
        "names": names,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / f"runtime_zalo_{mode}.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
    return yaml_path


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 cho Zalo Traffic Sign")
    parser.add_argument("--data_dir", type=str, required=True, help="Đường dẫn tới dataset_processed")
    parser.add_argument("--mode", type=str, choices=["raw", "tiled"], required=True,
                        help="'raw' cho Baseline, 'tiled' cho Copy-Paste + Tiling")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="yolov8s.pt / yolov8m.pt / yolov8l.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0", help="'0' cho 1 GPU, '0,1' cho 2 GPU T4")
    parser.add_argument("--workers", type=int, default=2, help="Giữ 2-4 trên Kaggle để tránh tràn RAM")
    parser.add_argument("--project", type=str, default="runs/yolo")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    project_dir = Path(args.project)
    exp_name = args.name or f"{Path(args.model).stem}_{args.mode}"

    yaml_path = build_runtime_yaml(data_dir, args.mode, project_dir / exp_name)
    print(f"[Train YOLOv8] Mode: {args.mode} | Model: {args.model} | YAML: {yaml_path}")

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=exp_name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        fliplr=0.0,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=15,
        scale=0.35,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        cos_lr=True,
        patience=20,
    )


if __name__ == "__main__":
    main()