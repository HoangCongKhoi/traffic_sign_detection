import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.eval_yolo import greedy_iou_ios_merge

# Bảng màu BGR trực quan cho 7 lớp biển báo Zalo AI
CLASS_COLORS_RGB = {
    0: (235, 64, 52),    # Cấm ngược chiều - Đỏ tươi
    1: (255, 140, 0),    # Cấm dừng và đỗ - Cam đậm
    2: (220, 38, 127),   # Cấm rẽ - Hồng đậm
    3: (255, 200, 0),    # Giới hạn tốc độ - Vàng
    4: (160, 32, 240),   # Cấm còn lại - Tím
    5: (255, 100, 0),    # Nguy hiểm - Cam đỏ
    6: (30, 144, 255),   # Hiệu lệnh - Xanh dương
}


def load_unicode_font(size: int = 18):
    """Tìm font hỗ trợ tiếng Việt trên Linux (Kaggle) hoặc Windows."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_detections_unicode(frame_bgr: np.ndarray, boxes, scores, classes, names: dict, font):
    """Vẽ bounding box và nhãn tiếng Việt chuẩn UTF-8 bằng Pillow."""
    if len(boxes) == 0:
        return frame_bgr

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    for box, score, cls_id in zip(boxes, scores, classes):
        x1, y1, x2, y2 = map(int, box.tolist())
        cls_id = int(cls_id)
        color = CLASS_COLORS_RGB.get(cls_id, (0, 255, 0))
        label_text = f"{names.get(cls_id, str(cls_id))} {score:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        bbox_txt = draw.textbbox((x1, y1), label_text, font=font)
        tw = bbox_txt[2] - bbox_txt[0] + 8
        th = bbox_txt[3] - bbox_txt[1] + 6
        ty1 = max(0, y1 - th)
        draw.rectangle([x1, ty1, x1 + tw, ty1 + th], fill=color)
        draw.text((x1 + 4, ty1 + 2), label_text, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


class AsyncVideoReader:
    """Luồng đọc frame bất đồng bộ giúp GPU không phải chờ giải mã video."""

    def __init__(self, source, queue_size: int = 4):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn video: {source}")
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def start(self):
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
        return self

    def _worker(self):
        while not self.stopped:
            if not self.q.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stopped = True
                    self.q.put(None)
                    break
                self.q.put(frame)
            else:
                time.sleep(0.002)

    def read(self):
        return self.q.get()

    def release(self):
        self.stopped = True
        self.cap.release()


def frames_to_video(img_dir: Path, out_video_path: Path, fps: float = 15.0):
    """Tạo video thử nghiệm từ chuỗi ảnh test_raw nếu chưa có sẵn file .mp4 dashcam."""
    img_paths = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong {img_dir}")
    sample = cv2.imread(str(img_paths[0]))
    H, W = sample.shape[:2]
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for p in img_paths:
        frame = cv2.imread(str(p))
        if frame is not None:
            writer.write(cv2.resize(frame, (W, H)))
    writer.release()
    print(f"[Video Builder] Đã ghép {len(img_paths)} ảnh thành video test: {out_video_path}")


def infer_frame_roi_sahi(
    model: YOLO,
    frame_bgr: np.ndarray,
    tile_size: int = 640,
    conf_thres: float = 0.35,
    nms_iou: float = 0.55,
    half: bool = True,
    device: str = "0",
):
    """
    Suy luận Real-time kết hợp 2 góc nhìn trong 1 batch GPU duy nhất:
    1. Toàn khung hình (resize về 640x640) -> bắt biển báo gần/lớn.
    2. Mảnh cắt độ phân giải gốc 640x640 ở góc trên bên phải (ROI) -> bắt biển báo nhỏ từ xa.
    """
    H, W = frame_bgr.shape[:2]

    # Xác định vùng ROI hành lang biển báo bên phải (chiếm 640x640 góc trên bên phải)
    roi_w = min(tile_size, W)
    roi_h = min(tile_size, H)
    x_off = max(0, W - roi_w)
    y_off = 0
    roi_crop = frame_bgr[y_off : y_off + roi_h, x_off : x_off + roi_w]

    if roi_h < tile_size or roi_w < tile_size:
        roi_crop = cv2.copyMakeBorder(
            roi_crop, 0, tile_size - roi_h, 0, tile_size - roi_w,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

    # Batch size = 2: [Full frame, Right-side High-res ROI]
    results = model.predict(
        source=[frame_bgr, roi_crop],
        imgsz=tile_size,
        conf=conf_thres,
        iou=nms_iou,
        half=half,
        device=device,
        verbose=False,
        max_det=50,
    )

    all_boxes, all_scores, all_classes = [], [], []

    # 1. Box từ ảnh toàn cảnh
    res_full = results[0]
    if len(res_full.boxes) > 0:
        all_boxes.append(res_full.boxes.xyxy.cpu().numpy())
        all_scores.append(res_full.boxes.conf.cpu().numpy())
        all_classes.append(res_full.boxes.cls.cpu().numpy().astype(int))

    # 2. Box từ mảnh cắt ROI bên phải (quy đổi về tọa độ gốc)
    res_roi = results[1]
    if len(res_roi.boxes) > 0:
        b = res_roi.boxes.xyxy.cpu().numpy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]] + x_off, 0, W)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]] + y_off, 0, H)
        all_boxes.append(b)
        all_scores.append(res_roi.boxes.conf.cpu().numpy())
        all_classes.append(res_roi.boxes.cls.cpu().numpy().astype(int))

    if not all_boxes:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), (x_off, y_off, roi_w, roi_h)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)
    merged = greedy_iou_ios_merge(boxes, scores, classes, iou_thr=0.50, ios_thr=0.75, max_det=50)
    return (*merged, (x_off, y_off, roi_w, roi_h))


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Dashcam Traffic Sign Detection (ROI-SAHI + FP16)")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn best.pt")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video .mp4")
    parser.add_argument("--build_from_images", type=str, default=None,
                        help="Tự động ghép video từ thư mục ảnh (vd: test_raw) nếu chưa có video")
    parser.add_argument("--output", type=str, default="runs/video/demo_realtime.mp4")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--tile_size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--show_roi", action="store_true", help="Vẽ khung nét đứt vùng ROI trên video")
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    video_path = args.video
    if video_path is None:
        if args.build_from_images is None:
            raise ValueError("Cần truyền --video hoặc --build_from_images")
        video_path = str(out_path.parent / "input_dashcam_test.mp4")
        frames_to_video(Path(args.build_from_images), Path(video_path), fps=15.0)

    use_half = torch.cuda.is_available() and args.device != "cpu"
    model = YOLO(args.weights)
    font = load_unicode_font(size=18)

    # Warm-up GPU
    dummy = np.zeros((args.tile_size, args.tile_size, 3), dtype=np.uint8)
    _ = model.predict(source=[dummy, dummy], imgsz=args.tile_size, half=use_half, device=args.device, verbose=False)

    reader = AsyncVideoReader(video_path).start()
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, (reader.width, reader.height)
    )

    frame_count = 0
    total_infer_time = 0.0

    print(f"[Real-time Demo] Bắt đầu xử lý video ({reader.width}x{reader.height} @ {reader.fps:.1f} FPS)...")
    while True:
        frame = reader.read()
        if frame is None:
            break

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        boxes, scores, classes, (rx, ry, rw, rh) = infer_frame_roi_sahi(
            model=model,
            frame_bgr=frame,
            tile_size=args.tile_size,
            conf_thres=args.conf,
            half=use_half,
            device=args.device,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_infer_time += dt
        frame_count += 1

        avg_fps = frame_count / max(1e-6, total_infer_time)
        inst_fps = 1.0 / max(1e-6, dt)

        vis = draw_detections_unicode(frame, boxes, scores, classes, model.names, font)
        if args.show_roi:
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)

        # Vẽ thanh thông số hiệu năng góc trên bên trái
        cv2.rectangle(vis, (10, 10), (410, 75), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"ROI-SAHI (FP16) | FPS: {inst_fps:.1f} (Avg: {avg_fps:.1f})",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 127),
            2,
        )
        cv2.putText(
            vis,
            f"Latency: {dt*1000:.1f} ms | Detections: {len(boxes)}",
            (20, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        writer.write(vis)

    reader.release()
    writer.release()

    avg_latency = (total_infer_time / max(1, frame_count)) * 1000.0
    final_fps = frame_count / max(1e-6, total_infer_time)
    print(f"[Hoàn tất] Đã xử lý {frame_count} frames | Latency TB: {avg_latency:.2f} ms | Tốc độ TB: {final_fps:.2f} FPS")
    print(f"Video kết quả lưu tại: {out_path}")


if __name__ == "__main__":
    main()
