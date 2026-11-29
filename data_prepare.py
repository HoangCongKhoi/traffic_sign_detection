import os
import json
import math
import shutil
import random
import cv2
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold

# ================= CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ =================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

RAW_DIR = Path("za_traffic_2020/traffic_train")
JSON_PATH = RAW_DIR / "train_traffic_sign_dataset.json"
IMG_DIR = RAW_DIR / "images"

OUT_DIR = Path("dataset_processed")

# Tham số Tiling
TILE_SIZE = 640
MIN_OVERLAP = 128  # Với ảnh rộng 1622px -> tự động sinh 3 mảnh [0, 491, 982] (overlap 149px)
MIN_VISIBILITY = 0.5  # Giữ box nếu diện tích còn lại >= 50% diện tích gốc
TRAIN_BG_KEEP_RATIO = 0.15  # Giữ 15% mảnh nền trống trong tập Train

# Tham số Copy-Paste cho lớp thiểu số
COPY_PASTE_TARGET_RATIO = 0.80  # Kéo mọi lớp hiếm lên ít nhất 80% số lượng trung bình (mean)
MIN_PATCH_SIZE = 24  # Không copy biển quá nhỏ/mờ (< 24px)
MAX_PATCH_SIZE = 160  # Không copy biển quá khổng lồ (> 160px)

def load_coco_data(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    images_df = pd.DataFrame(data["images"])
    anns_df = pd.DataFrame(data["annotations"])
    cats_df = pd.DataFrame(data["categories"])
    return data, images_df, anns_df, cats_df


def compute_iou(box1, box2):
    """Tính IoU cho box định dạng [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def compute_tile_offsets(dim, tile_size=TILE_SIZE, min_overlap=MIN_OVERLAP):
    """Sinh tọa độ cắt động đảm bảo phủ kín toàn bộ ảnh với khoảng chồng lấn đều nhau."""
    if dim <= tile_size:
        return [0]
    n_tiles = math.ceil((dim - min_overlap) / (tile_size - min_overlap))
    step = (dim - tile_size) / (n_tiles - 1)
    return [int(round(i * step)) for i in range(n_tiles)]


def clip_bbox_to_yolo(bx, by, bw, bh, img_w, img_h):
    """Chuẩn hóa và ép biên tọa độ [x, y, w, h] sang YOLO [xc, yc, wn, hn] an toàn."""
    x1 = max(0.0, min(float(img_w), float(bx)))
    y1 = max(0.0, min(float(img_h), float(by)))
    x2 = max(0.0, min(float(img_w), float(bx + bw)))
    y2 = max(0.0, min(float(img_h), float(by + bh)))
    nw, nh = x2 - x1, y2 - y1
    if nw <= 1.0 or nh <= 1.0:
        return None
    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    wn = nw / img_w
    hn = nh / img_h
    return xc, yc, wn, hn


def split_dataset_no_leakage(images_df, anns_df):
    """
    Chia Train (70%) / Val (15%) / Test (15%) gom nhóm theo street_id
    và phân tầng ưu tiên lớp hiếm nhất xuất hiện trong từng ảnh.
    """
    class_counts = anns_df["category_id"].value_counts().to_dict()
    tmp_anns = anns_df.copy()
    tmp_anns["rarity"] = tmp_anns["category_id"].map(class_counts)
    img_primary_cat = (
        tmp_anns.sort_values("rarity").groupby("image_id")["category_id"].first()
    )

    df = images_df.copy()
    df["primary_cat"] = df["id"].map(img_primary_cat).fillna(0).astype(int)

    # Bước 1: 70% Train / 30% Temp
    sgkf1 = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    splits1 = list(sgkf1.split(df, df["primary_cat"], groups=df["street_id"]))
    train_idx = np.concatenate([splits1[i][1] for i in range(7)])
    temp_idx = np.concatenate([splits1[i][1] for i in range(7, 10)])

    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    val_sub_idx, test_sub_idx = next(
        sgkf2.split(temp_df, temp_df["primary_cat"], groups=temp_df["street_id"])
    )
    val_df = temp_df.iloc[val_sub_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_sub_idx].reset_index(drop=True)

    s_tr = set(train_df["street_id"])
    s_va = set(val_df["street_id"])
    s_te = set(test_df["street_id"])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, \
        "Phát hiện rò rỉ street_id giữa các tập!"

    print(
        f"[1. Split] Train: {len(train_df)} ảnh ({len(s_tr)} streets) | "
        f"Val: {len(val_df)} ảnh ({len(s_va)} streets) | "
        f"Test: {len(test_df)} ảnh ({len(s_te)} streets)"
    )
    return train_df, val_df, test_df


def match_brightness_and_paste(bg_img, patch, px, py):
    """
    Khớp nhẹ độ sáng với vùng nền và chỉ làm mịn 2-3px viền ngoài (feathering),
    giữ nguyên 100% độ sắc nét ở lõi biển báo (tránh hiện tượng mờ ảo/ghosting).
    """
    ph, pw = patch.shape[:2]
    roi = bg_img[py : py + ph, px : px + pw]

    # Điều chỉnh nhẹ độ sáng trung bình theo kênh Value (HSV) tối đa +-25%
    patch_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_ratio = (roi_hsv[:, :, 2].mean() + 1e-5) / (patch_hsv[:, :, 2].mean() + 1e-5)
    v_ratio = float(np.clip(v_ratio, 0.78, 1.25))
    # Chỉ kéo 40% về độ sáng nền để giữ nguyên độ tương phản đặc trưng của biển báo
    patch_hsv[:, :, 2] = np.clip(patch_hsv[:, :, 2] * (0.6 + 0.4 * v_ratio), 0, 255)
    patch_adj = cv2.cvtColor(patch_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Tạo mặt nạ feathering viền ngoài
    mask = np.ones((ph, pw), dtype=np.float32)
    border = min(3, ph // 8, pw // 8)
    if border >= 1:
        mask[:border, :] = 0.0
        mask[-border:, :] = 0.0
        mask[:, :border] = 0.0
        mask[:, -border:] = 0.0
        ksize = border * 2 + 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)

    mask_3c = mask[:, :, None]
    blended = patch_adj.astype(np.float32) * mask_3c + roi.astype(np.float32) * (1.0 - mask_3c)
    bg_img[py : py + ph, px : px + pw] = np.clip(blended, 0, 255).astype(np.uint8)


def apply_copy_paste(train_df, train_anns, save_img_dir):
    """
    Phân bổ đều các mẫu Copy-Paste của lớp hiếm trên toàn bộ tập Train (tránh Selection Bias).
    """
    os.makedirs(save_img_dir, exist_ok=True)
    cat_counts = train_anns["category_id"].value_counts()
    target_count = int(cat_counts.mean() * COPY_PASTE_TARGET_RATIO)
    rare_cats = cat_counts[cat_counts < target_count].index.tolist()

    print(
        f"[2. Copy-Paste] Mục tiêu tối thiểu: {target_count} mẫu/lớp | "
        f"Lớp được tăng cường: {rare_cats}"
    )

    if not rare_cats:
        for _, row in train_df.iterrows():
            src = IMG_DIR / row["file_name"]
            if src.exists():
                shutil.copy2(src, save_img_dir / row["file_name"])
        return train_anns.copy()

    # Bước A: Trích xuất ngân hàng patch (gom theo image_id để chỉ đọc mỗi ảnh 1 lần)
    patch_bank = {c: [] for c in rare_cats}
    img_id_to_file = dict(zip(train_df["id"], train_df["file_name"]))
    rare_anns = train_anns[train_anns["category_id"].isin(rare_cats)]

    for img_id, grp in rare_anns.groupby("image_id"):
        img_path = IMG_DIR / img_id_to_file[img_id]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        for _, row in grp.iterrows():
            x, y, w, h = map(int, row["bbox"])
            if MIN_PATCH_SIZE <= w <= MAX_PATCH_SIZE and MIN_PATCH_SIZE <= h <= MAX_PATCH_SIZE:
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(W, x + w), min(H, y + h)
                if (x2 - x1) >= MIN_PATCH_SIZE and (y2 - y1) >= MIN_PATCH_SIZE:
                    patch_bank[int(row["category_id"])].append(img[y1:y2, x1:x2].copy())

    # Bước B: Lập kế hoạch rải đều ngẫu nhiên trên TOÀN BỘ ảnh tập Train
    all_train_ids = train_df["id"].tolist()
    paste_plan = defaultdict(list)
    for c in rare_cats:
        if len(patch_bank[c]) == 0:
            print(f"  [Cảnh báo] Lớp {c} không đủ mẫu đạt chuẩn kích thước để Copy-Paste.")
            continue
        needed = target_count - int(cat_counts[c])
        chosen_ids = random.choices(all_train_ids, k=needed)
        for cid in chosen_ids:
            paste_plan[cid].append(c)

    # Bước C: Thực thi dán vào ảnh theo kế hoạch
    new_anns = []
    max_ann_id = int(train_anns["id"].max()) + 1
    img_anns_group = train_anns.groupby("image_id")

    for _, img_row in tqdm(train_df.iterrows(), total=len(train_df), desc="Copy-Paste"):
        img_id = img_row["id"]
        fname = img_row["file_name"]
        src_path = IMG_DIR / fname
        dst_path = save_img_dir / fname

        img = cv2.imread(str(src_path))
        if img is None:
            print(f"  [Bỏ qua] Không đọc được ảnh: {src_path}")
            continue

        planned_classes = paste_plan.get(img_id, [])
        if not planned_classes:
            shutil.copy2(src_path, dst_path)
            continue

        H, W = img.shape[:2]
        existing_boxes = (
            img_anns_group.get_group(img_id)["bbox"].tolist()
            if img_id in img_anns_group.groups
            else []
        )

        for c in planned_classes:
            patch = random.choice(patch_bank[c])
            scale = random.uniform(0.75, 1.15)
            pw = max(18, min(int(patch.shape[1] * scale), int(0.25 * W)))
            ph = max(18, min(int(patch.shape[0] * scale), int(0.30 * H)))
            patch_resized = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_LINEAR)

            # Thử tối đa 20 vị trí hợp ngữ cảnh (ven phải 80%, ven trái 20%, độ cao 15%-55%)
            for _ in range(20):
                if random.random() < 0.8:
                    x_min, x_max = int(0.55 * W), W - pw - 5
                else:
                    x_min, x_max = 5, int(0.35 * W) - pw

                y_min, y_max = int(0.15 * H), int(0.55 * H) - ph
                if x_max <= x_min or y_max <= y_min:
                    continue

                px = random.randint(x_min, x_max)
                py = random.randint(y_min, y_max)
                cand_box = [px, py, pw, ph]

                if all(compute_iou(cand_box, b) == 0.0 for b in existing_boxes):
                    match_brightness_and_paste(img, patch_resized, px, py)
                    existing_boxes.append(cand_box)
                    new_anns.append({
                        "id": max_ann_id,
                        "image_id": img_id,
                        "category_id": c,
                        "bbox": cand_box,
                        "area": pw * ph,
                        "iscrowd": 0,
                    })
                    max_ann_id += 1
                    break

        cv2.imwrite(str(dst_path), img)

    if new_anns:
        updated_anns = pd.concat([train_anns, pd.DataFrame(new_anns)], ignore_index=True)
    else:
        updated_anns = train_anns.copy()

    print(f"[2. Copy-Paste] Đã dán thành công {len(new_anns)} biển báo lớp hiếm.")
    return updated_anns


# ================= BƯỚC 3: TILING ĐỘNG & XUẤT SONG SONG =================
def tile_and_export_split(
    split_df, split_anns, src_img_dir, out_dir, split_name, categories, cat_id_to_yolo, bg_keep_ratio
):
    """
    Cắt lưới động 640x640 cho Train (lọc bớt mảnh trống) và Val_tiled (giữ 100% mảnh).
    Xuất đồng bộ ra COCO JSON và YOLO .txt.
    """
    img_out = out_dir / "images" / split_name
    lbl_out = out_dir / "labels" / split_name
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    coco_images, coco_annotations = [], []
    tile_img_id = 1
    tile_ann_id = 1
    anns_grouped = split_anns.groupby("image_id")

    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Tiling {split_name}"):
        orig_id = row["id"]
        fname = row["file_name"]
        stem = Path(fname).stem
        img = cv2.imread(str(src_img_dir / fname))
        if img is None:
            continue

        H, W = img.shape[:2]
        # Pad nếu chiều cao hoặc chiều rộng nhỏ hơn TILE_SIZE
        pad_bottom = max(0, TILE_SIZE - H)
        pad_right = max(0, TILE_SIZE - W)
        if pad_bottom > 0 or pad_right > 0:
            img_padded = cv2.copyMakeBorder(
                img, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
        else:
            img_padded = img

        pH, pW = img_padded.shape[:2]
        x_offsets = compute_tile_offsets(pW, TILE_SIZE, MIN_OVERLAP)
        y_offsets = compute_tile_offsets(pH, TILE_SIZE, MIN_OVERLAP)

        orig_anns = (
            anns_grouped.get_group(orig_id)
            if orig_id in anns_grouped.groups
            else pd.DataFrame()
        )

        tile_idx = 0
        for y_off in y_offsets:
            for x_off in x_offsets:
                tile = img_padded[y_off : y_off + TILE_SIZE, x_off : x_off + TILE_SIZE]
                tile_boxes = []

                for _, ann in orig_anns.iterrows():
                    bx, by, bw, bh = ann["bbox"]
                    orig_area = bw * bh
                    if orig_area <= 0:
                        continue

                    nx1 = max(bx, x_off) - x_off
                    ny1 = max(by, y_off) - y_off
                    nx2 = min(bx + bw, x_off + TILE_SIZE) - x_off
                    ny2 = min(by + bh, y_off + TILE_SIZE) - y_off

                    nw, nh = nx2 - nx1, ny2 - ny1
                    if nw > 2.0 and nh > 2.0 and (nw * nh) / orig_area >= MIN_VISIBILITY:
                        tile_boxes.append({
                            "category_id": int(ann["category_id"]),
                            "bbox": [
                                round(float(nx1), 2),
                                round(float(ny1), 2),
                                round(float(nw), 2),
                                round(float(nh), 2),
                            ],
                            "area": round(float(nw * nh), 2),
                        })

                if len(tile_boxes) == 0 and random.random() > bg_keep_ratio:
                    tile_idx += 1
                    continue

                tile_fname = f"{stem}_tile{tile_idx}.png"
                cv2.imwrite(str(img_out / tile_fname), tile)

                coco_images.append({
                    "id": tile_img_id,
                    "file_name": tile_fname,
                    "width": TILE_SIZE,
                    "height": TILE_SIZE,
                })

                yolo_lines = []
                for tb in tile_boxes:
                    bx, by, bw, bh = tb["bbox"]
                    coco_annotations.append({
                        "id": tile_ann_id,
                        "image_id": tile_img_id,
                        "category_id": tb["category_id"],
                        "bbox": tb["bbox"],
                        "area": tb["area"],
                        "iscrowd": 0,
                    })
                    tile_ann_id += 1

                    yolo_box = clip_bbox_to_yolo(bx, by, bw, bh, TILE_SIZE, TILE_SIZE)
                    if yolo_box is not None:
                        xc, yc, wn, hn = yolo_box
                        yolo_cls = cat_id_to_yolo[tb["category_id"]]
                        yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

                with open(lbl_out / f"{stem}_tile{tile_idx}.txt", "w") as f:
                    f.write("\n".join(yolo_lines))

                tile_img_id += 1
                tile_idx += 1

    coco_out = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }
    with open(out_dir / f"{split_name}_coco.json", "w", encoding="utf-8") as f:
        json.dump(coco_out, f, ensure_ascii=False)

    print(f"[3. Tiling] {split_name}: {len(coco_images)} tiles, {len(coco_annotations)} boxes.")
    return pd.DataFrame(coco_annotations)


def export_raw_split(split_df, all_anns, split_name, out_dir, categories, cat_id_to_yolo):
    """
    Xuất tập ảnh nguyên bản (1622x626) dùng để chạy SAHI và đánh giá chuẩn pycocotools.
    """
    img_out = out_dir / "images" / split_name
    lbl_out = out_dir / "labels" / split_name
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    split_anns = all_anns[all_anns["image_id"].isin(split_df["id"])].copy()
    anns_grouped = split_anns.groupby("image_id")

    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Export {split_name}"):
        img_id = row["id"]
        fname = row["file_name"]
        W, H = row["width"], row["height"]
        src_path = IMG_DIR / fname
        if not src_path.exists():
            continue
        shutil.copy2(src_path, img_out / fname)

        yolo_lines = []
        if img_id in anns_grouped.groups:
            for _, ann in anns_grouped.get_group(img_id).iterrows():
                bx, by, bw, bh = ann["bbox"]
                yolo_box = clip_bbox_to_yolo(bx, by, bw, bh, W, H)
                if yolo_box is not None:
                    xc, yc, wn, hn = yolo_box
                    yolo_cls = cat_id_to_yolo[int(ann["category_id"])]
                    yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        with open(lbl_out / f"{Path(fname).stem}.txt", "w") as f:
            f.write("\n".join(yolo_lines))

    coco_out = {
        "images": split_df[["id", "file_name", "width", "height"]].to_dict(orient="records"),
        "annotations": split_anns[
            ["id", "image_id", "category_id", "bbox", "area", "iscrowd"]
        ].to_dict(orient="records"),
        "categories": categories,
    }
    with open(out_dir / f"{split_name}_coco.json", "w", encoding="utf-8") as f:
        json.dump(coco_out, f, ensure_ascii=False)
    return split_anns


def create_yolo_yamls(out_dir, categories, cat_id_to_yolo):
    """
    Tạo 2 file YAML:
    - zalo_traffic_tiled.yaml: dùng train trên ảnh Tiling và val trên val_tiled để chọn best.pt chuẩn.
    - zalo_traffic_raw_baseline.yaml: dùng nếu muốn train Baseline YOLOv8 trên ảnh gốc.
    """
    names = {cat_id_to_yolo[c["id"]]: c["name"] for c in sorted(categories, key=lambda x: x["id"])}

    tiled_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train_tiled",
        "val": "images/val_tiled",
        "test": "images/test_raw",
        "names": names,
    }
    with open(out_dir / "zalo_traffic_tiled.yaml", "w", encoding="utf-8") as f:
        yaml.dump(tiled_yaml, f, allow_unicode=True, sort_keys=False)

    raw_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train_raw",
        "val": "images/val_raw",
        "test": "images/test_raw",
        "names": names,
    }
    with open(out_dir / "zalo_traffic_raw.yaml", "w", encoding="utf-8") as f:
        yaml.dump(raw_yaml, f, allow_unicode=True, sort_keys=False)


# ================= BƯỚC 4: IN BẢNG THỐNG KÊ BÁO CÁO ACL =================
def print_report_statistics(categories, train_raw, train_cp, train_tiled, val_raw, test_raw):
    print("\n" + "=" * 88)
    print("BẢNG 1: PHÂN PHỐI SỐ LƯỢNG BOUNDING BOX THEO LỚP (DÙNG CHO BÁO CÁO ACL)")
    print("=" * 88)

    c_tr_raw = train_raw["category_id"].value_counts()
    c_tr_cp = train_cp["category_id"].value_counts()
    c_tr_tile = train_tiled["category_id"].value_counts()
    c_va = val_raw["category_id"].value_counts()
    c_te = test_raw["category_id"].value_counts()

    rows = []
    for c in sorted(categories, key=lambda x: x["id"]):
        cid = c["id"]
        rows.append({
            "ID": cid,
            "Tên lớp": c["name"],
            "Train (Gốc)": int(c_tr_raw.get(cid, 0)),
            "Train (+CopyPaste)": int(c_tr_cp.get(cid, 0)),
            "Train (+Tiling)": int(c_tr_tile.get(cid, 0)),
            "Val (Gốc)": int(c_va.get(cid, 0)),
            "Test (Gốc)": int(c_te.get(cid, 0)),
        })
    stats_df = pd.DataFrame(rows)
    print(stats_df.to_string(index=False))
    stats_df.to_csv(OUT_DIR / "class_distribution_stats.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 88)
    print("BẢNG 2: PHÂN PHỐI KÍCH THƯỚC BIỂN BÁO THEO CHUẨN COCO (AREA = W * H)")
    print("=" * 88)
    for name, df_anns in [("Train (Gốc)", train_raw), ("Val (Gốc)", val_raw), ("Test (Gốc)", test_raw)]:
        areas = df_anns["area"]
        total = len(areas)
        n_small = int((areas < 32**2).sum())
        n_med = int(((areas >= 32**2) & (areas < 96**2)).sum())
        n_large = int((areas >= 96**2).sum())
        print(
            f"{name:12s} | Tổng: {total:5d} | "
            f"Small (<32^2): {n_small:4d} ({n_small/total*100:5.1f}%) | "
            f"Medium: {n_med:4d} ({n_med/total*100:5.1f}%) | "
            f"Large (>=96^2): {n_large:4d} ({n_large/total*100:5.1f}%)"
        )
    print("=" * 88)


if __name__ == "__main__":
    raw_json, images_df, anns_df, cats_df = load_coco_data(JSON_PATH)
    categories = raw_json["categories"]
    cat_id_to_yolo = {
        c["id"]: idx for idx, c in enumerate(sorted(categories, key=lambda x: x["id"]))
    }

    # 1. Chia tập chống rò rỉ theo street_id
    train_df, val_df, test_df = split_dataset_no_leakage(images_df, anns_df)

    # 2. Xuất tập gốc (Train_raw dùng chạy Baseline Ablation Study; Val_raw & Test_raw dùng SAHI)
    train_anns_raw = export_raw_split(train_df, anns_df, "train_raw", OUT_DIR, categories, cat_id_to_yolo)
    val_anns_raw = export_raw_split(val_df, anns_df, "val_raw", OUT_DIR, categories, cat_id_to_yolo)
    test_anns_raw = export_raw_split(test_df, anns_df, "test_raw", OUT_DIR, categories, cat_id_to_yolo)

    # 3. Copy-Paste lớp hiếm trên tập Train
    temp_cp_dir = OUT_DIR / "_temp_copypaste"
    train_anns_cp = apply_copy_paste(train_df, train_anns_raw, temp_cp_dir)

    # 4. Tiling tập Train (+Copy-Paste) và Val_tiled (giữ 100% mảnh, không Copy-Paste)
    train_anns_tiled = tile_and_export_split(
        train_df, train_anns_cp, temp_cp_dir, OUT_DIR, "train_tiled",
        categories, cat_id_to_yolo, bg_keep_ratio=TRAIN_BG_KEEP_RATIO
    )
    shutil.rmtree(temp_cp_dir)  # Dọn thư mục tạm

    tile_and_export_split(
        val_df, val_anns_raw, IMG_DIR, OUT_DIR, "val_tiled",
        categories, cat_id_to_yolo, bg_keep_ratio=1.0
    )

    # 5. Tạo file YAML và in bảng thống kê cho báo cáo ACL
    create_yolo_yamls(OUT_DIR, categories, cat_id_to_yolo)
    print_report_statistics(
        categories, train_anns_raw, train_anns_cp, train_anns_tiled, val_anns_raw, test_anns_raw
    )
    print(f"\n[HOÀN TẤT] Toàn bộ dữ liệu và file thống kê đã lưu tại: {OUT_DIR.resolve()}")