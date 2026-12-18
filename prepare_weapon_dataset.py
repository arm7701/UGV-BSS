import os
import glob
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(4)

DATASET_ROOT = Path("/home/arm/hailo-project/datasets/weapon_yolo_dataset")
M1_PATH = "/home/arm/hailo-project/models/base_weapon_yolov8n.pt"
M2_PATH = "/home/arm/hailo-project/models/subh_threat_yolov8n.pt"

def fuse_weapon_boxes(boxes_cls_scores, iou_thresh=0.45):
    """
    Merge and deduplicate weapon bounding boxes from Dual-Teacher Ensemble (Handgun/Knife + Rifle/LongGun/Dagger)
    Input items: (cid, xc, yc, w, h, conf)
    """
    if not boxes_cls_scores:
        return []
    out = []
    for target_cid in (0, 1):
        items = [x for x in boxes_cls_scores if x[0] == target_cid]
        if not items:
            continue
        nms_b = []
        scores = []
        for _, xc, yc, w, h, conf in items:
            x1 = (xc - w / 2.0) * 416.0
            y1 = (yc - h / 2.0) * 416.0
            bw = w * 416.0
            bh = h * 416.0
            nms_b.append([int(x1), int(y1), int(bw), int(bh)])
            scores.append(float(conf))
        idxs = cv2.dnn.NMSBoxes(nms_b, scores, 0.25, iou_thresh)
        if len(idxs) > 0:
            for i in idxs:
                ii = int(i) if not isinstance(i, (list, tuple, np.ndarray)) else int(i[0])
                _, xc, yc, w, h, _ = items[ii]
                out.append((target_cid, xc, yc, w, h))
    return out

def main():
    print("=" * 75)
    print("🔬 STEP 1B: VERIFYING & ALIGNING 650-IMAGE MULTI-WEAPON LABELS")
    print("=" * 75)

    m1 = YOLO(M1_PATH)  # {0: 'pistol', 1: 'knife'}
    m2 = YOLO(M2_PATH)  # {0: 'Gun', 1: 'explosion', 2: 'grenade', 3: 'knife'}

    # Remove old label caches
    for cache_f in DATASET_ROOT.glob("labels/*.cache"):
        cache_f.unlink()

    stats = {"train_imgs": 0, "val_imgs": 0, "firearm_boxes": 0, "sharp_boxes": 0}

    for split in ["train", "val"]:
        img_paths = sorted(glob.glob(str(DATASET_ROOT / "images" / split / "*.jpg")))
        batch_size = 32
        for bi in range(0, len(img_paths), batch_size):
            batch_imgs = img_paths[bi : bi + batch_size]
            res1 = m1.predict(batch_imgs, imgsz=320, conf=0.26, verbose=False)
            res2 = m2.predict(batch_imgs, imgsz=320, conf=0.28, verbose=False)

            for img_p, r1, r2 in zip(batch_imgs, res1, res2):
                lbl_p = Path(img_p.replace("/images/", "/labels/").replace(".jpg", ".txt"))
                raw_cands = []

                # Teacher 1: Pistols & Knives
                for c, b, conf in zip(r1.boxes.cls, r1.boxes.xywhn, r1.boxes.conf):
                    cid = int(c)
                    xc, yc, w, h = [float(v) for v in b]
                    if cid in (0, 1) and (w * h) >= 0.001:
                        raw_cands.append((cid, xc, yc, w, h, float(conf)))

                # Teacher 2: Rifles, Shotguns, Heavy Guns (0 -> 0) & Daggers/Knives (3 -> 1)
                for c, b, conf in zip(r2.boxes.cls, r2.boxes.xywhn, r2.boxes.conf):
                    cid_raw = int(c)
                    xc, yc, w, h = [float(v) for v in b]
                    if cid_raw == 0 and (w * h) >= 0.001:
                        raw_cands.append((0, xc, yc, w, h, float(conf)))
                    elif cid_raw == 3 and (w * h) >= 0.001:
                        raw_cands.append((1, xc, yc, w, h, float(conf)))

                fused = fuse_weapon_boxes(raw_cands)

                # If neither teacher fired at 0.26, keep existing label if reasonable size
                if not fused and lbl_p.exists():
                    for line in open(lbl_p).read().splitlines():
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cid = int(parts[0])
                            xc, yc, w, h = [float(v) for v in parts[1:]]
                            if 0.002 <= (w * h) <= 0.85:
                                fused.append((cid, xc, yc, w, h))

                with open(lbl_p, "w", encoding="utf-8") as f:
                    for cid, xc, yc, w, h in fused:
                        xc = min(0.999, max(0.001, xc))
                        yc = min(0.999, max(0.001, yc))
                        w = min(0.999, max(0.002, w))
                        h = min(0.999, max(0.002, h))
                        f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                        if cid == 0:
                            stats["firearm_boxes"] += 1
                        else:
                            stats["sharp_boxes"] += 1

                stats[f"{split}_imgs"] += 1

    print(f"✅ Verified & Aligned 650-Image Multi-Weapon Dataset:")
    print(f"   - Total Images    : {stats['train_imgs'] + stats['val_imgs']} (Train: {stats['train_imgs']}, Val: {stats['val_imgs']})")
    print(f"   - Firearm Boxes   : {stats['firearm_boxes']} (Pistols, Handguns, Rifles, Shotguns, Long Guns)")
    print(f"   - Sharp/Knife Box : {stats['sharp_boxes']} (Knives, Daggers, Blades, Sharp Weapons)")

if __name__ == "__main__":
    main()
