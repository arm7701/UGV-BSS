import os
import json
import time
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

torch.set_num_threads(4)

DATASET_YAML = "/home/arm/hailo-project/datasets/weapon_yolo_dataset/data.yaml"
BASE_PT = "/home/arm/hailo-project/models/base_weapon_yolov8n.pt"
RUNS_DIR = Path("/home/arm/hailo-project/models/runs")
FINAL_PT = Path("/home/arm/hailo-project/models/yolov8n_weapon_ieee_best.pt")
FINAL_ONNX = Path("/home/arm/hailo-project/models/weapon_yolov8n.onnx")
FINAL_ONNX_COPY = Path("/home/arm/hailo-project/models/yolov8n_weapon_ieee.onnx")
REPORT_JSON = Path("/home/arm/hailo-project/models/ieee_evaluation_report.json")
ARTIFACT_DIR = Path("/home/arm/.gemini/antigravity/brain/c70caecd-2022-4c63-b739-9cdbe252bc5c")

def main():
    print("=" * 75)
    print("🚀 STEP 2: TRAINING YOLOv8 MULTI-WEAPON MODEL (650 IMAGES, IEEE STANDARD)")
    print("=" * 75)

    t_start = time.time()
    model = YOLO(BASE_PT)

    # Fine-tune top feature block + detection head (freeze=21) with zero warmup bias shock
    train_results = model.train(
        data=DATASET_YAML,
        epochs=3,
        imgsz=320,
        batch=16,
        freeze=21,
        lr0=0.00015,
        lrf=0.1,
        warmup_epochs=0.0,
        warmup_bias_lr=0.00005,
        optimizer="AdamW",
        weight_decay=0.0005,
        mosaic=0.0,
        erasing=0.0,
        fliplr=0.5,
        workers=0,
        device="cpu",
        amp=False,
        plots=True,
        project=str(RUNS_DIR),
        name="yolov8n_weapon_ieee",
        exist_ok=True,
        verbose=True
    )
    train_duration = time.time() - t_start
    run_dir = RUNS_DIR / "yolov8n_weapon_ieee"
    best_pt_path = run_dir / "weights" / "best.pt"
    if not best_pt_path.exists():
        best_pt_path = run_dir / "weights" / "last.pt"

    shutil.copy(str(best_pt_path), str(FINAL_PT))
    print(f"\n✅ Training finished in {train_duration:.1f}s -> Saved PyTorch model: {FINAL_PT}")

    # Evaluate using IEEE Object Detection Benchmark Metrics on Validation Set
    print("\n📊 Running IEEE Standard Validation Benchmark...")
    best_model = YOLO(str(FINAL_PT))
    val_metrics = best_model.val(
        data=DATASET_YAML,
        imgsz=320,
        batch=16,
        workers=0,
        device="cpu",
        plots=True
    )

    mp = float(val_metrics.box.mp)
    mr = float(val_metrics.box.mr)
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    f1 = (2.0 * mp * mr) / max(1e-6, (mp + mr))

    per_class = {}
    for idx, cname in best_model.names.items():
        if idx < len(val_metrics.box.ap50):
            p_i = float(val_metrics.box.p[idx])
            r_i = float(val_metrics.box.r[idx])
            f1_i = (2.0 * p_i * r_i) / max(1e-6, (p_i + r_i))
            ap50_i = float(val_metrics.box.ap50[idx])
            ap_i = float(val_metrics.box.ap[idx])
            per_class[cname] = {
                "Precision": round(p_i, 4),
                "Recall": round(r_i, 4),
                "F1_Score": round(f1_i, 4),
                "mAP50": round(ap50_i, 4),
                "mAP50_95": round(ap_i, 4),
            }

    # Export to ONNX (640x640 input for 4-Quadrant Multi-Person Mosaic compatibility)
    print("\n📦 Exporting trained YOLOv8 model to ONNX (imgsz=640, opset=12)...")
    exported_onnx = best_model.export(format="onnx", imgsz=640, opset=12, half=False, simplify=False)
    shutil.copy(str(exported_onnx), str(FINAL_ONNX))
    shutil.copy(str(exported_onnx), str(FINAL_ONNX_COPY))
    print(f"✅ Exported ONNX model saved to: {FINAL_ONNX}")

    # Copy plots (PR Curve, Confusion Matrix, Results) to Artifacts Directory
    for plot_name in ["BoxPR_curve.png", "BoxF1_curve.png", "confusion_matrix.png", "results.png", "val_batch0_pred.jpg"]:
        src_p = run_dir / plot_name
        if src_p.exists():
            shutil.copy(str(src_p), str(ARTIFACT_DIR / f"ieee_{plot_name}"))

    report = {
        "dataset_total_images": 650,
        "train_images": 520,
        "val_images": 130,
        "base_architecture": "YOLOv8n (Ultralytics 8.4)",
        "training_time_sec": round(train_duration, 1),
        "ieee_metrics_overall": {
            "Precision": round(mp, 4),
            "Recall": round(mr, 4),
            "F1_Score": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "per_class_metrics": per_class,
        "saved_models": {
            "pytorch_pt": str(FINAL_PT),
            "onnx_model": str(FINAL_ONNX),
        }
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 75)
    print("🏆 IEEE STANDARD EVALUATION REPORT:")
    print(json.dumps(report, indent=2))
    print("=" * 75)

if __name__ == "__main__":
    main()
