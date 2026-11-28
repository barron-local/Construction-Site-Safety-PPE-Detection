import os
import glob
import time
import cv2
import numpy as np
from ultralytics import YOLO

# 1. Models
OLD_MODEL_PATH = "Model-Deployment/production_models/yolov8s_master_200epochs.pt"
NEW_MODEL_PATH = "Model-Deployment/production_models/yolo11m_custom_sota_colab.pt"
PERSON_BACKBONE_PATH = "yolo11n.pt"

TEST_IMAGES_DIR = "Model-Training/Dataset/test/images"
TEST_LABELS_DIR = "Model-Training/Dataset/test/labels"
OUT_DIR = "Model-Deployment/static/vs_benchmark_results"
os.makedirs(OUT_DIR, exist_ok=True)

# 2. Dataset classes mapping
DATASET_CLASSES = {
    0: 'Hardhat',
    1: 'Mask',
    2: 'NO-Hardhat',
    3: 'NO-Mask',
    4: 'NO-Safety Vest',
    5: 'Person',
    6: 'Safety Cone',
    7: 'Safety Vest',
    8: 'machinery',
    9: 'vehicle'
}

# 4 Core PPE classes to evaluate
CORE_CLASSES = ['Hardhat', 'NO-Hardhat', 'Safety Vest', 'NO-Safety Vest']

def normalize_class_name(name):
    clean = name.replace('-', ' ').replace('_', ' ').strip().title()
    if clean in ['Safety Vest', 'Vest']:
        return 'Safety Vest'
    if clean in ['No Safety Vest', 'No Vest']:
        return 'NO-Safety Vest'
    if clean in ['Hardhat', 'Helmet']:
        return 'Hardhat'
    if clean in ['No Hardhat', 'No Helmet']:
        return 'NO-Hardhat'
    if clean in ['Person', 'Worker']:
        return 'Person'
    return clean

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

print("[INFO] Loading Models...")
old_model = YOLO(OLD_MODEL_PATH)
new_model = YOLO(NEW_MODEL_PATH)
person_detector = YOLO(PERSON_BACKBONE_PATH)

# Read all ground truth labels
img_files = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.*")))
print(f"[INFO] Found {len(img_files)} test images in {TEST_IMAGES_DIR}")

# Accumulators for metrics
# TP, FP, FN per class for iou >= 0.50
stats_old = {cls: {'tp': 0, 'fp': 0, 'fn': 0, 'gt': 0, 'conf_sum': 0.0} for cls in CORE_CLASSES}
stats_new = {cls: {'tp': 0, 'fp': 0, 'fn': 0, 'gt': 0, 'conf_sum': 0.0} for cls in CORE_CLASSES}

total_time_old = 0.0
total_time_new = 0.0

interesting_samples = []

for idx, img_path in enumerate(img_files):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(TEST_LABELS_DIR, base_name + ".txt")
    
    img = cv2.imread(img_path)
    if img is None:
        continue
    h_img, w_img = img.shape[:2]
    
    # Ground truth parsing
    gts = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_idx = int(parts[0])
                cls_raw = DATASET_CLASSES.get(cls_idx, 'unknown')
                norm_cls = normalize_class_name(cls_raw)
                if norm_cls in CORE_CLASSES:
                    xc, yc, w, h = [float(x) for x in parts[1:5]]
                    x1 = (xc - w / 2.0) * w_img
                    y1 = (yc - h / 2.0) * h_img
                    x2 = (xc + w / 2.0) * w_img
                    y2 = (yc + h / 2.0) * h_img
                    gts.append({'class': norm_cls, 'box': [x1, y1, x2, y2], 'matched_old': False, 'matched_new': False})

    for gt in gts:
        stats_old[gt['class']]['gt'] += 1
        stats_new[gt['class']]['gt'] += 1

    # Inference OLD Model
    t0 = time.time()
    res_old = old_model(img, conf=0.25, verbose=False)[0]
    total_time_old += (time.time() - t0)

    preds_old = []
    for b in res_old.boxes:
        c_name = normalize_class_name(old_model.names[int(b.cls[0])])
        if c_name in CORE_CLASSES:
            preds_old.append({
                'class': c_name,
                'conf': float(b.conf[0]),
                'box': [float(v) for v in b.xyxy[0].cpu().numpy()]
            })

    # Inference NEW Model (+ Person ensemble if needed)
    t0 = time.time()
    res_new = new_model(img, conf=0.25, verbose=False)[0]
    total_time_new += (time.time() - t0)

    preds_new = []
    for b in res_new.boxes:
        c_name = normalize_class_name(new_model.names[int(b.cls[0])])
        if c_name in CORE_CLASSES:
            preds_new.append({
                'class': c_name,
                'conf': float(b.conf[0]),
                'box': [float(v) for v in b.xyxy[0].cpu().numpy()]
            })

    # Evaluate OLD
    matched_gt_old = set()
    for pred in preds_old:
        p_cls = pred['class']
        p_box = pred['box']
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, gt in enumerate(gts):
            if g_idx in matched_gt_old:
                continue
            if gt['class'] == p_cls:
                iou = calculate_iou(p_box, gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
        if best_iou >= 0.45 and best_gt_idx >= 0:
            matched_gt_old.add(best_gt_idx)
            stats_old[p_cls]['tp'] += 1
            stats_old[p_cls]['conf_sum'] += pred['conf']
        else:
            stats_old[p_cls]['fp'] += 1

    for g_idx, gt in enumerate(gts):
        if g_idx not in matched_gt_old:
            stats_old[gt['class']]['fn'] += 1

    # Evaluate NEW
    matched_gt_new = set()
    for pred in preds_new:
        p_cls = pred['class']
        p_box = pred['box']
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, gt in enumerate(gts):
            if g_idx in matched_gt_new:
                continue
            if gt['class'] == p_cls:
                iou = calculate_iou(p_box, gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
        if best_iou >= 0.45 and best_gt_idx >= 0:
            matched_gt_new.add(best_gt_idx)
            stats_new[p_cls]['tp'] += 1
            stats_new[p_cls]['conf_sum'] += pred['conf']
        else:
            stats_new[p_cls]['fp'] += 1

    for g_idx, gt in enumerate(gts):
        if g_idx not in matched_gt_new:
            stats_new[gt['class']]['fn'] += 1

    # Save visual comparison for sample images
    if idx < 6 or (len(preds_new) > len(preds_old)):
        # Render Side-by-Side
        vis_old = img.copy()
        for p in preds_old:
            x1, y1, x2, y2 = [int(v) for v in p['box']]
            col = (0, 0, 240) if 'NO-' in p['class'] else (0, 220, 0)
            cv2.rectangle(vis_old, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis_old, f"{p['class']} {int(p['conf']*100)}%", (x1, max(15, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
        cv2.putText(vis_old, f"OLD: YOLOv8s ({len(preds_old)} items)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        vis_new = img.copy()
        for p in preds_new:
            x1, y1, x2, y2 = [int(v) for v in p['box']]
            col = (0, 0, 240) if 'NO-' in p['class'] else (0, 220, 0)
            cv2.rectangle(vis_new, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis_new, f"{p['class']} {int(p['conf']*100)}%", (x1, max(15, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
        cv2.putText(vis_new, f"NEW: YOLO11m SOTA ({len(preds_new)} items)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Concat horizontal
        sbs = np.hstack([vis_old, vis_new])
        save_name = f"vs_{idx+1}_{base_name}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, save_name), sbs)
        interesting_samples.append(save_name)

print("\n======================= BENCHMARK SUMMARY (82 TEST IMAGES) =======================")
print(f"Total Test Images Evaluated: {len(img_files)}")
print(f"Average Inference Time per Image:")
print(f"  - OLD Model (YOLOv8s):   {total_time_old / len(img_files) * 1000:.1f} ms")
print(f"  - NEW Model (YOLO11m):   {total_time_new / len(img_files) * 1000:.1f} ms")

print("\n----------------------------- METRICS PER CLASS -----------------------------")
header = f"{'Class':<16} | {'Model':<12} | {'GT':<4} | {'TP':<4} | {'FP':<4} | {'FN':<4} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}"
print(header)
print("-" * len(header))

summary_table = []

for cls in CORE_CLASSES:
    # Old
    o = stats_old[cls]
    p_old = o['tp'] / max(1, (o['tp'] + o['fp']))
    r_old = o['tp'] / max(1, (o['tp'] + o['fn']))
    f1_old = 2 * p_old * r_old / max(1e-6, (p_old + r_old))
    print(f"{cls:<16} | {'OLD (v8s)':<12} | {o['gt']:<4} | {o['tp']:<4} | {o['fp']:<4} | {o['fn']:<4} | {p_old*100:<9.1f}% | {r_old*100:<9.1f}% | {f1_old*100:<9.1f}%")
    
    # New
    n = stats_new[cls]
    p_new = n['tp'] / max(1, (n['tp'] + n['fp']))
    r_new = n['tp'] / max(1, (n['tp'] + n['fn']))
    f1_new = 2 * p_new * r_new / max(1e-6, (p_new + r_new))
    print(f"{'':<16} | {'NEW (11m)':<12} | {n['gt']:<4} | {n['tp']:<4} | {n['fp']:<4} | {n['fn']:<4} | {p_new*100:<9.1f}% | {r_new*100:<9.1f}% | {f1_new*100:<9.1f}%")
    print("-" * len(header))

    summary_table.append({
        'class': cls,
        'old_p': p_old, 'old_r': r_old, 'old_f1': f1_old,
        'new_p': p_new, 'new_r': r_new, 'new_f1': f1_new,
        'gt': o['gt']
    })

# Overall Macro Averages
macro_f1_old = np.mean([stats_old[c]['tp'] / max(1, stats_old[c]['tp'] + 0.5*(stats_old[c]['fp'] + stats_old[c]['fn'])) for c in CORE_CLASSES])
macro_f1_new = np.mean([stats_new[c]['tp'] / max(1, stats_new[c]['tp'] + 0.5*(stats_new[c]['fp'] + stats_new[c]['fn'])) for c in CORE_CLASSES])

print(f"\n🏆 MACRO F1-SCORE ACROSS ALL 4 CORE PPE CLASSES:")
print(f"  - OLD Model (YOLOv8s Master):      {macro_f1_old*100:.2f}%")
print(f"  - NEW Model (YOLO11m Custom SOTA): {macro_f1_new*100:.2f}% (Delta: {(macro_f1_new - macro_f1_old)*100:+.2f}%)")
print(f"[INFO] Side-by-side comparison images saved to: {OUT_DIR}")
