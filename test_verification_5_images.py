import cv2, os, torch, numpy as np
from ultralytics import YOLO
import sys
sys.path.insert(0, r'c:\Users\Woradech\Documents\Construction-Site-Safety-PPE-Detection-V2\Model-Deployment')
from ppe_stabilizer import suppress_duplicates, get_category
from app import verify_safety_vest_color, verify_person_ppe_compliance

paths = [
    (1, 'Baby / Sofa', r'C:\Users\Woradech\.gemini\antigravity\brain\a6ad68e2-8a8b-4d1b-8d7a-b834ac552724\.user_uploaded\media_1795846230873_5e324565.jpg'),
    (2, 'Power Pole Worker (Camo)', r'C:\Users\Woradech\.gemini\antigravity\brain\a6ad68e2-8a8b-4d1b-8d7a-b834ac552724\.user_uploaded\media_1795846242895_dfb6d73a.jpg'),
    (3, 'Security Guard (Full PPE)', r'C:\Users\Woradech\.gemini\antigravity\brain\a6ad68e2-8a8b-4d1b-8d7a-b834ac552724\.user_uploaded\media_1795846251374_7dd27327.jpg'),
    (4, 'Concrete Worker (Bending)', r'C:\Users\Woradech\.gemini\antigravity\brain\a6ad68e2-8a8b-4d1b-8d7a-b834ac552724\.user_uploaded\media_1795846263169_90105dc1.jpg'),
    (5, 'Bicycle Beach (White Shirt)', r'C:\Users\Woradech\.gemini\antigravity\brain\a6ad68e2-8a8b-4d1b-8d7a-b834ac552724\.user_uploaded\media_1795846278420_fc36eb18.jpg')
]

model = YOLO(r'Model-Training\Outputs\runs\detect\yolov8s_ppe_css_200_epochs\weights\best.pt')

excluded = ['vehicle', 'machinery', 'excavator', 'ladder', 'truck', 'sedan', 'van', 'bus', 'semi', 'trailer', 'loader', 'hydrant', 'suv', 'cone', 'saw', 'welding', 'extinguisher', 'net']
ppe_ids = [cid for cid, n in model.names.items() if not any(ex in n.lower() for ex in excluded) and 'mask' not in n.lower()]

print('='*70)
print('END-TO-END VERIFICATION TEST ON ALL 5 USER IMAGES')
print('='*70)

for idx, label, p in paths:
    img = cv2.imread(p)
    results = model(img, conf=0.20, iou=0.45, classes=ppe_ids, agnostic_nms=True, verbose=False)
    
    detections = []
    for b_i, b in enumerate(results[0].boxes):
        cls_id = int(b.cls[0])
        name = model.names[cls_id]
        conf = float(b.conf[0])
        bbox = [round(float(v), 1) for v in b.xyxy[0].tolist()]
        
        # Color verification on vest
        if name in ['Safety Vest', 'Vest']:
            is_v, r, s = verify_safety_vest_color(img, bbox)
            if not is_v:
                name = 'NO-Safety Vest'
        
        is_neg = name.lower().startswith(('no-', 'no ', 'no_'))
        detections.append({
            'id': b_i,
            'class': name,
            'confidence': round(conf * 100, 1),
            'is_violation': is_neg,
            'bbox': bbox
        })
    
    # Inferred fallback check
    inferred = verify_person_ppe_compliance(detections, img.shape)
    detections.extend(inferred)
    
    # Suppression of duplicate boxes
    clean_detections = suppress_duplicates(detections, iou_thresh=0.25, io_min_thresh=0.45)
    
    violations = [d['class'] for d in clean_detections if d.get('is_violation')]
    compliances = [d['class'] for d in clean_detections if not d.get('is_violation') and d['class'] != 'Person']
    status = 'VIOLATION' if violations else ('COMPLIANT' if compliances else 'SCENE_ONLY')
    
    print(f'\n--- Image {idx}: {label} ---')
    print(f'Final Status: {status}')
    for d in clean_detections:
        viol_tag = '[VIOLATION]' if d.get('is_violation') else ('[COMPLIANT]' if d['class'] != 'Person' else '[WORKER]')
        print(f"  {viol_tag:12s} {d['class']:16s} ({d['confidence']} pct) | Box: {d['bbox']}")
