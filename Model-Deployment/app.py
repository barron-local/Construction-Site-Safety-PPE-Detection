from flask import Flask, render_template, Response, jsonify, request, send_file, redirect, make_response, session
import csv
import io
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
from ultralytics import YOLO
import sqlite3
from datetime import datetime, timedelta
import os
import threading
import time
from PIL import Image
from detection_logic import InstanceDetector, ComplianceChecker, SnapshotManager
from database import Database
from kiosk_logic import KioskSession
from hardware import HardwareLink
from ppe_stabilizer import PPETemporalStabilizer, box_intersection_ratio, suppress_duplicates
import torch
import checklog
import json
import subprocess
from line_notifier import LineNotifier
from discord_notifier import DiscordNotifier

app = Flask(__name__)
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
if os.path.exists(_env_path):
    with open(_env_path, encoding='utf-8') as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith('#') and '=' in _line:
                _k, _v = _line.split('=', 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY', 'ppe-safety-secret-key')
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

model = None
camera = None
streaming = False
stream_lock = threading.Lock()
dev_mode = False
db = Database()
instance_detector = InstanceDetector()
compliance_checker = ComplianceChecker()
snapshot_manager = SnapshotManager()
kiosk = KioskSession()
hardware = HardwareLink()
checklog.init()
recorder = checklog.CheckRecorder()
line_notifier = LineNotifier(settings_provider=lambda: current_settings)
discord_notifier = DiscordNotifier(settings_provider=lambda: current_settings)
ppe_stabilizer = PPETemporalStabilizer(iou_match_thresh=0.35, max_grace_frames=5, alpha=0.72)

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings.json')
DEFAULT_SETTINGS = {
    'required_ppe': {
        'helmet': True,
        'vest': True,
        'mask': False
    },
    'non_compliance_delay': 3,
    'instance_reset_timeout': 5,
    'detection_mode': 'single',  # 'single' or 'multi'
    'camera_index': 1,
    'camera_source_type': 'local',  # 'local' or 'ip'
    'ip_camera_url': '',
    'camera_width': 640,
    'camera_height': 320,
    'device': 'gpu',
    'use_fp16': True,            # เปิด FP16 (Half-Precision) อัตโนมัติเมื่อรันบน GPU
    'selected_model': 'yolov8s_master',  # 'yolov8s_master' (โมเดลเดิมเสถียร), 'yolo11m_custom_sota', 'yolo11x_sota'
    'helmet_detection_mode': 'normal',  # 'normal' (แบบปกติเหมือนเดิม) or 'color_assist' (ใช้สีช่วยตัดสินใจหมวกนิรภัย)
    'kiosk_pass_history_mode': 'latest',  # 'latest' or 'all'
    'anti_spoof_enabled': True,
    'save_fail_image': True,  # บันทึกภาพถ่ายลงฐานข้อมูลเมื่อผลตรวจไม่ผ่าน (True/False)
    'show_test_scenarios': False,  # ควบคุมการแสดงผลแถบเลือกภาพทดสอบจำลองบนหน้า /kiosk
    'ok_gesture_enabled': True,  # เปิด/ปิดการทำท่า OK หน้ากล้องเพื่อกดเริ่มตรวจบนหน้า /kiosk
    'ok_gesture_type': 'ok',     # รูปแบบท่ามือ: 'ok', 'thumb_up', 'open_palm'
    'ok_hold_ms': 900,           # ระยะเวลาค้างท่า OK (มิลลิวินาที)
    'ok_hand_confidence': 0.7,   # ความมั่นใจขั้นต่ำในการตรวจจับมือท่า OK (0.3 - 0.95)
    'auth_mode': 'qr',           # 'qr' (สแกน QR Code) or 'face' (สแกนใบหน้า Face ID)
    'line_notify': {
        'enabled': True,
        'channel_token': 'M1HjE50YXcJSL2hj6sNPqSdAveY8+SZ7FCav7MRBKOwXexzGqytHsDYQRr9GtyfQKG7rhffbmaH3OdfVMV0ZMnqvaDpcz0kiYzm3IPPh2pXuQaXa5x8aqoKHDl9tR8xRIEEpqBTu+wQC+0pbVyZCtgdB04t89/1O/w1cDnyilFU=',
        'destination_id': 'C004b1372cc74832e97cf90a8a8df66b2',
        'notify_on_pass': True,
        'notify_on_fail': True,
        'public_base_url': ''
    }
}

def load_settings():
    """Load settings from file or return defaults"""
    cfg = DEFAULT_SETTINGS.copy()
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, 'r') as f:
                saved = json.load(f)
                if isinstance(saved, dict):
                    cfg.update(saved)
                    return cfg
    except Exception as e:
        print(f"Error loading settings: {e}")
    return cfg

def save_settings_to_file(settings):
    """Save settings to file"""
    try:
        with open(SETTINGS_FILE, 'w') as f:
            json.dump(settings, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving settings: {e}")
        return False

current_settings = load_settings()

cap_verifier = None

def get_inference_device():
    """Detect and return device based on settings or system availability"""
    target = current_settings.get('device', 'gpu')
    if target == 'cpu':
        return 'cpu', "CPU (Standard Mode)"
    
    # Try GPU if requested or default
    try:
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            return 0, f"CUDA (GPU: {dev_name})"
    except Exception:
        pass
    return 'cpu', "CPU (Standard Mode)"

def get_available_models():
    """Return dictionary of available production PPE detection models in production_models/"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    prod_dir = os.path.join(base_dir, 'production_models')
    os.makedirs(prod_dir, exist_ok=True)
    
    # Standard Verified Production Models
    registry = {
        'yolov8s_master': {
            'id': 'yolov8s_master',
            'name': 'YOLOv8s Master 200-Epoch (โมเดลเดิม Custom Site Dataset)',
            'path': os.path.join(prod_dir, 'yolov8s_master_200epochs.pt'),
            'arch': 'YOLOv8 Small (200 Epochs)',
            'desc': 'โมเดลเดิมที่ผ่านการเทรนบนไซต์งานจริง 200 epochs น้ำหนักเบา ความเร็วสูง เสถียร',
            'classes': ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Vest']
        },
        'yolo11m_custom_sota': {
            'id': 'yolo11m_custom_sota',
            'name': 'YOLO11m SOTA Custom (โมเดลใหม่ 4-Class Focus จาก Colab)',
            'path': os.path.join(prod_dir, 'yolo11m_custom_sota_colab.pt'),
            'arch': 'YOLO11 Medium SOTA (800px)',
            'desc': 'โมเดล YOLO11m รุ่นใหม่ล่าสุด โฟกัสเฉพาะหมวกและเสื้อกั๊ก 4 คลาส ความแม่นยำสูงพิเศษ',
            'classes': ['Hardhat', 'NO-Hardhat', 'Safety-Vest', 'NO-Safety-Vest']
        },
        'yolo11x_sota': {
            'id': 'yolo11x_sota',
            'name': 'YOLO11x PPE Enterprise SOTA (สถาปัตยกรรมระดับโลก Extra-Large)',
            'path': os.path.join(prod_dir, 'yolo11x_ppe_sota_enterprise.pt'),
            'arch': 'YOLO11 Extra-Large',
            'desc': 'สถาปัตยกรรม YOLO11x พารามิเตอร์สูงสุด ตรวจจับหมวก เสื้อกั๊ก คนงาน คมชัดที่สุด',
            'classes': ['helmet', 'no-helmet', 'vest', 'no-vest', 'person']
        },
        'safesight_19cls': {
            'id': 'safesight_19cls',
            'name': 'SafeSight Comprehensive (19 Classes - รองรับ Mask & Boots)',
            'path': os.path.join(prod_dir, 'yolov8_safesight_19cls_comprehensive.pt'),
            'arch': 'YOLOv8 Comprehensive',
            'desc': 'ครอบคลุม 19 คลาส ตรวจจับ Hardhat, Vest, Mask, Boots, Gloves ครบถ้วน',
            'classes': ['Hard_hat', 'Vest', 'Mask', 'Boots', 'Glove', 'No-Helmet', 'No-Vest', 'No-Mask', 'Worker']
        }
    }
    
    # Map of known filenames to avoid duplication
    known_paths = {os.path.abspath(v['path']): k for k, v in registry.items()}
    
    # Auto-scan any extra .pt files placed directly into production_models
    for fname in os.listdir(prod_dir):
        if fname.endswith('.pt'):
            abs_p = os.path.abspath(os.path.join(prod_dir, fname))
            if abs_p not in known_paths and fname not in ['yolov8s_ppe_model_with_cap_class.pt']:
                fkey = os.path.splitext(fname)[0]
                registry[fkey] = {
                    'id': fkey,
                    'name': f'โมเดลนำเข้า: {fname}',
                    'path': abs_p,
                    'arch': 'YOLO Custom Model',
                    'desc': f'ไฟล์โมเดลที่นำเข้ามาใส่ในโฟลเดอร์ production_models/{fname}',
                    'classes': ['PPE-Objects']
                }
                
    return registry

def load_model(model_key=None):
    """Load selected PPE Model + Dedicated Cap Verifier + Ultra-fast Person Backbone on GPU/CUDA or CPU"""
    global model, cap_verifier, person_detector, current_settings
    models_registry = get_available_models()
    if model_key is None:
        model_key = current_settings.get('selected_model', 'yolo11x_sota')
    
    selected_info = models_registry.get(model_key)
    if not selected_info or not os.path.exists(selected_info['path']):
        # Fallback to yolov8s_master if selected model is not yet downloaded
        model_key = 'yolov8s_master'
        selected_info = models_registry[model_key]

    current_settings['selected_model'] = model_key
    model_path = selected_info['path']
    backend = current_settings.get('inference_backend', 'pt')
    if backend == 'engine':
        engine_path = os.path.splitext(model_path)[0] + '.engine'
        if torch.cuda.is_available() and os.path.exists(engine_path):
            model_path = engine_path
        else:
            print(f"[!] [TENSORRT] Fallback to .pt (CUDA={torch.cuda.is_available()}, engine_exists={os.path.exists(engine_path)})")
    
    cap_model_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__),
        '../Model-Training/Outputs/runs/detect/yolov8s_ppe_model_with_cap_class/weights/best.pt'
    ))
    person_backbone_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../yolo11n.pt'))
    if not os.path.exists(person_backbone_path):
        person_backbone_path = os.path.abspath('yolo11n.pt')
    
    device_id, device_label = get_inference_device()
    print(f"[+] [ACCELERATION] Using Device: {device_label}")
    print(f"[+] [MODEL-SWITCH] Active Model: {selected_info['name']} ({model_path})")

    if os.path.exists(model_path):
        model = YOLO(model_path)
        if not model_path.endswith('.engine'):
            try:
                model.to(device_id)
            except Exception as e:
                print(f"Warning: could not move model to {device_id}: {e}")
    else:
        raise FileNotFoundError(f"[-] Critical: PPE model not found at {model_path}")

    if os.path.exists(cap_model_path):
        cap_verifier = YOLO(cap_model_path)
        try:
            cap_verifier.to(device_id)
        except Exception as e:
            print(f"Warning: could not move cap verifier to {device_id}: {e}")

    # Load high-speed Person detector backbone (ensures Person class is always available)
    if os.path.exists(person_backbone_path):
        try:
            person_detector = YOLO(person_backbone_path)
            person_detector.to(device_id)
            print(f"[+] [PERSON-BACKBONE] Loaded {person_backbone_path}")
        except Exception as e:
            print(f"Warning: could not initialize person backbone: {e}")

def _query_cap_verifier(img, head_box, skip_clahe_if_bright=False):
    """Run cap_verifier on padded headwear crop and return (max_cap, max_hardhat, max_no_hardhat)."""
    global cap_verifier
    if cap_verifier is None or img is None:
        return 0.0, 0.0, 0.0
    try:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in head_box]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        # Ensure minimum absolute padding so distant/small headwear captures the full visor & crown
        pad_w = max(12, int(bw * 0.30))
        pad_h = max(12, int(bh * 0.30))
        cx1 = max(0, x1 - pad_w)
        cy1 = max(0, y1 - pad_h)
        cx2 = min(w, x2 + pad_w)
        cy2 = min(h, y2 + pad_h)
        crop = img[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 15 or crop.shape[1] < 15:
            return 0.0, 0.0, 0.0

        # Contrast enhancement with CLAHE on L-channel:
        # Crucial for black/dark baseball caps which lose edge contrast & texture when distant or underexposed
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        mean_l = float(np.mean(lab[:, :, 0]))
        if not (skip_clahe_if_bright and mean_l >= 140.0):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            eval_crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            eval_crop = crop

        r = cap_verifier(eval_crop, imgsz=224, conf=0.15, device=get_inference_device()[0], verbose=False)[0]
        caps = [float(b.conf[0]) for b in r.boxes if cap_verifier.names[int(b.cls[0])].lower() == 'cap']
        hardhats = [float(b.conf[0]) for b in r.boxes if cap_verifier.names[int(b.cls[0])].lower() == 'hardhat']
        no_hardhats = [float(b.conf[0]) for b in r.boxes if cap_verifier.names[int(b.cls[0])].lower() == 'no-hardhat']
        max_c = max(caps) if caps else 0.0
        max_h = max(hardhats) if hardhats else 0.0
        max_no_h = max(no_hardhats) if no_hardhats else 0.0
        return max_c, max_h, max_no_h
    except Exception:
        return 0.0, 0.0, 0.0


def is_headwear_a_cap(img, head_box, current_class='Hardhat'):
    """
    Checks if a detected headwear box (Hardhat or NO-Hardhat) is actually a baseball cap (หมวกแก๊ป).
    Returns (is_cap: bool, confidence: float)
    """
    max_c, max_h, max_no_h = _query_cap_verifier(img, head_box, skip_clahe_if_bright=True)
    has_helmet_color, _ = verify_helmet_color_cue(img, head_box)
    if current_class.lower() in ('hardhat', 'helmet'):
        if has_helmet_color:
            return False, 0.0
        min_thresh, margin = 0.82, 0.15
    else:
        min_thresh, margin = 0.65, 0.0
    if max_c >= min_thresh and max_c > (max_h + margin) and max_c > max_no_h:
        return True, max_c
    return False, 0.0


def verify_helmet_color_cue(img, bbox):
    """
    Silent HSV color-cue analyzer for safety helmets (white & yellow domes).
    Inspects the inner crown and center dome patch to avoid background walls and faces.
    Returns (has_helmet_color: bool, matched_color: str | None)
    """
    if img is None or bbox is None:
        return False, None
    try:
        h_img, w_img = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 14 or bh < 14:
            return False, None

        # Inner crown region: excludes side walls (outer 20%) and lower face area (bottom 38%)
        cx1 = x1 + int(bw * 0.20)
        cx2 = x1 + int(bw * 0.80)
        cy1 = y1 + int(bh * 0.05)
        cy2 = y1 + int(bh * 0.62)
        crown = img[cy1:cy2, cx1:cx2]
        if crown.size == 0 or crown.shape[0] < 6 or crown.shape[1] < 6:
            return False, None

        # Tighter center dome patch to reject bare heads in front of bright white walls
        px1 = x1 + int(bw * 0.30)
        px2 = x1 + int(bw * 0.70)
        py1 = y1 + int(bh * 0.12)
        py2 = y1 + int(bh * 0.50)
        center_patch = img[py1:py2, px1:px2]
        if center_patch.size == 0 or center_patch.shape[0] < 4 or center_patch.shape[1] < 4:
            center_patch = crown

        hsv_crown = cv2.cvtColor(crown, cv2.COLOR_BGR2HSV)
        hsv_center = cv2.cvtColor(center_patch, cv2.COLOR_BGR2HSV)

        crown_area = float(crown.shape[0] * crown.shape[1])
        center_area = float(center_patch.shape[0] * center_patch.shape[1])

        # Yellow safety helmet HSV range
        yellow_crown = cv2.inRange(hsv_crown, (18, 85, 100), (36, 255, 255))
        yellow_center = cv2.inRange(hsv_center, (18, 85, 100), (36, 255, 255))
        yellow_ratio = cv2.countNonZero(yellow_crown) / crown_area
        center_yellow_ratio = cv2.countNonZero(yellow_center) / center_area
        if yellow_ratio >= 0.26 and center_yellow_ratio >= 0.30:
            return True, 'yellow'

        # White safety helmet HSV range (high brightness, low saturation; exclude warm beige/cream caps)
        white_crown = cv2.inRange(hsv_crown, (0, 0, 178), (180, 36, 255))
        bright_white_crown = cv2.inRange(hsv_crown, (0, 0, 195), (180, 28, 255))
        white_center = cv2.inRange(hsv_center, (0, 0, 178), (180, 34, 255))
        dark_center = cv2.inRange(hsv_center, (0, 0, 0), (180, 255, 75))
        skin_center = cv2.inRange(hsv_center, (0, 40, 80), (18, 175, 235))
        beige_center = cv2.inRange(hsv_center, (0, 24, 100), (28, 175, 255))

        white_ratio = cv2.countNonZero(white_crown) / crown_area
        bright_white_ratio = cv2.countNonZero(bright_white_crown) / crown_area
        center_white_ratio = cv2.countNonZero(white_center) / center_area
        center_dark_ratio = cv2.countNonZero(dark_center) / center_area
        center_skin_ratio = cv2.countNonZero(skin_center) / center_area
        center_beige_ratio = cv2.countNonZero(beige_center) / center_area
        center_mean_s = float(np.mean(hsv_center[:, :, 1]))

        if (
            white_ratio >= 0.30
            and center_white_ratio >= 0.42
            and bright_white_ratio >= 0.14
            and center_dark_ratio <= 0.28
            and center_skin_ratio <= 0.22
            and center_beige_ratio <= 0.22
            and center_mean_s <= 28.0
        ):
            return True, 'white'
    except Exception:
        pass
    return False, None


def get_helmet_detection_mode():
    """Return active helmet detection mode: 'normal' or 'color_assist'."""
    mode = current_settings.get('helmet_detection_mode', 'normal')
    return mode if mode in ('normal', 'color_assist') else 'normal'


def evaluate_headwear_detection(img, head_box, current_class='Hardhat', conf=0.0):
    """
    Evaluate a headwear detection using the configured helmet_detection_mode.
    In 'color_assist' mode, silently uses white/yellow helmet color cues to avoid
    misclassifying bright white hardhats as NO-Hardhat or Cap, without altering display text.
    Returns dict: {'class': str, 'confidence': float, 'is_cap': bool, 'is_violation': bool, 'note': str | None}
    """
    mode = get_helmet_detection_mode()
    cls_clean = current_class.lower().replace('_', '').replace('-', '')
    is_positive_cls = cls_clean in ('hardhat', 'helmet')

    if mode != 'color_assist':
        is_cap, cap_score = is_headwear_a_cap(img, head_box, current_class=current_class)
        if is_cap:
            return {
                'class': 'NO-Hardhat',
                'confidence': max(conf, cap_score),
                'is_cap': True,
                'is_violation': True,
                'note': 'หมวกแก๊ป (Cap Detected)'
            }
        is_neg = current_class.lower().startswith(('no-', 'no ', 'no_'))
        return {
            'class': current_class,
            'confidence': conf,
            'is_cap': False,
            'is_violation': is_neg,
            'note': None
        }

    # Color-assisted mode: skip CLAHE on bright crops so white hardhats are not distorted
    max_c, max_h, max_no_h = _query_cap_verifier(img, head_box, skip_clahe_if_bright=True)
    has_helmet_color, _ = verify_helmet_color_cue(img, head_box)

    if is_positive_cls:
        # Color-confirmed hardhats require stronger cap evidence to override into NO-Hardhat
        if has_helmet_color:
            is_cap = (max_c >= 0.72 and max_c > (max_h + 0.10) and max_c > max_no_h)
        else:
            is_cap = (max_c >= 0.62 and max_c > max_h and max_c > max_no_h)
        if is_cap:
            return {
                'class': 'NO-Hardhat',
                'confidence': max(conf, max_c),
                'is_cap': True,
                'is_violation': True,
                'note': 'หมวกแก๊ป (Cap Detected)'
            }
        return {
            'class': current_class,
            'confidence': max(conf, 0.55) if has_helmet_color else conf,
            'is_cap': False,
            'is_violation': False,
            'note': None
        }

    # Negative class (NO-Hardhat / no-helmet)
    is_cap = (max_c >= 0.65 and max_c > max_h and max_c > max_no_h)
    if is_cap:
        return {
            'class': 'NO-Hardhat',
            'confidence': max(conf, max_c),
            'is_cap': True,
            'is_violation': True,
            'note': 'หมวกแก๊ป (Cap Detected)'
        }

    # Rescue false NO-Hardhat caused by white/yellow safety helmets when not a cap
    if has_helmet_color and max_c < 0.55 and (max_no_h < 0.80 or max_h >= 0.15):
        return {
            'class': 'Hardhat',
            'confidence': max(conf, 0.58),
            'is_cap': False,
            'is_violation': False,
            'note': None
        }

    return {
        'class': current_class,
        'confidence': conf,
        'is_cap': False,
        'is_violation': True,
        'note': None
    }


def detect_color_assisted_missing_helmets(img, all_detections, person_boxes):
    """
    In 'color_assist' mode, checks Person head ROIs that lack any head detection
    to recover missed white/yellow hardhats silently (standard 'Hardhat' class only).
    """
    if get_helmet_detection_mode() != 'color_assist':
        return []
    if not current_settings.get('required_ppe', {}).get('helmet', True):
        return []
    if img is None or not person_boxes:
        return []

    head_dets = [
        d for d in all_detections
        if d['class'].lower().replace('_', '').replace('-', '') in ('hardhat', 'helmet', 'nohardhat', 'nohelmet', 'cap')
    ]

    recovered = []
    for pbox in person_boxes:
        px1, py1, px2, py2 = pbox
        pw, ph = px2 - px1, py2 - py1
        if pw < 40 or ph < 120:
            continue

        head_roi = [
            int(px1 + 0.18 * pw),
            int(py1),
            int(px2 - 0.18 * pw),
            int(py1 + 0.25 * ph)
        ]

        # Skip if any head/helmet detection already overlaps this person's head region
        has_head_det = False
        for hd in head_dets:
            hx1, hy1, hx2, hy2 = hd['bbox']
            ix1, iy1 = max(head_roi[0], hx1), max(head_roi[1], hy1)
            ix2, iy2 = min(head_roi[2], hx2), min(head_roi[3], hy2)
            if ix2 > ix1 and iy2 > iy1:
                has_head_det = True
                break
        if has_head_det:
            continue

        has_helmet_color, _ = verify_helmet_color_cue(img, head_roi)
        if not has_helmet_color:
            continue

        max_c, max_h, max_no_h = _query_cap_verifier(img, head_roi, skip_clahe_if_bright=True)
        if max_c >= 0.58 or (max_no_h >= 0.78 and max_h < 0.15):
            continue

        recovered.append({
            'class': 'Hardhat',
            'confidence': 0.58,
            'bbox': head_roi,
            'is_cap': False
        })
    return recovered

def detect_cap_on_person(img, person_bbox):
    """Fallback cap detection on person upper body"""
    return False, 0.0, None

def verify_cap_on_crop(img, bbox):
    """Check crop for cap verification using the dedicated cap classifier"""
    return is_headwear_a_cap(img, bbox)

def verify_safety_vest_color(img, bbox):
    """
    ANSI/ISEA 107 and EN ISO 20471 High-Visibility Safety Attire Verification:
    Examines torso/vest region to confirm presence of authentic fluorescent safety pigments:
    - Fluorescent Yellow / Lime Green (Hue 20..42, Sat >= 80, Val >= 80)
    - Safety Orange / Blaze Orange (Hue 5..18, Sat >= 95, Val >= 85)
    Returns (is_vest: bool, hivis_ratio: float, mean_s: float)
    """
    if img is None or bbox is None:
        return False, 0.0, 0.0
    h_img, w_img = img.shape[:2]
    vx1, vy1, vx2, vy2 = [max(0, int(v)) for v in bbox]
    vx2, vy2 = min(w_img, vx2), min(h_img, vy2)
    if vx2 - vx1 < 15 or vy2 - vy1 < 15:
        return False, 0.0, 0.0
    crop = img[vy1:vy2, vx1:vx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask_lime = cv2.inRange(hsv, (20, 80, 80), (42, 255, 255))
    mask_orange = cv2.inRange(hsv, (0, 95, 85), (18, 255, 255))
    hivis_mask = cv2.bitwise_or(mask_lime, mask_orange)
    hivis_ratio = cv2.countNonZero(hivis_mask) / float(crop.shape[0] * crop.shape[1])
    mean_s = float(cv2.mean(hsv)[1])
    is_vest = (hivis_ratio >= 0.15) or (hivis_ratio >= 0.08 and mean_s >= 80.0)
    return is_vest, hivis_ratio, mean_s

def get_ppe_class_ids(model_inst, include_mask=None):
    """Filter class IDs to focus STRICTLY on required PPE attire & person based on current settings."""
    if not model_inst or not hasattr(model_inst, 'names'):
        return None

    global current_settings
    req_ppe = current_settings.get('required_ppe', {}) if current_settings else {}
    req_helmet = req_ppe.get('helmet', True)
    req_vest = req_ppe.get('vest', True)
    req_mask = req_ppe.get('mask', False) if include_mask is None else include_mask

    excluded = ['vehicle', 'machinery', 'excavator', 'ladder', 'truck', 'sedan', 'van', 'bus', 'semi', 'trailer', 'loader', 'hydrant', 'suv', 'cone', 'saw', 'welding', 'extinguisher', 'net']
    
    target_ids = []
    for cid, name in model_inst.names.items():
        n = name.lower()
        if any(ex in n for ex in excluded):
            continue
        # Check PPE relevance according to checkboxes
        if not req_mask and 'mask' in n:
            continue
        if not req_helmet and any(k in n for k in ['hardhat', 'hard_hat', 'helmet', 'cap']):
            continue
        if not req_vest and 'vest' in n:
            continue

        target_ids.append(cid)
    return target_ids if target_ids else None

def verify_person_ppe_compliance(detections, img_shape):
    """
    Person-to-PPE Association & Fallback Verification:
    Ensures that for every detected worker (Person):
    1. If the torso lacks a Safety Vest (and no NO-Safety Vest box was output by YOLO),
       generate a synthetic violation 'NO-Safety Vest' (Missing).
    2. If the head lacks a Hardhat/Cap (and no NO-Hardhat box was output by YOLO),
       generate a synthetic violation 'NO-Hardhat' (Missing).
    This guarantees zero false-compliant escapes when workers are missing gear in occluded/low-angle conditions.
    """
    def box_intersection(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        return max(0.0, xB - xA) * max(0.0, yB - yA)

    persons = [d for d in detections if d.get('class') == 'Person']
    if not persons:
        return []

    vests = [d for d in detections if d.get('class') in ['Safety Vest', 'NO-Safety Vest']]
    hardhats = [d for d in detections if d.get('class') in ['Hardhat', 'Cap', 'NO-Hardhat']]

    inferred = []
    next_id = max([d.get('id', 0) for d in detections], default=0) + 1

    for idx, p in enumerate(persons):
        px1, py1, px2, py2 = p['bbox']
        pw, ph = px2 - px1, py2 - py1
        # Ignore very tiny person boxes or non-standing/non-worker boxes
        # A standing worker in frame typically has height >= 120px and aspect ratio ph/pw >= 1.25
        if pw < 35 or ph < 120 or (ph / max(1.0, pw) < 1.15):
            continue

        torso = [px1, py1 + 0.20 * ph, px2, py1 + 0.85 * ph]
        head = [px1, py1, px2, py1 + 0.40 * ph]

        # Check Vest on Torso (Only if torso is actually visible in the frame!)
        has_visible_torso = (ph >= 1.35 * pw) and (ph >= 150)
        if has_visible_torso:
            has_vest = any(
                box_intersection(torso, v['bbox']) > 0.05 * max(1.0, (v['bbox'][2]-v['bbox'][0]) * (v['bbox'][3]-v['bbox'][1]))
                for v in vests
            )
            if not has_vest:
                inferred.append({
                    'id': next_id,
                    'class': 'NO-Safety Vest',
                    'confidence': round(p['confidence'] * 0.92, 1),
                    'is_violation': True,
                    'is_inferred': True,
                    'note': f'ไม่พบเสื้อกั๊กสะท้อนแสงบนลำตัวคนงาน #{idx+1}',
                    'bbox': [round(px1 + 0.05*pw, 1), round(py1 + 0.22*ph, 1), round(px2 - 0.05*pw, 1), round(py1 + 0.72*ph, 1)]
                })
                next_id += 1

        # Check Hardhat on Head
        has_helmet = any(
            box_intersection(head, h['bbox']) > 0.05 * max(1.0, (h['bbox'][2]-h['bbox'][0]) * (h['bbox'][3]-h['bbox'][1]))
            for h in hardhats
        )
        if not has_helmet:
            head_w = min(0.55 * pw, 0.24 * ph)
            head_h = min(0.24 * ph, head_w * 1.15)
            p_cx = 0.5 * (px1 + px2)
            inferred.append({
                'id': next_id,
                'class': 'NO-Hardhat',
                'confidence': round(p['confidence'] * 0.92, 1),
                'is_violation': True,
                'is_inferred': True,
                'note': f'ไม่พบหมวกนิรภัยบนศีรษะคนงาน #{idx+1}',
                'bbox': [round(p_cx - 0.5 * head_w, 1), round(py1, 1), round(p_cx + 0.5 * head_w, 1), round(py1 + head_h, 1)]
            })
            next_id += 1

    return inferred

class _TrackBoxSmoother:
    """Rolling-average bounding-box smoother keyed by (category, track_id) like supervision.DetectionsSmoother."""

    def __init__(self, window=4):
        from collections import deque
        self.window = window
        self._deque_cls = deque
        self._history = {}
        self._last_seen = {}

    def smooth(self, detections, frame_idx):
        for d in detections:
            tid = d.get('track_id')
            if tid is None:
                continue
            cname = d['class'].lower()
            cat = 'person' if cname == 'person' else ('head' if any(k in cname for k in ('hardhat', 'helmet', 'cap')) else ('vest' if 'vest' in cname else cname))
            key = (cat, tid)
            buf = self._history.get(key)
            if buf is None:
                buf = self._deque_cls(maxlen=self.window)
                self._history[key] = buf
            buf.append(d['bbox'])
            self._last_seen[key] = frame_idx
            n = len(buf)
            d['bbox'] = [
                int(round(sum(b[0] for b in buf) / n)),
                int(round(sum(b[1] for b in buf) / n)),
                int(round(sum(b[2] for b in buf) / n)),
                int(round(sum(b[3] for b in buf) / n)),
            ]
        # Prune stale tracks every 60 frames
        if frame_idx % 60 == 0:
            stale = [k for k, f in self._last_seen.items() if frame_idx - f > 45]
            for k in stale:
                self._history.pop(k, None)
                self._last_seen.pop(k, None)
        return detections


def _is_partial_lower_person(pbox, all_pboxes):
    px1, py1, px2, py2 = pbox
    for (ox1, oy1, ox2, oy2) in all_pboxes:
        if (ox1, oy1, ox2, oy2) == (px1, py1, px2, py2):
            continue
        if ox1 - 20 <= (px1 + px2) * 0.5 <= ox2 + 20 and oy1 + (oy2 - oy1) * 0.30 <= py1 <= oy2:
            return True
    return False


def _refine_person_ppe_by_crop(img, m_inst, dets, person_boxes, ppe_ids, dev_target, use_half=False):
    """Two-stage Mini-SAHI crop-zoom on each Person when head or vest detection is missing/low-conf."""
    h, w = img.shape[:2]
    for pbox in person_boxes[:4]:
        px1, py1, px2, py2 = pbox
        pw, ph = px2 - px1, py2 - py1
        if pw < 30 or ph < 60 or _is_partial_lower_person(pbox, person_boxes):
            continue
        head_y_limit = py1 + ph * 0.45
        torso_y1, torso_y2 = py1 + ph * 0.22, py1 + ph * 0.80
        has_conf_head = any(
            any(k in d['class'].lower() for k in ('hardhat', 'hard hat', 'hard-hat', 'helmet'))
            and d.get('confidence', 0) >= 0.50
            and (px1 - pw * 0.15) <= (d['bbox'][0] + d['bbox'][2]) * 0.5 <= (px2 + pw * 0.15)
            and (py1 - ph * 0.1) <= (d['bbox'][1] + d['bbox'][3]) * 0.5 <= head_y_limit
            for d in dets
        )
        has_conf_vest = any(
            'vest' in d['class'].lower()
            and d.get('confidence', 0) >= 0.50
            and (px1 - pw * 0.15) <= (d['bbox'][0] + d['bbox'][2]) * 0.5 <= (px2 + pw * 0.15)
            and torso_y1 <= (d['bbox'][1] + d['bbox'][3]) * 0.5 <= torso_y2
            for d in dets
        )
        if has_conf_head and has_conf_vest:
            continue

        cx1 = max(0, int(px1 - pw * 0.10))
        cy1 = max(0, int(py1 - ph * 0.10))
        cx2 = min(w, int(px2 + pw * 0.10))
        cy2 = min(h, int(py2 + ph * 0.05))
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            continue
        crop = img[cy1:cy2, cx1:cx2]
        try:
            _kw = {'conf': 0.35, 'iou': 0.45, 'imgsz': 320, 'device': dev_target, 'verbose': False}
            if ppe_ids:
                _kw['classes'] = ppe_ids
            if use_half:
                _kw['quantize'] = 'fp16'
            c_res = m_inst(crop, **_kw)
        except Exception:
            continue
        for res in c_res:
            for box in res.boxes:
                bx1, by1, bx2, by2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                bconf = float(box.conf[0].cpu().numpy())
                bname = m_inst.names[int(box.cls[0].cpu().numpy())]
                if bname.lower() == 'person':
                    continue
                full_box = [cx1 + bx1, cy1 + by1, cx1 + bx2, cy1 + by2]
                is_head = any(k in bname.lower() for k in ('hardhat', 'hard hat', 'hard-hat', 'helmet'))
                is_vest = 'vest' in bname.lower()
                if is_head and has_conf_head:
                    continue
                if is_vest and has_conf_vest:
                    continue
                if is_head:
                    has_conf_head = True
                    dets.append({'class': bname, 'confidence': bconf, 'bbox': full_box, 'from_crop': True})
                elif is_vest:
                    has_conf_vest = True
                    dets.append({'class': bname, 'confidence': bconf, 'bbox': full_box, 'from_crop': True})


_pose_model = None


def _get_pose_model():
    global _pose_model
    if _pose_model is None:
        try:
            from ultralytics import YOLO
            pose_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolo11n-pose.pt')
            _pose_model = YOLO(pose_path if os.path.exists(pose_path) else 'yolo11n-pose.pt')
        except Exception as e:
            print(f"[Pose] Warning loading yolo11n-pose.pt: {e}")
    return _pose_model


def _filter_cheating_ppe(dets, person_boxes, img=None, dev_target='cpu', use_half=False, run_pose=False):
    """
    Keypoint-Grounded PPE Verification (YOLO11-Pose 17-keypoint + geometry fallback):
    - Hardhat must sit directly over head keypoints (nose/eyes/ears) — rejects hardhats held in hand/at waist.
    - Safety Vest must span the torso keypoints (shoulders/hips) — rejects folded vests held in hand.
    """
    if not person_boxes:
        return dets

    pose_people = []
    if run_pose and img is not None:
        pm = _get_pose_model()
        if pm is not None:
            try:
                pkw = {'conf': 0.45, 'imgsz': 320 if str(dev_target) == 'cpu' else 480, 'device': dev_target, 'verbose': False}
                if use_half:
                    pkw['quantize'] = 'fp16'
                pres = pm(img, **pkw)[0]
                if getattr(pres, 'keypoints', None) is not None and pres.keypoints.data is not None:
                    for kp_tensor in pres.keypoints.data:
                        pose_people.append(kp_tensor.cpu().numpy())
            except Exception:
                pass

    kept = []
    for d in dets:
        cname = d['class'].lower()
        is_pos_hat = cname in ('hardhat', 'helmet')
        is_pos_vest = cname in ('safety vest', 'vest')
        if not (is_pos_hat or is_pos_vest):
            kept.append(d)
            continue
        dx1, dy1, dx2, dy2 = d['bbox']
        cx, cy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
        dw, dh = dx2 - dx1, dy2 - dy1
        valid = False

        if pose_people:
            for kps in pose_people:
                if is_pos_hat:
                    head_pts = [kps[i] for i in range(5) if kps[i][2] >= 0.30]
                    if any((dx1 - dw * 0.25) <= kx <= (dx2 + dw * 0.25) and (dy1 - dh * 0.15) <= ky <= (dy2 + dh * 0.50) for kx, ky, _ in head_pts):
                        valid = True
                        break
                elif is_pos_vest:
                    torso_pts = [kps[i] for i in (5, 6, 11, 12) if kps[i][2] >= 0.30]
                    inside = sum(1 for kx, ky, _ in torso_pts if (dx1 - dw * 0.15) <= kx <= (dx2 + dw * 0.15) and (dy1 - dh * 0.15) <= ky <= (dy2 + dh * 0.15))
                    if inside >= 2:
                        valid = True
                        break
        else:
            for (px1, py1, px2, py2) in person_boxes:
                pw, ph = px2 - px1, py2 - py1
                if pw < 30 or ph < 60:
                    continue
                if is_pos_hat:
                    if (px1 + pw * 0.12) <= cx <= (px2 - pw * 0.12) and (py1 - ph * 0.08) <= cy <= (py1 + ph * 0.35):
                        valid = True
                        break
                elif is_pos_vest:
                    if (px1 + pw * 0.18) <= cx <= (px2 - pw * 0.18) and (py1 + ph * 0.18) <= cy <= (py1 + ph * 0.75):
                        if dw >= pw * 0.34 and dh >= ph * 0.20:
                            valid = True
                            break
        if valid:
            kept.append(d)
    return kept


def _apply_missing_ppe_fallbacks(dets, person_boxes, img=None):
    """Draw NO-Hardhat / NO-Safety Vest on head/torso when a Person has neither positive nor negative detection."""
    for pbox in person_boxes:
        px1, py1, px2, py2 = pbox
        pw, ph = px2 - px1, py2 - py1
        if pw < 30 or ph < 60 or _is_partial_lower_person(pbox, person_boxes):
            continue
        head_y_limit = py1 + ph * 0.45
        has_headwear = any(
            any(k in d['class'].lower() for k in ('hardhat', 'hard hat', 'hard-hat', 'helmet'))
            and (px1 - pw * 0.15) <= (d['bbox'][0] + d['bbox'][2]) * 0.5 <= (px2 + pw * 0.15)
            and (py1 - ph * 0.1) <= (d['bbox'][1] + d['bbox'][3]) * 0.5 <= head_y_limit
            for d in dets
        )
        if not has_headwear:
            dets.append({
                'class': 'NO-Hardhat',
                'confidence': 0.75,
                'bbox': [int(px1 + pw * 0.22), int(py1), int(px2 - pw * 0.22), int(py1 + ph * 0.25)],
            })
        torso_y1, torso_y2 = py1 + ph * 0.20, py2
        has_vest = any(
            'vest' in d['class'].lower()
            and (px1 - pw * 0.15) <= (d['bbox'][0] + d['bbox'][2]) * 0.5 <= (px2 + pw * 0.15)
            and torso_y1 <= (d['bbox'][1] + d['bbox'][3]) * 0.5 <= torso_y2
            for d in dets
        )
        if not has_vest:
            vest_box = [int(px1 + pw * 0.16), int(py1 + ph * 0.40), int(px2 - pw * 0.16), int(py1 + ph * 0.88)]
            if img is not None:
                try:
                    is_hivis, _, _ = verify_safety_vest_color(img, [int(px1), int(py1 + ph * 0.62), int(px2), int(py2)])
                    if not is_hivis:
                        is_hivis, _, _ = verify_safety_vest_color(img, [int(px1 + pw * 0.10), int(py1 + ph * 0.45), int(px2 - pw * 0.10), int(py2)])
                    if is_hivis:
                        dets.append({'class': 'Safety Vest', 'confidence': 0.72, 'bbox': [int(px1), int(py1 + ph * 0.62), int(px2), int(py2)]})
                        continue
                except Exception:
                    pass
            dets.append({
                'class': 'NO-Safety Vest',
                'confidence': 0.75,
                'bbox': vest_box,
            })


def generate_frames(clean=False):
    """Generate video frames with instance detection"""
    global camera, streaming, model, current_settings
    
    last_alert_time = 0
    ALERT_COOLDOWN = current_settings.get('non_compliance_delay', 3)
    last_snapshot_time = 0
    SNAPSHOT_INTERVAL = current_settings.get('instance_reset_timeout', 5)
    frame_count = 0
    track_smoother = _TrackBoxSmoother(window=4)
    last_stabilized_dets = []
    last_summary = {}
    qr_standard = cv2.QRCodeDetector()
    qr_aruco = cv2.QRCodeDetectorAruco() if hasattr(cv2, 'QRCodeDetectorAruco') else qr_standard
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') if (hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data')) else None
    
    while streaming:
        try:
            with stream_lock:
                # If virtual test scenario is enabled in Admin settings, bypass physical webcam and read scenario image directly
                if current_settings.get('show_test_scenarios', False):
                    test_img_path = get_current_virtual_test_image_path()
                    if test_img_path and os.path.exists(test_img_path):
                        frame = cv2.imread(test_img_path)
                        success = (frame is not None)
                    else:
                        success = False
                else:
                    if camera is None or not camera.isOpened():
                        break
                    success, frame = camera.read()
                    # If reading static virtual test image fallback, rewind position so video stream loops continuously
                    if not success or frame is None:
                        test_img_path = get_current_virtual_test_image_path()
                        if test_img_path and os.path.exists(test_img_path):
                            frame = cv2.imread(test_img_path)
                            success = (frame is not None)
            
            if not success or frame is None:
                time.sleep(0.1)
                continue
            
            frame_count += 1
            ppe_ids = get_ppe_class_ids(model)
            dev_target = get_inference_device()[0]
            use_half = (str(dev_target) != 'cpu') and bool(current_settings.get('use_fp16', True))
            is_cpu_mode = (str(dev_target) == 'cpu')
            is_live_cam = not current_settings.get('show_test_scenarios', False)

            if is_cpu_mode and is_live_cam and (frame_count % 2 == 0) and last_stabilized_dets:
                stabilized_dets = last_stabilized_dets
                summary = last_summary
            else:
                # High-Performance Inference with ByteTrack (Kalman Filter) + Auto-FP16 on GPU
                _inf_kw = {'conf': 0.25, 'iou': 0.45, 'device': dev_target, 'verbose': False}
                if is_cpu_mode:
                    _inf_kw['imgsz'] = 416
                if ppe_ids:
                    _inf_kw['classes'] = ppe_ids
                if use_half:
                    _inf_kw['quantize'] = 'fp16'
                try:
                    if is_live_cam:
                        results = model.track(frame, tracker='bytetrack.yaml', persist=True, **_inf_kw)
                    else:
                        results = model(frame, **_inf_kw)
                except Exception:
                    _inf_kw.pop('quantize', None)
                    results = model(frame, **_inf_kw)

                all_detections = []
                person_boxes = []
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        class_name = model.names[cls]
                        track_id = int(box.id[0]) if getattr(box, 'id', None) is not None else None
                        b_int = [int(x1), int(y1), int(x2), int(y2)]
                        if class_name.lower() == 'person' and conf < 0.45:
                            continue
                        if class_name.lower().replace('_', '').replace('-', '') in ['hardhat', 'helmet'] and conf < 0.45:
                            if get_helmet_detection_mode() == 'color_assist':
                                has_helmet_color, _ = verify_helmet_color_cue(frame, b_int)
                                if not has_helmet_color:
                                    continue
                                conf = max(conf, 0.55)
                            else:
                                continue
                        det_entry = {
                            'class': class_name,
                            'confidence': conf,
                            'bbox': b_int
                        }
                        if track_id is not None:
                            det_entry['track_id'] = track_id
                        all_detections.append(det_entry)
                        if class_name.lower() == 'person':
                            person_boxes.append(b_int)

                # If active model missed Person on this frame (or doesn't include Person class), run Person Backbone (YOLO11n + ByteTrack)
                if not person_boxes and person_detector is not None:
                    _p_imgsz = 416 if is_cpu_mode else 640
                    try:
                        p_results = person_detector.track(frame, classes=[0], conf=0.45, imgsz=_p_imgsz, tracker='bytetrack.yaml', persist=True, device=dev_target, verbose=False) if is_live_cam else person_detector(frame, classes=[0], conf=0.45, imgsz=_p_imgsz, device=dev_target, verbose=False)
                    except Exception:
                        p_results = person_detector(frame, classes=[0], conf=0.45, imgsz=_p_imgsz, device=dev_target, verbose=False)
                    for p_box in p_results[0].boxes:
                        px1, py1, px2, py2 = p_box.xyxy[0].cpu().numpy()
                        p_conf = float(p_box.conf[0])
                        p_tid = int(p_box.id[0]) if getattr(p_box, 'id', None) is not None else None
                        pb_int = [int(px1), int(py1), int(px2), int(py2)]
                        p_entry = {
                            'class': 'Person',
                            'confidence': p_conf,
                            'bbox': pb_int
                        }
                        if p_tid is not None:
                            p_entry['track_id'] = p_tid
                        all_detections.append(p_entry)
                        person_boxes.append(pb_int)

                # Hybrid Aux PPE Detector (safesight_19cls) for goggles/gloves/boots when primary model is not safesight_19cls
                _req_ppe = current_settings.get('required_ppe', {})
                if current_settings.get('selected_model') != 'safesight_19cls' and any(_req_ppe.get(k) for k in ('goggles', 'gloves', 'boots')):
                    try:
                        if '_aux_ppe_model' not in globals() or globals().get('_aux_ppe_model') is None:
                            _aux_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'production_models', 'yolov8_safesight_19cls_comprehensive.pt')
                            if os.path.exists(_aux_path):
                                globals()['_aux_ppe_model'] = YOLO(_aux_path)
                                globals()['_aux_ppe_model'].to(dev_target)
                        _aux_m = globals().get('_aux_ppe_model')
                        if _aux_m is not None:
                            _aux_res = _aux_m(frame, conf=0.30, imgsz=640, device=dev_target, verbose=False)
                            for _ab in _aux_res[0].boxes:
                                _acls = str(_aux_m.names[int(_ab.cls[0])])
                                _alow = _acls.lower()
                                if any(k in _alow for k in ('goggle', 'glass', 'glove', 'boot', 'shoe')):
                                    all_detections.append({
                                        'class': _acls,
                                        'confidence': float(_ab.conf[0]),
                                        'bbox': [int(v) for v in _ab.xyxy[0].tolist()]
                                    })
                    except Exception as _ae:
                        print(f"[!] [AUX-PPE] Error: {_ae}")

                # Anti-spoofing: detect mobile phone / tablet (COCO class 67=cell phone)
                if current_settings.get('anti_spoof_enabled', True) and person_detector is not None:
                    try:
                        _ph_imgsz = 416 if is_cpu_mode else 480
                        _ph_res = person_detector(frame, classes=[67], conf=0.30, imgsz=_ph_imgsz, device=dev_target, verbose=False)
                        _raw_phones = []
                        for _b in _ph_res[0].boxes:
                            _xy = [float(v) for v in _b.xyxy[0].cpu().numpy()]
                            _bw, _bh = _xy[2] - _xy[0], _xy[3] - _xy[1]
                            if _bw >= 24 and _bh >= 30:
                                _raw_phones.append(_xy)
                        _prev_phones = locals().get('_smooth_phone_boxes', [])
                        if _raw_phones:
                            _phone_miss_count = 0
                            _smooth_phone_boxes = []
                            for _n in _raw_phones:
                                _ncx, _ncy = 0.5 * (_n[0] + _n[2]), 0.5 * (_n[1] + _n[3])
                                _best_p = None
                                _best_dist = 1e9
                                for _p in _prev_phones:
                                    _pcx, _pcy = 0.5 * (_p[0] + _p[2]), 0.5 * (_p[1] + _p[3])
                                    _dist = abs(_ncx - _pcx) + abs(_ncy - _pcy)
                                    if _dist < _best_dist:
                                        _best_dist = _dist
                                        _best_p = _p
                                if _best_p is not None and _best_dist < 220:
                                    _smooth_phone_boxes.append([0.35 * _n[i] + 0.65 * _best_p[i] for i in range(4)])
                                else:
                                    _smooth_phone_boxes.append(_n)
                        else:
                            _phone_miss_count = locals().get('_phone_miss_count', 0) + 1
                            if _phone_miss_count > 2:
                                _smooth_phone_boxes = []
                            else:
                                _smooth_phone_boxes = _prev_phones
                    except Exception:
                        _smooth_phone_boxes = []
                    _phone_boxes = [[int(v) for v in b] for b in locals().get('_smooth_phone_boxes', [])]
                    if _phone_boxes:
                        _blocked_set = set()
                        if all_detections:
                            _kept = []
                            for _d in all_detections:
                                _bx1, _by1, _bx2, _by2 = _d['bbox']
                                _cx, _cy = 0.5 * (_bx1 + _bx2), 0.5 * (_by1 + _by2)
                                _d_area = max(1, (_bx2 - _bx1) * (_by2 - _by1))
                                _in_phone = False
                                for _fx1, _fy1, _fx2, _fy2 in _phone_boxes:
                                    _fw, _fh = max(1, _fx2 - _fx1), max(1, _fy2 - _fy1)
                                    _f_area = _fw * _fh
                                    if (_fx1 - 0.05 * _fw <= _cx <= _fx2 + 0.05 * _fw and
                                        _fy1 - 0.05 * _fh <= _cy <= _fy2 + 0.05 * _fh and
                                        _d_area <= _f_area * 1.15):
                                        _in_phone = True
                                        _blocked_set.add((_fx1, _fy1, _fx2, _fy2))
                                        break
                                if not _in_phone:
                                    _kept.append(_d)
                            all_detections[:] = _kept
                            person_boxes[:] = [_d['bbox'] for _d in all_detections if _d.get('class') == 'Person']

                        for _fx1, _fy1, _fx2, _fy2 in _phone_boxes:
                            if (_fx1, _fy1, _fx2, _fy2) in _blocked_set:
                                cv2.rectangle(frame, (_fx1, _fy1), (_fx2, _fy2), (0, 0, 255), 3)
                                cv2.putText(frame, "PHONE BLOCKED", (_fx1, max(25, _fy1 - 10)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            else:
                                cv2.rectangle(frame, (_fx1, _fy1), (_fx2, _fy2), (0, 0, 255), 2)
                                cv2.putText(frame, "PHONE DETECTED", (_fx1, max(25, _fy1 - 10)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

                        if _phone_boxes:
                            globals()['_last_spoof_detected_ts'] = time.time()
                        if _blocked_set or (_phone_boxes and kiosk.get_state().get('phase', 'idle') != 'idle'):
                            print(f"[DEBUG-SPOOF] Phone spoof triggered! phase={kiosk.get_state().get('phase')} blocked={len(_blocked_set)} phones={len(_phone_boxes)}")
                            _now_ph = time.time()
                            if kiosk.get_state().get('phase', 'idle') != 'idle' and _now_ph - locals().get('_last_phone_line_alert', 0) >= 15.0:
                                _last_phone_line_alert = _now_ph
                                _ok_ph, _jpg_ph = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                                if _ok_ph:
                                    _ph_bytes = _jpg_ph.tobytes()
                                    _emp = recorder.current()
                                    _emp_label = f"{_emp.get('name', '')} ({_emp.get('code', '')})".strip() if _emp and (_emp.get('name') or _emp.get('code')) else None
                                    line_notifier.notify_spoof_alert(
                                        reason='ตรวจพบการส่องหน้าจอมือถือ/แท็บเล็ตระหว่างสแกน',
                                        jpg_bytes=_ph_bytes,
                                        worker_name=_emp_label
                                    )

                # MiniFASNetV2 Liveness check for close-up screen/photo spoofs
                if current_settings.get('anti_spoof_enabled', True) and person_boxes:
                    try:
                        import anti_spoof
                        _spoof_boxes = []
                        for _pb in person_boxes:
                            _is_real, _real_prob = anti_spoof.check_liveness(frame, _pb, threshold=0.25)
                            if not _is_real:
                                _spoof_boxes.append((_pb, _real_prob))
                        if _spoof_boxes:
                            globals()['_last_spoof_detected_ts'] = time.time()
                            _kept_live = []
                            for _d in all_detections:
                                _bx1, _by1, _bx2, _by2 = _d['bbox']
                                _cx, _cy = 0.5 * (_bx1 + _bx2), 0.5 * (_by1 + _by2)
                                _in_spoof = any(
                                    _sb[0] <= _cx <= _sb[2] and _sb[1] <= _cy <= _sb[3]
                                    for _sb, _ in _spoof_boxes
                                )
                                if not _in_spoof:
                                    _kept_live.append(_d)
                            all_detections[:] = _kept_live
                            person_boxes[:] = [_d['bbox'] for _d in all_detections if _d.get('class') == 'Person']
                            for _sb, _rp in _spoof_boxes:
                                _sx1, _sy1, _sx2, _sy2 = [int(v) for v in _sb]
                                cv2.rectangle(frame, (_sx1, _sy1), (_sx2, _sy2), (0, 0, 255), 3)
                                cv2.putText(frame, f"SPOOF BLOCKED ({int((1-_rp)*100)}%)", (_sx1, max(25, _sy1 - 10)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            _now_sp = time.time()
                            if kiosk.get_state().get('phase', 'idle') != 'idle' and _now_sp - locals().get('_last_phone_line_alert', 0) >= 15.0:
                                _last_phone_line_alert = _now_sp
                                _ok_sp, _jpg_sp = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                                if _ok_sp:
                                    _sp_bytes = _jpg_sp.tobytes()
                                    _emp = recorder.current()
                                    _emp_label = f"{_emp.get('name', '')} ({_emp.get('code', '')})".strip() if _emp and (_emp.get('name') or _emp.get('code')) else None
                                    line_notifier.notify_spoof_alert(
                                        reason='ตรวจพบภาพจากหน้าจอ/รูปถ่าย (MiniFASNet)',
                                        jpg_bytes=_sp_bytes,
                                        worker_name=_emp_label
                                    )
                    except Exception:
                        pass

                # Two-stage Mini-SAHI Crop-Zoom on Person when head/vest is missing or low-confidence
                if (not is_cpu_mode) or (frame_count % 6 == 0):
                    _refine_person_ppe_by_crop(frame, model, all_detections, person_boxes, ppe_ids, dev_target, use_half=use_half)

                # Direct Headwear Cap Verification & Safety Vest High-Vis Color Verification
                for det in all_detections:
                    cls_clean = det['class'].lower().replace('_', '').replace('-', '').replace(' ', '')
                    if cls_clean in ['hardhat', 'helmet', 'nohardhat', 'nohelmet']:
                        eval_res = evaluate_headwear_detection(
                            frame, det['bbox'], current_class=det['class'], conf=det['confidence']
                        )
                        det['class'] = eval_res['class']
                        det['confidence'] = eval_res['confidence']
                        det['is_cap'] = eval_res['is_cap']
                        det['is_violation'] = eval_res['is_violation']
                        if eval_res['note']:
                            det['note'] = eval_res['note']
                    elif cls_clean in ['safetyvest', 'vest']:
                        vx1, vy1, vx2, vy2 = det['bbox']
                        vw = vx2 - vx1
                        ok_l, _, _ = verify_safety_vest_color(frame, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
                        ok_r, _, _ = verify_safety_vest_color(frame, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
                        if not (ok_l and ok_r):
                            det['class'] = 'NO-Safety Vest'
                            det['is_violation'] = True
                            det['note'] = 'เสื้อธรรมดา (ไม่ใช่เสื้อสะท้อนแสง)'
                    elif cls_clean in ['nosafetyvest', 'novest'] and det.get('confidence', 0) < 0.78:
                        vx1, vy1, vx2, vy2 = det['bbox']
                        vw = vx2 - vx1
                        ok_l, _, _ = verify_safety_vest_color(frame, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
                        ok_r, _, _ = verify_safety_vest_color(frame, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
                        if ok_l and ok_r:
                            det['class'] = 'Safety Vest'
                            det['confidence'] = max(det['confidence'], 0.70)
                            det['is_violation'] = False
                            det['note'] = 'ตรวจพบสีเสื้อสะท้อนแสงมาตรฐาน'

                recovered_helmets = detect_color_assisted_missing_helmets(frame, all_detections, person_boxes)
                if recovered_helmets:
                    all_detections.extend(recovered_helmets)

                all_detections = _filter_cheating_ppe(all_detections, person_boxes, img=frame, dev_target=dev_target, use_half=use_half, run_pose=(not is_cpu_mode) or (frame_count % 4 == 0))
                _apply_missing_ppe_fallbacks(all_detections, person_boxes, img=frame)
                if is_live_cam:
                    track_smoother.smooth(all_detections, frame_count)

                # Apply temporal smoothing and anti-flicker stabilization
                det_mode = current_settings.get('detection_mode', 'single')
                if det_mode == 'single' and person_boxes:
                    fh, fw = frame.shape[:2]
                    # Score each person by area_ratio * center_bias to lock onto the closest/centered kiosk user
                    valid_pboxes = [pb for pb in person_boxes if (pb[3] - pb[1]) >= fh * 0.25] or person_boxes
                    primary_pb = max(
                        valid_pboxes,
                        key=lambda pb: (((pb[2] - pb[0]) * (pb[3] - pb[1])) / max(1.0, fw * fh))
                        * (1.0 - 0.35 * (abs(((pb[0] + pb[2]) * 0.5) - (fw * 0.5)) / max(1.0, fw * 0.5)))
                    )
                    px1, py1, px2, py2 = primary_pb
                    pw_pri = max(1, px2 - px1)
                    other_pboxes = [pb for pb in person_boxes if list(pb) != list(primary_pb)]
                    def _belongs_to_primary(d):
                        cls_l = d.get('class', '').lower()
                        if cls_l == 'person':
                            bx1, by1, bx2, by2 = d['bbox']
                            cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                            return px1 <= cx <= px2 and py1 <= cy <= py2 and (bx2 - bx1) >= pw_pri * 0.75
                        bx1, by1, bx2, by2 = d['bbox']
                        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                        if not (px1 <= cx <= px2 and py1 <= cy <= py2):
                            return False
                        # Reject small PPE boxes that belong to a background person standing behind/beside primary
                        if (bx2 - bx1) < pw_pri * 0.45:
                            for opb in other_pboxes:
                                if opb[0] <= cx <= opb[2] and opb[1] <= cy <= opb[3]:
                                    return False
                        return True
                    all_detections = [d for d in all_detections if _belongs_to_primary(d)]
                stabilized_dets, summary = ppe_stabilizer.update(all_detections, frame.shape, current_settings.get('required_ppe'), mode=det_mode)
                _stab_pboxes = [d['bbox'] for d in stabilized_dets if d.get('class', '').lower() == 'person']
                if _stab_pboxes:
                    _apply_missing_ppe_fallbacks(stabilized_dets, _stab_pboxes, img=frame)
                last_stabilized_dets = stabilized_dets
                last_summary = summary
            
            emp_now = recorder.current()
            # ตรวจสอบรหัสพนักงาน: หากระบุรหัสมา จะต้องมีอยู่จริงในฐานข้อมูลเท่านั้น
            is_valid_emp = checklog.employee_exists(emp_now['code']) if emp_now else True
            person_dets = [d for d in stabilized_dets if d.get('class', '').lower() == 'person']
            if len(person_dets) > 1 and (frame_count % 4 == 0) and face_cascade is not None and not face_cascade.empty():
                gray_face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                fh, fw = gray_face.shape[:2]
                for d in person_dets:
                    px1, py1, px2, py2 = [int(v) for v in d['bbox']]
                    px1, py1 = max(0, px1), max(0, py1)
                    px2, py2 = min(fw, px2), min(fh, py2)
                    head_y2 = py1 + max(1, int((py2 - py1) * 0.45))
                    roi = gray_face[py1:head_y2, px1:px2]
                    if roi.size > 0 and roi.shape[0] >= 24 and roi.shape[1] >= 24:
                        if roi.shape[1] > 160:
                            scale = 160.0 / roi.shape[1]
                            roi = cv2.resize(roi, (160, max(24, int(roi.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
                        faces = face_cascade.detectMultiScale(roi, scaleFactor=1.2, minNeighbors=3, minSize=(16, 16))
                        d['facing_camera'] = len(faces) > 0
                    else:
                        d['facing_camera'] = False

            if person_boxes:
                globals()['_last_person_seen_ts'] = time.time()
            if (time.time() - globals().get('_last_spoof_detected_ts', 0.0)) < 1.5 and kiosk.get_state().get('phase', 'idle') != 'idle':
                print(f"[DEBUG-SPOOF] Cancelling kiosk scan! old_phase={kiosk.get_state().get('phase')}")
                kiosk.reset()
                recorder.reset()
                kiosk_state = kiosk.get_state()
            else:
                kiosk_state = kiosk.update(stabilized_dets, frame.shape, current_settings, is_valid_employee=is_valid_emp)
            # ระบุตัวตนเฉพาะเมื่ออยู่ในขั้นตอน 'ระบุตัวตน' (kiosk.is_qr_enabled())
            auth_mode = current_settings.get('auth_mode', 'qr')
            if kiosk.is_qr_enabled() and auth_mode == 'face' and (frame_count % 5 == 0):
                try:
                    import face_id
                    matched_code, score, is_live, live_score, live_reason = face_id.recognize_face_with_liveness(frame)
                    if is_live and matched_code and checklog.employee_exists(matched_code):
                        kiosk._face_feedback = None
                        kiosk._face_feedback_until = 0
                        recorder.set_code(matched_code)
                        kiosk.disable_qr()
                    elif not is_live and live_reason and 'ไม่พบใบหน้า' not in live_reason:
                        kiosk._face_feedback = {'status': 'spoof', 'message': live_reason}
                        kiosk._face_feedback_until = time.time() + 2.5
                    elif is_live and matched_code is None and live_reason == 'ไม่พบใบหน้าที่ตรงกันในระบบ':
                        kiosk._face_feedback = {'status': 'unknown', 'message': 'ไม่พบใบหน้าในระบบ'}
                        kiosk._face_feedback_until = time.time() + 2.5
                except Exception as e:
                    print(f"[FaceID] Recognition error: {e}")
            if getattr(kiosk, '_face_feedback', None) is not None and time.time() > getattr(kiosk, '_face_feedback_until', 0):
                kiosk._face_feedback = None
            elif kiosk.is_qr_enabled() and auth_mode != 'face' and (frame_count % 2 == 0):
                code = ''
                try:
                    # เครื่องยนต์ที่ 1: OpenCV Standard Detector (เก่งเรื่องภาพเอียงและภาพเบลอจากการขยับมือ)
                    code, _, _ = qr_standard.detectAndDecode(frame)
                    
                    # เครื่องยนต์ที่ 2: OpenCV ArUco Detector (เก่งเรื่อง QR ขนาดเล็ก หรือถือห่างจากกล้อง 1.5 - 2 เมตร)
                    if not code and qr_aruco is not qr_standard:
                        code, _, _ = qr_aruco.detectAndDecode(frame)

                    # เครื่องยนต์ที่ 3: แสงมืดหรือแสงสะท้อนจ้า (CLAHE Grayscale Equalization)
                    if not code:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        code, _, _ = qr_standard.detectAndDecode(gray)
                        if not code and qr_aruco is not qr_standard:
                            code, _, _ = qr_aruco.detectAndDecode(gray)
                        if not code:
                            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                            enhanced_gray = clahe.apply(gray)
                            code, _, _ = qr_standard.detectAndDecode(enhanced_gray)
                            if not code and qr_aruco is not qr_standard:
                                code, _, _ = qr_aruco.detectAndDecode(enhanced_gray)
                except cv2.error:
                    code = ''
                
                if code:
                    code_clean = str(code).strip()
                    if checklog.employee_exists(code_clean):
                        recorder.set_code(code_clean)
                        kiosk.disable_qr()  # สแกนติดแล้ว ปิดสแกนทันที เพื่อให้ Frontend เริ่มนับถอยหลัง 3.. 2.. 1..
            logged = recorder.observe(kiosk_state)
            hardware.update(kiosk_state)

            instance_result = instance_detector.process_detection(stabilized_dets, dev_mode, current_settings)
            is_compliant = summary['is_compliant'] if summary['has_person'] else compliance_checker.check_compliance(instance_result, dev_mode)
            
            _draw_dets = sorted(
                stabilized_dets,
                key=lambda d: 0 if 'person' in d.get('class', '').lower() else (1 if 'vest' in d.get('class', '').lower() else 2)
            )
            annotated_frame = ppe_stabilizer.render(frame, _draw_dets, summary, show_top_banner=(not clean))
            if logged:
                is_pass = (logged['result'] == 'pass')
                save_fail_img = current_settings.get('save_fail_image', True)
                
                # เข้ารหัสภาพ JPEG สำหรับการบันทึกและส่งแจ้งเตือน
                ok_jpg, jpg = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                jpg_bytes = jpg.tobytes() if ok_jpg else None

                def _bg_save_and_notify(_logged=dict(logged), _jpg=jpg_bytes, _is_pass=is_pass, _save_fail=save_fail_img):
                    try:
                        if _jpg and (_is_pass or _save_fail):
                            checklog.save_image(_logged['id'], _jpg)
                        line_notifier.notify_check_result(
                            log_id=_logged['id'],
                            worker_id=_logged.get('code'),
                            worker_name=_logged.get('name'),
                            is_pass=_is_pass,
                            missing_list=_logged.get('missing', []),
                            jpg_bytes=_jpg
                        )
                        discord_notifier.notify_check_result(
                            log_id=_logged['id'],
                            worker_id=_logged.get('code'),
                            worker_name=_logged.get('name'),
                            is_pass=_is_pass,
                            missing_list=_logged.get('missing', []),
                            jpg_bytes=_jpg
                        )
                    except Exception as _e:
                        print(f"[!] [BG-NOTIFY] Error: {_e}")

                threading.Thread(target=_bg_save_and_notify, daemon=True).start()
            
            current_time = time.time()
            
            # ปิดการเซฟ snapshot รัวๆ ทุก 5 วิ แบบ CCTV (ระบบใช้การบันทึกภาพต่อรอบการตรวจของ Kiosk แทน)
            # if instance_result['should_capture'] and (current_time - last_snapshot_time) >= SNAPSHOT_INTERVAL:
            #     snapshot_filename = instance_detector.get_next_snapshot_filename()
            #     if snapshot_filename:
            #         snapshot_path = snapshot_manager.save_snapshot(frame, snapshot_filename)
            #         if snapshot_path:
            #             db.log_instance_snapshot(
            #                 instance_id=instance_result['instance_id'],
            #                 missing_ppe=instance_result['missing_ppe'],
            #                 detected_ppe=instance_result['detected_ppe'],
            #                 snapshot_path=snapshot_path
            #             )
            #             last_snapshot_time = current_time
            
            if not is_compliant and instance_result['has_person'] and not clean:
                overlay = annotated_frame.copy()
                cv2.rectangle(overlay, (0, 0), (annotated_frame.shape[1], annotated_frame.shape[0]), 
                             (0, 0, 255), 20)
                annotated_frame = cv2.addWeighted(annotated_frame, 0.8, overlay, 0.2, 0)
                
                alert_text = "DEV MODE - TESTING" if dev_mode else "NON-COMPLIANT DETECTED"
                cv2.putText(annotated_frame, alert_text, 
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                
                if current_time - last_alert_time > ALERT_COOLDOWN:
                    db.log_alert("NON_COMPLIANCE", "PPE non-compliance detected", None)
                    
                    socketio.emit('alert', {
                        'timestamp': datetime.now().isoformat(),
                        'type': 'NON_COMPLIANCE',
                        'description': 'PPE non-compliance detected',
                        'dev_mode': dev_mode
                    })
                    last_alert_time = current_time
            
            socketio.emit('detection_update', {
                'timestamp': datetime.now().isoformat(),
                'is_compliant': is_compliant,
                'detection_details': instance_result,
                'dev_mode': dev_mode
            })
            
            ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ret:
                continue
                
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        except GeneratorExit:
            break
        except Exception as e:
            print(f"Error in generate_frames: {e}")
            break

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/review')
def review():
    """Review page for instances and snapshots"""
    return render_template('review.html')

@app.route('/settings')
def settings():
    """Settings page"""
    return render_template('settings.html')

@app.after_request
def add_no_cache_headers(response):
    if response.content_type and 'text/html' in response.content_type:
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response


@app.route('/kiosk')
def kiosk_page():
    """Pass/fail checkpoint screen"""
    req_ppe = current_settings.get('required_ppe', {})
    mask_required = bool(req_ppe.get('mask', False))
    ok_gesture_enabled = current_settings.get('ok_gesture_enabled', True) is not False
    ok_gesture_type = current_settings.get('ok_gesture_type', 'ok')
    ok_hold_ms = int(current_settings.get('ok_hold_ms', 900))
    ok_hand_confidence = float(current_settings.get('ok_hand_confidence', 0.7))
    return render_template('kiosk.html', mask_required=mask_required, ok_gesture_enabled=ok_gesture_enabled, ok_gesture_type=ok_gesture_type, ok_hold_ms=ok_hold_ms, ok_hand_confidence=ok_hand_confidence)

@app.route('/kiosk_preview')
def kiosk_preview_page():
    """Redirect to the updated production kiosk page"""
    from flask import redirect
    return redirect('/kiosk')

@app.route('/wiring')
@app.route('/hardware_wiring')
def wiring_simulator_page():
    """Interactive realistic hardware wiring visualizer & simulator"""
    return render_template('wiring_simulator.html')

@app.route('/api/kiosk_state')
def kiosk_state_api():
    state = kiosk.get_state()
    # ตรวจสอบ required ppe จาก current_settings โดยตรง เพื่อไม่ให้เกิดอาการกระพริบตอน reset/load
    req_cfg = current_settings.get('required_ppe') or {'helmet': True, 'vest': True}
    required_items = [k for k in ['helmet', 'vest', 'mask'] if req_cfg.get(k)]
    state['required'] = required_items
    if not state.get('items'):
        state['items'] = {k: 'pending' for k in required_items}

    state['hardware'] = hardware.status()
    state['employee'] = recorder.current()
    state['spoof_detected'] = (time.time() - globals().get('_last_spoof_detected_ts', 0.0)) < 3.0
    state['has_person'] = (time.time() - globals().get('_last_person_seen_ts', 0.0)) < 1.5
    pass_mode = current_settings.get('kiosk_pass_history_mode', 'latest')
    state['pass_history_mode'] = pass_mode
    state['show_test_scenarios'] = current_settings.get('show_test_scenarios', False)
    state['ok_gesture_enabled'] = current_settings.get('ok_gesture_enabled', True) is not False
    state['ok_gesture_type'] = current_settings.get('ok_gesture_type', 'ok')

    # ดึงประวัติผู้ตรวจผ่านล่าสุด หรือทั้งหมด ตามโหมดที่ตั้งค่าใน /admin
    if pass_mode == 'all':
        all_passes = checklog._q(
            'SELECT l.id, l.emp_code, e.name, l.checked_at FROM check_logs l '
            'LEFT JOIN employees e ON e.code = l.emp_code '
            'INNER JOIN check_images i ON i.log_id = l.id '
            'WHERE l.result = "pass" ORDER BY l.id DESC LIMIT 30'
        )
        state['all_passes'] = [
            {
                'id': row[0],
                'code': row[1] or '-',
                'name': row[2] or '-',
                'time': row[3],
                'image_url': f'/api/check_image/{row[0]}.jpg'
            }
            for row in all_passes
        ]
        state['last_pass'] = state['all_passes'][0] if state['all_passes'] else None
    else:
        latest_pass = checklog._q(
            'SELECT l.id, l.emp_code, e.name, l.checked_at FROM check_logs l '
            'LEFT JOIN employees e ON e.code = l.emp_code '
            'INNER JOIN check_images i ON i.log_id = l.id '
            'WHERE l.result = "pass" ORDER BY l.id DESC LIMIT 1'
        )
        if latest_pass:
            lid, lcode, lname, ltime = latest_pass[0]
            state['last_pass'] = {
                'id': lid,
                'code': lcode or '-',
                'name': lname or '-',
                'time': ltime,
                'image_url': f'/api/check_image/{lid}.jpg'
            }
        else:
            state['last_pass'] = None
        state['all_passes'] = [state['last_pass']] if state['last_pass'] else []

    # ดึง Log ล่าสุดของระบบ (ทั้ง pass และ fail) เพื่อนำ id ไปแสดงเปรียบเทียบกับ LINE Bot
    latest_any = checklog._q('SELECT id, result, emp_code, checked_at FROM check_logs ORDER BY id DESC LIMIT 1')
    if latest_any:
        aid, ares, acode, atime = latest_any[0]
        state['latest_log'] = {
            'id': aid,
            'tag': f"#LOG-{aid}",
            'result': ares,
            'code': acode or '-',
            'time': atime
        }
    else:
        state['latest_log'] = None

    state['auth_mode'] = current_settings.get('auth_mode', 'qr')
    state['face_feedback'] = getattr(kiosk, '_face_feedback', None) if kiosk.is_qr_enabled() else None
    return jsonify(state)

@app.route('/changelog')
def changelog_page():
    """Changelog and GitHub commit history page"""
    return render_template('changelog.html')

@app.route('/api/changelog')
def api_changelog():
    """Get Git commit history as structured changelog entries"""
    try:
        # Run git log in repo root directory
        repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        cmd = ['git', 'log', '-n', '60', '--pretty=format:%h%x09%an%x09%ad%x09%ar%x09%s', '--date=format:%Y-%m-%d %H:%M']
        res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, encoding='utf-8', errors='replace')
        
        commits = []
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.strip().splitlines():
                parts = line.split('\t')
                if len(parts) >= 5:
                    commits.append({
                        'hash': parts[0],
                        'author': parts[1],
                        'date': parts[2],
                        'relative_time': parts[3],
                        'message': parts[4]
                    })
        return jsonify({'status': 'success', 'commits': commits})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e), 'commits': []}), 500

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    err = ''
    if request.method == 'POST':
        pwd = (request.form.get('password') or '').strip()
        expected = current_settings.get('admin_password') or os.environ.get('ADMIN_PASSWORD', 'admin1234')
        if pwd == expected:
            session['admin_logged_in'] = True
            return redirect('/admin')
        err = 'รหัสผ่านไม่ถูกต้อง'
    return f'''<!DOCTYPE html><html lang="th"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>เข้าสู่ระบบผู้ดูแล</title><style>
body{{margin:0;font-family:"Avenir Next","Sukhumvit Set",system-ui,sans-serif;background:#f4f5f7;display:flex;align-items:center;justify-content:center;min-height:100vh;}}
.box{{background:#fff;border:1px solid #d9dde2;border-radius:12px;padding:2rem;width:90%;max-width:360px;box-shadow:0 8px 24px rgba(0,0,0,.06);}}
h2{{margin:0 0 1rem;font-size:1.25rem;color:#16191d;text-align:center;}}
input{{width:100%;padding:.6rem .75rem;border:1px solid #d9dde2;border-radius:8px;font:inherit;box-sizing:border-box;margin-bottom:.85rem;}}
button{{width:100%;padding:.65rem;border:0;border-radius:8px;background:#16191d;color:#fff;font:inherit;font-weight:600;cursor:pointer;}}
.err{{color:#c8102e;font-size:.9rem;margin-bottom:.75rem;}}
</style></head><body><form class="box" method="post">
<h2>เข้าสู่ระบบผู้ดูแล</h2>
{f'<div class="err">{err}</div>' if err else ''}
<input type="password" name="password" placeholder="กรอกรหัสผ่าน" autofocus required>
<button type="submit">เข้าสู่ระบบ</button>
</form></body></html>'''

@app.route('/logout')
def logout_page():
    session.pop('admin_logged_in', None)
    return redirect('/dashboard')

@app.route('/admin')
def admin_page():
    """Admin dashboard: Camera settings, inspection logs, and employee management"""
    if not session.get('admin_logged_in'):
        return redirect('/login')
    return render_template('admin.html')

@app.route('/logs')
def logs_page():
    """Redirect legacy /logs route to new /admin route"""
    return redirect('/admin')

@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html')

@app.route('/api/camera_devices')
def api_camera_devices():
    """Return available camera choices immediately without blocking probe delays"""
    # Pre-populated common indices for Windows/USB webcams
    devices = [
        {'index': 0, 'name': 'กล้องหลัก (Camera 0 / Default)', 'available': True},
        {'index': 1, 'name': 'กล้องตัวที่สอง (Camera 1 / USB 1)', 'available': True},
        {'index': 2, 'name': 'กล้องตัวที่สาม (Camera 2 / USB 2)', 'available': True},
        {'index': 3, 'name': 'กล้องตัวที่สี่ (Camera 3 / DroidCam / OBS)', 'available': True}
    ]
    return jsonify(devices)

@app.route('/api/logs', methods=['GET', 'DELETE'])
def api_logs():
    if request.method == 'DELETE':
        req_json = request.get_json(silent=True) or {}
        filter_result = req_json.get('result')
        if filter_result in ('fail', 'pass'):
            deleted = checklog.delete_logs_by_result(filter_result)
            return jsonify({'status': 'success', 'message': f'ลบรายการที่{ "ไม่ผ่าน" if filter_result=="fail" else "ผ่าน" }แล้ว {deleted} รายการ', 'deleted': deleted})

        ids = req_json.get('ids')
        if ids and isinstance(ids, list):
            deleted = checklog.delete_logs_by_ids(ids)
            return jsonify({'status': 'success', 'message': f'ลบประวัติการตรวจที่เลือกแล้ว {deleted} รายการ', 'deleted': deleted})
        else:
            checklog.clear_logs()
            return jsonify({'status': 'success', 'message': 'ล้างประวัติการตรวจทั้งหมดเรียบร้อยแล้ว'})
    limit = min(request.args.get('limit', 50, type=int), 500)
    return jsonify(checklog.recent_logs(limit))

@app.route('/api/logs/export.csv')
def api_logs_export_csv():
    date_filter = (request.args.get('date') or '').strip()
    rows = checklog.recent_logs(2000)
    if date_filter:
        rows = [r for r in rows if str(r.get('time', '')).startswith(date_filter)]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\r\n')
    writer.writerow(['ID', 'วัน / เวลา', 'รหัสพนักงาน', 'ชื่อ-นามสกุล', 'ผลรวม', 'อุปกรณ์ที่ขาด'])
    _miss_th = {'helmet': 'หมวกนิรภัย', 'hardhat': 'หมวกนิรภัย', 'vest': 'เสื้อสะท้อนแสง', 'safety vest': 'เสื้อสะท้อนแสง', 'mask': 'หน้ากาก'}
    for r in rows:
        miss_list = [_miss_th.get(str(m).strip().lower(), str(m).strip()) for m in (r.get('missing') or []) if str(m).strip()]
        writer.writerow([
            r.get('id', ''),
            r.get('time', ''),
            r.get('code', '') or '-',
            r.get('name', '') or '-',
            'ผ่าน' if str(r.get('result', '')).lower() == 'pass' else 'ไม่ผ่าน',
            ', '.join(dict.fromkeys(miss_list)) if miss_list else '-'
        ])
    csv_bytes = ('\ufeff' + buf.getvalue()).encode('utf-8')
    fname = f"ppe_logs_{date_filter or 'all'}.csv"
    return Response(csv_bytes, mimetype='text/csv; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="{fname}"'})

@app.route('/api/backup', methods=['POST'])
def api_backup_db():
    try:
        dest = checklog.backup_db()
        return jsonify({'status': 'success', 'path': os.path.basename(dest)})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/today')
def api_today():
    return jsonify(checklog.today_summary())

@app.route('/api/employees', methods=['GET', 'POST'])
def api_employees():
    if request.method == 'POST':
        # รองรับทั้ง JSON แบบ text เดิม และ multipart/form-data สำหรับอัปโหลดพร้อมรูปโปรไฟล์
        if request.content_type and 'multipart/form-data' in request.content_type:
            code = (request.form.get('code') or '').strip()
            name = (request.form.get('name') or '').strip()
            if not checklog.valid_code(code):
                return jsonify({'status': 'error', 'message': 'รหัสพนักงานไม่ถูกต้อง'}), 400
            
            checklog.add_employees(f"{code},{name}")
            photo_file = request.files.get('photo')
            if photo_file and photo_file.filename:
                photo_bytes = photo_file.read()
                checklog.save_employee_photo(code, photo_bytes)
            return jsonify({'status': 'success', 'added': 1, 'code': code})

        # JSON text bulk add
        data = request.json or {}
        single_code = (data.get('code') or '').strip()
        if single_code:
            name = (data.get('name') or '').strip()
            checklog.add_employees(f"{single_code},{name}")
            return jsonify({'status': 'success', 'added': 1, 'code': single_code})
            
        added = checklog.add_employees(data.get('text', ''))
        return jsonify({'status': 'success', 'added': added})
    return jsonify(checklog.today_summary()['employees'])

@app.route('/api/employees/<code>/photo', methods=['GET', 'POST', 'DELETE'])
def api_employee_photo(code):
    if request.method == 'DELETE':
        checklog._q('DELETE FROM employee_photos WHERE code = ?', (code,))
        return jsonify({'status': 'success'})
        
    if request.method == 'POST':
        photo_file = request.files.get('photo')
        if photo_file and photo_file.filename:
            photo_bytes = photo_file.read()
            checklog.save_employee_photo(code, photo_bytes)
            return jsonify({'status': 'success'})
        return jsonify({'status': 'error', 'message': 'ไม่พบไฟล์รูปภาพ'}), 400

    # GET photo
    photo_bytes = checklog.get_employee_photo(code)
    if not photo_bytes:
        # ส่ง default user avatar SVG ทันที
        svg_avatar = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="128" height="128" fill="#94a3b8">
          <circle cx="12" cy="12" r="12" fill="#f1f5f9"/>
          <path fill="#94a3b8" d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/>
        </svg>"""
        resp = make_response(svg_avatar)
        resp.headers['Content-Type'] = 'image/svg+xml'
        resp.headers['Cache-Control'] = 'public, max-age=3600'
        return resp
        
    import io
    # ตรวจสอบว่าเป็น png หรือ jpeg
    mimetype = 'image/png' if photo_bytes.startswith(b'\x89PNG') else 'image/jpeg'
    resp = send_file(io.BytesIO(photo_bytes), mimetype=mimetype)
    resp.headers['Cache-Control'] = 'private, max-age=86400'
    return resp

@app.route('/api/employees/<code>', methods=['GET', 'PUT', 'DELETE'])
def api_employee_detail_or_delete(code):
    if request.method == 'DELETE':
        checklog.delete_employee(code)
        return jsonify({'status': 'success'})
    
    if request.method == 'PUT':
        # อัปเดตข้อมูลพนักงาน (รองรับ multipart/form-data หรือ JSON)
        new_code = code
        new_name = ''
        photo_bytes = None
        remove_photo = False
        
        if request.content_type and 'multipart/form-data' in request.content_type:
            new_code = (request.form.get('code') or code).strip()
            new_name = (request.form.get('name') or '').strip()
            remove_photo = request.form.get('remove_photo') in ('true', '1')
            photo_file = request.files.get('photo')
            if photo_file and photo_file.filename:
                photo_bytes = photo_file.read()
        else:
            data = request.json or {}
            new_code = (data.get('code') or code).strip()
            new_name = (data.get('name') or '').strip()
            remove_photo = bool(data.get('remove_photo'))
            
        ok, msg = checklog.update_employee(code, new_code, new_name, photo_bytes=photo_bytes, remove_photo=remove_photo)
        if not ok:
            return jsonify({'status': 'error', 'message': msg}), 400
        return jsonify({'status': 'success', 'message': msg, 'code': new_code, 'name': new_name})
    
    # GET: ข้อมูลรายละเอียดพนักงานและประวัติการตรวจย้อนหลังทั้งหมด
    name = checklog.name_of(code)
    if not name and not checklog.employee_exists(code):
        return jsonify({'status': 'error', 'message': 'ไม่พบข้อมูลพนักงาน'}), 404
        
    limit = min(request.args.get('limit', 100, type=int), 500)
    history = checklog.employee_logs(code, limit=limit)
    pass_count = sum(1 for h in history if h['result'] == 'pass')
    fail_count = sum(1 for h in history if h['result'] == 'fail')
    has_photo = checklog.has_employee_photo(code)
    
    return jsonify({
        'code': code,
        'name': name,
        'has_photo': has_photo,
        'photo_url': f'/api/employees/{code}/photo' if has_photo else None,
        'stats': {
            'total': len(history),
            'pass': pass_count,
            'fail': fail_count
        },
        'history': history
    })

@app.route('/api/test_model_draw', methods=['POST'])
def api_test_model_draw():
    """Upload an image or provide an image URL to test PPE model bounding-box drawing (including Hijab/head fallback)."""
    import base64
    import requests as req_lib

    img = None
    if request.content_type and 'multipart/form-data' in request.content_type:
        f = request.files.get('photo')
        if f:
            arr = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        data = request.get_json(silent=True) or {}
        url = (data.get('image_url') or '').strip()
        if url:
            try:
                r = req_lib.get(url, timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
                if r.status_code == 200:
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception as e:
                return jsonify({'status': 'error', 'message': f'โหลดรูปจาก URL ไม่สำเร็จ: {e}'}), 400

    if img is None:
        return jsonify({'status': 'error', 'message': 'กรุณาอัปโหลดรูปภาพหรือใส่ URL รูปภาพที่ถูกต้อง'}), 400

    if model is None:
        load_model()
        def _preload_face_models():
            try:
                import face_id
                face_id.get_face_app()
                import anti_spoof
                anti_spoof._get_session()
                print("[+] [PRELOAD] Face ID & Anti-Spoof models ready.")
            except Exception as _pe:
                print(f"[Preload] Warning: {_pe}")
        threading.Thread(target=_preload_face_models, daemon=True).start()

    dev_target = get_inference_device()[0]
    use_half = (str(dev_target) != 'cpu')
    ppe_ids = get_ppe_class_ids(model)
    _draw_kw = {'conf': 0.35, 'iou': 0.45, 'device': dev_target, 'verbose': False}
    if ppe_ids:
        _draw_kw['classes'] = ppe_ids
    if use_half:
        _draw_kw['quantize'] = 'fp16'
    results = model(img, **_draw_kw)

    dets = []
    pboxes = []
    for res in results:
        for box in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            conf = float(box.conf[0].cpu().numpy())
            cname = model.names[int(box.cls[0].cpu().numpy())]
            if cname.lower() == 'person' and conf < 0.45:
                continue
            if any(k in cname.lower() for k in ('hardhat', 'hard hat', 'hard-hat', 'helmet')):
                try:
                    _hw = evaluate_headwear_detection(img, [x1, y1, x2, y2], cname, conf)
                    if isinstance(_hw, dict):
                        cname, conf = _hw.get('class', cname), float(_hw.get('confidence', conf))
                    elif isinstance(_hw, (tuple, list)) and len(_hw) >= 2:
                        cname, conf = _hw[0], float(_hw[1])
                except Exception:
                    pass
            dets.append({'class': cname, 'confidence': conf, 'bbox': [x1, y1, x2, y2]})
            if cname.lower() == 'person':
                pboxes.append((x1, y1, x2, y2))

    try:
        _pb = globals().get('person_detector') or globals().get('person_model') or globals().get('person_backbone') or globals().get('_pg_person_model')
        if _pb is None:
            from ultralytics import YOLO
            _pb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolo11n.pt')
            if os.path.exists(_pb_path):
                _pb = YOLO(_pb_path)
                globals()['_pg_person_model'] = _pb
        if not pboxes and _pb is not None:
            pb_res = _pb(img, classes=[0], conf=0.45, device=dev_target, verbose=False, **({'quantize': 'fp16'} if use_half else {}))
            for r in pb_res:
                for b in r.boxes:
                    px1, py1, px2, py2 = [int(v) for v in b.xyxy[0].cpu().numpy()]
                    pconf = float(b.conf[0].cpu().numpy())
                    dets.append({'class': 'Person', 'confidence': pconf, 'bbox': [px1, py1, px2, py2]})
                    pboxes.append((px1, py1, px2, py2))
    except Exception as e:
        print(f"[test_model_draw] person_backbone warning: {e}")

    _refine_person_ppe_by_crop(img, model, dets, pboxes, ppe_ids, dev_target, use_half=use_half)
    for d in dets:
        cc = d['class'].lower().replace('_', '').replace('-', '').replace(' ', '')
        if cc in ['safetyvest', 'vest']:
            vx1, vy1, vx2, vy2 = d['bbox']
            vw = vx2 - vx1
            ok_l, _, _ = verify_safety_vest_color(img, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
            ok_r, _, _ = verify_safety_vest_color(img, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
            if not (ok_l and ok_r):
                d['class'] = 'NO-Safety Vest'
        elif cc in ['nosafetyvest', 'novest'] and d.get('confidence', 0) < 0.78:
            vx1, vy1, vx2, vy2 = d['bbox']
            vw = vx2 - vx1
            ok_l, _, _ = verify_safety_vest_color(img, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
            ok_r, _, _ = verify_safety_vest_color(img, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
            if ok_l and ok_r:
                d['class'] = 'Safety Vest'
                d['confidence'] = max(d['confidence'], 0.70)
    _apply_missing_ppe_fallbacks(dets, pboxes, img=img)
    from ppe_stabilizer import suppress_duplicates
    dets = suppress_duplicates(dets)

    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = d['bbox']
        cn = d['class']
        color = (0, 0, 255) if cn.lower().startswith('no-') else ((255, 165, 0) if cn.lower() == 'person' else (0, 200, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{cn} {int(d['confidence']*100)}%", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    _, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    return jsonify({'status': 'success', 'image_base64': f'data:image/jpeg;base64,{b64}', 'detections': dets})


@app.route('/api/test_model_playground', methods=['POST'])
def api_test_model_playground():
    """Run all available PPE models on the same image for side-by-side comparison."""
    import base64
    import requests as req_lib
    from ultralytics import YOLO

    img = None
    if request.content_type and 'multipart/form-data' in request.content_type:
        f = request.files.get('photo')
        if f:
            arr = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        data = request.get_json(silent=True) or {}
        url = (data.get('image_url') or '').strip()
        if url:
            try:
                r = req_lib.get(url, timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
                if r.status_code == 200:
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception as e:
                return jsonify({'status': 'error', 'message': f'โหลดรูปจาก URL ไม่สำเร็จ: {e}'}), 400

    if img is None:
        return jsonify({'status': 'error', 'message': 'กรุณาอัปโหลดรูปภาพหรือใส่ URL รูปภาพที่ถูกต้อง'}), 400

    dev_target = get_inference_device()[0]
    use_half = (str(dev_target) != 'cpu')
    models_reg = get_available_models()
    active_key = current_settings.get('selected_model', 'yolov8s_master')
    out_results = []

    for m_key, m_info in models_reg.items():
        if not os.path.exists(m_info['path']):
            continue
        try:
            m_inst = model if (m_key == active_key and model is not None) else YOLO(m_info['path'])
            ppe_ids = get_ppe_class_ids(m_inst)
            _pg_kw = {'conf': 0.35, 'iou': 0.45, 'device': dev_target, 'verbose': False}
            if ppe_ids:
                _pg_kw['classes'] = ppe_ids
            if use_half:
                _pg_kw['quantize'] = 'fp16'
            res_list = m_inst(img, **_pg_kw)
            dets, pboxes = [], []
            for res in res_list:
                for box in res.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                    conf = float(box.conf[0].cpu().numpy())
                    cname = m_inst.names[int(box.cls[0].cpu().numpy())]
                    if cname.lower() == 'person' and conf < 0.45:
                        continue
                    if any(k in cname.lower() for k in ('hardhat', 'hard hat', 'hard-hat', 'helmet')):
                        try:
                            _hw = evaluate_headwear_detection(img, [x1, y1, x2, y2], cname, conf)
                            if isinstance(_hw, dict):
                                cname, conf = _hw.get('class', cname), float(_hw.get('confidence', conf))
                            elif isinstance(_hw, (tuple, list)) and len(_hw) >= 2:
                                cname, conf = _hw[0], float(_hw[1])
                        except Exception:
                            pass
                    dets.append({'class': cname, 'confidence': conf, 'bbox': [x1, y1, x2, y2]})
                    if cname.lower() == 'person':
                        pboxes.append((x1, y1, x2, y2))

            try:
                _pb = globals().get('person_detector') or globals().get('person_model') or globals().get('person_backbone') or globals().get('_pg_person_model')
                if _pb is None:
                    _pb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolo11n.pt')
                    if os.path.exists(_pb_path):
                        _pb = YOLO(_pb_path)
                        globals()['_pg_person_model'] = _pb
                if not pboxes and _pb is not None:
                    pb_res = _pb(img, classes=[0], conf=0.45, device=dev_target, verbose=False, **({'quantize': 'fp16'} if use_half else {}))
                    for r in pb_res:
                        for b in r.boxes:
                            px1, py1, px2, py2 = [int(v) for v in b.xyxy[0].cpu().numpy()]
                            pconf = float(b.conf[0].cpu().numpy())
                            dets.append({'class': 'Person', 'confidence': pconf, 'bbox': [px1, py1, px2, py2]})
                            pboxes.append((px1, py1, px2, py2))
            except Exception as e:
                print(f"[Playground] person_backbone warning: {e}")

            _refine_person_ppe_by_crop(img, m_inst, dets, pboxes, ppe_ids, dev_target, use_half=use_half)
            for d in dets:
                cc = d['class'].lower().replace('_', '').replace('-', '').replace(' ', '').replace(' ', '')
                if cc in ['safetyvest', 'vest']:
                    vx1, vy1, vx2, vy2 = d['bbox']
                    vw = vx2 - vx1
                    ok_l, _, _ = verify_safety_vest_color(img, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
                    ok_r, _, _ = verify_safety_vest_color(img, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
                    if not (ok_l and ok_r):
                        d['class'] = 'NO-Safety Vest'
                elif cc in ['nosafetyvest', 'novest'] and d.get('confidence', 0) < 0.78:
                    vx1, vy1, vx2, vy2 = d['bbox']
                    vw = vx2 - vx1
                    ok_l, _, _ = verify_safety_vest_color(img, [vx1, vy1, vx1 + int(vw * 0.35), vy2])
                    ok_r, _, _ = verify_safety_vest_color(img, [vx2 - int(vw * 0.35), vy1, vx2, vy2])
                    if ok_l and ok_r:
                        d['class'] = 'Safety Vest'
                        d['confidence'] = max(d['confidence'], 0.70)
            _apply_missing_ppe_fallbacks(dets, pboxes, img=img)
            from ppe_stabilizer import suppress_duplicates
            dets = suppress_duplicates(dets)

            out = img.copy()
            for d in dets:
                x1, y1, x2, y2 = d['bbox']
                cn = d['class']
                color = (0, 0, 255) if cn.lower().startswith('no-') else ((255, 165, 0) if cn.lower() == 'person' else (0, 200, 0))
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                cv2.putText(out, f"{cn} {int(d['confidence']*100)}%", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            _, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            b64 = base64.b64encode(buf.tobytes()).decode('ascii')
            out_results.append({
                'key': m_key,
                'name': m_info.get('name', m_key),
                'image_base64': f'data:image/jpeg;base64,{b64}',
                'count': len(dets),
                'detections': dets,
            })
        except Exception as e:
            print(f"[Playground] Error running {m_key}: {e}")

    return jsonify({'status': 'success', 'results': out_results})


@app.route('/api/face_id/status', methods=['GET'])
def api_face_id_status():
    import face_id
    return jsonify({
        'auth_mode': current_settings.get('auth_mode', 'qr'),
        'registered_codes': sorted(list(face_id.list_registered_faces())),
    })


@app.route('/api/face_id/register', methods=['POST'])
def api_face_id_register():
    import base64
    import face_id

    name = ''
    code = ''
    img = None

    if request.content_type and 'multipart/form-data' in request.content_type:
        name = (request.form.get('name') or '').strip()
        code = (request.form.get('code') or '').strip()
        file = request.files.get('photo')
        if file:
            raw = file.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        data = request.get_json(silent=True) or {}
        name = (data.get('name') or '').strip()
        code = (data.get('code') or '').strip()
        b64 = data.get('image_base64') or ''
        if ',' in b64:
            b64 = b64.split(',', 1)[1]
        if b64:
            raw = base64.b64decode(b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'status': 'error', 'message': 'กรุณาถ่ายภาพหรืออัปโหลดรูปใบหน้า'}), 400

    if not code:
        if not name:
            return jsonify({'status': 'error', 'message': 'กรุณากรอกชื่อพนักงาน'}), 400
        code = f"FACE-{int(time.time() * 1000) % 1000000:06d}"

    if not checklog.employee_exists(code):
        if not name:
            return jsonify({'status': 'error', 'message': 'กรุณากรอกชื่อพนักงาน'}), 400
        checklog.add_employees(f"{code},{name}")

    ok, msg = face_id.register_face(code, img)
    if not ok:
        return jsonify({'status': 'error', 'message': msg}), 400

    # Also save as employee photo for display in UI
    try:
        _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        checklog.set_employee_photo(code, buf.tobytes())
    except Exception as e:
        print(f"[FaceID] Warning saving employee photo: {e}")

    return jsonify({'status': 'success', 'message': msg, 'code': code, 'name': name})


@app.route('/api/face_id/test', methods=['POST'])
def api_face_id_test():
    import face_id
    file = request.files.get('photo')
    if not file:
        return jsonify({'status': 'error', 'message': 'กรุณาเลือกรูปภาพสำหรับทดสอบ'}), 400
    raw = file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'status': 'error', 'message': 'ไฟล์ภาพไม่ถูกต้อง'}), 400

    matched_code, score, is_live, live_score, live_reason = face_id.recognize_face_with_liveness(img)
    if not is_live:
        return jsonify({
            'status': 'success',
            'matched': False,
            'is_live': False,
            'liveness_score': round(float(live_score) * 100, 1),
            'score': 0.0,
            'message': live_reason,
        })
    if matched_code:
        emp = checklog.get_employee(matched_code) if hasattr(checklog, 'get_employee') else None
        name = emp['name'] if emp and 'name' in emp else matched_code
        return jsonify({
            'status': 'success',
            'matched': True,
            'is_live': True,
            'liveness_score': round(float(live_score) * 100, 1),
            'code': matched_code,
            'name': name,
            'score': round(float(score) * 100, 1),
        })
    return jsonify({
        'status': 'success',
        'matched': False,
        'is_live': True,
        'liveness_score': round(float(live_score) * 100, 1),
        'score': round(float(score) * 100, 1),
        'message': 'ไม่พบใบหน้าที่ตรงกันในระบบ',
    })


@app.route('/api/face_id/<code>', methods=['DELETE'])
def api_face_id_delete(code):
    import face_id
    face_id.delete_face(code)
    return jsonify({'status': 'success'})


@app.route('/api/kiosk_start_badge', methods=['POST'])
def api_kiosk_start_badge():
    """ผู้ใช้กดปุ่ม 'เริ่มตรวจ' เพื่อเข้าสู่หน้า 'ระบุตัวตน' -> เปิดสแกน QR Code"""
    recorder.clear()
    kiosk.reset()
    kiosk.enable_qr()
    return jsonify({'status': 'success'})

@app.route('/api/kiosk_reset', methods=['POST'])
def api_kiosk_reset():
    """Reset session and clear previous employee code (on page load)"""
    recorder.clear()
    kiosk.reset()
    kiosk.disable_qr()
    globals()['_last_spoof_detected_ts'] = 0.0
    return jsonify({'status': 'success'})

@app.route('/api/kiosk_trigger', methods=['POST'])
def api_kiosk_trigger():
    """Trigger checking session after countdown completes or from action button"""
    kiosk.disable_qr()
    ok = kiosk.trigger_check()
    return jsonify({'status': 'success' if ok else 'ignored'})

@app.route('/api/kiosk_id', methods=['POST'])
def api_kiosk_id():
    """Manual entry or USB barcode scanner (acts as a keyboard)"""
    code = ((request.json or {}).get('code') or '').strip()
    if not checklog.valid_code(code):
        return jsonify({'status': 'error', 'message': 'รูปแบบรหัสไม่ถูกต้อง'}), 400
    if not checklog.employee_exists(code):
        return jsonify({'status': 'error', 'message': 'ไม่พบรหัสพนักงานนี้ในระบบ'}), 404
    state = kiosk.get_state()['state']
    if state in ('pass', 'fail'):
        return jsonify({'status': 'error', 'message': 'กำลังแสดงผล รอสักครู่'}), 409
    recorder.set_code(code)
    kiosk.disable_qr()
    return jsonify({'status': 'success', 'employee': recorder.current()})

virtual_test_image_name = '1_pass_full_ppe.jpg'

def get_current_virtual_test_image_path():
    """Returns absolute path to the active virtual test image"""
    global virtual_test_image_name
    folder = os.path.abspath(os.path.join(os.path.dirname(__file__), 'test_scenarios'))
    path = os.path.join(folder, virtual_test_image_name)
    if os.path.exists(path):
        return path
    fallback = os.path.abspath(os.path.join(os.path.dirname(__file__), 'test_worker_full_ppe.jpg'))
    return fallback if os.path.exists(fallback) else None

@app.route('/api/test_scenarios', methods=['GET', 'POST'])
def api_test_scenarios():
    """List or select virtual test scenario images"""
    global virtual_test_image_name
    scenarios = [
        {'id': '1_pass_full_ppe.jpg', 'title': 'คนงาน 1: แต่งกายครบ (ผ่าน)'},
        {'id': '2_missing_vest.jpg', 'title': 'คนงาน 2: ขาดเสื้อกั๊ก (ไม่ผ่าน)'},
        {'id': '3_missing_all.jpg', 'title': 'คนงาน 3: ขาดทั้งหมวกและเสื้อกั๊ก (ไม่ผ่าน)'},
        {'id': '4_pass_another_worker.jpg', 'title': 'คนงาน 4: แต่งกายครบ (ผ่าน)'},
        {'id': '5_multi_people_standing.jpg', 'title': 'ทดสอบมีหลายคน 1: ยืนคู่กัน (ล็อคตรวจทีละคน)'},
        {'id': '6_multi_vest_and_no_hardhat.jpg', 'title': 'ทดสอบมีหลายคน 2: คนหนึ่งใส่เสื้อ อีกคนไม่ใส่หมวก'}
    ]
    if request.method == 'POST':
        chosen = (request.json or {}).get('scenario')
        if chosen and any(s['id'] == chosen for s in scenarios):
            virtual_test_image_name = chosen
            kiosk.reset()
            ppe_stabilizer.reset()
            return jsonify({'status': 'success', 'current': virtual_test_image_name})
        return jsonify({'status': 'error', 'message': 'Unknown scenario'}), 400
    return jsonify({'scenarios': scenarios, 'current': virtual_test_image_name})

@app.route('/assets/<path:filename>')
def serve_assets(filename):
    """Serve static asset files like test worker image"""
    from flask import send_from_directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return send_from_directory(current_dir, filename)

@app.route('/qr/<code>.png')
def qr_png(code):
    """QR image for an employee badge (needs: pip install qrcode[pil])"""
    try:
        import io
        import qrcode
    except ImportError:
        return 'ติดตั้งก่อน: pip install "qrcode[pil]"', 501
    if not checklog.valid_code(code):
        return '', 404
    buf = io.BytesIO()
    qrcode.make(code, box_size=12, border=3).save(buf, format='PNG')
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

@app.route('/api/check_image/<int:log_id>.jpg')
def api_check_image(log_id):
    import io
    jpg = checklog.get_image(log_id)
    if jpg is None:
        return '', 404
    resp = send_file(io.BytesIO(jpg), mimetype='image/jpeg')
    resp.headers['Cache-Control'] = 'private, max-age=86400'
    return resp

@app.route('/api/models', methods=['GET'])
def api_get_models():
    """Get list of available PPE models"""
    models_registry = get_available_models()
    result = []
    selected = current_settings.get('selected_model', 'yolo11x_sota')
    for k, v in models_registry.items():
        exists = os.path.exists(v['path'])
        result.append({
            'id': v['id'],
            'name': v['name'],
            'arch': v['arch'],
            'desc': v['desc'],
            'classes': v['classes'],
            'available': exists,
            'selected': (k == selected)
        })
    return jsonify({'selected': selected, 'models': result})

@app.route('/api/settings', methods=['GET'])
def get_settings():
    """Get current settings"""
    return jsonify(current_settings)

@app.route('/api/settings', methods=['POST'])
def update_settings():
    """Update settings and dynamically reconfigure camera if needed"""
    global current_settings, camera, streaming
    try:
        new_settings = request.json
        old_idx = current_settings.get('camera_index', 0)
        old_w = current_settings.get('camera_width', 1280)
        old_h = current_settings.get('camera_height', 720)
        old_src = current_settings.get('camera_source_type', 'local')
        old_ip_url = (current_settings.get('ip_camera_url') or '').strip()
        
        old_dev = current_settings.get('device', 'gpu')
        old_model = current_settings.get('selected_model', 'yolo11x_sota')
        
        merged_settings = DEFAULT_SETTINGS.copy()
        merged_settings.update(current_settings)
        if isinstance(new_settings, dict):
            merged_settings.update(new_settings)
        current_settings = merged_settings
        new_settings = merged_settings
        instance_detector.update_settings(new_settings)
        
        # Check if model selection or inference backend changed
        new_model = new_settings.get('selected_model', old_model)
        new_backend = new_settings.get('inference_backend', 'pt')
        old_backend = current_settings.get('inference_backend', 'pt') if 'old_backend' not in locals() else old_backend
        if new_model != old_model or new_backend != old_backend:
            print(f"[+] [HOT-SWAP] Model/Backend switch: {old_model}({old_backend}) -> {new_model}({new_backend})")
            load_model(new_model)

        # Check if camera parameters changed
        new_src = new_settings.get('camera_source_type', 'local')
        new_ip_url = (new_settings.get('ip_camera_url') or '').strip()
        new_idx = int(new_settings.get('camera_index', 0))
        new_w = int(new_settings.get('camera_width', 1280))
        new_h = int(new_settings.get('camera_height', 720))
        cam_changed = (old_idx != new_idx or old_w != new_w or old_h != new_h or old_src != new_src or old_ip_url != new_ip_url)
        
        # Check if render device changed (GPU <-> CPU)
        if 'device' in new_settings:
            target_dev, dev_label = get_inference_device()
            try:
                if model is not None:
                    model.to(target_dev)
                if cap_verifier is not None:
                    cap_verifier.to(target_dev)
                print(f"[+] [ACCELERATION] Switched Model Device to: {dev_label}")
            except Exception as e:
                print(f"Warning: could not switch model device: {e}")
        
        if cam_changed:
            with stream_lock:
                if camera is not None:
                    try:
                        camera.release()
                    except Exception:
                        pass
                    camera = None
                time.sleep(0.15)
                camera = _open_camera_from_settings(new_settings)
            streaming = True
        
        if save_settings_to_file(new_settings):
            return jsonify({'status': 'success', 'message': 'บันทึกการตั้งค่าเรียบร้อยแล้ว'})
        else:
            return jsonify({'status': 'error', 'message': 'Failed to save settings to file'}), 500
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/line/test', methods=['POST'])
def api_test_line_notify():
    """ส่งข้อความทดสอบเข้า LINE Messaging API"""
    try:
        ok, msg = line_notifier.send_test_message()
        if ok:
            return jsonify({'status': 'success', 'message': 'ส่งข้อความทดสอบไปยัง LINE สำเร็จ'})
        else:
            return jsonify({'status': 'error', 'message': f'ส่งไม่สำเร็จ: {msg}'}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/discord/test', methods=['POST'])
def api_test_discord_notify():
    """ส่งข้อความทดสอบเข้า Discord Webhook"""
    try:
        ok, msg = discord_notifier.send_test_message()
        if ok:
            return jsonify({'status': 'success', 'message': 'ส่งข้อความทดสอบไปยัง Discord สำเร็จ'})
        else:
            return jsonify({'status': 'error', 'message': f'ส่งไม่สำเร็จ: {msg}'}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/line/quota', methods=['GET'])
def api_get_line_quota():
    """ดึงข้อมูลโควตาข้อความ LINE Messaging API ประจำเดือน"""
    info = line_notifier.get_quota_info()
    if info:
        return jsonify({
            'status': 'success',
            'total': info['total'],
            'used': info['used'],
            'remaining': info['remaining']
        })
    return jsonify({'status': 'error', 'message': 'Cannot fetch quota'}), 500

@app.route('/api/line/webhook', methods=['POST'])
def api_line_webhook():
    """
    LINE Webhook Endpoint: รองรับคำสั่งที่พิมพ์เข้ามาในแชต เช่น /quota หรือ /quata
    ตอบกลับด้วย Reply API ฟรี (ไม่คิดโควตาข้อความ)
    """
    try:
        body = request.get_json(silent=True) or {}
        events = body.get('events', [])
        for ev in events:
            if ev.get('type') == 'message' and ev.get('message', {}).get('type') == 'text':
                text = ev['message'].get('text', '').strip().lower()
                reply_token = ev.get('replyToken')
                
                # ตรวจจับคำสั่ง /quota หรือ /quata หรือ คำว่า quota
                if text in ('/quota', '/quata', 'quota', 'quata', 'โควตา'):
                    q = line_notifier.get_quota_info()
                    if q:
                        msg_text = (
                            f"LINE MESSAGING QUOTA\n"
                            f"───────────────────\n"
                            f"โควตารวมทั้งหมด : {q['total']} ข้อความ\n"
                            f"ใช้ไปแล้วในเดือนนี้ : {q['used']} ข้อความ\n"
                            f"คงเหลือใช้งานได้ : {q['remaining']} ข้อความ\n"
                            f"───────────────────\n"
                            f"ระบบรีเซ็ตโควตาทุกวันที่ 1 ของเดือน"
                        )
                    else:
                        msg_text = "ไม่สามารถตรวจสอบข้อมูลโควตาได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง"
                    
                    line_notifier.send_reply_message(reply_token, {"type": "text", "text": msg_text})
        return 'OK', 200
    except Exception as e:
        print(f"[LineWebhook] Error: {e}")
        return 'OK', 200

@app.route('/api/settings/reset', methods=['POST'])
def reset_settings():
    """Reset settings to defaults"""
    global current_settings
    try:
        current_settings = DEFAULT_SETTINGS.copy()
        instance_detector.update_settings(current_settings)
        
        if save_settings_to_file(current_settings):
            return jsonify({'status': 'success', 'message': 'Settings reset to defaults', 'settings': current_settings})
        else:
            return jsonify({'status': 'error', 'message': 'Failed to save settings to file'}), 500
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

class _IPCamGrabber:
    """Zero-lag background frame grabber for IP Cameras (HTTP MJPEG / RTSP)."""

    def __init__(self, url, target_w=0, target_h=0):
        self.url = url
        self.target_w = target_w
        self.target_h = target_h
        self._lock = threading.Lock()
        self._frame = None
        self._stopped = False
        self._mode = None
        self._is_video_file = os.path.isfile(url)
        self.cap = None
        if self._is_video_file:
            self.cap = cv2.VideoCapture(url)
        else:
            os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay')
            self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(url)
        if self.cap.isOpened():
            self._mode = 'cv2'
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self._frame = self._resize_if_needed(frame)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        elif url.lower().startswith(('http://', 'https://')):
            # Fallback: pure-Python MJPEG stream reader via requests (works with DroidCam / IP Webcam)
            try:
                import requests
                r = requests.get(url, stream=True, timeout=4)
                if r.status_code == 200:
                    self._mode = 'mjpeg'
                    self._resp = r
                    self._thread = threading.Thread(target=self._mjpeg_loop, daemon=True)
                    self._thread.start()
            except Exception as e:
                print(f"[!] [IP-CAMERA] HTTP MJPEG fallback error: {e}")

    def _resize_if_needed(self, frame):
        max_dim = max(self.target_w or 0, self.target_h or 0, 640)
        h, w = frame.shape[:2]
        longest = max(w, h)
        if longest > max_dim:
            scale = max_dim / float(longest)
            return cv2.resize(frame, (int(w * scale), int(h * scale)))
        return frame

    def _loop(self):
        while not self._stopped and self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                resized = self._resize_if_needed(frame)
                with self._lock:
                    self._frame = resized
                if self._is_video_file:
                    time.sleep(0.033)
            elif self._is_video_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                time.sleep(0.02)

    def _mjpeg_loop(self):
        buf = b''
        try:
            for chunk in self._resp.iter_content(chunk_size=32768):
                if self._stopped:
                    break
                buf += chunk
                # Always grab the latest complete JPEG frame in buffer to avoid micro-stutter
                last_end = buf.rfind(b'\xff\xd9')
                if last_end != -1:
                    last_start = buf.rfind(b'\xff\xd8', 0, last_end)
                    if last_start != -1:
                        jpg = buf[last_start:last_end + 2]
                        buf = buf[last_end + 2:]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            resized = self._resize_if_needed(frame)
                            with self._lock:
                                self._frame = resized
        except Exception as e:
            print(f"[!] [IP-CAMERA] MJPEG stream ended: {e}")

    def isOpened(self):
        if self._stopped:
            return False
        if self._mode == 'cv2':
            return self.cap is not None and self.cap.isOpened()
        return self._mode == 'mjpeg'

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._stopped = True
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if hasattr(self, '_resp') and self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


def _open_camera_from_settings(cfg):
    src_type = cfg.get('camera_source_type', 'local')
    ip_url = (cfg.get('ip_camera_url') or '').strip().strip('"').strip("'")
    cam_w = int(cfg.get('camera_width', 1280))
    cam_h = int(cfg.get('camera_height', 720))

    if src_type == 'ip' and ip_url:
        print(f"[+] [IP-CAMERA] Connecting to {ip_url} (Zero-Lag Grabber)...")
        grabber = _IPCamGrabber(ip_url, target_w=cam_w, target_h=cam_h)
        if grabber.isOpened():
            print(f"[+] [IP-CAMERA] Connected successfully!")
            return grabber
        print(f"[!] [IP-CAMERA] Failed to connect to {ip_url}, falling back to local/virtual camera.")

    cam_idx = int(cfg.get('camera_index', os.environ.get('PPE_CAMERA_INDEX', 0)))
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    print("[*] [VIRTUAL-CAMERA] Physical camera not found. Using Virtual Camera Mode for testing.")
    test_img_path = get_current_virtual_test_image_path()
    if test_img_path and os.path.exists(test_img_path):
        return cv2.VideoCapture(test_img_path)
    return cap


def init_camera_stream():
    """Ensure camera is initialized and streaming is active (supports IP cam, local cam, or virtual test mode)"""
    global camera, streaming, model
    if model is None:
        load_model()
        def _preload_face_models():
            try:
                import face_id
                face_id.get_face_app()
                import anti_spoof
                anti_spoof._get_session()
                print("[+] [PRELOAD] Face ID & Anti-Spoof models ready.")
            except Exception as _pe:
                print(f"[Preload] Warning: {_pe}")
        threading.Thread(target=_preload_face_models, daemon=True).start()
    with stream_lock:
        if camera is None or not camera.isOpened():
            camera = _open_camera_from_settings(current_settings)
    streaming = True

@app.route('/video_feed')
def video_feed():
    """Video streaming route with auto-start stream"""
    try:
        init_camera_stream()
        return Response(generate_frames(clean=request.args.get('clean') == '1'),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        print(f"Error in video_feed: {e}")
        return '', 500

@app.route('/start_stream', methods=['POST'])
def start_stream():
    """Start video streaming"""
    global camera, streaming, model
    
    try:
        init_camera_stream()
        kiosk.reset()
        recorder.clear()
        ppe_stabilizer.reset()
        streaming = True
        return jsonify({'status': 'success', 'message': 'Stream started'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/stop_stream', methods=['POST'])
def stop_stream():
    """Stop video streaming"""
    global camera, streaming
    
    try:
        streaming = False
        ppe_stabilizer.reset()
        time.sleep(0.3)
        
        with stream_lock:
            if camera is not None:
                camera.release()
                camera = None
        
        return jsonify({'status': 'success', 'message': 'Stream stopped'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/toggle_dev_mode', methods=['POST'])
def toggle_dev_mode():
    """Toggle dev/testing mode"""
    global dev_mode
    dev_mode = not dev_mode
    return jsonify({'status': 'success', 'dev_mode': dev_mode, 
                   'message': f'Dev mode {"enabled" if dev_mode else "disabled"}'})

@app.route('/stats')
def get_stats():
    """Get detection statistics"""
    stats = db.get_statistics()
    stats['dev_mode'] = dev_mode
    return jsonify(stats)

@app.route('/api/instances')
def get_instances():
    """Get all detection instances"""
    try:
        sort_by = request.args.get('sort', 'first_detected')
        sort_order = request.args.get('order', 'desc')
        
        instances = db.get_all_instances(sort_by, sort_order)
        return jsonify(instances)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/instance/<instance_id>/snapshots')
def get_instance_snapshots(instance_id):
    """Get all snapshots for a specific instance"""
    try:
        data = db.get_instance_snapshots(instance_id)
        if data:
            return jsonify(data)
        return jsonify({'error': 'Instance not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download_snapshot/<path:filename>')
def download_snapshot(filename):
    """Download snapshot"""
    try:
        filepath = filename if os.path.isabs(filename) else os.path.join('snapshots', filename)
        if os.path.exists(filepath):
            return send_file(filepath, as_attachment=True)
        return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/snapshots/<path:filename>')
def serve_snapshot(filename):
    """Serve snapshot for viewing"""
    try:
        filepath = os.path.join('snapshots', filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='image/jpeg')
        return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/delete_instance/<instance_id>', methods=['DELETE'])
def delete_instance(instance_id):
    """Delete an instance and its snapshot"""
    try:
        success = db.delete_instance(instance_id)
        if success:
            return jsonify({'status': 'success', 'message': 'Instance deleted'})
        return jsonify({'error': 'Failed to delete instance'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==========================================
# SLIDESHOW LIVE SHOWCASE ROUTES (4s Demo)
# ==========================================
import base64

@app.route('/slideshow')
def slideshow_page():
    """Serve slideshow inspection showcase page"""
    return render_template('slideshow.html')

@app.route('/api/slideshow/images')
def api_slideshow_images():
    """Get list of images from test and valid datasets"""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    datasets = {}
    for ds in ['test', 'valid']:
        img_dir = os.path.join(base_dir, 'Model-Training', 'Dataset', ds, 'images')
        if os.path.exists(img_dir):
            files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            datasets[ds] = {'count': len(files), 'images': files}
        else:
            datasets[ds] = {'count': 0, 'images': []}
    return jsonify({'success': True, 'datasets': datasets})

def _run_slideshow_image_detection(img):
    """Shared detection pipeline for slideshow & uploaded images, respecting helmet_detection_mode."""
    t0 = time.time()
    ppe_ids = get_ppe_class_ids(model)
    results = model(img, conf=0.20, iou=0.45, classes=ppe_ids, agnostic_nms=True) if ppe_ids else model(img, conf=0.20, iou=0.45, agnostic_nms=True)
    inference_ms = (time.time() - t0) * 1000

    plotted_img = results[0].plot(line_width=2)

    person_boxes = []
    # Merge Person backbone if model does not detect Person natively
    has_native_person = any(c.lower() == 'person' for c in model.names.values())
    if not has_native_person and person_detector is not None:
        p_res = person_detector(img, classes=[0], conf=0.25, verbose=False)[0]
        for pb in p_res.boxes:
            pbx = [int(v) for v in pb.xyxy[0].cpu().numpy()]
            pconf = float(pb.conf[0])
            person_boxes.append(pbx)
            cv2.rectangle(plotted_img, (pbx[0], pbx[1]), (pbx[2], pbx[3]), (255, 140, 0), 2)
            cv2.putText(plotted_img, f"Person {int(pconf*100)}%", (pbx[0], max(20, pbx[1]-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2)

    detections = []
    for idx, b in enumerate(results[0].boxes):
        cls_id = int(b.cls[0])
        name = model.names[cls_id]
        conf = float(b.conf[0])
        bbox = [round(float(v), 1) for v in b.xyxy[0].tolist()]
        if name.lower() == 'person':
            person_boxes.append([int(v) for v in bbox])

        cap_checked = False
        cap_check_score = 0.0
        is_cap = False
        note = None
        cls_clean = name.lower().replace('_', '').replace('-', '')
        if cls_clean in ('hardhat', 'helmet', 'nohardhat', 'nohelmet'):
            cap_checked = True
            eval_res = evaluate_headwear_detection(img, bbox, current_class=name, conf=conf)
            orig_is_neg = name.lower().startswith(('no-', 'no ', 'no_'))
            name = eval_res['class']
            conf = eval_res['confidence']
            is_cap = eval_res['is_cap']
            note = eval_res['note']
            cap_check_score = round(conf * 100, 1)
            if is_cap:
                cv2.rectangle(plotted_img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 240), 2)
                cv2.putText(plotted_img, f"NO-Hardhat {int(conf*100)}%", (int(bbox[0]), max(20, int(bbox[1]-6))), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 240), 2)
            elif orig_is_neg and not eval_res['is_violation']:
                # Rescued to normal Hardhat in color_assist mode; draw standard Hardhat box only
                cv2.rectangle(plotted_img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 220, 0), 2)
                cv2.putText(plotted_img, f"Hardhat {int(conf*100)}%", (int(bbox[0]), max(20, int(bbox[1]-6))), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        elif name in ['Safety Vest', 'Vest']:
            is_valid_vest, hivis_ratio, mean_s = verify_safety_vest_color(img, bbox)
            if not is_valid_vest:
                name = 'NO-Safety Vest'
                cv2.rectangle(plotted_img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 240), 2)
                cv2.putText(plotted_img, f"NO-Safety Vest (Shirt)", (int(bbox[0]), max(20, int(bbox[1]-6))), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 240), 2)

        is_neg = name.lower().startswith(('no-', 'no ', 'no_')) or name.lower() in ['cap', 'caps', 'casual-hat']
        det_item = {
            'id': idx,
            'class': name,
            'confidence': round(conf * 100, 1),
            'is_violation': is_neg,
            'bbox': bbox
        }
        if cap_checked:
            det_item['cap_score'] = cap_check_score
            if is_cap and note:
                det_item['note'] = note
        detections.append(det_item)

    recovered_helmets = detect_color_assisted_missing_helmets(img, detections, person_boxes)
    for ridx, rh in enumerate(recovered_helmets):
        rbox = rh['bbox']
        rconf = rh['confidence']
        detections.append({
            'id': len(detections) + ridx,
            'class': 'Hardhat',
            'confidence': round(rconf * 100, 1),
            'is_violation': False,
            'bbox': [round(float(v), 1) for v in rbox]
        })
        cv2.rectangle(plotted_img, (int(rbox[0]), int(rbox[1])), (int(rbox[2]), int(rbox[3])), (0, 220, 0), 2)
        cv2.putText(plotted_img, f"Hardhat {int(rconf*100)}%", (int(rbox[0]), max(20, int(rbox[1]-6))), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)

    # Fallback Verification: Ensure all detected workers have required PPE
    inferred = verify_person_ppe_compliance(detections, img.shape)
    for inf in inferred:
        detections.append(inf)

    # Suppress duplicate/overlapping boxes in the same category
    detections = suppress_duplicates(detections, iou_thresh=0.25, io_min_thresh=0.45)

    # Rebuild violations & compliances from cleanly de-duplicated detections
    violations = [d['class'] for d in detections if d.get('is_violation')]
    compliances = [d['class'] for d in detections if not d.get('is_violation') and any(k in d['class'].lower() for k in ['hardhat', 'safety vest', 'vest']) or (d['class'].lower() == 'mask' and current_settings.get('required_ppe', {}).get('mask', False))]

    status = 'VIOLATION' if violations else ('COMPLIANT' if compliances else 'SCENE_ONLY')

    _, buffer = cv2.imencode('.jpg', plotted_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64_str = base64.b64encode(buffer).decode('utf-8')

    _, raw_buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    raw_b64_str = base64.b64encode(raw_buffer).decode('utf-8')

    return status, inference_ms, detections, b64_str, raw_b64_str


@app.route('/api/slideshow/detect/<dataset_type>/<filename>')
def api_slideshow_detect(dataset_type, filename):
    """Run detection on single dataset image and return base64 plotted image + detections"""
    global model
    try:
        if model is None:
            load_model()
        def _preload_face_models():
            try:
                import face_id
                face_id.get_face_app()
                import anti_spoof
                anti_spoof._get_session()
                print("[+] [PRELOAD] Face ID & Anti-Spoof models ready.")
            except Exception as _pe:
                print(f"[Preload] Warning: {_pe}")
        threading.Thread(target=_preload_face_models, daemon=True).start()

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        img_path = os.path.join(base_dir, 'Model-Training', 'Dataset', dataset_type, 'images', filename)

        if not os.path.exists(img_path):
            return jsonify({'error': 'Image not found'}), 404

        img = cv2.imread(img_path)
        if img is None:
            return jsonify({'error': 'Image file cannot be read'}), 400

        status, inference_ms, detections, b64_str, raw_b64_str = _run_slideshow_image_detection(img)

        return jsonify({
            'success': True,
            'filename': filename,
            'dataset': dataset_type,
            'status': status,
            'inference_time_ms': round(inference_ms, 1),
            'image_width': int(img.shape[1]),
            'image_height': int(img.shape[0]),
            'model_name': 'YOLOv8s Master 200-Epoch (Stabilized Ensemble)',
            'detections': detections,
            'image_base64': f'data:image/jpeg;base64,{b64_str}',
            'raw_image_base64': f'data:image/jpeg;base64,{raw_b64_str}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/slideshow/upload', methods=['POST'])
def api_slideshow_upload():
    """Upload a custom image to run live PPE detection on"""
    global model
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        import numpy as np
        file_bytes = file.read()
        np_arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Invalid image format'}), 400

        if model is None:
            load_model()
        def _preload_face_models():
            try:
                import face_id
                face_id.get_face_app()
                import anti_spoof
                anti_spoof._get_session()
                print("[+] [PRELOAD] Face ID & Anti-Spoof models ready.")
            except Exception as _pe:
                print(f"[Preload] Warning: {_pe}")
        threading.Thread(target=_preload_face_models, daemon=True).start()

        status, inference_ms, detections, b64_str, raw_b64_str = _run_slideshow_image_detection(img)

        return jsonify({
            'success': True,
            'filename': file.filename,
            'dataset': 'custom_upload',
            'status': status,
            'inference_time_ms': round(inference_ms, 1),
            'image_width': int(img.shape[1]),
            'image_height': int(img.shape[0]),
            'model_name': 'YOLOv8s Master 200-Epoch (Stabilized Ensemble)',
            'detections': detections,
            'image_base64': f'data:image/jpeg;base64,{b64_str}',
            'raw_image_base64': f'data:image/jpeg;base64,{raw_b64_str}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


import atexit

caddy_process = None

def ensure_hosts_and_trust(root_dir, exe_to_run):
    """
    ตรวจสอบว่าเครื่องปลายทางมีการตั้งค่า hosts และ Caddy trust หรือยัง
    ถ้ายังไม่มี จะเรียก PowerShell (Admin) เพื่อตั้งค่าให้อัตโนมัติในคลิกเดียว
    """
    domains = ["ppe.it.com", "ppe.local"]
    hosts_path = r"C:\Windows\System32\drivers\etc\hosts"
    
    missing_domains = []
    if os.path.exists(hosts_path):
        try:
            with open(hosts_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            for d in domains:
                if d.lower() not in content.lower():
                    missing_domains.append(d)
        except Exception:
            missing_domains = domains
    else:
        missing_domains = domains

    # ถ้ามี domain ที่ยังไม่ได้ผูกใน hosts ให้เปิด UAC เขียน hosts และสั่ง caddy trust
    if missing_domains:
        print(f"[!] First-time setup detected: Missing {missing_domains} in hosts. Requesting Administrator permission...")
        try:
            lines_to_add = "\r\n" + "\r\n".join([f"127.0.0.1 {d}" for d in missing_domains]) + "\r\n"
            # คำสั่ง PowerShell สำหรับเพิ่ม hosts และทำ caddy trust
            ps_script = f"""
            [System.IO.File]::AppendAllText('{hosts_path}', '{lines_to_add}')
            & '{exe_to_run}' trust
            """
            import base64
            encoded_cmd = base64.b64encode(ps_script.encode('utf-16le')).decode('ascii')
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
                 f"Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -EncodedCommand {encoded_cmd}' -Wait"],
                check=True
            )
            print("[+] Successfully configured hosts file and trusted Caddy certificate!")
        except Exception as e:
            print(f"[-] Could not automatically update hosts: {e}")
            print(f"[*] Please run as Administrator or add '127.0.0.1 {' '.join(domains)}' to {hosts_path} manually.")


def start_caddy_proxy():
    global caddy_process
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.abspath(os.path.join(current_dir, ".."))
        caddyfile_path = os.path.join(root_dir, "Caddyfile")
        caddy_exe = os.path.join(root_dir, "caddy.exe")
        
        # Check if caddy.exe exists in root, otherwise check system PATH, or auto-download
        exe_to_run = caddy_exe if os.path.exists(caddy_exe) else "caddy"
        import shutil
        if not os.path.exists(caddy_exe) and not shutil.which("caddy"):
            print("[*] caddy.exe not found. Downloading Caddy for Windows (64-bit)...")
            try:
                import urllib.request
                caddy_url = "https://caddyserver.com/api/download?os=windows&arch=amd64"
                urllib.request.urlretrieve(caddy_url, caddy_exe)
                if os.path.exists(caddy_exe) and os.path.getsize(caddy_exe) > 1000000:
                    print("[+] Caddy downloaded successfully!")
                    exe_to_run = caddy_exe
                else:
                    print("[-] Downloaded file is invalid.")
            except Exception as dl_err:
                print(f"[-] Could not auto-download Caddy: {dl_err}")
        
        # ตรวจสอบและตั้งค่า hosts + trust ให้อัตโนมัติถ้ายังไม่เคยตั้ง
        ensure_hosts_and_trust(root_dir, exe_to_run)
        
        if os.path.exists(caddyfile_path):
            # หา IP เครื่องในวง LAN
            lan_ip = "127.0.0.1"
            try:
                import socket
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                lan_ip = s.getsockname()[0]
                s.close()
            except Exception:
                pass

            print(f"[+] Starting Caddy Reverse Proxy (HTTPS: https://ppe.it.com -> http://localhost:3333)...")
            caddy_process = subprocess.Popen(
                [exe_to_run, "run", "--config", caddyfile_path],
                cwd=root_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            atexit.register(stop_caddy_proxy)
            print("==================================================================")
            print("  PPE DETECTION REVERSE PROXY IS READY!")
            print(f"  [Local Machine] : https://ppe.it.com  (or https://ppe.local)")
            print(f"  [LAN / Mobile ] : https://{lan_ip}  (or http://{lan_ip})")
            print("==================================================================")
        else:
            print(f"[-] Caddyfile not found at {caddyfile_path}")
    except Exception as err:
        print(f"[-] Could not auto-start Caddy proxy: {err}")

def stop_caddy_proxy():
    global caddy_process
    if caddy_process and caddy_process.poll() is None:
        print("\n[+] Stopping Caddy Reverse Proxy...")
        caddy_process.terminate()
        try:
            caddy_process.wait(timeout=3)
        except Exception:
            caddy_process.kill()


if __name__ == '__main__':
    try:
        start_caddy_proxy()
        db.init_db()
        load_model()
        def _preload_face_models():
            try:
                import face_id
                face_id.get_face_app()
                import anti_spoof
                anti_spoof._get_session()
                print("[+] [PRELOAD] Face ID & Anti-Spoof models ready.")
            except Exception as _pe:
                print(f"[Preload] Warning: {_pe}")
        threading.Thread(target=_preload_face_models, daemon=True).start()
        instance_detector.update_settings(current_settings)
        socketio.run(app, debug=False, use_reloader=False, host='localhost', port=3333, allow_unsafe_werkzeug=True)
    except Exception as e:
        print(f"Fatal error starting app: {e}")
    finally:
        stop_caddy_proxy()
