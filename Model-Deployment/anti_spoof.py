"""
Face / Screen Anti-Spoofing using MiniFASNetV2 (Silent-Face-Anti-Spoofing ONNX).
Distinguishes real live faces/persons from mobile phone / tablet / printed photo spoofs.
"""
import os
import cv2
import numpy as np

_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'models', 'anti_spoof', '2.7_80x80_MiniFASNetV2.onnx'
)

_session = None
_input_name = None
_face_cascade = None


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        xml = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        if os.path.exists(xml):
            _face_cascade = cv2.CascadeClassifier(xml)
    return _face_cascade


def _get_session():
    global _session, _input_name
    if _session is not None:
        return _session, _input_name
    if not os.path.exists(_MODEL_PATH):
        return None, None
    try:
        import onnxruntime as ort
        _session = ort.InferenceSession(_MODEL_PATH, providers=['CPUExecutionProvider'])
        _input_name = _session.get_inputs()[0].name
        return _session, _input_name
    except Exception as e:
        print(f"[AntiSpoof] Failed to load MiniFASNetV2: {e}")
        return None, None


def _crop_2_7x(img_bgr, bbox, out_w=80, out_h=80):
    """Crop 2.7x scaled square around the head/face region as expected by 2.7_80x80_MiniFASNetV2."""
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    scale = min((h_img - 1) / bh, min((w_img - 1) / bw, 2.7))
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    new_w = bw * scale
    new_h = bh * scale

    nx1 = max(0, int(cx - new_w / 2.0))
    ny1 = max(0, int(cy - new_h / 2.0))
    nx2 = min(w_img - 1, int(cx + new_w / 2.0))
    ny2 = min(h_img - 1, int(cy + new_h / 2.0))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    crop = img_bgr[ny1:ny2 + 1, nx1:nx2 + 1]
    return cv2.resize(crop, (out_w, out_h))


def check_liveness(frame_bgr, person_bbox, threshold=0.35):
    """
    Check if a detected person's face region is a real live person or a screen/photo spoof.
    Returns (is_real: bool, real_prob: float).
    """
    sess, in_name = _get_session()
    if sess is None or frame_bgr is None or person_bbox is None:
        return True, 1.0

    h_img, w_img = frame_bgr.shape[:2]
    px1, py1, px2, py2 = [max(0, int(v)) for v in person_bbox]
    px2, py2 = min(w_img, px2), min(h_img, py2)
    ph = max(1, py2 - py1)

    # Search for actual face in the upper 55% of person_bbox
    upper_y2 = min(h_img, py1 + int(0.55 * ph))
    roi = frame_bgr[py1:upper_y2, px1:px2]
    if roi.size == 0:
        return True, 1.0

    cascade = _get_face_cascade()
    head_box = None
    if cascade is not None:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            head_box = [px1 + fx, py1 + fy, px1 + fx + fw, py1 + fy + fh]

    if head_box is None:
        return True, 1.0

    patch = _crop_2_7x(frame_bgr, head_box, 80, 80)
    if patch is None:
        return True, 1.0

    blob = patch.astype(np.float32).transpose(2, 0, 1)[None, ...]  # (1, 3, 80, 80) BGR 0..255
    logits = sess.run(None, {in_name: blob})[0][0]
    exp = np.exp(logits - np.max(logits))
    probs = exp / np.sum(exp)
    real_prob = float(probs[1])
    return real_prob >= threshold, real_prob
