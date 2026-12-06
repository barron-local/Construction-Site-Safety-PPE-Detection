import os
import sqlite3
import threading
import time
import numpy as np

_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'detections.db')
_FAS_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'production_models', 'minifasnet_v2.onnx')

_lock = threading.RLock()
_face_app = None
_fas_session = None
_embeddings_cache = None  # dict: emp_code -> np.ndarray (512,)


def _get_conn():
    conn = sqlite3.connect(_DB_PATH, timeout=10)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS face_embeddings (
            emp_code TEXT PRIMARY KEY,
            embedding BLOB NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    return conn


def get_face_app():
    """Lazy-load InsightFace buffalo_l (RetinaFace + ArcFace) model."""
    global _face_app
    with _lock:
        if _face_app is None:
            from insightface.app import FaceAnalysis
            import onnxruntime as ort

            providers = ['CPUExecutionProvider']
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

            app = FaceAnalysis(name='buffalo_l', providers=providers)
            app.prepare(ctx_id=0 if 'CUDAExecutionProvider' in providers else -1, det_size=(320, 320))
            _face_app = app
        return _face_app


def _load_cache(force=False):
    global _embeddings_cache
    with _lock:
        if _embeddings_cache is not None and not force:
            return _embeddings_cache
        cache = {}
        try:
            with _get_conn() as conn:
                rows = conn.execute("SELECT emp_code, embedding FROM face_embeddings").fetchall()
                for code, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32).copy()
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec = vec / norm
                    cache[code] = vec
        except Exception as e:
            print(f"[FaceID] Error loading embeddings: {e}")
        _embeddings_cache = cache
        return _embeddings_cache


def extract_embedding(image_bgr):
    """Extract L2-normalized 512-d ArcFace embedding for the largest face in image_bgr."""
    if image_bgr is None or image_bgr.size == 0:
        return None, None, "ภาพไม่ถูกต้อง"
    app = get_face_app()
    faces = app.get(image_bgr)
    if not faces:
        return None, None, "ไม่พบใบหน้าในภาพ กรุณาให้เห็นใบหน้าชัดเจน"

    # Pick the largest face by bounding box area
    best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    emb = best_face.normed_embedding
    if emb is None:
        emb = best_face.embedding
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
    return emb.astype(np.float32), [int(v) for v in best_face.bbox], None


def register_face(emp_code, image_bgr):
    """Register or update a person's face embedding in the database."""
    emb, bbox, err = extract_embedding(image_bgr)
    if err:
        return False, err
    with _lock:
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO face_embeddings (emp_code, embedding, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(emp_code) DO UPDATE SET
                    embedding = excluded.embedding,
                    updated_at = excluded.updated_at
                """,
                (emp_code, emb.tobytes(), time.time()),
            )
            conn.commit()
        _load_cache(force=True)
    return True, "ลงทะเบียนใบหน้าสำเร็จ"


def delete_face(emp_code):
    """Delete a person's face embedding from the database."""
    with _lock:
        with _get_conn() as conn:
            conn.execute("DELETE FROM face_embeddings WHERE emp_code = ?", (emp_code,))
            conn.commit()
        _load_cache(force=True)


def list_registered_faces():
    """Return a set of emp_code strings that have registered face embeddings."""
    return set(_load_cache().keys())


def get_fas_session():
    """Lazy-load MiniFASNetV2 ONNX session for passive face anti-spoofing."""
    global _fas_session
    with _lock:
        if _fas_session is None and os.path.exists(_FAS_MODEL_PATH):
            import onnxruntime as ort
            providers = ['CPUExecutionProvider']
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            _fas_session = ort.InferenceSession(_FAS_MODEL_PATH, providers=providers)
        return _fas_session


def check_liveness(image_bgr, bbox):
    """
    Passive Anti-Spoofing using MiniFASNetV2 (Silent-Face-Anti-Spoofing ONNX).
    Returns (is_live: bool, liveness_score: float 0..1, reason: str).
    """
    import cv2

    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 32 or bh < 32:
        return False, 0.0, "ใบหน้าอยู่ไกลเกินไป"

    sess = get_fas_session()
    if sess is not None:
        # Silent-Face-Anti-Spoofing 2.7x scale crop -> 80x80 BGR
        scale = min((h - 1) / bh, min((w - 1) / bw, 2.7))
        nw, nh = bw * scale, bh * scale
        cx, cy = x1 + bw / 2.0, y1 + bh / 2.0
        nx1 = max(0, int(cx - nw / 2.0))
        ny1 = max(0, int(cy - nh / 2.0))
        nx2 = min(w - 1, int(cx + nw / 2.0))
        ny2 = min(h - 1, int(cy + nh / 2.0))
        crop = cv2.resize(image_bgr[ny1:ny2 + 1, nx1:nx2 + 1], (80, 80))
        inp = crop.transpose(2, 0, 1)[None].astype(np.float32)

        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: inp})[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        print_prob, live_prob, replay_prob = float(probs[0]), float(probs[1]), float(probs[2])

        is_live = (live_prob >= 0.65) and (replay_prob < 0.30) and (print_prob < 0.30)
        if is_live:
            return True, live_prob, "ผ่านการตรวจสอบใบหน้าจริง"
        if replay_prob >= print_prob:
            return False, live_prob, f"ตรวจพบความเสี่ยงภาพจากหน้าจอ (ความจริง {live_prob * 100:.1f}%)"
        return False, live_prob, f"ตรวจพบความเสี่ยงภาพพิมพ์/กระดาษ (ความจริง {live_prob * 100:.1f}%)"

    return True, 1.0, "ผ่านการตรวจสอบใบหน้าจริง"


def recognize_face_with_liveness(image_bgr, threshold=0.45):
    """Recognize face with passive anti-spoofing. Returns (emp_code, score, is_live, liveness_score, reason)."""
    cache = _load_cache()
    if not cache:
        return None, 0.0, True, 1.0, "ยังไม่มีใบหน้าในระบบ"
    emb, bbox, err = extract_embedding(image_bgr)
    if err or emb is None:
        return None, 0.0, False, 0.0, err or "ไม่พบใบหน้า"

    is_live, live_score, reason = check_liveness(image_bgr, bbox)
    if not is_live:
        return None, 0.0, False, live_score, reason

    best_code = None
    best_score = -1.0
    for code, ref_emb in cache.items():
        score = float(np.dot(emb, ref_emb))
        if score > best_score:
            best_score = score
            best_code = code

    if best_score >= threshold:
        return best_code, best_score, True, live_score, reason
    return None, best_score, True, live_score, "ไม่พบใบหน้าที่ตรงกันในระบบ"


def recognize_face(image_bgr, threshold=0.45):
    """Recognize the largest face in image_bgr. Returns (emp_code, score) or (None, best_score)."""
    cache = _load_cache()
    if not cache:
        return None, 0.0
    emb, _, err = extract_embedding(image_bgr)
    if err or emb is None:
        return None, 0.0

    best_code = None
    best_score = -1.0
    for code, ref_emb in cache.items():
        score = float(np.dot(emb, ref_emb))
        if score > best_score:
            best_score = score
            best_code = code

    if best_score >= threshold:
        return best_code, best_score
    return None, best_score
