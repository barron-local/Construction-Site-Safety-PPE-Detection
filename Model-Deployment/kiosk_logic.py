import math
import threading
import time

KEYWORDS = {
    'helmet': ('hardhat', 'hard hat', 'hard-hat', 'helmet'),
    'vest': ('vest',),
    'mask': ('mask', 'respirator'),
}
ORDER = ['helmet', 'vest', 'mask']

# ปรับค่าได้ที่นี่ หรือใส่ใน settings.json เป็น kiosk_<ชื่อ> เช่น kiosk_check_seconds
DEFAULTS = dict(
    check_seconds=3.0,       # เวลาตรวจต่อรอบ
    pass_hold=4.0,           # แสดง "ผ่าน" 4 วินาที แล้วกลับสู่หน้าพร้อมตรวจ
    fail_hold=4.0,           # แสดง "ไม่ผ่าน" 4 วินาที แล้วกลับสู่หน้าพร้อมตรวจ
    leave_seconds=2.0,       # ไม่เห็นคนกี่วินาทีถึงกลับไปรอคนถัดไป
    enter_seconds=0.6,       # ต้องเห็นคนต่อเนื่องกี่วินาทีถึงเริ่มตรวจ
    lost_grace=1.0,          # คนหายจากภาพชั่วคราวได้กี่วินาที
    min_ratio=0.40,          # ต้องเห็นอุปกรณ์ในกี่ส่วนของเฟรมถึงนับว่าใส่ (ลดเหลือ 0.40 เพื่อรองรับ motion blur และมุมเอียงของกล้องจริง)
    conf_min=0.40,           # ความมั่นใจขั้นต่ำของอุปกรณ์ในสตรีมสด
    person_conf_min=0.45,
    min_person_height=0.30,  # คนต้องสูงอย่างน้อยกี่ส่วนของภาพ (ไกลเกินไม่ตรวจ)
    min_frames=5,            # ต้องตรวจอย่างน้อย 5 เฟรมเพื่อเสถียรภาพสูงสุด
)


def classify(name):
    """คืน (item, is_negative) เช่น 'NO-Safety Vest' -> ('vest', True)"""
    n = name.lower().strip()
    neg = n.startswith(('no-', 'no ', 'no_'))
    for item, words in KEYWORDS.items():
        if any(w in n for w in words):
            return item, neg
    return None, False


class KioskSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.qr_enabled = False
        self.reset()

    def reset(self):
        with self.lock:
            self.state = 'idle'
            self.qr_enabled = False
            self.since = time.time()
            self.last_seen = 0.0
            self.present_since = None
            self.hint = None
            self.result = {}
            self.missing = []
            self.invalid_employee = False
            self._clear_tally()
            self.snap = self._snapshot(time.time(), [], DEFAULTS)

    def enable_qr(self):
        """เปิดรับการสแกน QR Code (เรียกเมื่อเข้าสู่หน้า 'ระบุตัวตน')"""
        with self.lock:
            self.qr_enabled = True

    def disable_qr(self):
        """ปิดรับการสแกน QR Code"""
        with self.lock:
            self.qr_enabled = False

    def is_qr_enabled(self):
        with self.lock:
            return self.qr_enabled

    def trigger_check(self):
        """ผู้ใช้กดปุ่ม 'เริ่มตรวจ' หรือกดยืนยันบัตรพนักงาน"""
        with self.lock:
            if self.state in ('idle', 'checking'):
                now = time.time()
                self._begin(now)
                self.snap = self._snapshot(now, [k for k in ORDER], DEFAULTS)
                return True
            return False

    def _clear_tally(self):
        self.total = 0
        self.start = None
        self.pos = {k: 0 for k in ORDER}
        self.neg = {k: 0 for k in ORDER}
        self.pos_conf_sum = {k: 0.0 for k in ORDER}
        self.neg_conf_sum = {k: 0.0 for k in ORDER}

    def _go(self, state, now):
        self.state = state
        self.since = now
        if state in ('idle', 'checking'):
            self.result, self.missing = {}, []
            self.invalid_employee = False
        if state == 'idle':
            self._clear_tally()

    def _begin(self, now):
        self._go('checking', now)
        self._clear_tally()
        self.start = now

    def _subject(self, dets, frame_h, cfg, frame_w=None):
        best, best_score, too_small, n = None, 0.0, False, 0
        for d in dets:
            if d['class'].lower() != 'person' or d['confidence'] < cfg['person_conf_min']:
                continue
            x1, y1, x2, y2 = d['bbox']
            if (y2 - y1) < cfg['min_person_height'] * frame_h:
                too_small = True
                continue
            n += 1
            area = (x2 - x1) * (y2 - y1)
            center_w = 1.0
            if frame_w and frame_w > 0:
                cx = (x1 + x2) * 0.5
                center_w = 1.0 - 0.4 * min(1.0, abs(cx - frame_w * 0.5) / (frame_w * 0.5))
            facing_w = 2.0 if d.get('facing_camera') else 1.0
            score = area * center_w * facing_w
            if score > best_score:
                best, best_score = d, score
        return best, too_small, n

    def _tally(self, dets, subject, cfg):
        x1, y1, x2, y2 = subject['bbox']
        pw = x2 - x1
        ph = y2 - y1
        head_box = [x1 - 0.05 * pw, y1 - 0.15 * ph, x2 + 0.05 * pw, y1 + 0.38 * ph]
        torso_box = [x1 - 0.05 * pw, y1 + 0.15 * ph, x2 + 0.05 * pw, y1 + 0.85 * ph]

        pos, neg = set(), set()
        pos_confs, neg_confs = {}, {}
        for d in dets:
            item, is_neg = classify(d['class'])
            if not item or d['confidence'] < cfg['conf_min']:
                continue
            bx1, by1, bx2, by2 = d['bbox']
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            c_conf = float(d['confidence'])
            
            # Match anatomically to subject's body parts:
            matched = False
            if item == 'helmet':
                if head_box[0] <= cx <= head_box[2] and head_box[1] <= cy <= head_box[3]:
                    matched = True
            elif item == 'vest':
                if torso_box[0] <= cx <= torso_box[2] and torso_box[1] <= cy <= torso_box[3]:
                    matched = True
            elif item == 'mask':
                if head_box[0] <= cx <= head_box[2] and head_box[1] <= cy <= head_box[3]:
                    matched = True
            else:
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    matched = True

            if matched:
                if is_neg:
                    neg.add(item)
                    neg_confs[item] = max(neg_confs.get(item, 0.0), c_conf)
                else:
                    pos.add(item)
                    pos_confs[item] = max(pos_confs.get(item, 0.0), c_conf)

        self.total += 1
        for i in pos:
            self.pos[i] += 1
            self.pos_conf_sum[i] += pos_confs[i]
        for i in neg:
            self.neg[i] += 1
            self.neg_conf_sum[i] += neg_confs[i]

    def _worn(self, item, cfg):
        if self.total == 0:
            return False
        pos_cnt = self.pos[item]
        neg_cnt = self.neg[item]
        ratio = pos_cnt / self.total
        
        # Multi-frame voting logic:
        # 1. Standard ratio passing threshold (>= min_ratio, e.g. 0.40) and positive votes beat negative votes
        # 2. Or high confidence positive consensus (worker is clearly wearing item across multiple stable frames)
        pos_weight = self.pos_conf_sum[item]
        neg_weight = self.neg_conf_sum[item]
        
        if pos_cnt > neg_cnt and ratio >= cfg['min_ratio']:
            return True
        if pos_weight > neg_weight * 1.3 and ratio >= (cfg['min_ratio'] * 0.75):
            return True
        return False

    def _finish(self, required, cfg, now, is_valid_employee=True):
        self.result = {i: ('ok' if self._worn(i, cfg) else 'missing') for i in required}
        self.missing = [i for i, v in self.result.items() if v == 'missing']
        self.invalid_employee = not is_valid_employee
        # ถ้าไม่มีรหัสพนักงานที่ถูกต้องในระบบ ให้ผลลัพธ์เป็น fail (ไม่ผ่าน) เสมอ
        if not is_valid_employee:
            self._go('fail', now)
        else:
            self._go('fail' if self.missing else 'pass', now)

    def update(self, detections, frame_shape, settings=None, now=None, is_valid_employee=True):
        now = time.time() if now is None else now
        s = settings or {}
        cfg = {k: s.get('kiosk_' + k, v) for k, v in DEFAULTS.items()}
        req_cfg = s.get('required_ppe') or {'helmet': True, 'vest': True}
        required = [k for k in ORDER if req_cfg.get(k)]
        with self.lock:
            frame_w = frame_shape[1] if len(frame_shape) > 1 else None
            subject, too_small, n = self._subject(detections, frame_shape[0], cfg, frame_w=frame_w)
            crowded = n > 1  # มีคนใกล้กล้องมากกว่าหนึ่งคน
            present = subject is not None
            if present:
                self.last_seen = now
                if self.present_since is None:
                    self.present_since = now
            elif now - self.last_seen > cfg['lost_grace']:
                self.present_since = None
            if crowded and self.state in ('idle', 'checking'):
                self.hint = 'multiple'
            else:
                self.hint = 'too_far' if (too_small and not present and self.state == 'idle') else None

            if self.state == 'idle':
                # ไม่เริ่มตรวจอัตโนมัติ ต้องรอ trigger_check() จากการกดปุ่ม 'เริ่มตรวจ' หรือสแกนบัตรสำเร็จเท่านั้น
                pass
            elif self.state == 'checking':
                if crowded:
                    self._begin(now)  # เริ่มนับใหม่ รอจนเหลือคนเดียว
                elif present:
                    self._tally(detections, subject, cfg)
                elapsed = now - self.start
                if not present and now - self.last_seen > cfg['lost_grace']:
                    self._go('idle', now)
                elif elapsed >= cfg['check_seconds']:
                    if self.total >= cfg['min_frames']:
                        self._finish(required, cfg, now, is_valid_employee=is_valid_employee)
                    elif elapsed >= 2 * cfg['check_seconds']:
                        self._go('idle', now)
            elif self.state == 'pass':
                if now - self.since >= cfg['pass_hold']:
                    self._go('idle', now)
            elif self.state == 'fail':
                if now - self.since >= cfg['fail_hold']:
                    self._go('idle', now)

            self.snap = self._snapshot(now, required, cfg)
            return self.snap

    def _snapshot(self, now, required, cfg):
        checking = self.state == 'checking' and self.start is not None
        if self.state in ('pass', 'fail'):
            items = dict(self.result)
        else:
            items = {i: ('ok' if checking and self.total >= 2 and self._worn(i, cfg) else 'pending')
                     for i in required}
        elapsed = (now - self.start) if checking else 0
        return {
            'state': self.state,
            'progress': 1.0 if self.state in ('pass', 'fail') else round(min(1.0, elapsed / cfg['check_seconds']), 3),
            'seconds_left': max(0, math.ceil(cfg['check_seconds'] - elapsed)) if checking else 0,
            'required': required,
            'items': items,
            'missing': list(self.missing),
            'invalid_employee': getattr(self, 'invalid_employee', False),
            'hint': self.hint,
            'updated_at': time.time(),
        }

    def get_state(self):
        with self.lock:
            s = dict(self.snap)
        s['stale'] = time.time() - s['updated_at'] > 2.5
        return s
