import re
import os
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime

DB = 'detections.db'  # ไฟล์เดียวกับ database.py
CODE_RE = re.compile(r'^[A-Za-z0-9_-]{1,32}$')
CODE_TTL = 60  # วินาที: รหัสที่รับไว้ตอนยังไม่มีใครเข้าตรวจ ใช้ได้นานเท่านี้


def _q(sql, args=()):
    with closing(sqlite3.connect(DB)) as c:
        rows = c.execute(sql, args).fetchall()
        c.commit()
        return rows


def init():
    _q('CREATE TABLE IF NOT EXISTS employees (code TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT "")')
    _q('CREATE TABLE IF NOT EXISTS check_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, emp_code TEXT, '
       'checked_at TEXT NOT NULL, result TEXT NOT NULL, missing TEXT NOT NULL DEFAULT "")')
    _q('CREATE INDEX IF NOT EXISTS idx_check_logs_time ON check_logs (checked_at)')
    _q('CREATE TABLE IF NOT EXISTS check_images (log_id INTEGER PRIMARY KEY, jpg BLOB NOT NULL)')
    _q('CREATE TABLE IF NOT EXISTS employee_photos (code TEXT PRIMARY KEY, photo BLOB NOT NULL)')
    _q('CREATE TABLE IF NOT EXISTS employee_history_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, emp_code TEXT NOT NULL, '
       'checked_at TEXT NOT NULL, result TEXT NOT NULL, missing TEXT NOT NULL DEFAULT "")')
    _q('CREATE INDEX IF NOT EXISTS idx_emp_hist_code_time ON employee_history_logs (emp_code, checked_at)')
    # Backfill existing check_logs into employee_history_logs once if empty
    cnt = _q('SELECT COUNT(*) FROM employee_history_logs')
    if cnt and cnt[0][0] == 0:
        _q('INSERT INTO employee_history_logs (emp_code, checked_at, result, missing) '
           'SELECT emp_code, checked_at, result, missing FROM check_logs WHERE emp_code IS NOT NULL ORDER BY id ASC')


def backup_db(backup_dir=None, keep_days=7):
    """สำรองไฟล์ฐานข้อมูล detections.db ด้วย sqlite3 backup API (ปลอดภัยขณะใช้งานจริง)"""
    if backup_dir is None:
        backup_dir = os.path.join(os.path.dirname(os.path.abspath(DB)), 'backups')
    os.makedirs(backup_dir, exist_ok=True)
    today_str = datetime.now().strftime('%Y-%m-%d')
    dest_path = os.path.join(backup_dir, f'detections_{today_str}.db')
    with closing(sqlite3.connect(DB)) as src, closing(sqlite3.connect(dest_path)) as dst:
        src.backup(dst)
    # ลบไฟล์สำรองที่เก่ากว่า keep_days วัน
    cutoff = datetime.now().timestamp() - (keep_days * 86400)
    for fname in os.listdir(backup_dir):
        if fname.startswith('detections_') and fname.endswith('.db'):
            fpath = os.path.join(backup_dir, fname)
            try:
                if os.path.getmtime(fpath) < cutoff:
                    os.remove(fpath)
            except OSError:
                pass
    return dest_path


def valid_code(code):
    return bool(code) and bool(CODE_RE.match(code))


def employee_exists(code):
    """ตรวจสอบว่ามีรหัสพนักงานนี้อยู่ในฐานข้อมูลจริงหรือไม่"""
    if not valid_code(code):
        return False
    rows = _q('SELECT 1 FROM employees WHERE code = ?', (code,))
    return bool(rows)


def name_of(code):
    rows = _q('SELECT name FROM employees WHERE code = ?', (code,))
    return rows[0][0] if rows else ''


def add_employees(text):
    """หนึ่งบรรทัดต่อคน: รหัส,ชื่อ  คืนจำนวนที่เพิ่มหรืออัปเดต"""
    n = 0
    for line in (text or '').splitlines():
        parts = re.split(r'[,\t ]+', line.strip(), maxsplit=1)
        code = parts[0] if parts else ''
        if valid_code(code):
            _q('INSERT OR REPLACE INTO employees (code, name) VALUES (?, ?)',
               (code, parts[1].strip() if len(parts) > 1 else ''))
            n += 1
    return n


def delete_employee(code):
    _q('DELETE FROM employee_photos WHERE code = ?', (code,))
    _q('DELETE FROM employees WHERE code = ?', (code,))


def update_employee(old_code, new_code, new_name, photo_bytes=None, remove_photo=False):
    """
    แก้ไขข้อมูลพนักงาน: รองรับทั้งเปลี่ยนรหัส (new_code), เปลี่ยนชื่อ (new_name)
    และอัปเดตรูปถ่าย (photo_bytes) หรือลบรูปถ่าย (remove_photo=True)
    หากมีการเปลี่ยนรหัส จะอัปเดต foreign references ใน check_logs และ employee_photos ให้ด้วย
    """
    if not valid_code(old_code) or not valid_code(new_code):
        return False, "รหัสพนักงานไม่ถูกต้อง"
    
    with closing(sqlite3.connect(DB)) as c:
        # หากเปลี่ยนรหัส ตรวจสอบว่ารหัสใหม่ซ้ำกับคนอื่นหรือไม่
        if old_code != new_code:
            exists = c.execute('SELECT 1 FROM employees WHERE code = ?', (new_code,)).fetchone()
            if exists:
                return False, f"รหัส {new_code} มีในระบบแล้ว ไม่สามารถใช้ซ้ำได้"
            
            # อัปเดตในตาราง employees
            c.execute('UPDATE employees SET code = ?, name = ? WHERE code = ?', (new_code, new_name, old_code))
            # อัปเดตรหัสในประวัติการตรวจ (check_logs) ให้สอดคล้องกัน
            c.execute('UPDATE check_logs SET emp_code = ? WHERE emp_code = ?', (new_code, old_code))
            # อัปเดตรหัสในตารางรูปภาพ
            c.execute('UPDATE employee_photos SET code = ? WHERE code = ?', (new_code, old_code))
        else:
            c.execute('UPDATE employees SET name = ? WHERE code = ?', (new_name, old_code))
        
        target_code = new_code
        if remove_photo:
            c.execute('DELETE FROM employee_photos WHERE code = ?', (target_code,))
        elif photo_bytes:
            c.execute('INSERT OR REPLACE INTO employee_photos (code, photo) VALUES (?, ?)', (target_code, sqlite3.Binary(photo_bytes)))
            
        c.commit()
    return True, "แก้ไขข้อมูลสำเร็จ"


def save_employee_photo(code, photo_bytes):
    """บันทึกภาพถ่ายโปรไฟล์ของพนักงานลงในฐานข้อมูล (JPG/PNG bytes)"""
    if not valid_code(code) or not photo_bytes:
        return False
    _q('INSERT OR REPLACE INTO employee_photos (code, photo) VALUES (?, ?)', (code, sqlite3.Binary(photo_bytes)))
    return True


def get_employee_photo(code):
    """ดึงภาพถ่ายโปรไฟล์ของพนักงาน (คืนค่า bytes หรือ None ถ้าไม่มี)"""
    if not valid_code(code):
        return None
    rows = _q('SELECT photo FROM employee_photos WHERE code = ?', (code,))
    return bytes(rows[0][0]) if rows else None


def has_employee_photo(code):
    """ตรวจสอบว่าพนักงานคนนี้มีรูปโปรไฟล์หรือไม่"""
    if not valid_code(code):
        return False
    rows = _q('SELECT 1 FROM employee_photos WHERE code = ?', (code,))
    return bool(rows)


def log_check(code, result, missing):
    """บันทึกผลหนึ่งครั้ง คืน id ของแถวที่เพิ่ม"""
    with closing(sqlite3.connect(DB)) as c:
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        miss_str = ','.join(missing or [])
        cur = c.execute('INSERT INTO check_logs (emp_code, checked_at, result, missing) VALUES (?, ?, ?, ?)',
                        (code, ts, result, miss_str))
        if code:
            c.execute('INSERT INTO employee_history_logs (emp_code, checked_at, result, missing) VALUES (?, ?, ?, ?)',
                      (code, ts, result, miss_str))
        c.commit()
        return cur.lastrowid


def save_image(log_id, jpg):
    """เก็บภาพ JPEG ของการตรวจครั้งนั้นลงฐานข้อมูล (ตารางแยก เพื่อไม่ให้ตารางผลหนัก)"""
    _q('INSERT OR REPLACE INTO check_images (log_id, jpg) VALUES (?, ?)', (log_id, sqlite3.Binary(jpg)))


def get_image(log_id):
    rows = _q('SELECT jpg FROM check_images WHERE log_id = ?', (log_id,))
    return bytes(rows[0][0]) if rows else None


def recent_logs(limit=50):
    rows = _q('SELECT l.id, l.checked_at, l.emp_code, e.name, l.result, l.missing, '
              '(SELECT 1 FROM check_images i WHERE i.log_id = l.id) FROM check_logs l '
              'LEFT JOIN employees e ON e.code = l.emp_code ORDER BY l.id DESC LIMIT ?', (limit,))
    return [{'id': i, 'time': t, 'code': c, 'name': n or '', 'result': r,
             'missing': m.split(',') if m else [], 'has_image': bool(img)}
            for i, t, c, n, r, m, img in rows]


def employee_logs(code, limit=100):
    """ดึงประวัติการตรวจทั้งหมดของพนักงานคนนั้นย้อนหลัง (จากตารางแยก employee_history_logs) เรียงจากใหม่ไปเก่า"""
    rows = _q('SELECT h.id, h.checked_at, h.emp_code, e.name, h.result, h.missing '
              'FROM employee_history_logs h '
              'LEFT JOIN employees e ON e.code = h.emp_code WHERE h.emp_code = ? ORDER BY h.id DESC LIMIT ?',
              (code, limit))
    return [{'id': i, 'time': t, 'code': c, 'name': n or '', 'result': r,
             'missing': m.split(',') if m else [], 'has_image': False}
            for i, t, c, n, r, m in rows]


def today_summary():
    """สถานะของพนักงานแต่ละคนวันนี้: ใช้ผลล่าสุดของวัน ถ้าไม่มีผลเลยคือ 'none' (ยังไม่ตรวจ)"""
    today = datetime.now().strftime('%Y-%m-%d')
    latest = {r[0]: r for r in _q(
        'SELECT emp_code, result, missing, checked_at FROM check_logs WHERE id IN '
        '(SELECT MAX(id) FROM check_logs WHERE checked_at >= ? AND emp_code IS NOT NULL GROUP BY emp_code)',
        (today,))}
    rows, counts = [], {'pass': 0, 'fail': 0, 'none': 0}
    for code, name in _q('SELECT code, name FROM employees ORDER BY code'):
        r = latest.get(code)
        status = r[1] if r else 'none'
        counts[status] += 1
        has_photo = has_employee_photo(code)
        rows.append({'code': code, 'name': name, 'status': status,
                     'has_photo': has_photo,
                     'photo_url': f'/api/employees/{code}/photo' if has_photo else None,
                     'time': r[3] if r else None, 'missing': r[2].split(',') if r and r[2] else []})
    unknown = dict(_q('SELECT result, COUNT(*) FROM check_logs WHERE checked_at >= ? AND '
                      '(emp_code IS NULL OR emp_code NOT IN (SELECT code FROM employees)) GROUP BY result',
                      (today,)))
    return {'date': today, 'counts': counts, 'employees': rows, 'unknown': unknown}


def delete_logs_by_ids(log_ids):
    """ลบประวัติการตรวจและรูปภาพตามรายการ ID ที่เลือก (list of ints/strings)"""
    if not log_ids:
        return 0
    clean_ids = []
    for x in log_ids:
        try:
            clean_ids.append(int(x))
        except (ValueError, TypeError):
            continue
    if not clean_ids:
        return 0
    placeholders = ','.join('?' for _ in clean_ids)
    _q(f'DELETE FROM check_images WHERE log_id IN ({placeholders})', clean_ids)
    _q(f'DELETE FROM check_logs WHERE id IN ({placeholders})', clean_ids)
    return len(clean_ids)


def delete_logs_by_result(result_status):
    """ลบประวัติการตรวจและรูปภาพตามผลตรวจ เช่น 'fail' หรือ 'pass'"""
    if result_status not in ('fail', 'pass'):
        return 0
    rows = _q('SELECT id FROM check_logs WHERE result = ?', (result_status,))
    ids = [r[0] for r in rows]
    if not ids:
        return 0
    return delete_logs_by_ids(ids)


def clear_logs():
    """ล้างประวัติการตรวจ (check_logs) และรูปภาพบันทึก (check_images) ทั้งหมดออกจากฐานข้อมูล"""
    _q('DELETE FROM check_images')
    _q('DELETE FROM check_logs')
    # รีเซ็ต auto-increment ของ sqlite_sequence (ถ้ามี)
    try:
        _q("DELETE FROM sqlite_sequence WHERE name IN ('check_logs', 'check_images')")
    except Exception:
        pass
    return True


class CheckRecorder:
    """จำรหัสพนักงานของรอบตรวจปัจจุบัน และบันทึกผลเมื่อสถานะเปลี่ยนจาก checking เป็น pass/fail"""

    def __init__(self):
        self.lock = threading.Lock()
        self.code = None
        self.name = ''
        self.code_time = 0.0
        self.prev = 'idle'

    def clear(self):
        """ล้างรหัสพนักงานค้างทันที (เช่น เมื่อเริ่มรอบใหม่หรือรีเฟรช)"""
        with self.lock:
            self.code = None
            self.name = ''
            self.code_time = 0.0

    def set_code(self, code):
        """คืน True ถ้าเป็นรหัสใหม่ที่ใช้ได้"""
        code = (code or '').strip()
        if not valid_code(code):
            return False
        name = name_of(code)
        with self.lock:
            same = code == self.code
            self.code, self.name, self.code_time = code, name, time.time()
            return not same

    def current(self):
        with self.lock:
            if self.code and self.prev == 'idle' and time.time() - self.code_time > CODE_TTL:
                self.code = None
            if not self.code:
                return None
            has_photo = has_employee_photo(self.code)
            return {
                'code': self.code,
                'name': self.name,
                'has_photo': has_photo,
                'photo_url': f'/api/employees/{self.code}/photo'
            }

    def observe(self, st):
        """คืน {'id', 'result'} ของแถวที่เพิ่งบันทึก ถ้ารอบนี้เพิ่งตัดสินผล ไม่งั้นคืน None"""
        s = st['state']
        logged = None
        with self.lock:
            if s == 'checking' and self.prev == 'idle' and self.code and time.time() - self.code_time > CODE_TTL:
                self.code = None
            if self.prev == 'checking' and s in ('pass', 'fail'):
                logged = {'id': log_check(self.code, s, st.get('missing', [])), 'result': s, 'code': self.code, 'name': self.name, 'missing': st.get('missing', [])}
            if s == 'idle' and self.prev != 'idle':
                self.code = None  # จบรอบแล้ว คนถัดไปต้องแสดงรหัสใหม่
            self.prev = s
        return logged
