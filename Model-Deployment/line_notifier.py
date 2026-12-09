import base64
import json
import os
import threading
import time
import urllib.request
import urllib.error

LINE_API_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_API_REPLY_URL = "https://api.line.me/v2/bot/message/reply"
IMGUR_UPLOAD_URL = "https://api.imgur.com/3/image"

IMGBB_API_KEY = "3b2b2ce22c7d4af9cc5047d8db3fa3ed"

class LineNotifier:
    """
    LineNotifier สำหรับส่งการแจ้งเตือนผลตรวจ PPE ผ่าน LINE Messaging API
    ด้วยเลย์เอาต์ Minimal Notion Style (No Emoji) พร้อมรูปถ่าย
    """
    def __init__(self, settings_provider=None):
        self.settings_provider = settings_provider

    def _get_config(self):
        if self.settings_provider:
            s = self.settings_provider()
            line_cfg = s.get('line_notify', {})
            required_ppe = s.get('required_ppe', {})
            return {
                'enabled': line_cfg.get('enabled', False),
                'channel_token': line_cfg.get('channel_token', '').strip(),
                'destination_id': line_cfg.get('destination_id', '').strip(),
                'notify_on_pass': line_cfg.get('notify_on_pass', True),
                'notify_on_fail': line_cfg.get('notify_on_fail', True),
                'public_base_url': line_cfg.get('public_base_url', '').strip(),
                'required_ppe': {
                    'helmet': required_ppe.get('helmet', True),
                    'vest': required_ppe.get('vest', True),
                    'mask': required_ppe.get('mask', False)
                }
            }
        return {'required_ppe': {'helmet': True, 'vest': True, 'mask': False}}

    def upload_image_to_public_cdn(self, jpg_bytes):
        """
        อัปโหลดภาพ Snapshot ขึ้น ImgBB API อย่างเป็นทางการ (เสถียร 100%, LINE โหลดภาพได้แน่นอน)
        """
        if not jpg_bytes:
            return None
        try:
            import base64
            b64_data = base64.b64encode(jpg_bytes).decode('utf-8')
            payload = urllib.parse.urlencode({
                'key': IMGBB_API_KEY,
                'image': b64_data
            }).encode('utf-8')
            
            req = urllib.request.Request(
                'https://api.imgbb.com/1/upload',
                data=payload,
                headers={'Content-Type': 'application/x-www-form-urlencoded'}
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                res = json.loads(r.read().decode('utf-8'))
                if res.get('success'):
                    # ดึง display_url หรือ image url ตรงๆ ที่ LINE รองรับ
                    direct_url = res['data'].get('display_url') or res['data'].get('url')
                    print(f"[LineNotifier] ImgBB upload success: {direct_url}")
                    return direct_url
        except Exception as e:
            print(f"[LineNotifier] ImgBB upload error: {e}")
        return None

    def build_notion_flex_bubble(self, title, worker_id, worker_name, timestamp, status_text, is_pass, items, image_url=None, log_id=None):
        """
        สร้าง Flex Bubble Container สไตล์ Ultra Minimal Notion Style (No Emoji)
        """
        status_color = "#1E6637" if is_pass else "#C0392B"
        
        # กล่อง Properties
        prop_rows = [
            {
                "type": "box",
                "layout": "horizontal",
                "contents": [
                    {"type": "text", "text": "รหัสพนักงาน", "size": "xs", "color": "#787774", "flex": 3},
                    {"type": "text", "text": str(worker_id or "ไม่ระบุรหัส"), "size": "xs", "color": "#37352F", "weight": "bold", "flex": 5}
                ]
            }
        ]
        
        if worker_name:
            prop_rows.append({
                "type": "box",
                "layout": "horizontal",
                "contents": [
                    {"type": "text", "text": "ชื่อ-นามสกุล", "size": "xs", "color": "#787774", "flex": 3},
                    {"type": "text", "text": str(worker_name), "size": "xs", "color": "#37352F", "flex": 5}
                ]
            })

        prop_rows.extend([
            {
                "type": "box",
                "layout": "horizontal",
                "contents": [
                    {"type": "text", "text": "วัน-เวลา", "size": "xs", "color": "#787774", "flex": 3},
                    {"type": "text", "text": str(timestamp), "size": "xs", "color": "#37352F", "flex": 5}
                ]
            },
            {
                "type": "box",
                "layout": "horizontal",
                "contents": [
                    {"type": "text", "text": "สถานะ", "size": "xs", "color": "#787774", "flex": 3},
                    {"type": "text", "text": status_text, "size": "xs", "color": status_color, "weight": "bold", "flex": 5}
                ]
            }
        ])

        # กล่อง Checklist อุปกรณ์
        checklist_items = []
        for item_name, state in items:
            is_verified = (state == "สวมใส่เรียบร้อย" or state.upper() == "VERIFIED")
            pill_bg = "#E8F5E9" if is_verified else "#FFEBEE"
            pill_color = "#2E7D32" if is_verified else "#C62828"
            
            checklist_items.append({
                "type": "box",
                "layout": "horizontal",
                "alignItems": "center",
                "contents": [
                    {"type": "text", "text": item_name, "size": "xxs", "color": "#37352F", "flex": 5, "gravity": "center"},
                    {
                        "type": "box",
                        "layout": "vertical",
                        "backgroundColor": pill_bg,
                        "cornerRadius": "3px",
                        "paddingStart": "8px",
                        "paddingEnd": "8px",
                        "paddingTop": "2px",
                        "paddingBottom": "2px",
                        "flex": 0,
                        "contents": [
                            {"type": "text", "text": state, "size": "xxs", "color": pill_color, "weight": "bold", "align": "center", "wrap": False}
                        ]
                    }
                ]
            })

        body_contents = [
            {
                "type": "text",
                "text": title,
                "weight": "bold",
                "size": "md",
                "color": "#37352F",
                "margin": "none"
            },
            {
                "type": "box",
                "layout": "vertical",
                "margin": "md",
                "spacing": "sm",
                "contents": prop_rows
            }
        ]

        if checklist_items:
            body_contents.append({
                "type": "box",
                "layout": "vertical",
                "margin": "md",
                "backgroundColor": "#F7F6F3",
                "borderColor": "#E9E9E8",
                "borderWidth": "1px",
                "cornerRadius": "6px",
                "paddingAll": "10px",
                "spacing": "xs",
                "contents": checklist_items
            })

        bubble = {
            "type": "bubble",
            "size": "mega",
            "body": {
                "type": "box",
                "layout": "vertical",
                "paddingAll": "16px",
                "backgroundColor": "#FFFFFF",
                "contents": body_contents
            },
            "footer": {
                "type": "box",
                "layout": "horizontal",
                "paddingStart": "16px",
                "paddingEnd": "16px",
                "paddingTop": "8px",
                "paddingBottom": "8px",
                "backgroundColor": "#FAFAFA",
                "borderColor": "#E9E9E8",
                "borderWidth": "1px",
                "contents": [
                    {
                        "type": "text",
                        "text": f"ID #LOG-{log_id}" if log_id else "PPE SYSTEM MONITOR",
                        "size": "xxs",
                        "color": "#9B9A97",
                        "align": "end"
                    }
                ]
            }
        }

        # ถ้ามีรูปภาพ ให้ใส่ Hero Section ด้านบนสุด
        if image_url:
            bubble["hero"] = {
                "type": "image",
                "url": image_url,
                "size": "full",
                "aspectRatio": "4:3",
                "aspectMode": "fit",
                "backgroundColor": "#1E293B"
            }

        return bubble

    def send_push_message(self, messages):
        """
        ส่งคำสั่ง Push Message ผ่าน LINE Messaging API
        """
        cfg = self._get_config()
        token = cfg.get('channel_token')
        dest_id = cfg.get('destination_id')

        if not token or not dest_id:
            print("[LineNotifier] Aborted: Token or Destination ID is missing")
            return False, "Token or Destination ID missing"

        payload = {
            "to": dest_id,
            "messages": messages if isinstance(messages, list) else [messages]
        }

        req = urllib.request.Request(
            LINE_API_PUSH_URL,
            data=json.dumps(payload).encode('utf-8'),
            headers={
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/json'
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                if response.status == 200:
                    print(f"[LineNotifier] Successfully sent push to {dest_id}")
                    return True, "Success"
        except urllib.error.HTTPError as err:
            err_body = err.read().decode('utf-8', errors='ignore')
            print(f"[LineNotifier] HTTP Error {err.code}: {err_body}")
            return False, f"HTTP {err.code}: {err_body}"
        except Exception as e:
            print(f"[LineNotifier] Error: {e}")
            return False, str(e)

        return False, "Unknown response"

    def send_reply_message(self, reply_token, messages):
        """
        ส่งคำสั่ง Reply Message ตอบกลับผู้ใช้ (ฟรี! ไม่นับรวมในโควตา 300 ข้อความ)
        """
        cfg = self._get_config()
        token = cfg.get('channel_token')
        if not token or not reply_token:
            return False, "Token or Reply Token missing"

        payload = {
            "replyToken": reply_token,
            "messages": messages if isinstance(messages, list) else [messages]
        }

        req = urllib.request.Request(
            LINE_API_REPLY_URL,
            data=json.dumps(payload).encode('utf-8'),
            headers={
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/json'
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=8) as response:
                if response.status == 200:
                    return True, "Success"
        except Exception as e:
            print(f"[LineNotifier] Reply error: {e}")
            return False, str(e)
        return False, "Unknown"

    def get_quota_info(self):
        """
        ดึงข้อมูลโควตาคงเหลือจาก LINE Platform
        """
        cfg = self._get_config()
        token = cfg.get('channel_token')
        if not token:
            return None
        try:
            # 1. Total limit
            req1 = urllib.request.Request('https://api.line.me/v2/bot/message/quota', headers={'Authorization': f'Bearer {token}'})
            with urllib.request.urlopen(req1, timeout=5) as r1:
                data1 = json.loads(r1.read().decode('utf-8'))
            
            # 2. Used consumption
            req2 = urllib.request.Request('https://api.line.me/v2/bot/message/quota/consumption', headers={'Authorization': f'Bearer {token}'})
            with urllib.request.urlopen(req2, timeout=5) as r2:
                data2 = json.loads(r2.read().decode('utf-8'))
            
            total = data1.get('value', 300)
            used = data2.get('totalUsage', 0)
            remaining = max(0, total - used)
            return {'total': total, 'used': used, 'remaining': remaining}
        except Exception as e:
            print(f"[LineNotifier] Fetch quota error: {e}")
            return None

    def notify_check_result(self, log_id, worker_id, worker_name, is_pass, missing_list=None, jpg_bytes=None):
        """
        เรียกใช้งานเมื่อมีผลตรวจรอบนั้นๆ (Async Thread)
        """
        cfg = self._get_config()
        if not cfg.get('enabled'):
            return

        if is_pass and not cfg.get('notify_on_pass'):
            return
        if not is_pass and not cfg.get('notify_on_fail'):
            return

        def _worker():
            try:
                now_str = time.strftime('%Y-%m-%d %H:%M:%S')
                title = "PPE Detection System"
                status_text = "อนุญาตให้เข้าพื้นที่" if is_pass else "ไม่อนุญาตให้เข้าพื้นที่"

                # กำหนด Checklist อุปกรณ์ (แสดงเฉพาะอุปกรณ์ที่ติ๊กเลือกไว้ใน Admin เท่านั้น)
                items = []
                missing_set = set([m.lower().strip() for m in (missing_list or [])])
                req = cfg.get('required_ppe', {})
                
                # ตรวจว่าอุปกรณ์ตัวไหนถูกบังคับตรวจ (ถ้าไม่ติ๊กเลือก จะไม่แสดงใน Checklist)
                if req.get('helmet', True):
                    helmet_state = "ไม่พบอุปกรณ์" if any('helmet' in m or 'hardhat' in m for m in missing_set) else "สวมใส่เรียบร้อย"
                    items.append(("หมวกนิรภัย (Hardhat)", helmet_state))

                if req.get('vest', True):
                    vest_state = "ไม่พบอุปกรณ์" if any('vest' in m for m in missing_set) else "สวมใส่เรียบร้อย"
                    items.append(("เสื้อสะท้อนแสง (Safety Vest)", vest_state))

                if req.get('mask', False):
                    mask_state = "ไม่พบอุปกรณ์" if any('mask' in m for m in missing_set) else "สวมใส่เรียบร้อย"
                    items.append(("หน้ากากอนามัย (Mask)", mask_state))

                # จัดการ URL รูปภาพ
                image_url = None
                if jpg_bytes:
                    # อัปโหลดภาพ Snapshot ขึ้น Public CDN อัตโนมัติ (เสถียรและเร็วมาก)
                    image_url = self.upload_image_to_public_cdn(jpg_bytes)
                
                # 2. ถ้ามี Public Base URL จาก Cloudflare/Ngrok
                if not image_url and cfg.get('public_base_url') and log_id:
                    base = cfg.get('public_base_url').rstrip('/')
                    image_url = f"{base}/api/check-image/{log_id}"

                bubble = self.build_notion_flex_bubble(
                    title=title,
                    worker_id=worker_id,
                    worker_name=worker_name,
                    timestamp=now_str,
                    status_text=status_text,
                    is_pass=is_pass,
                    items=items,
                    image_url=image_url,
                    log_id=log_id
                )

                flex_msg = {
                    "type": "flex",
                    "altText": f"{title} - {worker_id or 'Guest'}",
                    "contents": bubble
                }

                self.send_push_message([flex_msg])
            except Exception as ex:
                print(f"[LineNotifier] Background notification thread error: {ex}")

        # รันใน Thread แยกเพื่อไม่ให้บล็อกการทำงานของกล้องและ Kiosk
        threading.Thread(target=_worker, daemon=True).start()

    def send_test_message(self):
        """
        ทดสอบยิงข้อความจำลองเข้า LINE พร้อมรูปภาพ Snapshot จริงที่มีกรอบ Bounding Box
        """
        cfg = self._get_config()
        if not cfg.get('channel_token') or not cfg.get('destination_id'):
            return False, "กรุณากรอก Channel Access Token และ Destination ID ก่อนทดสอบ"

        now_str = time.strftime('%Y-%m-%d %H:%M:%S')
        items = []
        req = cfg.get('required_ppe', {})
        if req.get('helmet', True):
            items.append(("หมวกนิรภัย (Hardhat)", "สวมใส่เรียบร้อย"))
        if req.get('vest', True):
            items.append(("เสื้อสะท้อนแสง (Safety Vest)", "สวมใส่เรียบร้อย"))
        if req.get('mask', False):
            items.append(("หน้ากากอนามัย (Mask)", "สวมใส่เรียบร้อย"))
        
        # ดึงภาพตรวจจับจริงจากฐานข้อมูลเพื่ออัปโหลดขึ้น ImgBB โดยตรง (LINE โหลดรูปได้ทันที 100%)
        test_img_url = None
        try:
            import sqlite3
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detections.db')
            if os.path.exists(db_path):
                conn = sqlite3.connect(db_path)
                c = conn.cursor()
                c.execute('SELECT jpg FROM check_images ORDER BY log_id DESC LIMIT 1')
                row = c.fetchone()
                if row and row[0]:
                    test_img_url = self.upload_image_to_public_cdn(bytes(row[0]))
                conn.close()
        except Exception as e:
            print(f"[LineNotifier] Failed to load sample from DB: {e}")

        if not test_img_url:
            fallback_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_worker_full_ppe.jpg')
            if os.path.exists(fallback_path):
                try:
                    with open(fallback_path, 'rb') as f:
                        test_img_url = self.upload_image_to_public_cdn(f.read())
                except Exception:
                    pass

        bubble = self.build_notion_flex_bubble(
            title="PPE Detection System",
            worker_id="EMP-001",
            worker_name="นายสมชาย ใจดี",
            timestamp=now_str,
            status_text="อนุญาตให้เข้าพื้นที่",
            is_pass=True,
            items=items,
            image_url=test_img_url,
            log_id=999
        )

        flex_msg = {
            "type": "flex",
            "altText": "แจ้งเตือนผลการตรวจ PPE",
            "contents": bubble
        }

        return self.send_push_message([flex_msg])

    def notify_spoof_alert(self, reason="ตรวจพบการส่องหน้าจอมือถือ/แท็บเล็ต", jpg_bytes=None, worker_name=None):
        """ส่งแจ้งเตือนเฉพาะกรณีตรวจพบการส่องหน้าจอ/รูปถ่ายแบบ Flex Message (ไม่มีช่องหมวก/เสื้อ)"""
        cfg = self._get_config()
        if not cfg.get('enabled'):
            return

        def _worker():
            try:
                now_str = time.strftime('%Y-%m-%d %H:%M:%S')
                img_url = self.upload_image_to_public_cdn(jpg_bytes) if jpg_bytes else None

                bubble = {
                    "type": "bubble",
                    "size": "mega",
                    "body": {
                        "type": "box",
                        "layout": "vertical",
                        "paddingAll": "20px",
                        "spacing": "md",
                        "contents": [
                            {
                                "type": "text",
                                "text": "PPE Detection System",
                                "weight": "bold",
                                "size": "xs",
                                "color": "#888888"
                            },
                            {
                                "type": "text",
                                "text": "ยกเลิกการตรวจ PPE",
                                "weight": "bold",
                                "size": "lg",
                                "color": "#D32F2F",
                                "wrap": True
                            },
                            {
                                "type": "separator",
                                "color": "#EEEEEE"
                            },
                            {
                                "type": "box",
                                "layout": "vertical",
                                "spacing": "sm",
                                "contents": ([
                                    {
                                        "type": "box",
                                        "layout": "baseline",
                                        "contents": [
                                            {"type": "text", "text": "พนักงาน", "color": "#888888", "size": "sm", "flex": 2},
                                            {"type": "text", "text": worker_name, "color": "#222222", "size": "sm", "weight": "bold", "flex": 5, "wrap": True}
                                        ]
                                    }
                                ] if worker_name else []) + [
                                    {
                                        "type": "box",
                                        "layout": "baseline",
                                        "contents": [
                                            {"type": "text", "text": "สาเหตุ", "color": "#888888", "size": "sm", "flex": 2},
                                            {"type": "text", "text": reason, "color": "#D32F2F", "size": "sm", "weight": "bold", "flex": 5, "wrap": True}
                                        ]
                                    },
                                    {
                                        "type": "box",
                                        "layout": "baseline",
                                        "contents": [
                                            {"type": "text", "text": "เวลา", "color": "#888888", "size": "sm", "flex": 2},
                                            {"type": "text", "text": now_str, "color": "#444444", "size": "sm", "flex": 5}
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                }
                if img_url:
                    bubble["hero"] = {
                        "type": "image",
                        "url": img_url,
                        "size": "full",
                        "aspectRatio": "16:9",
                        "aspectMode": "cover"
                    }

                flex_msg = {
                    "type": "flex",
                    "altText": f"แจ้งเตือนความปลอดภัย: {reason}",
                    "contents": bubble
                }
                self.send_push_message([flex_msg])
            except Exception as e:
                print(f"[LineNotifier] notify_spoof_alert error: {e}")

        threading.Thread(target=_worker, daemon=True).start()
