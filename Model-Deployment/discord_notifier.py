import json
import os
import threading
import time
import urllib.request
import urllib.error

class DiscordNotifier:
    """
    DiscordNotifier สำหรับส่งการแจ้งเตือนผลตรวจ PPE ผ่าน Discord Webhook
    พร้อม Rich Embed สไตล์ Minimal Notion และแนบรูปตรวจจับโดยตรง (Direct Multipart File Attachment)
    ทำให้ไม่ต้องพึ่งพาบริการฝากรูปภายนอก และรูปถูกเก็บถาวรบน Discord CDN
    """
    def __init__(self, settings_provider=None):
        self.settings_provider = settings_provider

    def _get_config(self):
        if self.settings_provider:
            s = self.settings_provider()
            dc_cfg = s.get('discord_notify', {})
            required_ppe = s.get('required_ppe', {})
            return {
                'enabled': dc_cfg.get('enabled', False),
                'webhook_url': dc_cfg.get('webhook_url', '').strip(),
                'notify_on_pass': dc_cfg.get('notify_on_pass', True),
                'notify_on_fail': dc_cfg.get('notify_on_fail', True),
                'required_ppe': {
                    'helmet': required_ppe.get('helmet', True),
                    'vest': required_ppe.get('vest', True),
                    'mask': required_ppe.get('mask', False)
                }
            }
        return {
            'enabled': False,
            'webhook_url': '',
            'notify_on_pass': True,
            'notify_on_fail': True,
            'required_ppe': {'helmet': True, 'vest': True, 'mask': False}
        }

    def send_webhook(self, embed_data, jpg_bytes=None):
        """
        ส่ง Discord Webhook แบบ Multipart/form-data เพื่อแนบไฟล์ภาพ Snapshot ได้โดยตรง (100% Native)
        """
        cfg = self._get_config()
        url = cfg.get('webhook_url')
        if not url or not url.startswith('https://discord.com/api/webhooks/'):
            return False, "Invalid or missing Discord Webhook URL"

        try:
            boundary = f"----WebKitFormBoundary{int(time.time()*1000)}"
            body_parts = []

            # 1. Payload JSON Part
            payload = {
                "username": "PPE Detection System",
                "avatar_url": "https://img.icons8.com/fluency/96/safety-hat.png",
                "embeds": [embed_data]
            }
            body_parts.append(f"--{boundary}".encode())
            body_parts.append(b'Content-Disposition: form-data; name="payload_json"')
            body_parts.append(b'Content-Type: application/json')
            body_parts.append(b'')
            body_parts.append(json.dumps(payload, ensure_ascii=False).encode('utf-8'))

            # 2. File Attachment Part (ถ้ามีรูปภาพ)
            if jpg_bytes:
                body_parts.append(f"--{boundary}".encode())
                body_parts.append(b'Content-Disposition: form-data; name="files[0]"; filename="inspection_snapshot.jpg"')
                body_parts.append(b'Content-Type: image/jpeg')
                body_parts.append(b'')
                body_parts.append(jpg_bytes)

            body_parts.append(f"--{boundary}--".encode())
            body_parts.append(b'')

            data = b'\r\n'.join(body_parts)

            req = urllib.request.Request(
                url + "?wait=true",
                data=data,
                headers={
                    'Content-Type': f'multipart/form-data; boundary={boundary}',
                    'User-Agent': 'PPEDetectionSystem/2.0'
                },
                method='POST'
            )

            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status in [200, 204]:
                    print("[DiscordNotifier] Webhook message sent successfully")
                    return True, "ส่งข้อความไปยัง Discord สำเร็จ"
                return False, f"Discord API error status: {resp.status}"

        except urllib.error.HTTPError as he:
            err_msg = f"HTTP {he.code}: {he.read().decode('utf-8', errors='ignore')}"
            print(f"[DiscordNotifier] HTTP Error: {err_msg}")
            return False, err_msg
        except Exception as e:
            print(f"[DiscordNotifier] Send error: {e}")
            return False, str(e)

    def build_embed(self, worker_id, worker_name, is_pass, missing_list, log_id, has_image=False):
        """
        สร้าง Discord Embed สไตล์ Minimal Notion สะอาดตา เป็นระเบียบ (No Emoji)
        """
        now_str = time.strftime('%Y-%m-%d %H:%M:%S')
        color = 0x22C55E if is_pass else 0xEF4444  # เขียว Emerald หรือ แดง Red
        status_text = "อนุญาตให้เข้าพื้นที่" if is_pass else "ไม่อนุญาตให้เข้าพื้นที่"

        cfg = self._get_config()
        req = cfg.get('required_ppe', {})
        missing_set = set([m.lower().strip() for m in (missing_list or [])])

        w_id = worker_id or 'ไม่ระบุ'
        w_name = worker_name or '-'

        # จัดฟอร์แมต 2 ฝั่ง ซ้าย-ขวา แบบในรูป HTML เป๊ะๆ (ใช้ Inline Fields คู่กัน)
        fields = [
            {"name": "รหัสพนักงาน", "value": f"`{w_id}`", "inline": True},
            {"name": "ชื่อ-นามสกุล", "value": f"{w_name}", "inline": True},
            {"name": "\u200b", "value": "\u200b", "inline": True}, # dummy spacer เพื่อดันขึ้นแถวใหม่เป๊ะๆ

            {"name": "วัน-เวลา", "value": f"`{now_str}`", "inline": True},
            {"name": "สถานะ", "value": f"**{status_text}**", "inline": True},
            {"name": "\u200b", "value": "\u200b", "inline": True},
        ]

        # กล่องรายการตรวจสอบอุปกรณ์ PPE: ใช้ช่องว่างพอดีๆ หรือขีดแบ่ง เพื่อไม่ให้ยาวเกินจน Discord ตัดขึ้นบรรทัดใหม่
        chk_items = []
        if req.get('helmet', True):
            has_helmet = not any('helmet' in m or 'hardhat' in m for m in missing_set)
            res_str = "สวมใส่เรียบร้อย" if has_helmet else "ไม่พบอุปกรณ์"
            chk_items.append(f"หมวกนิรภัย (Hardhat) : {res_str}")

        if req.get('vest', True):
            has_vest = not any('vest' in m for m in missing_set)
            res_str = "สวมใส่เรียบร้อย" if has_vest else "ไม่พบอุปกรณ์"
            chk_items.append(f"เสื้อสะท้อนแสง (Vest) : {res_str}")

        if req.get('mask', False):
            has_mask = not any('mask' in m for m in missing_set)
            res_str = "สวมใส่เรียบร้อย" if has_mask else "ไม่พบอุปกรณ์"
            chk_items.append(f"หน้ากากอนามัย (Mask)  : {res_str}")

        if chk_items:
            fields.append({
                "name": "\u200b",
                "value": "```\n" + "\n".join(chk_items) + "\n```",
                "inline": False
            })

        embed = {
            "title": "PPE Detection System",
            "color": color,
            "fields": fields,
            "footer": {
                "text": f"ID #LOG-{log_id}" if log_id else "PPE SYSTEM MONITOR"
            }
        }

        if has_image:
            embed["image"] = {
                "url": "attachment://inspection_snapshot.jpg"
            }

        return embed

    def notify_check_result(self, log_id, worker_id, worker_name, is_pass, missing_list=None, jpg_bytes=None):
        """
        ฟังก์ชันหลักที่ถูกเรียกเมื่อบันทึกผลตรวจ (Background Thread)
        """
        cfg = self._get_config()
        if not cfg.get('enabled') or not cfg.get('webhook_url'):
            return

        if is_pass and not cfg.get('notify_on_pass'):
            return
        if not is_pass and not cfg.get('notify_on_fail'):
            return

        def _worker():
            try:
                has_image = bool(jpg_bytes)
                embed = self.build_embed(
                    worker_id=worker_id,
                    worker_name=worker_name,
                    is_pass=is_pass,
                    missing_list=missing_list,
                    log_id=log_id,
                    has_image=has_image
                )
                self.send_webhook(embed, jpg_bytes=jpg_bytes)
            except Exception as ex:
                print(f"[DiscordNotifier] Background worker error: {ex}")

        threading.Thread(target=_worker, daemon=True).start()

    def send_test_message(self):
        """
        ทดสอบยิงข้อความจำลองเข้า Discord พร้อมภาพตัวอย่าง Snapshot Bounding Box
        """
        cfg = self._get_config()
        if not cfg.get('webhook_url'):
            return False, "กรุณากรอก Discord Webhook URL ก่อนทดสอบ"

        # โหลดภาพตัวอย่าง: ดึงภาพตรวจจริงล่าสุดจากฐานข้อมูล หรือรูปทดสอบในโฟลเดอร์
        sample_jpg = None
        try:
            import sqlite3
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detections.db')
            if os.path.exists(db_path):
                conn = sqlite3.connect(db_path)
                c = conn.cursor()
                c.execute('SELECT jpg FROM check_images ORDER BY log_id DESC LIMIT 1')
                row = c.fetchone()
                if row and row[0]:
                    sample_jpg = bytes(row[0])
                conn.close()
        except Exception:
            pass

        if not sample_jpg:
            fallback_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_worker_full_ppe.jpg')
            if os.path.exists(fallback_img):
                try:
                    with open(fallback_img, 'rb') as f:
                        sample_jpg = f.read()
                except Exception:
                    pass

        has_image = bool(sample_jpg)

        embed = self.build_embed(
            worker_id="EMP-001",
            worker_name="นายสมชาย ใจดี",
            is_pass=True,
            missing_list=[],
            log_id=999,
            has_image=has_image
        )
        return self.send_webhook(embed, jpg_bytes=sample_jpg)
