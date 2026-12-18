import sys
import os
import gc
import cv2
import numpy as np
import serial
import glob
import time
import threading
import queue
import pickle
import subprocess
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, render_template_string, jsonify, send_from_directory
from picamera2 import Picamera2
import ctypes

# ==========================================
# 🛠️ ตั้งค่า Path สำหรับ InsightFace, ONNXRuntime & HailoRT
# ==========================================
ISF_PATHS = [
    '/home/arm/ISF/insightface-src/python-package',
    '/home/arm/ISF/venv/lib/python3.13/site-packages'
]
for p in ISF_PATHS:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

for _lib in ["/home/arm/.local/lib/libhailort.so.4.23.0", "/usr/lib/libhailort.so.4.23.0"]:
    if os.path.exists(_lib):
        ctypes.CDLL(_lib)
        break

from hailo_platform import (
    VDevice, HEF, InferVStreams, ConfigureParams,
    HailoStreamInterface, InputVStreamParams, OutputVStreamParams, FormatType
)

try:
    from insightface.app import FaceAnalysis
    HAVE_INSIGHTFACE = True
except ImportError:
    HAVE_INSIGHTFACE = False
    print("⚠️ ไม่พบโมดูล InsightFace - ระบบจะรันเฉพาะ Body Tracking")

try:
    import onnxruntime as ort
    HAVE_ONNXRUNTIME = True
except ImportError:
    HAVE_ONNXRUNTIME = False
    print("⚠️ ไม่พบโมดูล ONNXRuntime - ระบบจะใช้เฉพาะ Hailo-8L Native Weapon Detection")

WEAPON_ONNX_PATH = Path("/home/arm/hailo-project/models/weapon_yolov8n.onnx")
STANDARD_YOLO_ONNX_PATH = Path("/home/arm/hailo-project/models/yolov8n_standard.onnx")
INCIDENTS_DIR = Path("/home/arm/hailo-project/incidents")
INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 🚨 ระบบบันทึกเหตุการณ์และแจ้งเตือนอัตโนมัติไร้คนควบคุม (Automated Incident Report & Ring-Buffer Evidence Manager)
# ==========================================
class IncidentReportManager:
    """
    ทำหน้าที่สร้างแฟ้มรายงานเหตุการณ์อัตโนมัติสำหรับเจ้าหน้าที่ที่รอรับผลอย่างเดียว:
    - บันทึกภาพหลักฐาน (Composite Snapshot: ภาพมุมกว้าง + ภาพซูมผู้บุกรุก/อาวุธ) ลงโฟลเดอร์ incidents/
    - จัดลำดับความรุนแรง: CRITICAL (ตรวจพบอาวุธ/ของมีคม) > HIGH (บุคคลปกปิดใบหน้า) > MEDIUM (บุคคลภายนอกไม่ได้ลงทะเบียน)
    - มีระบบ Ring-Buffer Garbage Collection จำกัดไฟล์ภาพในดิสก์ไม่เกิน 50 ไฟล์ และใน RAM ไม่เกิน 20 รายการ (ไม่มีขยะสะสม 100%)
    """
    MAX_RAM_REPORTS = 20
    MAX_DISK_FILES = 50
    REPORT_COOLDOWN = 25.0

    def __init__(self, incidents_dir=INCIDENTS_DIR):
        self.incidents_dir = Path(incidents_dir)
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.reports = OrderedDict()
        self.reported_keys = {}  # {(uid_or_tid, severity, threat_type): last_ts}
        self.next_incident_id = 1
        self.telemetry = {
            'gimbal_state': 'SENTINEL_HOLD',
            'gimbal_detail': 'เฝ้าระวังจุดยุทธศาสตร์ (พร้อมตรวจจับอัตโนมัติ)',
            'visible_people': 0,
            'armed_count': 0,
            'watchlist_count': 0,
            'gc_purged': 0,
            'pan_steps': 0,
            'tilt_steps': 0
        }
        self._cleanup_old_disk_files()

    def update_telemetry(self, **kwargs):
        with self.lock:
            self.telemetry.update(kwargs)

    def _cleanup_old_disk_files(self):
        try:
            files = sorted(self.incidents_dir.glob("incident_*.jpg"), key=lambda f: f.stat().st_mtime)
            while len(files) > self.MAX_DISK_FILES:
                old_f = files.pop(0)
                try:
                    old_f.unlink()
                except Exception:
                    pass
        except Exception:
            pass

    def record_incident(self, frame, person_box, uid_or_tid, severity, threat_type, subject_label, clothing_desc, weapon_box=None):
        """
        สร้างรายงานแจ้งเตือนพร้อมบันทึกภาพหลักฐาน (มีระบบป้องกันการแจ้งเตือนซ้ำคนเดิมภายในเวลา Cooldown
        แต่ถ้าคนเดิมยกระดับความอันตราย เช่น ชักอาวุธ จะแจ้งเตือนระดับ CRITICAL ทันที!)
        """
        now = time.time()
        dedup_key = (str(uid_or_tid), severity, threat_type)

        with self.lock:
            last_t = self.reported_keys.get(dedup_key, 0.0)
            if (now - last_t) < self.REPORT_COOLDOWN:
                return None
            self.reported_keys[dedup_key] = now
            # ล้างคีย์เก่าใน reported_keys ไม่ให้สะสม
            stale_k = [k for k, t in self.reported_keys.items() if (now - t) > 120.0]
            for k in stale_k:
                del self.reported_keys[k]

            inc_id = self.next_incident_id
            self.next_incident_id += 1

        # สร้างภาพหลักฐาน (Composite Evidence Card: ซ้าย=ภาพเหตุการณ์พร้อมกรอบ, ขวา=ภาพซูมตัวบุคคล/อาวุธ)
        fname = f"incident_{inc_id:04d}_{int(now)}.jpg"
        fpath = self.incidents_dir / fname
        try:
            if frame is not None and frame.size > 0:
                fh, fw = frame.shape[:2]
                scene_vis = frame.copy()
                px1, py1, px2, py2 = [int(v) for v in person_box]
                px1, py1 = max(0, px1), max(0, py1)
                px2, py2 = min(fw, px2), min(fh, py2)

                col = (0, 0, 255) if severity == 'CRITICAL' else ((180, 0, 255) if severity == 'HIGH' else (0, 165, 255))
                cv2.rectangle(scene_vis, (px1, py1), (px2, py2), col, 3)
                if weapon_box is not None:
                    wx1, wy1, wx2, wy2 = [int(v) for v in weapon_box]
                    cv2.rectangle(scene_vis, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)

                scene_small = cv2.resize(scene_vis, (320, 240))
                crop = frame[py1:py2, px1:px2]
                if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                    crop_resized = cv2.resize(crop, (180, 240))
                else:
                    crop_resized = np.zeros((240, 180, 3), dtype=np.uint8)

                evidence_img = np.hstack([scene_small, crop_resized])
                cv2.imwrite(str(fpath), evidence_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                self._cleanup_old_disk_files()
        except Exception as e:
            print(f"⚠️ [Incident Save Warning]: {e}")

        if severity == 'CRITICAL':
            action_msg = f"🚨 ตรวจพบอาวุธ ({threat_type})! กล้องล็อกเป้าเกาะติดอัตโนมัติ โปรดสั่งการระงับเหตุทันที"
        elif severity == 'HIGH':
            action_msg = "⚠️ บุคคลจงใจปกปิดใบหน้า/สวมหมวกคลุม ระบบบันทึกสีเสื้อผ้า 3 ส่วนไว้ติดตามตัวแล้ว"
        else:
            action_msg = "🔍 บุคคลนอกระบบที่ไม่ได้ลงทะเบียน ระบบแคปภาพใบหน้าและชุดแต่งกายแล้ว"

        report_obj = {
            'id': inc_id,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'ts': now,
            'severity': severity,
            'threat_type': threat_type,
            'subject_label': subject_label,
            'clothing_desc': clothing_desc or "ไม่ระบุ",
            'action_msg': action_msg,
            'image_url': f"/incidents/{fname}"
        }

        with self.lock:
            self.reports[inc_id] = report_obj
            self.reports.move_to_end(inc_id)
            while len(self.reports) > self.MAX_RAM_REPORTS:
                self.reports.popitem(last=False)

        print(f"📢 [INCIDENT REPORT #{inc_id}] [{severity}] {subject_label} | {threat_type} | การแต่งกาย: {clothing_desc}")
        return report_obj

    def get_dashboard_payload(self):
        with self.lock:
            return {
                'telemetry': dict(self.telemetry),
                'incidents': list(reversed(list(self.reports.values())))
            }


incident_manager = IncidentReportManager()


# ==========================================
# 🌐 ตั้งค่าระบบ Web Streaming & Autonomous Security Command Center (Flask)
# ==========================================
app = Flask(__name__)
global_frame = None
frame_lock = threading.Lock()

def generate_frames():
    global global_frame, frame_lock
    while True:
        with frame_lock:
            if global_frame is None:
                time.sleep(0.02)
                continue
            ret, buffer = cv2.imencode('.jpg', global_frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    html = """
    <html>
    <head>
    <title>Autonomous AI Threat, Weapon & Multi-Intruder Command Center</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/nosleep/0.12.0/NoSleep.min.js"></script>
    <style>
    body {
        background-color: #0d1117;
        color: #e6edf3;
        font-family: 'Segoe UI', Tahoma, monospace;
        margin: 0;
        padding: 12px;
    }
    .header-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 12px;
    }
    .header-title {
        font-size: 18px;
        font-weight: bold;
        color: #00ff9d;
    }
    .telemetry-badges {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        font-size: 13px;
    }
    .badge {
        padding: 5px 10px;
        border-radius: 6px;
        background: #21262d;
        border: 1px solid #30363d;
    }
    .badge-crit {
        background: #5a0f19;
        border-color: #ff4444;
        color: #ffaaaa;
        font-weight: bold;
    }
    .main-grid {
        display: grid;
        grid-template-columns: 1fr 400px;
        gap: 14px;
    }
    @media (max-width: 960px) {
        .main-grid { grid-template-columns: 1fr; }
    }
    .video-panel {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
    }
    #video-feed {
        width: 100%;
        max-width: 820px;
        border: 3px solid #00ff9d;
        border-radius: 8px;
        cursor: pointer;
    }
    .btn-fullscreen {
        margin-top: 10px;
        padding: 10px 20px;
        font-size: 14px;
        background-color: #00ff9d;
        color: #000;
        border: none;
        border-radius: 6px;
        cursor: pointer;
        font-weight: bold;
    }
    .incident-panel {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
        max-height: 82vh;
        overflow-y: auto;
    }
    .inc-card {
        background: #0d1117;
        border-left: 5px solid #ffaa00;
        border-radius: 6px;
        padding: 10px;
        margin-bottom: 10px;
        font-size: 13px;
    }
    .inc-CRITICAL { border-left-color: #ff2222; background: #260d12; }
    .inc-HIGH { border-left-color: #d946ef; background: #1f1129; }
    .inc-MEDIUM { border-left-color: #f59e0b; }
    .inc-img {
        width: 100%;
        border-radius: 4px;
        margin-top: 6px;
        border: 1px solid #444;
    }
    </style>
    </head>
    <body>
    <div class="header-bar">
        <div class="header-title">🛡️ ระบบกล้อง AI ตรวจจับอาวุธและผู้บุกรุกอัตโนมัติ (Unmanned Command Center)</div>
        <div class="telemetry-badges">
            <span class="badge" id="st-gimbal">โหมดกล้อง: กำลังซิงค์...</span>
            <span class="badge" id="st-people">บุคคลในจอ: 0</span>
            <span class="badge" id="st-weapon">อาวุธที่พบ: 0</span>
            <span class="badge" id="st-watch">บัญชีเฝ้าระวัง: 0/6</span>
        </div>
    </div>

    <div class="main-grid">
        <div class="video-panel">
            <img id="video-feed" src="/video_feed" onclick="enableFeatures()">
            <br>
            <button class="btn-fullscreen" onclick="enableFeatures()">📺 ขยายเต็มจอ & เปิดเสียงแจ้งเตือน/กันจอดับ</button>
            <p id="status-text" style="color:#8b949e; font-size:12px;">ระบบหมุนกล้องและตัดสินใจเองอัตโนมัติ 100% | เจ้าหน้าที่รอรับรายงานทางด้านขวา</p>
        </div>

        <div class="incident-panel">
            <h3 style="margin-top:0; color:#ff7b72;">🚨 แฟ้มรายงานเหตุการณ์และหลักฐานอัตโนมัติ</h3>
            <div id="incident-list">ยังไม่มีเหตุการณ์ผิดปกติ</div>
        </div>
    </div>

    <script>
    var noSleep = new NoSleep();
    var isWakeLockEnabled = false;
    var lastIncidentId = 0;
    var audioCtx = null;

    function playAlertBeep(isCritical) {
        try {
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            var osc = audioCtx.createOscillator();
            var gain = audioCtx.createGain();
            osc.type = isCritical ? 'sawtooth' : 'sine';
            osc.frequency.setValueAtTime(isCritical ? 880 : 587, audioCtx.currentTime);
            gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + (isCritical ? 0.45 : 0.20));
        } catch(e) {}
    }

    function enableFeatures() {
        if (!isWakeLockEnabled) {
            noSleep.enable();
            isWakeLockEnabled = true;
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            document.getElementById('status-text').innerHTML = "☀️ โหมดกันจอดับและเสียงเตือนอัตโนมัติ: <b>ทำงานแล้ว</b>";
        }
        var imgElement = document.getElementById('video-feed');
        var isFullscreen = document.fullscreenElement || document.webkitFullscreenElement;
        if (!isFullscreen) {
            if (imgElement.requestFullscreen) imgElement.requestFullscreen();
            else if (imgElement.webkitRequestFullscreen) imgElement.webkitRequestFullscreen();
        } else {
            if (document.exitFullscreen) document.exitFullscreen();
            else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
        }
    }

    function pollIncidents() {
        fetch('/api/incidents').then(r => r.json()).then(data => {
            var t = data.telemetry || {};
            document.getElementById('st-gimbal').innerText = "โหมดกล้อง: " + (t.gimbal_state || "SENTINEL");
            document.getElementById('st-people').innerText = "บุคคลในจอ: " + (t.visible_people || 0);
            var wBadge = document.getElementById('st-weapon');
            wBadge.innerText = "อาวุธที่พบ: " + (t.armed_count || 0);
            wBadge.className = (t.armed_count > 0) ? "badge badge-crit" : "badge";
            document.getElementById('st-watch').innerText = "เฝ้าระวัง: " + (t.watchlist_count || 0) + "/6 | ลบขยะ: " + (t.gc_purged || 0);

            var inc = data.incidents || [];
            if (inc.length > 0) {
                if (inc[0].id > lastIncidentId) {
                    if (lastIncidentId > 0) playAlertBeep(inc[0].severity === 'CRITICAL');
                    lastIncidentId = inc[0].id;
                }
                var html = "";
                for (var i = 0; i < inc.length; i++) {
                    var item = inc[i];
                    html += '<div class="inc-card inc-' + item.severity + '">';
                    html += '<b>[' + item.timestamp + '] #' + item.id + ' ' + item.threat_type + '</b><br>';
                    html += 'เป้าหมาย: <b>' + item.subject_label + '</b> | แต่งกาย: ' + item.clothing_desc + '<br>';
                    html += '<span style="color:#ffa657;">' + item.action_msg + '</span>';
                    html += '<img class="inc-img" src="' + item.image_url + '" loading="lazy">';
                    html += '</div>';
                }
                document.getElementById('incident-list').innerHTML = html;
            }
        }).catch(e => {});
    }
    setInterval(pollIncidents, 1500);
    pollIncidents();
    </script>
    </body>
    </html>
    """
    return render_template_string(html)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/incidents')
def api_incidents():
    return jsonify(incident_manager.get_dashboard_payload())

@app.route('/incidents/<path:filename>')
def serve_incident_image(filename):
    return send_from_directory(str(INCIDENTS_DIR), filename)

def run_flask():
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# ==========================================
# 🧠 ระบบจัดการ InsightFace และฐานข้อมูลใบหน้า
# ==========================================
FACE_DB_PATH = Path("/home/arm/hailo-project/face_database.pkl")
INSIGHTFACE_MODELS_DIR = "/home/arm/ISF/insightface_models"
SIMILARITY_THRESHOLD = 0.48

class FaceDatabaseManager:
    def __init__(self, db_path=FACE_DB_PATH):
        self.db_path = Path(db_path)
        self.last_mtime = 0
        self.db = {}
        self.lock = threading.Lock()
        self.reload_if_updated()

    def reload_if_updated(self):
        if not self.db_path.exists():
            return
        try:
            curr_mtime = os.path.getmtime(self.db_path)
            if curr_mtime != self.last_mtime:
                with open(self.db_path, "rb") as f:
                    data = pickle.load(f)
                with self.lock:
                    self.db = data
                    self.last_mtime = curr_mtime
                print(f"🔄 [Face DB] โหลดฐานข้อมูลสำเร็จ พบ {len(self.db)} บุคคล: {list(self.db.keys())}")
        except Exception as e:
            print(f"⚠️ [Face DB Error] ไม่สามารถโหลดฐานข้อมูล: {e}")

    def recognize(self, embedding):
        with self.lock:
            if not self.db or embedding is None:
                return "Unknown", 0.0

            target_emb = embedding / np.linalg.norm(embedding)
            best_name = "Unknown"
            best_score = 0.0

            for name, data in self.db.items():
                scores = []
                mean_emb = data.get("mean_embedding")
                if mean_emb is not None:
                    scores.append(float(np.dot(target_emb, mean_emb)))

                sample_embs = data.get("embeddings", [])
                if sample_embs:
                    all_sims = [float(np.dot(target_emb, s_emb)) for s_emb in sample_embs]
                    top_sims = sorted(all_sims, reverse=True)[:3]
                    scores.append(float(np.mean(top_sims)))
                    scores.append(float(top_sims[0]))

                if scores:
                    cand_score = max(scores)
                    if cand_score > best_score:
                        best_score = cand_score
                        if cand_score >= SIMILARITY_THRESHOLD:
                            best_name = name

            return best_name, best_score

# ==========================================
# 🎨 ระบบสกัดเอกลักษณ์การแต่งกาย 3 ส่วน + อ่านสีเสื้อผ้าอัตโนมัติ (3-Part Appearance Re-ID & Clothing Color Name)
# ==========================================
def _calc_zone_hsv_hist(roi):
    if roi is None or roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.astype(np.float32)

def _classify_dominant_color_thai(roi):
    if roi is None or roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return "ไม่ระบุ"
    small = cv2.resize(roi, (12, 12))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_mean = float(np.median(hsv[:, :, 0]))
    s_mean = float(np.median(hsv[:, :, 1]))
    v_mean = float(np.median(hsv[:, :, 2]))

    if v_mean < 62:
        return "ดำ/เข้ม"
    if s_mean < 42:
        return "ขาว/สว่าง" if v_mean > 175 else "เทา"
    if h_mean < 11 or h_mean >= 165:
        return "แดง"
    if h_mean < 24:
        return "ส้ม/น้ำตาล"
    if h_mean < 36:
        return "เหลือง"
    if h_mean < 85:
        return "เขียว"
    if h_mean < 132:
        return "น้ำเงิน/ฟ้า"
    return "ม่วง/ชมพู"

def extract_3part_appearance(frame, box):
    """
    สกัดสีการแต่งกาย 3 ส่วนแยกกัน (Head/Cap, Upper Shirt, Lower Pants) พร้อมชื่อสีเสื้อ-กางเกงภาษาไทย
    ใช้เวลา < 0.18ms และใช้หน่วยความจำเพียง ~3 KB ต่อคน
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 30:
        return None

    # 1. ส่วนศีรษะ/หมวก/ฮู้ด (0% - 24%)
    hx1 = max(0, x1 + int(bw * 0.25))
    hx2 = min(w, x2 - int(bw * 0.25))
    hy1 = max(0, y1)
    hy2 = min(h, y1 + int(bh * 0.24))
    head_roi = frame[hy1:hy2, hx1:hx2]
    head_hist = _calc_zone_hsv_hist(head_roi)

    # 2. ส่วนเสื้อท่อนบน (22% - 58%)
    ux1 = max(0, x1 + int(bw * 0.18))
    ux2 = min(w, x2 - int(bw * 0.18))
    uy1 = max(0, y1 + int(bh * 0.22))
    uy2 = min(h, y1 + int(bh * 0.58))
    upper_roi = frame[uy1:uy2, ux1:ux2]
    upper_hist = _calc_zone_hsv_hist(upper_roi)
    upper_col = _classify_dominant_color_thai(upper_roi)

    # 3. ส่วนเอว/กางเกงท่อนล่าง (58% - 92%) - เฉพาะกรณีที่กรอบไม่ได้ถูกตัดขอบล่าง
    lower_hist = None
    lower_col = "ไม่เห็นท่อนล่าง"
    if y2 < h - 15 and bh >= 120:
        lx1 = max(0, x1 + int(bw * 0.20))
        lx2 = min(w, x2 - int(bw * 0.20))
        ly1 = max(0, y1 + int(bh * 0.58))
        ly2 = min(h, y1 + int(bh * 0.92))
        lower_roi = frame[ly1:ly2, lx1:lx2]
        lower_hist = _calc_zone_hsv_hist(lower_roi)
        lower_col = _classify_dominant_color_thai(lower_roi)

    if upper_hist is None and head_hist is None:
        return None

    clothing_desc = f"เสื้อ{upper_col}" + (f" / กางเกง{lower_col}" if lower_hist is not None else "")
    return {
        'head': head_hist,
        'upper': upper_hist,
        'lower': lower_hist,
        'clothing_desc': clothing_desc
    }

def blend_3part_appearance(old_prof, new_prof, alpha=0.85):
    if old_prof is None:
        return new_prof
    if new_prof is None:
        return old_prof
    blended = {}
    for k in ('head', 'upper', 'lower'):
        oh = old_prof.get(k)
        nh = new_prof.get(k)
        if oh is not None and nh is not None:
            blended[k] = cv2.addWeighted(oh, alpha, nh, 1.0 - alpha, 0)
        else:
            blended[k] = oh if oh is not None else nh
    blended['clothing_desc'] = new_prof.get('clothing_desc') or old_prof.get('clothing_desc', 'ไม่ระบุ')
    return blended

def compare_3part_appearance(profA, profB):
    """
    เปรียบเทียบความเหมือนของการแต่งกาย 3 ส่วน คืนค่า 0.0 - 1.0
    """
    if profA is None or profB is None:
        return 0.0

    total_w = 0.0
    total_s = 0.0
    weights = {'upper': 0.55, 'lower': 0.30, 'head': 0.15}

    for k, w in weights.items():
        hA = profA.get(k)
        hB = profB.get(k)
        if hA is not None and hB is not None:
            sim = max(0.0, float(cv2.compareHist(hA, hB, cv2.HISTCMP_CORREL)))
            total_s += sim * w
            total_w += w

    if total_w <= 0.0:
        return 0.0
    return total_s / total_w

def get_color_hist(frame, box):
    return extract_3part_appearance(frame, box)


# ==========================================
# 🧹 ระบบจัดการ Best-Shot Buffer, บัญชีเฝ้าระวังคนนอกระบบ/คนพกอาวุธ & ระบบลบขยะอัตโนมัติ (Zero-Bloat Memory Manager)
# ==========================================
class IntruderWatchlistManager:
    """
    จัดการหน่วยความจำแบบจำกัดขนาด (Bounded LRU + TTL Garbage Collection):
    1. Best-Shot Slot Buffer: 1 Track ID = 1 ช่องความจำ เก็บเฉพาะภาพที่ชัดที่สุด ลบทิ้งทันทีเมื่อประมวลผลเสร็จ
    2. Intruder Watchlist: จำใบหน้า + การแต่งกาย 3 ส่วน + ประวัติการพกอาวุธ สูงสุดไม่เกิน 6 คน (TTL 45 วินาที)
    3. Auto Garbage Collector: กวาดล้างข้อมูลเก่าที่ไม่ได้ใช้ทุกๆ 5 วินาที ไม่ให้มีขยะสะสมใน RAM เด็ดขาด
    """
    MAX_WATCHLIST = 6
    WATCHLIST_TTL = 45.0
    MAX_BEST_SHOTS = 8
    BEST_SHOT_TTL = 2.5

    def __init__(self):
        self.lock = threading.Lock()
        self.best_shots = OrderedDict()
        self.watchlist = OrderedDict()
        self.next_uid = 1
        self.last_gc_time = time.time()
        self.total_purged_count = 0

    def update_best_shot(self, tid, frame, box, appearance=None):
        px1, py1, px2, py2 = [int(v) for v in box]
        fh, fw = frame.shape[:2]
        pw, ph = px2 - px1, py2 - py1
        if pw < 30 or ph < 40:
            return

        not_clipped_top = 1.25 if py1 > 12 else 0.55
        quality = float(pw * ph) * not_clipped_top
        now = time.time()

        with self.lock:
            existing = self.best_shots.get(tid)
            if existing is not None:
                if quality < existing['quality'] * 0.90 and (now - existing['ts']) < 0.35:
                    return

            aspect = ph / max(1.0, float(pw))
            head_ratio = 0.48 if aspect >= 1.70 else 0.75
            hx1 = max(0, px1)
            hy1 = max(0, py1 - int(ph * 0.05))
            hx2 = min(fw, px2)
            hy2 = min(fh, py1 + int(ph * head_ratio))

            crop = frame[hy1:hy2, hx1:hx2]
            if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
                return

            ch, cw = crop.shape[:2]
            if max(ch, cw) > 260:
                scale = 260.0 / float(max(ch, cw))
                crop_stored = cv2.resize(crop, (max(20, int(cw * scale)), max(20, int(ch * scale))))
            else:
                crop_stored = crop.copy()

            self.best_shots[tid] = {
                'head_crop': crop_stored,
                'crop_meta': (hx1, hy1, hx2, hy2, ch, cw),
                'box': (px1, py1, px2, py2),
                'quality': quality,
                'ts': now,
                'appearance': appearance
            }
            self.best_shots.move_to_end(tid)
            while len(self.best_shots) > self.MAX_BEST_SHOTS:
                self.best_shots.popitem(last=False)

    def pop_best_shot(self, tid):
        with self.lock:
            return self.best_shots.pop(tid, None)

    def register_intruder(self, tid, intr_type, embedding, appearance, thumb_img, armed_weapon=None):
        now = time.time()
        norm_emb = None
        if embedding is not None:
            norm_emb = embedding / max(1e-6, float(np.linalg.norm(embedding)))

        small_thumb = None
        if thumb_img is not None and thumb_img.size > 0:
            small_thumb = cv2.resize(thumb_img, (48, 48))

        with self.lock:
            matched_uid = None
            best_match_score = 0.0

            for uid, item in self.watchlist.items():
                if item['last_tid'] == tid:
                    matched_uid = uid
                    break

            if matched_uid is None:
                for uid, item in self.watchlist.items():
                    # ป้องกันการรวมคน 2 คนที่อยู่ในเฟรมพร้อมกัน (แต่ใส่เสื้อสีคล้ายกัน) เข้าเป็น UID เดียวกัน
                    if item['last_tid'] != tid and (now - item['last_seen']) < 1.5:
                        continue
                    score = 0.0
                    if norm_emb is not None and item['emb'] is not None:
                        face_sim = float(np.dot(norm_emb, item['emb']))
                        if face_sim >= 0.44:
                            score = 0.75 * face_sim + 0.25 * compare_3part_appearance(appearance, item['appearance'])
                    elif appearance is not None and item['appearance'] is not None:
                        app_sim = compare_3part_appearance(appearance, item['appearance'])
                        if app_sim >= 0.76:
                            score = app_sim * 0.85

                    if score > best_match_score and score >= 0.45:
                        best_match_score = score
                        matched_uid = uid

            if matched_uid is not None:
                item = self.watchlist[matched_uid]
                if armed_weapon:
                    item['armed_weapon'] = armed_weapon
                    item['type'] = 'ARMED'
                elif item.get('type') != 'ARMED':
                    if intr_type == 'UNKNOWN' or item['type'] != 'UNKNOWN':
                        item['type'] = intr_type
                if norm_emb is not None:
                    item['emb'] = norm_emb if item['emb'] is None else (0.7 * item['emb'] + 0.3 * norm_emb)
                    item['emb'] /= max(1e-6, float(np.linalg.norm(item['emb'])))
                if appearance is not None:
                    item['appearance'] = blend_3part_appearance(item['appearance'], appearance, alpha=0.80)
                if small_thumb is not None and (intr_type == 'UNKNOWN' or item['thumb'] is None):
                    item['thumb'] = small_thumb
                item['last_seen'] = now
                item['last_tid'] = tid
                self.watchlist.move_to_end(matched_uid)
                return matched_uid
            else:
                uid = self.next_uid
                self.next_uid += 1
                self.watchlist[uid] = {
                    'uid': uid,
                    'type': 'ARMED' if armed_weapon else intr_type,
                    'armed_weapon': armed_weapon,
                    'emb': norm_emb,
                    'appearance': appearance,
                    'thumb': small_thumb,
                    'last_seen': now,
                    'last_tid': tid,
                    'captured_lock': False
                }
                while len(self.watchlist) > self.MAX_WATCHLIST:
                    self.watchlist.popitem(last=False)
                    self.total_purged_count += 1
                return uid

    def match_by_appearance_only(self, tid, appearance, active_visible_tids):
        if appearance is None:
            return None
        with self.lock:
            best_uid = None
            best_sim = 0.0
            for uid, item in self.watchlist.items():
                if item['last_tid'] != tid and item['last_tid'] in active_visible_tids:
                    continue
                sim = compare_3part_appearance(appearance, item.get('appearance'))
                if sim > best_sim and sim >= 0.74:
                    best_sim = sim
                    best_uid = uid

            if best_uid is not None:
                item = self.watchlist[best_uid]
                item['last_tid'] = tid
                item['last_seen'] = time.time()
                return item
            return None

    def mark_captured_by_gimbal(self, uid):
        with self.lock:
            if uid in self.watchlist:
                self.watchlist[uid]['captured_lock'] = True

    def is_captured_by_gimbal(self, uid):
        with self.lock:
            if uid in self.watchlist:
                return self.watchlist[uid].get('captured_lock', False)
            return False

    def remove_if_authorized(self, tid):
        with self.lock:
            to_del = [
                uid for uid, item in self.watchlist.items()
                if item['last_tid'] == tid and not item.get('armed_weapon')
            ]
            for uid in to_del:
                del self.watchlist[uid]
                self.total_purged_count += 1

    def run_garbage_collection(self, active_tids, face_results_dict, face_lock, weapon_results_dict=None, weapon_lock=None):
        now = time.time()
        if now - self.last_gc_time < 5.0:
            return
        self.last_gc_time = now
        purged = 0

        with self.lock:
            stale_shots = [
                t for t, v in self.best_shots.items()
                if t not in active_tids or (now - v['ts']) > self.BEST_SHOT_TTL
            ]
            for t in stale_shots:
                del self.best_shots[t]
                purged += 1

            expired_uids = [
                u for u, v in self.watchlist.items()
                if (now - v['last_seen']) > self.WATCHLIST_TTL and v['last_tid'] not in active_tids
            ]
            for u in expired_uids:
                del self.watchlist[u]
                purged += 1

        with face_lock:
            stale_f = [t for t in list(face_results_dict.keys()) if t not in active_tids]
            for t in stale_f:
                del face_results_dict[t]
                purged += 1

        if weapon_results_dict is not None and weapon_lock is not None:
            with weapon_lock:
                stale_w = [t for t in list(weapon_results_dict.keys()) if t not in active_tids]
                for t in stale_w:
                    del weapon_results_dict[t]
                    purged += 1

        self.total_purged_count += purged
        gc.collect(0)

    def get_hud_snapshot(self):
        with self.lock:
            items = []
            for uid, v in reversed(list(self.watchlist.items())):
                items.append({
                    'uid': v['uid'],
                    'type': v['type'],
                    'armed_weapon': v.get('armed_weapon'),
                    'thumb': v['thumb'].copy() if v['thumb'] is not None else None,
                    'last_seen': v['last_seen'],
                    'last_tid': v['last_tid'],
                    'captured_lock': v.get('captured_lock', False)
                })
            return items[:3], len(self.watchlist), len(self.best_shots), self.total_purged_count


watchlist_manager = IntruderWatchlistManager()

# ==========================================
# 🔫🔪 ระบบตรวจจับอาวุธทุกประเภทและของมีคม (Hybrid Dual-Engine: Hailo-8L Native + 4-Quadrant ONNX Worker)
# ==========================================
weapon_task_queue = queue.Queue(maxsize=1)
track_weapon_results = {}   # {tid: {'weapon_type': str, 'score': float, 'rel_wbox': [rx1,ry1,rx2,ry2], 'wbox': (x1,y1,x2,y2), 'last_seen': float}}
track_weapon_candidates = {}  # {tid: {'hits': int, 'last_ts': float, 'w_type': str}} สำหรับยืนยันผลต่อเนื่องป้องกันการจับเท็จ 1 เฟรม
latest_benign_objects = []    # [(label, score, (bx1, by1, bx2, by2))] จากชิป Hailo-8L เช่น โทรศัพท์มือถือ (Class 67), รีโมท, แก้วน้ำ, เก้าอี้
weapon_results_lock = threading.Lock()
WEAPON_HOLD_TTL = 1.6       # คงสถานะแจ้งเตือนอาวุธไว้ 1.6 วินาทีเมื่อลดมือลง และอัปเดตกรอบอาวุธตามมือแบบ Real-Time ทุกเฟรม

# ใช้เฉพาะคลาสอาวุธตี/ของมีคมจากโมเดล Standard YOLOv8 (เลือกจับเฉพาะ คน Class 0 และ อาวุธ 5 คลาสนี้เท่านั้น)
HAILO_NATIVE_WEAPON_MAP = {
    34: ('BASEBALL_BAT/CLUB', 0.26),
    37: ('BLUNT_CLUB/BAT', 0.26),
    38: ('BLUNT_CLUB/BAT', 0.26),
    43: ('KNIFE/BLADE', 0.26),
    76: ('SCISSORS/SHARP', 0.26),
}

# 🛡️ รายการสิ่งของทั่วไปในชีวิตประจำวันจากโมเดล Standard YOLOv8 (COCO 80 Classes)
# ไม่นำมาแสดงผลบนจอ แต่ใช้เป็นเกราะป้องกันการจับมั่ว (Anti-False-Positive Veto Shield สำหรับวัตถุทุกชนิดที่ไม่ใช่อาวุธ)
HAILO_BENIGN_VETO_MAP = {
    67: ('CELL_PHONE', 0.12),
    65: ('REMOTE', 0.12),
    64: ('MOUSE', 0.15),
    63: ('LAPTOP', 0.20),
    66: ('KEYBOARD', 0.20),
    73: ('BOOK', 0.18),
    39: ('BOTTLE', 0.20),
    40: ('WINE_GLASS', 0.20),
    41: ('CUP', 0.20),
    42: ('FORK', 0.20),
    44: ('SPOON', 0.20),
    45: ('BOWL', 0.22),
    24: ('BACKPACK', 0.22),
    25: ('UMBRELLA', 0.22),
    26: ('HANDBAG', 0.22),
    27: ('TIE_LANYARD', 0.20),
    28: ('SUITCASE', 0.22),
    78: ('HAIR_DRIER', 0.18),
    79: ('TOOTHBRUSH', 0.18),
    56: ('CHAIR_ARMREST', 0.22),
    57: ('COUCH', 0.25),
    60: ('DINING_TABLE', 0.25),
    62: ('TV_MONITOR', 0.25),
}

# รายการคลาสสิ่งของถือในมือและวัตถุทั่วไปทั้งหมด (74 คลาสที่ไม่ใช่คนและไม่ใช่อาวุธ) จากโมเดล Standard YOLOv8 สำหรับตัดการจับมั่วในระดับ Anchor
STANDARD_YOLO_HANDHELD_BENIGN_CIDS = (
    24, 25, 26, 27, 28, 39, 40, 41, 42, 44, 45, 63, 64, 65, 66, 67, 73, 74, 75, 77, 78, 79
)
STANDARD_YOLO_ALL_NON_WEAPON_CIDS = tuple(
    c for c in range(1, 80) if c not in (34, 37, 38, 43, 56, 57, 60, 62, 76)
)
STANDARD_YOLO_WEAPON_MAP = {
    34: 'BASEBALL_BAT/CLUB',
    43: 'KNIFE/BLADE',
    76: 'SCISSORS/SHARP',
}
_GLOBAL_STD_YOLO_SESS = None
_GLOBAL_STD_YOLO_LOCK = threading.Lock()


def _get_standard_yolo_session():
    """โหลดโมเดล Standard YOLOv8n (80-Class MS-COCO) สำหรับช่วยคัดกรองคนและอาวุธ และกันการจับวัตถุอื่นเป็นอาวุธทั้งหมด"""
    global _GLOBAL_STD_YOLO_SESS
    if not HAVE_ONNXRUNTIME or not STANDARD_YOLO_ONNX_PATH.exists():
        return None
    if _GLOBAL_STD_YOLO_SESS is None:
        with _GLOBAL_STD_YOLO_LOCK:
            if _GLOBAL_STD_YOLO_SESS is None:
                try:
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    so.inter_op_num_threads = 1
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    _GLOBAL_STD_YOLO_SESS = ort.InferenceSession(
                        str(STANDARD_YOLO_ONNX_PATH), sess_options=so, providers=['CPUExecutionProvider']
                    )
                except Exception as e:
                    print(f"⚠️ [Standard YOLOv8 Init Warning]: {e}")
                    _GLOBAL_STD_YOLO_SESS = None
    return _GLOBAL_STD_YOLO_SESS


def is_false_positive_phone_badge_or_armrest(frame, wbox, pbox, w_type, w_score, benign_boxes=None):
    """
    🛡️ ระบบคัดกรองป้องกันการจับเท็จ 5 ชั้น (5-Stage Standard YOLOv8 + Anti-Phone / Badge / Armrest Filter):
    1. Standard YOLOv8 & Hailo-8L COCO Veto: หากกรอบอาวุธทับซ้อนกับวัตถุในชีวิตประจำวันทุกชนิด (74 คลาสที่ไม่ใช่อาวุธ)
       เช่น โทรศัพท์มือถือ (Class 67), รีโมท (Class 65), แก้วน้ำ, ขวดน้ำ, หนังสือ, สายคล้องบัตร หรือพนักแขนเก้าอี้ ให้ตัดทิ้งทันที
    2. Ceiling Light / Upper-Half Fixture Filter: ตัดหลอดไฟเพดานมุมบนจอและหลอดไฟฉากหลังเหนือระดับไหล่
    3. Chest ID Badge & Hand-on-Chest Insignia Veto: ตัดบัตรห้อยคอ และตัดกรณีเอามือทาบป้ายชื่อ/เข็มเครื่องหมายบนหน้าอก
    4. Chair Armrest / Backrest Furniture Veto: ตัดพนักแขนและพนักพิงเก้าอี้สีดำที่ไม่มีนิ้วมือคนจับ
    5. Handheld Smartphone Geometry & Palm-Cradle Filter: ตัดโทรศัพท์มือถือที่ถือตะแคง/หงายในฝ่ามือ
    """
    fh, fw = frame.shape[:2]
    wx1, wy1, wx2, wy2 = [int(v) for v in wbox]
    px1, py1, px2, py2 = [int(v) for v in pbox]
    ww = max(1, wx2 - wx1)
    wh = max(1, wy2 - wy1)
    warea = float(ww * wh)
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)
    parea = float(pw * ph)
    wcx = (wx1 + wx2) / 2.0
    wcy = (wy1 + wy2) / 2.0

    roi = frame[max(0, wy1):min(fh, wy2), max(0, wx1):min(fw, wx2)]
    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        return True

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # สัดส่วนสีผิวมนุษย์ (มือ/นิ้วมือที่กำวัตถุ), สีดำ-เทาของพนักเก้าอี้ และสีม่วงสดของปืนจำลอง
    skin_mask = (((h_ch <= 23) | (h_ch >= 168)) & (s_ch >= 28) & (s_ch <= 195) & (v_ch >= 55))
    skin_ratio = float(np.mean(skin_mask))
    dark_neutral_ratio = float(np.mean((v_ch < 82) & (s_ch < 68)))
    vivid_purple_ratio = float(np.mean((s_ch > 90) & (h_ch >= 115) & (h_ch <= 165)))

    # 1. ตรวจสอบการทับซ้อนกับวัตถุปลอดภัยทุกชนิดจาก Standard YOLOv8 / Hailo-8L (74 คลาสที่ไม่ใช่อาวุธ)
    if benign_boxes:
        for b_label, b_score, (bx1, by1, bx2, by2) in benign_boxes:
            ix1, iy1 = max(wx1, bx1), max(wy1, by1)
            ix2, iy2 = min(wx2, bx2), min(wy2, by2)
            inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
            barea = float(max(1, (bx2 - bx1) * (by2 - by1)))
            iou = inter / max(1.0, warea + barea - inter)
            overlap_w = inter / max(1.0, warea)
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            cdist = np.hypot(wcx - bcx, wcy - bcy)

            if b_label in ('CHAIR_ARMREST', 'COUCH', 'DINING_TABLE', 'TV_MONITOR'):
                if overlap_w >= 0.38 and wy2 >= py1 + int(ph * 0.45) and dark_neutral_ratio >= 0.08 and vivid_purple_ratio < 0.05:
                    return True
            else:
                if iou >= 0.12 or overlap_w >= 0.25 or cdist < 52.0:
                    if vivid_purple_ratio < 0.06 and (w_score < 0.65 or b_score >= w_score * 0.45):
                        return True

    # กรองกรอบขนาดใหญ่ที่คลุมลำตัวและพนักเก้าอี้ โดยไม่ตัดปืนที่ชูใกล้หน้ากล้องหรือไม้เบสบอลระยะกลาง
    if (
        (warea > parea * 0.28 and ph >= 300 and vivid_purple_ratio < 0.06)
        or (warea > float(fw * fh) * 0.225 and vivid_purple_ratio < 0.06)
        or (wy1 <= 35 and wh >= int(fh * 0.72) and ww >= int(fw * 0.38))
        or (ph >= 300 and ww >= pw * 0.45 and wh <= 85 and vivid_purple_ratio < 0.06)
    ):
        return True

    # 2. Ceiling Light / Upper-Half Fixture Filter (หลอดไฟเพดานมุมบนจอ หรือบานเกล็ดหลอดไฟสะท้อนแสงสีขาวจ้า)
    ultra_bright_ratio = float(np.mean((v_ch > 200) & (s_ch < 40)))
    if ultra_bright_ratio >= 0.22 and skin_ratio < 0.045 and vivid_purple_ratio < 0.04:
        return True
    if ph >= 360 and w_type == 'PISTOL/GUN' and wy1 <= int(fh * 0.48) and ultra_bright_ratio >= 0.16 and skin_ratio < 0.045 and vivid_purple_ratio < 0.05:
        return True

    # 3. Chest ID Badge & Hand-on-Chest Insignia Filter (บัตรห้อยคอขนาดเล็ก หรือมือทาบป้ายชื่อ/เข็มเครื่องหมายบนหน้าอก)
    ih1, ih2 = int(roi.shape[0] * 0.18), max(int(roi.shape[0] * 0.18) + 1, int(roi.shape[0] * 0.82))
    iw1, iw2 = int(roi.shape[1] * 0.18), max(int(roi.shape[1] * 0.18) + 1, int(roi.shape[1] * 0.82))
    inner_s = s_ch[ih1:ih2, iw1:iw2]
    inner_v = v_ch[ih1:ih2, iw1:iw2]
    bright_card_ratio = float(np.mean((inner_v > 168) & (inner_s < 62)))
    in_chest_zone = (px1 + 0.05 * pw <= wcx <= px2 - 0.05 * pw) and (py1 + 0.12 * ph <= wcy <= py1 + 0.75 * ph) and (ph >= 360)
    if in_chest_zone and vivid_purple_ratio < 0.06:
        if bright_card_ratio >= 0.17 and skin_ratio < 0.14 and ww <= 135 and wh <= 135:
            return True
        if skin_ratio >= 0.44 and w_score < 0.78:
            return True

    # 4. Chair Armrest / Backrest Furniture Filter (พนักแขนและพนักพิงเก้าอี้สีดำที่ไม่มีมือคนจับ เช่น incident_0004)
    at_bottom_edge = (ph >= 340) and ((wy2 >= fh - 16) or (wy2 >= py2 - 14 and wcy >= py1 + 0.58 * ph))
    if at_bottom_edge and skin_ratio < 0.045 and dark_neutral_ratio >= 0.24 and vivid_purple_ratio < 0.05:
        return True
    if ph >= 360 and skin_ratio < 0.035 and dark_neutral_ratio >= 0.36 and vivid_purple_ratio < 0.05 and w_score < 0.88:
        return True

    # 5. Handheld Smartphone Filter (โทรศัพท์มือถือที่ถือประคองในฝ่ามือด้านล่างลำตัวระยะใกล้หน้ากล้อง)
    in_lower_hand_zone = (wcy >= py1 + 0.50 * ph) and (ph >= 415)
    if in_lower_hand_zone and vivid_purple_ratio < 0.08:
        phone_glass_or_rail = float(np.mean(((v_ch < 78) & (s_ch < 85)) | ((v_ch > 155) & (s_ch < 45))))
        if skin_ratio >= 0.14 and phone_glass_or_rail >= 0.14:
            return True

    # 6. Room Component Shelf / Metal Rack Background Filter (ชั้นวางอุปกรณ์สีน้ำเงินและกล่องลิ้นชักชิ้นส่วนในห้อง)
    blue_green_shelf = float(np.mean(
        ((h_ch >= 95) & (h_ch <= 130) & (s_ch >= 55) & (v_ch >= 45))
        | ((h_ch >= 35) & (h_ch <= 85) & (s_ch >= 40) & (v_ch >= 40))
    ))
    if blue_green_shelf >= 0.18 and skin_ratio < 0.035 and vivid_purple_ratio < 0.035:
        return True

    # 7. Burgundy Uniform Collar, Shoulder, Lapel & Undershirt Filter (ชุดยูนิฟอร์ม/ปก/ไหล่/คอเสื้อซับในคนระยะใกล้หน้ากล้อง)
    purple_gun_ratio = float(np.mean((h_ch >= 125) & (h_ch <= 158) & (s_ch >= 80) & (v_ch >= 60)))
    burgundy_ratio = float(np.mean(((h_ch <= 25) | (h_ch >= 150)) & (s_ch >= 20) & (v_ch >= 20) & (v_ch <= 180)))
    white_collar_ratio = float(np.mean((s_ch < 45) & (v_ch > 120)))
    lamp_ratio = float(np.mean((v_ch >= 195) & (s_ch <= 70)))
    wall_ratio = float(np.mean((h_ch >= 65) & (h_ch <= 115) & (s_ch <= 85) & (v_ch >= 95)))

    # A. เสื้อยูนิฟอร์มสีเลือดหมู / ปก / ไหล่คนระยะใกล้หน้ากล้อง (ไม่มีปืนสีม่วงสด)
    if ph >= 280 and purple_gun_ratio < 0.05:
        if burgundy_ratio >= 0.22:
            return True
        if burgundy_ratio >= 0.12 and (lamp_ratio >= 0.03 or wall_ratio >= 0.06 or white_collar_ratio >= 0.06):
            return True
        if (burgundy_ratio + skin_ratio >= 0.38):
            return True

    # 8. ผนังห้องและเสาปูนสีขาว/ฟ้าอมเขียว (Painted Wall / Background Fixture)
    if wall_ratio >= 0.50 and purple_gun_ratio < 0.04 and dark_neutral_ratio < 0.05:
        return True

    # 9. Bare Skin / Chin / Lower Face Filter (คาง ริมฝีปาก แก้ม หรือผิวหนังมนุษย์เปล่าๆ ที่ไม่มีอาวุธเฉพาะคนระยะใกล้)
    if ph >= 280 and skin_ratio >= 0.38 and purple_gun_ratio < 0.05:
        return True

    return False


def associate_and_update_weapons(frame, active_tracks, raw_weapon_detections, source_tag="HAILO", benign_boxes=None):
    """
    ผูกกรอบอาวุธ/ของมีคมเข้ากับตัวบุคคลที่ถืออยู่ (Separate Person + Weapon Detection -> Fused Per-Person Summary)
    ผ่านระบบกรองป้องกันการจับวัตถุอื่นเป็นอาวุธ (Standard YOLOv8 74-Class Veto + Anti-Phone Filter)
    """
    if not raw_weapon_detections or not active_tracks:
        return
    now = time.time()
    fh, fw = frame.shape[:2]
    if benign_boxes is None:
        with weapon_results_lock:
            benign_boxes = list(latest_benign_objects)

    updated_tids_this_frame = set()
    sorted_raw_dets = sorted(raw_weapon_detections, key=lambda x: float(x[1]), reverse=True)
    for w_type, w_score, (wx1, wy1, wx2, wy2), forced_tid in sorted_raw_dets:
        wcx = (wx1 + wx2) / 2.0
        wcy = (wy1 + wy2) / 2.0
        warea = max(1, (wx2 - wx1) * (wy2 - wy1))

        best_tid = forced_tid
        best_dist = float('inf')

        if best_tid is None or best_tid not in active_tracks:
            best_tid = None
            for tid, tr in active_tracks.items():
                if tr['lost'] > 2:
                    continue
                px1, py1, px2, py2 = tr['box']
                pw = max(1, px2 - px1)
                ph = max(1, py2 - py1)
                parea = pw * ph

                # กรองสิ่งของขนาดใหญ่ผิดปกติที่ไม่ใช่อาวุธในมือคน
                max_w_ratio = 0.55 if ph >= 340 else 1.15
                if warea > parea * max_w_ratio or warea < 20:
                    continue

                # ระยะเอื้อมมือซ้าย-ขวา และช่วงความสูงลำตัว (ลดระยะขยายเหลือ 15% สำหรับคนใกล้หน้ากล้องเพื่อไม่ให้ผูกชั้นวางของฉากหลัง)
                reach_margin = int(pw * 0.15) if ph >= 300 else int(pw * 0.35)
                reach_x1 = px1 - reach_margin
                reach_x2 = px2 + reach_margin
                reach_y1 = py1 - int(ph * 0.05)
                reach_y2 = py2 + int(ph * 0.05)

                # สำหรับคนใกล้หน้ากล้อง (ph >= 300): กรอบอาวุธต้องสัมผัสหรือซ้อนทับกรอบลำตัว/แขน (ไม่ลอยอยู่ในช่องว่างอากาศ)
                if ph >= 300 and ((wx2 < px1 - 12) or (wx1 > px2 + 12)):
                    continue

                if reach_x1 <= wcx <= reach_x2 and reach_y1 <= wcy <= reach_y2:
                    pcx = (px1 + px2) / 2.0
                    pcy = (py1 + py2) / 2.0
                    dist = abs(wcx - pcx) + 0.5 * abs(wcy - pcy)
                    if dist < best_dist:
                        best_dist = dist
                        best_tid = tid

        if best_tid is not None and best_tid in active_tracks:
            if best_tid in updated_tids_this_frame:
                continue
            tr = active_tracks[best_tid]
            px1, py1, px2, py2 = tr['box']
            pw = max(1.0, float(px2 - px1))
            ph = max(1.0, float(py2 - py1))
            parea = pw * ph
            max_w_ratio = 0.55 if ph >= 340 else 1.15
            if warea > parea * max_w_ratio:
                continue

            # สำหรับคนใกล้หน้ากล้อง: ป้องกันวัตถุฉากหลังที่ลอยห่างจากลำตัว
            if ph >= 300 and ((wx2 < px1 - 12) or (wx1 > px2 + 12)):
                continue

            # 🛡️ กรองโทรศัพท์มือถือ, บัตรห้อยคอ, มือทาบป้ายชื่ออก และพนักแขนเก้าอี้ไม่ให้แจ้งเตือนผิดพลาด
            if is_false_positive_phone_badge_or_armrest(
                frame, (wx1, wy1, wx2, wy2), (px1, py1, px2, py2), w_type, w_score, benign_boxes
            ):
                continue

            # ⏱️ ระบบยืนยันผลต่อเนื่อง (Temporal Persistence):
            with weapon_results_lock:
                cand = track_weapon_candidates.get(best_tid)
                if cand is not None and (now - cand['last_ts']) <= 1.50:
                    cand['hits'] += 1
                    cand['last_ts'] = now
                    cand['w_type'] = w_type
                else:
                    cand = {'hits': 1, 'last_ts': now, 'w_type': w_type}
                    track_weapon_candidates[best_tid] = cand
                confirmed = (source_tag == "HAILO_NPU") or (cand['hits'] >= 2 and w_score >= 0.42) or (w_score >= 0.75) or (ph < 340 and w_score >= 0.48)

            if not confirmed:
                continue

            updated_tids_this_frame.add(best_tid)
            rel_wbox = [
                float((wx1 - px1) / pw),
                float((wy1 - py1) / ph),
                float((wx2 - px1) / pw),
                float((wy2 - py1) / ph)
            ]

            with weapon_results_lock:
                track_weapon_results[best_tid] = {
                    'weapon_type': w_type,
                    'score': float(w_score),
                    'rel_wbox': rel_wbox,
                    'wbox': (int(wx1), int(wy1), int(wx2), int(wy2)),
                    'source': source_tag,
                    'last_seen': now
                }

            # ตรวจสอบสถานะบุคคล (ในระบบ vs นอกระบบ) เพื่อสรุปผลรวม (Fused Person + Weapon Report)
            with face_results_lock:
                f_info = track_face_results.get(best_tid)
            f_status = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
            f_name = f_info.get('name', '') if f_info else ''

            app_prof = tr.get('hist')
            clothing_desc = app_prof.get('clothing_desc', 'ไม่ระบุ') if isinstance(app_prof, dict) else 'ไม่ระบุ'
            hx1, hy1 = max(0, int(px1)), max(0, int(py1))
            hx2, hy2 = min(fw, int(px2)), min(fh, int(py1 + ph * 0.5))
            thumb_crop = frame[hy1:hy2, hx1:hx2]

            uid = watchlist_manager.register_intruder(
                best_tid, 'ARMED', None, app_prof, thumb_crop, armed_weapon=w_type
            )
            if f_status == 'PASS' and f_name:
                subj_label = f"{f_name} | ARMED ({w_type})"
            else:
                subj_label = f"ผู้บุกรุกติดอาวุธ (ARMED INTRUDER #{uid} ID:{best_tid})"

            incident_manager.record_incident(
                frame=frame,
                person_box=tr['box'],
                uid_or_tid=f"UID_{uid}",
                severity='CRITICAL',
                threat_type=f"WEAPON: {w_type}",
                subject_label=subj_label,
                clothing_desc=clothing_desc,
                weapon_box=(wx1, wy1, wx2, wy2)
            )


def _is_vetoed_by_standard_yolov8_anchors(std_out, cx, cy, bw, bh, w_score):
    """
    ใช้โมเดล Standard YOLOv8 (80-Class MS-COCO) ตรวจสอบที่ตำแหน่ง Anchor เดียวกันบนกริด 640x640:
    1. หากโมเดล Standard YOLOv8 เห็นเป็นวัตถุอื่นที่ไม่ใช่อาวุธ (74 คลาส เช่น โทรศัพท์มือถือ Class 67, รีโมท Class 65,
       ขวดน้ำ, แก้วน้ำ, หนังสือ, สายคล้องคอ, กระเป๋า ฯลฯ) ด้วยคะแนน >= 0.26 และ >= 52% ของคะแนนอาวุธ -> ตัดทิ้งทันที (กันจับมั่ว!)
    2. หากกรอบอาวุธมีขนาดใหญ่และโมเดล Standard YOLOv8 ยืนยันว่าเป็นกรอบตัวคน (Class 0: person >= 0.55 และสูงกว่าคะแนนอาวุธ 1.02 เท่า)
       -> ตัดทิ้งทันที (กันจับลำตัวคนเป็นอาวุธ!)
    """
    if std_out is None:
        return False
    dists = np.hypot(std_out[:, 0] - cx, std_out[:, 1] - cy)
    near_mask = dists < 36.0
    if not np.any(near_mask):
        return False
    near_preds = std_out[near_mask]

    # 1. ตรวจสอบคลาสวัตถุทั่วไปที่ไม่ใช่อาวุธทั้งหมด (74 คลาส COCO)
    hh_cols = [4 + c for c in STANDARD_YOLO_ALL_NON_WEAPON_CIDS]
    hh_max = float(np.max(near_preds[:, hh_cols]))
    if hh_max >= 0.26 and hh_max >= w_score * 0.52:
        return True

    # 2. ตรวจสอบกรณีตีกรอบลำตัวคน (Person Class 0) เป็นอาวุธ
    person_max = float(np.max(near_preds[:, 4]))
    if (bw * bh) >= 16000.0 and person_max >= 0.55 and person_max >= w_score * 1.02:
        return True

    return False


def _dedup_weapon_detections(dets):
    """เรียงลำดับกรอบอาวุธตามความแม่นยำสูงสุด รวมชิ้นส่วนลำกล้อง+ด้ามปืนที่ติดกันเป็นกรอบเดียวที่สมบูรณ์ และตัดกรอบซ้ำซ้อนออก"""
    if len(dets) <= 1:
        return dets
    sorted_d = sorted(dets, key=lambda x: float(x[1]), reverse=True)
    kept = []
    for d in sorted_d:
        w_type, w_sc, (x1, y1, x2, y2), tid = d
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        suppressed = False
        for idx_k, (kw_type, kw_sc, (kx1, ky1, kx2, ky2), ktid) in enumerate(kept):
            karea = float(max(1, (kx2 - kx1) * (ky2 - ky1)))
            kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
            cdist = np.hypot(cx - kcx, cy - kcy)
            if tid is not None and ktid is not None and tid == ktid:
                suppressed = True
                break
            if inter > 0 or (w_type == kw_type and cdist < 145.0):
                iou = inter / max(1.0, area + karea - inter)
                containment = inter / max(1.0, min(area, karea))
                if w_type == kw_type and w_sc >= 0.80 and kw_sc >= 0.80 and (inter > 0 or cdist < 135.0):
                    ux1, uy1 = min(x1, kx1), min(y1, ky1)
                    ux2, uy2 = max(x2, kx2), max(y2, ky2)
                    uarea = float((ux2 - ux1) * (uy2 - uy1))
                    if uarea <= max(area, karea) * 2.35:
                        kept[idx_k] = (kw_type, max(w_sc, kw_sc), (ux1, uy1, ux2, uy2), ktid)
                        suppressed = True
                        break
                if iou >= 0.18 or containment >= 0.45 or cdist < 145.0:
                    suppressed = True
                    break
        if not suppressed:
            kept.append(d)
    return kept


def _scan_person_multi_angle_roi(sess, std_sess, frame, tid, pbox, conf_thresh=0.72):
    """
    สแกนกรอบบุคคลแยกเฉพาะจุดแบบหลายมุมมอง (Multi-Angle Per-Person ROI Scan: 270° CCW & 90° CW):
    รองรับกรณีพิเศษเมื่อต้องการสแกนมุมตั้งฉากเพิ่มเติมด้วยเกณฑ์ความแม่นยำ >= 85%
    """
    fh, fw = frame.shape[:2]
    px1, py1, px2, py2 = [int(v) for v in pbox]
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    parea = float(pw * ph)

    ox = max(0, px1 - int(pw * 0.25))
    oy = max(0, py1 - int(ph * 0.10))
    ox2 = min(fw, px2 + int(pw * 0.25))
    oy2 = min(fh, py2 + int(ph * 0.05))
    crop = frame[oy:oy2, ox:ox2]
    if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
        return []
    och, ocw = crop.shape[:2]

    detections = []
    for mode, r_thresh in (('crop_270', max(0.85, conf_thresh)), ('crop_90', max(0.85, conf_thresh))):
        if mode == 'crop_270':
            img = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            img = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

        ih, iw = img.shape[:2]
        scale = min(640.0 / float(iw), 640.0 / float(ih))
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        dx, dy = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh))

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T
        boxes_xywh = out[:, :4]
        scores_all = out[:, 4:]
        cids = np.argmax(scores_all, axis=1)
        mscores = np.max(scores_all, axis=1)

        mask = mscores >= r_thresh
        boxes_xywh, cids, mscores = boxes_xywh[mask], cids[mask], mscores[mask]
        if len(boxes_xywh) == 0:
            continue

        std_out = None
        if std_sess is not None:
            try:
                std_out = std_sess.run(None, {std_sess.get_inputs()[0].name: blob})[0][0].T
            except Exception:
                std_out = None

        nms_b = [[int(cx - bw / 2.0), int(cy - bh / 2.0), int(bw), int(bh)] for cx, cy, bw, bh in boxes_xywh]
        idxs = cv2.dnn.NMSBoxes(nms_b, mscores.tolist(), r_thresh, 0.45)
        if len(idxs) == 0:
            continue

        for i in idxs:
            ii = int(i) if not isinstance(i, (list, tuple, np.ndarray)) else int(i[0])
            bx, by, bw, bh = nms_b[ii]
            cx_a, cy_a = bx + bw / 2.0, by + bh / 2.0
            w_sc = float(mscores[ii])

            if _is_vetoed_by_standard_yolov8_anchors(std_out, cx_a, cy_a, bw, bh, w_sc):
                continue

            rx1 = max(0, int((bx - dx) / scale))
            ry1 = max(0, int((by - dy) / scale))
            rx2 = min(iw, int((bx + bw - dx) / scale))
            ry2 = min(ih, int((by + bh - dy) / scale))

            if mode == 'crop_270':
                gx1 = max(0, int(ox + ocw - ry2))
                gy1 = max(0, int(oy + rx1))
                gx2 = min(fw, int(ox + ocw - ry1))
                gy2 = min(fh, int(oy + rx2))
            else:
                gx1 = max(0, int(ox + ry1))
                gy1 = max(0, int(oy + och - rx2))
                gx2 = min(fw, int(ox + ry2))
                gy2 = min(fh, int(oy + och - rx1))

            ww, wh = gx2 - gx1, gy2 - gy1
            if ww < 12 or wh < 12:
                continue
            warea = float(ww * wh)
            if warea > parea * 0.55:
                continue

            w_type = 'PISTOL/GUN' if int(cids[ii]) == 0 else 'KNIFE/SHARP'
            if is_false_positive_phone_badge_or_armrest(
                frame, (gx1, gy1, gx2, gy2), (px1, py1, px2, py2), w_type, w_sc
            ):
                continue

            detections.append((w_type, w_sc, (gx1, gy1, gx2, gy2), tid))

        if detections:
            break

    return _dedup_weapon_detections(detections)


def run_4quadrant_weapon_mosaic(sess, frame, person_items, conf_thresh=0.72, std_sess=None):
    """
    สแกนหาอาวุธแยกตามรายบุคคลด้วยระบบ Dual-YOLOv8 (Custom Weapon YOLOv8n 1,206-Image Model + Official Standard YOLOv8n):
    1. ตรวจจับบุคคลก่อน แล้วสแกนหาอาวุธในบริเวณตัวบุคคลแยกต่างหาก (รองรับทั้งแนวนอน แนวทแยง และแนวตั้งเชิดขึ้นฟ้าในรอบเดียว)
    2. ใช้โมเดล Standard YOLOv8n (80 คลาส COCO) ตัดวัตถุอื่นทุกชนิดที่ไม่ใช่อาวุธออกทั้งหมด (กันจับมั่ว 100%)
    """
    if sess is None or len(person_items) == 0:
        return []
    if std_sess is None:
        std_sess = _get_standard_yolo_session()
    fh, fw = frame.shape[:2]
    eff_conf = float(conf_thresh)

    # จัดเรียงตามขนาดกรอบบุคคลจากใหญ่สุดไปเล็กสุด เพื่อให้คนหน้ากล้องไม่ถูกคนตัวเล็กด้านหลังแย่งโหมด Full-Resolution
    sorted_persons = sorted(
        person_items,
        key=lambda item: max(1, (item[1][2] - item[1][0])) * max(1, (item[1][3] - item[1][1])),
        reverse=True
    )
    first_tid, first_box = sorted_persons[0]
    fx1, fy1, fx2, fy2 = [int(v) for v in first_box]

    # โหมดที่ 1: บุคคลอยู่ใกล้หน้ากล้อง (Close-Up Full-Resolution Multi-Angle Trained Mode)
    if len(person_items) <= 2 and ((fy2 - fy1) >= 210 or (fx2 - fx1) >= 180):
        scale = min(640.0 / float(fw), 640.0 / float(fh))
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        dx, dy = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh))

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T
        boxes_xywh = out[:, :4]
        scores_all = out[:, 4:]
        cids = np.argmax(scores_all, axis=1)
        mscores = np.max(scores_all, axis=1)

        mask = mscores >= eff_conf
        boxes_xywh, cids, mscores = boxes_xywh[mask], cids[mask], mscores[mask]

        std_out = None
        if std_sess is not None and len(boxes_xywh) > 0:
            try:
                std_out = std_sess.run(None, {std_sess.get_inputs()[0].name: blob})[0][0].T
            except Exception:
                std_out = None

        detections = []
        if len(boxes_xywh) > 0:
            nms_b = [[int(cx - bw / 2.0), int(cy - bh / 2.0), int(bw), int(bh)] for cx, cy, bw, bh in boxes_xywh]
            idxs = cv2.dnn.NMSBoxes(nms_b, mscores.tolist(), eff_conf, 0.45)
            if len(idxs) > 0:
                for i in idxs:
                    ii = int(i) if not isinstance(i, (list, tuple, np.ndarray)) else int(i[0])
                    bx, by, bw, bh = nms_b[ii]
                    cx_a, cy_a = bx + bw / 2.0, by + bh / 2.0
                    w_sc = float(mscores[ii])
                    # 🛡️ ตรวจสอบกับโมเดล Standard YOLOv8 เพื่อกันการจับมั่ว (เช่น โทรศัพท์มือถือ, รีโมท, ลำตัวคน)
                    if _is_vetoed_by_standard_yolov8_anchors(std_out, cx_a, cy_a, bw, bh, w_sc):
                        continue
                    gx1 = max(0, int((bx - dx) / scale))
                    gy1 = max(0, int((by - dy) / scale))
                    gx2 = min(fw, int((bx + bw - dx) / scale))
                    gy2 = min(fh, int((by + bh - dy) / scale))
                    if (gx2 - gx1) < 10 or (gy2 - gy1) < 10:
                        continue
                    # สำหรับ Close-Up Mode อาวุธต้องอยู่ในระยะเอื้อมของบุคคลหน้ากล้อง ไม่รับวัตถุฉากหลังที่ลอยห่างออกไป
                    reach_m = int((fx2 - fx1) * 0.20)
                    if (gx2 < fx1 - reach_m) or (gx1 > fx2 + reach_m):
                        continue
                    w_type = 'PISTOL/GUN' if int(cids[ii]) == 0 else 'KNIFE/SHARP'
                    if is_false_positive_phone_badge_or_armrest(
                        frame, (gx1, gy1, gx2, gy2), (fx1, fy1, fx2, fy2), w_type, w_sc
                    ):
                        continue
                    detections.append((w_type, w_sc, (gx1, gy1, gx2, gy2), first_tid))

        return _dedup_weapon_detections(detections)

    # โหมดที่ 2: บุคคลอยู่ระยะกลาง-ไกลหลายคน (2x2 Quadrant Zoom Mosaic Mode)
    mosaic = np.full((640, 640, 3), 114, dtype=np.uint8)
    quad_offsets = [(0, 0), (320, 0), (0, 320), (320, 320)]
    meta = []

    mosaic_persons = sorted(person_items[:4], key=lambda it: it[1][0], reverse=True)
    for idx, (tid, box) in enumerate(mosaic_persons):
        x1, y1, x2, y2 = [int(v) for v in box]
        pw, ph = max(1, x2 - x1), max(1, y2 - y1)
        # ขยายกรอบซ้าย-ขวา 35% เพื่อครอบคลุมมือที่ยื่นถือปืนหรือมีดออกไปนอกลำตัว
        px1 = max(0, x1 - int(pw * 0.35))
        py1 = max(0, y1 - int(ph * 0.05))
        px2 = min(fw, x2 + int(pw * 0.35))
        py2 = min(fh, y2 + int(ph * 0.05))
        crop = frame[py1:py2, px1:px2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            continue
        ch, cw = crop.shape[:2]
        scale = min(312.0 / float(cw), 312.0 / float(ch))
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        qx, qy = quad_offsets[idx]
        dx, dy = qx + (320 - nw) // 2, qy + (320 - nh) // 2
        mosaic[dy:dy + nh, dx:dx + nw] = cv2.resize(crop, (nw, nh))
        meta.append((idx, tid, (x1, y1, x2, y2), px1, py1, dx, dy, scale))

    if not meta:
        return []

    rgb = cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB)
    blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T
    boxes_xywh = out[:, :4]
    scores_all = out[:, 4:]
    cids = np.argmax(scores_all, axis=1)
    mscores = np.max(scores_all, axis=1)

    eff_thresh = float(conf_thresh)
    mask = mscores >= eff_thresh
    boxes_xywh, cids, mscores = boxes_xywh[mask], cids[mask], mscores[mask]
    if len(boxes_xywh) == 0:
        return []

    std_out = None
    if std_sess is not None:
        try:
            std_out = std_sess.run(None, {std_sess.get_inputs()[0].name: blob})[0][0].T
        except Exception:
            std_out = None

    nms_b = [[int(cx - bw / 2.0), int(cy - bh / 2.0), int(bw), int(bh)] for cx, cy, bw, bh in boxes_xywh]
    idxs = cv2.dnn.NMSBoxes(nms_b, mscores.tolist(), eff_thresh, 0.45)
    detections = []
    meta_by_q = {m[0]: m for m in meta}

    if len(idxs) > 0:
        for i in idxs:
            ii = int(i) if not isinstance(i, (list, tuple, np.ndarray)) else int(i[0])
            bx, by, bw, bh = nms_b[ii]
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            w_sc = float(mscores[ii])
            if _is_vetoed_by_standard_yolov8_anchors(std_out, cx, cy, bw, bh, w_sc):
                continue
            q_idx = (1 if cx >= 320 else 0) + (2 if cy >= 320 else 0)
            if q_idx not in meta_by_q:
                continue
            _, tid, pbox, px1, py1, dx, dy, scale = meta_by_q[q_idx]
            gx1 = max(0, int(px1 + (bx - dx) / scale))
            gy1 = max(0, int(py1 + (by - dy) / scale))
            gx2 = min(fw, int(px1 + (bx + bw - dx) / scale))
            gy2 = min(fh, int(py1 + (by + bh - dy) / scale))
            if (gx2 - gx1) < 8 or (gy2 - gy1) < 8:
                continue
            w_type = 'PISTOL/GUN' if int(cids[ii]) == 0 else 'KNIFE/SHARP'
            if is_false_positive_phone_badge_or_armrest(
                frame, (gx1, gy1, gx2, gy2), pbox, w_type, w_sc
            ):
                continue
            detections.append((w_type, w_sc, (gx1, gy1, gx2, gy2), tid))
    return _dedup_weapon_detections(detections)


def weapon_worker_thread():
    if not HAVE_ONNXRUNTIME or not WEAPON_ONNX_PATH.exists():
        print("⚠️ [Weapon Worker] ไม่พบไฟล์โมเดล ONNX อาวุธ - ใช้เฉพาะ Hailo-8L Native Weapon Detection")
        return

    print(f"🚀 [Weapon Worker] กำลังโหลดโมเดลคู่ขนาน Dual-YOLOv8: Custom Weapon ({WEAPON_ONNX_PATH.name}) + Standard YOLOv8 ({STANDARD_YOLO_ONNX_PATH.name})...")
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(WEAPON_ONNX_PATH), sess_options=so, providers=['CPUExecutionProvider'])
        std_sess = _get_standard_yolo_session()
        if std_sess is not None:
            print("✅ [Weapon Worker] โหลดโมเดลคู่ขนานสำเร็จ: YOLOv8-Weapon-IEEE + Standard YOLOv8n (เลือกเฉพาะคนและอาวุธ + กันจับมั่ว 100%)!")
        else:
            print("✅ [Weapon Worker] โมเดล YOLOv8-Weapon-IEEE พร้อมทำงาน!")
    except Exception as e:
        print(f"❌ [Weapon Worker Init Error]: {e}")
        return

    while True:
        try:
            task = weapon_task_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        if task is None:
            break

        frame_in, person_items, active_tracks_snapshot = task
        try:
            dets = run_4quadrant_weapon_mosaic(sess, frame_in, person_items, conf_thresh=0.78, std_sess=std_sess)
            if dets:
                associate_and_update_weapons(frame_in, active_tracks_snapshot, dets, source_tag="ONNX_WEAPON")
        except Exception as e:
            print(f"⚠️ [Weapon Worker Error]: {e}")
        finally:
            weapon_task_queue.task_done()


# ==========================================
# ⚡ Asynchronous Face Recognition Worker Thread (Best-Shot + Masked Intruder Detection)
# ==========================================
face_task_queue = queue.Queue(maxsize=1)
track_face_results = {}
face_results_lock = threading.Lock()

def face_worker_thread(db_manager):
    if not HAVE_INSIGHTFACE:
        return


    print("🚀 [Face Worker] กำลังโหลดโมเดล InsightFace (buffalo_l)...")
    try:
        app_face = FaceAnalysis(name='buffalo_l', root=INSIGHTFACE_MODELS_DIR, providers=['CPUExecutionProvider'])
        app_face.prepare(ctx_id=0, det_size=(224, 224))
        print("✅ [Face Worker] โมเดล InsightFace (Ultra-Fast 60ms + Masked Guard) พร้อมทำงานเบื้องหลัง!")
    except Exception as e:
        print(f"❌ [Face Worker Init Error]: {e}")
        return

    while True:
        try:
            task = face_task_queue.get(timeout=1.0)
        except queue.Empty:
            db_manager.reload_if_updated()
            continue

        if task is None:
            break

        frame_input, candidates = task
        frame_h, frame_w = frame_input.shape[:2]

        try:
            db_manager.reload_if_updated()

            for tid, person_box, appearance_prof in candidates:
                px1, py1, px2, py2 = [int(v) for v in person_box]
                pw = px2 - px1
                ph = py2 - py1

                # ดึงภาพที่ชัดที่สุดจาก Best-Shot Buffer ออกมาใช้ (และคืนพื้นที่ RAM ทันที)
                saved_shot = watchlist_manager.pop_best_shot(tid)

                if pw < 30 or ph < 40:
                    if saved_shot is not None:
                        px1, py1, px2, py2 = saved_shot['box']
                        pw, ph = px2 - px1, py2 - py1
                    else:
                        continue

                aspect_ratio = ph / max(1.0, float(pw))
                head_ratio = 0.45 if aspect_ratio >= 1.75 else 0.72

                head_x1 = max(0, px1)
                head_y1 = max(0, py1 - int(ph * 0.05))
                head_x2 = min(frame_w, px2)
                head_y2 = min(frame_h, py1 + int(ph * head_ratio))

                head_roi = frame_input[head_y1:head_y2, head_x1:head_x2]
                if head_roi.size == 0 or head_roi.shape[0] < 20 or head_roi.shape[1] < 20:
                    continue

                detected_faces = app_face.get(head_roi)

                # Fallback 1: ขยายกรอบลงมาถึง 80% ของลำตัวเผื่อก้มหน้า
                if len(detected_faces) == 0 and head_ratio < 0.75:
                    head_y2_fb = min(frame_h, py1 + int(ph * 0.80))
                    head_roi_fb = frame_input[head_y1:head_y2_fb, head_x1:head_x2]
                    if head_roi_fb.size > 0 and head_roi_fb.shape[0] >= 20:
                        detected_faces = app_face.get(head_roi_fb)
                        if len(detected_faces) > 0:
                            head_y2 = head_y2_fb
                            head_roi = head_roi_fb

                # Fallback 2: หากเฟรมปัจจุบันคนเพิ่งหันหน้าหนีหรือเดินซ้อน ให้ดึงภาพ Best-Shot ที่แคปเก็บไว้ก่อนหน้านี้มาตรวจ!
                used_saved_shot = False
                if len(detected_faces) == 0 and saved_shot is not None and saved_shot.get('head_crop') is not None:
                    scrop = saved_shot['head_crop']
                    if scrop.shape[0] >= 20 and scrop.shape[1] >= 20:
                        detected_faces = app_face.get(scrop)
                        if len(detected_faces) > 0:
                            used_saved_shot = True
                            shx1, shy1, shx2, shy2, orig_ch, orig_cw = saved_shot['crop_meta']
                            head_x1, head_y1, head_x2, head_y2 = shx1, shy1, shx2, shy2
                            head_roi = scrop

                pcx = (px1 + px2) / 2.0

                # 🛡️ คัดกรองใบหน้า: ต้องเป็นใบหน้าของคนนี้จริงๆ
                valid_faces = []
                for f in detected_faces:
                    l_fx1, l_fy1, l_fx2, l_fy2 = [int(v) for v in f.bbox]
                    if used_saved_shot:
                        shx1, shy1, shx2, shy2, orig_ch, orig_cw = saved_shot['crop_meta']
                        sc_h, sc_w = saved_shot['head_crop'].shape[:2]
                        sx = float(orig_cw) / max(1.0, float(sc_w))
                        sy = float(orig_ch) / max(1.0, float(sc_h))
                        l_fx1, l_fx2 = int(l_fx1 * sx), int(l_fx2 * sx)
                        l_fy1, l_fy2 = int(l_fy1 * sy), int(l_fy2 * sy)

                    g_fx1 = head_x1 + l_fx1
                    g_fy1 = head_y1 + l_fy1
                    g_fx2 = head_x1 + l_fx2
                    g_fy2 = head_y1 + l_fy2
                    fcx = (g_fx1 + g_fx2) / 2.0
                    fcy = (g_fy1 + g_fy2) / 2.0

                    fw = max(1, g_fx2 - g_fx1)
                    fh = max(1, g_fy2 - g_fy1)
                    farea = fw * fh

                    if not used_saved_shot:
                        if not (px1 <= fcx <= px2):
                            continue
                        if abs(fcx - pcx) > pw * 0.49:
                            continue

                        is_closer_to_other = False
                        for o_tid, o_box, _ in candidates:
                            if o_tid != tid:
                                o_pcx = (o_box[0] + o_box[2]) / 2.0
                                if abs(fcx - o_pcx) < abs(fcx - pcx):
                                    is_closer_to_other = True
                                    break
                        if is_closer_to_other:
                            continue

                    valid_faces.append((f, g_fx1, g_fy1, g_fx2, g_fy2, fcx, fcy, farea))

                now_ts = time.time()

                if len(valid_faces) > 0:
                    max_f_area = max(item[7] for item in valid_faces)
                    eligible_faces = [
                        vf for vf in valid_faces
                        if not (max_f_area > 12000 and vf[7] < 0.25 * max_f_area)
                    ] or valid_faces

                    def rank_face(item):
                        area_ratio = item[7] / float(max_f_area)
                        dist_norm = abs(item[5] - pcx) / max(1.0, float(pw))
                        return (area_ratio * 2.0) - dist_norm

                    best_item = max(eligible_faces, key=rank_face)
                    best_face, g_fx1, g_fy1, g_fx2, g_fy2, fcx, fcy, _ = best_item

                    if best_face.embedding is not None:
                        name, score = db_manager.recognize(best_face.embedding)
                        status = "PASS" if name != "Unknown" else "UNKNOWN"

                        with face_results_lock:
                            if status == "PASS":
                                for o_tid, o_info in list(track_face_results.items()):
                                    if o_tid != tid and o_info.get('name') == name:
                                        if score > o_info.get('score', 0.0):
                                            o_info['name'] = 'Unknown'
                                            o_info['status'] = 'UNKNOWN'
                                            o_info['score'] = 0.0
                                        else:
                                            name = 'Unknown'
                                            status = 'UNKNOWN'
                                            score = 0.0
                                        break

                        intr_uid = None
                        clothing_str = appearance_prof.get('clothing_desc', 'ไม่ระบุ') if isinstance(appearance_prof, dict) else 'ไม่ระบุ'
                        if status == "PASS":
                            watchlist_manager.remove_if_authorized(tid)
                        else:
                            # บันทึกใบหน้า + เสื้อผ้า 3 ส่วนลงใน Watchlist
                            fx1_c = max(0, g_fx1 - 10)
                            fy1_c = max(0, g_fy1 - 10)
                            fx2_c = min(frame_w, g_fx2 + 10)
                            fy2_c = min(frame_h, g_fy2 + 10)
                            face_thumb = frame_input[fy1_c:fy2_c, fx1_c:fx2_c]
                            if face_thumb.size == 0:
                                face_thumb = head_roi
                            intr_uid = watchlist_manager.register_intruder(
                                tid, 'UNKNOWN', best_face.embedding, appearance_prof, face_thumb
                            )
                            incident_manager.record_incident(
                                frame=frame_input,
                                person_box=(px1, py1, px2, py2),
                                uid_or_tid=f"UID_{intr_uid}",
                                severity='MEDIUM',
                                threat_type='UNREGISTERED INTRUDER',
                                subject_label=f"UNKNOWN #{intr_uid} (ID:{tid})",
                                clothing_desc=clothing_str
                            )

                        rel_fcx = np.clip((fcx - px1) / max(1.0, float(pw)), 0.1, 0.9)
                        rel_fcy = np.clip((fcy - py1) / max(1.0, float(ph)), 0.05, 0.5)

                        with face_results_lock:
                            track_face_results[tid] = {
                                'status': status,
                                'name': name if status == 'PASS' else f"UNKNOWN #{intr_uid}",
                                'score': score,
                                'intr_uid': intr_uid,
                                'rel_fcx': float(rel_fcx),
                                'rel_fcy': float(rel_fcy),
                                'rel_box': [
                                    float(np.clip((g_fx1 - px1) / max(1.0, float(pw)), 0.0, 1.0)),
                                    float(np.clip((g_fy1 - py1) / max(1.0, float(ph)), 0.0, 1.0)),
                                    float(np.clip((g_fx2 - px1) / max(1.0, float(pw)), 0.0, 1.0)),
                                    float(np.clip((g_fy2 - py1) / max(1.0, float(ph)), 0.0, 1.0))
                                ],
                                'last_check': now_ts,
                                'first_scan_time': now_ts,
                                'no_face_count': 0,
                                'found_face': True
                            }
                else:
                    # 🕵️ กรณีไม่พบใบหน้า (เช่น ปิดหน้าปิดตา, สวมหมวกกันน็อก/ฮู้ด, หรือหันหลัง)
                    head_clearly_in_view = (py1 > 10 and pw >= 45 and ph >= 95)

                    with face_results_lock:
                        prev_info = track_face_results.get(tid)

                    if prev_info and prev_info.get('status') in ('PASS', 'UNKNOWN') and prev_info.get('found_face'):
                        with face_results_lock:
                            prev_info['last_check'] = now_ts
                        continue

                    first_t = prev_info.get('first_scan_time', now_ts) if prev_info else now_ts
                    no_face_cnt = (prev_info.get('no_face_count', 0) if prev_info else 0) + (1 if head_clearly_in_view else 0)
                    clothing_str = appearance_prof.get('clothing_desc', 'ไม่ระบุ') if isinstance(appearance_prof, dict) else 'ไม่ระบุ'

                    # 1. ลองเทียบการแต่งกาย 3 ส่วนกับผู้บุกรุกใน Watchlist ก่อน (เผื่อคนนอกระบบคนเดิมเดินหันหลังกลับเข้าเฟรม)
                    matched_item = watchlist_manager.match_by_appearance_only(tid, appearance_prof, [c[0] for c in candidates])
                    if matched_item is not None:
                        uid = matched_item['uid']
                        m_type = matched_item.get('type', 'UNKNOWN')
                        with face_results_lock:
                            track_face_results[tid] = {
                                'status': 'FACE_COVERED' if m_type == 'FACE_COVERED' else 'UNKNOWN',
                                'name': f"UNKNOWN #{uid} [RE-ID]",
                                'score': 0.0,
                                'intr_uid': uid,
                                'rel_fcx': 0.5,
                                'rel_fcy': 0.16,
                                'rel_box': None,
                                'last_check': now_ts,
                                'first_scan_time': first_t,
                                'no_face_count': no_face_cnt,
                                'found_face': False
                            }
                        continue

                    # 2. 🚨 กฎจับคนปิดหน้าปิดตา / สวมหมวกกันน็อก / จงใจหลบหน้า:
                    if no_face_cnt >= 4 or (no_face_cnt >= 3 and (now_ts - first_t) >= 1.5):
                        intr_uid = watchlist_manager.register_intruder(
                            tid, 'FACE_COVERED', None, appearance_prof, head_roi
                        )
                        incident_manager.record_incident(
                            frame=frame_input,
                            person_box=(px1, py1, px2, py2),
                            uid_or_tid=f"UID_{intr_uid}",
                            severity='HIGH',
                            threat_type='MASKED / FACE COVERED',
                            subject_label=f"MASKED #{intr_uid} (ID:{tid})",
                            clothing_desc=clothing_str
                        )
                        with face_results_lock:
                            track_face_results[tid] = {
                                'status': 'FACE_COVERED',
                                'name': f"MASKED/NO-FACE #{intr_uid}",
                                'score': 0.0,
                                'intr_uid': intr_uid,
                                'rel_fcx': 0.5,
                                'rel_fcy': 0.16,
                                'rel_box': None,
                                'last_check': now_ts,
                                'first_scan_time': first_t,
                                'no_face_count': no_face_cnt,
                                'found_face': False
                            }
                    else:
                        with face_results_lock:
                            track_face_results[tid] = {
                                'status': 'SCANNING',
                                'name': 'Scanning...',
                                'score': 0.0,
                                'intr_uid': None,
                                'rel_fcx': 0.5,
                                'rel_fcy': 0.16,
                                'rel_box': None,
                                'last_check': now_ts,
                                'first_scan_time': first_t,
                                'no_face_count': no_face_cnt,
                                'found_face': False
                            }

        except Exception as e:
            print(f"⚠️ [Face Worker Error]: {e}")
        finally:
            face_task_queue.task_done()


# ==========================================
# 🧠 คลาส ID Tracker พร้อมระบบคำนวณความเร็วและการหดตัวของกรอบ (Velocity & Shrinkage Aware)
# ==========================================
class SortLiteReID:
    """
    Robust Multi-Target Tracker with IoU-First Association, 3-Part Appearance Verification,
    Velocity Vector (vx, vy), and Shrinkage Rate (for occlusion/ducking detection).
    """
    def __init__(self):
        self.next_id = 1
        self.tracks = {}
        self.max_lost = 40  # จดจำเป้าหมาย ~1.3 วินาที

    def update(self, boxes, frame, locked_tid=None):
        updated_tracks = {}
        unmatched_boxes = [list(b) for b in boxes]
        box_hists = [extract_3part_appearance(frame, b) for b in unmatched_boxes]

        active_tids = list(self.tracks.keys())
        matched_tracks = set()
        matched_box_indices = set()

        # 1. Stage 1: Spatial IoU Association (Highest IoU First)
        iou_pairs = []
        for tid in active_tids:
            boxA = self.tracks[tid]['box']
            for bi, boxB in enumerate(unmatched_boxes):
                xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
                xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
                inter = max(0, xB - xA) * max(0, yB - yA)
                if inter > 0:
                    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
                    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
                    iou = inter / float(areaA + areaB - inter)
                    if iou >= 0.25:
                        iou_pairs.append((iou, tid, bi))

        iou_pairs.sort(key=lambda x: x[0], reverse=True)

        for iou, tid, bi in iou_pairs:
            if tid in matched_tracks or bi in matched_box_indices:
                continue
            matched_tracks.add(tid)
            matched_box_indices.add(bi)

            old_tr = self.tracks[tid]
            new_box = unmatched_boxes[bi]
            final_hist = blend_3part_appearance(old_tr['hist'], box_hists[bi], alpha=0.85)
            updated_tracks[tid] = self._build_updated_track(old_tr, new_box, final_hist)

        # 2. Stage 2: 3-Part Appearance + Proximity for remaining tracks and boxes
        remaining_tids = [tid for tid in active_tids if tid not in matched_tracks]
        remaining_boxes = [bi for bi in range(len(unmatched_boxes)) if bi not in matched_box_indices]

        if remaining_tids and remaining_boxes:
            appearance_pairs = []
            for tid in remaining_tids:
                boxA = self.tracks[tid]['box']
                cxA, cyA = (boxA[0] + boxA[2]) / 2.0, (boxA[1] + boxA[3]) / 2.0
                for bi in remaining_boxes:
                    boxB = unmatched_boxes[bi]
                    cxB, cyB = (boxB[0] + boxB[2]) / 2.0, (boxB[1] + boxB[3]) / 2.0
                    dist = np.sqrt((cxA - cxB) ** 2 + (cyA - cyB) ** 2)

                    if dist <= 240.0:
                        dist_score = max(0.0, 1.0 - (dist / 240.0))
                        hist_score = compare_3part_appearance(self.tracks[tid]['hist'], box_hists[bi])
                        score = (dist_score * 0.35) + (hist_score * 0.65)
                        if score >= 0.46:
                            appearance_pairs.append((score, tid, bi))

            appearance_pairs.sort(key=lambda x: x[0], reverse=True)
            for score, tid, bi in appearance_pairs:
                if tid in matched_tracks or bi in matched_box_indices:
                    continue
                matched_tracks.add(tid)
                matched_box_indices.add(bi)

                old_tr = self.tracks[tid]
                new_box = unmatched_boxes[bi]
                final_hist = blend_3part_appearance(old_tr['hist'], box_hists[bi], alpha=0.85)
                updated_tracks[tid] = self._build_updated_track(old_tr, new_box, final_hist)

        # 3. Retain lost tracks (ยืดเวลาจดจำเป้าหมายที่กำลังล็อกอยู่สูงสุด 90 เฟรม ~3.0s ไม่ให้ Track ID กระโดดเมื่อถูกบังชั่วคราว)
        for tid in active_tids:
            if tid not in matched_tracks:
                track = self.tracks[tid]
                track['lost'] += 1
                max_l = 90 if (locked_tid is not None and tid == locked_tid) else self.max_lost
                if track['lost'] <= max_l:
                    updated_tracks[tid] = track

        # 4. Create new tracks (ป้องกันการสร้าง Track ซ้ำซ้อนทับคนที่ตรวจจับได้อยู่แล้ว)
        for bi in range(len(unmatched_boxes)):
            if bi not in matched_box_indices:
                cand_box = unmatched_boxes[bi]
                is_duplicate = False
                area_c = max(1, (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1]))
                for existing_tid, existing_track in updated_tracks.items():
                    if existing_track['lost'] == 0:
                        ex_b = existing_track['box']
                        xA, yA = max(cand_box[0], ex_b[0]), max(cand_box[1], ex_b[1])
                        xB, yB = min(cand_box[2], ex_b[2]), min(cand_box[3], ex_b[3])
                        inter = max(0, xB - xA) * max(0, yB - yA)
                        if inter > 0:
                            area_ex = max(1, (ex_b[2] - ex_b[0]) * (ex_b[3] - ex_b[1]))
                            iou = inter / float(area_c + area_ex - inter)
                            containment = inter / float(min(area_c, area_ex))
                            if iou >= 0.55 or containment >= 0.82:
                                is_duplicate = True
                                break
                if not is_duplicate:
                    updated_tracks[self.next_id] = {
                        'box': cand_box,
                        'hist': box_hists[bi],
                        'lost': 0,
                        'vx': 0.0,
                        'vy': 0.0,
                        'area_ratio': 1.0,
                        'smooth_area': float(area_c)
                    }
                    self.next_id += 1

        self.tracks = updated_tracks

        # 5. ล้างประวัติ Face & Weapon Result ของ Track ที่หลุดไปแล้วทันที
        with face_results_lock:
            stale_tids = [tid for tid in list(track_face_results.keys()) if tid not in self.tracks]
            for s_tid in stale_tids:
                del track_face_results[s_tid]

        with weapon_results_lock:
            stale_wtids = [tid for tid in list(track_weapon_results.keys()) if tid not in self.tracks]
            for s_tid in stale_wtids:
                del track_weapon_results[s_tid]

        return self.tracks

    def _build_updated_track(self, old_tr, new_box, final_hist):
        ox1, oy1, ox2, oy2 = old_tr['box']
        nx1, ny1, nx2, ny2 = new_box
        ocx, ocy = (ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0
        ncx, ncy = (nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0

        vx = 0.6 * old_tr.get('vx', 0.0) + 0.4 * (ncx - ocx)
        vy = 0.6 * old_tr.get('vy', 0.0) + 0.4 * (ncy - ocy)

        new_area = float(max(1, (nx2 - nx1) * (ny2 - ny1)))
        prev_smooth_area = old_tr.get('smooth_area', new_area)
        area_ratio = new_area / max(1.0, prev_smooth_area)
        smooth_area = 0.80 * prev_smooth_area + 0.20 * new_area

        return {
            'box': new_box,
            'hist': final_hist,
            'lost': 0,
            'vx': vx,
            'vy': vy,
            'area_ratio': area_ratio,
            'smooth_area': smooth_area
        }


def compute_disappearance_risk(tid, track, visible_track_items, frame_w, frame_h):
    """
    คำนวณความเร่งด่วนในการสแกนใบหน้า (Disappearance Risk Score):
    1. ความเสี่ยงเดินซ้อนทับกันกลางจอ (Imminent Occlusion Risk)
    2. ความเสี่ยงก้มตัว/หลบมุมเสาหรือโต๊ะ (Box Shrinkage Risk)
    3. ความเสี่ยงกำลังเดินหลุดขอบจอซ้าย/ขวา (Edge Exit Risk)
    ใช้เวลาคำนวณ < 0.03ms
    """
    bx = track['box']
    x1, y1, x2, y2 = bx
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    vx, vy = track.get('vx', 0.0), track.get('vy', 0.0)
    area_ratio = track.get('area_ratio', 1.0)

    risk_score = 0.0

    # 1. ความเสี่ยงเดินซ้อนทับกับคนอื่นในเฟรม (สำคัญที่สุดสำหรับคนกลางจอ!)
    for o_tid, o_tr in visible_track_items:
        if o_tid == tid:
            continue
        obx = o_tr['box']
        ocx, ocy = (obx[0] + obx[2]) / 2.0, (obx[1] + obx[3]) / 2.0
        dist_x = abs(cx - ocx)
        dist_y = abs(cy - ocy)
        if dist_x < 180.0 and dist_y < 200.0:
            closing_vx = (ocx - cx) * (vx - o_tr.get('vx', 0.0))
            risk_score += 55.0 * (1.0 - (dist_x / 180.0))
            if closing_vx > 0:
                risk_score += 25.0

    # 2. ความเสี่ยงหลบมุม/ก้มตัว (ขนาดกรอบหดเล็กลงอย่างรวดเร็ว)
    if area_ratio < 0.88:
        risk_score += min(40.0, (0.88 - area_ratio) * 200.0)

    # 3. ความเสี่ยงเดินออกขอบจอซ้าย/ขวา
    margin_left = x1
    margin_right = frame_w - x2
    min_edge_dist = min(margin_left, margin_right)
    if min_edge_dist < 110:
        risk_score += 45.0 * (1.0 - (min_edge_dist / 110.0))
    if (margin_left < 160 and vx < -3.0) or (margin_right < 160 and vx > 3.0):
        risk_score += 30.0

    return risk_score


# ==========================================
# 🎯 Kalman Filter & ระบบหมุนกล้องอัตโนมัติ 4 สถานะไร้คนควบคุม (4-State Autonomous Gimbal Controller)
# ==========================================
def create_kalman_filter():
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 0.90, 0],
        [0, 0, 0, 0.90]
    ], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    return kf


class AutonomousGimbalController:
    """
    ระบบควบคุมการหมุนกล้องอัตโนมัติ 100% (ไม่ต้องมีคนคุม) แก้ปัญหา Open-Loop Motor ไม่มี Encoder:
    - State 1: SENTINEL_HOLD      -> เฝ้าจุดยุทธศาสตร์นิ่งๆ เมื่อไม่มีคน ภาพคมชัด 100% ไร้ Motion Blur
    - State 2: CROWD_OVERWATCH    -> เมื่อเจอคน >= 3 คน (และยังไม่มีใครชักอาวุธ) จะตรึงมุมกว้างเข้าหาจุดศูนย์ถ่วงกลุ่มคน
                                     เพื่อเก็บใบหน้าและเสื้อผ้าทุกคนลง Buffer ให้ครบก่อน ไม่หมุนตามคนเดียวจนหลุดกลุ่ม
    - State 3: THREAT_PURSUIT     -> หมุนล็อกเป้าตามลำดับความอันตราย:
                                     อันดับ 1: คนถืออาวุธ/ของมีคม (ARMED) -> ล็อกเกาะติดทันที 0.0s!
                                     อันดับ 2: คนปกปิดใบหน้า (FACE_COVERED)
                                     อันดับ 3: คนนอกระบบที่ยังไม่ได้ล็อกเก็บภาพ (UNCAPTURED UNKNOWN)
    - State 4: AUTO_RETURN_HOME   -> นับจำนวนพัลส์ที่สั่งหมุนสะสม (Dead-Reckoning Step Counter) พร้อมจำกัดขอบเขตซอฟต์แวร์
                                     ไม่ให้สายไฟพันกัน และหมุนย้อนกลับจุดเฝ้าระวังกลางอัตโนมัติเมื่อเป้าหมายเดินพ้นจอเกิน 3.5 วินาที
    """
    MAX_PAN_STEPS = 35
    MAX_TILT_STEPS = 20
    RETURN_IDLE_DELAY = 3.5

    def __init__(self):
        self.state = 'SENTINEL_HOLD'
        self.pan_steps = 0     # ลบ = ซ้าย (L), บวก = ขวา (R)
        self.tilt_steps = 0    # บวก = ขึ้น (U), ลบ = ลง (D)
        self.last_person_seen_time = time.time()
        self.crowd_hold_start_time = 0.0
        self.MAX_CROWD_HOLD_TIME = 2.2  # ตรึงมุมกว้างเก็บภาพกลุ่มคนสูงสุด 2.2 วินาที ก่อนไล่เก็บรายบุคคลที่กำลังจะหลุดขอบจอ

    def send_cmd(self, ser, cmd, current_time, last_cmd_time, cooldown=0.15):
        if cmd is None:
            return last_cmd_time, b'S'
        if cmd != b'S' and (current_time - last_cmd_time) < cooldown:
            return last_cmd_time, None

        # 🛡️ Software End-Stop Protection: ป้องกันมอเตอร์หมุนชนขอบสุดหรือสายไฟพันกัน
        actual_cmd = cmd
        if cmd == b'L' and self.pan_steps <= -self.MAX_PAN_STEPS:
            actual_cmd = b'S'
        elif cmd == b'R' and self.pan_steps >= self.MAX_PAN_STEPS:
            actual_cmd = b'S'
        elif cmd == b'U' and self.tilt_steps >= self.MAX_TILT_STEPS:
            actual_cmd = b'S'
        elif cmd == b'D' and self.tilt_steps <= -self.MAX_TILT_STEPS:
            actual_cmd = b'S'

        if actual_cmd == b'L':
            self.pan_steps -= 1
        elif actual_cmd == b'R':
            self.pan_steps += 1
        elif actual_cmd == b'U':
            self.tilt_steps += 1
        elif actual_cmd == b'D':
            self.tilt_steps -= 1

        if ser is not None:
            try:
                ser.write(actual_cmd)
            except Exception:
                pass
        return current_time, actual_cmd

    def evaluate_crowd_overwatch(self, visible_track_items, face_results, active_weapon_tids, screen_cx, screen_cy, frame_w, frame_h, current_time):
        """
        ตัดสินใจว่าควรตรึงมุมกว้างคุมฝูงชน (Crowd Overwatch) หรือไม่:
        - ต้องมีคนในเฟรม >= 3 คน
        - ต้องไม่มีใครถืออาวุธ (ถ้ามีอาวุธ ต้องพุ่งไปล็อกคนถืออาวุธทันที!)
        - มีคนที่ยังสแกนไม่เสร็จหรือยังไม่เคยล็อกเก็บภาพ >= 2 คน และยังไม่เกินเวลาตรึงกลุ่มสูงสุด (2.2s)
        """
        if len(visible_track_items) < 3 or len(active_weapon_tids) > 0:
            self.crowd_hold_start_time = 0.0
            return False, None, None

        unverified_or_uncaptured = 0
        urgent_edge_escape = False
        weighted_x = 0.0
        weighted_y = 0.0
        total_w = 0.0

        for tid, tr in visible_track_items:
            f_info = face_results.get(tid)
            st = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
            intr_uid = f_info.get('intr_uid') if f_info else None
            if st == 'PASS':
                continue

            bx = tr['box']
            bcx = (bx[0] + bx[2]) / 2.0
            bcy = bx[1] + (bx[3] - bx[1]) * 0.22
            margin = min(bx[0], frame_w - bx[2])
            vx = tr.get('vx', 0.0)

            is_uncap = (st == 'SCANNING') or (intr_uid is not None and not watchlist_manager.is_captured_by_gimbal(intr_uid))
            if is_uncap:
                unverified_or_uncaptured += 1
                if margin < 38 and ((bx[0] < 38 and vx < -3.5) or (frame_w - bx[2] < 38 and vx > 3.5)):
                    urgent_edge_escape = True

            w_factor = 2.0 if is_uncap else 1.0
            weighted_x += bcx * w_factor
            weighted_y += bcy * w_factor
            total_w += w_factor

        if unverified_or_uncaptured < 2 or urgent_edge_escape or total_w <= 0.0:
            self.crowd_hold_start_time = 0.0
            return False, None, None

        if self.crowd_hold_start_time == 0.0:
            self.crowd_hold_start_time = current_time
        elif (current_time - self.crowd_hold_start_time) > self.MAX_CROWD_HOLD_TIME:
            return False, None, None

        crowd_cx = int(weighted_x / total_w)
        crowd_cy = int(weighted_y / total_w)
        dx = crowd_cx - screen_cx
        dy = crowd_cy - screen_cy

        # ใช้ Deadzone กว้างพิเศษ (110px) เพื่อไม่ให้กล้องส่ายขณะเก็บภาพกลุ่มคน
        if abs(dx) > 110:
            cmd = b'L' if dx < 0 else b'R'
        elif abs(dy) > 85:
            cmd = b'U' if dy < 0 else b'D'
        else:
            cmd = b'S'

        self.state = 'CROWD_OVERWATCH'
        return True, cmd, (crowd_cx, crowd_cy)

    def compute_return_home_cmd(self, num_visible_people, current_time):
        if num_visible_people > 0:
            self.last_person_seen_time = current_time
            return None

        if (current_time - self.last_person_seen_time) < self.RETURN_IDLE_DELAY:
            self.state = 'SENTINEL_HOLD'
            return b'S'

        if self.pan_steps != 0 or self.tilt_steps != 0:
            self.state = 'AUTO_RETURN_HOME'
            if abs(self.pan_steps) >= abs(self.tilt_steps) and self.pan_steps != 0:
                return b'L' if self.pan_steps > 0 else b'R'
            elif self.tilt_steps != 0:
                return b'D' if self.tilt_steps > 0 else b'U'

        self.state = 'SENTINEL_HOLD'
        return b'S'


# ==========================================
# 🛡️ แผงแสดงผลผู้บุกรุก/อาวุธ และสถานะหน่วยความจำ (Intruder & Weapon Watchlist HUD)
# ==========================================
def draw_watchlist_hud(frame, active_tids, locked_tid=None):
    """
    แสดงรายการผู้บุกรุก/คนพกอาวุธ/คนปิดหน้าที่ตรวจพบ (สูงสุด 3 คนล่าสุด) พร้อมรูปถ่าย 48x48 และสถานะ Auto-GC
    ที่มุมขวาล่าง ใช้เวลาวาดเพียง ~0.25ms
    """
    items, total_watch, buf_count, purged_total = watchlist_manager.get_hud_snapshot()
    h, w = frame.shape[:2]

    panel_w = 248
    row_h = 56
    header_h = 28
    panel_h = header_h + (max(1, len(items)) * row_h) + 8

    x1 = max(0, w - panel_w - 12)
    y1 = max(0, h - panel_h - 12)
    x2 = w - 12
    y2 = h - 12

    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, roi)
    has_armed = any(it.get('type') == 'ARMED' or it.get('armed_weapon') for it in items)
    border_col = (0, 0, 255) if has_armed else ((0, 140, 255) if total_watch > 0 else (0, 180, 90))
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if has_armed else 1)

    hdr_text = f"WATCHLIST ({total_watch}/6) | GC:{purged_total}"
    cv2.putText(frame, hdr_text, (x1 + 8, y1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1)

    if len(items) == 0:
        cv2.putText(frame, "NO THREATS DETECTED", (x1 + 32, y1 + header_h + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 220, 140), 1)
        return

    now = time.time()
    for idx, item in enumerate(items):
        ry = y1 + header_h + idx * row_h + 4
        thumb = item['thumb']
        if thumb is not None and thumb.shape[0] == 48 and thumb.shape[1] == 48:
            frame[ry:ry + 48, x1 + 8:x1 + 56] = thumb
            cv2.rectangle(frame, (x1 + 8, ry), (x1 + 56, ry + 48), (0, 0, 255), 1)

        uid = item['uid']
        itype = item['type']
        w_name = item.get('armed_weapon')
        ltid = item['last_tid']
        age = int(max(0, now - item['last_seen']))

        if w_name or itype == 'ARMED':
            label = f"#{uid} ARMED:{(w_name or 'WEAPON')[:10]}"
            lbl_col = (80, 80, 255)
        elif itype == 'FACE_COVERED':
            label = f"#{uid} MASKED/NO-FACE"
            lbl_col = (255, 140, 255)
        else:
            label = f"#{uid} UNKNOWN"
            lbl_col = (255, 255, 255)

        if ltid == locked_tid:
            st_txt = "LOCKED [PURSUIT]"
            st_col = (0, 165, 255)
        elif ltid in active_tids:
            st_txt = f"IN VIEW (ID:{ltid})"
            st_col = (0, 255, 255)
        else:
            ttl_rem = max(0, int(IntruderWatchlistManager.WATCHLIST_TTL - age))
            st_txt = f"MEM HOLD ({ttl_rem}s)"
            st_col = (180, 180, 180)

        cv2.putText(frame, label, (x1 + 64, ry + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, lbl_col, 1)
        cv2.putText(frame, st_txt, (x1 + 64, ry + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.40, st_col, 1)


def main():
    global global_frame, frame_lock

    # 🚀 เปิด Thread สำหรับ Web Streaming & Command Center
    print("🌐 Starting Autonomous Security Command Center on http://<RPi-IP>:5000")
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()

    # 🧠 เปิด Asynchronous Face Recognition Worker Thread
    face_db_manager = FaceDatabaseManager()
    if HAVE_INSIGHTFACE:
        face_worker = threading.Thread(target=face_worker_thread, args=(face_db_manager,))
        face_worker.daemon = True
        face_worker.start()

    # 🔫🔪 เปิด Asynchronous Weapon Detection Worker Thread (4-Quadrant Mosaic ONNX)
    if HAVE_ONNXRUNTIME and WEAPON_ONNX_PATH.exists():
        weapon_worker = threading.Thread(target=weapon_worker_thread)
        weapon_worker.daemon = True
        weapon_worker.start()

    watchlist_hud_visible = True
    face_seek_start_time = 0.0
    last_seek_target_id = None
    last_weapon_dispatch_time = 0.0
    WEAPON_DISPATCH_INTERVAL = 0.15

    gimbal_ctrl = AutonomousGimbalController()

    # 🎯 ตัวแปรสถานะระบบล็อกและการสลับเป้าหมายอัจฉริยะ (Snap-Switch & Threat Hierarchy)
    manual_lock = False
    locked_target_id = None
    locked_color_profile = None
    lock_acquired_time = 0.0
    MIN_LOCK_DWELL = 1.4  # ล็อกแต่ละคนขั้นต่ำ 1.4 วินาที (ยกเว้นตรวจพบอาวุธ จะสลับล็อกทันที 0.0s!)

    # ⏱️ ตัวแปรสำหรับ Auto-Unlock
    locked_last_seen = 0.0
    TIMEOUT_SECONDS = 4.0

    # 🎯 ตัวแปรระบบเล็งเป้า (Target Selection Mode)
    selection_mode = False
    cursor_x, cursor_y = 320, 240
    CURSOR_SPEED = 25

    # 🔍 ตัวแปรระบบซูมและการเลื่อนจอแบบดิจิทัล (Digital Zoom & Pan)
    zoom_factor = 1.0
    ZOOM_STEP = 0.2
    MAX_ZOOM = 5.0
    zoom_cx, zoom_cy = None, None
    PAN_SPEED = 20

    def find_stm32_port():
        acm_ports = glob.glob('/dev/ttyACM*')
        if acm_ports:
            return acm_ports[0]
        usb_ports = glob.glob('/dev/ttyUSB*')
        if usb_ports:
            return usb_ports[0]
        uart_ports = glob.glob('/dev/ttyAMA0')
        if uart_ports:
            return uart_ports[0]
        return None

    stm32_port = find_stm32_port() or '/dev/ttyACM0'
    baud_rate = 115200
    ser = None

    print(f"🔌 กำลังเชื่อมต่อบอร์ดขับมอเตอร์ STM32 (เป้าหมาย: {stm32_port})...")
    try:
        ser = serial.Serial(stm32_port, baud_rate, timeout=0.1)
        time.sleep(1.5)
        ser.write(b'H')
        print("✅ [STM32] เชื่อมต่อบอร์ดขับมอเตอร์สำเร็จ!")
    except Exception as e:
        print(f"⚠️ พอร์ต STM32 ยังไม่พร้อม ({e}) - บันทึกคำสั่งแต่ยังไม่ส่งจริง")

    kf = create_kalman_filter()
    id_tracker = SortLiteReID()
    kalman_initialized = False
    frames_lost = 0
    MAX_LOST_FRAMES = 15

    window_name = "Autonomous AI Weapon & Multi-Intruder Command Center"
    model_path = "/usr/share/hailo-models/yolov8s_h8l.hef"
    hef = HEF(model_path)

    with VDevice() as target:
        configure_params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        network_groups = target.configure(hef, configure_params)
        network_group = network_groups[0]
        network_group_params = network_group.create_params()

        try:
            picam2 = Picamera2()
            config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"})
            picam2.configure(config)
            picam2.start()
            print("✅ [Camera] เริ่มต้นกล้อง Picamera2 สำเร็จ!")
        except Exception as e:
            print(f"❌ เปิดกล้องไม่สำเร็จ: {e}")
            return

        with network_group.activate(network_group_params):
            input_vstream_params = InputVStreamParams.make_from_network_group(network_group)
            output_vstream_params = OutputVStreamParams.make_from_network_group(network_group, format_type=FormatType.FLOAT32)
            input_stream_name = network_group.get_input_stream_infos()[0].name

            last_cmd_time = time.time()
            CMD_COOLDOWN = 0.15

            def get_display_resolution():
                try:
                    out = subprocess.check_output("wlr-randr 2>/dev/null || xrandr 2>/dev/null", shell=True).decode()
                    for line in out.splitlines():
                        if 'current' in line or '*' in line:
                            for part in line.strip().split():
                                if 'x' in part and part[0].isdigit():
                                    w_str, h_str = part.split('x')[:2]
                                    w_val = int(w_str.split('+')[0].split('p')[0])
                                    h_val = int(h_str.split('+')[0].split('p')[0].split()[0])
                                    if w_val >= 640 and h_val >= 480:
                                        return w_val, h_val
                except Exception:
                    pass
                return 1920, 1080

            disp_w, disp_h = get_display_resolution()
            print(f"🖥️ [Display] ตรวจพบขนาดหน้าจอ: {disp_w}x{disp_h} px")

            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            is_fullscreen = True

            with InferVStreams(network_group, input_vstream_params, output_vstream_params) as infer_pipeline:
                while True:
                    current_time = time.time()

                    try:
                        raw_frame = picam2.capture_array()
                    except RuntimeError:
                        break

                    raw_frame = cv2.flip(raw_frame, -1)
                    frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)

                    orig_h, orig_w = frame.shape[:2]

                    if zoom_cx is None or zoom_cy is None:
                        zoom_cx, zoom_cy = orig_w // 2, orig_h // 2

                    if zoom_factor > 1.0:
                        new_w = int(orig_w / zoom_factor)
                        new_h = int(orig_h / zoom_factor)
                        x1 = zoom_cx - (new_w // 2)
                        y1 = zoom_cy - (new_h // 2)
                        x1 = max(0, min(orig_w - new_w, x1))
                        y1 = max(0, min(orig_h - new_h, y1))
                        x2 = x1 + new_w
                        y2 = y1 + new_h
                        zoom_cx = x1 + (new_w // 2)
                        zoom_cy = y1 + (new_h // 2)
                        cropped_frame = frame[y1:y2, x1:x2]
                        frame = cv2.resize(cropped_frame, (orig_w, orig_h))
                        cv2.putText(frame, f"ZOOM: {zoom_factor:.1f}X", (orig_w - 160, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    else:
                        zoom_cx, zoom_cy = orig_w // 2, orig_h // 2

                    h, w = frame.shape[:2]
                    screen_cx, screen_cy = w // 2, h // 2

                    # ⚡ Hailo-8L NPU Detection (ดึงคน Class 0 + อาวุธมีด/ของแข็ง + วัตถุปลอดภัยเช่น โทรศัพท์มือถือ Class 67 เพื่อป้องกันการจับเท็จ!)
                    resized_frame = cv2.resize(frame, (640, 640))
                    input_data = np.expand_dims(resized_frame, axis=0).astype(np.uint8)
                    infer_results = infer_pipeline.infer({input_stream_name: input_data})

                    raw_detections = []
                    raw_hailo_weapons = []
                    raw_hailo_benign = []
                    for output_name, output_data in infer_results.items():
                        if len(output_data) > 0 and len(output_data[0]) > 0:
                            classes_list = output_data[0]
                            # 1. ดึงกรอบบุคคล (Class 0)
                            for det in classes_list[0]:
                                det = np.array(det, dtype=np.float32)
                                if len(det) >= 5:
                                    ymin, xmin, ymax, xmax, score = det[:5]
                                    if xmin == 0 and ymin == 0 and xmax == 0 and ymax == 0:
                                        continue
                                    if score > 0.40:
                                        if xmax > 2.0 or ymax > 2.0:
                                            xmin, ymin, xmax, ymax = xmin / 640, ymin / 640, xmax / 640, ymax / 640
                                        x1, y1 = max(0, int(xmin * w)), max(0, int(ymin * h))
                                        x2, y2 = min(w, int(xmax * w)), min(h, int(ymax * h))
                                        if (x2 - x1 < 25) or (y2 - y1 < 25):
                                            continue
                                        raw_detections.append((x1, y1, x2, y2, float(score)))

                            # 2. ดึงรายการวัตถุปลอดภัยทุกชนิด (74 คลาสที่ไม่ใช่อาวุธจาก Standard YOLOv8 เช่น โทรศัพท์มือถือ Class 67, รีโมท Class 65 ฯลฯ) เพื่อใช้ตัดการจับเท็จทั้งหมด
                            for b_cid in range(1, min(80, len(classes_list))):
                                if b_cid in HAILO_NATIVE_WEAPON_MAP:
                                    continue
                                b_label, b_min_conf = HAILO_BENIGN_VETO_MAP.get(b_cid, ('OTHER_OBJECT', 0.24))
                                for det in classes_list[b_cid]:
                                    det = np.array(det, dtype=np.float32)
                                    if len(det) >= 5 and det[4] >= b_min_conf:
                                        ymin, xmin, ymax, xmax, score = det[:5]
                                        if xmax > 2.0 or ymax > 2.0:
                                            xmin, ymin, xmax, ymax = xmin / 640, ymin / 640, xmax / 640, ymax / 640
                                        bx1, by1 = max(0, int(xmin * w)), max(0, int(ymin * h))
                                        bx2, by2 = min(w, int(xmax * w)), min(h, int(ymax * h))
                                        if (bx2 - bx1) >= 8 and (by2 - by1) >= 8:
                                            raw_hailo_benign.append((b_label, float(score), (bx1, by1, bx2, by2)))

                            # 3. ดึงของมีคมและอาวุธตีจากชิป Hailo-8L โดยตรง (0% Extra CPU Cost)
                            for w_cid, (w_label, w_min_conf) in HAILO_NATIVE_WEAPON_MAP.items():
                                if w_cid < len(classes_list):
                                    for det in classes_list[w_cid]:
                                        det = np.array(det, dtype=np.float32)
                                        if len(det) >= 5 and det[4] >= w_min_conf:
                                            ymin, xmin, ymax, xmax, score = det[:5]
                                            if xmax > 2.0 or ymax > 2.0:
                                                xmin, ymin, xmax, ymax = xmin / 640, ymin / 640, xmax / 640, ymax / 640
                                            wx1, wy1 = max(0, int(xmin * w)), max(0, int(ymin * h))
                                            wx2, wy2 = min(w, int(xmax * w)), min(h, int(ymax * h))
                                            if (wx2 - wx1) >= 8 and (wy2 - wy1) >= 8:
                                                raw_hailo_weapons.append((w_label, float(score), (wx1, wy1, wx2, wy2), None))

                    with weapon_results_lock:
                        latest_benign_objects[:] = raw_hailo_benign

                    # 🛡️ Non-Maximum Suppression (NMS): ตัดกรอบซ้ำซ้อนของคนคนเดียวกันออก 100%
                    detected_boxes = []
                    if len(raw_detections) > 0:
                        nms_boxes = [[d[0], d[1], d[2] - d[0], d[3] - d[1]] for d in raw_detections]
                        nms_scores = [d[4] for d in raw_detections]
                        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, score_threshold=0.40, nms_threshold=0.40)
                        if len(indices) > 0:
                            for i in indices:
                                idx = int(i) if not isinstance(i, (list, tuple, np.ndarray)) else int(i[0])
                                detected_boxes.append(raw_detections[idx][:4])

                    # 🛡️ Close-Up / Threat Anchor: หาก Hailo ไม่เห็นตัวคนเนื่องจากนั่งใกล้เลนส์หรือปืนบังหน้าอก
                    # แต่กำลังล็อกเป้าหมายอยู่ ให้รักษาพิกัดกรอบเดิมไว้ต่อเนื่อง ไม่ให้หลุดเป้าหมาย
                    if len(detected_boxes) == 0 and manual_lock and locked_target_id in id_tracker.tracks:
                        if id_tracker.tracks[locked_target_id]['lost'] <= 25:
                            detected_boxes.append(list(id_tracker.tracks[locked_target_id]['box']))

                    active_tracks = id_tracker.update(detected_boxes, frame, locked_target_id)
                    target_human = None

                    # 🔪 ผูกอาวุธที่เจอจาก Hailo-8L เข้ากับตัวบุคคลทันที (พร้อมกรองวัตถุทั่วไปออก)
                    if raw_hailo_weapons:
                        associate_and_update_weapons(frame, active_tracks, raw_hailo_weapons, source_tag="HAILO_NPU", benign_boxes=raw_hailo_benign)

                    # 🧹 รันระบบกวาดล้างขยะข้อมูลเก่าอัตโนมัติ (ทำงานทุก 5 วินาที ใช้เวลา < 0.1ms)
                    watchlist_manager.run_garbage_collection(
                        set(active_tracks.keys()), track_face_results, face_results_lock,
                        track_weapon_results, weapon_results_lock
                    )

                    # ล้างสถานะอาวุธชั่วคราวที่หมดอายุเกิน WEAPON_HOLD_TTL
                    active_weapon_tids = {}
                    with weapon_results_lock:
                        for w_tid in list(track_weapon_results.keys()):
                            w_info = track_weapon_results[w_tid]
                            if (current_time - w_info.get('last_seen', 0.0)) > WEAPON_HOLD_TTL:
                                del track_weapon_results[w_tid]
                            else:
                                active_weapon_tids[w_tid] = dict(w_info)

                    visible_track_items = [item for item in active_tracks.items() if item[1]['lost'] == 0]
                    num_visible_people = len(visible_track_items)
                    is_crowded = (num_visible_people >= 3)

                    # 🔫 ส่งภาพบุคคลสูงสุด 4 คนเข้าเธรดตรวจจับอาวุธปืนและของมีคมทุกๆ 0.24 วินาที
                    # (ตรวจสอบทุกคนทั้งคนในระบบและคนนอกระบบโดยเรียงคนถืออาวุธและคนตัวใหญ่หน้ากล้องก่อน เพราะทุกคนมีโอกาสพกหรือซ่อนอาวุธได้!)
                    if len(visible_track_items) > 0 and (current_time - last_weapon_dispatch_time) >= WEAPON_DISPATCH_INTERVAL and weapon_task_queue.empty():
                        last_weapon_dispatch_time = current_time
                        weapon_cands = []
                        for tid, tr in visible_track_items:
                            bx = tr['box']
                            b_area = max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                            w_prio = 0 if tid in active_weapon_tids else 1
                            weapon_cands.append((w_prio, -b_area, tid, bx))
                        weapon_cands.sort(key=lambda x: (x[0], x[1]))
                        person_items = [(item[2], item[3]) for item in weapon_cands[:4]]
                        tracks_snap = {tid: {'box': list(tr['box']), 'lost': tr['lost'], 'hist': tr.get('hist')} for tid, tr in active_tracks.items()}
                        try:
                            weapon_task_queue.put_nowait((frame.copy(), person_items, tracks_snap))
                        except queue.Full:
                            pass

                    # 📸 บันทึกภาพ Best-Shot ลง Slot Buffer ทันทีสำหรับคนที่ยังสแกนหน้าไม่เสร็จ
                    if HAVE_INSIGHTFACE and len(visible_track_items) > 0:
                        priority_candidates = []
                        for tid, track in visible_track_items:
                            with face_results_lock:
                                f_info = track_face_results.get(tid)

                            st = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
                            found_f = f_info.get('found_face', False) if f_info else False
                            last_chk = f_info.get('last_check', 0.0) if f_info else 0.0

                            if st in ('SCANNING', 'FACE_COVERED') or not found_f:
                                watchlist_manager.update_best_shot(tid, frame, track['box'], track['hist'])

                            if st == 'SCANNING':
                                interval = 0.12
                            elif st == 'FACE_COVERED' or (st == 'UNKNOWN' and not found_f):
                                interval = 0.40
                            else:
                                interval = 6.0

                            if current_time - last_chk > interval:
                                bx = track['box']
                                bcx = (bx[0] + bx[2]) / 2.0
                                dist_norm = abs(bcx - screen_cx) / max(1.0, float(w))
                                risk_score = compute_disappearance_risk(tid, track, visible_track_items, w, h)
                                armed_boost = -15.0 if tid in active_weapon_tids else 0.0

                                if st == 'SCANNING':
                                    prio = 10.0 + armed_boost - min(9.5, risk_score * 0.12) + dist_norm * 2.0
                                elif st == 'FACE_COVERED':
                                    prio = 25.0 + armed_boost - min(10.0, risk_score * 0.10)
                                elif manual_lock and tid == locked_target_id:
                                    prio = 40.0 + armed_boost
                                else:
                                    prio = 60.0 + dist_norm * 10.0

                                priority_candidates.append((prio, tid, track['box'], track['hist']))

                        if len(priority_candidates) > 0 and face_task_queue.empty():
                            priority_candidates.sort(key=lambda x: x[0])
                            selected_candidates = [
                                (item[1], item[2], item[3]) for item in priority_candidates[:2]
                            ]
                            try:
                                face_task_queue.put_nowait((frame.copy(), selected_candidates))
                            except queue.Full:
                                pass

                    # 🛡️ ประเมินโหมดคุมฝูงชนมุมกว้าง (Crowd Overwatch Mode) ก่อนตัดสินใจหมุนล็อกรายบุคคล
                    with face_results_lock:
                        face_snap = dict(track_face_results)
                    in_crowd_overwatch, crowd_cmd, crowd_center = gimbal_ctrl.evaluate_crowd_overwatch(
                        visible_track_items, face_snap, active_weapon_tids, screen_cx, screen_cy, w, h, current_time
                    )

                    if in_crowd_overwatch and len(active_weapon_tids) == 0:
                        # หากอยู่ในโหมดตรึงมุมกว้างเก็บภาพกลุ่มคน ให้ปลดล็อกรายบุคคลชั่วคราวเพื่อไม่ให้กล้องหมุนหนีกลุ่ม
                        manual_lock = False
                        locked_target_id = None

                    # 🚨 ระบบ Auto-Lock ตามลำดับความอันตรายสูงสุด (1. มีอาวุธ ARMED ทุกคนไม่ว่าในระบบหรือนอกระบบ > 2. ปิดหน้า MASKED > 3. คนนอกระบบ UNKNOWN)
                    if not manual_lock and not in_crowd_overwatch:
                        best_lock_tid = None
                        best_lock_urgency = -1.0
                        for tid, track in visible_track_items:
                            f_info = face_snap.get(tid)
                            st = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
                            is_armed = (tid in active_weapon_tids)

                            if is_armed or st in ('UNKNOWN', 'FACE_COVERED'):
                                intr_uid = f_info.get('intr_uid') if f_info else None
                                uncaptured_bonus = 80.0 if (intr_uid and not watchlist_manager.is_captured_by_gimbal(intr_uid)) else 0.0
                                tier_bonus = 1000.0 if is_armed else (220.0 if st == 'FACE_COVERED' else 120.0)
                                risk = tier_bonus + uncaptured_bonus + compute_disappearance_risk(tid, track, visible_track_items, w, h)
                                if risk > best_lock_urgency:
                                    best_lock_urgency = risk
                                    best_lock_tid = tid

                        if best_lock_tid is not None:
                            manual_lock = True
                            locked_target_id = best_lock_tid
                            locked_color_profile = active_tracks[best_lock_tid]['hist']
                            kalman_initialized = False
                            frames_lost = 0
                            locked_last_seen = current_time
                            lock_acquired_time = current_time
                            gimbal_ctrl.state = 'THREAT_PURSUIT'
                            print(f"🚨 [Threat Auto-Lock] ล็อคเป้าหมายระดับความเสี่ยงสูงสุด (ID: {best_lock_tid}, Score: {best_lock_urgency:.1f})!")

                    # 🎯 จัดการสถานะเป้าหมายที่ถูกล็อก + ระบบ Instant Weapon Override & Multi-Intruder Snap-Switch
                    if manual_lock:
                        gimbal_ctrl.state = 'THREAT_PURSUIT'
                        # 1. หากเป้าหมายที่ล็อกอยู่ได้รับการยืนยันว่าเป็นคนในระบบ (PASS) และไม่ได้ถืออาวุธ ให้ปลดล็อกทันที
                        if locked_target_id in active_tracks and locked_target_id not in active_weapon_tids:
                            lk_info = face_snap.get(locked_target_id)
                            if lk_info and lk_info.get('status') == 'PASS':
                                manual_lock = False
                                locked_target_id = None
                                locked_color_profile = None
                                kalman_initialized = False
                                frames_lost = 0
                                if ser is not None:
                                    try: ser.write(b'S')
                                    except Exception: pass
                                print("✅ [Security Auto-Unlock] ยืนยันบุคคลในระบบ (PASS | WEAPON: UNKNOWN) -> ปลดล็อกเป้าหมาย")

                        # 2. 🚨 Instant Weapon Override: หากกำลังล็อกคนไร้อาวุธอยู่ แต่มีอีกคนชักอาวุธขึ้นมา ให้สลับไปล็อกคนถืออาวุธทันที (0.0s Delay!)
                        if manual_lock and locked_target_id not in active_weapon_tids and len(active_weapon_tids) > 0:
                            armed_tid = max(active_weapon_tids.keys(), key=lambda k: active_weapon_tids[k].get('score', 0.0))
                            if armed_tid in active_tracks:
                                locked_target_id = armed_tid
                                locked_color_profile = active_tracks[armed_tid]['hist']
                                kalman_initialized = False
                                frames_lost = 0
                                locked_last_seen = current_time
                                lock_acquired_time = current_time
                                print(f"🚨 [CRITICAL WEAPON OVERRIDE] สลับล็อกเป้าหมายถืออาวุธทันที (ID: {armed_tid})!")

                        # 3. ระบบ Snap-Switch สำหรับเก็บคนนอกระบบให้ครบทุกคนเมื่อกระจายตัว (ทำงานเมื่อเป้าหมายปัจจุบันไม่ได้ถืออาวุธ และล็อกครบ 1.4s)
                        if manual_lock and locked_target_id in active_tracks and locked_target_id not in active_weapon_tids and (current_time - lock_acquired_time) >= MIN_LOCK_DWELL:
                            curr_f = face_snap.get(locked_target_id)
                            if curr_f and curr_f.get('intr_uid') is not None:
                                watchlist_manager.mark_captured_by_gimbal(curr_f['intr_uid'])

                            next_switch_tid = None
                            best_switch_score = -1.0
                            for tid, track in visible_track_items:
                                if tid == locked_target_id:
                                    continue
                                f_info = face_snap.get(tid)
                                st = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
                                intr_uid = f_info.get('intr_uid') if f_info else None

                                if st in ('UNKNOWN', 'FACE_COVERED') and intr_uid is not None:
                                    if not watchlist_manager.is_captured_by_gimbal(intr_uid):
                                        risk = compute_disappearance_risk(tid, track, visible_track_items, w, h) + (160.0 if st == 'FACE_COVERED' else 100.0)
                                        if risk > best_switch_score:
                                            best_switch_score = risk
                                            next_switch_tid = tid
                                elif st == 'SCANNING':
                                    risk = compute_disappearance_risk(tid, track, visible_track_items, w, h)
                                    if risk >= 38.0 and risk > best_switch_score:
                                        best_switch_score = risk
                                        next_switch_tid = tid

                            if next_switch_tid is not None:
                                locked_target_id = next_switch_tid
                                locked_color_profile = active_tracks[next_switch_tid]['hist']
                                kalman_initialized = False
                                frames_lost = 0
                                locked_last_seen = current_time
                                lock_acquired_time = current_time
                                print(f"🔄 [Multi-Intruder Snap-Switch] สลับเก็บเป้าหมายถัดไป (ID: {next_switch_tid}) ก่อนหลุดเฟรม!")

                    if manual_lock:
                        target_found = False
                        # รักษาเป้าหมายที่ถูกล็อกต่อเนื่องแม้กรอบบุคคลจะกะพริบ/ถูกบดบังชั่วขณะ (สูงสุด 28 เฟรม ~0.95s)
                        max_hold_frames = 28 if locked_target_id in active_weapon_tids else 18
                        if locked_target_id in active_tracks and active_tracks[locked_target_id]['lost'] <= max_hold_frames:
                            target_human = active_tracks[locked_target_id]['box']
                            target_found = True
                            locked_last_seen = current_time
                            if active_tracks[locked_target_id]['hist'] is not None:
                                locked_color_profile = blend_3part_appearance(
                                    locked_color_profile, active_tracks[locked_target_id]['hist'], alpha=0.92
                                )
                        else:
                            reacquired_tid = None
                            if len(visible_track_items) == 1:
                                cand_tid, cand_tr = visible_track_items[0]
                                cand_f = face_snap.get(cand_tid)
                                if cand_tid in active_weapon_tids or cand_f is None or cand_f.get('status') != 'PASS':
                                    reacquired_tid = cand_tid

                            if reacquired_tid is None and len(visible_track_items) > 0:
                                best_score = -1.0
                                for cand_tid, cand_tr in visible_track_items:
                                    cand_f = face_snap.get(cand_tid)
                                    if cand_tid not in active_weapon_tids and cand_f and cand_f.get('status') == 'PASS':
                                        continue

                                    cand_score = 1.0 if cand_tid in active_weapon_tids else 0.0
                                    if locked_color_profile is not None and cand_tr['hist'] is not None:
                                        h_score = compare_3part_appearance(locked_color_profile, cand_tr['hist'])
                                        cand_score += h_score * 0.65

                                    if cand_f and cand_f.get('status') in ('UNKNOWN', 'FACE_COVERED'):
                                        cand_score += 0.50

                                    if cand_score > best_score and cand_score >= 0.42:
                                        best_score = cand_score
                                        reacquired_tid = cand_tid

                            if reacquired_tid is not None:
                                locked_target_id = reacquired_tid
                                target_human = active_tracks[reacquired_tid]['box']
                                target_found = True
                                locked_last_seen = current_time
                                lock_acquired_time = current_time
                                if active_tracks[reacquired_tid]['hist'] is not None:
                                    locked_color_profile = active_tracks[reacquired_tid]['hist']
                                kalman_initialized = False
                                frames_lost = 0
                                print(f"🎯 [Instant Re-Acquisition] กู้คืนและล็อกเป้าหมายต่อทันที (New ID: {reacquired_tid})")

                        if not target_found and (current_time - locked_last_seen > TIMEOUT_SECONDS):
                            manual_lock = False
                            locked_target_id = None
                            locked_color_profile = None
                            kalman_initialized = False
                            frames_lost = 0
                            print("🔓 [Timeout Auto-Unlock] เป้าหมายออกจากพื้นที่แล้ว -> เตรียมหมุนกล้องกลับจุดเฝ้าระวังกลาง")

                    # ==========================================
                    # 🖥️ วาดกรอบแสดงผลแยก PERSON + WEAPON แล้วนำมารวมสรุปผล 4 กรณี (Fused Decision HUD)
                    # ==========================================
                    for tid, track in active_tracks.items():
                        if track['lost'] == 0:
                            x1, y1, x2, y2 = track['box']
                            pw = x2 - x1
                            ph = y2 - y1
                            is_this_locked = (manual_lock and tid == locked_target_id)

                            f_info = face_snap.get(tid)
                            w_info = active_weapon_tids.get(tid)

                            f_status = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
                            f_name = f_info.get('name', '') if f_info else ''
                            uid_lbl = (f_info.get('intr_uid') if f_info and f_info.get('intr_uid') else tid)

                            # สรุปผลรวมระหว่าง "สถานะบุคคล" + "สถานะอาวุธ" ครบทั้ง 4 กรณี (ไม่ยืนยันปลอดภัย 100% เผื่อซ่อนอาวุธ)
                            if w_info is not None:
                                w_type = w_info['weapon_type'].split('/')[0]
                                w_conf = w_info['score']
                                body_color = (0, 0, 255)       # 🚨 สีแดงเข้มเตือนภัยสูงสุด (ตรวจพบอาวุธ!)
                                if f_status == 'PASS' and f_name:
                                    # กรณีที่ 4: บุคคลในระบบ + ตรวจพบอาวุธ -> แสดงชื่อคน + ARMED
                                    tag_text = f"{f_name} | ARMED ({w_type} {w_conf:.2f})"
                                else:
                                    # กรณีที่ 2: บุคคลนอกระบบ + ตรวจพบอาวุธ -> ผู้บุกรุกติดอาวุธ (ARMED INTRUDER)
                                    tag_text = f"ARMED INTRUDER #{uid_lbl} ({w_type} {w_conf:.2f})"
                            elif f_status == 'PASS':
                                # กรณีที่ 3: บุคคลในระบบ + ตรวจไม่พบอาวุธ -> แสดงชื่อคน + WEAPON: UNKNOWN (เผื่อซ่อนอาวุธ)
                                body_color = (0, 255, 0)       # 🟩 สีเขียว (คนในระบบ แต่สถานะอาวุธเป็น UNKNOWN)
                                tag_text = f"{f_name} | WEAPON: UNKNOWN"
                            elif f_status == 'FACE_COVERED':
                                # กรณีที่ 1A: บุคคลนอกระบบปิดหน้า + ตรวจไม่พบอาวุธ -> MASKED + WEAPON: UNKNOWN
                                body_color = (180, 0, 255)     # 🟪 สีม่วงแดงแจ้งเตือน (คนปิดหน้าปิดตา)
                                tag_text = f"MASKED #{uid_lbl} | WEAPON: UNKNOWN"
                            elif f_status == 'UNKNOWN':
                                # กรณีที่ 1B: บุคคลนอกระบบ + ตรวจไม่พบอาวุธ -> INTRUDER + WEAPON: UNKNOWN
                                body_color = (0, 0, 255)       # 🟥 สีแดง (ผู้บุกรุกนอกระบบ)
                                tag_text = f"INTRUDER #{uid_lbl} | WEAPON: UNKNOWN"
                            else:
                                # กำลังสแกนใบหน้า + ตรวจไม่พบอาวุธ -> SCAN + WEAPON: UNKNOWN
                                body_color = (0, 215, 255)     # 🟨 สีเหลือง (กำลังสแกน)
                                tag_text = f"ID:{tid} [SCAN] | WEAPON: UNKNOWN"

                            if is_this_locked and w_info is None:
                                body_color = (0, 165, 255)     # 🟧 สีส้ม (เป้าหมายที่กำลังถูกล็อก)

                            # 1. วาดกรอบลำตัวบุคคล (Person Box)
                            line_thick = 4 if w_info is not None else (3 if is_this_locked else 2)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), body_color, line_thick)

                            # 2. คำนวณตำแหน่งป้ายสรุปผลรวม (Fused Person + Weapon Status Banner) โดยป้องกันการทับข้อความสถานะหลักมุมบนซ้าย (y < 44)
                            tag_label = f"[LOCK] {tag_text}" if is_this_locked else tag_text
                            ts, _ = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
                            tag_x1 = max(2, min(x1, w - ts[0] - 10))
                            if tag_x1 < 510 and y1 < 64:
                                tag_y1 = max(44, y1)
                            else:
                                tag_y1 = max(0, y1 - 22)
                            tag_y2 = min(h - 2, tag_y1 + 22)

                            # 3. 🔫🔪 วาดกรอบอาวุธ/ของมีคมแยกต่างหาก (Separate Weapon Box) เฉพาะเมื่อเพิ่งตรวจพบสดๆ (<= 0.40s) ไม่ให้กรอบค้างกลางอากาศหรือคาบนเสื้อเมื่อลดมือลง
                            if w_info is not None and 'rel_wbox' in w_info and (current_time - w_info.get('last_seen', 0.0)) <= 0.40:
                                rwx1, rwy1, rwx2, rwy2 = w_info['rel_wbox']
                                wx1 = max(0, min(w, int(x1 + pw * rwx1)))
                                wy1 = max(0, min(h, int(y1 + ph * rwy1)))
                                wx2 = max(0, min(w, int(x1 + pw * rwx2)))
                                wy2 = max(0, min(h, int(y1 + ph * rwy2)))
                                cv2.rectangle(frame, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
                                w_lbl = f"WEAPON: {w_info['weapon_type']} ({w_info['score']:.2f})"
                                wts, _ = cv2.getTextSize(w_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
                                w_tag_x1 = max(2, min(wx1, w - wts[0] - 8))
                                w_tag_y1 = max(0, wy1 - 20)
                                if (w_tag_x1 < 510 and w_tag_y1 < 44) or (abs(w_tag_y1 - tag_y1) < 22 and abs(w_tag_x1 - tag_x1) < 260):
                                    w_tag_y1 = min(h - 22, max(tag_y2 + 4, wy2 - 20))
                                w_tag_y2 = min(h - 2, w_tag_y1 + 20)
                                cv2.rectangle(frame, (w_tag_x1, w_tag_y1), (min(w - 2, w_tag_x1 + wts[0] + 6), w_tag_y2), (0, 0, 200), -1)
                                cv2.putText(frame, w_lbl, (w_tag_x1 + 3, w_tag_y2 - 5),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 2)

                            # 4. 👤 วาดกรอบใบหน้าเฉพาะเมื่อตรวจพบใบหน้าจริง
                            if f_info and f_info.get('found_face') and f_info.get('rel_box') is not None:
                                rx1, ry1, rx2, ry2 = f_info['rel_box']
                                fx1 = int(x1 + pw * rx1)
                                fy1 = int(y1 + ph * ry1)
                                fx2 = int(x1 + pw * rx2)
                                fy2 = int(y1 + ph * ry2)
                                face_box_color = (0, 255, 0) if f_status == 'PASS' else ((0, 0, 255) if f_status == 'UNKNOWN' else (0, 215, 255))
                                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), face_box_color, 2)

                            # 5. วาดป้ายสรุปผลรวม (Fused Person + Weapon Status Banner)
                            cv2.rectangle(frame, (tag_x1, tag_y1), (min(w - 2, tag_x1 + ts[0] + 8), tag_y2), body_color, -1)
                            text_color = (0, 0, 0) if (f_status == 'PASS' and w_info is None) else (255, 255, 255)
                            cv2.putText(frame, tag_label, (tag_x1 + 4, tag_y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 2)

                    # ==========================================
                    # 🎯 KALMAN FILTER: ล็อคตำแหน่ง "ศีรษะ/ใบหน้าคน" แน่นหนา 100%
                    # ==========================================
                    target_aim_x, target_aim_y = None, None

                    if manual_lock:
                        if target_human is not None:
                            x1, y1, x2, y2 = target_human
                            bw = x2 - x1
                            bh = y2 - y1

                            locked_f = face_snap.get(locked_target_id)

                            if locked_f and locked_f.get('found_face') and 'rel_fcx' in locked_f:
                                meas_x = x1 + int(bw * locked_f['rel_fcx'])
                                meas_y = y1 + int(bh * locked_f['rel_fcy'])
                            else:
                                meas_x = (x1 + x2) // 2
                                meas_y = y1 + int(bh * 0.16)

                            meas = np.array([[meas_x], [meas_y]], dtype=np.float32)

                            if not kalman_initialized:
                                kf.statePre = np.array([[meas_x], [meas_y], [0], [0]], dtype=np.float32)
                                kf.statePost = np.array([[meas_x], [meas_y], [0], [0]], dtype=np.float32)
                                kalman_initialized = True
                                target_aim_x = meas_x
                                target_aim_y = meas_y
                            else:
                                kf.predict()
                                corr = kf.correct(meas)
                                k_x = int(corr[0, 0])
                                k_y = int(corr[1, 0])

                                target_aim_x = max(x1, min(x2, k_x))
                                target_aim_y = max(y1, min(y1 + int(bh * 0.45), k_y))

                            frames_lost = 0

                            cv2.circle(frame, (target_aim_x, target_aim_y), 12, (0, 255, 255), 2)
                            cv2.circle(frame, (target_aim_x, target_aim_y), 3, (0, 0, 255), -1)
                            cv2.line(frame, (screen_cx, screen_cy), (target_aim_x, target_aim_y), (0, 255, 255), 1)
                            offset_x = target_aim_x - screen_cx
                            offset_y = target_aim_y - screen_cy
                            hl_x = max(6, min(w - 190, target_aim_x - 30))
                            hl_y = max(84, target_aim_y - 16) if target_aim_y > 100 else min(h - 10, target_aim_y + 26)
                            cv2.putText(frame, f"HEAD LOCK dX:{offset_x:+d} dY:{offset_y:+d}", (hl_x, hl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

                        else:
                            time_left = max(0, TIMEOUT_SECONDS - (current_time - locked_last_seen))
                            cv2.putText(frame, f"TARGET LOST! AUTO-RETURN IN {time_left:.1f}s", (screen_cx - 230, screen_cy), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

                            if kalman_initialized:
                                frames_lost += 1
                                if frames_lost > MAX_LOST_FRAMES:
                                    kalman_initialized = False

                    # ==========================================
                    # 🎮 INTEGRATED CONTROLS (รองรับคีย์บอร์ดเมื่อต้องการแทรกแซง แต่ทำงานอัตโนมัติ 100% เมื่อไร้คนคุม)
                    # ==========================================
                    manual_cmd = None

                    key = cv2.waitKeyEx(1)
                    if key == ord('q') or key == ord('Q'):
                        if ser is not None:
                            try: ser.write(b'S')
                            except Exception: pass
                        break

                    if key in [65480, 190, 200, ord('m'), ord('M')]:
                        is_fullscreen = not is_fullscreen
                        if is_fullscreen:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        else:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                            cv2.resizeWindow(window_name, 1280, 960)

                    if key == 65365:
                        zoom_factor = min(zoom_factor + ZOOM_STEP, MAX_ZOOM)
                    elif key == 65366:
                        zoom_factor = max(zoom_factor - ZOOM_STEP, 1.0)

                    if zoom_factor > 1.0:
                        if key in [ord('i'), ord('I')]: zoom_cy -= PAN_SPEED
                        elif key in [ord('k'), ord('K')]: zoom_cy += PAN_SPEED
                        elif key in [ord('j'), ord('J')]: zoom_cx -= PAN_SPEED
                        elif key in [ord('l'), ord('L')]: zoom_cx += PAN_SPEED

                    if key in [ord('f'), ord('F')]:
                        selection_mode = not selection_mode
                        if selection_mode:
                            cursor_x, cursor_y = screen_cx, screen_cy

                    if key in [65362, 82, ord('w'), ord('W')]:
                        if selection_mode: cursor_y = max(0, cursor_y - CURSOR_SPEED)
                        else: manual_cmd = b'U'
                    elif key in [65364, 84, ord('s'), ord('S')]:
                        if selection_mode: cursor_y = min(h, cursor_y + CURSOR_SPEED)
                        else: manual_cmd = b'D'
                    elif key in [65361, 81, ord('a'), ord('A')]:
                        if selection_mode: cursor_x = max(0, cursor_x - CURSOR_SPEED)
                        else: manual_cmd = b'L'
                    elif key in [65363, 83, ord('d'), ord('D')]:
                        if selection_mode: cursor_x = min(w, cursor_x + CURSOR_SPEED)
                        else: manual_cmd = b'R'
                    elif key in [32, ord('x'), ord('X')]:
                        if not selection_mode: manual_cmd = b'S'
                    elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
                        if ser is not None:
                            try:
                                ser.write(chr(key).encode())
                            except Exception:
                                pass

                    if key in [ord('t'), ord('T')]:
                        watchlist_hud_visible = not watchlist_hud_visible

                    if selection_mode and key in [13, 10]:
                        for tid, track in active_tracks.items():
                            if track['lost'] == 0:
                                x1, y1, x2, y2 = track['box']
                                if x1 <= cursor_x <= x2 and y1 <= cursor_y <= y2:
                                    if manual_lock and locked_target_id == tid:
                                        manual_lock = False
                                        locked_target_id = None
                                        locked_color_profile = None
                                        if ser is not None:
                                            try: ser.write(b'S')
                                            except Exception: pass
                                    else:
                                        manual_lock = True
                                        locked_target_id = tid
                                        locked_color_profile = track['hist']
                                        kalman_initialized = False
                                        frames_lost = 0
                                        locked_last_seen = current_time
                                        lock_acquired_time = current_time
                                    break

                    if key in [20, 65509, 272, ord('c'), ord('C')]:
                        if manual_lock:
                            manual_lock = False
                            locked_target_id = None
                            locked_color_profile = None
                            kalman_initialized = False
                            frames_lost = 0
                            if ser is not None:
                                try: ser.write(b'S')
                                except Exception: pass
                        else:
                            best_dist = float('inf')
                            best_tid = None
                            for tid, track in active_tracks.items():
                                if track['lost'] == 0:
                                    x1, y1, x2, y2 = track['box']
                                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                                    dist = (cx - screen_cx) ** 2 + (cy - screen_cy) ** 2
                                    if dist < best_dist:
                                        best_dist = dist
                                        best_tid = tid
                            if best_tid is not None:
                                manual_lock = True
                                locked_target_id = best_tid
                                locked_color_profile = active_tracks[best_tid]['hist']
                                kalman_initialized = False
                                frames_lost = 0
                                locked_last_seen = current_time
                                lock_acquired_time = current_time

                    # ==========================================
                    # 🖥️ การวาด UI และ การส่งสัญญาณควบคุมไปฮาร์ดแวร์อัตโนมัติ (4-State Autonomous Gimbal)
                    # ==========================================
                    if selection_mode:
                        cv2.line(frame, (cursor_x - 20, cursor_y), (cursor_x + 20, cursor_y), (255, 255, 255), 2)
                        cv2.line(frame, (cursor_x, cursor_y - 20), (cursor_x, cursor_y + 20), (255, 255, 255), 2)
                        cv2.circle(frame, (cursor_x, cursor_y), 4, (0, 0, 255), -1)
                        cv2.putText(frame, "TARGET SELECTION MODE [Press 'Enter' to Toggle Lock]", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    else:
                        if len(active_weapon_tids) > 0:
                            status_text = f"CRITICAL THREAT: WEAPON LOCKED (ID:{locked_target_id})"
                            status_color = (0, 0, 255)
                        elif in_crowd_overwatch:
                            status_text = f"CROWD OVERWATCH ({num_visible_people} PERS)"
                            status_color = (0, 255, 255)
                        elif manual_lock:
                            status_text = f"PURSUIT LOCK ID:{locked_target_id}"
                            status_color = (0, 165, 255)
                        else:
                            status_text = f"AUTONOMOUS {gimbal_ctrl.state}"
                            status_color = (0, 255, 0)

                        sts, _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                        cv2.rectangle(frame, (12, 8), (min(w - 12, 24 + sts[0]), 38), (18, 20, 26), -1)
                        cv2.rectangle(frame, (12, 8), (min(w - 12, 24 + sts[0]), 38), status_color, 1)
                        cv2.putText(frame, status_text, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

                        cv2.line(frame, (screen_cx - 10, screen_cy), (screen_cx + 10, screen_cy), (0, 255, 0), 1)
                        cv2.line(frame, (screen_cx, screen_cy - 10), (screen_cx, screen_cy + 10), (0, 255, 0), 1)
                        cv2.circle(frame, (screen_cx, screen_cy), 2, (0, 255, 0), -1)
                        cv2.rectangle(frame, (screen_cx - 65, screen_cy - 50), (screen_cx + 65, screen_cy + 50), (60, 60, 60), 1)

                    if not selection_mode:
                        if manual_cmd is not None:
                            last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, manual_cmd, current_time, last_cmd_time, cooldown=0.05)
                        elif in_crowd_overwatch and crowd_cmd is not None:
                            # 👥 State 2: Crowd Overwatch (ตรึงมุมกว้างเข้าหาจุดศูนย์ถ่วงกลุ่มคน)
                            last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, crowd_cmd, current_time, last_cmd_time, cooldown=CMD_COOLDOWN)
                            if crowd_center is not None:
                                cv2.circle(frame, crowd_center, 10, (0, 255, 255), 2)
                                cv2.putText(frame, f"[CROWD OVERWATCH] HOLDING WIDE VIEW FOR {num_visible_people} TARGETS",
                                            (screen_cx - 260, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                        elif manual_lock:
                            # 🚨 State 3: Threat-Priority Pursuit
                            gimbal_ctrl.last_person_seen_time = current_time
                            if target_human is not None and target_aim_x is not None and frames_lost <= MAX_LOST_FRAMES:
                                DEADZONE_X = 65
                                DEADZONE_Y = 50
                                dx = target_aim_x - screen_cx
                                dy = target_aim_y - screen_cy
                                need_pan = abs(dx) > DEADZONE_X
                                need_tilt = abs(dy) > DEADZONE_Y

                                if need_pan and need_tilt:
                                    if abs(dx) >= abs(dy):
                                        auto_cmd = b'L' if dx < 0 else b'R'
                                    else:
                                        auto_cmd = b'U' if dy < 0 else b'D'
                                elif need_pan:
                                    auto_cmd = b'L' if dx < 0 else b'R'
                                elif need_tilt:
                                    auto_cmd = b'U' if dy < 0 else b'D'
                                else:
                                    auto_cmd = b'S'
                                    lk_f = face_snap.get(locked_target_id)
                                    if lk_f and lk_f.get('intr_uid') is not None:
                                        watchlist_manager.mark_captured_by_gimbal(lk_f['intr_uid'])

                                last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, auto_cmd, current_time, last_cmd_time, cooldown=CMD_COOLDOWN)
                            else:
                                last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, b'S', current_time, last_cmd_time, cooldown=0.08)
                        else:
                            # 🔍 Smart Adaptive Face Seeker หรือ Auto-Return Home เมื่อไม่มีคนในจอ
                            seeking_target = None
                            best_seek_score = -1e9
                            unverified_count = 0

                            for tid, track in visible_track_items:
                                f_info = face_snap.get(tid)
                                is_unverified = (f_info is None or f_info.get('status') == 'SCANNING' or not f_info.get('found_face', False))
                                if is_unverified and (f_info is None or f_info.get('status') != 'PASS'):
                                    unverified_count += 1
                                    bx = track['box']
                                    bw = max(1, bx[2] - bx[0])
                                    bh = max(1, bx[3] - bx[1])
                                    bcx = (bx[0] + bx[2]) // 2
                                    bcy = (bx[1] + bx[3]) // 2
                                    risk_bonus = compute_disappearance_risk(tid, track, visible_track_items, w, h) * 350.0
                                    score = (bw * bh) + risk_bonus - 1.1 * (abs(bcx - screen_cx) + abs(bcy - screen_cy))
                                    if score > best_seek_score:
                                        best_seek_score = score
                                        seeking_target = (tid, bx)

                            if seeking_target is not None:
                                gimbal_ctrl.last_person_seen_time = current_time
                                gimbal_ctrl.state = 'THREAT_PURSUIT'
                                tid, bx = seeking_target
                                now = time.time()
                                if tid != last_seek_target_id:
                                    last_seek_target_id = tid
                                    face_seek_start_time = now

                                bw = max(1, bx[2] - bx[0])
                                bh = max(1, bx[3] - bx[1])
                                bcx = (bx[0] + bx[2]) // 2
                                bcy = (bx[1] + bx[3]) // 2

                                touch_right = (bx[2] >= w - 40)
                                touch_left = (bx[0] <= 40)
                                touch_bottom = (bx[3] >= h - 40)

                                is_arm_from_edge = (bh < bw * 0.80 or bh < 400) and (touch_right or touch_left)

                                seek_cycle_time = (now - face_seek_start_time) % 2.8
                                is_in_active_window = seek_cycle_time < 2.0

                                if unverified_count >= 2 and not is_arm_from_edge and (now - face_seek_start_time) < 0.45:
                                    seek_cmd = b'S'
                                    seek_hud_msg = f"[MULTI-SCAN HOLD] FREEZING CAMERA TO SCAN {unverified_count} PEOPLE..."
                                    seek_hud_color = (0, 255, 255)
                                    est_head_x = bcx
                                    est_head_y = bcy
                                elif not is_in_active_window:
                                    seek_cmd = b'S'
                                    seek_hud_msg = "[FACE SEEKER] STABILIZING FOR FACE RECOGNITION..."
                                    seek_hud_color = (0, 255, 255)
                                    est_head_x = bcx
                                    est_head_y = bcy
                                elif touch_right and not touch_left and is_arm_from_edge:
                                    seek_cmd = b'R'
                                    seek_hud_msg = "[FACE SEEKER] ARM FROM RIGHT -> PAN RIGHT TO LOCATE PERSON"
                                    seek_hud_color = (0, 215, 255)
                                    est_head_x = min(w - 20, bx[2] + 40)
                                    est_head_y = bcy
                                elif touch_left and not touch_right and is_arm_from_edge:
                                    seek_cmd = b'L'
                                    seek_hud_msg = "[FACE SEEKER] ARM FROM LEFT -> PAN LEFT TO LOCATE PERSON"
                                    seek_hud_color = (0, 215, 255)
                                    est_head_x = max(20, bx[0] - 40)
                                    est_head_y = bcy
                                else:
                                    is_hand_from_bottom = touch_bottom and not touch_right and not touch_left and (bh < bw * 0.90 or bh < 350)
                                    if is_hand_from_bottom:
                                        est_head_x = bcx
                                        est_head_y = max(80, bx[1] - min(500, max(300, int(bh * 1.5))))
                                    elif bh < bw * 0.85 and (bx[1] > screen_cy):
                                        est_head_x = bcx
                                        est_head_y = max(80, bx[1] - min(300, int(bw * 0.5)))
                                    else:
                                        est_head_x = bcx
                                        est_head_y = bx[1] + int(bh * 0.15)

                                    SWEET_SPOT_X = screen_cx
                                    SWEET_SPOT_Y = max(80, screen_cy - 70)

                                    dx = est_head_x - SWEET_SPOT_X
                                    dy = est_head_y - SWEET_SPOT_Y

                                    SEEK_DEADZONE_X = 75
                                    SEEK_DEADZONE_Y = 65

                                    need_pan = abs(dx) > SEEK_DEADZONE_X
                                    need_tilt = abs(dy) > SEEK_DEADZONE_Y

                                    if need_pan and need_tilt:
                                        if abs(dx) >= abs(dy):
                                            seek_cmd = b'L' if dx < 0 else b'R'
                                            seek_hud_msg = f"[FACE SEEKER] PANNING {'LEFT' if dx < 0 else 'RIGHT'} (dX:{dx:+d})"
                                            seek_hud_color = (0, 215, 255)
                                        else:
                                            seek_cmd = b'U' if dy < 0 else b'D'
                                            seek_hud_msg = f"[FACE SEEKER] TILTING {'UP' if dy < 0 else 'DOWN'} (dY:{dy:+d})"
                                            seek_hud_color = (0, 215, 255)
                                    elif need_pan:
                                        seek_cmd = b'L' if dx < 0 else b'R'
                                        seek_hud_msg = f"[FACE SEEKER] PANNING {'LEFT' if dx < 0 else 'RIGHT'} (dX:{dx:+d})"
                                        seek_hud_color = (0, 215, 255)
                                    elif need_tilt:
                                        seek_cmd = b'U' if dy < 0 else b'D'
                                        seek_hud_msg = f"[FACE SEEKER] TILTING {'UP' if dy < 0 else 'DOWN'} (dY:{dy:+d})"
                                        seek_hud_color = (0, 215, 255)
                                    else:
                                        seek_cmd = b'S'
                                        seek_hud_msg = "[FACE SEEKER] HEAD IN SWEET SPOT (HOLD FOR SCAN)"
                                        seek_hud_color = (0, 255, 128)

                                    if seek_cmd == b'U' and est_head_y >= h - 60:
                                        seek_cmd = b'S'
                                    elif seek_cmd == b'D' and est_head_y <= 40:
                                        seek_cmd = b'S'

                                last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, seek_cmd, current_time, last_cmd_time, cooldown=CMD_COOLDOWN)
                                aim_display_y = max(20, min(h - 20, est_head_y))
                                cv2.circle(frame, (est_head_x, aim_display_y), 6, (0, 215, 255), 2)
                                cv2.putText(frame, seek_hud_msg, (screen_cx - 260, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.60, seek_hud_color, 2)
                            else:
                                last_seek_target_id = None
                                face_seek_start_time = current_time
                                # 🔄 State 4 & State 1: Auto-Return Home & Sentinel Hold
                                ret_cmd = gimbal_ctrl.compute_return_home_cmd(num_visible_people, current_time)
                                last_cmd_time, _ = gimbal_ctrl.send_cmd(ser, ret_cmd, current_time, last_cmd_time, cooldown=CMD_COOLDOWN)
                                if gimbal_ctrl.state == 'AUTO_RETURN_HOME':
                                    cv2.putText(frame, f"[AUTO-RETURN HOME] CENTERING CAMERA (Pan:{gimbal_ctrl.pan_steps:+d} Tilt:{gimbal_ctrl.tilt_steps:+d})",
                                                (screen_cx - 260, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 200), 2)

                    # อัปเดตสถานะไปยัง Web Command Center Dashboard
                    _, total_watch, _, purged_total = watchlist_manager.get_hud_snapshot()
                    incident_manager.update_telemetry(
                        gimbal_state=gimbal_ctrl.state,
                        visible_people=num_visible_people,
                        armed_count=len(active_weapon_tids),
                        watchlist_count=total_watch,
                        gc_purged=purged_total,
                        pan_steps=gimbal_ctrl.pan_steps,
                        tilt_steps=gimbal_ctrl.tilt_steps
                    )

                    if watchlist_hud_visible:
                        draw_watchlist_hud(frame, set(active_tracks.keys()), locked_target_id if manual_lock else None)

                    with frame_lock:
                        global_frame = frame.copy()

                    if is_fullscreen:
                        display_frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                    else:
                        display_frame = cv2.resize(frame, (1280, 960), interpolation=cv2.INTER_LINEAR)

                    cv2.imshow(window_name, display_frame)

        picam2.stop()
        picam2.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        if ser is not None:
            ser.close()

if __name__ == "__main__":
    main()

