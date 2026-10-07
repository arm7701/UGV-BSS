import sys
import os
import cv2
import numpy as np
import serial
import glob
import time
import threading
import queue
import pickle
import subprocess
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, render_template_string
from picamera2 import Picamera2
import ctypes

# ==========================================
# 🛠️ ตั้งค่า Path สำหรับ InsightFace & HailoRT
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

import meshtastic
import meshtastic.serial_interface
from pubsub import pub

# นำเข้า InsightFace
try:
    from insightface.app import FaceAnalysis
    HAVE_INSIGHTFACE = True
except ImportError:
    HAVE_INSIGHTFACE = False
    print("⚠️ ไม่พบโมดูล InsightFace - ระบบจะรันเฉพาะ Body Tracking")

# ==========================================
# 📻 ตั้งค่าระบบรับคำสั่งผ่านวิทยุ Meshtastic
# ==========================================
MESHTASTIC_PORT = '/dev/ttyACM1'
radio_command = None

def on_receive(packet, interface):
    global radio_command
    try:
        if 'decoded' in packet and packet['decoded']['portnum'] == 'TEXT_MESSAGE_APP':
            command = packet['decoded']['text'].strip().upper()
            print(f"\n📡 [Radio In] คำสั่งเข้า: '{command}'")
            radio_command = command
    except KeyError:
        pass
    except Exception as e:
        print(f"❌ [Radio Error]: {e}")

def meshtastic_thread_worker():
    print(f"⚡ [Meshtastic] กำลังเปิดพอร์ตดักฟังวิทยุที่: {MESHTASTIC_PORT}...")
    try:
        interface = meshtastic.serial_interface.SerialInterface(devPath=MESHTASTIC_PORT)
        pub.subscribe(on_receive, "meshtastic.receive")
        print("✅ [Meshtastic] ลิงก์วิทยุเสร็จสมบูรณ์! พร้อมรับคำสั่งระยะไกล")
        while True:
            time.sleep(1)
    except Exception as e:
        print(f"❌ [Meshtastic Error] เชื่อมต่อวิทยุไม่สำเร็จ: {e}")

# ==========================================
# 🌐 ตั้งค่าระบบ Web Streaming (Flask) + กันจอดับ
# ==========================================
app = Flask(__name__)
global_frame = None
frame_lock = threading.Lock()

def generate_frames():
    global global_frame, frame_lock
    while True:
        with frame_lock:
            if global_frame is None:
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
    <title>Smart Re-ID Tracking & Face Recognition</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/nosleep/0.12.0/NoSleep.min.js"></script>
    <style>
    body {
        background-color: #121212;
        color: #00FF00;
        text-align: center;
        font-family: monospace;
        margin: 0;
        padding: 15px;
    }
    #video-feed {
        max-width: 100%;
        border: 3px solid #00FF00;
        border-radius: 8px;
        box-shadow: 0px 0px 15px #00FF00;
        cursor: pointer;
        transition: 0.3s;
    }
    #video-feed:fullscreen, #video-feed:-webkit-full-screen {
        border: none;
        border-radius: 0;
        box-shadow: none;
        object-fit: contain;
        width: 100vw;
        height: 100vh;
        background-color: black;
    }
    .btn-fullscreen {
        margin-top: 15px;
        padding: 12px 24px;
        font-size: 16px;
        background-color: #00FF00;
        color: #000;
        border: none;
        border-radius: 5px;
        cursor: pointer;
        font-weight: bold;
        box-shadow: 0px 4px 10px rgba(0,255,0,0.3);
    }
    .btn-fullscreen:active {
        transform: scale(0.95);
    }
    #status-text {
        color: #AAAAAA;
        font-size: 12px;
        margin-top: 15px;
    }
    </style>
    </head>
    <body>
    <h2>🎯 RPi AI Face Tracking + Radio Controlled</h2>
    <img id="video-feed" src="/video_feed" onclick="enableFeatures()">
    <br>
    <button class="btn-fullscreen" onclick="enableFeatures()">📺 ขยายเต็มจอ (และเปิดโหมดกันจอดับ)</button>
    <p id="status-text">แตะที่ภาพ 1 ครั้ง เพื่อขยายเต็มจอและเปิดโหมดกันจอดับ</p>
    <script>
    var noSleep = new NoSleep();
    var isWakeLockEnabled = false;
    var statusText = document.getElementById('status-text');
    var imgElement = document.getElementById('video-feed');
    function enableFeatures() {
        if (!isWakeLockEnabled) {
            noSleep.enable();
            isWakeLockEnabled = true;
            statusText.innerHTML = "แตะที่ภาพเพื่อสลับโหมด | ☀️ โหมดกันจอดับ: <b>ทำงานแล้ว (NoSleep)</b>";
        }
        var isFullscreen = document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement || document.msFullscreenElement;
        if (!isFullscreen) {
            if (imgElement.requestFullscreen) { imgElement.requestFullscreen(); }
            else if (imgElement.webkitRequestFullscreen) { imgElement.webkitRequestFullscreen(); }
            else if (imgElement.msRequestFullscreen) { imgElement.msRequestFullscreen(); }
        } else {
            if (document.exitFullscreen) { document.exitFullscreen(); }
            else if (document.webkitExitFullscreen) { document.webkitExitFullscreen(); }
            else if (document.msExitFullscreen) { document.msExitFullscreen(); }
        }
    }
    </script>
    </body>
    </html>
    """
    return render_template_string(html)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# ==========================================
# 🧠 ระบบจัดการ InsightFace และฐานข้อมูลใบหน้า
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
FACE_DB_PATH = BASE_DIR / "face_database.pkl"
if not FACE_DB_PATH.exists() and Path("/home/arm/hailo-project/face_database.pkl").exists():
    FACE_DB_PATH = Path("/home/arm/hailo-project/face_database.pkl")
INSIGHTFACE_MODELS_DIR = "/home/arm/ISF/insightface_models"
SIMILARITY_THRESHOLD = 0.42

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
                mean_emb = data.get("mean_embedding")
                if mean_emb is not None:
                    sim = float(np.dot(target_emb, mean_emb))
                    if sim > best_score:
                        best_score = sim
                        if sim >= SIMILARITY_THRESHOLD:
                            best_name = name

            return best_name, best_score

# ==========================================
# ⚡ Asynchronous Face Recognition Worker Thread (Ultra-Fast Head-Crop Mode)
# ==========================================
face_task_queue = queue.Queue(maxsize=1)
# {tid: {'status': 'PASS'/'UNKNOWN'/'SCANNING', 'name': str, 'score': float, 'rel_box': [rx1,ry1,rx2,ry2], 'rel_fcx': float, 'rel_fcy': float, 'last_check': float}}
track_face_results = {}
face_results_lock = threading.Lock()

def face_worker_thread(db_manager):
    if not HAVE_INSIGHTFACE:
        return

    print("🚀 [Face Worker] กำลังโหลดโมเดล InsightFace (buffalo_l)...")
    try:
        app_face = FaceAnalysis(name='buffalo_l', root=INSIGHTFACE_MODELS_DIR, providers=['CPUExecutionProvider'])
        # det_size=(224, 224) บนภาพ Head ROI ครอปเฉพาะศีรษะ ทำงานเร็วระดับ ~50-60ms!
        app_face.prepare(ctx_id=0, det_size=(224, 224))
        print("✅ [Face Worker] โมเดล InsightFace (Ultra-Fast 60ms) พร้อมทำงานเบื้องหลัง!")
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

            for tid, person_box in candidates:
                px1, py1, px2, py2 = person_box
                pw = px2 - px1
                ph = py2 - py1

                if pw < 30 or ph < 40:
                    continue

                # ⚡ ครอปเฉพาะบริเวณศีรษะ (ศีรษะอยู่บริเวณช่วงบน 40% ของความสูงคน)
                head_x1 = max(0, px1 - int(pw * 0.10))
                head_y1 = max(0, py1 - int(ph * 0.10))
                head_x2 = min(frame_w, px2 + int(pw * 0.10))
                head_y2 = min(frame_h, py1 + int(ph * 0.45))

                head_roi = frame_input[head_y1:head_y2, head_x1:head_x2]
                if head_roi.size == 0 or head_roi.shape[0] < 20 or head_roi.shape[1] < 20:
                    continue

                # รันสแกนใบหน้าเฉพาะในบริเวณศีรษะ (รวดเร็วมาก ไร้สัญญาณรบกวนจากผนัง)
                detected_faces = app_face.get(head_roi)

                if len(detected_faces) > 0:
                    # เลือกใบหน้าที่เด่นชัดที่สุดในศีรษะ
                    best_face = max(detected_faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                    if best_face.embedding is not None:
                        name, score = db_manager.recognize(best_face.embedding)
                        status = "PASS" if name != "Unknown" else "UNKNOWN"

                        # คำนวณพิกัดสัมพัทธ์ (Relative Offset) เทียบกับ Bounding Box ของคน
                        l_fx1, l_fy1, l_fx2, l_fy2 = [int(v) for v in best_face.bbox]
                        g_fx1 = head_x1 + l_fx1
                        g_fy1 = head_y1 + l_fy1
                        g_fx2 = head_x1 + l_fx2
                        g_fy2 = head_y1 + l_fy2

                        rel_fcx = ((g_fx1 + g_fx2) / 2.0 - px1) / max(1.0, float(pw))
                        rel_fcy = ((g_fy1 + g_fy2) / 2.0 - py1) / max(1.0, float(ph))

                        with face_results_lock:
                            track_face_results[tid] = {
                                'status': status,
                                'name': name,
                                'score': score,
                                'rel_fcx': rel_fcx,
                                'rel_fcy': rel_fcy,
                                'rel_box': [
                                    (g_fx1 - px1) / max(1.0, float(pw)),
                                    (g_fy1 - py1) / max(1.0, float(ph)),
                                    (g_fx2 - px1) / max(1.0, float(pw)),
                                    (g_fy2 - py1) / max(1.0, float(ph))
                                ],
                                'last_check': time.time(),
                                'found_face': True
                            }
                else:
                    # หากตรวจไม่พบใบหน้าในมุมนี้ (เช่น ก้มหน้า หรือหันข้าง)
                    with face_results_lock:
                        if tid in track_face_results:
                            track_face_results[tid]['last_check'] = time.time()
                        else:
                            track_face_results[tid] = {
                                'status': 'SCANNING',
                                'name': 'Scanning...',
                                'score': 0.0,
                                'rel_fcx': 0.5,
                                'rel_fcy': 0.16,
                                'rel_box': None,
                                'last_check': time.time(),
                                'found_face': False
                            }

        except Exception as e:
            print(f"⚠️ [Face Worker Error]: {e}")
        finally:
            face_task_queue.task_done()

# ==========================================
# 🎨 ฟังก์ชันสกัดเอกลักษณ์ลำตัว (Color Hist)
# ==========================================
def get_color_hist(frame, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, x1 + int(bw * 0.2))
    y1 = max(0, y1 + int(bh * 0.2))
    x2 = min(w, x2 - int(bw * 0.2))
    y2 = min(h, y2 - int(bh * 0.4))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

# ==========================================
# 🧠 คลาส ID Tracker
# ==========================================
class SortLiteReID:
    def __init__(self):
        self.next_id = 1
        self.tracks = {}
        self.max_lost = 15

    def update(self, boxes, frame, locked_tid=None):
        updated_tracks = {}
        unmatched_boxes = boxes.copy()
        box_hists = [get_color_hist(frame, b) for b in unmatched_boxes]
        tids = list(self.tracks.keys())
        if locked_tid is not None and locked_tid in tids:
            tids.remove(locked_tid)
            tids.insert(0, locked_tid)

        for tid in tids:
            track = self.tracks[tid]
            best_score, best_idx = 0, -1
            for i, box in enumerate(unmatched_boxes):
                boxA, boxB = track['box'], box
                xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
                xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
                interArea = max(0, xB - xA) * max(0, yB - yA)
                iou = 0
                if interArea > 0:
                    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
                    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
                    iou = interArea / float(boxAArea + boxBArea - interArea)
                cxA, cyA = (boxA[0]+boxA[2])/2, (boxA[1]+boxA[3])/2
                cxB, cyB = (boxB[0]+boxB[2])/2, (boxB[1]+boxB[3])/2
                dist = np.sqrt((cxA-cxB)**2 + (cyA-cyB)**2)
                max_dist = 200.0
                dist_score = max(0, 1 - (dist / max_dist))
                hist_score = 0
                if track['hist'] is not None and box_hists[i] is not None:
                    hist_score = cv2.compareHist(track['hist'], box_hists[i], cv2.HISTCMP_CORREL)
                    hist_score = max(0, hist_score)
                total_score = (hist_score * 0.5) + (dist_score * 0.3) + (iou * 0.2)
                if total_score > best_score:
                    best_score, best_idx = total_score, i

            if best_score > 0.4:
                matched_box = unmatched_boxes[best_idx]
                new_hist = box_hists[best_idx]
                final_hist = track['hist']
                if iou > 0.6 and new_hist is not None and final_hist is not None:
                    final_hist = cv2.addWeighted(final_hist, 0.8, new_hist, 0.2, 0)
                elif final_hist is None:
                    final_hist = new_hist
                updated_tracks[tid] = {'box': matched_box, 'hist': final_hist, 'lost': 0}
                unmatched_boxes.pop(best_idx)
                box_hists.pop(best_idx)
            else:
                track['lost'] += 1
                if track['lost'] <= self.max_lost:
                    updated_tracks[tid] = track

        for i, box in enumerate(unmatched_boxes):
            updated_tracks[self.next_id] = {'box': box, 'hist': box_hists[i], 'lost': 0}
            self.next_id += 1
        self.tracks = updated_tracks
        return self.tracks

# ==========================================
# 🎯 Kalman Filter สำหรับล็อคตำแหน่งศีรษะ/ใบหน้า
# ==========================================
def create_kalman_filter():
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    # Damping Factor 0.90 บนความเร็ว ป้องกันการสะสมความเร็วเกินจริง
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 0.90, 0],
        [0, 0, 0, 0.90]
    ], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    return kf

def main():
    global global_frame, frame_lock, radio_command

    # 🚀 เปิด Thread สำหรับ Web Streaming
    print("🌐 Starting Web Stream on http://<RPi-IP>:5000")
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()

    # 📻 เปิด Thread สำหรับรอรับวิทยุ Meshtastic
    radio_thread = threading.Thread(target=meshtastic_thread_worker)
    radio_thread.daemon = True
    radio_thread.start()

    # 🧠 เปิด Asynchronous Face Recognition Worker Thread
    face_db_manager = FaceDatabaseManager()
    if HAVE_INSIGHTFACE:
        face_worker = threading.Thread(target=face_worker_thread, args=(face_db_manager,))
        face_worker.daemon = True
        face_worker.start()

    # 🎯 ตัวแปรสถานะระบบ
    manual_lock = False
    locked_target_id = None
    locked_color_profile = None

    # ⏱️ ตัวแปรสำหรับ Auto-Unlock
    locked_last_seen = 0.0
    TIMEOUT_SECONDS = 10.0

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
        usb_ports = glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*')
        usb_avail = [p for p in usb_ports if p != MESHTASTIC_PORT]
        if usb_avail:
            return usb_avail[0]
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
        ser.write(b'H')  # ส่งสัญญาณทักทาย STM32 (Buzzer Chime)
        print("✅ [STM32] เชื่อมต่อบอร์ดขับมอเตอร์สำเร็จ!")
    except Exception as e:
        print(f"⚠️ พอร์ต STM32 ยังไม่พร้อม ({e}) - บันทึกคำสั่งแต่ยังไม่ส่งจริง")

    kf = create_kalman_filter()
    id_tracker = SortLiteReID()
    kalman_initialized = False
    frames_lost = 0
    MAX_LOST_FRAMES = 15

    window_name = "Smart Re-ID Tracking [Keyboard + Radio Controlled]"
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

            # ตรวจจับขนาดหน้าจอมอนิเตอร์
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
                    # 🎨 แก้ไขเม็ดสีกล้องให้เป็นสีเนื้อธรรมชาติ 100% (แปลง RGB เป็น BGR สำหรับ OpenCV)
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

                    # Hailo-8L NPU Detection
                    resized_frame = cv2.resize(frame, (640, 640))
                    input_data = np.expand_dims(resized_frame, axis=0).astype(np.uint8)
                    infer_results = infer_pipeline.infer({input_stream_name: input_data})

                    detected_boxes = []
                    for output_name, output_data in infer_results.items():
                        if len(output_data) > 0 and len(output_data[0]) > 0:
                            for det in output_data[0][0]:
                                det = np.array(det, dtype=np.float32)
                                if len(det) >= 5:
                                    ymin, xmin, ymax, xmax, score = det[:5]
                                    if xmin == 0 and ymin == 0 and xmax == 0 and ymax == 0: continue
                                    if score > 0.50:
                                        if xmax > 2.0 or ymax > 2.0:
                                            xmin, ymin, xmax, ymax = xmin/640, ymin/640, xmax/640, ymax/640
                                        x1, y1 = max(0, int(xmin * w)), max(0, int(ymin * h))
                                        x2, y2 = min(w, int(xmax * w)), min(h, int(ymax * h))
                                        if (x2 - x1 < 25) or (y2 - y1 < 25): continue
                                        detected_boxes.append((x1, y1, x2, y2))

                    active_tracks = id_tracker.update(detected_boxes, frame, locked_target_id)
                    target_human = None

                    # ⚡ ส่งภาพเข้าตรวจสอบใบหน้า InsightFace แบบ Asynchronous (รวดเร็วฉับไว)
                    if HAVE_INSIGHTFACE and len(active_tracks) > 0:
                        candidates_to_check = []
                        for tid, track in active_tracks.items():
                            if track['lost'] == 0:
                                with face_results_lock:
                                    f_info = track_face_results.get(tid)
                                # ถ้ายังไม่เคยตรวจ หรือยังอยู่ในสถานะ SCANNING ให้ตรวจถี่ๆ ทุก 0.15 วินาที
                                if f_info is None or f_info.get('status') == 'SCANNING':
                                    need_check = (current_time - (f_info.get('last_check', 0) if f_info else 0) > 0.15)
                                else:
                                    # หากทราบสถานะแล้ว (PASS หรือ UNKNOWN) ตรวจซ้ำทุก 2.5 วินาที
                                    need_check = (current_time - f_info.get('last_check', 0) > 2.5)

                                if need_check:
                                    candidates_to_check.append((tid, track['box']))

                        if len(candidates_to_check) > 0 and face_task_queue.empty():
                            try:
                                face_task_queue.put_nowait((frame.copy(), candidates_to_check))
                            except queue.Full:
                                pass

                    # 🚨 ระบบ Auto-Lock คนนอกระบบ (UNKNOWN): ตรวจพบปุ๊บล็อคเป้าหมายติดตามทันที!
                    if not manual_lock:
                        for tid, track in active_tracks.items():
                            if track['lost'] == 0:
                                with face_results_lock:
                                    f_info = track_face_results.get(tid)
                                if f_info and f_info.get('status') == 'UNKNOWN':
                                    manual_lock = True
                                    locked_target_id = tid
                                    locked_color_profile = track['hist']
                                    kalman_initialized = False
                                    frames_lost = 0
                                    locked_last_seen = current_time
                                    print(f"🚨 [Security Auto-Lock] ตรวจพบคนนอกระบบ (ID: {tid}) -> ล็อคเป้าหมายติดตามทันที!")
                                    break

                    # 🎯 จัดการสถานะเป้าหมายที่ถูกล็อก
                    if manual_lock:
                        # หากเป้าหมายที่ล็อกอยู่ได้รับการยืนยันว่าเป็นคนในระบบ (PASS) ให้ปลดล็อกและหยุดรถทันที
                        if locked_target_id in active_tracks:
                            with face_results_lock:
                                lk_info = track_face_results.get(locked_target_id)
                            if lk_info and lk_info.get('status') == 'PASS':
                                manual_lock = False
                                locked_target_id = None
                                locked_color_profile = None
                                kalman_initialized = False
                                frames_lost = 0
                                if ser is not None:
                                    try: ser.write(b'S')
                                    except Exception: pass
                                print("✅ [Security Auto-Unlock] ยืนยันบุคคลในระบบ -> ปลดล็อกเป้าหมาย")

                    if manual_lock:
                        target_found = False
                        if locked_target_id in active_tracks and active_tracks[locked_target_id]['lost'] < 5:
                            target_human = active_tracks[locked_target_id]['box']
                            target_found = True
                            locked_last_seen = current_time
                            if active_tracks[locked_target_id]['hist'] is not None and locked_color_profile is not None:
                                locked_color_profile = cv2.addWeighted(locked_color_profile, 0.95, active_tracks[locked_target_id]['hist'], 0.05, 0)
                        else:
                            best_match_score = 0
                            best_match_tid = None
                            for tid, track in active_tracks.items():
                                if track['lost'] == 0 and track['hist'] is not None and locked_color_profile is not None:
                                    score = cv2.compareHist(locked_color_profile, track['hist'], cv2.HISTCMP_CORREL)
                                    if score > best_match_score:
                                        best_match_score = score
                                        best_match_tid = tid

                            if best_match_score > 0.75:
                                locked_target_id = best_match_tid
                                target_human = active_tracks[best_match_tid]['box']
                                target_found = True
                                locked_last_seen = current_time
                                kalman_initialized = False
                                frames_lost = 0

                        # ปลดล็อกอัตโนมัติเมื่อเป้าหมายหายไป
                        if not target_found and (current_time - locked_last_seen > TIMEOUT_SECONDS):
                            manual_lock = False
                            locked_target_id = None
                            locked_color_profile = None
                            kalman_initialized = False
                            frames_lost = 0
                            if ser is not None:
                                try: ser.write(b'S')
                                except Exception: pass
                            print("🔓 [Timeout Auto-Unlock] เป้าหมายออกจากพื้นที่แล้ว -> ปลดล็อคและหยุดนิ่ง")

                    # ==========================================
                    # 🖥️ วาดกรอบและแสดงผล INSIGHTFACE + TRACKING
                    # ==========================================
                    for tid, track in active_tracks.items():
                        if track['lost'] == 0:
                            x1, y1, x2, y2 = track['box']
                            pw = x2 - x1
                            ph = y2 - y1
                            is_this_locked = (manual_lock and tid == locked_target_id)

                            with face_results_lock:
                                f_info = track_face_results.get(tid)

                            f_status = f_info.get('status', 'SCANNING') if f_info else 'SCANNING'
                            f_name = f_info.get('name', '') if f_info else ''
                            f_score = f_info.get('score', 0.0) if f_info else 0.0

                            if f_status == 'PASS':
                                body_color = (0, 255, 0)       # 🟩 สีเขียว
                                tag_text = f"PASS: {f_name} ({f_score:.2f})"
                            elif f_status == 'UNKNOWN':
                                body_color = (0, 0, 255)       # 🟥 สีแดง
                                tag_text = f"UNKNOWN ({f_score:.2f})"
                            else:
                                body_color = (0, 215, 255)     # 🟨 สีเหลือง
                                tag_text = f"ID:{tid} [SCANNING...]"

                            if is_this_locked:
                                body_color = (0, 165, 255)     # 🟧 ส้ม

                            # 1. วาดกรอบลำตัว
                            line_thick = 3 if is_this_locked else 2
                            cv2.rectangle(frame, (x1, y1), (x2, y2), body_color, line_thick)

                            # 2. 👤 วาดกรอบใบหน้า/ศีรษะแบบเรียลไทม์ 100% (เกาะติดศีรษะไม่หลุดลอย)
                            if f_info and f_info.get('rel_box') is not None:
                                rx1, ry1, rx2, ry2 = f_info['rel_box']
                                fx1 = int(x1 + pw * rx1)
                                fy1 = int(y1 + ph * ry1)
                                fx2 = int(x1 + pw * rx2)
                                fy2 = int(y1 + ph * ry2)
                            else:
                                fx1 = int(x1 + pw * 0.25)
                                fy1 = y1
                                fx2 = int(x1 + pw * 0.75)
                                fy2 = y1 + int(ph * 0.25)

                            face_box_color = (0, 255, 0) if f_status == 'PASS' else ((0, 0, 255) if f_status == 'UNKNOWN' else (0, 215, 255))
                            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), face_box_color, 2)

                            # 3. วาดป้ายชื่อและสถานะ
                            tag_label = f"[LOCKED] {tag_text}" if is_this_locked else tag_text
                            ts, _ = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            tag_y1 = max(0, y1 - 25)
                            cv2.rectangle(frame, (x1, tag_y1), (x1 + ts[0] + 8, max(20, y1)), body_color, -1)
                            text_color = (0, 0, 0) if f_status == 'PASS' else (255, 255, 255)
                            cv2.putText(frame, tag_label, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

                    # ==========================================
                    # 🎯 KALMAN FILTER: ล็อคตำแหน่ง "ศีรษะ/ใบหน้าคน" แน่นหนา 100%
                    # ==========================================
                    target_aim_x, target_aim_y = None, None

                    if manual_lock:
                        if target_human is not None:
                            x1, y1, x2, y2 = target_human
                            bw = x2 - x1
                            bh = y2 - y1

                            with face_results_lock:
                                locked_f = track_face_results.get(locked_target_id)

                            if locked_f and 'rel_fcx' in locked_f:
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

                                # ล็อคเป้าเล็งให้อยู่บนศีรษะ/ใบหน้าคนแน่นอน 100% ไม่หลุดลอย
                                target_aim_x = max(x1, min(x2, k_x))
                                target_aim_y = max(y1, min(y1 + int(bh * 0.35), k_y))

                            frames_lost = 0

                            # 🎯 วาดเป้าเล็ง Crosshair บนศีรษะของเป้าหมายพอดีเป๊ะ
                            cv2.circle(frame, (target_aim_x, target_aim_y), 12, (0, 255, 255), 2)
                            cv2.circle(frame, (target_aim_x, target_aim_y), 3, (0, 0, 255), -1)
                            # เส้นเล็งจากกึ่งกลางจอไปยังศีรษะคน
                            cv2.line(frame, (screen_cx, screen_cy), (target_aim_x, target_aim_y), (0, 255, 255), 1)
                            offset_x = target_aim_x - screen_cx
                            offset_y = target_aim_y - screen_cy
                            cv2.putText(frame, f"HEAD LOCK dX:{offset_x:+d} dY:{offset_y:+d}", (target_aim_x + 15, target_aim_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                        else:
                            time_left = max(0, TIMEOUT_SECONDS - (current_time - locked_last_seen))
                            cv2.putText(frame, f"TARGET LOST! AUTO-UNLOCK IN {time_left:.1f}s", (screen_cx - 250, screen_cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            if kalman_initialized:
                                frames_lost += 1
                                if frames_lost > MAX_LOST_FRAMES:
                                    kalman_initialized = False

                    # ==========================================
                    # 🎮 INTEGRATED CONTROLS (ครบถ้วนเหมือนต้นฉบับ 100%)
                    # ==========================================
                    manual_cmd = None
                    active_radio_cmd = None

                    if radio_command:
                        active_radio_cmd = radio_command
                        radio_command = None

                    key = cv2.waitKeyEx(1)
                    if key == ord('q') or key == ord('Q'):
                        if ser is not None:
                            try: ser.write(b'S')
                            except Exception: pass
                        break

                    # 🖥️ ปุ่ม F11 หรือ M สลับโหมดขยายเต็มจอ
                    if key in [65480, 190, 200, ord('m'), ord('M')] or active_radio_cmd == 'FULLSCREEN':
                        is_fullscreen = not is_fullscreen
                        if is_fullscreen:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                            print("🖥️ [Screen] ขยายเต็มจอ (Fullscreen ON)")
                        else:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                            cv2.resizeWindow(window_name, 1280, 960)
                            print("🖥️ [Screen] ย่อหน้าต่าง (Windowed Mode)")

                    # 1. 🔍 ระบบซูมภาพ (PageUp / PageDown หรือสัญญาณซูมจากรีโมท)
                    if key == 65365 or active_radio_cmd == 'ZOOM_IN':
                        zoom_factor = min(zoom_factor + ZOOM_STEP, MAX_ZOOM)
                    elif key == 65366 or active_radio_cmd == 'ZOOM_OUT':
                        zoom_factor = max(zoom_factor - ZOOM_STEP, 1.0)

                    # เลื่อนจอขยับมุมมองแบบดิจิทัลตอนซูม
                    if zoom_factor > 1.0:
                        if key in [ord('i'), ord('I')]: zoom_cy -= PAN_SPEED
                        elif key in [ord('k'), ord('K')]: zoom_cy += PAN_SPEED
                        elif key in [ord('j'), ord('J')]: zoom_cx -= PAN_SPEED
                        elif key in [ord('l'), ord('L')]: zoom_cx += PAN_SPEED

                    # 2. 🎯 เปิด/ปิดโหมดเล็งเป้า (ปุ่ม F หรือ สัญญาณ TOGGLE_F)
                    if key in [ord('f'), ord('F')] or active_radio_cmd == 'TOGGLE_F':
                        selection_mode = not selection_mode
                        if selection_mode:
                            cursor_x, cursor_y = screen_cx, screen_cy

                    # 3. ⌨️ บังคับทิศทาง / เลื่อนเป้าเล็ง (W, A, S, D, ลูกศร)
                    if key in [65362, 82, ord('w'), ord('W')] or active_radio_cmd == 'W':
                        if selection_mode: cursor_y = max(0, cursor_y - CURSOR_SPEED)
                        else: manual_cmd = b'U'
                    elif key in [65364, 84, ord('s'), ord('S')] or active_radio_cmd == 'S':
                        if selection_mode: cursor_y = min(h, cursor_y + CURSOR_SPEED)
                        else: manual_cmd = b'D'
                    elif key in [65361, 81, ord('a'), ord('A')] or active_radio_cmd == 'A':
                        if selection_mode: cursor_x = max(0, cursor_x - CURSOR_SPEED)
                        else: manual_cmd = b'L'
                    elif key in [65363, 83, ord('d'), ord('D')] or active_radio_cmd == 'D':
                        if selection_mode: cursor_x = min(w, cursor_x + CURSOR_SPEED)
                        else: manual_cmd = b'R'
                    elif key in [32, ord('x'), ord('X')] or active_radio_cmd in ['STOP', 'S']:
                        # 🛑 ปุ่มหยุดรถทันที (Spacebar หรือ X หรือคำสั่งวิทยุ STOP)
                        if not selection_mode: manual_cmd = b'S'
                    elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
                        # ⚡ ปรับระดับความเร็วมอเตอร์ STM32 (1 = ช้าสุด, 6 = เร็วสุด)
                        if ser is not None:
                            try:
                                ser.write(chr(key).encode())
                                print(f"⚡ [Speed] ปรับความเร็วมอเตอร์ STM32 เป็นระดับ {chr(key)}")
                            except Exception:
                                pass

                    # 4. 🎯 การกดยืนยันล็อกเป้าตรงพิกัดตัวเล็ง (ปุ่ม Enter หรือ สัญญาณ ENTER)
                    if selection_mode and (key in [13, 10] or active_radio_cmd == 'ENTER'):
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
                                    break

                    # 5. 🌟 ระบบ TOGGLE AUTO-LOCK (ปุ่ม Caps Lock / ปุ่ม C / สัญญาณ TOGGLE_CAPS)
                    is_toggle_lock_triggered = False
                    if key in [20, 65509, 272, ord('c'), ord('C')] or active_radio_cmd == 'TOGGLE_CAPS':
                        is_toggle_lock_triggered = True

                    if is_toggle_lock_triggered:
                        if manual_lock:
                            manual_lock = False
                            locked_target_id = None
                            locked_color_profile = None
                            kalman_initialized = False
                            frames_lost = 0
                            if ser is not None:
                                try: ser.write(b'S')
                                except Exception: pass
                            print("🔓 [Toggle] ปลดล็อกเป้าหมายแล้ว")
                        else:
                            best_dist = float('inf')
                            best_tid = None
                            for tid, track in active_tracks.items():
                                if track['lost'] == 0:
                                    x1, y1, x2, y2 = track['box']
                                    cx, cy = (x1+x2)/2, (y1+y2)/2
                                    dist = (cx - screen_cx)**2 + (cy - screen_cy)**2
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
                                print(f"🎯 [Toggle Auto-Lock] ล็อก ID: {best_tid}")

                    elif active_radio_cmd == 'LOCK':
                        best_dist = float('inf')
                        best_tid = None
                        for tid, track in active_tracks.items():
                            if track['lost'] == 0:
                                x1, y1, x2, y2 = track['box']
                                cx, cy = (x1+x2)/2, (y1+y2)/2
                                dist = (cx - screen_cx)**2 + (cy - screen_cy)**2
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
                    elif active_radio_cmd == 'UNLOCK':
                        manual_lock = False
                        locked_target_id = None
                        locked_color_profile = None
                        if ser is not None:
                            try: ser.write(b'S')
                            except Exception: pass

                    # ==========================================
                    # 🖥️ การวาด UI และ การส่งสัญญาณควบคุมไปฮาร์ดแวร์
                    # ==========================================
                    if selection_mode:
                        cv2.line(frame, (cursor_x - 20, cursor_y), (cursor_x + 20, cursor_y), (255, 255, 255), 2)
                        cv2.line(frame, (cursor_x, cursor_y - 20), (cursor_x, cursor_y + 20), (255, 255, 255), 2)
                        cv2.circle(frame, (cursor_x, cursor_y), 4, (0, 0, 255), -1)
                        cv2.putText(frame, "TARGET SELECTION MODE [Press 'Enter' to Toggle Lock]", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    else:
                        status_text = f"LOCKED ON ID:{locked_target_id}" if manual_lock else "FREE MODE [Press 'F' to Select]"
                        status_color = (0, 165, 255) if manual_lock else (0, 255, 0)
                        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                        
                        # วาดเป้าเล็ง Crosshair กึ่งกลางจอ (+) แบบเรียบร้อย พร้อมกรอบ Deadzone
                        cv2.line(frame, (screen_cx - 10, screen_cy), (screen_cx + 10, screen_cy), (0, 255, 0), 1)
                        cv2.line(frame, (screen_cx, screen_cy - 10), (screen_cx, screen_cy + 10), (0, 255, 0), 1)
                        cv2.circle(frame, (screen_cx, screen_cy), 2, (0, 255, 0), -1)
                        cv2.rectangle(frame, (screen_cx - 65, screen_cy - 50), (screen_cx + 65, screen_cy + 50), (60, 60, 60), 1)

                    if not selection_mode:
                        if manual_cmd is not None:
                            if ser is not None:
                                try:
                                    ser.write(manual_cmd)
                                    last_cmd_time = current_time
                                except Exception as e:
                                    print(f"⚠️ [Serial Write Error]: {e}")
                        elif manual_lock:
                            if target_human is not None and target_aim_x is not None and frames_lost <= MAX_LOST_FRAMES:
                                if current_time - last_cmd_time > CMD_COOLDOWN:
                                    DEADZONE_X = 65
                                    DEADZONE_Y = 50
                                    auto_cmd = None

                                    dx = target_aim_x - screen_cx
                                    dy = target_aim_y - screen_cy

                                    need_pan = abs(dx) > DEADZONE_X
                                    need_tilt = abs(dy) > DEADZONE_Y

                                    # 🎯 ระบบเล็งเป้าหมาย Pan & Tilt 2 แกนเข้าหากึ่งกลางจอ
                                    if need_pan and need_tilt:
                                        # ปรับแกนที่คลาดเคลื่อนมากกว่าก่อนเพื่อความนุ่มนวล
                                        if abs(dx) >= abs(dy):
                                            auto_cmd = b'L' if dx < 0 else b'R'
                                        else:
                                            auto_cmd = b'U' if dy < 0 else b'D'
                                    elif need_pan:
                                        auto_cmd = b'L' if dx < 0 else b'R'
                                    elif need_tilt:
                                        auto_cmd = b'U' if dy < 0 else b'D'
                                    else:
                                        # เป้าหมายอยู่กึ่งกลางทั้งแนวนอนและแนวตั้งแล้ว -> สั่งหยุดกล้อง
                                        auto_cmd = b'S'

                                    if auto_cmd:
                                        try:
                                            ser.write(auto_cmd)
                                            last_cmd_time = current_time
                                        except Exception as e:
                                            print(f"⚠️ [Auto Tracking Serial Error]: {e}")
                            else:
                                # 🛑 กรณีเป้าหมายหายหรือหลุดเฟรม: สั่งหยุดมอเตอร์ทันที ป้องกันกล้องหมุนหนีเตลิด!
                                if ser is not None and (current_time - last_cmd_time > 0.08):
                                    try:
                                        ser.write(b'S')
                                        last_cmd_time = current_time
                                    except Exception:
                                        pass

                    with frame_lock:
                        global_frame = frame.copy()

                    # 🖥️ แสดงผลเต็มจอ 100% ไร้ขอบสีเทา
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
