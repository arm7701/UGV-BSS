import sys
import cv2
import numpy as np
import serial
import time
import threading
from flask import Flask, Response, render_template_string
from picamera2 import Picamera2
import os
import ctypes

for _lib in ["/home/arm/.local/lib/libhailort.so.4.23.0", "/usr/lib/libhailort.so.4.23.0"]:
    if os.path.exists(_lib):
        ctypes.CDLL(_lib)
        break

from hailo_platform import (
    VDevice, HEF, InferVStreams, ConfigureParams,
    HailoStreamInterface, InputVStreamParams, OutputVStreamParams, FormatType
)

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
        <title>Smart Tracker Live Stream</title>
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
        <h2>🎯 RPi AI Tracking</h2>
        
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
# 🎨 ฟังก์ชันสกัดเอกลักษณ์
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

def create_kalman_filter():
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
    return kf

def main():
    global global_frame, frame_lock

    # 🚀 เปิด Thread สำหรับ Web Streaming
    print("🌐 Starting Web Stream on http://<RPi-IP>:5000")
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()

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

    arduino_port = '/dev/ttyACM1'
    baud_rate = 115200
    ser = None
    
    print("🔌 กำลังเชื่อมต่อ ESP32-S3...")
    try:
        ser = serial.Serial(arduino_port, baud_rate, timeout=0.1)
        time.sleep(2)
        ser.write(b'H')
    except Exception as e:
        print(f"⚠️ พอร์ต Serial มีปัญหา ({e})")

    kf = create_kalman_filter()
    id_tracker = SortLiteReID() 
    kalman_initialized = False
    frames_lost = 0 
    MAX_LOST_FRAMES = 15 

    window_name = "Smart Re-ID Tracking [Keyboard Controlled]"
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
        except Exception as e:
            print(f"❌ เปิดกล้องไม่สำเร็จ: {e}")
            return

        with network_group.activate(network_group_params):
            input_vstream_params = InputVStreamParams.make_from_network_group(network_group)
            output_vstream_params = OutputVStreamParams.make_from_network_group(network_group, format_type=FormatType.FLOAT32)
            input_stream_name = network_group.get_input_stream_infos()[0].name
            
            last_cmd_time = time.time() 
            CMD_COOLDOWN = 0.15         
            
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
            cv2.resizeWindow(window_name, 1280, 960)
            
            with InferVStreams(network_group, input_vstream_params, output_vstream_params) as infer_pipeline:
                while True:
                    current_time = time.time()
                    
                    try:
                        frame = picam2.capture_array()
                    except RuntimeError:
                        break
                    
                    frame = cv2.flip(frame, -1)
                    orig_h, orig_w = frame.shape[:2]
                    
                    # ตั้งค่าตำแหน่งกึ่งกลางเริ่มต้นของระบบซูม
                    if zoom_cx is None or zoom_cy is None:
                        zoom_cx, zoom_cy = orig_w // 2, orig_h // 2

                    # ==========================================
                    # 🔍 1. ประมวลผลการซูมและการเลื่อนจอ (Digital Zoom & Pan)
                    # ==========================================
                    if zoom_factor > 1.0:
                        new_w = int(orig_w / zoom_factor)
                        new_h = int(orig_h / zoom_factor)
                        
                        # คำนวณขอบเขตการครอปภาพโดยอิงจากจุดโฟกัส (zoom_cx, zoom_cy)
                        x1 = zoom_cx - (new_w // 2)
                        y1 = zoom_cy - (new_h // 2)
                        
                        # ล็อกขอบเขตไม่ให้ครอปหลุดขอบภาพจริง
                        x1 = max(0, min(orig_w - new_w, x1))
                        y1 = max(0, min(orig_h - new_h, y1))
                        x2 = x1 + new_w
                        y2 = y1 + new_h
                        
                        # อัปเดตจุดกึ่งกลางให้แม่นยำหลังจากการชนขอบ
                        zoom_cx = x1 + (new_w // 2)
                        zoom_cy = y1 + (new_h // 2)
                        
                        cropped_frame = frame[y1:y2, x1:x2]
                        frame = cv2.resize(cropped_frame, (orig_w, orig_h))
                        
                        # แสดงผล UI การซูมบนหน้าจอ
                        cv2.putText(frame, f"ZOOM: {zoom_factor:.1f}X", (orig_w - 160, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.putText(frame, f"PAN: {zoom_cx},{zoom_cy}", (orig_w - 160, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    else:
                        # ถ้าไม่ซูม ให้รีเซ็ตจุดโฟกัสกลับมาตรงกลางจอเสมอ
                        zoom_cx, zoom_cy = orig_w // 2, orig_h // 2
                    # ==========================================

                    h, w = frame.shape[:2]
                    screen_cx, screen_cy = w // 2, h // 2

                    resized_frame = cv2.resize(frame, (640, 640))
                    input_data = np.expand_dims(resized_frame, axis=0).astype(np.uint8)
                    infer_results = infer_pipeline.infer({input_stream_name: input_data})
                    
                    predicted_pt = None
                    if manual_lock and kalman_initialized and not selection_mode:
                        try:
                            pred_state = kf.predict()
                            predicted_pt = (int(pred_state[0, 0]), int(pred_state[1, 0]))
                        except cv2.error:
                            kalman_initialized = False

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
                                
                        if not target_found and (current_time - locked_last_seen > TIMEOUT_SECONDS):
                            manual_lock = False
                            locked_target_id = None
                            locked_color_profile = None
                            kalman_initialized = False
                            frames_lost = 0

                    for tid, track in active_tracks.items():
                        if track['lost'] == 0:
                            if manual_lock and tid == locked_target_id:
                                continue 
                            x1, y1, x2, y2 = track['box']
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, f"ID:{tid}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if manual_lock:
                        if target_human is not None:
                            x1, y1, x2, y2 = target_human
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 3) 
                            cv2.putText(frame, f"LOCKED ID:{locked_target_id}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                            
                            actual_cx = (x1 + x2) // 2
                            actual_cy = (y1 + y2) // 2
                            measurement = np.array([[actual_cx], [actual_cy]], dtype=np.float32)
                            
                            if not kalman_initialized:
                                kf.statePre = np.array([[actual_cx], [actual_cy], [0], [0]], dtype=np.float32)
                                kf.statePost = np.array([[actual_cx], [actual_cy], [0], [0]], dtype=np.float32)
                                kalman_initialized = True
                                predicted_pt = (actual_cx, actual_cy)
                            else:
                                corrected_state = kf.correct(measurement)
                                predicted_pt = (int(corrected_state[0, 0]), int(corrected_state[1, 0]))
                                
                            frames_lost = 0
                            cv2.circle(frame, (actual_cx, actual_cy), 5, (0, 0, 255), -1)
                        else:
                            time_left = max(0, TIMEOUT_SECONDS - (current_time - locked_last_seen))
                            cv2.putText(frame, f"TARGET LOST! AUTO-UNLOCK IN {time_left:.1f}s", (screen_cx - 250, screen_cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            
                            if kalman_initialized:
                                frames_lost += 1
                                if frames_lost > MAX_LOST_FRAMES:
                                    kalman_initialized = False

                    # ==========================================
                    # 🎮 2. การตรวจจับคีย์บอร์ด (Key Handler)
                    # ==========================================
                    key = cv2.waitKeyEx(1)
                    if key == ord('q'):
                        break
                    
                    # 🛠️ ปุ่มซูมเข้า/ออก (Page Up = 65365, Page Down = 65366)
                    if key == 65365:  
                        zoom_factor = min(zoom_factor + ZOOM_STEP, MAX_ZOOM)
                    elif key == 65366:  
                        zoom_factor = max(zoom_factor - ZOOM_STEP, 1.0)
                        
                    # 🗺️ ปุ่มเลื่อนจอซูมดิจิทัล I, K, J, L (ทำงานเฉพาะตอนซูมเท่านั้น)
                    if zoom_factor > 1.0:
                        if key == ord('i') or key == ord('I'):    zoom_cy -= PAN_SPEED
                        elif key == ord('k') or key == ord('K'):  zoom_cy += PAN_SPEED
                        elif key == ord('j') or key == ord('J'):  zoom_cx -= PAN_SPEED
                        elif key == ord('l') or key == ord('L'):  zoom_cx += PAN_SPEED

                    if key == ord('f') or key == ord('F'):
                        selection_mode = not selection_mode
                        if selection_mode:
                            cursor_x, cursor_y = screen_cx, screen_cy 

                    manual_cmd = None
                    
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
                    
                    if selection_mode and key in [13, 10]: 
                        for tid, track in active_tracks.items():
                            if track['lost'] == 0:
                                x1, y1, x2, y2 = track['box']
                                if x1 <= cursor_x <= x2 and y1 <= cursor_y <= y2:
                                    if manual_lock and locked_target_id == tid:
                                        manual_lock = False
                                        locked_target_id = None
                                        locked_color_profile = None
                                    else:
                                        manual_lock = True
                                        locked_target_id = tid
                                        locked_color_profile = track['hist']
                                        kalman_initialized = False
                                        frames_lost = 0
                                        locked_last_seen = current_time 
                                    break 

                    if selection_mode:
                        cv2.line(frame, (cursor_x - 20, cursor_y), (cursor_x + 20, cursor_y), (255, 255, 255), 2)
                        cv2.line(frame, (cursor_x, cursor_y - 20), (cursor_x, cursor_y + 20), (255, 255, 255), 2)
                        cv2.circle(frame, (cursor_x, cursor_y), 4, (0, 0, 255), -1)
                        cv2.putText(frame, "TARGET SELECTION MODE [Press 'Enter' to Toggle Lock]", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.putText(frame, "[Press 'F' to Exit Mode]", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                        
                        overlay = frame.copy()
                        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
                        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                    else:
                        status_text = f"LOCKED ON ID:{locked_target_id}" if manual_lock else "FREE MODE [Press 'F' to Select Target]"
                        status_color = (0, 165, 255) if manual_lock else (0, 255, 0)
                        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                        cv2.circle(frame, (screen_cx, screen_cy), 5, (255, 0, 0), -1)

                    if not selection_mode:
                        if manual_cmd is not None:
                            if ser is not None:
                                ser.write(manual_cmd)
                                last_cmd_time = current_time
                        elif manual_lock and kalman_initialized and predicted_pt is not None and target_human is not None:
                            pred_x, pred_y = predicted_pt
                            cv2.circle(frame, (pred_x, pred_y), 8, (0, 255, 255), 2)
                            cv2.line(frame, (screen_cx, screen_cy), (pred_x, pred_y), (0, 255, 255), 1)

                            if ser is not None and frames_lost <= MAX_LOST_FRAMES:
                                if current_time - last_cmd_time > CMD_COOLDOWN:
                                    moved = False
                                    DEADZONE = 70 
                                    
                                    if pred_x < screen_cx - DEADZONE: ser.write(b'L'); moved = True
                                    elif pred_x > screen_cx + DEADZONE: ser.write(b'R'); moved = True
                                    if pred_y < screen_cy - DEADZONE: ser.write(b'U'); moved = True
                                    elif pred_y > screen_cy + DEADZONE: ser.write(b'D'); moved = True
                                    
                                    if moved:
                                        last_cmd_time = current_time

                    with frame_lock:
                        global_frame = frame.copy()

                    cv2.imshow(window_name, frame)

        # เคลียร์ระบบให้เรียบร้อย ลดปัญหา Warning กวนใจตอนจบโปรแกรม
        picam2.stop()
        picam2.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        if ser is not None:
            ser.close()

if __name__ == "__main__":
    main()