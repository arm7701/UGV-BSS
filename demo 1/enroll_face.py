#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
โปรแกรมลงทะเบียนใบหน้า (Face Enrollment Manager) - Standalone Tool
รองรับทั้ง Web UI (ผ่านเบราว์เซอร์) และ Command Line / Desktop GUI
สำหรับระบบ AI Smart Tracking บน Raspberry Pi 5
=============================================================================
วิธีใช้งาน:
  1. โหมดหน้าเว็บ Web UI (แนะนำที่สุด ใช้งานผ่านมือถือ/คอมพิวเตอร์):
     python3 enroll_face.py --mode web --port 5001

  2. โหมดเปิดกล้องบนหน้าจอ Desktop (OpenCV Preview):
     python3 enroll_face.py --mode enroll --name "ชื่อบุคคล" --shots 10

  3. ดูรายชื่อบุคคลในระบบ (CLI):
     python3 enroll_face.py --mode list

  4. ลบรายชื่อบุคคล (CLI):
     python3 enroll_face.py --mode delete --name "ชื่อบุคคล"

  5. นำเข้าจากไฟล์รูปภาพ (CLI):
     python3 enroll_face.py --mode import --name "ชื่อบุคคล" --image "path/to/photo.jpg"
=============================================================================
"""

import os
import sys
from pathlib import Path

# ตรวจสอบและเพิ่ม Path สำหรับ InsightFace และ ONNX Runtime
ISF_PATHS = [
    '/home/arm/ISF/insightface-src/python-package',
    '/home/arm/ISF/venv/lib/python3.13/site-packages'
]
for p in ISF_PATHS:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

import time
import pickle
import threading
import argparse
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, Response, render_template_string, request, jsonify

try:
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align
except ImportError as e:
    print(f"❌ ไม่สามารถโหลดโมดูล InsightFace ได้: {e}")
    print("กรุณาตรวจสอบว่าติดตั้ง InsightFace และ ONNX Runtime แล้ว หรือรันผ่าน: /home/arm/ISF/venv/bin/python3 enroll_face.py")
    sys.exit(1)

DEFAULT_DB_PATH = Path("/home/arm/hailo-project/face_database.pkl")
DEFAULT_MODELS_DIR = "/home/arm/ISF/insightface_models"
DATASET_DIR = Path("/home/arm/hailo-project/datasets")

# ==========================================
# คลาสจัดการกล้องแบบ Threaded Stream
# ==========================================
class CameraStream:
    def __init__(self, width=640, height=480, rotation=180):
        self.width = width
        self.height = height
        self.rotation = int(rotation)
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.use_picam2 = False
        self.picam2 = None
        self.cap = None

        try:
            from picamera2 import Picamera2
            self.picam2 = Picamera2()
            config = self.picam2.create_video_configuration(
                main={"size": (self.width, self.height), "format": "BGR888"}
            )
            self.picam2.configure(config)
            self.picam2.start()
            self.use_picam2 = True
            print(f"✅ เริ่มต้นกล้อง Picamera2 สำเร็จ! (หมุนภาพ: {self.rotation}°)")
        except Exception as e:
            print(f"⚠️ ไม่สามารถเปิด Picamera2 ได้ ({e}) กำลังลองใช้ OpenCV VideoCapture...")
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if not self.cap.isOpened():
                print("❌ ไม่พบอุปกรณ์กล้อง!")
            else:
                print(f"✅ เริ่มต้นกล้อง OpenCV สำเร็จ! (หมุนภาพ: {self.rotation}°)")

        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        time.sleep(1.0)

    def _update(self):
        while self.running:
            raw = None
            if self.use_picam2 and self.picam2:
                try:
                    raw = self.picam2.capture_array()
                except Exception:
                    pass
            elif self.cap and self.cap.isOpened():
                ret, raw = self.cap.read()
                if not ret:
                    raw = None

            if raw is not None:
                if self.rotation == 180:
                    raw = cv2.flip(raw, -1)
                elif self.rotation == 90:
                    raw = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
                elif self.rotation == 270:
                    raw = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)

                with self.lock:
                    self.frame = raw
            time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def release(self):
        self.running = False
        if self.picam2:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass

# ==========================================
# ระบบจัดการฐานข้อมูลใบหน้าและ InsightFace
# ==========================================
class FaceEnrollmentManager:
    def __init__(self, db_path=DEFAULT_DB_PATH, models_dir=DEFAULT_MODELS_DIR):
        self.db_path = Path(db_path)
        self.models_dir = models_dir
        self.db = self._load_db()
        self.app = None
        self.lock = threading.Lock()

    def _init_model(self):
        if self.app is None:
            print(f"🧠 กำลังโหลดโมเดล InsightFace (buffalo_l)...")
            self.app = FaceAnalysis(name='buffalo_l', root=self.models_dir, providers=['CPUExecutionProvider'])
            self.app.prepare(ctx_id=0, det_size=(320, 320))
            print("✅ โหลดโมเดล InsightFace เรียบร้อยแล้ว")

    def _load_db(self):
        if self.db_path.exists():
            try:
                with open(self.db_path, 'rb') as f:
                    data = pickle.load(f)
                    return data
            except Exception as e:
                print(f"⚠️ ไม่สามารถเปิดไฟล์ฐานข้อมูลเดิมได้ ({e}) - เริ่มสร้างฐานข้อมูลใหม่")
        return {}

    def _save_db(self):
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump(self.db, f)
            print(f"💾 บันทึกฐานข้อมูลลงใน '{self.db_path}' เรียบร้อยแล้ว")
            return True
        except Exception as e:
            print(f"❌ ไม่สามารถบันทึกฐานข้อมูลได้: {e}")
            return False

    def list_people(self):
        result = []
        for name, data in sorted(self.db.items()):
            result.append({
                "name": name,
                "samples": data.get("sample_count", len(data.get("embeddings", []))),
                "created_at": data.get("created_at", "-")
            })
        return result

    def print_list_people(self):
        print("\n" + "=" * 55)
        print("📋 รายชื่อบุคคลที่ลงทะเบียนในระบบ (Registered People)")
        print("=" * 55)
        if not self.db:
            print("  (ยังไม่มีข้อมูลบุคคลในระบบ)")
            print("=" * 55 + "\n")
            return

        print(f"{'ชื่อ (Name)':<20} | {'จำนวนตัวอย่าง':<15} | {'วันที่ลงทะเบียน'}")
        print("-" * 55)
        for p in self.list_people():
            print(f"{p['name']:<20} | {p['samples']:<15} | {p['created_at']}")
        print("=" * 55 + "\n")

    def delete_person(self, name):
        name = name.strip()
        with self.lock:
            if name in self.db:
                del self.db[name]
                self._save_db()

                # ลบโฟลเดอร์รูปภาพตัวอย่าง (ถ้ามี)
                person_dir = DATASET_DIR / name
                if person_dir.exists():
                    import shutil
                    shutil.rmtree(person_dir, ignore_errors=True)

                print(f"🗑️ ลบข้อมูลของ '{name}' ออกจากระบบเรียบร้อยแล้ว")
                return True
            else:
                print(f"❌ ไม่พบบุคคลชื่อ '{name}' ในฐานข้อมูล")
                return False

    def enroll_from_frames(self, name, frames):
        self._init_model()
        name = name.strip()
        if not name:
            return False, "ชื่อบุคคลต้องไม่ว่างเปล่า"

        embeddings = []
        person_dir = DATASET_DIR / name
        person_dir.mkdir(parents=True, exist_ok=True)

        for i, frame in enumerate(frames):
            faces = self.app.get(frame)
            if not faces:
                continue

            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            if face.embedding is not None:
                norm_emb = face.embedding / np.linalg.norm(face.embedding)
                embeddings.append(norm_emb)

                try:
                    aligned = face_align.norm_crop(frame, landmark=face.kps, image_size=112)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    save_path = person_dir / f"{timestamp}_{i}.jpg"
                    cv2.imwrite(str(save_path), aligned)
                except Exception:
                    pass

        if not embeddings:
            return False, "ไม่พบใบหน้าที่คมชัดเพียงพอในการลงทะเบียน"

        mean_emb = np.mean(embeddings, axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        with self.lock:
            if name not in self.db:
                self.db[name] = {
                    "embeddings": embeddings,
                    "mean_embedding": mean_emb,
                    "sample_count": len(embeddings),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            else:
                self.db[name]["embeddings"].extend(embeddings)
                all_embs = self.db[name]["embeddings"]
                new_mean = np.mean(all_embs, axis=0)
                self.db[name]["mean_embedding"] = new_mean / np.linalg.norm(new_mean)
                self.db[name]["sample_count"] = len(all_embs)
                self.db[name]["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            self._save_db()

        msg = f"ลงทะเบียน '{name}' สำเร็จ! (บันทึก {len(embeddings)} ภาพตัวอย่าง)"
        print(f"🎉 {msg}")
        return True, msg

    def import_from_image(self, name, image_path):
        self._init_model()
        if not os.path.exists(image_path):
            print(f"❌ ไม่พบไฟล์ภาพ: {image_path}")
            return False

        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ ไม่สามารถเปิดอ่านไฟล์ภาพ: {image_path}")
            return False

        success, msg = self.enroll_from_frames(name, [img])
        return success

    def enroll_from_desktop_camera(self, name, target_shots=30, rotation=180):
        self._init_model()
        camera = CameraStream(rotation=rotation)
        captured_frames = []
        window_name = f"Face Enrollment: {name} [SPACE = Capture, Q = Quit]"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 640, 480)

        print(f"\n👉 คำแนะนำ: บันทึกภาพ 30+ รูป โดยมองตรง หันซ้าย หันขวา ก้มและเงยหน้าเล็กน้อย")
        last_auto_capture = time.time()

        try:
            while len(captured_frames) < target_shots:
                frame = camera.get_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue

                display_frame = frame.copy()
                faces = self.app.get(frame)
                has_face = len(faces) > 0
                box_color = (0, 255, 0) if has_face else (0, 0, 255)

                for f in faces:
                    b = [int(v) for v in f.bbox]
                    cv2.rectangle(display_frame, (b[0], b[1]), (b[2], b[3]), box_color, 2)

                cur_count = len(captured_frames)
                if cur_count < 8:
                    stage_txt = "[1/4] มองตรงไปที่กล้อง (Face Forward)"
                elif cur_count < 16:
                    stage_txt = "[2/4] หันหน้าซ้ายเล็กน้อย (Turn Left)"
                elif cur_count < 24:
                    stage_txt = "[3/4] หันหน้าขวาเล็กน้อย (Turn Right)"
                else:
                    stage_txt = "[4/4] ก้มหรือเงยหน้าเล็กน้อย (Tilt Up/Down)"

                status_txt = f"Captured: {cur_count}/{target_shots}"
                cv2.putText(display_frame, status_txt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.putText(display_frame, stage_txt, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128), 2)
                hint_txt = "Press SPACE to save or wait auto-capture" if has_face else "Face not found! Please look at camera"
                cv2.putText(display_frame, hint_txt, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)

                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF

                if key in [ord('q'), ord('Q'), 27]:
                    print("🛑 ยกเลิกการลงทะเบียน")
                    break
                elif key == 32:  # Spacebar
                    if has_face:
                        captured_frames.append(frame.copy())
                        print(f"📸 บันทึกภาพที่ {len(captured_frames)}/{target_shots}")
                    else:
                        print("⚠️ ไม่พบใบหน้า กรุณาขยับหน้าให้ตรงกล้อง")

                # Auto capture ทุก 0.22 วินาทีเมื่อตรวจพบใบหน้า
                if has_face and (time.time() - last_auto_capture > 0.22) and len(captured_frames) < target_shots:
                    captured_frames.append(frame.copy())
                    last_auto_capture = time.time()
                    print(f"📸 [Auto] บันทึกภาพที่ {len(captured_frames)}/{target_shots} ({stage_txt})")

        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            camera.release()

        if len(captured_frames) > 0:
            success, msg = self.enroll_from_frames(name, captured_frames)
            return success
        return False

# ==========================================
# 🌐 Web UI Template & Server (Flask)
# ==========================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="th">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Face Enrollment Portal - ระบบลงทะเบียนใบหน้า</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
  <style>
    body { background-color: #0f172a; color: #f8fafc; font-family: system-ui, -apple-system, sans-serif; }
    .glass { background: rgba(30, 41, 59, 0.7); backdrop-filter: blur(12px); border: 1px solid rgba(255, 255, 255, 0.1); }
  </style>
</head>
<body class="min-h-screen p-4 md:p-8">
  <div class="max-w-6xl mx-auto">
    
    <!-- Header -->
    <header class="flex flex-col md:flex-row justify-between items-center mb-8 pb-6 border-b border-slate-700/60 gap-4">
      <div>
        <h1 class="text-3xl font-extrabold tracking-tight bg-gradient-to-r from-blue-400 via-indigo-300 to-purple-400 bg-clip-text text-transparent flex items-center gap-3">
          <i class="fa-solid fa-id-card text-blue-400"></i> Face Enrollment Portal
        </h1>
        <p class="text-slate-400 text-sm mt-1">ระบบลงทะเบียนใบหน้าสำหรับหุ่นยนต์ติดตามเป้าหมาย (InsightFace ArcFace)</p>
      </div>
      <div class="flex items-center gap-3">
        <span class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
          <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span> เชื่อมต่อฐานข้อมูลหลักแล้ว
        </span>
      </div>
    </header>

    <!-- Main Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-8">
      
      <!-- Video Live Feed (7 cols) -->
      <div class="lg:col-span-7 flex flex-col gap-4">
        <div class="glass rounded-2xl overflow-hidden shadow-2xl relative border border-slate-700/80">
          <div class="p-4 bg-slate-800/80 border-b border-slate-700 flex justify-between items-center">
            <span class="font-semibold text-sm flex items-center gap-2 text-slate-200">
              <i class="fa-solid fa-video text-rose-400"></i> กล้องสด (Live Camera Preview)
            </span>
            <span class="text-xs font-mono bg-slate-900 px-2 py-1 rounded text-slate-300 border border-slate-700">640x480</span>
          </div>
          
          <div class="relative bg-black aspect-video flex items-center justify-center">
            <img src="/video_feed" class="w-full h-full object-contain" alt="Live Camera Feed">
          </div>

          <div class="p-3 bg-slate-800/40 text-xs text-slate-400 flex justify-between items-center">
            <span><i class="fa-solid fa-info-circle text-blue-400"></i> กรอบเขียว = ใบหน้าพร้อมลงทะเบียน</span>
            <span>หมุนภาพ: 180° (กลับหัวอัตโนมัติ)</span>
          </div>
        </div>
      </div>

      <!-- Enrollment & Database Column (5 cols) -->
      <div class="lg:col-span-5 flex flex-col gap-6">
        
        <!-- Registration Form Card -->
        <div class="glass rounded-2xl p-6 shadow-xl border border-slate-700/80">
          <h2 class="text-lg font-bold text-slate-100 mb-4 flex items-center gap-2">
            <i class="fa-solid fa-user-plus text-indigo-400"></i> ลงทะเบียนบุคคลใหม่
          </h2>
          
          <div class="space-y-4">
            <div>
              <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">ชื่อบุคคล (Name / ID)</label>
              <input type="text" id="personName" placeholder="เช่น Somchai หรือ Arm" class="w-full bg-slate-900/90 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition">
            </div>

            <div>
              <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">จำนวนรูปตัวอย่างที่ส่องกล้อง</label>
              <select id="sampleCount" class="w-full bg-slate-900/90 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-indigo-500 transition">
                <option value="20">20 รูป (รวดเร็ว)</option>
                <option value="30" selected>30 รูป (แนะนำ - หมุนหน้า ซ้าย/ขวา/ก้ม/เงย)</option>
                <option value="40">40 รูป (ครอบคลุมรอบทิศทาง)</option>
                <option value="50">50 รูป (แม่นยำสูงสุดระดับโปร)</option>
              </select>
            </div>

            <button onclick="enrollFace()" id="btnEnroll" class="w-full bg-gradient-to-r from-blue-600 via-indigo-600 to-purple-600 hover:from-blue-500 hover:to-purple-500 text-white font-semibold py-3 px-4 rounded-xl shadow-lg shadow-indigo-600/30 flex items-center justify-center gap-2 transition duration-200">
              <i class="fa-solid fa-camera"></i> ถ่ายภาพและบันทึกใบหน้า
            </button>

            <div id="enrollStatus" class="hidden text-sm p-3 rounded-xl"></div>
          </div>
        </div>

        <!-- Database List Card -->
        <div class="glass rounded-2xl p-6 shadow-xl border border-slate-700/80">
          <div class="flex justify-between items-center mb-4">
            <h2 class="text-lg font-bold text-slate-100 flex items-center gap-2">
              <i class="fa-solid fa-users text-emerald-400"></i> รายชื่อในระบบ (เชื่อมต่อหุ่นยนต์ทันที)
            </h2>
            <button onclick="fetchPeople()" class="text-xs text-slate-400 hover:text-slate-200 transition">
              <i class="fa-solid fa-rotate"></i> รีเฟรช
            </button>
          </div>

          <div id="peopleList" class="space-y-2 max-h-60 overflow-y-auto pr-1">
            <p class="text-xs text-slate-500 text-center py-4">กำลังโหลดข้อมูล...</p>
          </div>
        </div>

      </div>

    </div>
  </div>

  <script>
    async function fetchPeople() {
      try {
        const res = await fetch('/api/list');
        const data = await res.json();
        const container = document.getElementById('peopleList');
        if (data.length === 0) {
          container.innerHTML = '<p class="text-xs text-slate-500 text-center py-4">ยังไม่มีรายชื่อในฐานข้อมูล</p>';
          return;
        }
        container.innerHTML = data.map(p => `
          <div class="flex justify-between items-center p-3 bg-slate-900/60 rounded-xl border border-slate-800 hover:border-slate-700 transition">
            <div>
              <p class="font-semibold text-sm text-slate-200">${p.name}</p>
              <p class="text-xs text-slate-500">${p.samples} รูปตัวอย่าง • ${p.created_at}</p>
            </div>
            <button onclick="deletePerson('${p.name}')" class="text-rose-400 hover:text-rose-300 p-2 text-xs transition" title="ลบข้อมูล">
              <i class="fa-solid fa-trash"></i>
            </button>
          </div>
        `).join('');
      } catch (e) {
        console.error(e);
      }
    }

    async function enrollFace() {
      const nameInput = document.getElementById('personName');
      const countInput = document.getElementById('sampleCount');
      const statusDiv = document.getElementById('enrollStatus');
      const btn = document.getElementById('btnEnroll');
      const name = nameInput.value.trim();

      if (!name) {
        alert('กรุณากรอกชื่อบุคคลก่อนครับ');
        nameInput.focus();
        return;
      }

      btn.disabled = true;
      btn.innerHTML = '<i class="fa-solid fa-spinner animate-spin"></i> กำลังบันทึกภาพ... กรุณามองกล้อง';
      statusDiv.className = 'text-sm p-3 rounded-xl bg-blue-500/10 border border-blue-500/20 text-blue-300 block';
      statusDiv.innerHTML = 'กำลังถ่ายภาพ กรุณามองกล้องและเอียงศีรษะเล็กน้อย...';

      try {
        const res = await fetch('/api/enroll', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name, shots: parseInt(countInput.value) })
        });
        const result = await res.json();

        if (result.success) {
          statusDiv.className = 'text-sm p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 block';
          statusDiv.innerHTML = `<i class="fa-solid fa-check-circle"></i> ${result.message}`;
          nameInput.value = '';
          fetchPeople();
        } else {
          statusDiv.className = 'text-sm p-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 block';
          statusDiv.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${result.message}`;
        }
      } catch (err) {
        statusDiv.className = 'text-sm p-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 block';
        statusDiv.innerHTML = 'เกิดข้อผิดพลาดในการเชื่อมต่อเซิร์ฟเวอร์';
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-camera"></i> ถ่ายภาพและบันทึกใบหน้า';
      }
    }

    async function deletePerson(name) {
      if (!confirm(`คุณต้องการลบข้อมูลของ '${name}' ใช่หรือไม่?`)) return;
      try {
        const res = await fetch('/api/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name })
        });
        const result = await res.json();
        if (result.success) {
          fetchPeople();
        } else {
          alert('ไม่สามารถลบได้: ' + result.message);
        }
      } catch (e) {
        alert('เกิดข้อผิดพลาดในการเชื่อมต่อ');
      }
    }

    fetchPeople();
  </script>
</body>
</html>
"""

def run_web_server(manager, port=5001, rotation=180):
    app = Flask(__name__)
    camera = CameraStream(rotation=rotation)
    manager._init_model()

    def generate_frames():
        while True:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.04)
                continue

            # ตรวจจับใบหน้าเพื่อแสดงกรอบสีเขียวให้ผู้ใช้เห็นว่ากล้องเห็นหน้าแล้ว
            faces = manager.app.get(frame)
            for face in faces:
                bbox = [int(v) for v in face.bbox]
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                cv2.putText(frame, "Ready", (bbox[0], max(20, bbox[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ret:
                continue

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    @app.route('/')
    def index():
        return render_template_string(HTML_TEMPLATE)

    @app.route('/video_feed')
    def video_feed():
        return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/api/list')
    def api_list():
        return jsonify(manager.list_people())

    @app.route('/api/enroll', methods=['POST'])
    def api_enroll():
        data = request.json or {}
        name = data.get('name', '').strip()
        shots = int(data.get('shots', 30))

        if not name:
            return jsonify({"success": False, "message": "กรุณาระบุชื่อบุคคล"})

        captured_frames = []
        for _ in range(shots):
            f = camera.get_frame()
            if f is not None:
                captured_frames.append(f)
            time.sleep(0.18)

        success, msg = manager.enroll_from_frames(name, captured_frames)
        return jsonify({"success": success, "message": msg})

    @app.route('/api/delete', methods=['POST'])
    def api_delete():
        data = request.json or {}
        name = data.get('name', '').strip()
        if manager.delete_person(name):
            return jsonify({"success": True, "message": f"ลบ '{name}' เรียบร้อย"})
        return jsonify({"success": False, "message": "ไม่พบบุคคลดังกล่าว"})

    print(f"\n" + "=" * 65)
    print(f"  🌐 [Face Enrollment Web Portal พร้อมใช้งาน!]")
    print(f"  เปิดใช้งานผ่านบราวเซอร์ได้ที่:")
    print(f"    - บนบอร์ด Raspberry Pi: http://localhost:{port}")
    print(f"    - บนมือถือ/คอมพิวเตอร์ในวง Wi-Fi เดียวกัน: http://<IP_Raspberry_Pi>:{port}")
    print(f"=" * 65 + "\n")

    try:
        app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
    finally:
        camera.release()

# ==========================================
# Main CLI Entry Point
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="InsightFace Enrollment Tool สำหรับ Raspberry Pi 5")
    parser.add_argument("--mode", choices=["web", "enroll", "list", "delete", "import"], default="web",
                        help="โหมดการทำงาน: web (แนะนำ - หน้าเว็บ), enroll (หน้าต่าง Desktop), list, delete, import")
    parser.add_argument("--name", type=str, help="ชื่อบุคคลที่จะลงทะเบียนหรือลบ")
    parser.add_argument("--shots", type=int, default=30, help="จำนวนภาพตัวอย่างที่จะบันทึก (default: 30)")
    parser.add_argument("--port", type=int, default=5001, help="พอร์ตสำหรับ Web Server (default: 5001)")
    parser.add_argument("--rotate", type=int, default=180, help="องศาการหมุนภาพกล้อง (default: 180)")
    parser.add_argument("--image", type=str, help="ไฟล์ภาพที่ต้องการนำเข้า (สำหรับ mode import)")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="พาธไฟล์ฐานข้อมูล face_database.pkl")

    args = parser.parse_args()
    manager = FaceEnrollmentManager(db_path=args.db)

    if args.mode == "web":
        run_web_server(manager, port=args.port, rotation=args.rotate)
    elif args.mode == "list":
        manager.print_list_people()
    elif args.mode == "delete":
        if not args.name:
            print("❌ กรุณาระบุ --name <ชื่อบุคคล> ที่ต้องการลบ")
            sys.exit(1)
        manager.delete_person(args.name)
    elif args.mode == "import":
        if not args.name or not args.image:
            print("❌ กรุณาระบุทั้ง --name และ --image")
            sys.exit(1)
        manager.import_from_image(args.name, args.image)
    elif args.mode == "enroll":
        if not args.name:
            print("❌ กรุณาระบุ --name <ชื่อบุคคล> ที่ต้องการลงทะเบียน")
            sys.exit(1)
        manager.enroll_from_desktop_camera(args.name, target_shots=args.shots, rotation=args.rotate)

if __name__ == "__main__":
    main()
