# 🤖 AI Security Tracking & Face Recognition System (Demo 1)

ระบบกล้องวงจรปิดอัจฉริยะและระบบรักษาความปลอดภัยอัตโนมัติบน **Raspberry Pi 5** ทำงานร่วมกับ **Hailo-8L NPU (13 TOPS)** สำหรับตรวจจับบุคคลแบบเรียลไทม์ 30 FPS และ **InsightFace (buffalo_l)** สำหรับสแกนจดจำใบหน้า พร้อมระบบควบคุมการเล็งเป้าหมาย 2 แกน (Pan & Tilt) ผ่านบอร์ดไมโครคอนโทรลเลอร์ **STM32**

---

## ✨ คุณสมบัติเด่น (Key Features)

1. **⚡ Hailo-8L NPU Hardware Acceleration**:
   - ตรวจจับบุคคล (YOLOv8s) ที่ความเร็ว 30 FPS บนฮาร์ดแวร์ Hailo-8L NPU
   - ใช้โมเดล Re-ID สกัดเอกลักษณ์คู่สีลำตัว (Color Histogram) เพื่อล็อคเป้าหมายต่อเนื่องแม้คนเดินตัดหน้าหรือถูกบังชั่วคราว
2. **👤 Ultra-Fast Face Recognition (InsightFace)**:
   - เทคนิค Head-ROI Cropping สแกนเฉพาะบริเวณศีรษะความเร็วสูงเพียง **~50-60 ms** ต่อคน (เร็วกว่าสแกนเต็มภาพ 5 เท่า)
   - ค้นหาและคำนวณ Cosine Similarity เทียบกับฐานข้อมูลใบหน้า `face_database.pkl`
3. **🚨 ระบบรักษาความปลอดภัยอัตโนมัติ (Intruder Auto-Lock)**:
   - **คนในระบบ (Authorized)**: แสดงกรอบสีเขียว `PASS: <ชื่อ>` ปล่อยผ่านปกติ ไม่หมุนตาม
   - **คนนอกระบบ (Unknown/Intruder)**: แสดงกรอบสีแดง `UNKNOWN` ระบบจะทำการ **Auto-Lock อัตโนมัติทันที** หมุนกล้องและล็อคเป้าติดตามบุคคลนั้นค้างไว้จนกว่าจะออกจากพื้นที่
4. **🎯 กลไกเล็งเป้าหมาย Pan & Tilt 2 แกนแบบเรียลไทม์**:
   - เล็งเป้าหมายที่ระดับใบหน้า/ศีรษะของมนุษย์โดยตรง (Face-Centered Tracking)
   - มีระบบ Safe Deadzone (`dX: ±65px`, `dY: ±50px`) ป้องกันกล้องสั่นไหว
   - ระบบ Safety Brake ตัดการทำงานของมอเตอร์ทันทีเมื่อหลุดเฟรมหรือปลดล็อค ป้องกันกล้องหมุนเตลิด
5. **🌐 ระบบลงทะเบียนใบหน้าแยกอิสระ (Face Enrollment Tool)**:
   - ใช้งานผ่าน Web Browser (Port 5001) เชื่อมต่อง่ายผ่านมือถือหรือคอมพิวเตอร์
   - รองรับการลงทะเบียน ถ่ายภาพบันทึกใบหน้า ลบข้อมูล และดูรายชื่อแบบ CLI
6. **📡 รองรับการควบคุมระยะไกล & Web Streaming**:
   - Web Video Stream ผ่าน Port 5000
   - รองรับคำสั่งวิทยุสื่อสารทางไกล Meshtastic LoRa

---

## 📁 โครงสร้างไฟล์ในโปรเจกต์

```text
demo 1/
├── remote_control.py      # โปรแกรมหลัก: ระบบตรวจจับ ติดตาม และรักษาความปลอดภัย AI
├── enroll_face.py         # โปรแกรมลงทะเบียนใบหน้า (Web UI Port 5001 + CLI)
├── face_database.pkl      # ฐานข้อมูล Vector Embeddings ของใบหน้าที่ลงทะเบียนแล้ว
├── run.sh                 # สคริปต์รวมคำสั่งรันระบบแบบง่าย
├── requirements.txt       # รายการ Library ที่จำเป็น
├── .gitignore             # ไฟล์กำหนดรายการละเว้นสำหรับ Git
└── README.md              # เอกสารแนะนำและคู่มือการใช้งาน
```

---

## 🚀 วิธีการติดตั้งและเตรียมระบบ

### 1. ติดตั้ง Dependencies พื้นฐาน
```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv python3-serial libhailort-dev
pip install -r requirements.txt --break-system-packages
```

### 2. โมเดล InsightFace
จัดเก็บไฟล์โมเดล ONNX `buffalo_l` ไว้ที่ `/home/arm/ISF/insightface_models/models/buffalo_l/`

---

## 📖 วิธีการใช้งาน

### 1. การลงทะเบียนใบหน้า (Enrollment)

#### วิธีที่ 1: ผ่านหน้าเว็บ Web UI (แนะนำที่สุด สะดวกผ่านมือถือ/คอม)
```bash
./run.sh enroll
# หรือ: python3 enroll_face.py --mode web --port 5001
```
เปิดเบราว์เซอร์ไปที่: `http://<IP-Raspberry-Pi>:5001`
- กรอกชื่อบุคคล
- ส่องหน้าเข้ากล้อง
- กด **"เริ่มลงทะเบียนใบหน้า"** เพื่อถ่ายบันทึก Vector อัตโนมัติ

#### วิธีที่ 2: ดูรายชื่อคนในระบบ (CLI)
```bash
./run.sh list
# หรือ: python3 enroll_face.py --mode list
```

#### วิธีที่ 3: ลบรายชื่อคนออกจากระบบ (CLI)
```bash
python3 enroll_face.py --mode delete --name "arm"
```

---

### 2. เริ่มต้นระบบรักษาความปลอดภัยและติดตามเป้าหมาย

```bash
./run.sh
# หรือ: python3 remote_control.py
```

* หน้าต่างแสดงผลของกล้องจะเปิดขึ้นเต็มจอ Fullscreen อัตโนมัติ
* สามารถเข้าดูสตรีมภาพสดผ่านเว็บได้ที่: `http://<IP-Raspberry-Pi>:5000`

---

## 🎮 สรุปปุ่มควบคุมคีย์บอร์ด (Controls & Hotkeys)

| ปุ่ม | หน้าที่การทำงาน |
| :---: | :--- |
| **W, A, S, D / ลูกศร** | บังคับทิศทางกล้อง Pan-Tilt (ขึ้น, ลง, ซ้าย, ขวา) ใน Free Mode |
| **Spacebar / X** | เบรก/หยุดมอเตอร์ทันที |
| **1 ถึง 6** | ปรับระดับความเร็วมอเตอร์ STM32 (1 = ช้าสุด, 6 = เร็วสุด) |
| **F** | เปิด/ปิดโหมดเล็งเป้าหมายด้วยเคอร์เซอร์ (Target Selection Mode) |
| **Enter** | กดยืนยันล็อค/ปลดล็อคเป้าหมายตรงตำแหน่งเคอร์เซอร์เล็ง |
| **Caps Lock / C** | สลับ Auto-Lock บุคคลที่อยู่ใกล้กึ่งกลางจอที่สุด |
| **F11 / M** | สลับโหมดเต็มจอ (Fullscreen 1080p) หรือย่อหน้าต่าง (Windowed) |
| **PageUp / PageDown** | ซูมภาพดิจิทัล (1.0x ถึง 5.0x) |
| **i, k, j, l** | เลื่อนมุมมองภาพดิจิทัล (Digital Pan) ขณะซูม |
| **Q** | สั่งหยุดมอเตอร์และออกจากโปรแกรมอย่างปลอดภัย |

---

## 👨‍💻 ผู้พัฒนา & License
โปรเจกต์นี้พัฒนาสำหรับระบบรักษาความปลอดภัยอัจฉริยะบนฮาร์ดแวร์ Edge AI Raspberry Pi 5 + Hailo-8L NPU
