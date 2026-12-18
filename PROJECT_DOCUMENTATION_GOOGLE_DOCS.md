# เอกสารข้อมูลโครงงาน: ระบบกล้องวงจรปิดอัจฉริยะตรวจจับอาวุธ จดจำใบหน้า และติดตามเป้าหมายอัตโนมัติบน Edge AI (Raspberry Pi 5 + Hailo-8L NPU)

> **คำแนะนำการนำเข้า Google Docs**: สามารถเปิดไฟล์นี้แล้วคัดลอกทั้งหมดไปวางใน Google Docs ด้วยคำสั่ง **แก้ไข > วางจาก Markdown (Edit > Paste from Markdown)** หรืออัปโหลดไฟล์ `PROJECT_DOCUMENTATION_GOOGLE_DOCS.html` ขึ้น Google Drive แล้วคลิกขวาเลือก **เปิดด้วย > Google เอกสาร (Open with Google Docs)** เพื่อคงรูปแบบตารางและหัวข้อทั้งหมดโดยอัตโนมัติ

---

## 1. ภาพรวมสถาปัตยกรรมระบบและฮาร์ดแวร์ (System Architecture & Hardware Specifications)

ระบบได้รับการออกแบบให้ประมวลผลแบบ **Edge AI Computing** เพื่อลดความหน่วง (Latency) และทำงานแบบอัตโนมัติไร้คนควบคุม โดยแยกภาระการประมวลผลระหว่าง **NPU (Hailo-8L)** สำหรับการตรวจจับบุคคล 30 FPS และ **CPU (ARM Cortex-A76)** แบบ Multi-Threading Asynchronous Worker สำหรับการจดจำใบหน้าและการตรวจจับอาวุธความละเอียดสูง

### ตารางที่ 1.1 ข้อมูลจำเพาะด้านฮาร์ดแวร์ (Hardware Specifications)

| องค์ประกอบ | รุ่น / รายละเอียด | ค่าทางเทคนิคที่ตรวจวัด/กำหนดในระบบ |
| :--- | :--- | :--- |
| **หน่วยประมวลผลหลัก (SBC)** | Raspberry Pi 5 Model B Rev 1.0 | CPU: ARM Cortex-A76 (4 Cores, aarch64), RAM: 4.0 GiB (+ Swap 2.0 GiB), OS: Linux `6.18.50+rpt-rpi-2712` |
| **ตัวเร่งความเร็ว AI (NPU)** | Hailo-8L AI Accelerator | เชื่อมต่อผ่าน PCIe (`0001:01:00.0`), รันโมเดล `yolov8s_h8l.hef` (ขนาด 35 MB, Score Thresh 0.20, NMS IoU 0.70) |
| **เซนเซอร์ภาพ (Camera)** | Pi Camera Module (`Picamera2`) | ความละเอียดประมวลผล `640 × 480 px`, รูปแบบสี `BGR888` |
| **บอร์ดขับมอเตอร์ (Gimbal)** | STM32 Microcontroller | สื่อสารผ่าน Serial UART/USB (`/dev/ttyACM*`, `/dev/ttyUSB*`, `/dev/ttyAMA0`) ที่ความเร็ว **115,200 bps** |
| **ขอบเขตการเคลื่อนที่กล้อง** | 2-Axis Pan & Tilt Stepper | Software End-Stop: Pan `±35 Steps`, Tilt `±20 Steps`, ระดับความเร็ว `1–6`, Cooldown คำสั่ง `0.15 s` |
| **โมดูลเสริมในโครงงาน** | RPLIDAR C1 Library (`rplidarc1 v0.1.3`) | ติดตั้งอยู่ใน `lidar_lib/` (สแกนรอบทิศทาง 360°); *หมายเหตุ: ในโค้ด Production ปัจจุบันใช้ Vision-Only Tracking* |

---

## 2. ขั้นตอนการทำงานของระบบซอฟต์แวร์ (Multi-Stage Processing Pipeline)

ซอฟต์แวร์หลัก (`remote_control.py` / `remote_control_dev.py`) ทำงานแบบ Multi-Threaded Pipeline แบ่งออกเป็น 6 ขั้นตอนหลัก ดังนี้:

1. **Stage 1 — การตรวจจับบุคคลและวัตถุพื้นฐานบน Hailo-8L NPU**:
   - รับภาพจากกล้อง `640 × 480` ปรับขนาดเป็น `640 × 640 (uint8)` ส่งเข้าชิป Hailo-8L NPU
   - ดึงผลลัพธ์บุคคล (**COCO Class 0**) ที่คะแนน `> 0.40` (ขนาดขั้นต่ำ `25 × 25 px`, NMS threshold `0.40`)
   - ดึงอาวุธพื้นเมืองจาก NPU 5 คลาส (`HAILO_NATIVE_WEAPON_MAP` ที่คะแนน `>= 0.26`) ได้แก่ ไม้เบสบอล/กระบอง (Class 34, 37, 38), มีด (Class 43) และกรรไกร/ของมีคม (Class 76)
   - ดึงรายการวัตถุทั่วไป 22 คลาส (`HAILO_BENIGN_VETO_MAP` เช่น โทรศัพท์มือถือ Class 67, รีโมท Class 65, ขวดน้ำ Class 39, แล็ปท็อป Class 63) เพื่อใช้เป็นเกราะป้องกันการแจ้งเตือนผิดพลาด
2. **Stage 2 — การติดตามบุคคลหลายเป้าหมาย (`SortLiteReID`)**:
   - จับคู่ลำดับแรกด้วย **Spatial IoU** (`IoU >= 0.25`)
   - หากไม่จับคู่ จะจับคู่ด้วย **ระยะห่างร่วมกับเอกลักษณ์สีเสื้อผ้า 3 ส่วน (3-Part HSV Histogram 16×16 bins)** ภายในรัศมี `<= 240.0 px` โดยใช้สูตร `Score = (0.35 × dist_score) + (0.65 × hist_score) >= 0.46` และอัปเดตโปรไฟล์สีด้วย Exponential Moving Average (`alpha = 0.85`)
   - จดจำเป้าหมายที่หายจากเฟรมได้สูงสุด `40 เฟรม` (~1.3 วินาที) และขยายเป็น **`90 เฟรม` (~3.0 วินาที)** สำหรับเป้าหมายที่กำลังถูกล็อก พร้อมระบบ **Close-Up Tracking Anchor** คงตำแหน่งเดิมสูงสุด 25 เฟรมเมื่อบุคคลเข้าใกล้เลนส์จนกรอบขาดหายชั่วคราว
3. **Stage 3 — ระบบจดจำใบหน้าความเร็วสูง (`Face Worker Thread`)**:
   - ใช้ **InsightFace (`buffalo_l`)** บน CPU (`det_size = 224 × 224`) ทำงานแยก Thread โดยจัดคิวตามความเสี่ยงสูงสุด 2 คนต่อรอบ
   - **Dynamic Head-ROI Cropping**: ตัดเฉพาะกรอบศีรษะ (`head_ratio = 0.45` สำหรับสัดส่วนภาพยืน/ปกติ และ `0.72` สำหรับภาพครึ่งตัว/ใกล้กล้อง พร้อม Fallback `0.80` และ Slot Buffer `Best-Shot` สูงสุด 8 คน TTL `2.5 s`)
   - คำนวณ **Cosine Similarity** กับฐานข้อมูล `face_database.pkl` (ปัจจุบันลงทะเบียน **2 บุคคล** ได้แก่ `arm2` และ `P.Boat` บุคคลละ 15 ภาพ) เกณฑ์ตัดสิน **`SIMILARITY_THRESHOLD = 0.48`**
   - **Masked/No-Face Guard**: หากไม่พบใบหน้าต่อเนื่อง `>= 4 ครั้ง` (หรือ `>= 3 ครั้ง` และเกิน `1.5 วินาที`) ขณะศีรษะอยู่ในเฟรม จะจัดสถานะเป็น **`FACE_COVERED`** (Severity: `HIGH`)
4. **Stage 4 — ระบบตรวจจับอาวุธแยกส่วนแบบ Dual-YOLOv8 (`Weapon Worker Thread`)**:
   - ส่งงานประมวลผลทุก `0.15 วินาที` (~6.67 Hz) โดยเลือกโหมดอัตโนมัติจาก [`run_4quadrant_weapon_mosaic`](remote_control.py):
     - **Mode 1 (Close-Up Full-Resolution)**: เมื่อมีคน `<= 2 คน` และอยู่ใกล้กล้อง (`ความสูง >= 210 px` หรือ `ความกว้าง >= 180 px`) สแกนเต็มภาพที่ `640 × 640`
     - **Mode 2 (2×2 Quadrant Zoom Mosaic)**: เมื่อมีคนหลายคน ขยายกรอบบุคคลซ้าย-ขวา `±35%` และบน-ล่าง `±5%` จัดเรียงลง 4 ช่องขนาด `312 × 312 px` ในภาพ `640 × 640`
   - ใช้เกณฑ์ความมั่นใจ Production **`conf_thresh = 0.78`** (NMS IoU `0.45`)
   - ตรวจสอบซ้ำระดับ Anchor ด้วยโมเดล **Standard YOLOv8n (`yolov8n_standard.onnx`, 80 คลาส)** ตัด 74 คลาสที่ไม่ใช่อาวุธออก + ผ่าน **เกราะป้องกันการจับเท็จ 9 ชั้น (9-Stage Anti-FP Shield)**
5. **Stage 5 — การผสานผลลัพธ์ 4 กรณี (Fused Person + Weapon Decision Logic)**:
   - ระบบไม่ฟันธงว่าบุคคลใด "ไม่มีอาวุธ 100%" เพื่อความปลอดภัยในกรณีซ่อนอาวุธ แต่จะสรุปรวมสถานะบุคคลกับอาวุธออกเป็น 4 กรณี ดังตารางที่ 2.1
6. **Stage 6 — ระบบควบคุมกล้องอัตโนมัติ 4 สถานะ และเว็บศูนย์สั่งการ (Web Command Center)**:
   - ใช้ **Kalman Filter (4-State: x, y, vx, vy)** ทำให้จุดเล็งศีรษะนิ่งเรียบ คุมมอเตอร์ให้อยู่ใน Deadzone `dX: ±65 px`, `dY: ±50 px`
   - บันทึกภาพหลักฐานเหตุการณ์แบบ Ring-Buffer (จำกัด `50 ไฟล์` บน Disk, `20 รายการ` ใน RAM, Cooldown `25.0 s`) แสดงผลผ่าน Flask Web UI Port `5000` (อัปเดตทุก `1,500 ms`) และหน้าลงทะเบียนใบหน้า Port `5001`

### ตารางที่ 2.1 สรุปตรรกะการตัดสินใจแบบผสาน 4 กรณี (4-Case Fused Decision Matrix)

| กรณีที่ | สถานะบุคคล (Face / Re-ID) | สถานะอาวุธ (Weapon Worker) | ข้อความแจ้งเตือนบนจอ (HUD Label) | สีกรอบ / ระดับความรุนแรง | การตอบสนองของกิมบอล |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1A** | ปิดบังใบหน้า (`FACE_COVERED`) | ตรวจไม่พบ | `MASKED #<uid> \| WEAPON: UNKNOWN` | สีม่วงแดง / `HIGH` | Auto-Lock ตามความเสี่ยง (Tier 2) |
| **1B** | บุคคลนอกระบบ (`UNKNOWN`) | ตรวจไม่พบ | `INTRUDER #<uid> \| WEAPON: UNKNOWN` | สีแดง / `MEDIUM` | Auto-Lock ตามความเสี่ยง (Tier 3) |
| **2** | บุคคลนอกระบบ / ปิดหน้า | **ตรวจพบอาวุธ** | `ARMED INTRUDER #<uid> (<WEAPON> <score>)` | **สีแดงเข้ม / `CRITICAL`** | **Instant Weapon Override (0.0s)** |
| **3** | บุคคลในระบบ (`PASS`) | ตรวจไม่พบ | `<Name> \| WEAPON: UNKNOWN` | สีเขียว / ปกติ | ปลดล็อกเป้าหมาย (ไม่หมุนตาม) |
| **4** | บุคคลในระบบ (`PASS`) | **ตรวจพบอาวุธ** | `<Name> \| ARMED (<WEAPON> <score>)` | **สีแดงเข้ม / `CRITICAL`** | **ล็อกเป้าหมายทันที (ลบล้างสิทธิ์ PASS)** |

### ตารางที่ 2.2 พารามิเตอร์หลักของระบบ (System Parameters & Thresholds)

| หมวดหมู่ | พารามิเตอร์ / ตัวแปร | ค่าที่กำหนด | หน้าที่การทำงาน |
| :--- | :--- | :--- | :--- |
| **Face Recognition** | `SIMILARITY_THRESHOLD` | `0.48` | เกณฑ์ Cosine Similarity ขั้นต่ำในการยืนยันบุคคลในระบบ |
| **Face Recognition** | `det_size` / `interval` | `(224, 224)` / `0.12s, 0.40s, 6.0s` | ขนาดภาพสแกนใบหน้า / ความถี่สแกนซ้ำสถานะ SCANNING, MASKED, PASS |
| **Tracker (Re-ID)** | `IoU` / `Re-ID Score` / `max_lost` | `>= 0.25` / `>= 0.46` / `40–90 frames` | เกณฑ์จับคู่กรอบ การเทียบสี 3 ส่วน และอายุการจำ ID เมื่อถูกบัง |
| **Weapon Detection** | `conf_thresh` / `WEAPON_DISPATCH_INTERVAL` | `0.78` / `0.15 s` | เกณฑ์ความมั่นใจอาวุธ Production และคาบเวลาส่งสแกนอาวุธ |
| **Weapon HUD** | `WEAPON_HOLD_TTL` / HUD Draw TTL | `1.6 s` / `0.40 s` | เวลาคงสถานะติดอาวุธเมื่อลดมือ / เวลาวาดกรอบแดงกันกรอบหลอนค้าง |
| **Kalman Filter** | `Q (processNoise)` / `R (measurementNoise)` | `1e-2 · I` / `1e-1 · I` | ค่าความแปรปรวนของตัวกรองคาลมานสำหรับเล็งศีรษะ (ถ่วงความเร็ว `0.90`) |
| **Gimbal Control** | `DEADZONE_X` / `DEADZONE_Y` | `±65 px` / `±50 px` | ช่วงหยุดนิ่งกลางจอ (`320, 240`) กันกล้องสั่นไหว |
| **Gimbal States** | `MAX_CROWD_HOLD_TIME` / `RETURN_IDLE_DELAY` | `2.2 s` / `3.5 s` | เวลาตรึงมุมกว้าง Crowd Overwatch / เวลารอหมุนกลับศูนย์เมื่อไร้คน |
| **Memory & GC** | `MAX_WATCHLIST` / `WATCHLIST_TTL` | `6 คน` / `45.0 s` | จำกัดผู้เฝ้าระวังใน RAM พร้อม Auto-GC ทุก `5.0 s` |
| **Incident Storage** | `MAX_RAM_REPORTS` / `MAX_DISK_FILES` | `20 รายการ` / `50 ไฟล์` | Ring-Buffer ป้องกันดิสก์เต็ม พร้อม Cooldown `25.0 s` ต่อเหตุการณ์เดิม |

---

## 3. ข้อมูลชุดฝึกสอนและการพัฒนาโมเดลตรวจจับอาวุธ (Dataset & Model Progression)

ชุดข้อมูลตรวจจับอาวุธถูกพัฒนาต่อยอดจากชุดข้อมูลตั้งต้น 650 ภาพ เป็นชุดข้อมูลขยายขนาด 1,206 ภาพ ประกอบด้วย 2 คลาสเป้าหมาย คือ **Class 0: `pistol`** (อาวุธปืนทุกชนิด) และ **Class 1: `knife`** (มีดและของมีคม)

### ตารางที่ 3.1 สถิติชุดข้อมูล (Weapon Dataset Statistics)

| ชุดข้อมูล / แหล่งที่มา | จำนวนภาพทั้งหมด | Train Split | Validation Split | จำนวนกล่องอาวุธ (Bounding Boxes) | หมายเหตุสัดส่วนข้อมูล |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1: ชุดข้อมูลตั้งต้น** (`ieee_evaluation_report.json`) | **650 ภาพ** | 520 ภาพ | 130 ภาพ | **817 กล่อง** | 2 คลาส (`pistol`, `knife`) |
| **Phase 2: ชุดข้อมูลขยาย** (`datasets/weapon_yolo_dataset`) | **1,206 ภาพ** | **966 ภาพ** (816 บวก + 150 ลบ) | **240 ภาพ** (203 บวก + 37 ลบ) | **1,193 กล่อง** (Train 954, Val 239) | **Pistol 1,110 กล่อง (93.0%)**, **Knife 83 กล่อง (7.0%)**, ภาพพื้นหลัง Hard Negative 187 ภาพ (15.5%) |
| **ฐานข้อมูลใบหน้า** (`face_database.pkl`) | **30 ภาพ** (2 คน) | - | - | 2 Identities | `arm2` (15 ภาพ), `P.Boat` (15 ภาพ) |

### ตารางที่ 3.2 วิวัฒนาการและผลลัพธ์การฝึกสอนโมเดล YOLOv8n (Validation Metrics)

| รุ่นโมเดล / การทดลอง | Dataset / Epochs | Precision (P) | Recall (R) | F1-Score | mAP@50 | mAP@50-95 | หมายเหตุเชิงวิศวกรรม |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline Pretrained** | 650 imgs (Val 130) | 0.7880 | 0.2990 | 0.4335 | 0.3146 | 0.2021 | Recall ต่ำมาก (จับอาวุธจริงพลาดเกือบ 70%) |
| **2. Fine-Tuned YOLOv8n** | 650 imgs (Val 130) | 0.5695 | **0.4529** | **0.5045** | **0.4075** | **0.2587** | Recall เพิ่มขึ้น +51.47%, mAP50 เพิ่ม +29.53% (Pistol mAP50 0.4699, Knife mAP50 0.3450) |
| **3. WiSE-FT Ensemble (`α=0.35`)** | 650 imgs (Val 130) | 0.7093 | 0.3260 | 0.4467 | 0.3474 | 0.2248 | ผสานน้ำหนักลด False Positive แต่ Recall ลดลง |
| **4. Multi-Angle Upgrade** (`imgsz=640`, AdamW) | 1,206 imgs (3 ep, 1,744.6s) | 0.4570 | 0.3800 | 0.4150 | 0.3248 | 0.1603 | เน้นหมุนภาพ `degrees=25.0` บน CPU |
| **5. Weapon v8n 1200** (`imgsz=480`, 4 ep) | `fast_train_1200` (Val 120, 1,151.8s) | 0.5668 | **0.4762** | 0.5176 | **0.4753** | 0.2174 | **mAP@50 สูงที่สุดในการฝึกสอนชุด 1,200 ภาพ** |
| **6. Production Head-Boost (`yolov8n_weapon_80plus`)** *(Raw model @ conf=0.001)* | 1,206 imgs (Val 240) | 0.0672 | 0.3063 | 0.1102 | 0.1063 | 0.0614 | **ข้อค้นพบสำคัญ**: การเร่ง Logit ท้ายโมเดล (`0.88–0.97`) ทำให้ Overfit กับปืนจำลองในห้องแล็บ ส่งผลให้ Raw mAP บนภาพทั่วไปลดลง ต้องใช้ร่วมกับ Anti-FP Shield และ `conf=0.78` |

> **ข้อมูลจำเพาะของโมเดล Production (`weapon_yolov8n.onnx`)**: สถาปัตยกรรม YOLOv8n (72 fused layers, **3,006,038 parameters**, **8.1 GFLOPs**, ขนาดไฟล์ ONNX **12.2 MB**)

---

## 4. ผลการทดสอบประสิทธิภาพการทำงาน (Empirical Performance & Test Results)

ผลการทดสอบทั้งหมดด้านล่างวัดจากเครื่อง **Raspberry Pi 5 Model B + Hailo-8L NPU** จริง

### ตารางที่ 4.1 ผลการวัดความเร็วในการประมวลผล (Hardware Inference Latency Benchmark)

| โมดูล / โมเดล | ฮาร์ดแวร์ประมวลผล | ขนาดภาพเข้า (Input) | ค่าเฉลี่ย (Avg Latency) | ต่ำสุด (Min) | สูงสุด (Max) | Throughput โดยประมาณ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8s (`yolov8s_h8l.hef`)** | **Hailo-8L NPU (PCIe)** | `640 × 640` (uint8) | **17.01 ms** | 16.33 ms | 18.65 ms | **~58.8 FPS** (เพียงพอสำหรับกล้อง 30 FPS) |
| **Custom Weapon (`weapon_yolov8n.onnx`)** | CPU (ARM Cortex-A76) | `640 × 640` (FP32) | **215.42 ms** | 211.95 ms | - | ~4.64 Hz (รันแบบ Async ทุก 0.15s) |
| **Standard YOLOv8n Veto (`yolov8n_standard.onnx`)** | CPU (ARM Cortex-A76) | `640 × 640` (FP32) | **233.51 ms** | 230.08 ms | - | ~4.28 Hz (รันเฉพาะเมื่อพบ Candidate อาวุธ) |
| **InsightFace (`buffalo_l`) Head-ROI** | CPU (ARM Cortex-A76) | `224 × 224` (ROI) | **572.83 ms** | 549.74 ms | - | ~1.75 Hz (ทำงานแยก Thread เบื้องหลัง) |

### ตารางที่ 4.2 ผลการทดสอบความแม่นยำในสภาพแวดล้อมจริงและชุดทดสอบจำลอง (Lab & Simulation Verification)

| ชุดทดสอบ (Test Suite / Environment) | จำนวนกรณี / ภาพทดสอบ | ผลลัพธ์ที่ตรวจวัดได้จริง | อัตราความสำเร็จ |
| :--- | :---: | :--- | :---: |
| **1. ภาพผู้ใช้ถืออาวุธจริงในห้องแล็บ** (`media_1794208306127`, `193865385`, `187779409`) | 3 ภาพ (ระยะประชิด, ระดับอก, ชูแนวตั้ง) | ตรวจจับ `PISTOL/GUN` ได้ครบทั้ง 3 ภาพ คะแนนความมั่นใจ **99.7%, 94.0%, 99.3%** | **100% Recall (3/3)** |
| **2. ภาพผู้ใช้นั่งไร้อาวุธ & Incident ย้อนหลัง** (`media_1794211624415`, `208339169`, `206100343`, `inc_0009`, `inc_0010`) | 5 ภาพ (มือเปล่า, ลดปืน, ปกเสื้อเลือดหมู, โคมไฟ, ชั้นวางของ) | เกิด False Positive **0 ภาพ** (`Weapon Map: {}`) หลังใช้ 9-Stage Anti-FP Shield | **0.0% FPR (5/5 สะอาด)** |
| **3. End-to-End Simulation Suite** (`sim_full_system_verification.py`) | 5 Scenarios (ปืน+มีด, ไม้เบสบอล+กรรไกร ในกลุ่มคน 4 คน, กิมบอล 4 สถานะ, Disk GC 50 ไฟล์ + Web API HTTP 200, สรุปผล 4 กรณี) | **ผ่านครบทุก Assertion** (Scenario 1 ได้ PISTOL `0.995` และ `0.831`; Scenario 2 แยก 2 คนติดอาวุธและ 2 คนมือเปล่า; Scenario 4 คุม Disk `50/50`, RAM `20/20`; Scenario 5 ได้ PISTOL `0.999`) | **100% PASS (5/5)** |

### ตารางที่ 4.3 ผลการทดสอบ Cross-Domain บนภาพจากอินเทอร์เน็ตที่ระบบไม่เคยเห็นมาก่อน (Out-of-Distribution Benchmark @ `conf_thresh = 0.78`)

เพื่อประเมินข้อจำกัดเชิงวิศวกรรมของโมเดล (`weapon_yolov8n.onnx` + Dual-YOLO Shield) ในสภาพแวดล้อมนอกห้องทดลอง ได้ทำการทดสอบบนภาพความละเอียดสูงจากอินเทอร์เน็ตจำนวน **15 ภาพ** (ภาพมีอาวุธจริง 6 ภาพ, ภาพวัตถุทั่วไปคล้ายอาวุธ 9 ภาพ):

| ประเภทภาพทดสอบ | ชื่อไฟล์ทดสอบ | ผลที่คาดหวัง (GT) | ผลจากระบบ (Got) | คะแนน / สถานะ |
| :--- | :--- | :---: | :---: | :---: |
| **ภาพมีอาวุธจริง (6 ภาพ)** | `chef_knife.jpg`, `knife_in_hand.jpg`, `pistol_aim_target.jpg`, `pistol_draw_stance.jpg`, `pistol_shooting_range.jpg`, `rifle_carbine_carry.jpg` | Armed (`True`) | Unarmed (`False`) | **TP = 0, FN = 6** (คะแนนต่ำกว่า `0.78`) |
| **ภาพไร้อาวุธ/วัตถุคล้ายอาวุธ (9 ภาพ)** | `cctv_security_camera.jpg`, `drill_press_or_hand.jpg`, `drinking_bottle_hand.jpg`, `hair_dryer_hand.jpg`, `hair_dryer_modern.jpg`, `phone_taking_photo.jpg`, `umbrella_holding_walk.jpg` | Unarmed (`False`) | Unarmed (`False`) | **TN = 7** (ป้องกันขวดน้ำ, ไดร์เป่าผม, ร่ม, กล้องถ่ายรูปได้) |
| **ภาพที่จับผิดพลาด (False Positive)** | `cordless_drill.jpg` (สว่านไร้สาย), `phone_texting_standing.jpg` (ถือโทรศัพท์พิมพ์) | Unarmed (`False`) | Armed (`True`) | **FP = 2** (`0.975` และ `0.920`) |
| **สรุปผลรวม Out-of-Distribution (15 ภาพ)** | - | - | **TP=0, TN=7, FP=2, FN=6** | **Accuracy 46.7% \| Non-Weapon Specificity 77.8% (FPR 22.2%)** |

---

## 5. บทวิเคราะห์ปัญหา ข้อจำกัด และแนวทางพัฒนาต่อ (Engineering Analysis & Future Work)

1. **ความแตกต่างระหว่างชุดทดสอบในห้องทดลองกับภาพนอกระบบ (Domain Overfitting)**:
   - การทำ Head Logit Boosting บนภาพปืนจำลองสีม่วงทำให้ในสภาพแวดล้อมจริงที่ใช้งานให้ Recall 100% (ความมั่นใจ 94.0%–99.7%) และใช้กฎสี-เรขาคณิต 9 ชั้นลด False Positive ในห้องแล็บลงเหลือ 0% ได้จริง
   - อย่างไรก็ตาม เมื่อนำไปทดสอบกับภาพอาวุธจริงนอกห้องทดลอง (Out-of-Distribution) ที่มีแสง มุมกล้อง และสีอาวุธต่างออกไป ค่าเกณฑ์ `conf_thresh = 0.78` ร่วมกับ Head Boosted weights ทำให้เกิด False Negative (`FN = 6/6`) และสว่านไร้สายรูปทรงคล้ายปืนยังคงหลุดรอดไปได้ (`0.975`)
2. **แนวทางแก้ไขสำหรับเวอร์ชันถัดไป (Future Work)**:
   - แทนที่จะใช้กฎ Heuristic สี (`burgundy_ratio`, `purple_gun_ratio`) และ Head-Logit Boosting บนโมเดล 2-Class ให้ฝึกสอนโมเดล **Multi-Class Hard-Negative YOLOv8s/m บน GPU** ด้วยชุดข้อมูลอาวุธจริงที่หลากหลาย (เพิ่ม Class `cordless_drill`, `smartphone`, `hair_dryer` เป็น Negative Classes โดยตรง) แล้วคอมไพล์เป็นไฟล์ `.hef` เพื่อรันบนชิป **Hailo-8L NPU** ให้ได้ความเร็ว **~17 ms (58 FPS)** แทนการรัน ONNX บน CPU (`~215 ms`)
   - เปิดใช้งาน Sensor Fusion ร่วมกับ **RPLIDAR C1** ใน `remote_control.py` เพื่อให้กล้องหมุนรับเป้าหมายที่อยู่นอกมุมมองภาพกล้อง (Out-of-FOV) ได้ครบ 360°
