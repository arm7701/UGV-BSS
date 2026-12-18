#!/bin/bash
# Script สำหรับรันระบบ AI Security Tracking (ไฟล์พัฒนาล่าสุด)
cd /home/arm/hailo-project
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/arm/.Xauthority}"
echo "🚀 กำลังเริ่มต้นระบบ AI Security & Face Tracking (remote_control_dev.py)..."
python3 /home/arm/hailo-project/remote_control_dev.py

