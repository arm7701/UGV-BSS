#!/bin/bash
# =============================================================================
# 🚀 AI Security Tracking & Face Recognition System Launcher
# =============================================================================

# หาโฟลเดอร์ปัจจุบันของสคริปต์
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/arm/.Xauthority}"

echo "============================================================================="
echo "🤖 Starting AI Security Tracking & Face Recognition System"
echo "📁 Working Directory: $SCRIPT_DIR"
echo "============================================================================="

# ตรวจสอบตัวเลือกคำสั่ง
if [ "$1" == "enroll" ]; then
    echo "🌐 Starting Face Enrollment Web UI on port 5001..."
    python3 "$SCRIPT_DIR/enroll_face.py" --mode web --port 5001
elif [ "$1" == "list" ]; then
    echo "📋 Listing enrolled persons in database:"
    python3 "$SCRIPT_DIR/enroll_face.py" --mode list
else
    echo "🎯 Running Auto Tracking & Security Surveillance (remote_control.py)..."
    python3 "$SCRIPT_DIR/remote_control.py"
fi
