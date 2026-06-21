import sys
import os
import subprocess
import cv2
import time
import argparse
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Set wayland if needed to avoid gnome warnings
if os.environ.get("XDG_SESSION_TYPE") == "wayland":
    os.environ.setdefault("QT_QPA_PLATFORM", "wayland")

from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

class PostureMonitorThread(QThread):
    posture_status_signal = pyqtSignal(bool)
    debug_image_signal = pyqtSignal(object)

    def __init__(self, debug=False):
        super().__init__()
        self.debug = debug

    def run(self):
        # Check and download the MediaPipe Pose Landmarker model
        model_path = 'pose_landmarker_lite.task'
        if not os.path.exists(model_path):
            print("Downloading MediaPipe model... This will only happen once.")
            urllib.request.urlretrieve(
                'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
                model_path
            )

        # Initialize MediaPipe Pose Landmarker (Tasks API)
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        detector = vision.PoseLandmarker.create_from_options(options)
        
        cap = None
        
        # Hardcoded baseline
        baseline_posture_score = 1.9
        
        print("Initializing Camera...")
        
        while True:
            # Reconnect camera gracefully if it fails or isn't opened
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    time.sleep(1)
                    continue

            try:
                ret, frame = cap.read()
                if not ret:
                    cap.release()
                    time.sleep(1)
                    continue
                    
                # Convert the BGR image to RGB for MediaPipe processing
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                
                # Process the image to detect pose landmarks
                detection_result = detector.detect(mp_image)
                
                is_slouching = False
                vertical_dist = 0
                
                if detection_result.pose_landmarks:
                    landmarks = detection_result.pose_landmarks[0]
                    
                    # Extract required landmarks
                    # 7=LEFT_EAR, 8=RIGHT_EAR, 11=LEFT_SHOULDER, 12=RIGHT_SHOULDER
                    l_ear = landmarks[7]
                    r_ear = landmarks[8]
                    l_shoulder = landmarks[11]
                    r_shoulder = landmarks[12]
                    
                    # Check if landmarks are visible enough
                    visibility_threshold = 0.5
                    if min(l_ear.visibility, r_ear.visibility, l_shoulder.visibility, r_shoulder.visibility) > visibility_threshold:
                        # Calculate vertical (y) midpoints
                        ear_mid_y = (l_ear.y + r_ear.y) / 2
                        shoulder_mid_y = (l_shoulder.y + r_shoulder.y) / 2
                        
                        # Distance between shoulders and ears (vertical alignment)
                        vertical_dist = shoulder_mid_y - ear_mid_y
                        
                        # Face width (horizontal distance between ears)
                        face_width = abs(l_ear.x - r_ear.x)
                        
                        # Posture score combines vertical distance and face width.
                        # When slouching or forward head, vertical distance drops and face gets closer/wider.
                        posture_score = vertical_dist / face_width if face_width > 0 else vertical_dist
                        
                        # Evaluate current posture against baseline
                        # Threshold: 90% of baseline score. Highly sensitive to slouching.
                        if posture_score < 0.90 * baseline_posture_score:
                            is_slouching = True
                                
                    if self.debug:
                        # Prepare image for debug view
                        image_bgr = frame.copy()
                        h, w, _ = image_bgr.shape
                        
                        # Draw points manually since we are using Tasks API
                        pts = {
                            "l_ear": (int(l_ear.x * w), int(l_ear.y * h)),
                            "r_ear": (int(r_ear.x * w), int(r_ear.y * h)),
                            "l_shoulder": (int(l_shoulder.x * w), int(l_shoulder.y * h)),
                            "r_shoulder": (int(r_shoulder.x * w), int(r_shoulder.y * h))
                        }
                        for name, pt in pts.items():
                            cv2.circle(image_bgr, pt, 6, (0, 255, 0), -1)
                        cv2.line(image_bgr, pts["l_shoulder"], pts["r_shoulder"], (0, 255, 255), 2)
                        cv2.line(image_bgr, pts["l_ear"], pts["r_ear"], (0, 255, 255), 2)
                        cv2.line(image_bgr, 
                                 (int((l_shoulder.x+r_shoulder.x)/2 * w), int(shoulder_mid_y * h)),
                                 (int((l_ear.x+r_ear.x)/2 * w), int(ear_mid_y * h)), 
                                 (255, 0, 0), 2)
                        
                        # Add debug text
                        status_text = "SLOUCHING" if is_slouching else "GOOD POSTURE"
                        color = (0, 0, 255) if is_slouching else (0, 255, 0)
                        cv2.putText(image_bgr, f"Score: {posture_score:.3f} | Base: {baseline_posture_score:.3f}", 
                                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                        cv2.putText(image_bgr, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                        
                        # Emit to GUI
                        self.debug_image_signal.emit(image_bgr)
                
                elif self.debug:
                    # Emit blank/original frame if no landmarks detected
                    cv2.putText(frame, "No Pose Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    self.debug_image_signal.emit(frame)
                            
                # Safely communicate status to GUI thread
                self.posture_status_signal.emit(is_slouching)
                
            except Exception as e:
                print(f"Camera or processing error: {e}")
                if cap is not None:
                    cap.release()
                time.sleep(1)
                continue
                
            # Sleep to optimize CPU usage (runs at ~10 FPS)
            time.sleep(0.1)


class RedOverlay(QWidget):
    def __init__(self):
        super().__init__()
        # Ensure window is always-on-top, frameless, hidden from taskbar (Tool),
        # and click-through (TransparentForInput)
        self.setWindowFlags(
            Qt.WindowStaysOnTopHint |
            Qt.FramelessWindowHint |
            Qt.Tool |
            Qt.WindowTransparentForInput
        )
        # Required to render transparent backgrounds in Qt
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        
        self.showFullScreen()
        
        # Initial state: transparent/invisible
        self.is_red = False
        self.update_style()
        
    def update_style(self):
        if self.is_red:
            # 30% opacity red (76 out of 255 for alpha)
            self.setStyleSheet("background-color: rgba(255, 0, 0, 76);") 
        else:
            # 100% transparent
            self.setStyleSheet("background-color: rgba(0, 0, 0, 0);")

    def on_posture_update(self, is_slouching):
        # Update the visual state only if it changed
        if self.is_red != is_slouching:
            self.is_red = is_slouching
            self.update_style()
            # Trigger audio warning when slouching starts
            if self.is_red:
                if sys.platform == "win32":
                    subprocess.Popen(['powershell', '-Command', "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('stop slouching')"], creationflags=subprocess.CREATE_NO_WINDOW)
                elif sys.platform == "darwin":
                    subprocess.Popen(['say', 'stop slouching'])
                else:
                    subprocess.Popen(['spd-say', 'stop slouching'])

class DebugWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Posture Debug Window")
        self.label = QLabel(self)
        layout = QVBoxLayout()
        layout.addWidget(self.label)
        self.setLayout(layout)
        # Keep debug window on top
        self.setWindowFlags(Qt.WindowStaysOnTopHint)

    def update_image(self, image_bgr):
        # Convert BGR (from OpenCV) to RGB for PyQt
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(q_img))

def main():
    parser = argparse.ArgumentParser(description="Background Posture Correction Daemon")
    parser.add_argument("--debug", action="store_true", help="Enable webcam debug view")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    
    # Create and display the invisible overlay
    overlay = RedOverlay()
    overlay.show()
    
    debug_window = None
    if args.debug:
        debug_window = DebugWindow()
        debug_window.show()
    
    # Create and start the background posture monitoring thread
    thread = PostureMonitorThread(debug=args.debug)
    thread.posture_status_signal.connect(overlay.on_posture_update)
    if args.debug:
        thread.debug_image_signal.connect(debug_window.update_image)
        
    thread.start()
    
    print("\n--- Posture Daemon Started ---")
    print("Monitoring posture with a hardcoded baseline of 1.9")
    if args.debug:
        print("Debug mode enabled.")
        
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
