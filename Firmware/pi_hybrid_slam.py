import os
import time
import argparse
import logging
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import cv2
import onnxruntime as ort
from pymavlink import mavutil

# Enforce MAVLink v2 protocol for strict compatibility with modern Autopilots (ESP32 sniffer)
os.environ["MAVLINK20"] = "1"

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("VNS_Core")

# ==========================================
# Configuration & Constants
# ==========================================
MODEL_PATH = Path("drone_model_v2_best.onnx")
DB_PATH = Path("map_db.npy")
GPS_PATH = Path("map_gps.npy")
VIDEO_PATH = "drone_flight_smart.avi"  # Can be integer 0 for WebCam/PiCam
KML_OUTPUT = Path("hybrid_flight_path.kml")

MAVLINK_PORT = "/dev/ttyAMA0"
BAUD_RATE = 57600
CONFIDENCE_THRESHOLD = 0.86

# Heuristic conversion scale (Pixel shift to GPS degree shift)
PIXEL_TO_DEGREE = 0.000002

# Lucas-Kanade Optical Flow Parameters
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)
FEATURE_PARAMS = dict(
    maxCorners=100,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)


# ==========================================
# Helper Functions
# ==========================================
def cosine_similarity(vec: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Calculates cosine similarity between a single vector and a database matrix."""
    dot_product = np.dot(db, vec)
    norm_vec = np.linalg.norm(vec)
    norm_db = np.linalg.norm(db, axis=1)
    return np.divide(
        dot_product,
        (norm_db * norm_vec),
        out=np.zeros_like(dot_product),
        where=(norm_db * norm_vec) != 0
    )


def send_gps_to_autopilot(mav_connection, lat: float, lon: float) -> None:
    """
    Packs GPS coordinates into a MAVLink GLOBAL_POSITION_INT message
    and transmits it via UART.
    """
    if not mav_connection:
        return

    lat_int = int(lat * 1e7)
    lon_int = int(lon * 1e7)

    mav_connection.mav.gps_input_send(
        time_usec=0,
        gps_id=0,
        ignore_flags=1 | 2 | 4 | 8 | 16 | 32,  # Ignore vel/alt, only lat/lon
        time_week_ms=0,
        time_week=0,
        fix_type=3,  # 3D Fix
        lat=lat_int,
        lon=lon_int,
        alt=0,
        hdop=1.0,
        vdop=1.0,
        vn=0,
        ve=0,
        vd=0,
        speed_accuracy=0.0,
        horiz_accuracy=1.0,
        vert_accuracy=1.0,
        satellites_visible=10
    )


def export_kml(trajectory: List[Tuple[float, float]], output_path: Path) -> None:
    """Exports the recorded GPS trajectory to a KML file for Google Earth visualization."""
    if not trajectory:
        return

    logger.info("Exporting smoothed trajectory to KML...")
    kml_content = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        '  <Document>',
        '    <name>Hybrid SLAM Flight Path</name>',
        '    <Style id="yellowLine">',
        '      <LineStyle><color>ff00ffff</color><width>4</width></LineStyle>',
        '    </Style>',
        '    <Placemark>',
        '      <name>VNS Trajectory</name>',
        '      <styleUrl>#yellowLine</styleUrl>',
        '      <LineString>',
        '        <extrude>1</extrude>',
        '        <tessellate>1</tessellate>',
        '        <altitudeMode>relativeToGround</altitudeMode>',
        '        <coordinates>'
    ]

    for lon, lat in trajectory:
        kml_content.append(f"          {lon},{lat},50")

    kml_content.extend([
        '        </coordinates>',
        '      </LineString>',
        '    </Placemark>',
        '  </Document>',
        '</kml>'
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(kml_content))
    logger.info(f"Trajectory saved successfully: {output_path}")


# ==========================================
# Main VNS Loop
# ==========================================
def main() -> None:
    logger.info("Initializing Visual Navigation System (VNS)...")

    # Hardware verification
    if not DB_PATH.exists() or not GPS_PATH.exists():
        logger.error("Spatial databases not found! Aborting.")
        return

    # Load databases
    db = np.load(DB_PATH)
    gps = np.load(GPS_PATH)

    # Initialize ONNX Engine for CPU inference
    session = ort.InferenceSession(str(MODEL_PATH), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    # Initialize Camera / Video stream
    cap = cv2.VideoCapture(VIDEO_PATH)

    # Initialize MAVLink Connection (Failsafe mode if port unavailable)
    mav_conn = None
    try:
        mav_conn = mavutil.mavlink_connection(MAVLINK_PORT, baud=BAUD_RATE)
        logger.info(f"MAVLink telemetry link established on {MAVLINK_PORT}")
    except Exception as e:
        logger.warning(f"Could not open MAVLink port ({e}). Running in Dry-Run mode.")

    # State variables
    old_gray: Optional[np.ndarray] = None
    p0: Optional[np.ndarray] = None
    last_known_lat, last_known_lon = 0.0, 0.0
    trajectory_coords: List[Tuple[float, float]] = []
    frame_count = 0

    logger.info("System Ready. Engaging Sensor Fusion Engine...")
    print("-" * 70)

    try:
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # --- 1. Absolute Localization (Neural Network) ---
            frame_resized = cv2.resize(frame, (448, 448))
            img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            img_data = (np.array(img).astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406],
                                                                            dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32)
            input_tensor = np.expand_dims(np.transpose(img_data, (2, 0, 1)), 0).astype(np.float32)

            vec = session.run(None, {input_name: input_tensor})[0][0]
            similarities = cosine_similarity(vec, db)
            best_match_idx = np.argmax(similarities)
            ai_score = similarities[best_match_idx]
            ai_lat, ai_lon = gps[best_match_idx]

            # --- 2. Relative Odometry (Lucas-Kanade SLAM) ---
            slam_dx, slam_dy = 0.0, 0.0

            if old_gray is not None and p0 is not None and len(p0) > 0:
                p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **LK_PARAMS)
                if p1 is not None:
                    good_new = p1[st == 1]
                    good_old = p0[st == 1]
                    if len(good_new) > 5:
                        slam_dx = np.mean(good_new[:, 0] - good_old[:, 0])
                        slam_dy = np.mean(good_new[:, 1] - good_old[:, 1])

            # --- 3. Sensor Fusion (Kalman-like Heuristic Update) ---
            if ai_score >= CONFIDENCE_THRESHOLD:
                # High confidence: Hard reset to absolute position
                current_lat, current_lon = ai_lat, ai_lon
                source = "CVGL-UPDATE"
                p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **FEATURE_PARAMS)
            else:
                # Low confidence: Integrate relative SLAM shift
                current_lat = last_known_lat - (slam_dy * PIXEL_TO_DEGREE)
                current_lon = last_known_lon + (slam_dx * PIXEL_TO_DEGREE)
                source = "SLAM-DRIFT "

                if old_gray is not None and p0 is not None:
                    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **LK_PARAMS)
                    if p1 is not None:
                        p0 = p1[st == 1].reshape(-1, 1, 2)

            # Update State & Telemetry
            last_known_lat, last_known_lon = current_lat, current_lon
            trajectory_coords.append((current_lon, current_lat))
            old_gray = frame_gray.copy()

            # Send to hardware
            send_gps_to_autopilot(mav_conn, current_lat, current_lon)

            # Profiling
            fps = 1.0 / (time.time() - start_time)
            logger.info(
                f"[{source}] Frame {frame_count:04d} | Conf: {ai_score:.2f} | Pos: {current_lat:.6f}, {current_lon:.6f} | {fps:.1f} FPS")

    except KeyboardInterrupt:
        logger.warning("Mission aborted by user.")
    finally:
        cap.release()
        print("-" * 70)
        logger.info("Video stream closed.")
        export_kml(trajectory_coords, KML_OUTPUT)


if __name__ == "__main__":
    main()