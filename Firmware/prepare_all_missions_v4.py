import argparse
import logging
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Any

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import from_bounds

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("DatasetBuilder")


# ==========================================
# Configuration Types
# ==========================================
class MissionConfig:
    """Dataclass-like structure for mission parameters."""

    def __init__(self, mission_id: str, raw_dir: Path, tif_path: Path, gpkg_path: Path,
                 xml_path: Optional[Path] = None):
        self.id = mission_id
        self.raw_dir = raw_dir
        self.tif_path = tif_path
        self.gpkg_path = gpkg_path
        self.xml_path = xml_path


# Example hardcoded missions (can be moved to a JSON/YAML config later)
DEFAULT_MISSIONS = [
    MissionConfig(
        mission_id="m1",
        raw_dir=Path("data/raw_images"),
        tif_path=Path("data/000371_orthomosaic.tif"),
        gpkg_path=Path("data/000371_image-metadata.gpkg"),
        xml_path=Path("data/000371_cameras.xml")
    )
]


# ==========================================
# Helper Functions
# ==========================================
def parse_xml_cameras(xml_path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    """
    Parses Agisoft/Metashape XML to extract yaw and pitch for each frame.
    Used for parallax compensation calculation.
    """
    cam_data: Dict[str, Dict[str, float]] = {}
    if not xml_path or not xml_path.exists():
        return cam_data

    try:
        tree = ET.parse(xml_path)
        for camera in tree.getroot().iter('camera'):
            ref = camera.find('reference')
            if ref is not None:
                label = camera.get('label')
                if not label:
                    continue

                # Normalize filename for matching
                fname = Path(label.replace('\\', '/')).name.lower()
                cam_data[fname] = {
                    'yaw': float(ref.get('yaw', 0.0)),
                    'pitch': float(ref.get('pitch', 0.0))
                }
    except Exception as e:
        logger.error(f"Failed to parse XML {xml_path}: {e}")

    return cam_data


def build_dataset(
        missions: List[MissionConfig],
        output_dir: Path,
        img_size: int = 448,
        buffer_meters: int = 80,
        assumed_altitude: float = 100.0
) -> None:
    """
    Core pipeline to generate paired Drone-Satellite dataset.
    Implements Oblique Pitch View geometric compensation (Parallax Shift).
    """
    out_drone = output_dir / "drone"
    out_sat = output_dir / "satellite"
    out_drone.mkdir(parents=True, exist_ok=True)
    out_sat.mkdir(parents=True, exist_ok=True)

    logger.info("Initializing Data Extraction Pipeline with Parallax Compensation...")
    total_pairs = 0

    for mission in missions:
        logger.info(f"--- Processing Mission: {mission.id.upper()} ---")

        if not mission.tif_path.exists() or not mission.gpkg_path.exists():
            logger.warning(f"Missing GPKG/TIF files for mission {mission.id}. Skipping.")
            continue

        # Load telemetry and camera rotations
        xml_data = parse_xml_cameras(mission.xml_path)
        if xml_data:
            logger.info(f"Loaded XML parameters for {len(xml_data)} frames.")
        else:
            logger.info("No XML found. Falling back to strict Nadir (top-down) extraction.")

        try:
            gdf = gpd.read_file(mission.gpkg_path)
        except Exception as e:
            logger.error(f"Failed to load GPKG for {mission.id}: {e}")
            continue

        # Normalize filenames in GeoDataFrame for accurate merging
        col_name = 'image_path_ofo' if 'image_path_ofo' in gdf.columns else 'filename'
        gdf['exact_file'] = gdf[col_name].apply(
            lambda x: Path(str(x).replace('\\', '/')).name.lower() if str(x) != 'nan' else ''
        )

        drone_files = [f for f in mission.raw_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg')]

        # Open satellite orthomosaic
        with rasterio.open(mission.tif_path) as src:
            gdf = gdf.to_crs(src.crs)
            mission_count = 0

            for img_path in drone_files:
                clean_drone = img_path.name.lower()
                match = gdf[gdf['exact_file'] == clean_drone]

                if match.empty:
                    continue

                geom = match.iloc[0]['geometry']
                target_x, target_y = geom.x, geom.y

                # === PARALLAX COMPENSATION (OBLIQUE VIEW GEOMETRY) ===
                if clean_drone in xml_data:
                    yaw = xml_data[clean_drone]['yaw']
                    pitch = xml_data[clean_drone]['pitch']

                    # Constrain pitch to avoid extreme horizon distortion
                    pitch = max(0.0, min(pitch, 60.0))

                    # Calculate ground shift distance using basic trigonometry
                    offset_m = assumed_altitude * math.tan(math.radians(pitch))

                    # Decompose vector into Easting (X) and Northing (Y) shifts
                    shift_x = offset_m * math.sin(math.radians(yaw))
                    shift_y = offset_m * math.cos(math.radians(yaw))

                    target_x += shift_x
                    target_y += shift_y

                # Define cropping window bounds (meters)
                bounds = (
                    target_x - buffer_meters, target_y - buffer_meters,
                    target_x + buffer_meters, target_y + buffer_meters
                )

                try:
                    # Extract tile from massive TIF efficiently without loading to RAM
                    window = from_bounds(*bounds, transform=src.transform)
                    out_image = src.read((1, 2, 3), window=window, boundless=True, fill_value=0)

                    if out_image is None or out_image.size == 0 or out_image.max() == 0:
                        continue

                    # Transpose from (C, H, W) to (H, W, C) for OpenCV compatibility
                    sat_patch = np.transpose(out_image, (1, 2, 0))
                    sat_patch = cv2.cvtColor(sat_patch, cv2.COLOR_RGB2BGR)

                    drone_img = cv2.imread(str(img_path))
                    if drone_img is None:
                        continue

                    # Standardize resolution for neural network input
                    sat_res = cv2.resize(sat_patch, (img_size, img_size))
                    drone_res = cv2.resize(drone_img, (img_size, img_size))

                    # Save paired tensors
                    save_name = f"{mission.id}_pair_{mission_count:05d}.jpg"
                    cv2.imwrite(str(out_sat / save_name), sat_res)
                    cv2.imwrite(str(out_drone / save_name), drone_res)

                    mission_count += 1
                    total_pairs += 1

                except Exception as e:
                    logger.debug(f"Crop failed for {clean_drone}: {e}")
                    continue

        logger.info(f"Completed {mission.id}. Successfully extracted {mission_count} pairs.")

    logger.info(f"PIPELINE COMPLETE. Total paired samples generated: {total_pairs}")
    logger.info(f"Dataset location: {output_dir.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UAV-Satellite Dataset Generator with Parallax Compensation")
    parser.add_argument("--output_dir", type=Path, default=Path("dataset_448_v4"), help="Target directory for dataset")
    parser.add_argument("--img_size", type=int, default=448, help="Output image resolution")
    parser.add_argument("--buffer", type=int, default=80, help="Crop radius in meters")
    parser.add_argument("--altitude", type=float, default=100.0, help="Assumed flight altitude in meters")

    args = parser.parse_args()

    # Run pipeline
    build_dataset(
        missions=DEFAULT_MISSIONS,
        output_dir=args.output_dir,
        img_size=args.img_size,
        buffer_meters=args.buffer,
        assumed_altitude=args.altitude
    )