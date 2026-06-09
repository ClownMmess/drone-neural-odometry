import argparse
import logging
import sys
from pathlib import Path

import geopandas as gpd
import fiona

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Enable KML driver support in Fiona (disabled by default for writing)
fiona.drvsupport.supported_drivers['KML'] = 'rw'


def convert_gpkg_to_kml(input_path: Path, output_path: Path) -> None:
    """
    Converts a GeoPackage (.gpkg) file containing mission metadata
    into a standard Google Earth KML file.

    Args:
        input_path: Path to the source .gpkg file.
        output_path: Path to the destination .kml file.
    """
    logger.info(f"Reading spatial data from: {input_path}")

    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    try:
        # Load spatial database
        gdf = gpd.read_file(input_path)

        # Reproject to standard GPS coordinate system (WGS84 / EPSG:4326)
        if gdf.crs is None or gdf.crs.to_epsg() != 4326:
            logger.info("Reprojecting geometries to EPSG:4326 (WGS84)...")
            gdf = gdf.to_crs(epsg=4326)

        logger.info(f"Exporting data to KML: {output_path}")

        # Save to KML
        gdf.to_file(str(output_path), driver='KML')
        logger.info("Conversion completed successfully.")

    except Exception as e:
        logger.error(f"Failed to convert spatial data: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Standard CLI argument parsing
    parser = argparse.ArgumentParser(
        description="Convert drone mission metadata from GeoPackage (.gpkg) to KML."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("000013_mission-metadata.gpkg"),
        help="Path to the input .gpkg file."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ground_truth_mission.kml"),
        help="Path to the output .kml file."
    )

    args = parser.parse_args()

    convert_gpkg_to_kml(args.input, args.output)