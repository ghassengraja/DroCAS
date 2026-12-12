#!/usr/bin/env python3
"""
Offline Reference Pyramid Preparation Workflow
================================================
Prepares high-performance, tiled reference artifacts with lossless overviews
for both Edge-Centric (Rasterio windowed reader) and Cloud HBase ingestion.

Key Requirements:
  - Preserves the original reference image (read-only access).
  - Generates tiled 256x256 GeoTIFF with lossless LZW compression (predictor=2).
  - Builds overview levels for factors 2, 4, 8, 16, 32 using 'average' resampling.
  - Properly preserves validity / alpha band information.
  - Generates pyramid metadata JSON mapping levels to pixel spacings and extents.
  - Optionally exports individual level GeoTIFFs for direct Spark GeoTrellis ingestion.
  - Validates block layout, overview availability, and native pixel preservation.
"""

import os
import sys
import math
import json
import time
import argparse
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_INPUT_TIF = os.path.join(BASE_DIR, "data", "SAT", "ref_transparent_mosaic_group1.tif")
DEFAULT_OUTPUT_TIF = os.path.join(BASE_DIR, "data", "SAT", "ref_tiled_pyramid.tif")
DEFAULT_METADATA_JSON = os.path.join(BASE_DIR, "data", "SAT", "ref_pyramid_metadata.json")
DEFAULT_LEVELS_DIR = os.path.join(BASE_DIR, "data", "SAT", "pyramid")


def inspect_geotiff(tif_path: str) -> dict:
    """Reads GeoTIFF metadata without loading pixel data into RAM."""
    import rasterio
    with rasterio.open(tif_path) as src:
        overviews = [src.overviews(i) for i in src.indexes]
        block_shapes = src.block_shapes
        meta = {
            "path": tif_path,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtypes": src.dtypes,
            "crs": str(src.crs),
            "bounds": {
                "left": src.bounds.left,
                "bottom": src.bounds.bottom,
                "right": src.bounds.right,
                "top": src.bounds.top,
            },
            "transform": list(src.transform),
            "pixel_spacing_x": abs(src.transform.a),
            "pixel_spacing_y": abs(src.transform.e),
            "driver": src.driver,
            "is_tiled": src.is_tiled,
            "block_shapes": block_shapes,
            "compression": src.profile.get("compress", "none"),
            "nodata": src.nodata,
            "overviews": overviews[0] if overviews else [],
            "file_size_bytes": os.path.getsize(tif_path) if os.path.exists(tif_path) else 0,
        }
    return meta


def build_tiled_pyramid(
    input_path: str,
    output_path: str,
    tile_size: int = 256,
    factors: list = None,
    resampling_method: str = "average",
    chunk_rows: int = 2048,
    export_levels_dir: str = None,
    metadata_out: str = None
) -> dict:
    """
    Creates a tiled GeoTIFF with internal overviews in a memory-bounded streaming fashion.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    if factors is None:
        factors = [2, 4, 8, 16, 32]
    if os.path.realpath(input_path) == os.path.realpath(output_path) or (
        os.path.exists(output_path) and os.path.samefile(input_path, output_path)
    ):
        raise ValueError("Output must not overwrite the original mosaic")
    if tile_size != 256 or sorted(set(factors)) != factors or any(f <= 1 for f in factors):
        raise ValueError("Use 256-cell blocks and increasing, distinct overview factors > 1")
    if metadata_out and os.path.realpath(metadata_out) in (os.path.realpath(input_path), os.path.realpath(output_path)):
        raise ValueError("Metadata must have a separate output path")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"[*] Reading source metadata: {input_path}")
    src_meta = inspect_geotiff(input_path)
    print(f"    Dimensions: {src_meta['width']} x {src_meta['height']} pixels, {src_meta['count']} bands")
    print(f"    Pixel Spacing: {src_meta['pixel_spacing_x']:.5f} m x {src_meta['pixel_spacing_y']:.5f} m")
    print(f"    CRS: {src_meta['crs']}")
    print(f"    Source Tiled: {src_meta['is_tiled']}, Block Shape: {src_meta['block_shapes'][0]}")

    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            tiled=True,
            blockxsize=tile_size,
            blockysize=tile_size,
            compress="lzw",
            predictor=2,
            interleave="pixel"
        )

        print(f"[*] Streaming copy into tiled format ({tile_size}x256 blocks, LZW predictor=2)...")
        t0_copy = time.perf_counter()
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.colorinterp = src.colorinterp
            # Copy in horizontal strip chunks to keep RAM usage bounded (e.g. chunk_rows x width)
            for row_off in range(0, src.height, chunk_rows):
                num_rows = min(chunk_rows, src.height - row_off)
                win = Window(0, row_off, src.width, num_rows)
                chunk = src.read(window=win)
                dst.write(chunk, window=win)
        t_copy_sec = time.perf_counter() - t0_copy
        print(f"[+] Tiled base layer written in {t_copy_sec:.2f} s.")

    # Build internal overviews
    print(f"[*] Building internal overviews (factors: {factors}, resampling: {resampling_method})...")
    t0_ovr = time.perf_counter()
    resample_enum = getattr(Resampling, resampling_method)

    with rasterio.open(output_path, "r+") as dst:
        dst.build_overviews(factors, resample_enum)
        dst.update_tags(ns="rio_overview", resampling=resampling_method, factors=json.dumps(factors))
    t_ovr_sec = time.perf_counter() - t0_ovr
    print(f"[+] Overviews constructed in {t_ovr_sec:.2f} s.")

    # Calculate level metadata mapping
    native_spacing = src_meta["pixel_spacing_x"]
    level_info = []

    # GeoTrellis zoom ordering: highest zoom = native (factor 1), lowest zoom = coarsest
    # For factors [2, 4, 8, 16, 32], we have 6 levels:
    # Zoom 5 -> Factor 1
    # Zoom 4 -> Factor 2
    # Zoom 3 -> Factor 4
    # Zoom 2 -> Factor 8
    # Zoom 1 -> Factor 16
    # Zoom 0 -> Factor 32
    max_zoom = len(factors)
    all_factors = [1] + sorted(factors)
    all_factors_desc = sorted(all_factors, reverse=True)

    for zoom, factor in enumerate(all_factors_desc):
        lvl_w = int(math.ceil(src_meta["width"] / float(factor)))
        lvl_h = int(math.ceil(src_meta["height"] / float(factor)))
        spacing_x = src_meta["pixel_spacing_x"] * src_meta["width"] / lvl_w
        spacing_y = src_meta["pixel_spacing_y"] * src_meta["height"] / lvl_h
        lvl_spacing = max(spacing_x, spacing_y)
        tile_cols = int(math.ceil(lvl_w / float(tile_size)))
        tile_rows = int(math.ceil(lvl_h / float(tile_size)))
        total_tiles = tile_cols * tile_rows

        level_info.append({
            "zoom": zoom,
            "downsample_factor": factor,
            "width": lvl_w,
            "height": lvl_h,
            "pixel_spacing_m": lvl_spacing,
            "pixel_spacing_x": spacing_x,
            "pixel_spacing_y": spacing_y,
            "bounds": src_meta["bounds"],
            "path": os.path.abspath(os.path.join(export_levels_dir, f"level_{zoom}_factor_{factor}.tif")) if export_levels_dir else None,
            "tile_size": tile_size,
            "layout_cols": tile_cols,
            "layout_rows": tile_rows,
            "total_tiles": total_tiles,
        })

    pyramid_metadata = {
        "source_image": input_path,
        "tiled_pyramid_image": output_path,
        "crs": src_meta["crs"],
        "bounds": src_meta["bounds"],
        "transform": src_meta["transform"],
        "native_dimensions": {"width": src_meta["width"], "height": src_meta["height"]},
        "native_pixel_spacing_m": native_spacing,
        "bands": src_meta["count"],
        "levels": level_info,
        "overview_factors": factors,
        "resampling_method": resampling_method,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if metadata_out:
        os.makedirs(os.path.dirname(os.path.abspath(metadata_out)), exist_ok=True)
        with open(metadata_out, "w") as f:
            json.dump(pyramid_metadata, f, indent=2)
        print(f"[+] Pyramid metadata saved to {metadata_out}")

    # Optionally export individual level GeoTIFFs for Spark ingestion
    if export_levels_dir:
        os.makedirs(export_levels_dir, exist_ok=True)
        print(f"[*] Exporting matching level GeoTIFFs to {export_levels_dir} for Spark HBase ingestion...")
        with rasterio.open(output_path) as src_pyr:
            for lvl in level_info:
                factor = lvl["downsample_factor"]
                zoom = lvl["zoom"]
                lvl_path = os.path.join(export_levels_dir, f"level_{zoom}_factor_{factor}.tif")

                out_h = lvl["height"]
                out_w = lvl["width"]

                # Copy the actual overview grid, including its ceil-rounded
                # dimensions and affine transform. Preserve the original extent.
                open_options = {} if factor == 1 else {"overview_level": factors.index(factor)}
                with rasterio.open(output_path, **open_options) as level_src:
                    lvl_profile = level_src.profile.copy()
                    lvl_profile.update(tiled=True, blockxsize=tile_size, blockysize=tile_size,
                                       compress="lzw", predictor=2)
                    with rasterio.open(lvl_path, "w", **lvl_profile) as dst_lvl:
                        dst_lvl.colorinterp = level_src.colorinterp
                        for _, win in dst_lvl.block_windows(1):
                            dst_lvl.write(level_src.read(window=win), window=win)

                print(f"    Exported Level {zoom} (Factor {factor}): {out_w}x{out_h} px -> {lvl_path}")

    return pyramid_metadata


def validate_prepared_pyramid(
    original_path: str,
    pyramid_path: str,
    metadata_path: str = None,
    expected_factors: list = None
) -> bool:
    """
    Validates block layout, overview availability, and native-resolution pixel preservation.
    """
    import rasterio

    print("=" * 70)
    print("  VALIDATING PREPARED REFERENCE PYRAMID")
    print("=" * 70)

    if not os.path.exists(pyramid_path):
        print(f"[!] FAILED: Pyramid file does not exist: {pyramid_path}")
        return False

    if expected_factors is None:
        if metadata_path and os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r") as f:
                    meta_json = json.load(f)
                    expected_factors = meta_json.get("overview_factors", [2, 4, 8, 16, 32])
            except Exception:
                expected_factors = [2, 4, 8, 16, 32]
        else:
            expected_factors = [2, 4, 8, 16, 32]

    with rasterio.open(original_path) as orig, rasterio.open(pyramid_path) as pyr:
        # 1. Dimensions & Bands
        print(f"[*] Checking dimensions: {pyr.width}x{pyr.height} (orig: {orig.width}x{orig.height})...")
        if pyr.width != orig.width or pyr.height != orig.height:
            print("[!] ERROR: Dimension mismatch!")
            return False
        if pyr.count != orig.count:
            print(f"[!] ERROR: Band count mismatch ({pyr.count} vs {orig.count})!")
            return False
        print("    PASS: Dimensions and band count match exactly.")

        # 2. CRS and Transform
        print(f"[*] Checking CRS and Transform...")
        if str(pyr.crs) != str(orig.crs):
            print(f"[!] ERROR: CRS mismatch ({pyr.crs} vs {orig.crs})!")
            return False
        for a, b in zip(pyr.transform, orig.transform):
            if abs(a - b) > 1e-6:
                print(f"[!] ERROR: Transform mismatch ({pyr.transform} vs {orig.transform})!")
                return False
        print("    PASS: CRS and geotransform match.")

        # 3. Block Layout
        print(f"[*] Checking tiling layout: is_tiled={pyr.is_tiled}, block_shapes={pyr.block_shapes[0]}...")
        if not pyr.is_tiled or any(shape != (256, 256) for shape in pyr.block_shapes):
            print(f"[!] ERROR: Expected tiled 256x256, got {pyr.block_shapes}!")
            return False
        print("    PASS: 256x256 block layout verified.")

        # 4. Overviews
        ovrs = pyr.overviews(1)
        print(f"[*] Checking overview factors: found {ovrs}...")
        expected_ovrs = expected_factors
        # GDAL reports rounded effective factors for odd-sized rasters.
        if any(len(pyr.overviews(i)) != len(expected_ovrs) for i in pyr.indexes):
            print(f"[!] ERROR: Overviews missing! Found: {ovrs}, Expected: {expected_ovrs}")
            return False
        for index, factor in enumerate(expected_ovrs):
            with rasterio.open(pyramid_path, overview_level=index) as level:
                if level.width != math.ceil(orig.width / factor) or level.height != math.ceil(orig.height / factor):
                    print(f"[!] ERROR: Overview {index} does not match factor {factor}")
                    return False
        print(f"    PASS: Overviews {expected_ovrs} present.")

        # 5. Native Pixel Exact Match
        if pyr.dtypes != orig.dtypes or pyr.colorinterp != orig.colorinterp or pyr.nodata != orig.nodata:
            print("[!] ERROR: Pixel type, colour interpretation, or nodata differs")
            return False
        if str(pyr.profile.get("compress", "")).lower() != "lzw" or pyr.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR") != "2":
            print("[!] ERROR: Expected lossless LZW with predictor=2")
            return False
        print(f"[*] Checking every native pixel in bounded strips...")
        from rasterio.windows import Window
        sample_windows = [Window(0, row, orig.width, min(256, orig.height - row))
                          for row in range(0, orig.height, 256)]
        for idx, win in enumerate(sample_windows, 1):
            orig_data = orig.read(window=win)
            pyr_data = pyr.read(window=win)
            diff = np.abs(orig_data.astype(np.int32) - pyr_data.astype(np.int32))
            max_diff = np.max(diff)
            if max_diff != 0:
                print(f"[!] ERROR: Window #{idx} differs by max diff {max_diff}!")
                return False
        print("    PASS: Native resolution pixels match the original image exactly.")

        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path) as handle:
                metadata = json.load(handle)
            for info in metadata.get("levels", []):
                path = info.get("path")
                if not path:
                    continue
                factor = info["downsample_factor"]
                options = {} if factor == 1 else {"overview_level": expected_ovrs.index(factor)}
                if not os.path.exists(path):
                    print(f"[!] ERROR: Exported level is missing: {path}")
                    return False
                with rasterio.open(pyramid_path, **options) as internal, rasterio.open(path) as exported:
                    if (exported.width, exported.height, exported.crs, exported.transform, exported.colorinterp) != (
                            internal.width, internal.height, internal.crs, internal.transform, internal.colorinterp):
                        print(f"[!] ERROR: Exported grid differs: {path}")
                        return False
                    if any(shape != (256, 256) for shape in exported.block_shapes):
                        return False
                    for _, win in exported.block_windows(1):
                        if not np.array_equal(exported.read(window=win), internal.read(window=win)):
                            print(f"[!] ERROR: Exported pixels differ: {path}")
                            return False

    print("[+] ALL PYRAMID VALIDATION CHECKS PASSED SUCCESSFULLY!\n")
    return True


def main():
    import math
    parser = argparse.ArgumentParser(description="Offline Reference Pyramid Preparation")
    parser.add_argument("--input", default=DEFAULT_INPUT_TIF, help="Path to input original GeoTIFF")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_TIF, help="Path to output tiled pyramid GeoTIFF")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile block dimension (default: 256)")
    parser.add_argument("--overviews", default="2,4,8,16,32", help="Comma-separated overview factors")
    parser.add_argument("--resampling", default="average", help="Overview resampling method (default: average)")
    parser.add_argument("--metadata-out", default=DEFAULT_METADATA_JSON, help="Path to output metadata JSON")
    parser.add_argument("--export-levels-dir", default=DEFAULT_LEVELS_DIR, help="Directory to export matching level GeoTIFFs")
    parser.add_argument("--info-only", action="store_true", help="Print input metadata and exit")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing pyramid and exit")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output if present")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[!] Input GeoTIFF not found: {args.input}")
        sys.exit(1)

    if args.info_only:
        meta = inspect_geotiff(args.input)
        print(json.dumps(meta, indent=2))
        return

    if args.validate_only:
        success = validate_prepared_pyramid(args.input, args.output, args.metadata_out)
        sys.exit(0 if success else 1)

    if os.path.exists(args.output) and not args.force:
        print(f"[!] Output file already exists: {args.output}")
        print("    Use --force to overwrite or --validate-only to inspect.")
        sys.exit(1)

    factors = [int(f.strip()) for f in args.overviews.split(",") if f.strip()]
    build_tiled_pyramid(
        input_path=args.input,
        output_path=args.output,
        tile_size=args.tile_size,
        factors=factors,
        resampling_method=args.resampling,
        export_levels_dir=args.export_levels_dir,
        metadata_out=args.metadata_out
    )

    sys.exit(0 if validate_prepared_pyramid(args.input, args.output, args.metadata_out) else 1)


if __name__ == "__main__":
    main()
