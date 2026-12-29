# BlueTopoEngine

A high-performance, cross-platform geospatial data pipeline designed to ingest, process, resample, derive, and format bathymetric layers from NOAA's National Bathymetry Source (NBS) **BlueTopo** dataset.

This engine provides unified execution across both **local desktop environments (Windows)** and **distributed AWS cloud architectures (EC2/S3)**.

---

## 💡 Overview

The updated `BlueTopoEngine` manages parallel raster processing using **Dask** across dual operational environments:

- **Local Mode:** Streams data directly to localized output directories while leveraging local hardware for parallel Dask execution.
- **AWS Mode:** Orchestrates an isolated S3-to-S3 workflow using ephemeral local NVMe/scratch storage (`~/scratch_tmp/BlueTopoEngine`) for temp processing, streaming public NOAA bathymetry directly into private AWS S3 destinations.

---

## ⚙️ Core Architecture & Updates

- **Base Class:** Inherits from `Engine` (`hydro_health.engines.Engine`).
- **Environment Support:** Handles unified execution paths via the `env` runtime parameter (`'aws'` vs. `'local'`).
- **Execution Paradigm:** Parallel worker distribution via Dask (`_process_tile` orchestrator).
- **Storage Interface:** Hybrid memory-safe disk-streaming using isolated `TemporaryDirectory` blocks, GDAL VRTs, and memory-mapped block windows.
- **Cloud Integration:** Anonymous access to NOAA's public `noaa-ocs-nationalbathymetry-pds` bucket, with automated export and older-version pruning in private target AWS S3 buckets.

---

## 🛠️ Key Technical Features

1. **Smart Resampling & Reprojection (`resample_and_reproject`)**
   - Grid-aligns tiles to `target_res` and standardizes NoData to `-9999.0` across all bands.
   - Isolates Elevation ($B1$) & Uncertainty ($B2$) using **Average** when downsampling, **Bilinear** when upsampling, and **Nearest Neighbor** when already at `target_res`; forces Contributor Metadata ($B3$) through **Nearest Neighbor** resampling.
   - Stitches bands back using zero-RAM GDAL Virtual Format (VRT) streaming.
   - Safely preserves and restores PAM XML Raster Attribute Tables (RAT) across thread-safe execution contexts.

2. **Derivatives & Quality Analysis (`create_catzoc_*`, `create_survey_end_date_tiff`, `create_slope`)**
   - **ISS All / Latest:** Scrapes XML GDAL attribute tables using `lxml.etree` to score initial survey quality across all or the most recent survey parameters.
   - **Survey End Date:** Maps contributor attributes to output integer temporal grids representing survey end years.
   - **Slope:** Computes surface slopes utilizing GDAL's DEM processing API with edge computation enabled (`computeEdges=True`) and converts the result to a COG.

3. **Memory-Safe Land Masking (`set_ground_to_nodata`)**
   - Uses Rasterio block-window iteration (`block_windows`) to convert positive above-water elevation ($\ge 0$) to NoData (`-9999`) without loading full raster grids into RAM *(currently handled upstream in the pre-processor rather than `_process_tile`)*.

4. **Band Splitting & COG Optimization (`multiband_to_singleband`, `finalize_cog`)**
   - Splits multi-band rasters into separate single-band COGs (`_unc` for uncertainty).
   - Generates strict Cloud-Optimized GeoTIFFs (COGs) with internal DEFLATE compression, floating-point predictors (`PREDICTOR=3`), nearest-neighbor overviews (`OVERVIEW_RESAMPLING=NEAREST`), and 512x512 tiling.

---

## 🛠️ Method Reference

### Entry Point

- `_process_tile(param_inputs)`: Static Dask worker dispatching execution for individual tiles. Runs downloads, resampling, quality scoring, slope derivation, band extraction, and S3 uploads.

### Core Engine Methods

- `run(tile_gdf, output_prefix, resolution)`: Main pipeline entry point. Parses boundary targets, configures environment-specific Dask clusters, submits tile processing tasks, writes run manifests, and emits metric telemetry via `hibase_logging`.
- `download_nbs_tile(tile_id, ecoregion_id, output_prefix, temp_folder)`: Downloads source TIFF/XML assets directly from NOAA's S3 repository to local or temporary paths, pruning older dated local files when running locally.
- `resample_and_reproject(tiff_file_path, target_res)`: Warps 3-band source tiles to target spatial grid scales while standardizing NoData to `-9999.0` and preserving integrity across discrete and continuous bands.
- `create_catzoc_all(tiff_file_path, increased_scale)`: Calculates Initial Survey Scores (ISS) for all combined survey areas via GDAL RAT parsing and finalizes as a COG.
- `create_catzoc_latest(tiff_file_path, increased_scale)`: Calculates Initial Survey Scores (ISS) specifically filtered by the most recent non-interpolated survey date and finalizes as a COG.
- `create_survey_end_date_tiff(tiff_file_path)`: Produces a COG GeoTIFF mapping pixel coverage to the year the survey was finalized.
- `create_slope(tiff_file_path)`: Derives physical slope rasters from elevation bands with `computeEdges=True` and finalizes as a COG.
- `set_ground_to_nodata(tiff_file_path)`: Masks above-water pixels ($\ge 0$) to `-9999` using chunked window streaming.
- `rename_multiband(tiff_file_path)`: Renames the 3-band tile to an intermediate `*_mb.tiff` prior to band splitting.
- `multiband_to_singleband(tiff_file_path, band)`: Extracts individual bands into distinct single-band COGs.
- `finalize_cog(tiff_path)`: Converts intermediate raster files into strict Cloud-Optimized GeoTIFF layout formats.
- `upload_current_tiles_to_s3(tile_folder, temp_folder)`: Syncs output rasters to the designated destination S3 bucket and deletes older dated versions of the same tile.

---

## 🚀 Usage Example

```python
from hydro_health.helpers.tools import Param

# 1. Define configuration dictionary (AWS or Local)
param_lookup = {
    'env': 'aws',  # Options: 'aws' or 'local'
    'eco_regions': Param(['ER_3']),
    'output_directory': Param(OUTPUTS),
}

# 2. Instantiate unified engine
engine = BlueTopoEngine(param_lookup=param_lookup)

# 3. Execute pipeline across target resolutions
engine.run(
    tile_gdf=boundaries_gdf,
    output_prefix="regional_model",
    resolution=[8],
)