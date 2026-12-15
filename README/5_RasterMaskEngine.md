# RasterMaskEngine

A high-performance geospatial raster mask generation engine designed to rasterize ecoregion boundaries, combine multi-source virtual mosaics into classification training images, and generate vector Parquet boundaries and intersecting subgrids across both **Local** and **AWS S3** environments.

## 💡 Overview

The `RasterMaskEngine` creates targeted binary and categorical masks used to structure machine learning workflows. Depending on the target environment (`use_s3` or `param_lookup['env']`), it routes execution through either a **Dask worker pool** for local disk processing or an **asynchronous worker swarm** via `ProcessPoolExecutor` to stream cloud-hosted master VRTs, check geographic presence, and map data parameters across three categorical classifications:
- **Value 0:** NoData (Exterior zones or unmeasured footprints).
- **Value 1:** Active Area (Cells located inside the specified Ecoregion perimeter but containing no measured data).
- **Value 2:** Valid Hydro-Data (Cells within the ecoregion boundary that possess verified bathymetric measurements).

---

## ⚙️ Core Architecture & State

- **Base Class:** Inherits from `Engine` (`hydro_health.engines.Engine`).
- **Dual-Environment Execution:** Controlled via `use_s3` (or inferred automatically from `param_lookup['env']` when set to `'aws'`, `'s3'`, `'cloud'`, or `'prod'`).
- **Spatial Reference Constraints:** Enforces standard coordinate metrics via **`EPSG:32617`** (WGS 84 / UTM Zone 17N) across calculations.
- **Process Isolation Overrides:** Mutes internal PROJ library cache allocations (`PROJ_LIB_CACHE=OFF`, `PROJ_NETWORK=OFF`) and locks single-threaded GDAL/OMP execution per worker across the multiprocessing framework to eliminate deadlock conditions.

---

## 🛠️ Module-Level Orchestrators

### `_set_gdal_s3_options()`
- **What it does:** Configures low-level operational environment variables optimized for multi-process virtual cloud read stability.
- **The Specifics:** Sets network thread limits, enforces long timeouts (`60s`), activates thread-safe coordinate handling, and configures an internal thread-safe project workspace layout pointing to `/tmp/proj_cache`.

### `_create_prediction_mask(param_inputs)` *(Local Dask Worker)*
- **What it does:** Rasterizes a local ecoregion polygon boundary into a tiled, compressed GeoTIFF.
- **The Specifics:** Queries `Enhanced_EcoRegions_50m` from the master GeoPackage, reprojects features from `EPSG:4326` to `EPSG:32617` in memory, calculates an $8\text{m}$ pixel grid, and burns `Value 1` into `prediction_mask_<ER>.tif`.

### `_create_training_mask(param_inputs)` *(Local Dask Worker)*
- **What it does:** Checks local VRT data presence to upgrade prediction mask cells (`1`) to training mask cells (`2`).
- **The Specifics:** Copies the local prediction mask, iterates across $4096 \times 4096$ pixel chunks, warps approved local `DigitalCoast` VRTs into memory with `dstAlpha=True`, performs bitwise presence checks, and builds nearest-neighbor overviews (`[2, 4, 8, 16]`).

### `_vrt_to_mask_worker(vrt_path, scratch_dir, geo_t, cols, rows, target_srs_wkt)` *(AWS S3 Worker)*
- **What it does:** Isolated multiprocess worker function responsible for converting a singular S3 master VRT into a detailed localized binary validation footprint.
- **The Specifics:** 1. Opens the remote VRT via `/vsis3/` and extracts the original source NoData signature.
  2. Projects and crops the target cell resolution footprint via `gdal.Warp` using a strict **Nearest Neighbor** approach.
  3. Uses the `dstAlpha=True` parameter during reprojection. This tells GDAL to generate an implicit transparency band (Band 2) that distinguishes cells containing actual data values from blank spaces.
  4. Isolates this alpha mask tracking array via `gdal.Translate` and saves it locally using high-efficiency **DEFLATE** compression and space-saving `SPARSE_OK=YES` parameters.
- **Inputs:**
  - `vrt_path` (`str`): Target remote virtual cloud path string.
  - `scratch_dir` (`pathlib.Path`): Path targeting the tracking worker's local scratch storage disk.
  - `geo_t` (`list[float]`): The standard 6-element affine transform matrix extracted from the base ecoregion file.

---

## 🛠️ Method Reference

### `run(outputs, output_prefix, manual_downloads=False)`
- **What it does:** Core orchestration method routing execution between Local (Dask) and AWS S3 (`ProcessPoolExecutor`) workflows.
- **The Specifics:**
  - **S3 Mode:** Evaluates ecoregion footprints from `Master_Grids.gpkg` matching active S3 `ER*` prefixes, builds prediction masks, locates approved provider VRTs, generates training masks, and exports vector Parquet and subgrid layers.
  - **Local Mode:** Discovers local `ER_*` directories under `outputs/`, maps `_create_prediction_mask` and `_create_training_mask` across a 3-worker Dask client, closes the client, and generates vector Parquet and subgrid layers.
- **Inputs:**
  - `outputs` (`str`): Local system file pointer logging tracking message streams.
  - `output_prefix` (`str`): Subdirectory or S3 key prefix scoping the current run.
  - `manual_downloads` (`bool`): Toggle including custom `Digital_Coast_Manual_Downloads` fallback directories in S3 mode.

### `create_s3_prediction_mask(ecoregion, output_prefix, wkt_geom)`
- **What it does:** Rasterizes vector WKT polygons into a baseline classification image and uploads to S3.
- **The Specifics:** Builds an in-memory vector database footprint using an `ogr.wkbPolygon` model. Calculates the explicit bounding frame coordinates (`GetExtent()`), determines structural cell width/height based on a uniform $8\text{m}$ grid specification, and burns the baseline classification signature (`Value 1`) across cell features via `gdal.RasterizeLayer`. Computes nearest-neighbor internal pyramid overviews (`[2, 4, 8, 16]`) before pushing the image to S3.

### `create_s3_training_mask(ecoregion, s3_vrt_paths, output_prefix, outputs)`
- **What it does:** Spins up multiprocessing workers to perform cell-by-cell classification assignments over S3 VRTs.
- **The Specifics:** Pulls the baseline prediction mask from S3 to establish spatial extents. Distributes the target VRT arrays across a 6-worker `ProcessPoolExecutor` group to generate partial alpha masks locally in `~/gdal_scratch_<ecoregion>/`. Once complete, it initializes an exhaustive nested block processing loop over a $4096 \times 4096$ pixel array size to perform bitwise optimization:
  
  $$\text{Target Mask Pixel} = \begin{cases} 2 & \text{if } \text{Prediction Pixel} = 1 \text{ AND } \text{Combined Worker Masks} > 0 \\  1 & \text{if } \text{Prediction Pixel} = 1 \text{ AND } \text{Combined Worker Masks} = 0 \\ 0 & \text{otherwise} \end{cases}$$

  It writes these updated evaluations directly to an uncompressed output file array, applies a final DEFLATE compression step, generates downsampled internal pyramids, uploads the dataset to S3, and cleans up scratch space upon success.

### `create_mask_vector_files(output_prefix, ecoregion, outputs=None, s3_files=None, er_dir=None)`
- **What it does:** Factory method orchestrating vector Parquet creation and subgrid spatial intersection for both `prediction` and `training` masks.
- **The Specifics:** Iterates over prediction and training mask GeoTIFFs, converts them to dissolved GeoParquet files via `raster_mask_to_parquet`, and generates intersecting subgrid layers via `create_subgrids`.

### `raster_mask_to_parquet(ecoregion_path, raster_path, process_type, outputs=None, output_prefix=None)`
- **What it does:** Converts a raster classification mask into a dissolved GeoDataFrame saved as GeoParquet.
- **The Specifics:** Reads the source raster (locally or via `/vsis3/`) in memory-safe $4096 \times 4096$ windows, extracts polygon features matching the target pixel value (`1` for prediction or `pilot_mode`; `2` for training), unions geometries per chunk via `shapely.union_all`, enforces topological validity (`.make_valid().buffer(0)`), and writes the result to `.parquet`.

### `create_subgrids(mask_gdf, subgrid_gpkg_path, process_type, outputs=None, s3_files=None)`
- **What it does:** Identifies model subgrid tiles intersecting the generated vector masks.
- **The Specifics:** Performs a bounding-box spatial index query against the master subgrid GeoPackage (`MODEL.SUBGRIDS_LAYER`), runs an inner spatial join (`predicate="intersects"`), deduplicates by `tile_id` (or `original_tile`), and writes `<process_type>_intersecting_subgrids` back to the local or S3-hosted GeoPackage.

### `remerge_training_mask(ecoregion, outputs)`
- **What it does:** Standalone fallback rebuilding function for S3 workflows.
- **The Specifics:** Skips intensive remote network fetching phases. It harvests pre-existing `part_*.tif` files already written to `~/gdal_scratch_<ecoregion>/` and safely runs bitwise array merges to rebuild the training mask image. Useful for manual QA adjustments or resuming interrupted workflows.

---

## 🚀 Quick Start / Usage Example

```python
from hydro_health.engines.RasterMaskEngine import RasterMaskEngine

# 1. AWS S3 Execution
s3_params = {'env': 'prod', 'eco_regions': eco_regions_param}
s3_engine = RasterMaskEngine(param_lookup=s3_params, pilot_mode=False, use_s3=True)
s3_engine.run(
    outputs="/var/log/hydro_mask_s3_run.log",
    output_prefix="run_01",
    manual_downloads=True
)

# 2. Local Dask Execution
local_params = {'env': 'local', 'output_directory': output_dir_param}
local_engine = RasterMaskEngine(param_lookup=local_params, pilot_mode=False, use_s3=False)
local_engine.run(
    outputs="/var/log/hydro_mask_local_run.log",
    output_prefix="run_01"
)