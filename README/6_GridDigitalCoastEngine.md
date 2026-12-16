# GridDigitalCoastEngine

An asynchronous spatial cookie-cutter engine that clips large-scale DigitalCoast Virtual Rasters (VRTs) down into standardized grid footprints matching the underlying BlueTopo tile coordinate system.

## 💡 Overview

The `GridDigitalCoastEngine` acts as an extraction bridge between DigitalCoast survey mosaics and BlueTopo grid schemes. It scans regional `ER_*` ecoregion directories for approved provider VRTs across three supported data types:

- **`DigitalCoast`**: Standard elevation/bathymetric VRTs (`mosaic_<DC_DATA_TYPE>_<YEAR>_<PROVIDER>.vrt`, e.g., `mosaic_NCMP_2019_DEM_NOAA_NGS_69338.vrt`) stored under `<DIGITALCOAST_SUBFOLDER>/DigitalCoast/`[cite: 1].
- **`Digital_Coast_Manual_Downloads`**: Manually acquired survey VRTs stored under `<DIGITALCOAST_SUBFOLDER>/Digital_Coast_Manual_Downloads/`.
- **`DistanceToShore`**: Distance-to-shore rasters (`*_DTS.vrt`) located across both `DigitalCoast/` and `Digital_Coast_Manual_Downloads/`, sharing the spatial footprint and shapefile index of their parent DEM survey.

For each approved VRT, the engine resolves the parent survey directory (`<YEAR>_<PROVIDER>`), locates its `tileindex*.shp` (falling back to any non-hidden `.shp` in the survey folder), dissolves geometries on the fly, aligns coordinate reference systems, and clips intersecting BlueTopo tiles into compressed, overview-enabled GeoTIFFs (`<base_stem>_<tile_id>.tiff` or `<base_stem>_<tile_id>_DTS.tiff`).

The tool supports two execution environments based on `param_lookup['env']`:
- **Cloud Mode (S3-to-S3, e.g., `'aws'`):** Deploys a parallel Dask strategy to stream VRTs via `/vsis3/`, builds cutline boundaries in memory via `/vsimem/`, warps tiles to a local temp file, validates against empty NoData warps, builds overviews, and uploads valid outputs back to S3.
- **Local Mode (`'local'` / `'remote'`):** Performs direct local disk sweeps across attached storage paths via `pathlib` and Dask workers.

---

## ⚙️ Core Architecture & Configuration

- **Base Class:** Inherits from `Engine` (`hydro_health.engines.Engine`).
- **Configuration Keys (`get_config_item`):**
  - `SHARED`: `OUTPUT_BUCKET`, `MASTER_GRIDS` (resolved relative to `<repo_root>/inputs/`), `TILES`
  - `BLUETOPO`: `SUBFOLDER`
  - `DIGITALCOAST`: `SUBFOLDER`, `TILED_SUBFOLDER`
- **Provider & Dataset Filtering:**
  - Isolates `*_DTS.vrt` files exclusively for `data_type='DistanceToShore'` and excludes them from standard runs.
  - Strips any trailing `_DTS` suffix, parses the survey directory from index `2:` (`'_'.join(base_stem.split('_')[2:])` -> `<YEAR>_<PROVIDER>`) and the provider name from index `3:` (`'_'.join(base_stem.split('_')[3:])` -> `<PROVIDER>`), and validates case-insensitively against `get_approved_providers(ecoregion_stem)`.
- **Incremental Execution:** Checks whether each target `.tiff` already exists in S3 or on disk before warping, skipping completed tiles automatically.
- **Memory Protection & GDAL Hooks (S3 Workers):**
  - Caps internal GDAL block cache (`gdal.SetCacheMax(536870912)`) at $512\text{ MB}$ per worker process and enables `gdal.UseExceptions()`.
  - Configures virtual filesystem options for S3 streaming and random writes:
    - `CPL_VSIL_USE_TEMP_FILE_FOR_RANDOM_WRITE=YES`
    - `CPL_VSIL_S3_WRITE_SUPPORT=YES`

---

## 🛠️ Module-Level Functions

### `_grid_single_vrt_s3(params)`
- **What it does:** Clips a single remote S3 VRT into intersecting BlueTopo tiles and uploads valid GeoTIFFs back to S3.
- **The Specifics:**
  1. Opens the VRT over `/vsis3/` and resolves its survey shapefile folder (`'_'.join(base_stem.split('_')[2:])`, stripping any `_DTS` suffix).
  2. Searches for `tileindex*.shp` (falling back to the first `.shp` match), downloads sidecar files (`.shp`, `.shx`, `.dbf`, `.prj`) into a temporary directory, reprojects to the BlueTopo CRS if needed, and dissolves the survey footprint (`union_all()` with `unary_union` fallback).
  3. Filters `blue_topo_gdf` to tiles present in the ecoregion's `BlueTopo/` directory that intersect the dissolved survey geometry.
  4. Writes each intersecting BlueTopo polygon to an in-memory GeoJSON cutline (`/vsimem/`) and runs `gdal.Warp` with `512x512` tiling, `DEFLATE` compression, and band-appropriate predictors (`PREDICTOR=3` for `Float32`/`Float64`, `PREDICTOR=2` for integer).
  5. Runs `_is_raster_empty` post-warp to discard `1x1` placeholders or pure-NoData edge tiles before building `[2, 4, 8]` `BILINEAR` overviews and uploading to `<ecoregion_prefix>/<TILED_SUBFOLDER>/<tile_id>/`.
- **Inputs:** `params` (`list`): `[vrt_s3_path, ecoregion_prefix, bluetopo_grids, blue_topo_gdf, param_lookup]`.
- **Outputs:** `str`: Status message confirming VRT completion, missing shapefile skip, or error details.

### `_grid_single_vrt_local(params)`
- **What it does:** Clips a single local VRT into matching BlueTopo tile GeoTIFFs on disk.
- **The Specifics:** Mirrors `_grid_single_vrt_s3` using local `pathlib` paths for shapefile discovery (ignoring dot-prefixed hidden `.shp` files on fallback) and output creation under `<ecoregion>/<TILED_SUBFOLDER>/<tile_id>/`, `/vsimem/` GeoJSON cutlines, post-warp empty raster filtering, and `[2, 4, 8]` `BILINEAR` overview generation.
- **Inputs:** `params` (`list`): `[vrt_path, ecoregion, bluetopo_grids, blue_topo_gdf, param_lookup]`.
- **Outputs:** `str`: Status message confirming VRT completion, missing shapefile skip, or error details.

### Helper Functions
- **`_is_dts_vrt(stem)`:** Case-insensitively checks whether a VRT stem ends with `_DTS`.
- **`_strip_dts_suffix(stem)`:** Removes a trailing `_DTS` suffix when resolving provider names and parent survey shapefile folders.
- **`_build_output_filename(vrt_stem, tile_id)`:** Formats output filenames as `<base_stem>_<tile_id>.tiff` for standard VRTs and `<base_stem>_<tile_id>_DTS.tiff` for DistanceToShore VRTs.
- **`_get_warp_params(ds)`:** Inspects band 1 of the VRT to preserve its native NoData value (defaulting to `-9999`) and select `PREDICTOR=3` (floating-point) or `PREDICTOR=2` (integer) `DEFLATE` creation options with `512x512` blocks.
- **`_is_raster_empty(ds, nodata_val=-9999)`:** Verifies that a warped dataset is valid, larger than `1x1`, has at least 1 band, and contains non-NoData values via `ComputeRasterMinMax(False)` before saving or uploading.

---

## 🛠️ Method Reference

### `run(output_prefix, data_type='DigitalCoast')`
- **What it does:** Main execution entry point that validates `data_type`, initializes Dask, broadcasts the BlueTopo master grid, and routes execution to S3 or local processing.
- **The Specifics:** Reads the master grids GeoPackage (`INPUTS / MASTER_GRIDS`, layer `TILES`) and calls `self.client.scatter([blue_topo_gdf], broadcast=True)` to share the `GeoDataFrame` across all Dask workers without redundant disk or network reads.
- **Inputs:**
  - `output_prefix` (`str`): Optional sub-prefix under the S3 bucket or output directory containing `ER_*` ecoregion folders.
  - `data_type` (`str`): Target dataset to process. Must be one of `'DigitalCoast'`, `'Digital_Coast_Manual_Downloads'`, or `'DistanceToShore'`.

### `process_s3_vrt_gridding(blue_topo_gdf_future, outputs, data_type, output_prefix)`
- **What it does:** Discovers ecoregions, BlueTopo grid folders, and approved VRTs in S3 and dispatches `_grid_single_vrt_s3` tasks across Dask.
- **The Specifics:** Searches both `DigitalCoast/` and `Digital_Coast_Manual_Downloads/` when `data_type == 'DistanceToShore'`, or the single matching folder otherwise. Filters VRTs by `_is_dts_vrt()` and `get_approved_providers()`, logging skipped unapproved providers via `self.write_message()`.

### `process_local_vrt_gridding(blue_topo_gdf_future, outputs, data_type, output_prefix)`
- **What it does:** Discovers local `ER_*` ecoregion directories, available BlueTopo grid subdirectories, and approved VRTs on disk, dispatching `_grid_single_vrt_local` tasks across Dask.
- **The Specifics:** Mirrors S3 folder discovery (`DigitalCoast/` and `Digital_Coast_Manual_Downloads/` for `DistanceToShore`, single folder otherwise) and filters VRTs by `_is_dts_vrt()` and `get_approved_providers()`.

---

## 🚀 Quick Start / Usage Example

```python
from hydro_health.engines.GridDigitalCoastEngine import GridDigitalCoastEngine

# 1. Establish runtime settings context
param_lookup = {
    'env': 'aws',
    'output_directory': MockField('/var/outputs/tiled_grid')
}

# 2. Run all three datasets sequentially
for data_type in ['DigitalCoast', 'Digital_Coast_Manual_Downloads', 'DistanceToShore']:
    grid_engine = GridDigitalCoastEngine(param_lookup=param_lookup)
    grid_engine.run(output_prefix='model_variables/Prediction', data_type=data_type)

# Or run a single target dataset on demand:
dts_engine = GridDigitalCoastEngine(param_lookup=param_lookup)
dts_engine.run(output_prefix='model_variables/Prediction', data_type='DistanceToShore')