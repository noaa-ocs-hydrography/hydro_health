"""Class engine for iteratively filling gaps in bathymetric/lidar raster data using Dask and Xarray."""

from contextlib import ExitStack
import math
import shutil
import tempfile
import pathlib
import gc
from pathlib import Path
import re

import numpy as np
import xarray as xr
import rioxarray
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
import dask
from scipy.ndimage import uniform_filter, binary_fill_holes
from upath import UPath
import s3fs

from hydro_health.helpers.tools import get_config_item
from hydro_health.engines.Engine import Engine

# Global Base Paths
INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


def focal_fill_block(block: np.ndarray, w=3) -> np.ndarray:
    """
    Performs a single, efficient, nan-aware focal mean on a NumPy array block.
    Designed to be mapped across Dask chunks safely inside workers.
    """
    block = block.astype(np.float32)
    nan_mask = np.isnan(block)

    # Sum valid data within the window
    data_sum = uniform_filter(np.nan_to_num(block, nan=0.0), size=w, mode="constant", cval=0.0)
    
    # Count number of valid pixels within the window
    valid_count = uniform_filter((~nan_mask).astype(np.float32), size=w, mode="constant", cval=0.0)

    with np.errstate(invalid='ignore', divide='ignore'):
        filled = data_sum / valid_count

    return np.where(nan_mask, filled, block)


def _chunked_fill_holes(block: np.ndarray) -> np.ndarray:
    """
    Performs binary hole filling per-chunk to avoid OOM errors on massive rasters.
    """
    return binary_fill_holes(block.astype(bool))


def _matches_target_grid(crs, transform, target_crs, target_res) -> bool:
    """Check for a north-up raster on the shared target pixel grid."""
    return (
        crs == target_crs
        and transform.a == target_res
        and transform.e == -target_res
        and transform.b == 0
        and transform.d == 0
        and abs(transform.c / target_res - round(transform.c / target_res)) < 1e-9
        and abs(transform.f / target_res - round(transform.f / target_res)) < 1e-9
    )


def _raster_matches_target(path: str, target_crs, target_res) -> bool:
    try:
        with rasterio.open(path) as source:
            return _matches_target_grid(source.crs, source.transform, target_crs, target_res)
    except rasterio.errors.RasterioIOError:
        return False


def _warp_to_target_grid(source, target_crs, target_res):
    """Build a block-readable view on the shared target grid."""
    if source.crs is None:
        raise ValueError(f"Source raster has no CRS: {source.name}")

    left, bottom, right, top = transform_bounds(source.crs, target_crs, *source.bounds)
    first_col = math.floor(left / target_res)
    last_col = math.ceil(right / target_res)
    first_row = math.floor(-top / target_res)
    last_row = math.ceil(-bottom / target_res)
    return WarpedVRT(
        source,
        crs=target_crs,
        transform=from_origin(first_col * target_res, -first_row * target_res, target_res, target_res),
        width=last_col - first_col,
        height=last_row - first_row,
        resampling=Resampling.bilinear,
        dtype="float32",
        nodata=np.nan,
    )


def _publish_target_raster(input_path, output_path, task_tmp_dir, publish_to_s3, target_crs, target_res):
    """Publish an existing raster, warping it locally when its grid differs."""
    staged_path = input_path
    with rasterio.open(input_path) as source:
        if not _matches_target_grid(source.crs, source.transform, target_crs, target_res):
            staged_path = str(Path(task_tmp_dir) / "target_grid.tif")
            with _warp_to_target_grid(source, target_crs, target_res) as warped:
                copy_raster(
                    warped, staged_path, driver="GTiff", compress="LZW",
                    tiled=True, BIGTIFF="IF_SAFER",
                )

    if publish_to_s3 and staged_path.startswith("s3://"):
        s3fs.S3FileSystem().copy(staged_path, output_path)
    elif publish_to_s3:
        s3fs.S3FileSystem().put(staged_path, output_path)
    else:
        shutil.copyfile(staged_path, output_path)



def _process_gap_fill(params: list) -> tuple:
    """Worker function: Performs iterative focal fill on a single raster using Dask and rioxarray."""
    (input_path, output_path, max_iters, chunk_size, local_tmp_dir,
     is_aws, overwrite, is_dts, target_crs, target_res) = params
    target_crs = CRS.from_user_input(target_crs)
    raster_name = Path(input_path).name
    expected_path = UPath(output_path)
    
    # An existing raster can be reused only if its grid meets the current settings.
    if not overwrite and expected_path.exists() and _raster_matches_target(
        output_path, target_crs, target_res
    ):
        Engine.write_message_dask(f"[SKIP] Gap fill already processed for {raster_name}. Output exists.", OUTPUTS)
        return True, str(output_path)
        
    Engine.write_message_dask(f"Worker attempting gap fill for: {raster_name}", OUTPUTS)

    with tempfile.TemporaryDirectory(dir=local_tmp_dir) as task_tmp_dir:
        try:
            da_chunk = {"x": chunk_size, "y": chunk_size}
            
            with rioxarray.open_rasterio(input_path, chunks=da_chunk, masked=is_dts) as ds:
                da = ds.isel(band=0).astype("float32")
                if is_dts:
                    # Distance to shore can be positive or zero.
                    da = da.where(np.isfinite(da) & (da >= 0))
                else:
                    nodata = ds.rio.nodata
                    land_mask = (da > 0)
                    if nodata is not None:
                        if isinstance(nodata, (float, np.floating)) and np.isnan(nodata):
                            land_mask = land_mask & da.notnull()
                            da = da.where(da.notnull() & (da != 0.0))
                        else:
                            land_mask = land_mask & (da != nodata)
                            da = da.where((da != nodata) & (da != 0.0))
                    else:
                        da = da.where(da != 0.0)

                # Skip if empty
                if not da.notnull().any().compute().item():
                    detailed_msg = f"Skipped {raster_name} - no valid data remaining."
                    Engine.write_message_dask(f"[SKIP] {detailed_msg}", OUTPUTS)
                    return False, detailed_msg

                # Map hole filling across Dask chunks
                valid_mask_da = da.notnull()
                with dask.config.set(scheduler='single-threaded'):
                    allowed_footprint_da = valid_mask_da.data.map_overlap(
                        _chunked_fill_holes,
                        depth={0: 10, 1: 10},
                        boundary="reflect",
                        dtype=bool
                    )
                
                allowed_da = xr.DataArray(allowed_footprint_da, coords=da.coords, dims=da.dims)
                nan_mask_da = ~valid_mask_da
                interior_gaps_exist = (nan_mask_da & allowed_da).any().compute(scheduler='single-threaded').item()
                
                if interior_gaps_exist:
                    for _ in range(max_iters):
                        da_prev = da
                        window_size = 5
                        margin = window_size // 2 
                        
                        with dask.config.set(scheduler='single-threaded'):
                            filled_data = da.data.map_overlap(
                                focal_fill_block,
                                depth={0: margin, 1: margin},
                                boundary="reflect",
                                dtype=da.dtype,
                                w=window_size
                            )
                            da_filled = xr.DataArray(filled_data, coords=da.coords, dims=da.dims)
                            
                        da = xr.where(np.isnan(da_prev), da_filled, da_prev)

                    da = da.where(allowed_da)
                else:
                    Engine.write_message_dask(f"[INFO] No interior gaps in {raster_name}.", OUTPUTS)

                if not is_dts:
                    da = da.where(~land_mask & (da < 0))
                da = da.expand_dims(dim="band")
                da.rio.write_crs(ds.rio.crs, inplace=True)
                da.rio.write_transform(ds.rio.transform(), inplace=True)
                da.rio.write_nodata(np.nan, inplace=True)
                
                publish_to_s3 = is_aws or expected_path.protocol == "s3"
                on_target_grid = _matches_target_grid(ds.rio.crs, ds.rio.transform(), target_crs, target_res)
                needs_staging = publish_to_s3 or not on_target_grid
                filled_path = str(Path(task_tmp_dir) / "filled_tmp.tif") if needs_staging else output_path
                with dask.config.set(scheduler='single-threaded'):
                    da.rio.to_raster(filled_path, lock=False, compress="LZW", recalc_transform=False)

                if needs_staging:
                    _publish_target_raster(
                        filled_path, output_path, task_tmp_dir, publish_to_s3, target_crs, target_res,
                    )

                return True, f"Gap fill complete for: {raster_name}"

        except Exception as e:
            return False, f"Failed gap fill for {raster_name}: {e}"
        finally:
            gc.collect()

def _process_combine_group(params: list) -> tuple:
    """Worker function: Combines and averages multiple overlapping Lidar datasets."""
    (group_files, output_path, chunk_size, local_tmp_dir,
     is_aws, overwrite, is_dts, target_crs, target_res) = params
    target_crs = CRS.from_user_input(target_crs)
    expected_path = UPath(output_path)
    
    # An existing raster can be reused only if its grid meets the current settings.
    if not overwrite and expected_path.exists() and _raster_matches_target(
        output_path, target_crs, target_res
    ):
        Engine.write_message_dask(f"[SKIP] Combined Lidar already processed. Output exists: {output_path}", OUTPUTS)
        return True, f"Already exists: {output_path}"
        
    file_count = len(group_files)
    Engine.write_message_dask(f"Starting combine task for {file_count} files -> {output_path}", OUTPUTS)
    
    try:
        publish_to_s3 = is_aws or expected_path.protocol == "s3"
        with tempfile.TemporaryDirectory(dir=local_tmp_dir) as task_tmp_dir, ExitStack() as rasters:
            if file_count == 1:
                _publish_target_raster(
                    group_files[0], output_path, task_tmp_dir, publish_to_s3, target_crs, target_res,
                )
                return True, f"Saved single dataset to {output_path}"

            das = []
            for path in group_files:
                source = rasters.enter_context(rasterio.open(path))
                if not _matches_target_grid(source.crs, source.transform, target_crs, target_res):
                    source = rasters.enter_context(_warp_to_target_grid(source, target_crs, target_res))
                da = rasters.enter_context(rioxarray.open_rasterio(
                    source, chunks={"x": chunk_size, "y": chunk_size}, masked=is_dts,
                ))
                if is_dts:
                    da = da.where(np.isfinite(da) & (da >= 0))
                else:
                    if da.rio.nodata is not None:
                        da = da.where(da != da.rio.nodata)
                    da = da.where(da != 0.0)

                # Use integer grid indices to match pixels exactly across source rasters.
                first_col = round(source.transform.c / target_res)
                first_row = round(-source.transform.f / target_res)
                da = da.assign_coords(
                    x=first_col + np.arange(source.width),
                    y=first_row + np.arange(source.height),
                )
                das.append(da)

            first_col = min(da.x.values[0] for da in das)
            last_col = max(da.x.values[-1] for da in das)
            first_row = min(da.y.values[0] for da in das)
            last_row = max(da.y.values[-1] for da in das)
            req_width = int(last_col - first_col + 1)
            req_height = int(last_row - first_row + 1)
            total_pixels = req_width * req_height

            if total_pixels > 2_500_000_000:
                return False, f"Grid is too large: {req_width}x{req_height} ({total_pixels} pixels)."

            aligned_das = xr.align(*das, join="outer")
            stacked = xr.concat(aligned_das, dim="dataset")
            combined = stacked.mean(dim="dataset", skipna=True)
            if not is_dts:
                combined = combined.where(combined < 0, np.nan)
            
            # Include grid cells between disjoint footprints and convert indices to pixel centers.
            combined = combined.reindex(
                x=np.arange(first_col, last_col + 1),
                y=np.arange(first_row, last_row + 1),
            )
            combined = combined.assign_coords(
                x=(combined.x + 0.5) * target_res,
                y=-(combined.y + 0.5) * target_res,
            )
            combined.rio.write_crs(target_crs, inplace=True)
            combined.rio.write_transform(
                from_origin(first_col * target_res, -first_row * target_res, target_res, target_res),
                inplace=True,
            )
            combined.rio.write_nodata(np.nan, inplace=True)

            tmp_dst_path = str(Path(task_tmp_dir) / "combined_tmp.tif") if publish_to_s3 else output_path
            with dask.config.set(scheduler='single-threaded'):
                combined.rio.to_raster(tmp_dst_path, lock=False, compress="LZW", recalc_transform=False)

            if publish_to_s3:
                s3fs.S3FileSystem().put(tmp_dst_path, output_path)

            return True, f"Combined {file_count} datasets and saved to {output_path}"
            
    except Exception as e:
        return False, f"Failed combining datasets: {e}"
    finally:
        gc.collect()


class LidarGapFillEngine(Engine):
    """
    Engine dedicated solely to iteratively filling gaps (NoData holes) 
    in bathymetric/lidar raster data using distributed Dask architecture.
    """

    def __init__(self, param_lookup: dict, output_prefix: str | bool = False) -> None:
        """Initialize configurations and environment for gap filling."""
        super().__init__()
        self.param_lookup = param_lookup
        self.output_prefix = output_prefix
        
        # Setup local temp dir mapping to ensure EC2 limits aren't exceeded
        self.local_tmp_dir = pathlib.Path(str(Path.home() / "hydro_health_local_tmp" / "gap_fill_tmp"))
        self.local_tmp_dir.mkdir(parents=True, exist_ok=True)
        
        self.is_aws = param_lookup.get('env', 'local') in ['remote', 'aws']
        
        self.inputs_dir = INPUTS

    def _resolve_paths(self, region: str) -> None:
        """Resolve paths dynamically for aws or local environments and the given eco region."""
        self.outputs_dir = OUTPUTS / self.output_prefix / region if self.output_prefix else OUTPUTS / region
        self.write_message(f"LidarGapFillEngine resolved outputs_dir for region {region}: {self.outputs_dir}", OUTPUTS)

        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        s3_dir_base = f"s3://{bucket}/{region}"

        # Setup standard data directories
        tiled_lidar_dir = get_config_item('MODEL', 'TILED_LIDAR_PROC')
        self.tiled_lidar_dir = UPath(f"{s3_dir_base}/{tiled_lidar_dir}") if self.is_aws else UPath(self.outputs_dir / tiled_lidar_dir)

        filled_out_dir = get_config_item('TERRAIN', 'FILLED_DIR')
        self.filled_out_dir = UPath(f"{s3_dir_base}/{filled_out_dir}") if self.is_aws else UPath(self.outputs_dir / filled_out_dir)

        combined_lidar_dir = get_config_item('TERRAIN', 'COMBINED_LIDAR_DIR')
        self.combined_lidar_dir = UPath(f"{s3_dir_base}/{combined_lidar_dir}") if self.is_aws else UPath(self.outputs_dir / combined_lidar_dir)

        self.filled_dts_dir = self.filled_out_dir / "DTS"
        self.combined_dts_dir = self.combined_lidar_dir / "DTS"

        if not self.is_aws:
            self.tiled_lidar_dir.mkdir(parents=True, exist_ok=True)
            self.filled_out_dir.mkdir(parents=True, exist_ok=True)
            self.combined_lidar_dir.mkdir(parents=True, exist_ok=True)
            self.filled_dts_dir.mkdir(parents=True, exist_ok=True)
            self.combined_dts_dir.mkdir(parents=True, exist_ok=True)

    def _execute_gap_fill(self, max_iters: int, chunk_size: int) -> None:
        """Glob inputs and distribute gap fill tasks via Dask."""
        self.write_message(f"Globbing inputs from directory: {self.tiled_lidar_dir}", OUTPUTS)
        
        files_to_process = []
        for ext in ["*.tif", "*.tiff"]:
            files_to_process.extend(list(self.tiled_lidar_dir.rglob(ext)))

        if not files_to_process:
            self.write_message("No rasters found to gap fill.", OUTPUTS)
            return

        self.write_message(f"Queuing {len(files_to_process)} gap fill tasks...", OUTPUTS)
        
        params_list = []
        for f in files_to_process:
            is_dts = f.stem.upper().endswith("_DTS")
            output_dir = self.filled_dts_dir if is_dts else self.filled_out_dir
            output_path = output_dir / f"{f.stem}_filled.tif"
            params_list.append([
                str(f),
                str(output_path),
                max_iters,
                chunk_size,
                str(self.local_tmp_dir),
                self.is_aws,
                self.overwrite,
                is_dts,
                self.target_crs,
                self.target_res,
            ])

        # Execute map cleanly outside the object logic
        futures = self.client.map(_process_gap_fill, params_list)
        results = self.client.gather(futures)

        for success, msg in results:
            if success:
                self.write_message(f"[SUCCESS] {msg}", OUTPUTS)
            else:
                self.write_message(f"[ERROR/SKIP] {msg}", OUTPUTS)
                
        self.write_message(self.log_system_metrics(), OUTPUTS)

    def _execute_combine_lidar(self, chunk_size: int) -> None:
        """Glob filled inputs, group them, and distribute merge tasks via Dask."""
        self.write_message("Moving to combine datasets step...", OUTPUTS)
        
        input_paths = []
        for ext in ["*.tif", "*.tiff"]:
            input_paths.extend(list(self.filled_out_dir.rglob(ext)))
            
        # Keep each raster type in its own year/tile group.
        files_by_group = {}
        for p in input_paths:
            is_dts = p.stem.upper().endswith("_DTS_FILLED")
            if is_dts != (p.parent == self.filled_dts_dir):
                # Older runs may have written DTS with depth masks in the shared directory.
                continue

            year_match = re.search(r'(19\d{2}|20\d{2})', p.name)
            year = year_match.group(1) if year_match else "unknown_year"
            
            tile_match = re.search(r'(?<![a-zA-Z0-9])(B[A-Z0-9]{4,15})(?![a-zA-Z0-9])', p.name.upper())
            tile = tile_match.group(1) if tile_match else "unknown_tile"
            
            group_key = (year, tile, is_dts)
            files_by_group.setdefault(group_key, []).append(str(p))

        if not files_by_group:
            self.write_message("[SKIP] No datasets found to combine.", OUTPUTS)
            return

        dataset_count = sum(len(group) for group in files_by_group.values())
        self.write_message(f"Found {dataset_count} datasets across {len(files_by_group)} year/tile/raster type groups.", OUTPUTS)
        
        params_list = []
        for (year, tile, is_dts), group_files in files_by_group.items():
            file_count = len(group_files)
            if file_count == 1:
                year_out_filename = f"combined1_{Path(group_files[0]).name}"
            else:
                product_name = "DTS" if is_dts else "lidar"
                year_out_filename = f"combined{file_count}_{year}_{tile}_{product_name}.tif"

            output_dir = self.combined_dts_dir if is_dts else self.combined_lidar_dir
            output_path = output_dir / year_out_filename
            params_list.append([
                group_files,
                str(output_path),
                chunk_size,
                str(self.local_tmp_dir),
                self.is_aws,
                self.overwrite,
                is_dts,
                self.target_crs,
                self.target_res,
            ])

        # Execute map cleanly outside the object logic
        futures = self.client.map(_process_combine_group, params_list)
        results = self.client.gather(futures)

        for success, msg in results:
            if success:
                self.write_message(f"[SUCCESS] {msg}", OUTPUTS)
            else:
                self.write_message(f"[ERROR/SKIP] {msg}", OUTPUTS)
                
        self.write_message(self.log_system_metrics(), OUTPUTS)

    def run(self, max_iters: int = 5, chunk_size: int = 1024) -> None:
        """Main entry point for evaluating directories and processing rasters in parallel."""
        env = self.param_lookup.get('env', 'local')
        
        try:
            self.setup_dask(env, n_workers=10, threads_per_worker=1, memory_limit="10GB") 
            
            for eco_region in self.param_lookup['eco_regions'].value:
                self._resolve_paths(eco_region)
                
                # Step 1: Execute Iterative Gap Fill
                self._execute_gap_fill(max_iters, chunk_size)
                
                # Step 2: Combine and Average Matching LiDAR Groups
                self._execute_combine_lidar(chunk_size)
                
        finally:
            self.cleanup_resources(OUTPUTS)
