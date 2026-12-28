"""Class for reading and warping TIFF files using parallel processing"""

import os
import re
import gc
import shutil
import psutil
import pathlib
import tempfile
import logging
import numpy as np
import geopandas as gpd
import rasterio
import s3fs
from pathlib import Path
from dask.distributed import as_completed
from osgeo import gdal
from scipy.ndimage import uniform_filter
from rasterio.warp import transform_bounds
from shapely.geometry import box
from upath import UPath

from hydro_health.helpers.tools import get_config_item
from hydro_health.engines.Engine import Engine

logger = logging.getLogger(__name__)

INPUTS = pathlib.Path(__file__).resolve().parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).resolve().parents[3] / 'outputs'


def _mask_land_values(gdal_dst_str: str, src_str: str, nodata: float) -> None:
    """Masks cells with values greater than 0 (land values) to nodata."""
    dst_path_obj = pathlib.Path(gdal_dst_str)
    masked_tmp = str(dst_path_obj.with_name(f"{dst_path_obj.stem}_masked{dst_path_obj.suffix}"))

    Engine.write_message_dask(f"[MASKING LAND] {os.path.basename(src_str)} (values > 0 -> {nodata})", OUTPUTS)

    try:
        with rasterio.open(gdal_dst_str) as src:
            kwargs = src.meta.copy()
            kwargs.update({
                'nodata': nodata,
                'dtype': 'float32',
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512,
                'compress': 'lzw',
                'bigtiff': 'yes'
            })

            with rasterio.Env(CHECK_DISK_FREE_SPACE="FALSE"):
                with rasterio.open(masked_tmp, 'w', **kwargs) as dst:
                    for _, window in src.block_windows(1):
                        for band in src.indexes:
                            data = src.read(band, window=window).astype(np.float32, copy=False)
                            # Replace finite non-nodata cells greater than 0 (land) with nodata
                            land_mask = (data != nodata) & np.isfinite(data) & (data > 0)
                            if np.any(land_mask):
                                data[land_mask] = nodata
                            dst.write(data, band, window=window)

        if os.path.exists(gdal_dst_str):
            os.remove(gdal_dst_str)
        shutil.move(masked_tmp, gdal_dst_str)
    except Exception:
        if os.path.exists(masked_tmp):
            os.remove(masked_tmp)
        raise


def _apply_tsm_smoothing(gdal_dst_str: str, src_str: str, warp_opts: dict) -> None:
    """Applies uniform filter smoothing to a raster dataset."""
    tmp_ds = gdal.Open(gdal_dst_str)
    pixel_size = tmp_ds.GetGeoTransform()[1]
    tmp_ds = None

    mem = psutil.virtual_memory()
    Engine.write_message_dask(f"[SMOOTHING INIT] {os.path.basename(src_str)} | Sys RAM: {mem.percent}% ({mem.used / 1024**3:.1f}GB / {mem.total / 1024**3:.1f}GB)", OUTPUTS)

    radius_pixels = int(2000 / abs(pixel_size))
    size = radius_pixels * 2 + 1

    dst_path_obj = pathlib.Path(gdal_dst_str)
    smoothed_tmp = str(dst_path_obj.with_name(f"{dst_path_obj.stem}_smoothed{dst_path_obj.suffix}"))

    with rasterio.open(gdal_dst_str) as src:
        kwargs = src.meta.copy()
        kwargs.update({
            'nodata': warp_opts['dstNodata'],
            'dtype': 'float32',
            'tiled': True,
            'blockxsize': 512,
            'blockysize': 512,
            'compress': 'lzw',
            'bigtiff': 'yes'
        })
        nodata = kwargs['nodata']

        block_size = 1024
        total_chunks_x = (src.width + block_size - 1) // block_size
        total_chunks_y = (src.height + block_size - 1) // block_size
        total_chunks = total_chunks_x * total_chunks_y
        current_chunk = 0

        with rasterio.Env(CHECK_DISK_FREE_SPACE="FALSE"):
            with rasterio.open(smoothed_tmp, 'w', **kwargs) as dst:
                for y in range(0, src.height, block_size):
                    for x in range(0, src.width, block_size):

                        current_chunk += 1
                        if current_chunk % max(1, total_chunks // 10) == 0 or current_chunk == total_chunks:
                            mem = psutil.virtual_memory()
                            Engine.write_message_dask(f"[PROGRESS] {os.path.basename(src_str)} Smoothing: Chunk {current_chunk}/{total_chunks} | Sys RAM: {mem.percent}%", OUTPUTS)

                        core_width = min(block_size, src.width - x)
                        core_height = min(block_size, src.height - y)
                        window = rasterio.windows.Window(x, y, core_width, core_height)

                        read_xoff = max(0, x - radius_pixels)
                        read_yoff = max(0, y - radius_pixels)
                        read_right = min(src.width, x + core_width + radius_pixels)
                        read_bottom = min(src.height, y + core_height + radius_pixels)

                        read_window = rasterio.windows.Window(
                            read_xoff,
                            read_yoff,
                            read_right - read_xoff,
                            read_bottom - read_yoff
                        )

                        for band in src.indexes:
                            values = src.read(band, window=read_window, masked=True)
                            valid = ~np.ma.getmaskarray(values) & np.isfinite(values.data)
                            array = np.where(valid, values, 0).astype(np.float32)
                            valid_mask = valid.astype(np.float32)
                            smoothed = uniform_filter(array, size=size, mode='constant', cval=0.0)
                            weights = uniform_filter(valid_mask, size=size, mode='constant', cval=0.0)

                            with np.errstate(divide='ignore', invalid='ignore'):
                                final_array = np.where(weights > 0, smoothed / weights, nodata)

                            row_offset = int(y - read_yoff)
                            col_offset = int(x - read_xoff)
                            core_array = final_array[row_offset:row_offset + core_height, col_offset:col_offset + core_width]

                            dst.write(core_array.astype(kwargs['dtype']), band, window=window)

    if os.path.exists(gdal_dst_str):
        os.remove(gdal_dst_str)
    shutil.move(smoothed_tmp, gdal_dst_str)


def _warp_to_cutline(src_path: str, dst_path: str, cutline_path: str, task_tmp_dir: str, is_aws: bool, target_crs: str, target_res: float, is_tsm: bool, mask_land: bool = False) -> None:
    """Helper to handle GDAL Warp boilerplate."""

    src_str = str(src_path)
    dst_str = str(dst_path)

    if is_aws and src_str.startswith('s3://'):
        src_str = src_str.replace('s3://', '/vsis3/')

    if is_aws:
        gdal_dst_str = str(pathlib.Path(task_tmp_dir) / "warp_tmp.tif")
    else:
        gdal_dst_str = dst_str

    warp_opts = {
        'cutlineDSName': cutline_path,
        'warpOptions': ['CUTLINE_ALL_TOUCHED=TRUE', 'UNIFIED_SRC_NODATA=NO'],
        'creationOptions': [
            'TILED=YES',
            'BLOCKXSIZE=512',
            'BLOCKYSIZE=512',
            'COMPRESS=LZW',
            'BIGTIFF=YES',
            'NUM_THREADS=1'
        ],
        'multithread': False,
        'warpMemoryLimit': 1024,
        'outputType': gdal.GDT_Float32,
        'resampleAlg': 'bilinear',
        'dstSRS': target_crs,
        'dstNodata': -9999.0,
        'xRes': target_res,
        'yRes': target_res,
        'cropToCutline': any(k in os.path.basename(src_str).lower() for k in ["tsm", "sed", "hurr"]),
    }

    try:
        ds = gdal.Warp(gdal_dst_str, src_str, **warp_opts)

        if ds is None:
            raise RuntimeError(f"gdal.Warp returned None for {os.path.basename(src_str)}")

        ds = None

        # Mask land cells (> 0) to nodata for LiDAR and BlueTopo bathymetry rasters
        if mask_land:
            _mask_land_values(gdal_dst_str, src_str, warp_opts['dstNodata'])

        if is_tsm:
            _apply_tsm_smoothing(gdal_dst_str, src_str, warp_opts)

        if is_aws:
            fs = s3fs.S3FileSystem()
            fs.put(gdal_dst_str, dst_str)
            Engine.write_message_dask(f"[SUCCESS] Wrote to S3 successfully: {os.path.basename(dst_str)}", OUTPUTS)
            if os.path.exists(gdal_dst_str):
                os.remove(gdal_dst_str)
        else:
            Engine.write_message_dask(f"[SUCCESS] Wrote locally successfully: {os.path.basename(dst_str)}", OUTPUTS)

    except Exception as e:
        Engine.write_message_dask(f"[ERROR] GDAL Warp/Upload failed for {os.path.basename(src_str)}! Exception: {e}", OUTPUTS)
        raise e
    finally:
        if hasattr(gdal, 'VSICurlClearCache'):
            gdal.VSICurlClearCache()


def _prepare_prediction_raster(params: list) -> tuple | None:
    """Check whether a source needs warping and return the inputs for the warp."""

    raster_path, mask_bounds, output_path, cutline_path, is_aws, target_crs, target_res, local_tmp_dir, overwrite, mask_land = params
    raster_name = pathlib.Path(raster_path).name.lower()

    # Skip existing outputs when overwrite is disabled.
    if not overwrite and UPath(output_path).exists():
        Engine.write_message_dask(f"[SKIP] Output already exists for {raster_name}. Skipping computation.", OUTPUTS)
        return

    open_path = str(raster_path)
    if is_aws and open_path.startswith('s3://'):
        open_path = open_path.replace('s3://', '/vsis3/')

    try:
        with rasterio.open(open_path) as src:
            raster_crs = src.crs
            raster_bounds = src.bounds
    except Exception as e:
        Engine.write_message_dask(f"[ERROR] Could not open {raster_name} with rasterio. File might be corrupted: {e}", OUTPUTS)
        return

    if raster_crs is not None:
        try:
            target_crs_obj = rasterio.crs.CRS.from_string(target_crs)
            if raster_crs != target_crs_obj:
                left, bottom, right, top = transform_bounds(raster_crs, target_crs_obj, *raster_bounds)
            else:
                left, bottom, right, top = raster_bounds
        except Exception as e:
            Engine.write_message_dask(f"[WARNING] Failed to transform bounds for {raster_name}: {e}. Bypassing intersection check for safety.", OUTPUTS)
            left, bottom, right, top = None, None, None, None
    else:
        left, bottom, right, top = raster_bounds

    bounds_geom = box(min(left, right), min(bottom, top), max(left, right), max(bottom, top)) if left is not None else None

    if bounds_geom is not None:
        try:
            mask_box = box(*mask_bounds)
            if not mask_box.intersects(bounds_geom):
                Engine.write_message_dask(f"[SKIP] Bounding box does not intersect prediction raster {raster_name}.", OUTPUTS)
                return
        except Exception as e:
            Engine.write_message_dask(f"[WARNING] Bounding box check failed for {raster_name}: {e}", OUTPUTS)
            return

    try:
        size_bytes = UPath(raster_path).stat().st_size
    except (OSError, ValueError, KeyError) as exc:
        Engine.write_message_dask(f"[WARNING] Could not determine size for {raster_path}: {exc}. Queuing last in batch.", OUTPUTS)
        size_bytes = float("inf")

    return size_bytes, (raster_path, output_path, cutline_path, is_aws, target_crs, target_res, local_tmp_dir, mask_land)


def _process_prediction_raster(params: tuple, file_number: int, total_files: int) -> tuple[str, bool]:
    """Warp one raster and return its output name and write status."""
    raster_path, output_path, cutline_path, is_aws, target_crs, target_res, local_tmp_dir, mask_land = params
    raster_name = pathlib.Path(raster_path).name.lower()
    output_name = pathlib.Path(output_path).name
    Engine.write_message_dask(
        f"[Task {file_number:,}/{total_files:,}] Executing warp on {raster_name}", OUTPUTS
    )
    is_tsm = "tsm" in raster_name or "strength" in raster_name

    try:
        with tempfile.TemporaryDirectory(dir=local_tmp_dir) as task_tmp_dir:
            _warp_to_cutline(
                src_path=raster_path,
                dst_path=output_path,
                cutline_path=cutline_path,
                task_tmp_dir=task_tmp_dir,
                is_aws=is_aws,
                target_crs=target_crs,
                target_res=target_res,
                is_tsm=is_tsm,
                mask_land=mask_land,
            )
    except Exception as e:
        Engine.write_message_dask(f"[ERROR] Unexpected failure during _warp_to_cutline for {raster_name}: {e}", OUTPUTS)
        return output_name, False
    finally:
        gc.collect()

    return output_name, True


class PredictionRastersEngine(Engine):
    """Class for processing prediction rasters in parallel using Dask"""

    def __init__(self, param_lookup: dict, output_prefix: str | bool = False) -> None:
        """Initialize the engine with necessary flat configurations"""
        super().__init__()

        self.param_lookup = {}
        for k, v in (param_lookup or {}).items():
            if hasattr(v, 'valueAsText') and v.valueAsText is not None:
                self.param_lookup[k] = v.valueAsText
            elif hasattr(v, 'value') and v.value is not None:
                self.param_lookup[k] = v.value
            else:
                self.param_lookup[k] = v

        self.target_res = 8.0
        self.output_prefix = output_prefix

        self.env = self.param_lookup.get('env', 'local')
        self.is_aws = self.env in ['remote', 'aws']
        self.gdal_env_vars = self.param_lookup.get('gdal_env_vars', {})

        self.local_tmp_dir = pathlib.Path(str(Path.home() / "hydro_health_local_tmp" / "prediction_tmp"))
        self.local_tmp_dir.mkdir(parents=True, exist_ok=True)

        self.inputs_dir = INPUTS

    def _resolve_paths(self, region: str) -> None:
        """Resolve paths dynamically for aws or local environments and the given eco region."""
        self.outputs_dir = OUTPUTS / self.output_prefix / region if self.output_prefix else OUTPUTS / region
        self.write_message(f"PredictionRastersEngine resolved outputs_dir for region {region}: {self.outputs_dir}", OUTPUTS)

        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        s3_dir_base = f"s3://{bucket}/{region}"

        mask_pq = get_config_item('MASK', 'PREDICTION_MASK_PQ')
        self.mask_prediction_pq = UPath(f"{s3_dir_base}/{mask_pq}") if self.is_aws else UPath(self.outputs_dir / mask_pq)

        preprocessed_dir = get_config_item('MODEL', 'PREPROCESSED_DIR')
        self.preprocessed_dir = UPath(f"{s3_dir_base}/{preprocessed_dir}") if self.is_aws else UPath(self.outputs_dir / preprocessed_dir)

        pred_out_dir = get_config_item('MODEL', 'PREDICTION_OUTPUT_DIR')
        self.prediction_out_dir = UPath(f"{s3_dir_base}/{pred_out_dir}") if self.is_aws else UPath(self.outputs_dir / pred_out_dir)

        tiled_lidar = get_config_item('MODEL', 'TILED_LIDAR_PROC')
        self.uncombined_lidar_dir = UPath(f"{s3_dir_base}/{tiled_lidar}") if self.is_aws else UPath(self.outputs_dir / tiled_lidar)

        filled_dir_path = get_config_item('TERRAIN', 'FILLED_DIR')
        self.filled_folder_name = UPath(filled_dir_path).name.lower() if filled_dir_path else "filled_tifs"

        self.preprocessed_subdirs = {
            'bluetopo': UPath(f"{s3_dir_base}/{get_config_item('PREPROCESSED', 'BLUETOPO')}") if self.is_aws else UPath(self.outputs_dir / get_config_item('PREPROCESSED', 'BLUETOPO')),
            'hurricane': UPath(f"{s3_dir_base}/{get_config_item('PREPROCESSED', 'HURRICANE')}") if self.is_aws else UPath(self.outputs_dir / get_config_item('PREPROCESSED', 'HURRICANE')),
            'lidar': UPath(f"{s3_dir_base}/{get_config_item('MODEL', 'TILED_LIDAR_DIR')}") if self.is_aws else UPath(self.outputs_dir / get_config_item('MODEL', 'TILED_LIDAR_DIR')),
            'sediment': UPath(f"{s3_dir_base}/{get_config_item('PREPROCESSED', 'SEDIMENT')}") if self.is_aws else UPath(self.outputs_dir / get_config_item('PREPROCESSED', 'SEDIMENT')),
            'tsm': UPath(f"{s3_dir_base}/{get_config_item('PREPROCESSED', 'TSM')}") if self.is_aws else UPath(self.outputs_dir / get_config_item('PREPROCESSED', 'TSM'))
        }

        if not self.is_aws:
            self.uncombined_lidar_dir.mkdir(parents=True, exist_ok=True)
            self.prediction_out_dir.mkdir(parents=True, exist_ok=True)

    def prepare_spatial_masks(self, region: str) -> tuple:
        """Process and validate geometries for prediction masks"""

        self.write_message(f"Preparing spatial masks for region {region}...", OUTPUTS)
        mask_pred_gdf = gpd.read_parquet(str(self.mask_prediction_pq))

        if hasattr(self, 'target_crs') and self.target_crs:
            if mask_pred_gdf.crs is None:
                mask_pred_gdf = mask_pred_gdf.set_crs(self.target_crs)
            elif mask_pred_gdf.crs != self.target_crs:
                mask_pred_gdf = mask_pred_gdf.to_crs(self.target_crs)

        mask_pred_gdf['geometry'] = mask_pred_gdf.geometry.make_valid().buffer(0)
        mask_pred_gdf = mask_pred_gdf[~mask_pred_gdf.is_empty & mask_pred_gdf.geometry.notnull()]

        if mask_pred_gdf.empty:
            raise ValueError("Prediction Mask GeoDataFrame is empty after validation. Check your input geometries.")

        mask_pred_bounds = mask_pred_gdf.total_bounds
        pred_cutline_path = str(self.local_tmp_dir / f"pred_cutline_{region}.gpkg")

        mask_pred_gdf.to_file(pred_cutline_path, driver='GPKG')

        return mask_pred_bounds, pred_cutline_path

    def get_valid_source_files(self, data_types: tuple[str, ...] | None = None) -> list[tuple[str, UPath]]:
        """Scan and filter input directories for valid TIFF files"""

        potential_files = []
        self.write_message("Scanning directories for source TIFF files", OUTPUTS)

        if data_types is None:
            data_types = tuple(self.preprocessed_subdirs)
        for data_type in data_types:
            directory = self.preprocessed_subdirs[data_type]
            self.write_message(f"-> [{data_type.upper()}] Scanning: {directory}", OUTPUTS)
            if directory.exists() or self.is_aws:
                found_files = [f for f in directory.rglob("*") if f.suffix.lower() in ['.tif', '.tiff']]
                if not found_files:
                    self.write_message("   [WARNING] No .tif or .tiff files found here.", OUTPUTS)
                else:
                    self.write_message(f"   Found {len(found_files)} potential TIFF files.", OUTPUTS)
                    potential_files.extend((data_type, f) for f in found_files)

        excluded_folders = {self.filled_folder_name, 'filled_tifs', 'filled_lidar'}
        self.write_message(f"Applying Exclusion Rules (Folders to skip: {excluded_folders})", OUTPUTS)

        valid_source_files = []
        excluded_count = 0
        excluded_by_folder_counts = {folder: 0 for folder in excluded_folders}

        for data_type, f in potential_files:
            if "sand_mud_mask" in f.name:
                excluded_count += 1
                continue

            skip_file = False
            for folder in excluded_folders:
                if folder in f.parts:
                    excluded_by_folder_counts[folder] += 1
                    excluded_count += 1
                    skip_file = True
                    break

            if skip_file:
                continue

            valid_source_files.append((data_type, f))

        self.write_message(f"Excluded {excluded_count} total files.", OUTPUTS)
        self.write_message(f"Remaining valid source files: {len(valid_source_files)}", OUTPUTS)

        return valid_source_files

    def _process_source_batch(self, data_types: tuple[str, ...], mask_pred_bounds, pred_cutline_path: str) -> None:
        """Filter, queue, and warp a batch of prediction raster source types on the active Dask cluster."""
        self.write_message(f"Processing prediction sources: {', '.join(data_types)}", OUTPUTS)
        prediction_files = self.get_valid_source_files(data_types)

        self.write_message(f"Building task stream for {len(prediction_files)} files...", OUTPUTS)

        params_list = []
        for data_type, file_path in prediction_files:
            raster_name = file_path.name.lower()
            base_out = self.uncombined_lidar_dir if "mosaic" in raster_name else self.prediction_out_dir
            output_path = base_out / file_path.name

            # BlueTopo bathy files end with an 8-digit date (e.g., BlueTopo_BF2GP2KR_20260824.tiff),
            # excluding derived products like _slope or _DTS.
            is_bluetopo_bathy = (
                data_type == "bluetopo"
                and bool(re.search(r"_\d{8}$", file_path.stem))
            )
            mask_land = data_type == "lidar" or is_bluetopo_bathy

            params_list.append([
                str(file_path),
                mask_pred_bounds,
                str(output_path),
                pred_cutline_path,
                self.is_aws,
                self.target_crs,
                self.target_res,
                str(self.local_tmp_dir),
                self.overwrite,
                mask_land,
            ])

        warp_params = []
        if params_list:
            checks = self.client.map(_prepare_prediction_raster, params_list)
            eligible = (item for item in self.client.gather(checks) if item is not None)
            warp_params = [params for _, params in sorted(eligible, key=lambda item: (item[0], item[1][0]))]

        total_files = len(warp_params)
        self.write_message(f"Prediction files to warp in this batch: {total_files:,}", OUTPUTS)
        if warp_params:
            futures = [
                self.client.submit(
                    _process_prediction_raster, params, number, total_files,
                    priority=-number,
                )
                for number, params in enumerate(warp_params, start=1)
            ]
            outputs_written = 0
            completed_tasks = as_completed(futures, with_results=True)
            for finished, (_, (output_name, written)) in enumerate(completed_tasks, start=1):
                outputs_written += written
                status = "Wrote" if written else "Failed to write"
                self.write_message(
                    f"[{finished:,}/{total_files:,} finished | "
                    f"{outputs_written:,}/{total_files:,} written] {status} {output_name}",
                    OUTPUTS,
                )

    def run(self) -> None:
        """Main entry point for processing prediction rasters in parallel"""

        self.write_message("Initializing Cluster and Processing Masks", OUTPUTS)

        try:
            regions = self.param_lookup.get('eco_regions', [])
            if not isinstance(regions, list):
                regions = [regions]

            for idx, eco_region in enumerate(regions):
                region_str = str(eco_region).strip("[]'\" ")
                self.write_message(f"--- Starting Pipeline for Ecoregion: {region_str} ---", OUTPUTS)
                self.write_message(self.log_system_metrics(), OUTPUTS)

                self._resolve_paths(region_str)
                mask_pred_bounds, pred_cutline_path = self.prepare_spatial_masks(region_str)

                # 1. Process BlueTopo and LiDAR first, then Hurricane and Sediment with 12 workers
                self.setup_dask(self.env, n_workers=16, threads_per_worker=2, memory_limit="20GB")
                for data_types in (("bluetopo", "lidar"), ("hurricane", "sediment")):
                    self._process_source_batch(data_types, mask_pred_bounds, pred_cutline_path)

                # 2. Switch to 1 worker and 1 thread for TSM processing last
                self.write_message("Switching Dask cluster to 1 worker and 1 thread for TSM processing...", OUTPUTS)
                self.cleanup_resources(OUTPUTS)
                self.setup_dask(self.env, n_workers=1, threads_per_worker=1, memory_limit="10GB")
                self._process_source_batch(("tsm",), mask_pred_bounds, pred_cutline_path)

                # Clean up before starting the next ecoregion's 12-worker cluster
                if idx < len(regions) - 1:
                    self.cleanup_resources(OUTPUTS)

                self.write_message(f"--- Finished Ecoregion: {region_str} ---", OUTPUTS)
                self.write_message(self.log_system_metrics(), OUTPUTS)

        finally:
            self.write_message("Processing Complete. Shutting down Dask cluster to free memory.", OUTPUTS)
            self.cleanup_resources(OUTPUTS)