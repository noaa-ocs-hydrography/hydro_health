import os
import gc
import tempfile
import pathlib
import shutil
import s3fs
import numpy as np
import rasterio
from pathlib import Path
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from shapely.geometry import box
from dask.distributed import Client
from upath import UPath
from rasterio.warp import transform_bounds

from hydro_health.helpers.tools import get_config_item
from hydro_health.engines.Engine import Engine

INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


def _check_intersection(src_pred: rasterio.DatasetReader, mask_bounds: tuple, raster_name: str, progress_str: str) -> bool:
    """Check if the raster bounds intersect with the mask bounds."""
    rb = src_pred.bounds
    raster_bounds_geom = box(min(rb[0], rb[2]), min(rb[1], rb[3]), max(rb[0], rb[2]), max(rb[1], rb[3]))
    mask_box = box(*mask_bounds)

    if not mask_box.intersects(raster_bounds_geom):
        Engine.write_message_dask(f"- [SKIP]{progress_str} Bounding box does not intersect raster {raster_name}. Skipping.", str(OUTPUTS))
        return False
    return True


def _prepare_metadata(src_pred: rasterio.DatasetReader) -> tuple:
    """Prepare output metadata, using a float dtype when nodata is NaN."""
    src_nodata = (
        src_pred.nodata if src_pred.nodata is not None else np.nan
    )
    meta = src_pred.meta.copy()

    is_src_nodata_nan = (
        isinstance(src_nodata, (float, np.floating))
        and np.isnan(src_nodata)
    )

    meta.update({
        "nodata": np.nan if is_src_nodata_nan else src_nodata,
        "compress": "lzw",
        "tiled": True,
    })

    # Integer rasters cannot store NaN nodata.
    # Promote the output dtype before creating the output raster.
    if is_src_nodata_nan and not np.issubdtype(
        np.dtype(meta["dtype"]), np.floating
    ):
        meta["dtype"] = "float32"

    # Always return metadata, including when no dtype change was needed.
    return meta, src_nodata


def _pre_check_valid_data(
    src_pred: rasterio.DatasetReader,
    vrt_mask: WarpedVRT,
    meta: dict,
) -> bool:
    """Return whether any focus-area pixel contains valid prediction data."""
    nodata_val = meta['nodata']
    is_nan_nodata = (
        isinstance(nodata_val, (float, np.floating))
        and np.isnan(nodata_val)
    )

    for _, window in src_pred.block_windows(1):
        mask_arr = vrt_mask.read(1, window=window)

        # Mask classes: 0 = nodata, 1 = excluded, 2 = focus area.
        focus_pixels = mask_arr == 2

        # Avoid reading prediction data for blocks outside the focus area.
        if not np.any(focus_pixels):
            continue

        pred_arr = src_pred.read(1, window=window)

        # Check prediction values only where the mask equals 2.
        focus_pred_values = pred_arr[focus_pixels]

        # NaN prediction values are always missing, even when the raster's
        # declared nodata value is a numeric sentinel such as -9999.
        valid = ~np.isnan(focus_pred_values)

        # Also exclude the declared numeric nodata value, when present.
        if nodata_val is not None and not is_nan_nodata:
            valid &= focus_pred_values != nodata_val

        # One valid prediction pixel is enough to justify writing this raster.
        if np.any(valid):
            return True

    # Every block was checked without finding valid data in the focus area.
    return False



def _write_masked_data(src_pred: rasterio.DatasetReader, vrt_mask: WarpedVRT, tmp_dst_path: str, meta: dict) -> None:
    """Write the masked data to the temporary destination path."""
    nodata_val = meta['nodata']
    is_nan_nodata = isinstance(nodata_val, (float, np.floating)) and np.isnan(nodata_val)

    with rasterio.Env(CHECK_DISK_FREE_SPACE="FALSE"):
        with rasterio.open(tmp_dst_path, 'w', **meta) as dest:
            for ji, window in src_pred.block_windows(1):
                pred_arr = src_pred.read(1, window=window)
                mask_arr = vrt_mask.read(1, window=window)

                if is_nan_nodata and pred_arr.dtype not in (np.float32, np.float64):
                    pred_arr = pred_arr.astype(np.float32)

                masked_data = np.where(mask_arr == 2, pred_arr, meta['nodata'])
                dest.write(masked_data, 1, window=window)


def _process_training_raster(params: list) -> None:
    """Extract training pixels using a mask aligned to the prediction grid.

    Executed at module level to avoid pickling class instances via Dask.
    Mask values: 0 = nodata, 1 = excluded, 2 = focus area.
    """
    (
        raster_path,
        mask_bounds,
        output_path_str,
        global_mask_path,
        current_index,
        total_count,
        is_aws,
        local_tmp_dir_str,
        overwrite,
    ) = params

    raster_name = pathlib.Path(raster_path).name.lower()
    open_path = str(raster_path)
    output_path = UPath(output_path_str)

    progress_str = (
        f" [{current_index}/{total_count}]"
        if current_index and total_count
        else ""
    )

    if not overwrite and output_path.exists():
        Engine.write_message_dask(
            f" - [SKIP]{progress_str} File already exists: {raster_name}",
            str(OUTPUTS),
        )
        return

    if is_aws:
        open_path = open_path.replace("s3://", "/vsis3/")

    Engine.write_message_dask(
        f"-> [STARTING]{progress_str} Worker executing training array mask "
        f"on: {raster_name}",
        str(OUTPUTS),
    )

    tmp_dst_path = str(output_path)
    local_tmp_dir = pathlib.Path(local_tmp_dir_str)

    try:
        with tempfile.TemporaryDirectory(dir=local_tmp_dir) as task_tmp_dir:
            try:
                with rasterio.open(open_path) as src_pred:
                    meta, _ = _prepare_metadata(src_pred)

                    # NaN output nodata requires a floating-point output dtype.
                    # This is harmless if _prepare_metadata already handles it.
                    nodata_val = meta["nodata"]
                    is_nan_nodata = (
                        isinstance(nodata_val, (float, np.floating))
                        and np.isnan(nodata_val)
                    )

                    if is_nan_nodata and not np.issubdtype(
                        np.dtype(meta["dtype"]), np.floating
                    ):
                        meta["dtype"] = "float32"

                    if is_aws:
                        tmp_dst_path = str(
                            Path(task_tmp_dir) / "train_mask_tmp.tif"
                        )

                    open_mask_path = str(global_mask_path)
                    if is_aws:
                        open_mask_path = open_mask_path.replace(
                            "s3://", "/vsis3/"
                        )

                    with rasterio.open(open_mask_path) as src_mask:
                        # Both datasets need a defined CRS.
                        if src_pred.crs is None:
                            raise ValueError(
                                f"Prediction raster has no CRS: {raster_path}"
                            )

                        if src_mask.crs is None:
                            raise ValueError(
                                f"Training mask has no CRS: {global_mask_path}"
                            )

                        # These bounds arrive in the training mask's CRS.
                        mask_bounds_for_source = tuple(mask_bounds)

                        # Compare bounds only after expressing them in the
                        # prediction raster's CRS.
                        if src_mask.crs != src_pred.crs:
                            mask_bounds_for_source = transform_bounds(
                                src_mask.crs,
                                src_pred.crs,
                                *mask_bounds_for_source,
                                densify_pts=21,
                            )

                        left, bottom, right, top = mask_bounds_for_source

                        if (
                            not np.all(np.isfinite(mask_bounds_for_source))
                            or right <= left
                            or top <= bottom
                        ):
                            raise ValueError(
                                "Invalid training mask bounds in prediction "
                                f"CRS: {mask_bounds_for_source}"
                            )

                        if not _check_intersection(
                            src_pred,
                            mask_bounds_for_source,
                            raster_name,
                            progress_str,
                        ):
                            return

                        # Use the mask's declared nodata value, including 0.
                        mask_nodata = (
                            src_mask.nodata
                            if src_mask.nodata is not None
                            else 255
                        )

                        # Align the categorical mask to the prediction grid.
                        # Nearest-neighbor resampling preserves mask classes.
                        with WarpedVRT(
                            src_mask,
                            crs=src_pred.crs,
                            transform=src_pred.transform,
                            height=src_pred.height,
                            width=src_pred.width,
                            resampling=Resampling.nearest,
                            src_nodata=mask_nodata,
                            nodata=mask_nodata,
                        ) as vrt_mask:
                            # The pre-check considers only mask class 2.
                            if not _pre_check_valid_data(
                                src_pred, vrt_mask, meta
                            ):
                                Engine.write_message_dask(
                                    f" - [SKIP]{progress_str} No valid data "
                                    f"within mask for {raster_name}. "
                                    "Skipping disk write.",
                                    str(OUTPUTS),
                                )
                                return

                            _write_masked_data(
                                src_pred,
                                vrt_mask,
                                tmp_dst_path,
                                meta,
                            )

                    if is_aws:
                        fs = s3fs.S3FileSystem()
                        fs.put(tmp_dst_path, str(output_path))

                Engine.write_message_dask(
                    f" - [SUCCESS]{progress_str} Processed training raster "
                    f"via array masking: {raster_name}",
                    str(OUTPUTS),
                )

            except Exception as e:
                Engine.write_message_dask(
                    "Unexpected failure during array masking for "
                    f"{raster_name}: {e}",
                    str(OUTPUTS),
                )

            finally:
                if (
                    tmp_dst_path != str(output_path)
                    and Path(tmp_dst_path).exists()
                ):
                    try:
                        os.remove(tmp_dst_path)
                    except Exception as e:
                        Engine.write_message_dask(
                            "Failed to explicitly delete temp file "
                            f"{tmp_dst_path}: {e}",
                            str(OUTPUTS),
                        )

    finally:
        gc.collect()

class TrainingRastersEngine(Engine):
    """Class for parallel processing training rasters and applying mathematical masks"""

    def __init__(self, param_lookup: dict, output_prefix: str | bool = False) -> None:
        """Initialize minimal environment constraints and base properties (Flat architecture)"""
        super().__init__()
        self.param_lookup = param_lookup
        self.output_prefix = output_prefix
        
        self.local_tmp_dir = pathlib.Path(str(Path.home() / "hydro_health_local_tmp"))
        self.local_tmp_dir.mkdir(parents=True, exist_ok=True)
                
        self.is_aws = param_lookup['env'] in ['remote', 'aws']  

    def _resolve_paths(self, region: str) -> None:
        """Resolve paths dynamically for aws or local environments and the given eco region."""
        self.outputs_dir = OUTPUTS / self.output_prefix / region if self.output_prefix else OUTPUTS / region
        self.write_message(f"TrainingRastersEngine resolved outputs_dir for region {region}: {self.outputs_dir}", OUTPUTS)

        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        # Correctly handles the prefix logic for S3 paths
        s3_dir_base = f"s3://{bucket}/{self.output_prefix}/{region}" if self.output_prefix else f"s3://{bucket}/{region}"

        mask_training_path = get_config_item('MASK', 'MASK_TRAINING_PATH')
        self.train_mask_path = UPath(f"{s3_dir_base}/{mask_training_path}") if self.is_aws else UPath(self.outputs_dir / mask_training_path)
        
        prediction_output_dir = get_config_item('MODEL', 'PREDICTION_OUTPUT_DIR')
        self.prediction_out_dir = UPath(f"{s3_dir_base}/{prediction_output_dir}") if self.is_aws else UPath(self.outputs_dir / prediction_output_dir)
        
        training_out_dir = get_config_item('MODEL', 'TRAINING_OUTPUT_DIR')
        self.training_out_dir = UPath(f"{s3_dir_base}/{training_out_dir}") if self.is_aws else UPath(self.outputs_dir / training_out_dir)
        self.training_out_dir.mkdir(parents=True, exist_ok=True)
        
        self.filled_folder_name = "filled_tifs"

        training_subgrid_path = get_config_item('MODEL', 'SUBGRIDS')
        self.subgrid_paths = {
            'training': UPath(f"{s3_dir_base}/{training_subgrid_path}") if self.is_aws else UPath(self.outputs_dir / training_subgrid_path)
        }

    def log_system_metrics(self) -> str:
        """Helper to collect and format EC2 system metrics (RAM, Disk Space, Temp Size)."""
        try:
            total, used, free = shutil.disk_usage(self.local_tmp_dir)
            free_gb = free / (1024**3)
            total_gb = total / (1024**3)
            
            tmp_size_bytes = 0
            if self.local_tmp_dir.exists():
                tmp_size_bytes = sum(f.stat().st_size for f in self.local_tmp_dir.rglob('*') if f.is_file())
            tmp_mb = tmp_size_bytes / (1024**2)
            
            ram_info = "Unknown"
            try:
                import psutil
                vm = psutil.virtual_memory()
                ram_info = f"Free: {vm.available / (1024**3):.1f}GB / {vm.total / (1024**3):.1f}GB (Used: {vm.percent}%)"
            except ImportError:
                if os.path.exists('/proc/meminfo'):
                    with open('/proc/meminfo', 'r') as f:
                        meminfo = f.read()
                    import re
                    mem_avail = re.search(r'MemAvailable:\s+(\d+)\s+kB', meminfo)
                    mem_total = re.search(r'MemTotal:\s+(\d+)\s+kB', meminfo)
                    if mem_avail and mem_total:
                        avail_gb = int(mem_avail.group(1)) / (1024**2)
                        tot_gb = int(mem_total.group(1)) / (1024**2)
                        pct = 100 - (avail_gb / tot_gb * 100)
                        ram_info = f"Free: {avail_gb:.1f}GB / {tot_gb:.1f}GB (Used: {pct:.1f}%)"
            
            return f"   [SysMetrics] RAM | {ram_info} || Disk Free | {free_gb:.1f}GB / {total_gb:.1f}GB || Tmp Dir Size | {tmp_mb:.1f}MB"
        except Exception as e:
            return f"   [SysMetrics] Error collecting system metrics: {e}"

    def prepare_mask_bounds(self) -> tuple:
        """Extract spatial bounds directly from training mask TIFF."""
        global_mask_path = str(self.train_mask_path)
        open_mask_path = global_mask_path
        
        if self.is_aws:
            open_mask_path = open_mask_path.replace('s3://', '/vsis3/')

        self.write_message(f"Extracting spatial bounds directly from training mask TIFF: {open_mask_path}", OUTPUTS)
        with rasterio.open(open_mask_path) as src:
            mask_train_bounds = src.bounds
            
        return global_mask_path, mask_train_bounds

    def collect_training_files(self) -> list:
        """Scan directories and collect target raster paths ready for processing."""
        potential_train_inputs = []
        for ext in ["*.tif", "*.tiff"]:
            potential_train_inputs.extend(list(self.prediction_out_dir.rglob(ext)))

        training_files = []
        for f in potential_train_inputs:
            name_lower = f.name.lower()
            parts_lower = [p.lower() for p in f.parts]

            if self.filled_folder_name in parts_lower or 'filled_lidar' in parts_lower or 'filled_tifs' in parts_lower:
                continue
            
            if 'mosaic' in name_lower and 'combined' not in name_lower and 'combined_lidar' not in parts_lower:
                continue
                
            training_files.append(f)

        # Sort files by size (smallest to largest)
        try:
            training_files.sort(key=lambda x: x.stat().st_size)
            self.write_message("Sorted training files by size (smallest to largest).", OUTPUTS)
        except Exception as e:
            self.write_message(f"Warning: Could not sort files by size: {e}", OUTPUTS)

        self.write_message(f"Queuing {len(training_files)} training files...", OUTPUTS)
        return training_files

    def execute_tasks(self, training_files: list, mask_train_bounds: tuple, global_mask_path: str):
        """Schedule and execute training tasks directly via dask map."""
        total_train = len(training_files)
        
        # Pass raw string primitives and bounds, no class context.
        params = [
            [
                str(file_path),
                mask_train_bounds,
                str(self.training_out_dir / file_path.name),
                global_mask_path,
                i + 1,
                total_train,
                self.is_aws,
                str(self.local_tmp_dir),
                self.overwrite
            ]
            for i, file_path in enumerate(training_files)
        ]

        futures = self.client.map(_process_training_raster, params)
        self.client.gather(futures)

        self.write_message("[SUCCESS] Training raster processing complete.", OUTPUTS)
        self.write_message(self.log_system_metrics(), OUTPUTS)

    def cleanup_resources(self):
        """Wipe temp disks and safely teardown parallel execution pools."""
        self.close_dask()

        if hasattr(self, 'local_tmp_dir') and self.local_tmp_dir.exists():
            try:
                shutil.rmtree(self.local_tmp_dir)
                self.write_message("Successfully wiped master local temp directory.", OUTPUTS)
            except Exception as e:
                self.write_message(f"Failed to wipe master local temp directory: {e}", OUTPUTS)

    def run(self) -> None:
        """Main entry point for evaluating training masks and processing rasters in parallel"""
        try:
            self.setup_dask(self.param_lookup['env'], n_workers=10, threads_per_worker=1, memory_limit="12GB")
            
            for eco_region in self.param_lookup['eco_regions'].value: 
                self._resolve_paths(eco_region)
                
                global_mask_path, mask_train_bounds = self.prepare_mask_bounds()
                training_files = self.collect_training_files()

                if training_files:
                    self.write_message(f"Outputting training rasters for {eco_region} to: {self.training_out_dir}", OUTPUTS)
                    self.execute_tasks(training_files, mask_train_bounds, global_mask_path)
                else:
                    self.write_message(f"No new training rasters to process for {eco_region}.", OUTPUTS)

        finally:
            self.cleanup_resources()
            