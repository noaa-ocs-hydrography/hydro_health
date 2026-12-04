"""Class engine that turns wide parquet files into batch/long format"""

import os
import re
import uuid
import shutil
import pathlib
import tempfile
from functools import lru_cache
import pandas as pd
import numpy as np
import s3fs
import pyarrow.parquet as pq
from distributed import as_completed

from pathlib import Path
from typing import Literal, List, Tuple, Optional
from upath import UPath

from hydro_health.helpers.tools import get_config_item
from hydro_health.engines.Engine import Engine

INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


@lru_cache(maxsize=1)
def _get_s3_filesystem() -> s3fs.S3FileSystem:
    """Reuse one S3 client per worker process."""
    return s3fs.S3FileSystem()


def _standardize_col_name(col: str) -> str:
    """Helper to ensure column names are standardized."""
    return str(col).strip()


def _save_parquet_file(
    df: pd.DataFrame, output_dir: str, file_name: str, is_aws: bool, local_tmp_dir: str,
) -> None:
    """Save through a temporary file and always remove temporary artifacts."""
    unique_tmp_name = f"{uuid.uuid4().hex}_{file_name}"
    tmp_path = str(Path(local_tmp_dir) / unique_tmp_name)
    final_path = str(UPath(output_dir) / file_name)
    
    Path(local_tmp_dir).mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow")

        if is_aws:
            _get_s3_filesystem().put(tmp_path, final_path)
        else:
            destination = Path(final_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(
                f".{destination.name}.{uuid.uuid4().hex}.partial"
            )
            try:
                shutil.copy2(tmp_path, partial)
                os.replace(partial, destination)
            finally:
                partial.unlink(missing_ok=True)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _output_exists(output_dir: str, file_name: str) -> bool:
    """Return whether one local or S3 output already exists."""
    return UPath(output_dir).joinpath(file_name).exists()


def _deduplicate_pixels(df: pd.DataFrame) -> None:
    """Deduplicate using the smallest available stable pixel key."""
    if (
        "tile_id" in df.columns
        and "FID" in df.columns
        and df[["tile_id", "FID"]].notna().all(axis=1).all()
    ):
        subset = ["tile_id", "FID"]
    elif "FID" in df.columns and df["FID"].notna().all():
        subset = ["FID"]
    elif (
        "X" in df.columns
        and "Y" in df.columns
        and df[["X", "Y"]].notna().all(axis=1).all()
    ):
        subset = ["X", "Y"]
    else:
        subset = None
    df.drop_duplicates(subset=subset, inplace=True, ignore_index=True)

def _read_required_columns(f_path: str, mode: str, year_ranges: list) -> pd.DataFrame:
    """Decode only columns the batch transformation can actually use."""
    requested_years = {str(year) for pair in year_ranges for year in pair} if year_ranges else set()
    start_years = {str(y0) for y0, _ in year_ranges} if year_ranges else set()
    pair_names = {f"{y0}_{y1}" for y0, y1 in year_ranges} if year_ranges else set()
    feature_tokens = (
        "bpi_broad", "bpi_fine", "curv_plan", "curv_profile",
        "curv_total", "flowacc", "flowdir", "gradmag", "rugosity",
        "shearproxy", "slope", "tci", "terrain_classification",
        "unc", "uncertainty", "dts", "distance_to_shore",
    )
    shared_tokens = ("grain", "sed_size", "prim_sed", "sed_type", "survey")

    path = UPath(f_path)
    with path.open("rb") as source:
        schema_columns = pq.read_schema(source).names
        selected = []
        for original in schema_columns:
            column = _standardize_col_name(original)
            lower = column.lower()
            include = lower in {"x", "y", "fid", "tile_id"}

            if mode == "prediction":
                include = include or lower.startswith("bt.")
                # Allow all tsm/hurr strength without pair filtering for prediction
                include = include or lower.startswith(("hurr_strength_mean_", "tsm_mean_"))
                include = include or any(token in lower for token in shared_tokens)
            else:
                bathy_match = re.fullmatch(
                    r"bathy_(\d{4})_filled", lower
                )
                include = include or bool(
                    bathy_match and bathy_match.group(1) in requested_years
                )
                include = include or (
                    any(lower.endswith(f"_{year}") for year in start_years)
                    and any(token in lower for token in feature_tokens)
                )
                include = include or any(token in lower for token in shared_tokens)
                include = include or (
                    lower.startswith(("hurr_strength_mean_", "tsm_mean_"))
                    and any(lower.endswith(pair) for pair in pair_names)
                )

            if include:
                selected.append(original)

        if not selected:
            raise ValueError("No usable columns were found in the Parquet schema")
        source.seek(0)
        return pd.read_parquet(source, engine="pyarrow", columns=selected)

def _process_training_tile(
    gdf: pd.DataFrame, output_dir: str, tile_name: str, year_ranges: list,
    is_aws: bool, local_tmp_dir: str, overwrite_files: bool,
    outcomes: dict[str, tuple[str, str]],
) -> None:
    """Write the training batches and record each pair outcome."""
    rename_dict_global = {}
    for c in gdf.columns:
        new_c = _standardize_col_name(c)
        if new_c != c:
            rename_dict_global[c] = new_c

    if rename_dict_global:
        gdf.rename(columns=rename_dict_global, inplace=True)

    wide_gdf = gdf
    rename_dict_wide = {}
    if 'x' in wide_gdf.columns: rename_dict_wide['x'] = 'X'
    if 'y' in wide_gdf.columns: rename_dict_wide['y'] = 'Y'
    wide_gdf.rename(columns=rename_dict_wide, inplace=True)

    def get_bathy_col(year_str):
        pattern = re.compile(rf"^bathy_{year_str}_filled$", re.IGNORECASE)
        cols = [c for c in wide_gdf.columns if pattern.match(c)]
        return cols[0] if cols else None

    valid_pairs = []
    for y0, y1 in year_ranges:
        missing_years = [str(year) for year in (y0, y1) if not get_bathy_col(str(year))]
        if missing_years:
            outcomes[f"{y0}_{y1}"] = (
                "SKIPPED", f"Missing bathymetry for {', '.join(missing_years)}",
            )
        else:
            valid_pairs.append((y0, y1))

    if not valid_pairs:
        return

    valid_pair_strs = [f"{y0}_{y1}" for y0, y1 in valid_pairs]
    cols_to_drop = []
    for c in wide_gdf.columns:
        m = re.search(r"(\d{4}_\d{4})$", c)
        if m and not c.startswith("delta_bathy_"):
            if m.group(1) not in valid_pair_strs:
                cols_to_drop.append(c)
    if cols_to_drop:
        wide_gdf.drop(columns=cols_to_drop, inplace=True)

    for y0, y1 in valid_pairs:
        y0_str, y1_str = str(y0), str(y1)
        pair_name = f"{y0_str}_{y1_str}"
        out_name_batch = f"{tile_name}_{pair_name}_training_batch.parquet"
        if not overwrite_files and _output_exists(output_dir, out_name_batch):
            outcomes[pair_name] = ("EXISTS", "Batch already exists")
            continue
        
        pair_df = pd.DataFrame()
        if 'X' in wide_gdf.columns: pair_df['X'] = wide_gdf['X']
        if 'Y' in wide_gdf.columns: pair_df['Y'] = wide_gdf['Y']
        if 'FID' in wide_gdf.columns: pair_df['FID'] = wide_gdf['FID']
        if 'tile_id' in wide_gdf.columns: pair_df['tile_id'] = wide_gdf['tile_id']
        
        pair_df['year_t'] = y0
        pair_df['year_t1'] = y1
        
        b_y0 = get_bathy_col(y0_str)
        b_y1 = get_bathy_col(y1_str)
        if b_y0: pair_df['bathy_t'] = wide_gdf[b_y0]
        if b_y1: pair_df['bathy_t1'] = wide_gdf[b_y1]
        
        for c in wide_gdf.columns:
            if c.endswith(f"_{y0_str}") and c != b_y0:
                base = c.removesuffix(f"_{y0_str}").lower()
                if "bpi_broad" in base: pair_df['bpi_broad_t'] = wide_gdf[c]
                elif "bpi_fine" in base: pair_df['bpi_fine_t'] = wide_gdf[c]
                elif "curv_plan" in base: pair_df['curv_plan_t'] = wide_gdf[c]
                elif "curv_profile" in base: pair_df['curv_profile_t'] = wide_gdf[c]
                elif "curv_total" in base: pair_df['curv_total_t'] = wide_gdf[c]
                elif "flowacc" in base: pair_df['flowacc_t'] = wide_gdf[c]
                elif "flowdir" in base:
                    rad = np.deg2rad(wide_gdf[c].astype(np.float32))
                    pair_df['flowdir_cos_t'] = np.cos(rad)
                    pair_df['flowdir_sin_t'] = np.sin(rad)
                elif "gradmag" in base: pair_df['gradmag_t'] = wide_gdf[c]
                elif "rugosity" in base: pair_df['rugosity_t'] = wide_gdf[c]
                elif "shearproxy" in base: pair_df['shearproxy_t'] = wide_gdf[c]
                elif base == "dts" or (
                    "distance_to_shore" in base and "DTS_t" not in pair_df
                ):
                    pair_df["DTS_t"] = wide_gdf[c]
                elif "slope_deg" in base: pair_df['slope_deg_t'] = wide_gdf[c]
                elif "slope" in base: pair_df['slope_t'] = wide_gdf[c]
                elif "tci" in base: pair_df['tci_t'] = wide_gdf[c]
                elif "terrain_classification" in base: pair_df['terrain_classification_t'] = wide_gdf[c]
                
        if b_y0 and b_y1:
            pair_df['delta_bathy'] = wide_gdf[b_y1] - wide_gdf[b_y0]
            
        hurr_col = f"hurr_strength_mean_{y0_str}_{y1_str}"
        if hurr_col in wide_gdf.columns: pair_df[hurr_col] = wide_gdf[hurr_col]
        
        tsm_col = f"tsm_mean_{y0_str}_{y1_str}"
        if tsm_col in wide_gdf.columns: pair_df[tsm_col] = wide_gdf[tsm_col]
        
        grain_cols = [c for c in wide_gdf.columns if "grain" in c.lower() or "sed_size" in c.lower()]
        if grain_cols: pair_df['grain_size_layer'] = wide_gdf[grain_cols[0]]
        
        sed_cols = [c for c in wide_gdf.columns if "prim_sed" in c.lower() or "sed_type" in c.lower()]
        if sed_cols: pair_df['prim_sed_layer'] = wide_gdf[sed_cols[0]]
        
        survey_cols = [c for c in wide_gdf.columns if "survey" in c.lower()]
        if survey_cols: pair_df['survey_end_date'] = wide_gdf[survey_cols[0]]

        ordered_cols = [
            'X', 'Y', 'FID', 'tile_id', 'year_t', 'year_t1', 
            'bathy_t1', 'bathy_t', 'bpi_broad_t', 'bpi_fine_t', 
            'curv_plan_t', 'curv_profile_t', 'curv_total_t', 'flowacc_t', 
            'flowdir_cos_t', 'flowdir_sin_t', 'gradmag_t', 'rugosity_t', 
            'shearproxy_t', 'slope_t', 'slope_deg_t', 'tci_t', 
            'terrain_classification_t', 'delta_bathy', 'DTS_t',
            f'hurr_strength_mean_{y0_str}_{y1_str}', f'tsm_mean_{y0_str}_{y1_str}', 
            'grain_size_layer', 'prim_sed_layer', 'survey_end_date'
        ]

        final_cols = [c for c in ordered_cols if c in pair_df.columns]
        missing_cols = [c for c in ordered_cols if c not in pair_df.columns]
        pair_df = pair_df[final_cols]
        _deduplicate_pixels(pair_df)
        _save_parquet_file(pair_df, output_dir, out_name_batch, is_aws, local_tmp_dir)
        detail = f"Saved {len(pair_df):,} rows to {UPath(output_dir) / out_name_batch}"
        if missing_cols:
            detail += f" | Missing columns: {', '.join(missing_cols)}"
        outcomes[pair_name] = ("SUCCESS", detail)
        del pair_df


def _process_prediction_tile(
    gdf: pd.DataFrame, output_dir: str, tile_name: str, year_ranges: list,
    is_aws: bool, local_tmp_dir: str, overwrite_files: bool,
    outcomes: dict[str, tuple[str, str]],
) -> None:
    """Write the prediction batches and record each pair outcome."""
    rename_dict_global = {}
    for c in gdf.columns:
        new_c = _standardize_col_name(c)
        if new_c != c:
            rename_dict_global[c] = new_c

    if rename_dict_global:
        gdf.rename(columns=rename_dict_global, inplace=True)

    wide_gdf = gdf
    rename_dict_wide = {}
    if 'x' in wide_gdf.columns: rename_dict_wide['x'] = 'X'
    if 'y' in wide_gdf.columns: rename_dict_wide['y'] = 'Y'
    wide_gdf.rename(columns=rename_dict_wide, inplace=True)

    pair_df = pd.DataFrame()
    if 'X' in wide_gdf.columns: pair_df['X'] = wide_gdf['X']
    if 'Y' in wide_gdf.columns: pair_df['Y'] = wide_gdf['Y']
    if 'FID' in wide_gdf.columns: pair_df['FID'] = wide_gdf['FID']
    if 'tile_id' in wide_gdf.columns: pair_df['tile_id'] = wide_gdf['tile_id']
    
    # Map incoming generic wide features directly to target prediction attributes 
    for c in wide_gdf.columns:
        lower_c = c.lower()
        base = re.sub(r"^bt\.", "", lower_c)
        base = re.sub(r"^bluetopo_", "", base)

        if "bathy" in base and "delta" not in base: pair_df['bathy_t'] = wide_gdf[c]
        elif "bpi_broad" in base: pair_df['bpi_broad_t'] = wide_gdf[c]
        elif "bpi_fine" in base: pair_df['bpi_fine_t'] = wide_gdf[c]
        elif "curv_plan" in base: pair_df['curv_plan_t'] = wide_gdf[c]
        elif "curv_profile" in base: pair_df['curv_profile_t'] = wide_gdf[c]
        elif "curv_total" in base: pair_df['curv_total_t'] = wide_gdf[c]
        elif "flowacc" in base: pair_df['flowacc_t'] = wide_gdf[c]
        elif "flowdir" in base:
            rad = np.deg2rad(wide_gdf[c].astype(np.float32))
            pair_df['flowdir_sin_t'] = np.sin(rad)
            pair_df['flowdir_cos_t'] = np.cos(rad)
        elif "gradmag" in base: pair_df['gradmag_t'] = wide_gdf[c]
        elif "rugosity" in base: pair_df['rugosity_t'] = wide_gdf[c]
        elif "shearproxy" in base: pair_df['shearproxy_t'] = wide_gdf[c]
        elif base == "dts" or (
            "distance_to_shore" in base and "DTS_t" not in pair_df
        ):
            pair_df["DTS_t"] = wide_gdf[c]
        elif "slope_deg" in base: pair_df['slope_deg_t'] = wide_gdf[c]
        elif "slope" in base and "deg" not in base: pair_df['slope_t'] = wide_gdf[c]
        elif "tci" in base: pair_df['tci_t'] = wide_gdf[c]
        elif "terrain_classification" in base: pair_df['terrain_classification_t'] = wide_gdf[c]
        elif "uc" in base: pair_df['uc_t'] = wide_gdf[c]
        elif "grain" in base or "sed_size" in base: pair_df['grain_size_layer'] = wide_gdf[c]
        elif "prim_sed" in base or "sed_type" in base: pair_df['prim_sed_layer'] = wide_gdf[c]
        elif "survey" in base: pair_df['survey_end_date'] = wide_gdf[c]

    ordered_cols = [
        'X', 'Y', 'FID', 'tile_id', 'bathy_t', 'bpi_broad_t', 'bpi_fine_t', 
        'curv_plan_t', 'curv_profile_t', 'curv_total_t', 'flowacc_t', 
        'gradmag_t', 'rugosity_t', 'shearproxy_t', 'slope_t', 'slope_deg_t', 
        'tci_t', 'terrain_classification_t', 'uc_t', 'flowdir_sin_t', 'flowdir_cos_t',
        'DTS_t'
    ]

    ordered_cols.extend([
        'grain_size_layer', 'prim_sed_layer', 'survey_end_date'
    ])

    for y0, y1 in year_ranges:
        pair_name = f"{y0}_{y1}"
        hurr_col = f"hurr_strength_mean_{pair_name}"
        tsm_col = f"tsm_mean_{pair_name}"
        missing_inputs = [c for c in (hurr_col, tsm_col) if c not in wide_gdf.columns]
        if missing_inputs:
            outcomes[pair_name] = ("SKIPPED", f"Missing inputs: {', '.join(missing_inputs)}")
            continue
        if not wide_gdf[[hurr_col, tsm_col]].notna().all(axis=1).any():
            outcomes[pair_name] = (
                "SKIPPED", "No pixel has both hurricane and TSM data",
            )
            continue

        out_name_batch = f"{tile_name}_{pair_name}_prediction_batch.parquet"
        if not overwrite_files and _output_exists(output_dir, out_name_batch):
            outcomes[pair_name] = ("EXISTS", "Batch already exists")
            continue

        batch_df = pair_df.copy()
        batch_df['year_t'] = y0
        batch_df['year_t1'] = y1
        batch_df[hurr_col] = wide_gdf[hurr_col]
        batch_df[tsm_col] = wide_gdf[tsm_col]

        pair_cols = ordered_cols[:4] + ['year_t', 'year_t1'] + ordered_cols[4:-3] + [
            hurr_col, tsm_col
        ] + ordered_cols[-3:]
        final_cols = [c for c in pair_cols if c in batch_df.columns]
        missing_cols = [c for c in pair_cols if c not in batch_df.columns]
        batch_df = batch_df[final_cols]
        _deduplicate_pixels(batch_df)
        _save_parquet_file(batch_df, output_dir, out_name_batch, is_aws, local_tmp_dir)
        detail = f"Saved {len(batch_df):,} rows to {UPath(output_dir) / out_name_batch}"
        if missing_cols:
            detail += f" | Missing columns: {', '.join(missing_cols)}"
        outcomes[pair_name] = ("SUCCESS", detail)
        del batch_df


def _transform_tile_task(params: list) -> str:
    """Transform one tile and log one outcome per configured year pair."""
    (
        f_path, mode, year_ranges, output_dir, tile_name, is_aws,
        local_tmp_dir, current_index, total_count, overwrite_files,
    ) = params
    outcomes = {}
    error = None

    try:
        gdf = _read_required_columns(f_path, mode, year_ranges)
        if mode == "training":
            process_tile = _process_training_tile
        elif mode == "prediction":
            process_tile = _process_prediction_tile
        else:
            raise ValueError(f"Unsupported transformation mode: {mode}")

        process_tile(
            gdf, output_dir, tile_name, year_ranges, is_aws,
            local_tmp_dir, overwrite_files, outcomes,
        )
    except Exception as exc:
        error = " ".join(f"{type(exc).__name__}: {exc}".splitlines())

    for pair_name in dict.fromkeys(f"{y0}_{y1}" for y0, y1 in year_ranges):
        if pair_name in outcomes:
            status, detail = outcomes[pair_name]
        else:
            status, detail = "FAILED", f"Tile processing stopped: {error}"
        Engine.write_message_dask(
            f"[{current_index}/{total_count}] [{mode.upper()}] [{status}] "
            f"{tile_name} {pair_name} | {detail}",
            OUTPUTS,
        )

    if error is not None:
        return "Failed"
    statuses = {status for status, _ in outcomes.values()}
    if "SUCCESS" in statuses:
        return "Success"
    if "EXISTS" in statuses:
        return "Already complete"
    return "Skipped"


class BatchTilingEngine(Engine):
    """Class for transforming wide parquet files in batch/long format"""

    def __init__(
        self,
        param_lookup: dict,
        output_prefix: str | bool = False,
        year_ranges: Optional[List[Tuple[int, int]]] = None,
        overwrite_files: bool = True,
    ) -> None:
        """Initialize the BatchTilingEngine configurations and environment variables"""
        super().__init__()
        self.param_lookup = param_lookup
        self.output_prefix = output_prefix
        
        env_val = param_lookup.get('env', 'local')
        self.env = env_val.valueAsText if hasattr(env_val, 'valueAsText') and env_val.valueAsText else (env_val.value if hasattr(env_val, 'value') and env_val.value else env_val)
        self.is_aws = self.env in ['remote', 'aws']
        
        inherited_yr = getattr(self, 'year_ranges', [])
        yr_val = year_ranges if year_ranges is not None else param_lookup.get('year_ranges', inherited_yr)
        self.year_ranges = yr_val.value if hasattr(yr_val, 'value') else (yr_val if isinstance(yr_val, list) else inherited_yr)
        
        self.local_tmp_dir = pathlib.Path(
            tempfile.gettempdir()
        ) / "hydro_health" / "batch_tiling_tmp" / uuid.uuid4().hex
        self.local_tmp_dir.mkdir(parents=True, exist_ok=True)
        
        self.inputs_dir = INPUTS
        self.n_workers = 16
        self.threads_per_worker = 2

    def _resolve_paths(self, region: str) -> None:
        """Resolve paths dynamically for aws or local environments and the given eco region."""
        self.outputs_dir = OUTPUTS / self.output_prefix / region if self.output_prefix and isinstance(self.output_prefix, str) else OUTPUTS / region
        self.write_message(f"BatchTilingEngine resolved outputs_dir for region {region}: {self.outputs_dir}", OUTPUTS)

        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        s3_dir_base = f"s3://{bucket}/{region}"

        training_tiles_dir = get_config_item('MODEL', 'TRAINING_TILES_DIR')
        self.training_tiles_dir = UPath(f"{s3_dir_base}/{training_tiles_dir}") if self.is_aws else UPath(self.outputs_dir / training_tiles_dir)

        prediction_tiles_dir = get_config_item('MODEL', 'PREDICTION_TILES_DIR')
        self.prediction_tiles_dir = UPath(f"{s3_dir_base}/{prediction_tiles_dir}") if self.is_aws else UPath(self.outputs_dir / prediction_tiles_dir)

        if not self.is_aws:
            self.training_tiles_dir.mkdir(parents=True, exist_ok=True)
            self.prediction_tiles_dir.mkdir(parents=True, exist_ok=True)

    def _process_pipeline(self, base_dir: UPath, mode: Literal["training", "prediction"]) -> None:
        """Transform tiles using a rolling queue of Dask tasks."""
        self.write_message(f"--- Starting {mode.upper()} format pipeline ---", OUTPUTS)
        self.write_message(self.log_system_metrics(), OUTPUTS)
        
        if not self.year_ranges:
            self.write_message("CRITICAL WARNING: 'self.year_ranges' is empty or not defined. No files will be processed.", OUTPUTS)
            return

        base_dir_upath = UPath(base_dir)
        all_parquets = base_dir_upath.rglob("*.parquet")
        files_to_process = [
            fp for fp in all_parquets 
            if not fp.name.endswith("_batch.parquet")
        ]

        if not files_to_process:
            self.write_message(f"No files found for {mode} transformation in {base_dir}", OUTPUTS)
            return

        self.write_message(f"Queueing {len(files_to_process)} tiles for transformation...", OUTPUTS)

        params_list = []
        total_files = len(files_to_process)
        for i, fp in enumerate(files_to_process):
            # Preserve the full tile ID, including the subtile number.
            tile_name = fp.parent.name
            
            output_folder = str(fp.parent)
            
            params_list.append([
                str(fp),
                mode,
                self.year_ranges,
                output_folder,
                tile_name,
                self.is_aws,
                str(self.local_tmp_dir),
                i + 1,
                total_files,
                self.overwrite,
            ])

        max_in_flight = self.n_workers * self.threads_per_worker
        self.write_message(
            f"Submitting {total_files} task(s) with up to "
            f"{max_in_flight} in flight...",
            OUTPUTS,
        )
        submitted = min(max_in_flight, total_files)
        completed = as_completed(
            self.client.map(_transform_tile_task, params_list[:submitted]),
            loop=self.client.loop,
        )
        results = []
        next_progress = 250
        for finished in completed.batches():
            # Refill the queue for every task that has already finished.
            next_submission = min(submitted + len(finished), total_files)
            if next_submission > submitted:
                completed.update(self.client.map(
                    _transform_tile_task, params_list[submitted:next_submission],
                ))
                submitted = next_submission

            results.extend(self.client.gather(finished))
            for future in finished:
                future.release()

            processed = len(results)
            if processed >= next_progress or processed == total_files:
                self.write_message(
                    f"{mode.upper()}: {submitted:,} of {total_files:,} submitted, "
                    f"{processed:,} processed, {submitted - processed:,} in flight.",
                    OUTPUTS,
                )
                next_progress = (processed // 250 + 1) * 250

        self.write_message(
            f"[TRANSFORMATION SUMMARY] {mode.upper()} | "
            f"{total_files:,} tiles processed | {results.count('Success'):,} successful | "
            f"{results.count('Already complete'):,} already complete | "
            f"{results.count('Skipped'):,} skipped | {results.count('Failed'):,} failed",
            OUTPUTS,
        )

        self.write_message(self.log_system_metrics(), OUTPUTS)

    def run(self) -> None:
        """Main entry point for executing the batch format transformations"""
        try:
            self.write_message(
                f"Overwrite existing batch files: {self.overwrite}",
                OUTPUTS,
            )
            self.setup_dask(
                self.env,
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
                memory_limit='6GB',
            )
            
            eco_val = self.param_lookup.get('eco_regions')
            eco_regions = eco_val.value if hasattr(eco_val, 'value') else eco_val
            if isinstance(eco_regions, str):
                eco_regions = [eco_regions.strip("[]'\" ")]
            
            for eco_region in eco_regions:
                self._resolve_paths(eco_region)

                self._process_pipeline(
                    base_dir=self.prediction_tiles_dir, 
                    mode="prediction",
                )

                self._process_pipeline(
                    base_dir=self.training_tiles_dir, 
                    mode="training",
                )
                
        finally:
            try:
                self.cleanup_resources(OUTPUTS)
            finally:
                shutil.rmtree(self.local_tmp_dir, ignore_errors=True)
