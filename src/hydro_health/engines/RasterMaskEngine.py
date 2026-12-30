import os
import gc
import pathlib
import tempfile
import shutil
import boto3
import s3fs
import numpy as np
import geopandas as gpd
import rasterio
import fiona

from pyproj import Transformer
from pathlib import Path
from shapely import union_all
from shapely.geometry import shape
from upath import UPath

from rasterio.features import shapes
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from osgeo import gdal, osr, ogr

# Force GDAL settings for multi-processing stability
os.environ['PROJ_LIB_CACHE'] = 'OFF'
os.environ['PROJ_NETWORK'] = 'OFF'
os.environ['PROJ_USER_WRITABLE_DIRECTORY'] = '/tmp'
os.environ["GDAL_MEM_ENABLE_OPEN"] = "YES"
os.environ["GDAL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from hydro_health.engines.Engine import Engine
from hydro_health.helpers.tools import get_config_item, get_approved_providers

gdal.UseExceptions()

INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


def _set_gdal_s3_options():
    """Optimized GDAL settings for S3 VSI stability."""

    gdal.SetConfigOption('GDAL_CACHEMAX', '512')
    gdal.SetConfigOption('GDAL_HTTP_MAX_RETRY', '10')
    gdal.SetConfigOption('GDAL_HTTP_RETRY_DELAY', '3')
    gdal.SetConfigOption('AWS_REGION', 'us-east-2') 
    gdal.SetConfigOption('GDAL_HTTP_TIMEOUT', '60')
    gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
    gdal.SetConfigOption('VSI_CACHE', 'TRUE')
    gdal.SetConfigOption('PROJ_CACHE_DIR', '/tmp/proj_cache')
    gdal.SetConfigOption('GDAL_PROJ_THREAD_SAFE', 'YES')

    # Fixes file size range range errors over S3:
    gdal.SetConfigOption('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.vrt,.tif,.tiff,.ovr')
    gdal.SetConfigOption('CPL_VSIL_CURL_NON_CACHED', '')
    gdal.SetConfigOption('VSI_CACHE_SIZE', '50000000')  # 50MB dedicated cache
    gdal.SetConfigOption('GDAL_HTTP_MERGE_CONSECUTIVE_RANGES', 'YES')
    gdal.SetConfigOption('CPL_VSIL_CURL_USE_HEAD', 'NO')


def _create_prediction_mask(param_inputs: list) -> None:
    """Rasterize the Ecoregion boundary into a tiled, compressed GeoTIFF"""
    
    ecoregion_path, param_lookup = param_inputs

    gpkg = INPUTS / get_config_item('SHARED', 'MASTER_GRIDS')
    gpkg_ds = ogr.Open(str(gpkg))
    ecoregions_layer = gpkg_ds.GetLayerByName('Enhanced_EcoRegions_50m')

    output_srs = osr.SpatialReference()
    output_srs.ImportFromEPSG(32617)
    output_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    mem_driver = ogr.GetDriverByName('Memory')
    tmp_ds = mem_driver.CreateDataSource('mem_ds')
    tmp_layer = tmp_ds.CreateLayer('mask_poly', srs=output_srs, geom_type=ogr.wkbPolygon)

    ecoregions_layer.SetAttributeFilter(f"EcoRegion = '{ecoregion_path.stem}'")
    for feat in ecoregions_layer:
        geom = feat.GetGeometryRef()
        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(4326)
        target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        transform = osr.CoordinateTransformation(target_srs, output_srs)
        geom.Transform(transform)

        new_feat = ogr.Feature(tmp_layer.GetLayerDefn())
        new_feat.SetGeometry(geom)
        tmp_layer.CreateFeature(new_feat)

    xmin, xmax, ymin, ymax = tmp_layer.GetExtent()
    pixel_size = 8
    cols = int((xmax - xmin) / pixel_size)
    rows = int((ymax - ymin) / pixel_size)

    mask_path = ecoregion_path / get_config_item('MASK', 'SUBFOLDER') / f"prediction_mask_{ecoregion_path.stem}.tif"
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    creation_options = [
        "COMPRESS=DEFLATE",
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
        "SPARSE_OK=YES"
    ]

    target_ds = gdal.GetDriverByName("GTiff").Create(
        str(mask_path), cols, rows, 1, gdal.GDT_Byte, options=creation_options
    )
    target_ds.SetGeoTransform((xmin, pixel_size, 0, ymax, 0, -pixel_size))
    target_ds.SetProjection(output_srs.ExportToWkt())

    gdal.RasterizeLayer(target_ds, [1], tmp_layer, burn_values=[1])
    target_ds.FlushCache()
    
    # Explicitly release GDAL/OGR handles
    target_ds = None
    tmp_ds = None
    gpkg_ds = None


def _create_training_mask(param_inputs: list) -> str:
    """Check actual raster data presence to upgrade prediction mask (1) to training mask (2)"""

    ecoregion_path, param_lookup = param_inputs
    mask_subfolder = ecoregion_path / get_config_item('MASK', 'SUBFOLDER')
    prediction_file = mask_subfolder / f'prediction_mask_{ecoregion_path.stem}.tif'
    training_file = mask_subfolder / f'training_mask_{ecoregion_path.stem}.tif'
    dc_vrt_folder = ecoregion_path / get_config_item('DIGITALCOAST', 'SUBFOLDER') / 'DigitalCoast'

    vrts = list(dc_vrt_folder.glob("mosaic_*.vrt"))
    if not vrts: return f"{ecoregion_path.stem}: No VRTs found."

    shutil.copy(str(prediction_file), str(training_file))

    ds = gdal.Open(str(training_file), gdal.GA_Update)
    band = ds.GetRasterBand(1)
    geo_t = ds.GetGeoTransform()
    proj = ds.GetProjection()
    cols, rows = ds.RasterXSize, ds.RasterYSize

    block_size = 4096
    total_burns = 0

    approved_providers = [provider.lower() for provider in get_approved_providers(ecoregion_path.stem)]

    for y in range(0, rows, block_size):
        num_rows = min(block_size, rows - y)
        for x in range(0, cols, block_size):
            num_cols = min(block_size, cols - x)
            mask_chunk = band.ReadAsArray(x, y, num_cols, num_rows)

            if not np.any(mask_chunk == 1):
                continue

            presence_chunk = np.zeros((num_rows, num_cols), dtype=np.uint8)

            chunk_min_x = geo_t[0] + x * geo_t[1]
            chunk_max_y = geo_t[3] + y * geo_t[5]
            chunk_max_x = chunk_min_x + num_cols * geo_t[1]
            chunk_min_y = chunk_max_y + num_rows * geo_t[5]

            bounds = [chunk_min_x, chunk_min_y, chunk_max_x, chunk_max_y]

            for vrt in vrts:
                vrt_provider = '_'.join(vrt.stem.split('_')[3:])
                if vrt_provider.lower() not in approved_providers:
                    print(f'- skipping unapproved provider: {vrt_provider}', flush=True)
                    continue

                warp_options = gdal.WarpOptions(
                    format='MEM',
                    outputBounds=bounds,
                    width=num_cols,
                    height=num_rows,
                    dstSRS=proj,
                    dstAlpha=True,
                    resampleAlg=gdal.GRA_NearestNeighbour
                )

                vrt_ds = gdal.Open(str(vrt))
                if vrt_ds is None:
                    continue

                tmp_ds = gdal.Warp('', vrt_ds, options=warp_options)

                if tmp_ds is not None and tmp_ds.RasterCount >= 1:
                    alpha_band_idx = tmp_ds.RasterCount 
                    band_ref = tmp_ds.GetRasterBand(alpha_band_idx)
                    alpha_chunk = band_ref.ReadAsArray()
                    presence_chunk |= (alpha_chunk > 0).astype(np.uint8)
                    band_ref = None

                # Safely release warped GDAL datasets within the loop
                del tmp_ds
                del vrt_ds

            update_idx = (mask_chunk == 1) & (presence_chunk > 0)
            if np.any(update_idx):
                total_burns += int(np.sum(update_idx))
                mask_chunk[update_idx] = 2
                band.WriteArray(mask_chunk, x, y)

    band.FlushCache()
    band = None
    ds.BuildOverviews("NONE", [])
    ds.BuildOverviews("NEAREST", [2, 4, 8, 16])
    ds = None
    gc.collect()

    return f"- {ecoregion_path.stem}: {total_burns} training pixels marked."


def _vrt_to_mask_worker(vrt_path: str, scratch_dir: pathlib.Path, geo_t: list[float], cols: int, rows: int, target_srs_wkt: str) -> str:
    """Converts one VRT into a detailed binary mask (1=data, 0=nodata)."""

    # Force GDAL to reset internal network state for this process
    gdal.VSICurlClearCache()
    _set_gdal_s3_options()

    pid = os.getpid()
    vrt_name = pathlib.Path(vrt_path).stem
    local_mask_path = scratch_dir / f"part_{vrt_name}.tif"

    if local_mask_path.exists() and local_mask_path.stat().st_size > 0:
        print(f"[Worker {pid}] Found existing scratch file, skipping: {vrt_name}")
        return str(local_mask_path)
    
    xmin = geo_t[0]
    res_x = abs(geo_t[1])
    ymax = geo_t[3]
    res_y = abs(geo_t[5])
    
    xmax = xmin + (cols * res_x)
    ymin = ymax - (rows * res_y)

    try:
        src_ds = gdal.Open(vrt_path)
        if src_ds is None:
            raise RuntimeError(f"Could not open VRT dataset: {vrt_path}")
            
        src_nodata = src_ds.GetRasterBand(1).GetNoDataValue()
        src_ds = None

        with tempfile.TemporaryDirectory(dir=scratch_dir) as tmp_work:
            tmp_warp = pathlib.Path(tmp_work) / "warp_with_alpha.tif"
            
            warp_opts = {
                'format': 'GTiff',
                'outputBounds': [xmin, ymin, xmax, ymax],
                'xRes': res_x,
                'yRes': res_y,
                'width': cols,
                'height': rows,
                'dstSRS': target_srs_wkt,
                'dstAlpha': True,
                'resampleAlg': gdal.GRA_NearestNeighbour,
                'targetAlignedPixels': True,
                'creationOptions': ['COMPRESS=LZW', 'TILED=YES']
            }
            
            if src_nodata is not None:
                warp_opts['srcNodata'] = src_nodata

            gdal.Warp(str(tmp_warp), vrt_path, **warp_opts)
            
            ds = gdal.Open(str(tmp_warp))
            gdal.Translate(
                str(local_mask_path),
                ds,
                bandList=[2], 
                format='GTiff',
                creationOptions=[
                    'COMPRESS=DEFLATE', 
                    'PREDICTOR=2',
                    'TILED=YES', 
                    'BLOCKXSIZE=512', 
                    'BLOCKYSIZE=512', 
                    'SPARSE_OK=YES'
                ]
            )
            ds = None
            
        print(f"[Worker {pid}] Detailed mask complete: {vrt_name}")
        return str(local_mask_path)
    except Exception as e:
        print(f"!!! [Worker {pid}] Failed {vrt_name}: {e}")
        return None


class RasterMaskEngine(Engine):
    def __init__(self, param_lookup, pilot_mode, use_s3: bool = None):
        super().__init__()
        self.param_lookup = param_lookup
        self.pilot_mode = pilot_mode
        self.local_tmp_dir = None

        if use_s3 is not None:
            self.use_s3 = use_s3
        else:
            env_val = str(self.param_lookup.get('env', '')).lower() if isinstance(self.param_lookup, dict) else ''
            self.use_s3 = env_val in ('aws', 's3', 'cloud', 'prod')

    def create_mask_vector_files(
        self,
        output_prefix: str,
        ecoregion: str,
        outputs: str = None,
        s3_files: s3fs.S3FileSystem = None,
        er_dir: Path = None,
    ) -> dict:
        """Main factory function for creating additional mask vector datasets"""

        mask_results = {'parquets': 0, 'subgrid_layers': 0}
        pilot_mode = getattr(self, 'pilot_mode', False)

        tasks = [
            ('prediction', str(get_config_item('MASK', 'PREDICTION_MASK_PQ', pilot_mode=pilot_mode)).lstrip('/')),
            ('training', str(get_config_item('MASK', 'TRAINING_MASK_PQ', pilot_mode=pilot_mode)).lstrip('/'))
        ]

        if self.use_s3:
            ecoregion_path = f'{output_prefix}/{ecoregion}' if output_prefix else ecoregion
            bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
            mask_sub = get_config_item('MASK', 'SUBFOLDER')
            subgrids_gpkg_subpath = get_config_item('MODEL', 'SUBGRIDS')
            for mask_type, suffix in tasks:
                tif_path = UPath(f"s3://{bucket}/{ecoregion_path}/{mask_sub}/{mask_type}_mask_{ecoregion}.tif")
                if tif_path.exists():
                    self.raster_mask_to_parquet(ecoregion_path, tif_path, mask_type, outputs)
                    mask_results['parquets'] += 1

                    mask_path = UPath(f"s3://{bucket}/{ecoregion_path}/{mask_sub}/{suffix}")
                    subgrid_gpkg_prefix = UPath(f"s3://{bucket}/{ecoregion_path}/{subgrids_gpkg_subpath}")
                    self.create_subgrids(mask_path, subgrid_gpkg_prefix, mask_type, outputs, s3_files)
                    mask_results['subgrid_layers'] += 1
        else:
            print(f'- Beginning vector file creation', flush=True)
            for mask_type, suffix in tasks:
                print(f' - Beginning {mask_type} from {suffix}', flush=True)
                tif_path = er_dir / get_config_item('MASK', 'SUBFOLDER') / f"{mask_type}_mask_{ecoregion}.tif"

                if tif_path.exists():
                    self.raster_mask_to_parquet(ecoregion, tif_path, mask_type, outputs, output_prefix=output_prefix)
                    mask_results['parquets'] += 1

                    mask_pq_path = er_dir / suffix
                    subgrid_gpkg_local = er_dir / get_config_item('MODEL', 'SUBGRIDS')
                    if not subgrid_gpkg_local.exists():
                        from hydro_health.engines.SubgriddingEngine import SubgriddingEngine
                        engine = SubgriddingEngine()
                        engine.run(ecoregion=ecoregion)
                    if mask_pq_path.exists():
                        self.create_subgrids(mask_pq_path, subgrid_gpkg_local, mask_type, outputs)
                        mask_results['subgrid_layers'] += 1

        return mask_results

    def create_s3_prediction_mask(self, ecoregion: str, output_prefix: str, wkt_geom: str) -> None:
        """Build the base prediction mask (Value 1) for the ecoregion polygon."""

        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        mask_sub = get_config_item('MASK', 'SUBFOLDER')
        if output_prefix:
            s3_key = f"{output_prefix}/{ecoregion}/{mask_sub}/prediction_mask_{ecoregion}.tif"
        else:
            s3_key = f"{ecoregion}/{mask_sub}/prediction_mask_{ecoregion}.tif"

        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(32617)
        target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        mem_ds = ogr.GetDriverByName('Memory').CreateDataSource(f'mem_{ecoregion}')
        mem_layer = mem_ds.CreateLayer('selected_ecoregion', srs=target_srs, geom_type=ogr.wkbPolygon)
        feat = ogr.Feature(mem_layer.GetLayerDefn())
        feat.SetGeometry(ogr.CreateGeometryFromWkt(wkt_geom))
        mem_layer.CreateFeature(feat)

        xmin, xmax, ymin, ymax = mem_layer.GetExtent()
        pixel_size = 8
        cols = max(1, int((xmax - xmin) / pixel_size))
        rows = max(1, int((ymax - ymin) / pixel_size))

        with tempfile.NamedTemporaryFile(suffix='.tif') as tmp:
            driver = gdal.GetDriverByName("GTiff")
            out_ds = driver.Create(
                tmp.name, cols, rows, 1, gdal.GDT_Byte, 
                options=[
                    "TILED=YES", 
                    "BLOCKXSIZE=512", 
                    "BLOCKYSIZE=512", 
                    "SPARSE_OK=YES", 
                    "COMPRESS=DEFLATE"
                ]
            )
            out_ds.SetGeoTransform((xmin, pixel_size, 0, ymax, 0, -pixel_size))
            out_ds.SetProjection(target_srs.ExportToWkt())
            out_ds.GetRasterBand(1).SetNoDataValue(0)
            gdal.RasterizeLayer(out_ds, [1], mem_layer, burn_values=[1])

            out_ds.BuildOverviews("NONE", [])
            out_ds.BuildOverviews("NEAREST", [2, 4, 8, 16])
            out_ds = None 

            boto3.client('s3').upload_file(tmp.name, bucket, s3_key)

    def create_subgrids(self, mask_gdf: Path | UPath, subgrid_gpkg_path: Path | UPath | str, process_type: str, outputs: str = None, s3_files: s3fs.S3FileSystem = None) -> None:
        """Create subgrids layer by intersecting grid tiles with the mask geometries."""

        mask_gdf_path = str(mask_gdf)
        self.write_message(f"Preparing {process_type} sub-grids...", outputs)
        self.write_message(f" - Reading mask GeoDataFrame from: {mask_gdf_path}", outputs)

        # Load mask GeoDataFrame directly
        mask_gdf_df = gpd.read_parquet(mask_gdf_path, filesystem=s3_files if self.use_s3 else None)
        if mask_gdf_df.empty:
            self.write_message(f" -> Mask GeoDataFrame is empty, skipping subgrid creation.", outputs)
            return

        subgrids_layer = get_config_item("MODEL", "SUBGRIDS_LAYER")

        with tempfile.TemporaryDirectory(dir=self.local_tmp_dir) as task_tmp_dir:
            if self.use_s3:
                local_tmp_path = Path(task_tmp_dir) / "subgrids_tmp.gpkg"

                # Download base GeoPackage locally
                self.write_message(f" -> Downloading base GeoPackage from S3...", outputs)
                s3_files.get(str(subgrid_gpkg_path), str(local_tmp_path))
            else:
                local_tmp_path = Path(subgrid_gpkg_path)

            with fiona.open(str(local_tmp_path), layer=subgrids_layer) as src:
                subgrid_crs = src.crs

            # Transform mask bounding box instead of full dataset
            mask_bounds = mask_gdf_df.total_bounds  # (xmin, ymin, xmax, ymax)
            if mask_gdf_df.crs != subgrid_crs:
                transformer = Transformer.from_crs(mask_gdf_df.crs, subgrid_crs, always_xy=True)
                xmin, ymin = transformer.transform(mask_bounds[0], mask_bounds[1])
                xmax, ymax = transformer.transform(mask_bounds[2], mask_bounds[3])
                subgrid_bbox = (min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax))
            else:
                subgrid_bbox = mask_bounds

            self.write_message(f" - Reading filtered subgrids locally via bbox...", outputs)

            # Fast spatial index read on the local file
            sub_grids = gpd.read_file(
                str(local_tmp_path), 
                layer=subgrids_layer, 
                bbox=subgrid_bbox, 
                engine="fiona"
            )

            if sub_grids.empty:
                self.write_message(f" -> No subgrids matched bbox {subgrid_bbox}", outputs)
                return

            # Reproject only the spatial subset to mask CRS
            if sub_grids.crs != mask_gdf_df.crs:
                sub_grids = sub_grids.to_crs(mask_gdf_df.crs)

            intersecting_sub_grids = gpd.sjoin(sub_grids, mask_gdf_df[['geometry']], how="inner", predicate="intersects")

            tile_id_col = "tile_id" if "tile_id" in intersecting_sub_grids.columns else "original_tile"
            intersecting_sub_grids = (
                intersecting_sub_grids
                .drop_duplicates(subset=[tile_id_col])
                .drop(columns=["index_right"], errors="ignore")
            )

            target_layer = f"{process_type}_intersecting_subgrids"

            self.write_message(f" -> Writing layer '{target_layer}' to local GeoPackage...", outputs)
            intersecting_sub_grids.to_file(
                str(local_tmp_path),
                layer=target_layer,
                driver="GPKG",
                mode="w",
                engine="fiona"
            )

            if self.use_s3:
                self.write_message(f" - Uploading updated GeoPackage to S3: {subgrid_gpkg_path}", outputs)
                s3_files.put(str(local_tmp_path), str(subgrid_gpkg_path))

        self.write_message(f"[SUCCESS] Successfully wrote layer '{target_layer}' to: {subgrid_gpkg_path}", outputs)

    def create_s3_training_mask(self, ecoregion: str, s3_vrt_paths: list[str], output_prefix: str, outputs: str) -> str:
        """Tile-based merge using bitwise OR to combine bathymetry masks."""

        _set_gdal_s3_options()

        scratch_dir = pathlib.Path.home() / f"gdal_scratch_{ecoregion}"
        scratch_dir.mkdir(exist_ok=True)

        local_pred_path = scratch_dir / "base_pred.tif"
        local_raw_path = scratch_dir / "raw_training_merge.tif"
        final_compressed_path = scratch_dir / f"training_mask_{ecoregion}.tif"

        s3_client = boto3.client('s3', region_name='us-east-2')
        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        mask_sub = get_config_item('MASK', 'SUBFOLDER')

        try:
            self.write_message(f"- Building training mask", outputs)
            if not local_pred_path.exists():
                self.write_message(f"Downloading base prediction mask for {ecoregion}...", outputs)
                if output_prefix:
                    predication_mask_prefix = f"{output_prefix}/{ecoregion}/{mask_sub}/prediction_mask_{ecoregion}.tif"
                else:
                    predication_mask_prefix = f"{ecoregion}/{mask_sub}/prediction_mask_{ecoregion}.tif"
                s3_client.download_file(bucket, predication_mask_prefix, str(local_pred_path))

            base_ds = gdal.Open(str(local_pred_path))
            geo_t = base_ds.GetGeoTransform()
            target_srs_wkt = base_ds.GetProjection()
            cols, rows = base_ds.RasterXSize, base_ds.RasterYSize
            base_ds = None 

            vsi_vrt_paths = [v.replace("s3://", "/vsis3/") for v in s3_vrt_paths]
            worker_func = partial(
                _vrt_to_mask_worker, 
                scratch_dir=scratch_dir, 
                geo_t=geo_t, 
                cols=cols, 
                rows=rows, 
                target_srs_wkt=target_srs_wkt
            )

            self.write_message(f"Starting worker swarm for {len(vsi_vrt_paths)} detailed VRT masks...", outputs)
            gc.collect()

            # Lower worker count if lingering issues
            with ProcessPoolExecutor(max_workers=6) as executor:
                mask_files = list(executor.map(worker_func, vsi_vrt_paths))

            valid_masks = [f for f in mask_files if f is not None]

            # Initialize training mask from prediction mask
            gdal.Translate(
                str(local_raw_path), 
                str(local_pred_path), 
                options=gdal.TranslateOptions(format="GTiff", creationOptions=["TILED=YES", "BIGTIFF=YES"])
            )

            train_ds = gdal.Open(str(local_raw_path), gdal.GA_Update)
            train_band = train_ds.GetRasterBand(1)
            mask_dss = [gdal.Open(m) for m in valid_masks]
            mask_bands = [ds.GetRasterBand(1) for ds in mask_dss]

            self.write_message(f"Merging {len(valid_masks)} partial masks with exhaustive OR logic...", outputs)
            tile_size = 4096 
            for y in range(0, rows, tile_size):
                win_y = min(tile_size, rows - y)
                for x in range(0, cols, tile_size):
                    win_x = min(tile_size, cols - x)
                    prediction_chunk = train_band.ReadAsArray(x, y, win_x, win_y)
                    starting_mask = np.zeros((win_y, win_x), dtype=np.uint8)

                    for mask_band in mask_bands:
                        mask_block = mask_band.ReadAsArray(x, y, win_x, win_y)
                        starting_mask |= (mask_block > 0).astype(np.uint8)

                    mask_indices = (prediction_chunk == 1) & (starting_mask > 0)

                    if np.any(mask_indices):
                        prediction_chunk[mask_indices] = 2
                        train_band.WriteArray(prediction_chunk, x, y)

            train_band.FlushCache()
            train_ds = None
            mask_dss = None 

            # Final Compress and Upload
            gdal.Translate(
                str(final_compressed_path),
                str(local_raw_path),
                options=gdal.TranslateOptions(
                    format="GTiff", 
                    creationOptions=[
                        "COMPRESS=DEFLATE", 
                        "PREDICTOR=2", 
                        "TILED=YES", 
                        "BLOCKXSIZE=512", 
                        "BLOCKYSIZE=512", 
                        "BIGTIFF=YES"
                    ]
                ),
            )

            final_ds = gdal.Open(str(final_compressed_path), gdal.GA_Update)
            final_ds.BuildOverviews("NONE", [])
            final_ds.BuildOverviews("NEAREST", [2, 4, 8, 16])
            final_ds = None

            if output_prefix:
                s3_key = f"{output_prefix}/{ecoregion}/{mask_sub}/training_mask_{ecoregion}.tif"
            else:
                s3_key = f"{ecoregion}/{mask_sub}/training_mask_{ecoregion}.tif"
            s3_client.upload_file(str(final_compressed_path), bucket, s3_key)

            # CLEANUP ON SUCCESS ONLY: Delete scratch directory after successful S3 upload
            gc.collect()
            shutil.rmtree(scratch_dir)
            self.write_message(f"Success! Cleaned up EBS scratch space: {scratch_dir}", outputs)

            return f"{ecoregion}: Training mask completed"

        except Exception as e:
            # PRESERVE ON FAILURE: Keep scratch_dir intact so existing part_*.tif files can be reused
            self.write_message(f"!!! Error in create_training_mask for {ecoregion}: {e}", outputs)
            self.write_message(f"Keeping scratch directory for debugging/resume: {scratch_dir}", outputs)
            raise e

    def find_provider_vrts(self, ecoregion: str, manual_downloads: bool, outputs: str) -> list[str]:
        """Obtain list of approved VRT S3 paths."""

        s3 = s3fs.S3FileSystem()
        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        dc_sub = get_config_item('DIGITALCOAST', 'SUBFOLDER')

        # TODO _DTS.tif files don't match approved providers and are excluded
        # Might be worth explicitly skipping them
        approved_providers = [p.lower() for p in get_approved_providers(ecoregion)]

        search_paths = [f"s3://{bucket}/{ecoregion}/{dc_sub}/DigitalCoast"]
        if manual_downloads: 
            search_paths.append(f"s3://{bucket}/{ecoregion}/{dc_sub}/Digital_Coast_Manual_Downloads")
        # self.write_message(f"- approved: {approved_providers}", outputs)
        found = []
        for path in search_paths: 
            all_vrts = s3.glob(f"{path}/**/mosaic_*.vrt")
            for vrt_path in all_vrts:
                vrt_name = pathlib.Path(vrt_path).stem
                vrt_provider = '_'.join(vrt_name.split('_')[3:])  # No year, ex: DEM_USDA_NRCS_USGS_59010
                if vrt_provider.lower() in approved_providers:  # could use any() to be more inclusive
                    found.append(vrt_path)
                else:
                    data_type = 'Digital_Coast_Manual_Downloads' if manual_downloads else 'Digital_Coast'
                    self.write_message(f"- Skipping {data_type} unapproved provider: {vrt_provider}", outputs)
        if found:
            self.write_message(f"- Found {len(found)} DigitalCoast providers", outputs)
        return found

    def raster_mask_to_parquet(self, ecoregion_path: str, raster_path: Path | UPath, process_type: str, outputs: str = None, output_prefix: str = None) -> gpd.GeoDataFrame:
        """ Convert a raster file to a GeoDataFrame by extracting shapes and their geometries in memory-safe chunks."""

        self.write_message(f"Creating {process_type} mask GeoDataFrame from: {raster_path}", outputs)

        pilot_mode = getattr(self, 'pilot_mode', False)
        open_path = str(raster_path)
        if self.use_s3:
            open_path = open_path.replace("s3://", "/vsis3/")

        geometries = []

        with rasterio.open(open_path) as src:
            block_size = 4096

            for y in range(0, src.height, block_size):
                for x in range(0, src.width, block_size):
                    window = rasterio.windows.Window(
                        x, y, 
                        min(block_size, src.width - x), 
                        min(block_size, src.height - y)
                    )

                    mask_chunk = src.read(1, window=window, out_dtype='uint8')

                    if process_type == 'prediction':
                        valid_mask = mask_chunk == 1
                    elif process_type == 'training':
                        if pilot_mode:
                            valid_mask = mask_chunk == 1
                        else:
                            valid_mask = mask_chunk == 2
                    else:
                        raise ValueError(f"Unknown process_type: {process_type}")

                    if not valid_mask.any():
                        continue

                    win_transform = src.window_transform(window)
                    shapes_gen = shapes(mask_chunk, mask=valid_mask, transform=win_transform)  

                    chunk_geoms = []
                    for geom, _ in shapes_gen:
                        chunk_geoms.append(shape(geom))

                    if chunk_geoms:
                        merged_chunk = union_all(chunk_geoms)
                        geometries.append(merged_chunk)

            crs = src.crs

        self.write_message(f" -> Extracted {len(geometries)} unified geometries. Building GeoDataFrame...", outputs)

        if geometries:
            gdf = gpd.GeoDataFrame({'geometry': geometries}, crs=crs)
        else:
            gdf = gpd.GeoDataFrame({'geometry': []}, crs=crs)

        if hasattr(self, 'target_crs') and self.target_crs and not gdf.empty:
            gdf = gdf.to_crs(self.target_crs)   

        if not gdf.empty:
            gdf['geometry'] = gdf.geometry.make_valid().buffer(0)

        if process_type == 'prediction':
            parquet_path = get_config_item('MASK', 'PREDICTION_MASK_PQ', pilot_mode=pilot_mode)
        else:
            parquet_path = get_config_item('MASK', 'TRAINING_MASK_PQ', pilot_mode=pilot_mode)

        if self.use_s3:
            mask_sub = get_config_item('MASK', 'SUBFOLDER')
            bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
            mask_path = UPath(f"s3://{bucket}/{ecoregion_path}/{mask_sub}/{parquet_path}")
        else:
            suffix = str(parquet_path).lstrip('/')
            base_dir = pathlib.Path(self.param_lookup['output_directory'].valueAsText)
            mask_path = base_dir / output_prefix / ecoregion_path / suffix if output_prefix else base_dir / ecoregion_path / suffix
            mask_path.parent.mkdir(parents=True, exist_ok=True)

        self.write_message(f"Saving {process_type} mask GeoDataFrame to: {mask_path}", outputs)   

        gdf.to_parquet(str(mask_path))

        return gdf

    def remerge_training_mask(self, ecoregion: str, outputs: str) -> str:
        """Standalone 'Merge-Only' function using existing part_*.tif scratch files."""

        _set_gdal_s3_options()

        scratch_dir = pathlib.Path.home() / f"gdal_scratch_{ecoregion}"
        local_pred_path = scratch_dir / "base_pred.tif"
        local_raw_path = scratch_dir / "raw_training_merge.tif"
        final_compressed_path = scratch_dir / f"training_mask_{ecoregion}.tif"

        if not local_pred_path.exists():
            return f"Error: {local_pred_path} not found. Need the base prediction mask to continue."

        valid_masks = [str(f) for f in scratch_dir.glob("part_*.tif")]

        if not valid_masks:
            return f"Error: No part_*.tif files found in {scratch_dir}"

        try:
            self.write_message(f"Remerging {len(valid_masks)} files for {ecoregion}...", outputs)

            gdal.Translate(
                str(local_raw_path), 
                str(local_pred_path), 
                options=gdal.TranslateOptions(format="GTiff", creationOptions=["TILED=YES", "BIGTIFF=YES"])
            )

            train_ds = gdal.Open(str(local_raw_path), gdal.GA_Update)
            train_band = train_ds.GetRasterBand(1)
            cols, rows = train_ds.RasterXSize, train_ds.RasterYSize

            mask_dss = [gdal.Open(partial_mask) for partial_mask in valid_masks]
            mask_bands = [ds.GetRasterBand(1) for ds in mask_dss]

            tile_size = 4096 
            for y in range(0, rows, tile_size):
                win_y = min(tile_size, rows - y)
                for x in range(0, cols, tile_size):
                    win_x = min(tile_size, cols - x)

                    prediction_chunk = train_band.ReadAsArray(x, y, win_x, win_y)
                    starting_mask = np.zeros((win_y, win_x), dtype=np.uint8)

                    for mb in mask_bands:
                        m_tile = mb.ReadAsArray(x, y, win_x, win_y)
                        starting_mask |= (m_tile > 0).astype(np.uint8)

                    mask_indices = (prediction_chunk == 1) & (starting_mask > 0)

                    if np.any(mask_indices):
                        prediction_chunk[mask_indices] = 2
                        train_band.WriteArray(prediction_chunk, x, y)

            train_band.FlushCache()
            train_ds = None
            mask_dss = None 

            self.write_message(f"Compressing and uploading rebuilt mask...", outputs)
            gdal.Translate(
                str(final_compressed_path),
                str(local_raw_path),
                options=gdal.TranslateOptions(
                    format="GTiff", 
                    creationOptions=[
                        'COMPRESS=DEFLATE', 
                        'PREDICTOR=2',
                        'TILED=YES', 
                        'BLOCKXSIZE=512', 
                        'BLOCKYSIZE=512', 
                        'SPARSE_OK=YES'
                    ]
                ),
            )

            final_ds = gdal.Open(str(final_compressed_path), gdal.GA_Update)
            final_ds.BuildOverviews("NONE", [])
            final_ds.BuildOverviews("NEAREST", [2, 4, 8, 16])
            final_ds = None

            s3_client = boto3.client('s3', region_name='us-east-2')
            bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
            mask_sub = get_config_item('MASK', 'SUBFOLDER')
            s3_key = f"{ecoregion}/{mask_sub}/training_mask_{ecoregion}.tif"

            s3_client.upload_file(str(final_compressed_path), bucket, s3_key)

            # CLEANUP ON SUCCESS ONLY
            gc.collect()
            shutil.rmtree(scratch_dir)
            self.write_message(f"Remerge complete! Cleaned up EBS scratch space: {scratch_dir}", outputs)

            return f"{ecoregion}: Remerge complete. S3 updated."

        except Exception as e:
            self.write_message(f"!!! Error in remerge_training_mask for {ecoregion}: {e}", outputs)
            self.write_message(f"Keeping scratch directory for re-trying: {scratch_dir}", outputs)
            raise e

    def run(self, outputs: str, output_prefix: str, manual_downloads=False) -> None:
        """Main run script for RasterMaskEngine"""

        mask_sub = get_config_item('MASK', 'SUBFOLDER')
        base_prefix = pathlib.Path(output_prefix) if output_prefix else pathlib.Path()

        if self.use_s3:
            print('Starting RasterMaskEngine (S3)')
            s3_files = s3fs.S3FileSystem()
            existing_ers = [f.split('/')[-1] for f in s3_files.glob(f"s3://{get_config_item('SHARED', 'OUTPUT_BUCKET')}/ER*")]

            self.local_tmp_dir = pathlib.Path.home() / "local_tmp_dir"
            self.local_tmp_dir.mkdir(parents=True, exist_ok=True)

            gpkg = str(INPUTS / get_config_item('SHARED', 'MASTER_GRIDS'))
            gdf = gpd.read_file(gpkg, layer='Enhanced_EcoRegions_50m').to_crs("EPSG:32617")
            gdf = gdf[gdf['EcoRegion'].isin(existing_ers)]

            for _, row in gdf.iterrows():
                er = row['EcoRegion']
                if er in self.param_lookup['eco_regions'].value:
                    mask_results = {'tifs': 0, 'parquets': 0, 'subgrid_layers': 0}

                    self.create_s3_prediction_mask(er, output_prefix, row['geometry'].wkt)
                    mask_results['tifs'] += 1

                    vrts = self.find_provider_vrts(er, manual_downloads, outputs)
                    if vrts:
                        vrt_list = [f"s3://{v}" if not v.startswith('s3://') else v for v in vrts]
                        result_string = self.create_s3_training_mask(er, vrt_list, output_prefix, outputs)
                        self.write_message(result_string, outputs)
                        mask_results['tifs'] += 1

                    vec_stats = self.create_mask_vector_files(output_prefix, er, outputs, s3_files=s3_files)
                    mask_results.update(vec_stats)

                    er_prefix = base_prefix / er / mask_sub
                    self.write_run_manifest(er_prefix, mask_results)
        else:
            print('Starting RasterMaskEngine', flush=True)
            gc.collect()

            output_folder = OUTPUTS / output_prefix if output_prefix else OUTPUTS
            ecoregions = [d for d in output_folder.glob('ER_*') if d.is_dir()]
            mask_results = {er.name: {'tifs': 0, 'parquets': 0, 'subgrid_layers': 0} for er in ecoregions}

            self.setup_dask(self.param_lookup['env'], n_workers=3, threads_per_worker=1)

            self.client.gather(self.client.map(_create_prediction_mask, [[er, self.param_lookup] for er in ecoregions]))
            for er in ecoregions:
                mask_results[er.name]['tifs'] += 1

            results = self.client.gather(
                self.client.map(_create_training_mask, [[er, self.param_lookup] for er in ecoregions])
            )

            for er, r in zip(ecoregions, results):
                print(r, flush=True)
                if "No VRTs found" not in r:
                    mask_results[er.name]['tifs'] += 1

            self.close_dask()
            gc.collect()

            for ecoregion in ecoregions:
                print('- Starting parquet creation')
                vec_stats = self.create_mask_vector_files(output_prefix, ecoregion.name, outputs, er_dir=ecoregion)
                mask_results[ecoregion.name].update(vec_stats)

                er_prefix = base_prefix / ecoregion.name / mask_sub
                self.write_run_manifest(er_prefix, mask_results[ecoregion.name])
