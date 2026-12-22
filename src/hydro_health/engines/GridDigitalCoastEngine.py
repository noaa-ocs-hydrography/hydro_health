import os
import json
import pathlib
import tempfile
import s3fs
import pandas as pd
import geopandas as gpd
from osgeo import gdal

from hydro_health.engines.Engine import Engine
from hydro_health.helpers.tools import get_config_item, get_approved_providers

INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'


def _is_dts_vrt(stem: str) -> bool:
    """Check whether a VRT stem ends with _DTS."""

    return stem.upper().endswith('_DTS')


def _strip_dts_suffix(stem: str) -> str:
    """Strip _DTS suffix for provider and shapefile lookups."""

    return stem[:-4] if _is_dts_vrt(stem) else stem


def _build_output_filename(vrt_stem: str, tile_id: str) -> str:
    """Format output GeoTIFF filename, keeping _DTS at the very end."""

    base_stem = _strip_dts_suffix(vrt_stem)
    dts_suffix = "_DTS" if _is_dts_vrt(vrt_stem) else ""
    return f"{base_stem}_{tile_id}{dts_suffix}.tiff"


def _get_warp_params(ds) -> tuple:
    """Determine NoData value and DEFLATE predictor from the VRT's first raster band."""
    
    band = ds.GetRasterBand(1)
    src_nodata = band.GetNoDataValue()
    nodata_val = src_nodata if src_nodata is not None else -9999

    predictor = "3" if band.DataType in (gdal.GDT_Float32, gdal.GDT_Float64) else "2"
    creation_options = [
        "COMPRESS=DEFLATE",
        f"PREDICTOR={predictor}",
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
    ]
    return nodata_val, creation_options


def _is_raster_empty(ds, nodata_val=-9999) -> bool:
    """Helper to check if a warped dataset is a 1x1 placeholder or pure NoData"""

    if ds is None:
        return True
    
    x_size, y_size = ds.RasterXSize, ds.RasterYSize
    if x_size <= 1 or y_size <= 1 or ds.RasterCount == 0:
        return True

    band = ds.GetRasterBand(1)
    try:
        stats = band.ComputeRasterMinMax(False)
        # If min and max both equal the nodata value, the tile is empty
        if stats[0] == nodata_val and stats[1] == nodata_val:
            return True
    except Exception:
        # If stats computation fails on a tiny/empty band, treat as empty
        return True

    return False


def _grid_single_vrt_s3(params: list) -> str:
    """Grid a single S3 VRT"""

    vrt_s3_path, ecoregion_prefix, bluetopo_grids, blue_topo_gdf, param_lookup = params

    engine = GridDigitalCoastEngine(param_lookup)
    
    s3_files = s3fs.S3FileSystem()
    gdal.SetConfigOption('CPL_VSIL_USE_TEMP_FILE_FOR_RANDOM_WRITE', 'YES')
    gdal.SetConfigOption('CPL_VSIL_S3_WRITE_SUPPORT', 'YES')
    gdal.SetCacheMax(536870912)  # 512MB
    gdal.UseExceptions()

    vrt_ds = None
    vrt_stem = pathlib.Path(vrt_s3_path).stem
    base_stem = _strip_dts_suffix(vrt_stem)
    vsi_vrt_path = f"/vsis3/{vrt_s3_path}"
    
    try:
        vrt_ds = gdal.Open(vsi_vrt_path)
        vrt_projection = vrt_ds.GetProjection()
        nodata_val, creation_options = _get_warp_params(vrt_ds)
        
        # Start at year: e.g. 2016_DEM_NOAA_NGS_48372
        provider_folder_name = '_'.join(base_stem.split('_')[2:])
        digital_coast_folder = pathlib.Path(vrt_s3_path).parents[0]
        
        shp_search_path = f"{digital_coast_folder}/{provider_folder_name}/**/*.shp"
        shp_matches = s3_files.glob(shp_search_path)
        
        tileindex_matches = [f for f in shp_matches if 'tileindex' in pathlib.Path(f).name.lower()]
        if tileindex_matches:
            target_shp = tileindex_matches[0]
        elif shp_matches:
            target_shp = shp_matches[0]
        else:
            return {"message": f" - Skipped: No shapefile for {vrt_stem}", "tiled_count": 0}

        with tempfile.TemporaryDirectory() as tmpdir:
            shp_base_name = target_shp.rsplit('.', 1)[0]
            local_base = os.path.join(tmpdir, "tileindex")
            
            # Download sidecar files (.shp, .shx, .dbf, .prj)
            for ext in ['.shp', '.shx', '.dbf', '.prj']:
                s3_target = f"{shp_base_name}{ext}"
                if s3_files.exists(s3_target):
                    s3_files.get(s3_target, f"{local_base}{ext}")
            
            raw_gdf = gpd.read_file(f"{local_base}.shp")
            if raw_gdf.crs != blue_topo_gdf.crs:
                raw_gdf = raw_gdf.to_crs(blue_topo_gdf.crs)
            
            # Dissolve geometries on the fly
            try:
                dissolve_geom = raw_gdf.geometry.union_all()
            except AttributeError:
                dissolve_geom = raw_gdf.geometry.unary_union

        intersecting_tiles = blue_topo_gdf[
            (blue_topo_gdf['tile'].isin(bluetopo_grids)) & 
            (blue_topo_gdf.intersects(dissolve_geom))
        ]

        tiled_sub = get_config_item('DIGITALCOAST', 'TILED_SUBFOLDER')

        tiled_count = 0
        for _, tile_row in intersecting_tiles.iterrows():
            folder_name = tile_row['tile']
            out_filename = _build_output_filename(vrt_stem, folder_name)
            s3_out_file = f"{ecoregion_prefix}/{tiled_sub}/{folder_name}/{out_filename}"

            if s3_files.exists(s3_out_file):
                continue

            with tempfile.NamedTemporaryFile(suffix=".tiff", delete=False) as tmp_file:
                local_tmp_path = tmp_file.name

            in_memory_geojson = f"/vsimem/cutline_{folder_name}_{vrt_stem}.json"
            tile_geojson = {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": tile_row.geometry.__geo_interface__}]
            }
            gdal.FileFromMemBuffer(in_memory_geojson, json.dumps(tile_geojson))

            gdal.Warp(
                local_tmp_path, vrt_ds, format='GTiff',
                cutlineDSName=in_memory_geojson, cropToCutline=True,
                dstNodata=nodata_val, srcSRS=vrt_projection, dstSRS=vrt_projection,
                cutlineSRS=blue_topo_gdf.crs.to_wkt(),
                creationOptions=creation_options
            )

            # POST Warp check for BT tile that intersected provider tile scheme, but not valid data areas
            check_ds = gdal.Open(local_tmp_path, gdal.GA_ReadOnly)
            empty_tile = _is_raster_empty(check_ds, nodata_val=nodata_val)
            check_ds = None

            if empty_tile:
                if os.path.exists(local_tmp_path):
                    os.remove(local_tmp_path)
                gdal.Unlink(in_memory_geojson)
                engine.write_message(f" - Skipped empty warp: {s3_out_file}", param_lookup['output_directory'].valueAsText)
                continue

            final_ds = gdal.Open(local_tmp_path, gdal.GA_Update)
            final_ds.BuildOverviews("BILINEAR", [2, 4, 8])
            final_ds = None

            s3_files.put(local_tmp_path, s3_out_file)
            tiled_count += 1
            if os.path.exists(local_tmp_path):
                os.remove(local_tmp_path)
            gdal.Unlink(in_memory_geojson)
            engine.write_message(f" - Processed S3: {s3_out_file}", param_lookup['output_directory'].valueAsText)

        return {"message": f" - Processed S3: {vrt_stem} ({tiled_count} files)", "tiled_count": tiled_count}
    except Exception as e:
        return {"message": f" - S3 Error on {vrt_stem}: {str(e)}", "tiled_count": 0}
    finally:
        vrt_ds = None


def _grid_single_vrt_local(params: list) -> str:
    """Grid a single local VRT"""

    vrt_path, ecoregion, bluetopo_grids, blue_topo_gdf, param_lookup = params
    engine = GridDigitalCoastEngine(param_lookup)

    vrt_ds = None
    
    try:
        vrt = pathlib.Path(vrt_path)
        base_stem = _strip_dts_suffix(vrt.stem)
        vrt_ds = gdal.Open(str(vrt))
        vrt_proj = vrt_ds.GetProjection()
        nodata_val, creation_options = _get_warp_params(vrt_ds)
        
        outputs = param_lookup['output_directory'].valueAsText
        # Start at year: e.g. 2016_DEM_NOAA_NGS_48372
        vrt_data_folder = vrt.parent / '_'.join(base_stem.split('_')[2:])
        
        # Look for tileindex shapefiles first, fall back to any shapefile if needed
        shp_list = list(vrt_data_folder.rglob('tileindex*.shp'))

        if not shp_list:
            shp_list = [
                f for f in vrt_data_folder.rglob('*.shp') 
                if not f.name.startswith('.')
            ]
            
        if not shp_list:
            return {"message": f" - Skipped: No local shp for {vrt.name}", "tiled_count": 0}
            
        # Read the shapefile and dissolve on the fly
        raw_gdf = gpd.read_file(shp_list[0])
        engine.write_message(f'shp:{raw_gdf}', outputs)
        if raw_gdf.crs != blue_topo_gdf.crs:
            raw_gdf = raw_gdf.to_crs(blue_topo_gdf.crs)
        
        try:
            dissolve_geom = raw_gdf.geometry.union_all()
        except AttributeError:
            dissolve_geom = raw_gdf.geometry.unary_union

        engine.write_message(f'dissolved: {dissolve_geom}', outputs)
        
        intersecting_tiles = blue_topo_gdf[
            (blue_topo_gdf['tile'].isin(bluetopo_grids)) & 
            (blue_topo_gdf.intersects(dissolve_geom))
        ]
        
        engine.write_message(f'shp list:{shp_list}', outputs)

        tiled_sub = get_config_item('DIGITALCOAST', 'TILED_SUBFOLDER')

        tiled_count = 0
        for _, tile_row in intersecting_tiles.iterrows():
            folder_name = tile_row['tile']
            out_dir = ecoregion / tiled_sub / folder_name
            engine.write_message(f'output_dir:{out_dir}', outputs)
            out_file = out_dir / _build_output_filename(vrt.stem, folder_name)
            engine.write_message(f'out file:{out_file}', outputs)
            
            if out_file.exists():
                continue
            
            out_dir.mkdir(parents=True, exist_ok=True)
            
            in_memory_geojson = f"/vsimem/cutline_{folder_name}_{vrt.stem}.json"
            tile_geojson = {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": tile_row.geometry.__geo_interface__}]
            }
            gdal.FileFromMemBuffer(in_memory_geojson, json.dumps(tile_geojson))

            gdal.Warp(
                str(out_file), vrt_ds, format='GTiff',
                cutlineDSName=in_memory_geojson, cropToCutline=True,
                dstNodata=nodata_val, srcSRS=vrt_proj, dstSRS=vrt_proj,
                cutlineSRS=blue_topo_gdf.crs.to_wkt(),
                creationOptions=creation_options
            )

            # POST Warp check for BT tile that intersected provider tile scheme, but not valid data areas
            check_ds = gdal.Open(str(out_file), gdal.GA_ReadOnly)
            empty_tile = _is_raster_empty(check_ds, nodata_val=nodata_val)
            check_ds = None

            if empty_tile:
                if out_file.exists():
                    out_file.unlink()
                gdal.Unlink(in_memory_geojson)
                engine.write_message(f" - Skipped empty warp: {out_file}", param_lookup['output_directory'].valueAsText)
                continue

            final_ds = gdal.Open(str(out_file), gdal.GA_Update)
            final_ds.BuildOverviews("BILINEAR", [2, 4, 8])
            final_ds = None
            tiled_count += 1
            
            gdal.Unlink(in_memory_geojson)
            engine.write_message(f" - Processed Local: {out_file}", param_lookup['output_directory'].valueAsText)
        return {"message": f" - Processed Local: {vrt.name}", "tiled_count": tiled_count}
    except Exception as e:
        return {"message": f" - Local Error {vrt.name}: {str(e)}", "tiled_count": tiled_count}
    finally:
        vrt_ds = None


class GridDigitalCoastEngine(Engine):
    """Class for gridding DigitalCoast VRT files against BlueTopo polygons"""

    def __init__(self, param_lookup) -> None:
        super().__init__()
        self.param_lookup = param_lookup

    def process_s3_vrt_gridding(self, blue_topo_gdf_future, outputs: str, data_type: str, output_prefix: str) -> None:
        """Processor for gridding S3 VRT files with dask (Approved providers only)"""

        s3_files = s3fs.S3FileSystem()
        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        
        if output_prefix:
            ecoregion_paths = s3_files.glob(f"{bucket}/{output_prefix}/ER_*")
        else:
            ecoregion_paths = s3_files.glob(f"{bucket}/ER_*")

        folders = ['DigitalCoast', 'Digital_Coast_Manual_Downloads'] if data_type == 'DistanceToShore' else [data_type]
        is_dts = data_type == 'DistanceToShore'

        for ecoregion_prefix in ecoregion_paths:
            ecoregion_stem = ecoregion_prefix.rsplit('/', 1)[-1]
            print(f"Gridding S3 ecoregion: {ecoregion_prefix} ({ecoregion_stem})")
            
            bt_sub = get_config_item('BLUETOPO', 'SUBFOLDER')
            blue_topo_search = f"{ecoregion_prefix}/{bt_sub}/BlueTopo/"
            bluetopo_grids = [p.split('/')[-1] for p in s3_files.ls(blue_topo_search) if s3_files.isdir(p)]
            
            dc_sub = get_config_item('DIGITALCOAST', 'SUBFOLDER')
            vrt_files = []
            for folder in folders:
                vrt_files.extend(s3_files.glob(f"{ecoregion_prefix}/{dc_sub}/{folder}/*.vrt"))
            
            if vrt_files:
                approved_providers = [p.lower() for p in get_approved_providers(ecoregion_stem)]
                approved_vrt_files = []
                
                for vrt in vrt_files:
                    vrt_stem = pathlib.Path(vrt).stem
                    if _is_dts_vrt(vrt_stem) != is_dts:
                        continue

                    base_stem = _strip_dts_suffix(vrt_stem)
                    vrt_provider = '_'.join(base_stem.split('_')[3:])  # Start after year
                    if vrt_provider.lower() in approved_providers:
                        approved_vrt_files.append(vrt)
                    else:
                        self.write_message(f" - Skipping unapproved {data_type} S3 provider: {vrt_provider}", outputs)

                if approved_vrt_files:
                    params = [[vrt, ecoregion_prefix, bluetopo_grids, blue_topo_gdf_future, self.param_lookup] for vrt in approved_vrt_files]
                    future_tiles = self.client.map(_grid_single_vrt_s3, params)
                    tile_results = self.client.gather(future_tiles)
                    messages = [r["message"] for r in tile_results]
                    total_tiled = sum(r["tiled_count"] for r in tile_results)
                    self.print_async_results(messages, outputs)
                    
                    tiled_sub = get_config_item('DIGITALCOAST', 'TILED_SUBFOLDER')
                    manifest_sub = (
                        pathlib.Path(output_prefix) / ecoregion_stem / tiled_sub
                        if output_prefix
                        else pathlib.Path(ecoregion_stem) / tiled_sub
                    )
                    self.write_run_manifest(
                        manifest_sub,
                        extra_info={"tiled": total_tiled},
                        file_type=data_type,
                    )
                else:
                    print(f" - No approved {data_type} VRTs found for {ecoregion_stem} in S3.")
            else:
                print(f" - No VRTs found for {ecoregion_prefix} in S3.")

    def process_local_vrt_gridding(self, blue_topo_gdf_future, outputs: str, data_type: str, output_prefix: str) -> None:
        """Processor for gridding local VRT files with dask"""

        base_path = pathlib.Path(outputs)
        if output_prefix:
            ecoregions = [ecoregion for ecoregion in (base_path / output_prefix).glob('ER_*') if ecoregion.is_dir()]
        else:
            ecoregions = [ecoregion for ecoregion in base_path.glob('ER_*') if ecoregion.is_dir()]

        folders = ['DigitalCoast', 'Digital_Coast_Manual_Downloads'] if data_type == 'DistanceToShore' else [data_type]
        is_dts = data_type == 'DistanceToShore'

        for ecoregion in ecoregions:
            print(f"- Gridding local ecoregion: {ecoregion.stem}")
            
            bt_sub_path = ecoregion / get_config_item('BLUETOPO', 'SUBFOLDER') / 'BlueTopo'
            bluetopo_grids = [f.stem for f in bt_sub_path.iterdir() if f.is_dir()] if bt_sub_path.exists() else []
            
            dc_sub_path = ecoregion / get_config_item('DIGITALCOAST', 'SUBFOLDER')
            vrt_files = []
            for folder in folders:
                vrt_files.extend((dc_sub_path / folder).glob('*.vrt'))

            if vrt_files:
                approved_providers = [provider.lower() for provider in get_approved_providers(ecoregion.stem)]
                approved_vrt_files = []
                for vrt in vrt_files:
                    if _is_dts_vrt(vrt.stem) != is_dts:
                        continue

                    base_stem = _strip_dts_suffix(vrt.stem)
                    vrt_provider = '_'.join(base_stem.split('_')[3:])  # Start after year
                    if vrt_provider.lower() in approved_providers:
                        approved_vrt_files.append(vrt)

                if approved_vrt_files:
                    params = [[str(v), ecoregion, bluetopo_grids, blue_topo_gdf_future, self.param_lookup] for v in approved_vrt_files]
                    future_tiles = self.client.map(_grid_single_vrt_local, params)
                    tile_results = self.client.gather(future_tiles)
                    messages = [r["message"] for r in tile_results]
                    total_tiled = sum(r["tiled_count"] for r in tile_results)
                    self.print_async_results(messages, outputs)

                    tiled_sub = get_config_item('DIGITALCOAST', 'TILED_SUBFOLDER')
                    manifest_sub = (
                        pathlib.Path(output_prefix) / ecoregion.stem / tiled_sub
                        if output_prefix
                        else pathlib.Path(ecoregion.stem) / tiled_sub
                    )
                    self.write_run_manifest(
                        manifest_sub,
                        extra_info={"tiled": total_tiled},
                        file_type=data_type,
                    )
                else:
                    print(f" - No approved {data_type} VRTs found for {ecoregion.stem} locally.")
            else:
                print(f" - No VRTs found for {ecoregion.stem} locally.")

    def run(self, output_prefix: str, data_type: str = 'DigitalCoast') -> None:
        """Main execution method routing control using structural parameters"""

        valid_types = ['DigitalCoast', 'Digital_Coast_Manual_Downloads', 'DistanceToShore']
        if data_type not in valid_types:
            raise ValueError(f"Invalid data_type '{data_type}'. Must be one of {valid_types}")

        print(f'Starting GridDigitalCoastEngine ({data_type})')
        outputs = self.param_lookup['output_directory'].valueAsText

        self.setup_dask(self.param_lookup['env'])
        
        master_grids_path = str(INPUTS / get_config_item('SHARED', 'MASTER_GRIDS'))
        tiles_layer_name = get_config_item('SHARED', 'TILES')
        blue_topo_gdf = gpd.read_file(master_grids_path, layer=tiles_layer_name)

        [blue_topo_gdf_future] = self.client.scatter([blue_topo_gdf], broadcast=True)

        if self.param_lookup['env'] in ['local', 'remote']:
            print(f'- Beginning local {data_type} VRT gridding')
            self.process_local_vrt_gridding(blue_topo_gdf_future, outputs, data_type, output_prefix)
        else:
            print(f'- Beginning S3 {data_type} VRT gridding')
            self.process_s3_vrt_gridding(blue_topo_gdf_future, outputs, data_type, output_prefix)

        self.close_dask()
