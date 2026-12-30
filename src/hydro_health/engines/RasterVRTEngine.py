import pathlib
import shutil
import tempfile
import time
from collections import defaultdict

import boto3
from osgeo import gdal, osr
from pyproj.database import query_crs_info
from pyproj.enums import PJType
import s3fs

from hydro_health.engines.Engine import Engine
from hydro_health.helpers.tools import get_config_item


def _set_gdal_s3_options() -> None:
    """Configure GDAL /vsis3/ driver for low-latency S3 streaming."""

    gdal.SetConfigOption('AWS_NO_SIGN_REQUEST', 'NO')
    gdal.SetConfigOption('AWS_EC2_METADATA_DISABLED', 'FALSE')
    gdal.SetConfigOption('AWS_REGION', 'us-east-2')
    gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
    gdal.SetConfigOption('VSI_CACHE', 'TRUE')  # Enable byte-range caching
    gdal.SetConfigOption('VSI_CACHE_SIZE', '25000000')  # 25 MB RAM cache pool per thread
    gdal.SetConfigOption('GDAL_HTTP_MERGE_CONSECUTIVE_RANGES', 'YES')
    gdal.SetConfigOption('GDAL_HTTP_MULTIPLEX', 'YES')
    gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')  # Prevents writing .aux.xml to /vsis3/


def _read_geotiff_metadata(raw_prefix: str) -> dict:
    """Read native CRS and nodata metadata over /vsis3/ via Dask workers."""

    _set_gdal_s3_options()

    s3_bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')

    clean_path = raw_prefix.replace('s3://', '').lstrip('/')
    parts = clean_path.split('/')
    if parts[0] == s3_bucket:
        parts = parts[1:]

    relative_s3_key = '/'.join(parts)
    vsi_path = f'/vsis3/{s3_bucket}/{relative_s3_key}'

    ds = None
    try:
        ds = gdal.Open(vsi_path)
        if ds is None:
            return None

        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()

        src_srs = ds.GetSpatialRef()
        epsg_code = None
        raw_wkt = None

        if src_srs:
            src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            raw_wkt = src_srs.ExportToWkt()

            try:
                src_srs.AutoIdentifyEPSG()
                auth_code = (
                    src_srs.GetAuthorityCode("PROJCS") or
                    src_srs.GetAuthorityCode("GEOGCS") or
                    src_srs.GetAuthorityCode(None)
                )
                if auth_code and auth_code.isdigit():
                    epsg_code = int(auth_code)
            except Exception:
                pass

            if not epsg_code:
                raw_code = (
                    src_srs.GetAuthorityCode("PROJCS") or
                    src_srs.GetAuthorityCode("GEOGCS") or
                    src_srs.GetAuthorityCode(None)
                )
                if raw_code and raw_code.isdigit():
                    epsg_code = int(raw_code)

        provider = None
        for i, part in enumerate(parts):
            if part in ('DigitalCoast', 'Digital_Coast_Manual_Downloads') and (i + 1) < len(parts):
                provider = parts[i + 1]
                break

        if not provider:
            provider = parts[-3] if len(parts) >= 3 else parts[0]

        return {
            'bin_key': provider,
            'vsi_path': vsi_path,
            'relative_s3_key': relative_s3_key,
            'nodata': nodata,
            'epsg': epsg_code,
            'wkt': raw_wkt
        }
    except Exception as e:
        print(f" - Error obtaining metadata for {relative_s3_key}: {e}")
        return None
    finally:
        ds = None


class RasterVRTEngine(Engine):
    """Class for handling VRT creation keeping native GeoTIFF CRS locally or via S3."""

    def __init__(self, param_lookup) -> None:
        super().__init__()
        self.param_lookup = param_lookup
        self.glob_lookup = {
            'elevation': '*[0-9].tiff',
            'uncertainty': '*_unc.tiff',
            'survey_end_date': '*survey_end_date.tiff',
            'slope': '*_slope.tiff',
            'shore': '*_shore.tif',
            'catzoc_decay_all': '*ISS_all*.tiff',
            'catzoc_decay_latest': '*ISS_latest*.tiff',
            'NCMP': '*.tif'
        }
        self.all_crs = query_crs_info(auth_name="EPSG", pj_types=[PJType.PROJECTED_CRS])

    def build_output_vrts(
        self,
        outputs: pathlib.Path,
        output_geotiffs: dict,
        data_type: str,
        file_type: str = "",
        s3_output_path: str = "",
    ) -> list[str]:
        """Create Master VRT files with companion overview pyramids locally or in S3."""

        _set_gdal_s3_options()
        s3_client = boto3.client('s3')
        bucket_name = get_config_item('SHARED', 'OUTPUT_BUCKET')
        created_vrts = []

        for bin_key, info in output_geotiffs.items():
            tifs = [str(t) for t in info['tiles']]
            if not tifs:
                continue

            if file_type == 'shore' and data_type != 'BlueTopo':
                vrt_filename = outputs / f'mosaic_{bin_key}_DTS.vrt'
            else:
                vrt_filename = outputs / f'mosaic_{file_type}_{bin_key}.vrt'

            nodata = info.get('nodata_val', -9999.0)
            if nodata is None:
                nodata = -9999.0

            if data_type == 'BlueTopo':
                vrt_options = gdal.BuildVRTOptions(
                    resampleAlg='near',
                    resolution='highest',
                    allowProjectionDifference=False,
                    srcNodata=nodata,
                    VRTNodata=nodata
                )
            else:
                vrt_options = gdal.BuildVRTOptions(
                    resampleAlg='near',
                    allowProjectionDifference=True,
                    srcNodata=nodata,
                    VRTNodata=nodata
                )

            # Added retries for race condition with DigitalCoast
            vrt_ds = None
            for _ in range(3):
                vrt_ds = gdal.BuildVRT(str(vrt_filename), tifs, options=vrt_options)
                if vrt_ds is not None:
                    break
                time.sleep(2)
            if vrt_ds is not None:
                try:
                    # Distance-to-shore rasters are masked to water-only and can be sparse;
                    # compute exact stats directly
                    approx_ok = (file_type != 'shore')
                    vrt_ds.GetRasterBand(1).ComputeStatistics(approx_ok)
                except RuntimeError:
                    try:
                        vrt_ds.GetRasterBand(1).ComputeStatistics(False)
                    except RuntimeError as e:
                        print(f" - Warning: Skipping statistics for {vrt_filename.name} ({e})")
                vrt_ds.FlushCache()
                vrt_ds = None

            if self.param_lookup['env'] == 'aws' and vrt_filename.exists():
                s3_key = f'{s3_output_path}/{vrt_filename.name}'
                print(f' - Uploading Master VRT: s3://{bucket_name}/{s3_key}')
                s3_client.upload_file(str(vrt_filename), bucket_name, s3_key)
                created_vrts.append(f's3://{bucket_name}/{s3_key}')
            elif vrt_filename.exists():
                created_vrts.append(str(vrt_filename))

            print(f'- Finished Master VRT: {vrt_filename.name}')

        return created_vrts

    def get_local_bluetopo_geotiffs(self, geotiffs: list[pathlib.Path]) -> dict:
        """Groups BlueTopo tiles strictly by their native EPSG UTM CRS code."""

        utm_bins = defaultdict(list)

        for geotiff_path in geotiffs:
            ds = gdal.Open(str(geotiff_path))
            if ds is None:
                continue

            epsg_code = None
            try:
                src_srs = ds.GetSpatialRef()
                if src_srs:
                    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                    try:
                        src_srs.AutoIdentifyEPSG()
                        auth_code = (
                            src_srs.GetAuthorityCode("PROJCS") or
                            src_srs.GetAuthorityCode("GEOGCS") or
                            src_srs.GetAuthorityCode(None)
                        )
                        if auth_code and auth_code.isdigit():
                            epsg_code = int(auth_code)
                    except Exception:
                        pass

                    if not epsg_code:
                        raw_code = (
                            src_srs.GetAuthorityCode("PROJCS") or
                            src_srs.GetAuthorityCode("GEOGCS") or
                            src_srs.GetAuthorityCode(None)
                        )
                        if raw_code and raw_code.isdigit():
                            epsg_code = int(raw_code)

                crs_key = f"EPSG_{epsg_code}" if epsg_code else "UNKNOWN_CRS"
                utm_bins[crs_key].append(str(geotiff_path))

            except Exception as e:
                print(f" - Error obtaining SRS for {geotiff_path}: {e}")
            finally:
                ds = None

        output_dict = {}
        for crs_key, tile_paths in utm_bins.items():
            print(f" -> BlueTopo Local Bin [{crs_key}]: {len(tile_paths)} tiles")
            output_dict[crs_key] = {
                'tiles': tile_paths,
                'nodata_val': -9999.0
            }

        return output_dict

    def get_local_digitalcoast_geotiffs(self, geotiffs: list[pathlib.Path]) -> dict:
        """Reads metadata from local EPSG:32617 files to build DigitalCoast provider bins."""

        provider_bins = defaultdict(list)
        provider_nodata = defaultdict(lambda: None)

        for geotiff_path in geotiffs:
            ds = gdal.Open(str(geotiff_path))
            if ds is None:
                continue

            try:
                band = ds.GetRasterBand(1)
                nodata = band.GetNoDataValue()

                src_srs = ds.GetSpatialRef()
                epsg_code = None
                if src_srs:
                    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                    try:
                        src_srs.AutoIdentifyEPSG()
                        auth_code = (
                            src_srs.GetAuthorityCode("PROJCS") or
                            src_srs.GetAuthorityCode("GEOGCS") or
                            src_srs.GetAuthorityCode(None)
                        )
                        if auth_code and auth_code.isdigit():
                            epsg_code = int(auth_code)
                    except Exception:
                        pass

                    if not epsg_code:
                        raw_code = (
                            src_srs.GetAuthorityCode("PROJCS") or
                            src_srs.GetAuthorityCode("GEOGCS") or
                            src_srs.GetAuthorityCode(None)
                        )
                        if raw_code and raw_code.isdigit():
                            epsg_code = int(raw_code)

                if epsg_code != 32617:
                    detected_crs = f"EPSG:{epsg_code}" if epsg_code else "UNKNOWN_CRS"
                    self.write_message(f"Warning: {geotiff_path} has CRS {detected_crs} (expected EPSG:32617)")

                parts = geotiff_path.parts
                try:
                    if 'Digital_Coast_Manual_Downloads' in parts:
                        dc_index = parts.index('Digital_Coast_Manual_Downloads')
                    elif 'DigitalCoast' in parts:
                        dc_index = parts.index('DigitalCoast')
                    else:
                        raise ValueError
                    provider = parts[dc_index + 1]
                except (ValueError, IndexError):
                    provider = parts[-4] if len(parts) >= 4 else "UnknownProvider"

                provider_bins[provider].append(str(geotiff_path))

                if provider_nodata[provider] is None and nodata is not None:
                    provider_nodata[provider] = nodata

            except Exception as e:
                print(f" - Error obtaining metadata for {geotiff_path}: {e}")
            finally:
                ds = None

        output_geotiffs = {}
        for provider, tile_paths in provider_bins.items():
            if not tile_paths:
                continue

            output_geotiffs[provider] = {
                'tiles': tile_paths,
                'nodata_val': provider_nodata[provider],
                'primary_crs': self.target_crs
            }

        return output_geotiffs

    def get_s3_bluetopo_geotiffs(self, geotiffs: list) -> dict:
        """Bins BlueTopo tiles strictly by native EPSG UTM CRS using Dask parallel reads."""

        _set_gdal_s3_options()

        print(f" - Distributing {len(geotiffs)} BlueTopo files across Dask workers...")
        results = [r for r in self.client.gather(self.client.map(_read_geotiff_metadata, geotiffs)) if r is not None]

        utm_bins = defaultdict(list)
        for res in results:
            epsg_code = res['epsg']
            crs_key = f"EPSG_{epsg_code}" if epsg_code else "UNKNOWN_CRS"
            utm_bins[crs_key].append(res['vsi_path'])

        output_dict = {}
        for crs_key, tile_paths in utm_bins.items():
            print(f" -> BlueTopo Bin [{crs_key}]: {len(tile_paths)} tiles")
            output_dict[crs_key] = {
                'tiles': tile_paths,
                'nodata_val': -9999.0
            }

        return output_dict

    def get_s3_digitalcoast_geotiffs(self, geotiffs: list) -> dict:
        """Bins EPSG:32617 DigitalCoast tiles by provider and reads nodata metadata."""

        _set_gdal_s3_options()

        clean_geotiffs = [gt for gt in geotiffs if '/original/' not in gt]
        results = [r for r in self.client.gather(self.client.map(_read_geotiff_metadata, clean_geotiffs)) if r is not None]

        provider_bins = defaultdict(list)
        provider_nodata = defaultdict(lambda: None)

        for res in results:
            if res['epsg'] != 32617:
                detected_crs = f"EPSG:{res['epsg']}" if res['epsg'] else "UNKNOWN_CRS"
                self.write_message(f"Warning: {res['relative_s3_key']} has CRS {detected_crs} (expected EPSG:32617)")

            provider = res['bin_key']
            provider_bins[provider].append(res['vsi_path'])

            if provider_nodata[provider] is None and res['nodata'] is not None:
                provider_nodata[provider] = res['nodata']

        output_geotiffs = {}
        for provider, tile_paths in provider_bins.items():
            if not tile_paths:
                continue

            print(f" -> [{provider}] Collected {len(tile_paths)} tiles (EPSG:32617)")
            output_geotiffs[provider] = {
                'tiles': tile_paths,
                'nodata_val': provider_nodata[provider],
                'primary_crs': self.target_crs
            }

        return output_geotiffs

    def run_vrt_s3(
        self,
        ecoregion: str,
        data_type: str,
        file_type: str,
        output_prefix: str = "",
        manual_downloads: bool = False,
    ) -> list[str]:
        """Build VRT files from GeoTIFFs stored in S3."""

        created_vrts = []
        _set_gdal_s3_options()
        self.setup_dask(self.param_lookup['env'])
        local_tmp_path = pathlib.Path.home() / "local_tmp_dir"
        local_tmp_path.mkdir(parents=True, exist_ok=True)
        gdal.SetConfigOption('CPL_TMPDIR', str(local_tmp_path))

        s3_files = s3fs.S3FileSystem()
        bucket = get_config_item('SHARED', 'OUTPUT_BUCKET')
        subfolder = get_config_item(data_type.upper(), 'SUBFOLDER')

        prefix_segment = f"{output_prefix}/" if output_prefix else ""
        base_s3 = f"s3://{bucket}/{prefix_segment}{ecoregion}/{subfolder}/{data_type}"
        s3_output_path = f"{prefix_segment}{ecoregion}/{subfolder}/{data_type}"

        if data_type == 'BlueTopo':
            raw_geotiffs = s3_files.glob(f"{base_s3}/**/{self.glob_lookup[file_type]}")

            # Case-insensitive exclusion filter for non-elevation rasters
            if file_type == 'elevation':
                geotiffs = [
                    gt for gt in raw_geotiffs
                    if not any(pattern in gt.lower() for pattern in [
                        '_unc',
                        '_slope',
                        '_iss',
                        '_survey_end_date',
                        'decay'])
                ]
            else:
                geotiffs = raw_geotiffs

            if geotiffs:
                output_geotiffs = self.get_s3_bluetopo_geotiffs(geotiffs)
                with tempfile.TemporaryDirectory(dir=local_tmp_path) as td:
                    created_vrts.extend(
                        self.build_output_vrts(
                            pathlib.Path(td),
                            output_geotiffs,
                            data_type,
                            file_type=file_type,
                            s3_output_path=s3_output_path,
                        )
                    )
        else:
            providers_to_process = [(folder, data_type, s3_output_path) for folder in s3_files.glob(f"{base_s3}/*")]
            if manual_downloads:
                manual_data_type = 'Digital_Coast_Manual_Downloads'
                manual_base_s3 = f"s3://{bucket}/{prefix_segment}{ecoregion}/{subfolder}/{manual_data_type}"
                manual_s3_output_path = f"{prefix_segment}{ecoregion}/{subfolder}/{manual_data_type}"

                manual_folders = s3_files.glob(f"{manual_base_s3}/*")
                providers_to_process.extend([(folder, manual_data_type, manual_s3_output_path) for folder in manual_folders])

            for provider_path, current_datatype, current_out_path in providers_to_process:
                print(f'running: {provider_path}')
                if file_type == 'shore':
                    raw_geotiffs = s3_files.glob(f"{provider_path}/**/distance_to_shore/*.tif*")
                    geotiffs = [
                        gt for gt in raw_geotiffs
                        if '/original/' not in gt and gt.lower().endswith(('.tif', '.tiff'))
                    ]
                else:
                    raw_geotiffs = s3_files.glob(f"{provider_path}/**/{self.glob_lookup[file_type]}")
                    geotiffs = [
                        gt for gt in raw_geotiffs
                        if '/original/' not in gt and '/distance_to_shore/' not in gt
                    ]

                if not geotiffs:
                    continue

                output_geotiffs = self.get_s3_digitalcoast_geotiffs(geotiffs)

                with tempfile.TemporaryDirectory(dir=local_tmp_path) as td:
                    created_vrts.extend(
                        self.build_output_vrts(
                            pathlib.Path(td),
                            output_geotiffs,
                            current_datatype,
                            file_type=file_type,
                            s3_output_path=current_out_path,
                        )
                    )

        shutil.rmtree(local_tmp_path, ignore_errors=True)
        self.close_dask()
        return created_vrts

    def run_vrt_local(
        self,
        output_folder: str,
        ecoregion: str,
        data_type: str,
        file_type: str,
        output_prefix: str = "",
    ) -> list[str]:
        """Build VRT files from GeoTIFFs stored locally."""

        created_vrts = []
        subfolder = get_config_item(data_type.upper(), 'SUBFOLDER')

        if output_prefix:
            outputs = pathlib.Path(output_folder) / output_prefix / ecoregion / subfolder / data_type
        else:
            outputs = pathlib.Path(output_folder) / ecoregion / subfolder / data_type

        outputs.mkdir(parents=True, exist_ok=True)

        if data_type == 'BlueTopo':
            raw_geotiffs = list(outputs.rglob(self.glob_lookup[file_type]))

            if file_type == 'elevation':
                geotiffs = [
                    g for g in raw_geotiffs
                    if not any(x in g.name.lower() for x in ['_unc', '_slope', 'decay', 'iss'])
                ]
            else:
                geotiffs = raw_geotiffs

            if geotiffs:
                output_geotiffs = self.get_local_bluetopo_geotiffs(geotiffs)
                created_vrts.extend(
                    self.build_output_vrts(outputs, output_geotiffs, data_type, file_type=file_type)
                )
        else:
            provider_folders = [f for f in outputs.glob('*') if f.is_dir() and 'unused_providers' not in f.name]
            for provider_path in provider_folders:
                geotiffs = []
                # Noticed a race condition where DigitalCoast provider datasets had not finished downloading
                # Added retries and sleep
                for _ in range(3):
                    if file_type == 'shore':
                        raw_geotiffs = provider_path.rglob('distance_to_shore/*.tif*')
                        geotiffs = [
                            g for g in raw_geotiffs
                            if not g.name.startswith('mask_')
                            and 'original' not in g.parts
                            and g.suffix.lower() in ('.tif', '.tiff')
                        ]
                    else:
                        raw_geotiffs = provider_path.rglob(self.glob_lookup[file_type])
                        geotiffs = [
                            g for g in raw_geotiffs
                            if not g.name.startswith('mask_')
                            and not any(d in g.parts for d in ('distance_to_shore', 'original'))
                        ]
                    if geotiffs or file_type == 'shore':
                        break
                    time.sleep(2)

                if not geotiffs:
                    continue
                output_geotiffs = self.get_local_digitalcoast_geotiffs(geotiffs)
                created_vrts.extend(
                    self.build_output_vrts(outputs, output_geotiffs, data_type, file_type=file_type)
                )

        return created_vrts

    def run(
        self,
        output_folder: str,
        ecoregion: str,
        data_type: str,
        file_type: str = "",
        output_prefix: str = "",
        manual_downloads: bool = False,
    ) -> None:
        """Main method for running VRT Engine locally or in AWS."""

        if not file_type:
            raise ValueError(f"file_type is required when data_type is '{data_type}'")

        if self.param_lookup['env'] == 'aws':
            created_vrts = self.run_vrt_s3(
                ecoregion,
                data_type,
                file_type,
                output_prefix=output_prefix,
                manual_downloads=manual_downloads,
            )
        else:
            created_vrts = self.run_vrt_local(
                output_folder,
                ecoregion,
                data_type,
                file_type,
                output_prefix=output_prefix,
            )

        beginning_prefix = output_prefix if output_prefix else ''
        manifest_subfolder = get_config_item(data_type.upper(), 'SUBFOLDER')
        base_root = pathlib.Path() if self.param_lookup['env'] == 'aws' else pathlib.Path(output_folder)

        manifest_path = (
            base_root
            / beginning_prefix
            / ecoregion
            / manifest_subfolder
            / data_type
        )

        self.write_run_manifest(
            manifest_path,
            {
                'data_type': data_type,
                'file_type': file_type,
                'vrts_created': len(created_vrts),
                'vrt_files': created_vrts,
            },
            file_type=file_type
        )