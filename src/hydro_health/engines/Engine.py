import pathlib
import sys
import json
import os
import time
import requests
import boto3
import geopandas as gpd
import dask
import math
import shutil
import logging
import string
import re
import psutil
import pstats
import cProfile
import functools

from datetime import datetime, date
from osgeo import osr, gdal
from dask.distributed import Client, LocalCluster

from hydro_health.helpers.tools import get_config_item

logger = logging.getLogger(__name__)


gdal.UseExceptions()
gdal.PushErrorHandler('CPLQuietErrorHandler')


INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


def cprofile_override_decorator(*, stat_sort_type: str = "cumulative", print_lines: int = 10):
    """Factory that builds a cProfile decorator with custom sort and line count."""

    def cprofile_decorator(engine_runner):
        """Main decorator to wrap a runner function"""

        @functools.wraps(engine_runner)
        def profiled_runner(*args, **kwargs):
            """Function to setup and teardown cProfile around an engine run method"""

            # Pop optional per-call overrides before passing remaining kwargs to .run()
            enabled = kwargs.pop("cprofile_enabled", True)
            sort_by = kwargs.pop("cprofile_sort_by", stat_sort_type)
            lines = kwargs.pop("cprofile_lines", print_lines)

            # Default filter to the active Engine subclass module and base Engine.py
            engine_self = args[0] if args else None
            default_filter = rf"({engine_self.__class__.__name__}|Engine)\.py" if engine_self else None
            file_filter = kwargs.pop("cprofile_filter", default_filter)

            if not enabled:
                return engine_runner(*args, **kwargs)

            profiler = cProfile.Profile()
            profiler.enable()
            try:
                return engine_runner(*args, **kwargs)
            finally:
                profiler.disable()
                stats = pstats.Stats(profiler).strip_dirs().sort_stats(sort_by)
                if file_filter:
                    stats.print_stats(file_filter, lines)
                else:
                    stats.print_stats(lines)

        return profiled_runner
    return cprofile_decorator


class Engine:
    """Base class for all Engines"""

    cprofile_enabled: bool = True  # Setting False will disable cProfile usage
    cprofile_sort_by: str = "cumulative"
    cprofile_lines: int = 10

    def __init__(self):
        self.approved_size = 200000000  # 2015 USACE polygon was 107,987,252 sq. meters
        self.cluster = None
        self.client = None
        self.overwrite = True
        self.target_crs = 'EPSG:32617'
        self.target_res = 8
        self.nodata_value = -9999
        self.year_ranges = [
            # (1998, 2001),
            (2004, 2006),
            (2006, 2010),
            (2010, 2015),
            (2016, 2017),
            (2017, 2018),
            (2018, 2019),
            (2019, 2020),
            (2019, 2022),
            (2022, 2024)
        ]

    # def __init__(self):
    #     # set up logging
    #     # TODO do we need daily logs?
    #     self.log_path = str(OUTPUTS / 'hh_log.txt')
    #     self.logger = logging.getLogger(__name__)
    #     logging.basicConfig(filename=self.log_path,
    #                 format='%(levelname)s:%(asctime)s %(message)s',
    #                 level=logging.INFO)
    #     self.logged = False

        self.start_time = time.time()

    def __init_subclass__(cls, **kwargs):
        """
        Built-in method to call a function for every subclass with a run method.
        Abstracts out calling of a decorator for every runner that inherits from Engine.
        'cls' notes that this is called for every subclass, not the Engine.

        """

        super().__init_subclass__(**kwargs)
        if cls.cprofile_enabled and "run" in cls.__dict__:
            cprofile_decorator = cprofile_override_decorator(
                stat_sort_type=cls.cprofile_sort_by,
                print_lines=cls.cprofile_lines,
            )
            cls.run = cprofile_decorator(cls.run)

    def approved_dataset(self, feature_json: dict[dict]) -> bool:
        """Only allow certain provider types"""

        provider_list_text = ['USACE', 'NCMP', 'NGS', 'USGS']  # CUDEM: NOAA NCEI, NGS not used by BlueTopo
        for text in provider_list_text:
            # 9/8/2026 DigitalCoast API changed from feature_json['attributes']['provider_results_name']
            provider_names = [provider['abbreviated_name'] for provider in feature_json['attributes']['providers']]
            if any(text in provider_name for provider_name in provider_names):
                return True
        return False

    def cleansed_url(self, url: str) -> str:
        """Remove found illegal characters from URLs"""

        illegal_chars = ['{', '}']
        for char in illegal_chars:
            url = url.replace(char, '')
        return url.strip()
    
    def cleanup_resources(self, output_folder: str):
        """Wipe temp disks and safely teardown parallel execution pools."""
        self.close_dask()

        if hasattr(self, 'local_tmp_dir') and self.local_tmp_dir.exists():
            try:
                shutil.rmtree(self.local_tmp_dir)
                self.write_message("Successfully wiped master local temp directory.", output_folder)
            except Exception as e:
                self.write_message(f"Failed to wipe master local temp directory: {e}", output_folder)

    def close_dask(self) -> None:
        """Shut down Dask objects safely without blocking indefinitely."""

        if self.client:
            try:
                # Force pending tasks to cancel rather than hanging cluster shutdown
                self.client.cancel(self.client.futures, force=True)
                self.client.close(timeout=30)
            except Exception as e:
                print(f"- Warning during client close: {e}", flush=True)
            finally:
                self.client = None

        if self.cluster:
            try:
                self.cluster.close(timeout=30)
            except Exception as e:
                print(f"- Warning during cluster close: {e}", flush=True)
            finally:
                self.cluster = None
    
    def get_available_datasets(self, geometry_coords: str, digital_coast_folder: str) -> None:
        """Query NOWCoast REST API for available datasets"""

        payload = {
            "aoi": f"SRID=4269;{geometry_coords}",
            "published": "true",
            "dataTypes": ["Lidar", "DEM"],
            "dialect": "arcgis",
        }
        response = requests.post(get_config_item('DIGITALCOAST', 'API'), data=payload)
        datasets_json = response.json()

        if response.status_code == 404:
            raise Exception(f"Digital Coast Error: {response.reason}")

        tile_index_links = []
        for feature in datasets_json['data']['datasets']:
            # print(feature['attributes']['DataType'], feature['attributes']['Year'], feature['attributes']['provider_results_name'])
            if not self.approved_dataset(feature):
                continue
            attrs = feature['attributes']
            metalink = [link['uri'] for link in attrs['links'] if link['linkTypeName'] == 'Metadata'][0]
            inport_number = metalink.rstrip('/').split('/')[-1]
            inport_suffix = inport_number if inport_number else 'No_InPort'
            # TODO providers list may have more than 1 provider
            provider_abbr = [provider['abbreviated_name'] for provider in attrs['providers']][0]
            cleaned_provider = self.remove_special_chars(provider_abbr)
            provider_folder = f"{attrs['year']}_{attrs['dataType'].upper()}_{cleaned_provider}_{inport_suffix}"
            output_folder_path = digital_coast_folder / provider_folder
            output_folder_path.mkdir(parents=True, exist_ok=True)

            # Write out JSON
            output_json = output_folder_path / 'feature.json'
            # 9/4/2026 DigitalCoast API updated from feature['attributes']['ExternalProviderLink']
            feature['attributes']['ExternalProviderLink'] = feature['attributes']['links']
            with open(output_json, 'w') as writer:
                writer.write(json.dumps(feature['attributes'], indent=4))

            for external_data in feature['attributes']['links']:
                if external_data['title'] == 'Bulk Download':
                    tile_index_links.append({'label': 'Bulk Download', 'data_type': feature['attributes']['dataType'], 'link': external_data['uri'], 'provider_path': output_folder_path})
        return tile_index_links

    def get_ecoregion_geometry_strings(self, tile_gdf: gpd.GeoDataFrame, ecoregion: str) -> str:
        """Build bbox string dictionary of tiles in web mercator projection"""

        geometry_coords = []
        ecoregion_groups = tile_gdf.groupby('EcoRegion')
        for er_id, ecoregion_group in ecoregion_groups:
            if er_id == ecoregion:
                ecoregion_group_web_mercator = ecoregion_group.to_crs(4269)  # POST request only allows this EPSG
                ecoregion_group_web_mercator['geom_type'] = 'Polygon'   # TODO seems like "geom_type" is missing.  Maybe geojson creation method issue.
                tile_geometries = ecoregion_group_web_mercator[['geom_type', 'geometry']]
                tile_boundary = tile_geometries.dissolve(by='geom_type')
                tile_wkt = tile_boundary.iloc[0].geometry
                geometry_coords.append(tile_wkt)

        return geometry_coords
    
    def log_system_metrics(self) -> str:
        """Helper to collect and format EC2 system metrics (RAM, Disk Space, Temp Size)."""
        try:
            total, used, free = shutil.disk_usage(self.local_tmp_dir)
            free_gb = free / (1024**3)
            total_gb = total / (1024**3)
            
            tmp_size_bytes = sum(f.stat().st_size for f in self.local_tmp_dir.rglob('*') if f.is_file()) if self.local_tmp_dir.exists() else 0
            tmp_mb = tmp_size_bytes / (1024**2)
            
            ram_info = "Unknown"
            try:
                vm = psutil.virtual_memory()
                ram_info = f"Free: {vm.available / (1024**3):.1f}GB / {vm.total / (1024**3):.1f}GB (Used: {vm.percent}%)"
            except ImportError:
                if os.path.exists('/proc/meminfo'):
                    with open('/proc/meminfo', 'r') as f:
                        meminfo = f.read()
                    mem_avail = re.search(r'MemAvailable:\s+(\d+)\s+kB', meminfo)
                    mem_total = re.search(r'MemTotal:\s+(\d+)\s+kB', meminfo)
                    if mem_avail and mem_total:
                        avail_gb = int(mem_avail.group(1)) / (1024**2)
                        tot_gb = int(mem_total.group(1)) / (1024**2)
                        ram_info = f"Free: {avail_gb:.1f}GB / {tot_gb:.1f}GB (Used: {100 - (avail_gb / tot_gb * 100):.1f}%)"
            
            return f"   [SysMetrics] RAM | {ram_info} || Disk Free | {free_gb:.1f}GB / {total_gb:.1f}GB || Tmp Dir Size | {tmp_mb:.1f}MB"
        except Exception as e:
            return f"   [SysMetrics] Error collecting system metrics: {e}"

    def make_esri_projection(self, file_name, epsg=4326):
        """Create an Esri .prj file for a shapefile"""

        output_projection = osr.SpatialReference()
        output_projection.ImportFromEPSG(epsg)
        output_projection.MorphToESRI()
        file = open(OUTPUTS / f'{file_name}.prj', 'w')
        file.write(output_projection.ExportToWkt())
        file.close()

    def print_async_results(self, results: list[str], output_folder: str) -> None:
        """Consolidate result printing"""

        for result in results:
            if result:
                self.write_message(f'Result: {result}', output_folder)

    def remove_special_chars(self, attr: str) -> str:
        """Remove any illegal special characters"""

        illegal_chars = string.punctuation
        illegal_chars = illegal_chars.replace('_', '')
        illegal_chars_translation = str.maketrans("", "", illegal_chars)
        attr = attr.replace(' ', '_')
        return attr.translate(illegal_chars_translation)

    def resample_and_reproject(self, tiff_path: pathlib.Path, target_res: int) -> None:
        """Warp the downloaded raster to target resolution and CRS, treating categorical bands appropriately."""

        output_folder = self.param_lookup['output_directory'].valueAsText
        msg = f"Resampling {tiff_path.name} to {target_res}m and explicitly locking into {target_res}..."
        self.write_message(msg, output_folder)

        # Open source dataset to dynamically determine available band count
        src_ds = gdal.Open(str(tiff_path))
        if src_ds is None:
            raise FileNotFoundError(f"Could not open downloaded source TIFF: {tiff_path}")
        band_count = src_ds.RasterCount
        src_ds = None

        warped_bands = []
        temp_files_to_clean = []

        # Resample each band independently to match continuous vs categorical types
        for band_idx in range(1, band_count + 1):
            # TODO delete the band_*.tiff files after resample
            raw_band_path = tiff_path.parent / f"band_{band_idx}_raw.tiff"
            warped_band_path = tiff_path.parent / f"band_{band_idx}_warped.tiff"

            # Extract single band from source
            gdal.Translate(str(raw_band_path), str(tiff_path), bandList=[band_idx])
            temp_files_to_clean.append(raw_band_path)

            # Choose correct resampling algorithm
            # Bands 1 (Bathy) and 2 (Uncertainty) get Bilinear interpolation
            # Bands 3+ (Contributor IDs/Metadata indices) must get Nearest Neighbor to avoid float corruption
            resample_alg = gdal.GRA_Bilinear if band_idx in (1, 2) else gdal.GRA_NearestNeighbour

            # Warp single band to output parameters
            gdal.Warp(
                str(warped_band_path),
                str(raw_band_path),
                xRes=target_res,
                yRes=target_res,
                targetAlignedPixels=True,
                resampleAlg=resample_alg,
                dstNodata=-9999,
                creationOptions=["COMPRESS=DEFLATE"]
            )
            warped_bands.append(str(warped_band_path))
            temp_files_to_clean.append(warped_band_path)

        # Re-merge the correctly resampled single bands back into a multi-band dataset
        temp_tiff = tiff_path.parent / f"warped_{tiff_path.name}"
        vrt_path = tiff_path.parent / f"warped_multiband.vrt"

        gdal.BuildVRT(str(vrt_path), warped_bands, separate=True)

        gdal.Translate(
            str(temp_tiff),
            str(vrt_path),
            creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=YES"]
        )

        # Clean up temporary intermediate files securely
        if vrt_path.exists():
            vrt_path.unlink()
        for tmp_file in temp_files_to_clean:
            if tmp_file.exists():
                tmp_file.unlink()

        if temp_tiff.exists():
            tiff_path.unlink()
            temp_tiff.rename(tiff_path)

    def setup_dask(self, env, processes=True, n_workers=4, threads_per_worker=2, memory_limit="8GB") -> None:
        """Create Dask objects outside of init"""

        if env == "local":
            # Reserve ~25% of RAM (min 6 GB) for Windows/ArcGIS/OS overhead
            total_ram_gb = psutil.virtual_memory().total / (1024**3)
            safe_budget_gb = max(4, int(total_ram_gb * 0.75))  # ~24 GB on a 32 GB laptop

            n_workers = min(n_workers, 2)
            per_worker_gb = max(2, safe_budget_gb // n_workers)
            memory_limit = f"{per_worker_gb}GB"

        print(
            f"- Dask parameters: env={env}, processes={processes}, "
            f"n_workers={n_workers}, threads_per_worker={threads_per_worker}, "
            f"memory_limit={memory_limit}"
        )

        if env == 'aws':
            # Dynamically find cert and key
            tls_dir = pathlib.Path("/etc/dask/tls")
            certs = list(tls_dir.glob("*.cer")) + list(tls_dir.glob("*.crt"))
            keys = list(tls_dir.glob("*.key"))
            dask.config.set({
                "distributed.worker.multiprocessing-method": "fork",
                # "distributed.scheduler.dashboard.tls.cert": str(certs[0]),
                # "distributed.scheduler.dashboard.tls.key": str(keys[0]),
            })
            self.set_proj_path()

        # Ensure spawned Windows worker processes inherit timeout settings
        os.environ["DASK_DISTRIBUTED__SCHEDULER__WORKER_TTL"] = "30m"
        os.environ["DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT"] = "60s"
        os.environ["DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP"] = "60s"

        # Dask settings for all ENVs
        dask.config.set({
            "distributed.scheduler.allowed-failures": 10,
            "distributed.scheduler.worker-ttl": "30m",
            "distributed.comm.timeouts.connect": "60s",
            "distributed.comm.timeouts.tcp": "60s",
        })
        
        self.cluster = LocalCluster(processes=processes, n_workers=n_workers, threads_per_worker=threads_per_worker, memory_limit=memory_limit) # new port for SSL
        self.client = Client(self.cluster)
        # print(self.client.dashboard_link)

    def set_proj_path(self):
        """Load proj.db path to resolve mismatch"""

        conda_prefix = sys.prefix
        proj_path = os.path.join(conda_prefix, 'share', 'proj')
        os.environ['PROJ_LIB'] = proj_path
        # For newer PROJ versions, also set PROJ_DATA
        os.environ['PROJ_DATA'] = proj_path

    def write_message(self, message: str, output_folder: str) -> None:
        """Write a message to the main logfile in the output folder"""

        with open(pathlib.Path(output_folder) / 'log_prints.txt', 'a') as writer:
            writer.write(message + '\n')

    @staticmethod
    def write_message_dask(message: str, output_folder: str) -> None:
        """Write a message to the main logfile in the output folder"""

        with open(pathlib.Path(output_folder) / 'log_prints.txt', 'a') as writer:
            writer.write(message + '\n')        

    def write_run_manifest(self, subfolder: pathlib.Path, extra_info: dict|bool=False, file_type: str=None):
        """Writes a single manifest for the entire Engine execution."""

        end_time = time.time()
        duration = round(end_time - self.start_time, 2) if self.start_time else 0
        
        manifest = {
            "engine": self.__class__.__name__,
            "run_date": datetime.now().isoformat(),
            "duration_seconds": duration,
            "status": "completed"
        }
        if extra_info:
            manifest.update(extra_info)

        manifest_name = f'{self.__class__.__name__}_{file_type}' if file_type else self.__class__.__name__
        manifest_path = subfolder / f"_manifest_{manifest_name}.json"
        print(f'- Writing run manifest: {manifest_path}')
        if self.param_lookup['env'] == 'aws':
            s3 = boto3.client('s3')
            s3.put_object(
                Bucket=get_config_item('SHARED', 'OUTPUT_BUCKET'),
                Key=str(manifest_path),
                Body=json.dumps(manifest, indent=4)
            )
        else:
            manifest_path = OUTPUTS / manifest_path
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(manifest_path, 'w') as manifest_writer:
                manifest_writer.write(json.dumps(manifest, indent=4))

    def parse_survey_date(self, date_str: str) -> date | None:
        """Robustly parse survey dates from metadata strings handling various formats and extracting years."""

        if not date_str or str(date_str).strip().upper() in ["N/A", "UNKNOWN", "NULL", "NONE", "NAN", ""]:
            return None
            
        date_str = str(date_str).strip()
        
        # Try common exact formats
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m", "%Y%m%d", "%Y"):
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue
                
        # Fallback: extract the first numeric sequence (integer or float) that looks like a year and round to nearest whole year
        match = re.search(r'\b((?:17|18|19|20)\d{2}(?:\.\d+)?)\b', date_str)
        if match:
            year = int(round(float(match.group(1))))
            return date(year, 1, 1)
            
        return None


# CATZOC score.py
def catzoc(metadata: dict) -> int:
    """
    Return an enumeration representing the catzoc assocaited with the provided
    metrics.

    The enumeration (catzoc : value) is as follows:
        A1 : 1
        A2 : 2
        B  : 3
        C  : 4
        D  : 5
        U  : 6

    The provided metadata is expected to contain the following metadata values:

    """
    s = supersession(metadata)
    if s > 80:
        return 1
    elif s > 60:
        return 2
    elif s > 40:
        return 3
    elif s > 20:
        return 4
    else:
        return 5


def supersession(metadata: dict) -> float:
    """
    Return the superssion score as defined in Wyllie 2017 at US Hydro for the
    catzoc score.
    """

    required_entries = ['feat_detect', 'complete_coverage', 'horiz_uncert_fixed', 'vert_uncert_fixed',
                        'horiz_uncert_vari', 'vert_uncert_vari']

    for required_entry in required_entries:
        if required_entry not in metadata:
            survey_name = metadata['from_filename']
            raise ValueError(
                f'Metadata for survey "{survey_name}" does not contain an entry for "{required_entry}" and is thus not available to score')

    feat_score = _get_feature_detection(metadata)
    cov_score = _get_coverage(metadata)
    horz_score = _get_horizontal_uncertainty(metadata)
    vert_score = _get_vertical_uncertainty(metadata)
    score = min(feat_score, cov_score, horz_score, vert_score)
    if metadata['interpolated']:
        score -= 0.01
    return score


def _get_feature_detection(metadata: dict) -> float:
    """
    Determine the feature detection capability from the ability to detect
    features, detect the least depth, and the size of the feature.
    """
    least_depth = metadata['feat_detect'] and metadata['feat_least_depth']
    # size_okay = 'feat_size' in metadata and float(metadata['feat_size']) <= 2
    if metadata['feat_detect'] and least_depth:  # and size_okay:
        return 110 if metadata['increased_scale'] else 100
    else:
        return 60


def _get_coverage(metadata: dict) -> float:
    """
    Determine the coverage score and return.
    """
    if metadata['complete_coverage']:
        return 110 if metadata['increased_scale'] else 100
    else:
        return 60


def _get_horizontal_uncertainty(metadata: dict) -> float:
    """
    Determine the horizontal uncertainty score and return.
    """
    h_fix = float(metadata['horiz_uncert_fixed'])
    h_var = float(metadata['horiz_uncert_vari'])
    if h_fix <= 5 and h_var <= 0.05:
        s = 110 if metadata['increased_scale'] else 100
    elif h_fix <= 20:
        s = 85 if metadata['increased_scale'] else 80
    elif h_fix <= 50:
        s = 65 if metadata['increased_scale'] else 60
    elif h_fix <= 500:
        s = 45 if metadata['increased_scale'] else 40
    else:
        s = 25 if metadata['increased_scale'] else 20
    return s


def _get_vertical_uncertainty(metadata: dict) -> float:
    """
    Determine the vertical uncertainty score and return.
    """
    v_fix = float(metadata['vert_uncert_fixed'])
    v_var = float(metadata['vert_uncert_vari'])
    if v_fix <= 0.5 and v_var <= 0.01:
        s = 110 if metadata['increased_scale'] else 100
    elif v_fix <= 1 and v_var <= 0.02:
        s = 85 if metadata['increased_scale'] else 80
    elif v_fix <= 2 and v_var <= 0.05:
        s = 55 if metadata['increased_scale'] else 40
    else:
        s = 25 if metadata['increased_scale'] else 20
    return s


def decay(metadata: dict, date: date, alpha: float = 0.022) -> float:
    """
    Return the decayed supersession_score.
    """
    sd = metadata['end_date' if 'end_date' in metadata else 'start_date']
    ss = float(metadata['supersession_score'])
    dt = date - sd
    days = dt.days + dt.seconds / (24 * 60 * 60)
    years = days / 365
    ds = ss * math.exp(-alpha * years)
    if ds < 1:
        raise ValueError(f"Decay Score less than 1: end_date {sd}; supersession_score {ss}; date_delta {dt}, days {days}; years {years}; constant_alpha {alpha}")
    else:
        return ds