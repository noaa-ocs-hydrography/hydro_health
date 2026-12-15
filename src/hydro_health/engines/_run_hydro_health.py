import os
import pathlib
import boto3
import time
import sys
import yaml

from datetime import datetime

import logging

# Add this near the top of run_hydro_health.py
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     force=True # Overrides any other hidden logging settings
# )


os.environ['PROJ_NETWORK'] = 'OFF'

HH_MODEL = pathlib.Path(__file__).parents[2]
sys.path.append(str(HH_MODEL))

from hydro_health.helpers import runners
from hydro_health.helpers.tools import Param, get_config_item, get_environment, get_ecoregion_tiles


INPUTS = pathlib.Path(__file__).parents[3] / "inputs"
OUTPUTS = pathlib.Path(__file__).parents[3] / "outputs"


def get_env_param_lookup(env: str) -> dict[str]:
    """Isolate logic for setting param_lookup"""

    if env == 'local':
        param_lookup = {
            'input_directory': Param(''),
            'output_directory': Param(str(OUTPUTS)),
            'eco_regions': Param(''),
            'drawn_polygon': Param(str(INPUTS / 'drawn_polygons.geojson')),
            'env': env
        }
    else:
        param_lookup = {
            'input_directory': Param(''),
            'output_directory': Param(str(OUTPUTS)),
            'eco_regions': Param(''),
            'env': env
        }
    return param_lookup


def run_hydro_health(config_name: str) -> None:
    start = time.time()
    env = get_environment()
    print('Environment:', env)
    param_lookup = get_env_param_lookup(env)

    output_directory = pathlib.Path(param_lookup['output_directory'].valueAsText)
    if os.path.exists(output_directory / 'log_prints.txt'):
        now = datetime.now()
        date_time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        os.rename(output_directory / 'log_prints.txt', output_directory / f'log_prints_{date_time_str}.txt')
    print('Output folder:', output_directory)

    config_path = INPUTS / "run_configs" / config_name
    with open(config_path, "r") as lookup:
        config = yaml.safe_load(lookup) 

        pilot_mode = config.get('pilot_mode', False)
        output_prefix = config.get('output_prefix', False)
        resolution = config.get('resolution', [8])

        # load ecoregions from config for remote run
        param_lookup['eco_regions'].value = config['ecoregions']
        print(f"Running Hydro Health for ecoregions: {param_lookup['eco_regions'].valueAsText}")
        tiles = get_ecoregion_tiles(param_lookup)
        for step in config["steps"]:
            if step["tool"] == "run_bluetopo_tile_engine" and step["run"]:
                runners.run_bluetopo_tile_engine(tiles, param_lookup, output_prefix, resolution=resolution)
            elif step["tool"] == "run_digital_coast_engine" and step["run"]:
                runners.run_digital_coast_engine(tiles, param_lookup, output_prefix)
            elif step["tool"] == "run_distance_to_shore_engine" and step["run"]:
                runners.run_distance_to_shore_engine(param_lookup, output_prefix)
            # TODO Removed laz download until HH 2.0
            # elif step["tool"] == "run_laz_conversion_engine" and step["run"]:
            #     runners.run_laz_conversion_engine(tiles, param_lookup['output_directory'].valueAsText)
            elif step["tool"] == "run_metadata_engine" and step["run"]:
                runners.run_metadata_engine(tiles, param_lookup, output_prefix)
            elif step["tool"] == "run_vrt_creation" and step["run"]:
                runners.run_raster_vrt_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_raster_mask_engine" and step["run"]:
                runners.run_raster_mask_engine(param_lookup, output_prefix, pilot_mode)
            elif step["tool"] == "grid_digital_coast_files" and step["run"]:
                runners.run_grid_digital_coast(param_lookup, output_prefix)
            elif step["tool"] == "run_tsm_layer_engine" and step["run"]:
                runners.run_tsm_layer_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_sediment_layer_engine" and step["run"]:
                runners.run_sediment_layer_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_hurricane_layer_engine" and step["run"]:
                runners.run_hurricane_layer_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_prediction_rasters_engine" and step["run"]:
                runners.run_prediction_rasters_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_lidar_gap_fill_engine" and step["run"]:
                runners.run_lidar_gap_fill_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_terrain_products_engine" and step["run"]:
                runners.run_terrain_products_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_training_rasters_engine" and step["run"]:
                runners.run_training_rasters_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_subgrid_tiling_engine" and step["run"]:
                runners.run_subgrid_tiling_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_data_prep_engine" and step["run"]:
                runners.run_data_prep_engine(param_lookup, output_prefix)    
            elif step["tool"] == "run_xgboost_modeling_engine" and step["run"]:
                runners.run_xgboost_modeling_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_ml_raster_export_engine" and step["run"]:
                runners.run_ml_raster_export_engine(param_lookup, output_prefix)        
            elif step["tool"] == "run_batch_tiling_engine" and step["run"]:
                runners.run_batch_tiling_engine(param_lookup, output_prefix)
            elif step["tool"] == "run_ukc_layer_engine" and step["run"]:
                runners.run_ukc_layer_engine(param_lookup, output_prefix)

    write_config_log(config_path, config, env)
    end = time.time()
    print(f"Total Runtime: {(end - start) / 60} minutes")
    for ecoregion in pathlib.Path(param_lookup['output_directory'].valueAsText).glob('ER_*'):
        bluetopo_path = pathlib.Path(ecoregion / get_config_item('BLUETOPO', 'SUBFOLDER') / 'BlueTopo')
        if bluetopo_path.is_dir():
            print(f'{ecoregion.stem} BlueTopo tiles:', len(next(os.walk(str(bluetopo_path)))[1]))
        else:
            print('No tiles downloaded')
    print("done")


def write_config_log(config_path: pathlib.Path, config: dict[list], env: str) -> None:
    """Store run config with run time"""

    current_day = datetime.now()
    timestamp = current_day.strftime("%m%d%Y")
    session_log = config_path.parents[0] / f'hydro_health_session_{timestamp}.yaml'
    with open(session_log, "w") as config_file:
        print(f'Storing run config with date: {timestamp}')
        yaml.safe_dump(config, config_file, sort_keys=False)

    if env == 'aws':
        bucket_name = get_config_item('SHARED', 'OUTPUT_BUCKET')
        output_prefix = f"logs/{session_log.name}"
        print(f"Storing run log in S3: s3://{bucket_name}/{output_prefix}")
        s3_client = boto3.client('s3')
        s3_client.upload_file(str(session_log), bucket_name, output_prefix)


if __name__ == "__main__":
    config_name = "hydro_health_config.yaml"
    run_hydro_health(config_name)
