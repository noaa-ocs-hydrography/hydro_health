import pytest
import pathlib
import sys
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

HYDRO_HEALTH_MODULE = pathlib.Path(__file__).parents[3] / 'src'
sys.path.append(str(HYDRO_HEALTH_MODULE))

from hydro_health.helpers.tools import Param
from hydro_health.engines.RasterMaskEngine import RasterMaskEngine


OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'
TILING_PATH = 'hydro_health.engines.RasterMaskEngine'


@pytest.fixture
def s3_victim():
    param_lookup = {
        'output_directory': Param(str(OUTPUTS)),
        'eco_regions': Param(['ER1']),
        'env': 'aws'
    }
    engine = RasterMaskEngine(param_lookup, pilot_mode=False)
    engine.write_message = MagicMock()
    return engine


@pytest.fixture
def local_victim():
    param_lookup = {
        'output_directory': Param(str(OUTPUTS)),
        'eco_regions': Param(['ER1']),
        'env': 'local'
    }
    engine = RasterMaskEngine(param_lookup, pilot_mode=False)
    engine.write_message = MagicMock()
    return engine


def test_init_mode_detection():
    """Tests that use_s3 resolves properly from explicit flag or param_lookup['env']."""
    assert RasterMaskEngine({'env': 'aws'}, pilot_mode=False).use_s3 is True
    assert RasterMaskEngine({'env': 'prod'}, pilot_mode=False).use_s3 is True
    assert RasterMaskEngine({'env': 'local'}, pilot_mode=False).use_s3 is False
    assert RasterMaskEngine({'env': 'local'}, pilot_mode=False, use_s3=True).use_s3 is True


def test_create_s3_prediction_mask(s3_victim):
    ecoregion = "ER1"
    output_prefix = "run_01"
    wkt = "POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))"

    mock_ds = MagicMock()
    mock_layer = MagicMock()
    mock_s3 = MagicMock()

    with patch(f'{TILING_PATH}.gdal') as mock_gdal, \
         patch(f'{TILING_PATH}.ogr') as mock_ogr, \
         patch(f'{TILING_PATH}.osr') as mock_osr, \
         patch(f'{TILING_PATH}.boto3') as mock_boto, \
         patch(f'{TILING_PATH}.get_config_item') as mock_cfg:

        mock_cfg.return_value = "test-folder"
        mock_ogr.GetDriverByName.return_value.CreateDataSource.return_value.CreateLayer.return_value = mock_layer
        mock_layer.GetExtent.return_value = (0, 8, 0, 8)
        mock_gdal.GetDriverByName.return_value.Create.return_value = mock_ds
        mock_boto.client.return_value = mock_s3

        s3_victim.create_s3_prediction_mask(ecoregion, output_prefix, wkt)

        mock_gdal.RasterizeLayer.assert_called_once()
        mock_s3.upload_file.assert_called_once()


@patch(f'{TILING_PATH}._set_gdal_s3_options')
def test_create_s3_training_mask(mock_gdal_opts, s3_victim):
    """Tests the multiprocessing orchestration and tile-based merging."""

    ecoregion = "ER1"
    vrt_paths = ["s3://path/v1.vrt"]
    output_prefix = "run_01"

    dummy_data = np.ones((10, 10), dtype=np.uint8)

    mock_base_ds = MagicMock()
    mock_base_ds.GetGeoTransform.return_value = (0, 8, 0, 80, 0, -8)
    mock_base_ds.GetProjection.return_value = "EPSG:32617"
    mock_base_ds.RasterXSize = 10
    mock_base_ds.RasterYSize = 10

    mock_train_ds = MagicMock()
    mock_train_ds.RasterXSize = 10
    mock_train_ds.RasterYSize = 10
    mock_train_band = MagicMock()
    mock_train_band.ReadAsArray.return_value = dummy_data.copy()
    mock_train_ds.GetRasterBand.return_value = mock_train_band

    mock_part_ds = MagicMock()
    mock_part_band = MagicMock()
    mock_part_band.ReadAsArray.return_value = dummy_data.copy()
    mock_part_ds.GetRasterBand.return_value = mock_part_band

    mock_final_ds = MagicMock()

    with patch(f'{TILING_PATH}.boto3.client') as mock_boto, \
         patch(f'{TILING_PATH}.gdal') as mock_gdal, \
         patch(f'{TILING_PATH}.ProcessPoolExecutor') as mock_exec, \
         patch(f'{TILING_PATH}.get_config_item') as mock_cfg, \
         patch(f'{TILING_PATH}.shutil.rmtree') as mock_rmtree:

        mock_cfg.return_value = "test-value"
        mock_gdal.Open.side_effect = [mock_base_ds, mock_train_ds, mock_part_ds, mock_final_ds]

        mock_executor_instance = mock_exec.return_value.__enter__.return_value
        mock_executor_instance.map.return_value = ["/tmp/part_1.tif"]

        result = s3_victim.create_s3_training_mask(ecoregion, vrt_paths, output_prefix, "out_stream")

        assert "completed" in result
        mock_train_band.WriteArray.assert_called()
        mock_gdal.Translate.assert_called()
        mock_boto.return_value.upload_file.assert_called()
        mock_rmtree.assert_called_once()


def test_find_provider_vrts(s3_victim):
    """Tests S3 path globbing and provider filtering logic."""

    with patch(f'{TILING_PATH}.s3fs.S3FileSystem') as mock_s3, \
         patch(f'{TILING_PATH}.get_config_item') as mock_cfg, \
         patch(f'{TILING_PATH}.get_approved_providers') as mock_providers:

        mock_cfg.side_effect = lambda section, key: "bucket" if key == "OUTPUT_BUCKET" else "dc"
        mock_providers.return_value = ["ProviderA"]
        mock_fs = mock_s3.return_value
        mock_fs.glob.return_value = [
            "s3://bucket/ER1/dc/DigitalCoast/mosaic_2020_dem_ProviderA.vrt",
            "s3://bucket/ER1/dc/DigitalCoast/mosaic_2020_dem_Unapproved.vrt"
        ]

        results = s3_victim.find_provider_vrts("ER1", manual_downloads=False, outputs="out_stream")

        assert len(results) == 1
        assert "ProviderA.vrt" in results[0]
        mock_fs.glob.assert_called_once()


def test_remerge_training_mask_error_handling(s3_victim):
    """Tests that remerge fails gracefully if base_pred is missing."""

    with patch('pathlib.Path.exists') as mock_exists:
        mock_exists.return_value = False

        result = s3_victim.remerge_training_mask("ER1", "out")

        assert "Error" in result
        assert "base_pred.tif not found" in result


@patch(f'{TILING_PATH}.RasterMaskEngine.create_mask_vector_files')
@patch(f'{TILING_PATH}.RasterMaskEngine.create_s3_prediction_mask')
@patch(f'{TILING_PATH}.RasterMaskEngine.create_s3_training_mask')
@patch(f'{TILING_PATH}.RasterMaskEngine.find_provider_vrts')
@patch(f'{TILING_PATH}.gpd.read_file')
def test_run_s3(mock_gpd, mock_find, mock_train, mock_pred, mock_vec, s3_victim):
    """Tests the main S3 loop logic over the GeoDataFrame."""

    mock_df = pd.DataFrame({
        'EcoRegion': ['ER1'],
        'geometry': [MagicMock(wkt="POLYGON(...)")]
    })
    mock_gpd.return_value.to_crs.return_value = mock_df
    mock_find.return_value = ["s3://some.vrt"]

    with patch(f'{TILING_PATH}.get_config_item') as mock_cfg, \
         patch(f'{TILING_PATH}.s3fs.S3FileSystem') as mock_s3:

        mock_cfg.return_value = "bucket"
        mock_s3.return_value.glob.return_value = ["s3://bucket/ER1"]

        s3_victim.run("out_stream", "run_01")

        mock_pred.assert_called_once()
        mock_train.assert_called_once()
        mock_find.assert_called_once_with('ER1', False, 'out_stream')
        mock_vec.assert_called_once()


@patch(f'{TILING_PATH}.RasterMaskEngine.create_mask_vector_files')
@patch(f'{TILING_PATH}._create_training_mask')
@patch(f'{TILING_PATH}._create_prediction_mask')
def test_run_local(mock_pred, mock_train, mock_vec, local_victim, tmp_path):
    """Tests the main Local Dask orchestration loop."""

    er_dir = tmp_path / "run_01" / "ER_1"
    er_dir.mkdir(parents=True)

    local_victim.setup_dask = MagicMock()
    local_victim.close_dask = MagicMock()
    local_victim.client = MagicMock()
    local_victim.client.gather.side_effect = [None, ["- ER_1: 100 training pixels marked."]]

    with patch(f'{TILING_PATH}.OUTPUTS', tmp_path):
        local_victim.run("out_stream", "run_01")

        local_victim.setup_dask.assert_called_once()
        assert local_victim.client.map.call_count == 2
        local_victim.close_dask.assert_called_once()
        mock_vec.assert_called_once_with("run_01", "ER_1", "out_stream", er_dir=er_dir)