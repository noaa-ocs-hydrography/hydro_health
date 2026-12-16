import pathlib
import sys
import geopandas as gpd
import pytest
from osgeo import gdal
from shapely.geometry import Polygon
from unittest.mock import MagicMock, patch

HYDRO_HEALTH_MODULE = pathlib.Path(__file__).parents[3] / "src"
sys.path.append(str(HYDRO_HEALTH_MODULE))

from hydro_health.engines.GridDigitalCoastEngine import (
    GridDigitalCoastEngine,
    _build_output_filename,
    _get_warp_params,
    _grid_single_vrt_local,
    _grid_single_vrt_s3,
    _is_dts_vrt,
    _is_raster_empty,
    _strip_dts_suffix,
)

ENGINE_PATH = "hydro_health.engines.GridDigitalCoastEngine"


@pytest.fixture
def victim():
    """Provides the Engine instance with mocked parameters and Dask client."""

    mock_param = MagicMock()
    mock_param.valueAsText = "/tmp/output"

    param_lookup = {
        "output_directory": mock_param,
        "env": "aws",
    }

    with patch(f"{ENGINE_PATH}.Client", create=True):
        engine = GridDigitalCoastEngine(param_lookup)
        engine.write_message = MagicMock()
        engine.client = MagicMock()
        return engine


def _configure_mock_gdal(mock_gdal, min_max=(1.0, 50.0), nodata=-9999, data_type=gdal.GDT_Float32):
    """Helper to configure valid raster dimensions and band stats on mocked GDAL datasets."""

    mock_gdal.GDT_Float32 = gdal.GDT_Float32
    mock_gdal.GDT_Float64 = gdal.GDT_Float64
    mock_gdal.GA_ReadOnly = gdal.GA_ReadOnly
    mock_gdal.GA_Update = gdal.GA_Update

    mock_ds = MagicMock()
    mock_ds.GetProjection.return_value = "EPSG:4326"
    mock_ds.RasterXSize = 100
    mock_ds.RasterYSize = 100
    mock_ds.RasterCount = 1

    mock_band = MagicMock()
    mock_band.GetNoDataValue.return_value = nodata
    mock_band.DataType = data_type
    mock_band.ComputeRasterMinMax.return_value = min_max

    mock_ds.GetRasterBand.return_value = mock_band
    mock_gdal.Open.return_value = mock_ds
    return mock_ds


def test_dts_stem_helpers():
    """Tests _is_dts_vrt, _strip_dts_suffix, and _build_output_filename."""

    assert _is_dts_vrt("mosaic_NCMP_2016_DEM_NOAA_48372_DTS") is True
    assert _is_dts_vrt("mosaic_NCMP_2016_DEM_NOAA_48372_dts") is True
    assert _is_dts_vrt("mosaic_NCMP_2016_DEM_NOAA_48372") is False

    assert _strip_dts_suffix("mosaic_NCMP_2016_DEM_NOAA_48372_DTS") == "mosaic_NCMP_2016_DEM_NOAA_48372"
    assert _strip_dts_suffix("mosaic_NCMP_2016_DEM_NOAA_48372") == "mosaic_NCMP_2016_DEM_NOAA_48372"

    assert (
        _build_output_filename("mosaic_NCMP_2016_DEM_NOAA_48372", "tile_123")
        == "mosaic_NCMP_2016_DEM_NOAA_48372_tile_123.tiff"
    )
    assert (
        _build_output_filename("mosaic_NCMP_2016_DEM_NOAA_48372_DTS", "tile_123")
        == "mosaic_NCMP_2016_DEM_NOAA_48372_tile_123_DTS.tiff"
    )


@pytest.mark.parametrize(
    "data_type, src_nodata, expected_nodata, expected_predictor",
    [
        (gdal.GDT_Float32, -32767.0, -32767.0, "PREDICTOR=3"),
        (gdal.GDT_Float64, None, -9999, "PREDICTOR=3"),
        (gdal.GDT_Int16, 0, 0, "PREDICTOR=2"),
    ],
)
def test_get_warp_params(data_type, src_nodata, expected_nodata, expected_predictor):
    """Tests NoData fallback and float vs. integer DEFLATE predictor selection."""

    mock_ds = MagicMock()
    mock_band = MagicMock()
    mock_band.GetNoDataValue.return_value = src_nodata
    mock_band.DataType = data_type
    mock_ds.GetRasterBand.return_value = mock_band

    nodata_val, options = _get_warp_params(mock_ds)

    assert nodata_val == expected_nodata
    assert expected_predictor in options
    assert "COMPRESS=DEFLATE" in options
    assert "TILED=YES" in options


def test_is_raster_empty_edge_cases():
    """Tests _is_raster_empty for None, 1x1 placeholders, pure NoData, exceptions, and valid data."""

    assert _is_raster_empty(None) is True

    tiny_ds = MagicMock(RasterXSize=1, RasterYSize=100, RasterCount=1)
    assert _is_raster_empty(tiny_ds) is True

    nodata_ds = MagicMock(RasterXSize=50, RasterYSize=50, RasterCount=1)
    nodata_ds.GetRasterBand.return_value.ComputeRasterMinMax.return_value = (-9999, -9999)
    assert _is_raster_empty(nodata_ds, nodata_val=-9999) is True

    err_ds = MagicMock(RasterXSize=50, RasterYSize=50, RasterCount=1)
    err_ds.GetRasterBand.return_value.ComputeRasterMinMax.side_effect = RuntimeError("GDAL error")
    assert _is_raster_empty(err_ds) is True

    valid_ds = MagicMock(RasterXSize=50, RasterYSize=50, RasterCount=1)
    valid_ds.GetRasterBand.return_value.ComputeRasterMinMax.return_value = (-12.5, 4.2)
    assert _is_raster_empty(valid_ds, nodata_val=-9999) is False


@pytest.mark.parametrize(
    "vrt_s3_path, expected_s3_out",
    [
        (
            "s3://bucket/ER_1/dc/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt",
            "s3://bucket/ER_1/tiled_output/tile_123/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_tile_123.tiff",
        ),
        (
            "s3://bucket/ER_1/dc/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt",
            "s3://bucket/ER_1/tiled_output/tile_123/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_tile_123_DTS.tiff",
        ),
    ],
)
def test_grid_single_vrt_s3_success(victim, vrt_s3_path, expected_s3_out):
    """Tests S3 gridding for both standard and _DTS VRTs, verifying shapefile lookup and output naming."""

    expected_shp_glob = f"{pathlib.Path(vrt_s3_path).parents[0]}/2016_DEM_NOAA_NGS_48372/**/*.shp"

    mock_geom = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    blue_topo_gdf = gpd.GeoDataFrame(
        {"tile": ["tile_123"], "geometry": [mock_geom]},
        crs="EPSG:4326",
    )

    params = [
        vrt_s3_path,
        "s3://bucket/ER_1",
        ["tile_123"],
        blue_topo_gdf,
        victim.param_lookup,
    ]

    with patch(f"{ENGINE_PATH}.s3fs.S3FileSystem") as mock_s3_cls, \
         patch(f"{ENGINE_PATH}.gdal") as mock_gdal, \
         patch(f"{ENGINE_PATH}.gpd.read_file") as mock_read_file, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="tiled_output"), \
         patch(f"{ENGINE_PATH}.GridDigitalCoastEngine") as mock_engine_cls, \
         patch(f"{ENGINE_PATH}.os.remove"):

        mock_engine_inst = mock_engine_cls.return_value
        mock_fs = mock_s3_cls.return_value
        mock_fs.glob.return_value = ["s3://bucket/ER_1/dc/DigitalCoast/2016_DEM_NOAA_NGS_48372/tileindex.shp"]
        mock_fs.exists.side_effect = lambda path: not str(path).endswith(".tiff")

        _configure_mock_gdal(mock_gdal, min_max=(1.0, 50.0), nodata=-9999)

        mock_dissolve_gdf = MagicMock()
        mock_dissolve_gdf.crs = blue_topo_gdf.crs
        mock_dissolve_gdf.geometry.union_all.return_value = mock_geom
        mock_read_file.return_value = mock_dissolve_gdf

        result = _grid_single_vrt_s3(params)

        assert "Processed S3" in result
        mock_fs.glob.assert_called_once_with(expected_shp_glob)
        mock_gdal.Warp.assert_called_once()
        mock_fs.put.assert_called_once()
        assert mock_fs.put.call_args[0][1] == expected_s3_out
        mock_engine_inst.write_message.assert_called()


def test_grid_single_vrt_s3_skips_missing_shapefile(victim):
    """Tests that _grid_single_vrt_s3 returns a skip message when no shapefile exists."""

    params = [
        "s3://bucket/ER_1/dc/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt",
        "s3://bucket/ER_1",
        ["tile_123"],
        gpd.GeoDataFrame(columns=["tile", "geometry"], crs="EPSG:4326"),
        victim.param_lookup,
    ]

    with patch(f"{ENGINE_PATH}.s3fs.S3FileSystem") as mock_s3_cls, \
         patch(f"{ENGINE_PATH}.gdal") as mock_gdal, \
         patch(f"{ENGINE_PATH}.GridDigitalCoastEngine"):

        mock_s3_cls.return_value.glob.return_value = []
        _configure_mock_gdal(mock_gdal)

        result = _grid_single_vrt_s3(params)

        assert "Skipped: No shapefile" in result
        mock_gdal.Warp.assert_not_called()


def test_grid_single_vrt_s3_skips_empty_warp(victim):
    """Tests that warped tiles containing only NoData are removed locally and not uploaded to S3."""

    mock_geom = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    blue_topo_gdf = gpd.GeoDataFrame(
        {"tile": ["tile_123"], "geometry": [mock_geom]},
        crs="EPSG:4326",
    )

    params = [
        "s3://bucket/ER_1/dc/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt",
        "s3://bucket/ER_1",
        ["tile_123"],
        blue_topo_gdf,
        victim.param_lookup,
    ]

    with patch(f"{ENGINE_PATH}.s3fs.S3FileSystem") as mock_s3_cls, \
         patch(f"{ENGINE_PATH}.gdal") as mock_gdal, \
         patch(f"{ENGINE_PATH}.gpd.read_file") as mock_read_file, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="tiled_output"), \
         patch(f"{ENGINE_PATH}.GridDigitalCoastEngine"), \
         patch(f"{ENGINE_PATH}.os.path.exists", return_value=True), \
         patch(f"{ENGINE_PATH}.os.remove") as mock_remove:

        mock_fs = mock_s3_cls.return_value
        mock_fs.glob.return_value = ["s3://bucket/ER_1/dc/DigitalCoast/2016_DEM_NOAA_NGS_48372/tileindex.shp"]
        mock_fs.exists.side_effect = lambda path: not str(path).endswith(".tiff")

        _configure_mock_gdal(mock_gdal, min_max=(-9999, -9999), nodata=-9999)

        mock_dissolve_gdf = MagicMock()
        mock_dissolve_gdf.crs = blue_topo_gdf.crs
        mock_dissolve_gdf.geometry.union_all.return_value = mock_geom
        mock_read_file.return_value = mock_dissolve_gdf

        result = _grid_single_vrt_s3(params)

        assert "Processed S3" in result
        mock_gdal.Warp.assert_called_once()
        mock_remove.assert_called_once()
        mock_fs.put.assert_not_called()


def test_grid_single_vrt_local_success_and_hidden_shp_fallback(victim, tmp_path):
    """Tests local gridding, hidden shapefile filtering, and _DTS output naming."""

    ecoregion = tmp_path / "ER_1"
    dc_dir = ecoregion / "dc" / "DigitalCoast"
    survey_dir = dc_dir / "2016_DEM_NOAA_NGS_48372"
    survey_dir.mkdir(parents=True)

    vrt_path = dc_dir / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt"
    vrt_path.touch()
    (survey_dir / "._hidden.shp").touch()
    valid_shp = survey_dir / "valid.shp"
    valid_shp.touch()

    mock_geom = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    blue_topo_gdf = gpd.GeoDataFrame(
        {"tile": ["tile_123"], "geometry": [mock_geom]},
        crs="EPSG:4326",
    )

    params = [
        str(vrt_path),
        ecoregion,
        ["tile_123"],
        blue_topo_gdf,
        victim.param_lookup,
    ]

    with patch(f"{ENGINE_PATH}.gdal") as mock_gdal, \
         patch(f"{ENGINE_PATH}.gpd.read_file") as mock_read_file, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="tiled_output"), \
         patch(f"{ENGINE_PATH}.GridDigitalCoastEngine"):

        _configure_mock_gdal(mock_gdal, min_max=(2.0, 40.0), nodata=-9999)

        mock_dissolve_gdf = MagicMock()
        mock_dissolve_gdf.crs = blue_topo_gdf.crs
        mock_dissolve_gdf.geometry.union_all.return_value = mock_geom
        mock_read_file.return_value = mock_dissolve_gdf

        result = _grid_single_vrt_local(params)

        assert "Processed Local" in result
        mock_read_file.assert_called_once_with(valid_shp)
        expected_out = str(
            ecoregion / "tiled_output" / "tile_123" / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372_tile_123_DTS.tiff"
        )
        assert mock_gdal.Warp.call_args[0][0] == expected_out


def test_grid_single_vrt_local_removes_empty_warp(victim, tmp_path):
    """Tests that local empty NoData warps are unlinked from disk."""

    ecoregion = tmp_path / "ER_1"
    dc_dir = ecoregion / "dc" / "DigitalCoast"
    survey_dir = dc_dir / "2016_DEM_NOAA_NGS_48372"
    survey_dir.mkdir(parents=True)

    vrt_path = dc_dir / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt"
    vrt_path.touch()
    (survey_dir / "tileindex.shp").touch()

    expected_out = (
        ecoregion / "tiled_output" / "tile_123" / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372_tile_123.tiff"
    )

    mock_geom = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    blue_topo_gdf = gpd.GeoDataFrame(
        {"tile": ["tile_123"], "geometry": [mock_geom]},
        crs="EPSG:4326",
    )

    params = [str(vrt_path), ecoregion, ["tile_123"], blue_topo_gdf, victim.param_lookup]

    def fake_warp(out_path, *args, **kwargs):
        pathlib.Path(out_path).touch()

    with patch(f"{ENGINE_PATH}.gdal") as mock_gdal, \
         patch(f"{ENGINE_PATH}.gpd.read_file") as mock_read_file, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="tiled_output"), \
         patch(f"{ENGINE_PATH}.GridDigitalCoastEngine"):

        _configure_mock_gdal(mock_gdal, min_max=(-9999, -9999), nodata=-9999)
        mock_gdal.Warp.side_effect = fake_warp

        mock_dissolve_gdf = MagicMock()
        mock_dissolve_gdf.crs = blue_topo_gdf.crs
        mock_dissolve_gdf.geometry.union_all.return_value = mock_geom
        mock_read_file.return_value = mock_dissolve_gdf

        result = _grid_single_vrt_local(params)

        assert "Processed Local" in result
        assert not expected_out.exists()


def test_process_s3_vrt_gridding_digital_coast(victim):
    """Tests that DigitalCoast filters out _DTS VRTs and unapproved providers."""

    with patch(f"{ENGINE_PATH}.s3fs.S3FileSystem") as mock_s3_cls, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="subfolder"), \
         patch(f"{ENGINE_PATH}.get_approved_providers", return_value=["DEM_NOAA_NGS_48372"]):

        mock_fs = mock_s3_cls.return_value
        mock_fs.glob.side_effect = [
            ["s3://bucket/ER_01"],
            [
                "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt",
                "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt",
                "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_UNAPPROVED_99999.vrt",
            ],
        ]
        mock_fs.ls.return_value = ["s3://bucket/ER_01/subfolder/BlueTopo/tile_A"]
        mock_fs.isdir.return_value = True

        victim.process_s3_vrt_gridding(MagicMock(), "/tmp/out", "DigitalCoast", "")

        victim.client.map.assert_called_once()
        mapped_params = victim.client.map.call_args[0][1]
        assert len(mapped_params) == 1
        assert mapped_params[0][0] == "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt"
        victim.client.gather.assert_called_once()


def test_process_s3_vrt_gridding_distance_to_shore(victim):
    """Tests that DistanceToShore scans both VRT folders and maps only approved _DTS VRTs."""

    with patch(f"{ENGINE_PATH}.s3fs.S3FileSystem") as mock_s3_cls, \
         patch(f"{ENGINE_PATH}.get_config_item", return_value="subfolder"), \
         patch(f"{ENGINE_PATH}.get_approved_providers", return_value=["DEM_NOAA_NGS_48372", "Lidar_USGS_48152"]):

        mock_fs = mock_s3_cls.return_value
        mock_fs.glob.side_effect = [
            ["s3://bucket/ER_01"],
            [
                "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt",
                "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt",
            ],
            [
                "s3://bucket/ER_01/subfolder/Digital_Coast_Manual_Downloads/mosaic_NCMP_1998_Lidar_USGS_48152_DTS.vrt",
                "s3://bucket/ER_01/subfolder/Digital_Coast_Manual_Downloads/mosaic_NCMP_2004_Lidar_UNAPPROVED_50100_DTS.vrt",
            ],
        ]
        mock_fs.ls.return_value = ["s3://bucket/ER_01/subfolder/BlueTopo/tile_A"]
        mock_fs.isdir.return_value = True

        victim.process_s3_vrt_gridding(MagicMock(), "/tmp/out", "DistanceToShore", "my_prefix")

        victim.client.map.assert_called_once()
        mapped_params = victim.client.map.call_args[0][1]
        mapped_vrts = [p[0] for p in mapped_params]
        assert mapped_vrts == [
            "s3://bucket/ER_01/subfolder/DigitalCoast/mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt",
            "s3://bucket/ER_01/subfolder/Digital_Coast_Manual_Downloads/mosaic_NCMP_1998_Lidar_USGS_48152_DTS.vrt",
        ]
        victim.client.gather.assert_called_once()


def test_process_local_vrt_gridding_distance_to_shore(victim, tmp_path):
    """Tests local DistanceToShore discovery across both DigitalCoast folders."""

    er_dir = tmp_path / "my_prefix" / "ER_01"
    (er_dir / "subfolder" / "BlueTopo" / "tile_A").mkdir(parents=True)
    dc_dir = er_dir / "subfolder" / "DigitalCoast"
    manual_dir = er_dir / "subfolder" / "Digital_Coast_Manual_Downloads"
    dc_dir.mkdir(parents=True)
    manual_dir.mkdir(parents=True)

    std_vrt = dc_dir / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372.vrt"
    dts_dc_vrt = dc_dir / "mosaic_NCMP_2016_DEM_NOAA_NGS_48372_DTS.vrt"
    dts_manual_vrt = manual_dir / "mosaic_NCMP_1998_Lidar_USGS_48152_DTS.vrt"
    unapproved_dts = manual_dir / "mosaic_NCMP_2004_Lidar_UNAPPROVED_50100_DTS.vrt"

    for f in (std_vrt, dts_dc_vrt, dts_manual_vrt, unapproved_dts):
        f.touch()

    with patch(f"{ENGINE_PATH}.get_config_item", return_value="subfolder"), \
         patch(f"{ENGINE_PATH}.get_approved_providers", return_value=["DEM_NOAA_NGS_48372", "Lidar_USGS_48152"]):

        victim.process_local_vrt_gridding(MagicMock(), str(tmp_path), "DistanceToShore", "my_prefix")

        victim.client.map.assert_called_once()
        mapped_params = victim.client.map.call_args[0][1]
        mapped_vrts = sorted(p[0] for p in mapped_params)
        assert mapped_vrts == sorted([str(dts_dc_vrt), str(dts_manual_vrt)])
        assert mapped_params[0][2] == ["tile_A"]
        victim.client.gather.assert_called_once()


@patch(f"{ENGINE_PATH}.gpd.read_file")
def test_run_local_branch(mock_gpd_read, victim):
    """Tests the run() method switches to local processing when env='local'."""

    victim.param_lookup["env"] = "local"
    victim.process_local_vrt_gridding = MagicMock()

    mock_df = MagicMock()
    mock_gpd_read.return_value = mock_df
    victim.client.scatter.return_value = [MagicMock(name="future_obj")]

    with patch(f"{ENGINE_PATH}.get_config_item", return_value="fake_val"), \
         patch(f"{ENGINE_PATH}.INPUTS", new=pathlib.Path("/fake/path")), \
         patch.object(victim, "setup_dask"), \
         patch.object(victim, "close_dask"):

        victim.run("test_prefix", data_type="DistanceToShore")

        victim.process_local_vrt_gridding.assert_called_once()
        assert victim.process_local_vrt_gridding.call_args[0][2] == "DistanceToShore"
        assert victim.process_local_vrt_gridding.call_args[0][3] == "test_prefix"
        victim.client.scatter.assert_called_once()


@patch(f"{ENGINE_PATH}.gpd.read_file")
def test_run_aws_branch(mock_gpd_read, victim):
    """Tests the run() method routes to S3 processing when env='aws'."""

    victim.param_lookup["env"] = "aws"
    victim.process_s3_vrt_gridding = MagicMock()

    mock_gpd_read.return_value = MagicMock()
    victim.client.scatter.return_value = [MagicMock(name="future_obj")]

    with patch(f"{ENGINE_PATH}.get_config_item", return_value="fake_val"), \
         patch(f"{ENGINE_PATH}.INPUTS", new=pathlib.Path("/fake/path")), \
         patch.object(victim, "setup_dask"), \
         patch.object(victim, "close_dask"):

        victim.run("test_prefix", data_type="DigitalCoast")

        victim.process_s3_vrt_gridding.assert_called_once()
        assert victim.process_s3_vrt_gridding.call_args[0][2] == "DigitalCoast"
        assert victim.process_s3_vrt_gridding.call_args[0][3] == "test_prefix"


def test_run_invalid_data_type_raises(victim):
    """Tests that run() raises ValueError when given an unsupported data_type."""

    with pytest.raises(ValueError, match="Invalid data_type"):
        victim.run("test_prefix", data_type="InvalidType")