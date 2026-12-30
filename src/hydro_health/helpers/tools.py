import yaml
import pathlib
import geopandas as gpd

from socket import gethostname
from osgeo import gdal, osr, ogr
from typing import Any


gdal.UseExceptions()


INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


class Param:
        def __init__(self, path):
            self.value = path

        @property
        def valueAsText(self):
            return self.value


def get_approved_providers(ecoregion: str) -> bool:
    """Get list of approved provider names"""

    ecoregion_lookup = {
        'ER_1': 'EcoRegion-1',
        'ER_2': 'EcoRegion-2',
        'ER_3': 'EcoRegion-3',
        'ER_4': 'EcoRegion-4',
        'ER_5': 'EcoRegion-5',
        'ER_6': 'EcoRegion-6',
    }
    # TODO need to call it lidar_data_config.yaml and use shorted ecoregion IDs
    config_path = INPUTS / "lookups" / 'ER_3_lidar_data_config.yaml'
    with open(config_path, "r") as lookup:
        config = yaml.safe_load(lookup)
        ecoregion_providers = config.get(ecoregion_lookup[ecoregion], False)
        if not ecoregion_providers:
            return []
        approved_providers = []
        for provider, data in ecoregion_providers.items():
            if data['use']:
                provider_id = '_'.join(provider.split('_')[3:])  # No year, ex: DEM_USDA_NRCS_USGS_59010
                approved_providers.append(provider_id)
    return approved_providers


def get_environment() -> str:
    """Determine current environment running code"""

    hostname = gethostname()
    if 'L' in hostname:
        return  'local'
    elif 'hydrohealth' in hostname or 'ip' in hostname: # issue with aws instance hostnames not being consistent
        return 'aws'
    else:
        return 'local'


def get_config_item(parent: str, child: str=False, env_string: str=False, pilot_mode: bool=False) -> str:
    """
    Load config and return speciific key
    :param str parent: Primary key in config
    :param str child: Secondary key in config
    :param str env_string: Optional explicit value of "local" or "remote"
    :param str pilot_mode: Optional pilot model focused run
    :returns str: Value from local or remote YAML config
    """

    # TODO add sample data and folders to input folder

    env = env_string if env_string else None
    if env is None:
        env = get_environment()

    config_name = f'{env}_{"pilot_path" if pilot_mode else "path"}_config.yaml'
    file_path = str(INPUTS / 'lookups' / config_name)

    with open(file_path, 'r') as lookup:
        config = yaml.safe_load(lookup)
        parent_item = config[parent]
        
        if child:
            return parent_item[child]
        else:
            return parent_item


def get_ecoregion_folders(param_lookup: dict[str, Any], output_prefix: str|bool) -> list[str]:
    """Obtain the intersected EcoRegion folders"""

    # get master_grid geopackage path
    master_grid_geopackage = INPUTS / get_config_item('SHARED', 'MASTER_GRIDS')
    ecoregion_layer = 'ENHANCED_ECOREGIONS'
    all_ecoregions = gpd.read_file(
        master_grid_geopackage,
        layer=get_config_item("SHARED", ecoregion_layer),
        columns=["EcoRegion"]
    )
    if param_lookup["env"] == "local":
        if output_prefix:
            output_folder = pathlib.Path(param_lookup['output_directory'].valueAsText) / output_prefix
        else:
            output_folder = pathlib.Path(param_lookup['output_directory'].valueAsText)
        eco_regions = param_lookup['eco_regions'].value
        run_size = param_lookup['run_size']
        small_polygon_gdf = get_geojson_polygons(eco_regions, run_size)
        selected_ecoregions = gpd.read_file(
            master_grid_geopackage,
            layer=get_config_item("SHARED", "ENHANCED_ECOREGIONS"),
            mask=small_polygon_gdf,
        )
        make_ecoregion_folders(selected_ecoregions, output_folder)
    else:
        eco_regions = param_lookup['eco_regions'].value
        eco_regions = [region.split('-')[0] for region in eco_regions]
        selected_ecoregions = all_ecoregions[all_ecoregions['EcoRegion'].isin(eco_regions)]  # select eco_region polygons
    return list(selected_ecoregions['EcoRegion'].unique())


def get_geojson_polygons(ecoregions: list[str], run_size: str = 'small', seed: int=None) -> gpd.GeoDataFrame:
    """
    Build a GeoDataFrame of square polygons for the requested EcoRegions.
    :param list[str] ecoregions: List of ecoregion string IDs
    :param str run_size: Value indicating run size, small, medium, large, or random
    :param int|None seed: Integer value to pick the same or specific tile. None is random.
    """

    # Format: (center_lon, center_lat)
    ecoregion_lookup = {
        "ER_1": (-97.15, 27.80),   # Texas Gulf Coast (near Corpus Christi / Mustang Island)
        "ER_2": (-91.45, 29.35),   # Northern Gulf Coast (Louisiana coast)
        "ER_3": (-87.05, 30.50),   # Florida panhandle (Pensacola Bay)
        "ER_4": (-80.75, 28.40),   # Atlantic Florida Coast (near Cape Canaveral / Cocoa Beach)
        "ER_5": (-79.75, 32.80),   # Southeast Atlantic Coast (near Charleston, SC)
        "ER_6": (-70.00, 41.65),   # Northeast / New England Coast (Cape Cod, MA)
    }

    run_size_lookup = {
        'small': 0.015,
        'medium': 0.05,
        'large': 0.15,
    }
    half_size = run_size_lookup.get(run_size, run_size_lookup['small'])
    side_length = half_size * 2

    if run_size == 'random':
        master_grid_geopackage = INPUTS / get_config_item('SHARED', 'MASTER_GRIDS')
        all_ecoregions = gpd.read_file(
            master_grid_geopackage,
            layer=get_config_item('SHARED', 'ENHANCED_ECOREGIONS'),
            columns=['EcoRegion']
        )

    features = []
    for ecoregion in ecoregions:
        if ecoregion not in ecoregion_lookup:
            raise ValueError(
                f"Unknown ecoregion '{ecoregion}'. Choose from: {list(ecoregion_lookup.keys())}"
            )

        if run_size == 'random':
            selected_ecoregion = all_ecoregions[all_ecoregions['EcoRegion'] == ecoregion]
            ecoregion_grid_tiles = gpd.read_file(
                master_grid_geopackage,
                layer=get_config_item("SHARED", "TILES"),
                columns=["tile"],
                mask=selected_ecoregion,
            )
            if ecoregion_grid_tiles.empty:
                raise ValueError(f"No tiles found intersecting EcoRegion '{ecoregion}'.")
            
            random_tile = ecoregion_grid_tiles.sample(n=1, random_state=seed).to_crs("EPSG:4326")
            geom = random_tile.geometry.iloc[0].buffer(-1e-5) # shrink to not select surrounding tiles
            tile_id = random_tile['tile'].iloc[0]
            
            geometry_dict = geom.__geo_interface__
            shape_length = round(geom.length, 6)
            shape_area = round(geom.area, 6)
            print(f"- Running on random tile ({tile_id})")
        else:
            lon, lat = ecoregion_lookup[ecoregion]
            minx, maxx = lon - half_size, lon + half_size
            miny, maxy = lat - half_size, lat + half_size
            coords = [[[minx, miny], [minx, maxy], [maxx, maxy], [maxx, miny], [minx, miny]]]
            
            geometry_dict = {
                "type": "Polygon",
                "coordinates": coords,
            }
            shape_length = round(4 * side_length, 6)
            shape_area = round(side_length ** 2, 6)
            print(f"- Running on run_size - {run_size} location: {lon, lat}")
        er_id = int(ecoregion.split("_")[1])
        features.append({
            "type": "Feature",
            "id": er_id,
            "geometry": geometry_dict,
            "properties": {
                "OBJECTID": er_id,
                "Name": ecoregion,
                "Text": tile_id if run_size == 'random' else None,
                "IntegerValue": None,
                "DoubleValue": None,
                "DateTime": None,
                "Shape_Length": shape_length,
                "Shape_Area": shape_area,
            },
        })

    combined_geojson = {
        "type": "FeatureCollection",
        "features": features,
    }

    return gpd.GeoDataFrame.from_features(combined_geojson, crs="EPSG:4326")


def get_ecoregion_tiles(param_lookup: dict[str]) -> gpd.GeoDataFrame:
    """Obtain a subset of tiles based on selected eco regions"""

    output_folder = pathlib.Path(param_lookup['output_directory'].valueAsText)
    # get master_grid geopackage path
    master_grid_geopackage = INPUTS / get_config_item('SHARED', 'MASTER_GRIDS')

    ecoregion_layer = 'ENHANCED_ECOREGIONS'
    all_ecoregions = gpd.read_file(master_grid_geopackage, layer=get_config_item('SHARED', ecoregion_layer), columns=['EcoRegion'])
    if param_lookup['env'] == 'local':  # or param_lookup['env'] == 'aws':
        # local runs use small predefined geojson polygons
        eco_regions = param_lookup['eco_regions'].value
        run_size = param_lookup['run_size']
        small_polygon_gdf = get_geojson_polygons(eco_regions, run_size)
        selected_ecoregions = gpd.read_file(
            master_grid_geopackage,
            layer=get_config_item('SHARED', ecoregion_layer),
            mask=small_polygon_gdf
        )
        selected_sub_grids = gpd.read_file(
            master_grid_geopackage,
            layer=get_config_item('SHARED', 'TILES'),
            columns=['tile'],
            mask=small_polygon_gdf
        )
    else:
        # get eco region from shapefile that matches drop down choices
        eco_regions = param_lookup['eco_regions'].valueAsText   #.replace("'", "").split(';')
        selected_ecoregions = all_ecoregions[all_ecoregions['EcoRegion'].isin(eco_regions)]  
        selected_sub_grids = gpd.read_file(
            master_grid_geopackage,
            layer=get_config_item("SHARED", "TILES"),
            columns=["tile"],
            mask=selected_ecoregions,
        )

    mask_tiles = gpd.read_file(
        master_grid_geopackage,
        layer=get_config_item("SHARED", "TILES"),
        columns=["tile"],
        mask=selected_sub_grids,
    )
    # Clip to remove extra polygons not handled by mask property
    tiles = gpd.clip(mask_tiles, selected_sub_grids, keep_geom_type=True)
    # Store EcoRegion ID with tiles
    tiles = tiles.sjoin(selected_ecoregions, how="left")[['tile', 'EcoRegion', 'geometry']]
    # selected_ecoregions.to_file(output_folder / 'selected_ecoregions.shp')
    # tiles.to_file(output_folder / 'selected_tiles.shp')

    return tiles


def make_ecoregion_folders(selected_ecoregions: gpd.GeoDataFrame, output_folder: pathlib.Path):
    """Create the main EcoRegion folders"""

    for _, row in selected_ecoregions.iterrows():
        ecoregion_folder = output_folder / row['EcoRegion']
        ecoregion_folder.mkdir(parents=True, exist_ok=True)


def project_raster_wgs84(raster_path: pathlib.Path, raster_ds: gdal.Dataset, wgs84_srs: osr.SpatialReference) -> pathlib.Path:
    """Project a raster/geotiff to WGS84 spatial reference for tiling"""

    raster_wgs84 = raster_path.parents[0] / f'{raster_path.stem}_wgs84.tif'
    gdal.Warp(
        raster_wgs84,
        raster_ds,
        dstSRS=wgs84_srs
    )
    return raster_wgs84
