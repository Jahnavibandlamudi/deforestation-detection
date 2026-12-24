"""Raster IO and geographic area helpers shared by training and inference."""
from pathlib import Path
import numpy as np
import rasterio
from pyproj import Geod, Transformer
from shapely.geometry import shape
from shapely.ops import transform as transform_geometry, orient

GEOD = Geod(ellps='WGS84')


def read_image(path: str | Path) -> tuple[np.ndarray, dict, np.ndarray]:
    """Read RGB or RGB+NIR reflectance normalized to [0,1] and a valid mask."""
    with rasterio.open(path) as src:
        if not src.crs:
            raise ValueError(f'{path}: missing CRS')
        if src.count not in (3, 4):
            raise ValueError(f'{path}: expected 3 or 4 bands in RGB[+NIR] order')
        raw = src.read().astype('float32')
        valid = (src.read_masks() > 0).all(axis=0) & np.isfinite(raw).all(axis=0)
        scale = float(src.tags().get('REFLECTANCE_SCALE', 10000 if src.dtypes[0] != 'uint8' else 255))
        if scale <= 0:
            raise ValueError('REFLECTANCE_SCALE must be positive')
        data = np.clip(np.nan_to_num(raw / scale), 0, 1)
        return data, src.profile.copy(), valid


def pixel_area_km2(transform, crs, width: int, height: int) -> float:
    """Return representative pixel area using projected units or geodesic area."""
    from pyproj import CRS
    if not crs:
        raise ValueError('CRS is required')
    reference = CRS.from_user_input(crs)
    if reference.is_projected:
        factor = reference.axis_info[0].unit_conversion_factor
        return abs(transform.a * transform.e - transform.b * transform.d) * factor**2 / 1e6
    converter = Transformer.from_crs(reference, 'EPSG:4326', always_xy=True)
    x, y = width // 2, height // 2
    corners = [transform * p for p in [(x,y), (x+1,y), (x+1,y+1), (x,y+1)]]
    lon, lat = converter.transform(*zip(*corners))
    return abs(GEOD.polygon_area_perimeter(lon, lat)[0]) / 1e6


def geographic_geometry(geometry: dict, crs) -> dict:
    """Transform a raster geometry to WGS84 GeoJSON coordinates."""
    from shapely.geometry import mapping
    fn = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    return mapping(transform_geometry(fn, shape(geometry)))


def geometry_area_km2(geometry: dict) -> float:
    """Measure a WGS84 polygon geodesically, including interior rings."""
    geom = shape(geometry)
    if geom.geom_type == 'MultiPolygon':
        return sum(geometry_area_km2(p.__geo_interface__) for p in geom.geoms)
    return abs(GEOD.geometry_area_perimeter(orient(geom, sign=1))[0]) / 1e6
