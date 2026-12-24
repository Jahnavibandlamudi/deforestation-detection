"""Fetch two aligned Sentinel-2 L2A RGB+NIR scenes from Earth Search."""
import argparse
from datetime import date, timedelta
from pathlib import Path
import math
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform_bounds
from shapely.geometry import box, shape
from pystac_client import Client

ENDPOINT = 'https://earth-search.aws.element84.com/v1'
COLLECTION = 'sentinel-2-c1-l2a'
BANDS = ('red', 'green', 'blue', 'nir')


def fetch(bbox: list[float], dates: list[str], output: Path, cloud: float = 20,
          window: int = 10) -> None:
    """Find a low-cloud scene covering the bbox for each date and align to 10 m."""
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -80 <= south < north <= 84):
        raise ValueError('Use a non-antimeridian WGS84 bbox within UTM latitudes')
    if not 0 <= cloud <= 100 or window < 0 or len(dates) != 2:
        raise ValueError('Invalid cloud threshold, window or dates')
    lon, lat = (west+east)/2, (south+north)/2
    zone = min(60, int((lon+180)//6)+1)
    crs = f'EPSG:{32600+zone if lat >= 0 else 32700+zone}'
    l, b, r, t = transform_bounds('EPSG:4326', crs, *bbox, densify_pts=21)
    l, b, r, t = math.floor(l/10)*10, math.floor(b/10)*10, math.ceil(r/10)*10, math.ceil(t/10)*10
    width, height = int((r-l)/10), int((t-b)/10)
    if width * height > 4_000_000:
        raise ValueError('AOI exceeds 4 million pixels; choose a smaller bbox')
    grid = from_origin(l, t, 10, 10)
    output.mkdir(parents=True, exist_ok=True)
    client = Client.open(ENDPOINT)
    for label, requested in zip(('t1', 't2'), dates):
        day = date.fromisoformat(requested)
        interval = f'{day-timedelta(days=window)}/{day+timedelta(days=window)}'
        # Collection 1 COGs retain the source DN offsets consistently.
        search = client.search(collections=[COLLECTION], bbox=bbox, datetime=interval,
                               query={'eo:cloud_cover': {'lt': cloud}})
        candidates = [item for item in search.items()
                      if all(k in item.assets for k in BANDS)
                      and shape(item.geometry).covers(box(*bbox)) and item.datetime]
        if not candidates:
            raise RuntimeError(f'No single low-cloud tile covers {bbox} near {requested}. Try a smaller bbox or wider window.')
        item = min(candidates, key=lambda i: (abs((i.datetime.date()-day).days),
                                              i.properties.get('eo:cloud_cover', 100)))
        bands = []
        for key in BANDS:
            asset = item.assets[key]
            metadata = asset.extra_fields.get('raster:bands', [{}])[0]
            scale, offset = metadata.get('scale', .0001), metadata.get('offset', 0)
            dest = np.full((height, width), np.nan, dtype='float32')
            with rasterio.open(asset.href) as src:
                reproject(rasterio.band(src, 1), dest, dst_transform=grid, dst_crs=crs,
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
            bands.append(np.clip(dest * scale + offset, 0, 1))
        stack = np.stack(bands)
        valid = np.isfinite(stack).all(axis=0)
        if 'scl' in item.assets:
            scl = np.zeros((height, width), dtype='uint8')
            with rasterio.open(item.assets['scl'].href) as src:
                reproject(rasterio.band(src, 1), scl, dst_transform=grid, dst_crs=crs,
                          dst_nodata=0, resampling=Resampling.nearest)
            valid &= ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
        data = np.where(valid[None], np.nan_to_num(stack) * 10000, 65535).astype('uint16')
        with rasterio.open(output / f'{label}.tif', 'w', driver='GTiff', width=width, height=height,
                           count=4, dtype='uint16', crs=crs, transform=grid, nodata=65535,
                           compress='deflate') as dst:
            dst.write(data)
            dst.update_tags(REFLECTANCE_SCALE='10000', ACQUISITION_DATE=str(item.datetime.date()),
                            STAC_ITEM=item.id, SOURCE=ENDPOINT)
        print(f'{label}: {item.id} -> {output / (label + ".tif")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bbox', type=float, nargs=4, required=True, metavar=('WEST','SOUTH','EAST','NORTH'))
    parser.add_argument('--dates', nargs=2, required=True, metavar=('T1','T2'))
    parser.add_argument('--cloud', type=float, default=20)
    parser.add_argument('--window', type=int, default=10, help='Search days on either side of each date')
    parser.add_argument('--output', type=Path, default=Path('data/raw'))
    args = parser.parse_args()
    fetch(args.bbox, args.dates, args.output, args.cloud, args.window)
