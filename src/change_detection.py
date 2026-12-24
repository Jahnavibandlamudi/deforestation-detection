"""Run tiled segmentation and export geographic change alerts and map imagery."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from rasterio.features import shapes
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import Polygon, mapping
from .geo import read_image, pixel_area_km2, geographic_geometry, geometry_area_km2
from .model import UNet
from .train import CHECKPOINT
import torch

ARTIFACTS = Path('artifacts')


def change_mask(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Return pixels classified as forest only on the first date."""
    if before.shape != after.shape:
        raise ValueError('Mask shapes must match')
    return before.astype(bool) & ~after.astype(bool)


def alert_features(mask: np.ndarray, transform, crs, min_pixels: int = 12) -> list[dict]:
    """Vectorize connected cleared regions and discard small components."""
    if min_pixels < 1:
        raise ValueError('min_pixels must be positive')
    minimum = pixel_area_km2(transform, crs, mask.shape[1], mask.shape[0]) * min_pixels
    features = []
    for geom, _ in shapes(mask.astype('uint8'), mask=mask.astype(bool), transform=transform):
        geographic = geographic_geometry(geom, crs)
        area = geometry_area_km2(geographic)
        # Allow minor projection/geodesic differences at the threshold.
        if area + minimum * .01 < minimum:
            continue
        features.append({'type': 'Feature', 'geometry': geographic,
                         'properties': {'id': len(features)+1, 'area_km2': round(area, 6)}})
    return features


def predict(model: UNet, image: np.ndarray, tile: int = 128) -> np.ndarray:
    """Infer on padded tiles to limit memory use."""
    height, width = image.shape[-2:]
    result = np.zeros((height, width), dtype=bool)
    with torch.inference_mode():
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                part = image[:, y:y+tile, x:x+tile]
                h, w = part.shape[-2:]
                padded = np.pad(part, ((0,0), (0,tile-h), (0,tile-w)), mode='edge')
                result[y:y+h, x:x+w] = model(torch.from_numpy(padded[None])).sigmoid()[0, 0, :h, :w].numpy() >= .5
    return result


def write_overlay(image: np.ndarray, valid: np.ndarray, profile: dict, path: Path) -> list:
    """Warp a true-color RGBA preview to WGS84 for Leaflet image overlays."""
    transform, width, height = calculate_default_transform(
        profile['crs'], 'EPSG:4326', profile['width'], profile['height'],
        *rasterio.transform.array_bounds(profile['height'], profile['width'], profile['transform']))
    rgba = np.concatenate(((np.sqrt(np.clip(image[:3] / .35, 0, 1)) * 255).astype('uint8'),
                           (valid[None] * 255).astype('uint8')), axis=0)
    output = np.zeros((4, height, width), dtype='uint8')
    for band in range(4):
        reproject(rgba[band], output[band], src_transform=profile['transform'],
                  src_crs=profile['crs'], dst_transform=transform, dst_crs='EPSG:4326',
                  resampling=Resampling.nearest if band == 3 else Resampling.bilinear)
    Image.fromarray(output.transpose(1, 2, 0)).save(path)
    west, south, east, north = rasterio.transform.array_bounds(height, width, transform)
    return [[south, west], [north, east]]


def detect(t1: Path, t2: Path, checkpoint: Path = CHECKPOINT, output: Path = ARTIFACTS) -> dict:
    """Validate aligned scenes, infer forest masks, and save dashboard artifacts."""
    first, profile, valid1 = read_image(t1)
    second, other, valid2 = read_image(t2)
    if (first.shape != second.shape or profile['crs'] != other['crs']
            or profile['transform'] != other['transform']):
        raise ValueError('T1 and T2 must have identical bands, dimensions, CRS and transform')
    valid = valid1 & valid2
    if not valid.any():
        raise ValueError('Scenes have no overlapping valid pixels')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['in_channels'] != first.shape[0]:
        raise ValueError('Checkpoint channel count does not match imagery')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = UNet(saved['in_channels'], saved['base'])
    model.load_state_dict(saved['state_dict'])
    model.eval()
    before, after = predict(model, first), predict(model, second)
    cleared = change_mask(before, after) & valid
    features = alert_features(cleared, profile['transform'], profile['crs'])
    output.mkdir(parents=True, exist_ok=True)
    bounds = write_overlay(first, valid1, profile, output / 'before.png')
    write_overlay(second, valid2, profile, output / 'after.png')
    corners = [profile['transform'] * p for p in [(0,0), (profile['width'],0),
               (profile['width'],profile['height']), (0,profile['height']), (0,0)]]
    aoi = geographic_geometry(mapping(Polygon(corners)), profile['crs'])
    with rasterio.open(t1) as src:
        date1 = src.tags().get('ACQUISITION_DATE') or 'Before'
        source = src.tags().get('SOURCE', '')
        scene1 = src.tags().get('STAC_ITEM', '')
    with rasterio.open(t2) as src:
        date2 = src.tags().get('ACQUISITION_DATE') or 'After'
    summary = {'forest_cover_before_pct': round(100 * (before & valid).sum() / valid.sum(), 2),
               'forest_cover_pct': round(100 * (after & valid).sum() / valid.sum(), 2),
               'cleared_km2': round(sum(f['properties']['area_km2'] for f in features), 4),
               'alert_count': len(features), 'aoi': aoi, 'bounds': bounds, 'dates': [date1, date2],
               'data_mode': 'sentinel' if scene1 else 'synthetic' if t1.parent.name == 'demo' else 'custom',
               'source': source, 'scene_id': scene1,
               'pixel_km2': pixel_area_km2(profile['transform'], profile['crs'], profile['width'], profile['height'])}
    (output / 'alerts.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': features}), encoding='utf-8')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--t1', type=Path, required=True)
    parser.add_argument('--t2', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(detect(args.t1, args.t2, args.checkpoint), indent=2))
