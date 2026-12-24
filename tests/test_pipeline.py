"""Unit tests for segmentation, change masks, area and alert GeoJSON."""
import numpy as np
import pytest
import torch
from rasterio.transform import from_origin
from shapely.geometry import shape
from src.model import UNet
from src.change_detection import change_mask, alert_features
from src.geo import pixel_area_km2


@pytest.mark.parametrize('channels', [3, 4])
def test_unet_shape(channels):
    with torch.no_grad():
        result = UNet(channels, base=4)(torch.rand(2, channels, 33, 35))
    assert result.shape == (2, 1, 33, 35)


def test_change_mask():
    before = np.array([[1, 1, 0, 0]])
    after = np.array([[0, 1, 0, 1]])
    assert change_mask(before, after).tolist() == [[True, False, False, False]]
    with pytest.raises(ValueError):
        change_mask(before, after[:, :2])


def test_pixel_area():
    transform = from_origin(500000, 8700000, 10, 10)
    assert pixel_area_km2(transform, 'EPSG:32721', 10, 10) == pytest.approx(.0001)
    assert pixel_area_km2(from_origin(0, 0, 20, 30), 'EPSG:3857', 1, 1) == pytest.approx(.0006)
    with pytest.raises(ValueError):
        pixel_area_km2(transform, None, 1, 1)


def test_alert_geojson():
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:4, 1:4] = True
    mask[7, 7] = True
    features = alert_features(mask, from_origin(500000, 8700000, 10, 10), 'EPSG:32721', 4)
    assert len(features) == 1
    assert features[0]['type'] == 'Feature'
    assert shape(features[0]['geometry']).is_valid
    assert features[0]['properties']['area_km2'] == pytest.approx(.0009, rel=.02)
    assert abs(shape(features[0]['geometry']).centroid.x) <= 180
