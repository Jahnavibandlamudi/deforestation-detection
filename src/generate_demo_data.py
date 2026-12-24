"""Generate deterministic, georeferenced synthetic forest scenes and labels."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import rasterio
from rasterio.transform import from_origin

DEMO_DIR = Path('data/demo')


def write_raster(path: Path, data: np.ndarray, transform, crs: str, date: str = '') -> None:
    """Write a band-first GeoTIFF with a consistent reflectance scale."""
    if data.ndim == 2:
        data = data[None]
    with rasterio.open(path, 'w', driver='GTiff', height=data.shape[1],
                       width=data.shape[2], count=data.shape[0], dtype=data.dtype,
                       crs=crs, transform=transform, compress='deflate') as dst:
        dst.write(data)
        if data.shape[0] > 1:
            dst.update_tags(REFLECTANCE_SCALE='10000', ACQUISITION_DATE=date)


def generate_demo(directory: Path = DEMO_DIR, size: int = 256) -> None:
    """Create two RGB+NIR scenes and binary forest masks at 10 m resolution."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    def field(scale: int) -> np.ndarray:
        small = rng.integers(0, 256, (scale, scale), dtype=np.uint8)
        return np.asarray(Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC)).astype('float32') / 255

    terrain = .65 * field(9) + .25 * field(24) + .10 * field(65)
    forest = terrain > .38
    # A winding river remains non-forest on both dates.
    river = Image.new('L', (size, size))
    draw = ImageDraw.Draw(river)
    points = [(x, int(size * (.57 + .10 * np.sin(x / size * 7)))) for x in range(size)]
    draw.line(points, fill=255, width=max(3, size // 35))
    water = np.asarray(river) > 0
    forest &= ~water
    cleared = Image.new('L', (size, size))
    draw = ImageDraw.Draw(cleared)
    for cx, cy, rx, ry in [(.25,.29,.10,.07), (.66,.36,.12,.09), (.47,.78,.09,.07), (.82,.75,.06,.07)]:
        points = []
        for angle in np.linspace(0, 2*np.pi, 32, endpoint=False):
            r = rng.uniform(.82, 1.15)
            points.append((int(size*(cx+rx*r*np.cos(angle))), int(size*(cy+ry*r*np.sin(angle)))))
        draw.polygon(points, fill=255)
    after = forest & ~(np.asarray(cleared) > 0)
    texture = .55 * field(55) + .45 * rng.random((size, size))
    transform = from_origin(500000, 8700000, 10, 10)
    for date, mask in [('t1', forest), ('t2', after)]:
        # RGB reflectance and NIR, with texture and distinct cleared-soil spectra.
        forest_rgbn = np.array([.055, .12, .065, .49])[:, None, None]
        soil_rgbn = np.array([.24, .19, .14, .24])[:, None, None]
        water_rgbn = np.array([.035, .065, .075, .045])[:, None, None]
        spectral = np.where(mask[None], forest_rgbn, soil_rgbn)
        spectral = np.where(water[None], water_rgbn, spectral)
        spectral = np.clip(spectral * (.78 + .42 * texture)[None], 0, 1)
        write_raster(directory / f'{date}.tif', (spectral * 10000).astype('uint16'), transform, 'EPSG:32721',
                     '2025-01-15' if date == 't1' else '2025-10-15')
        write_raster(directory / f'{date}_mask.tif', mask.astype('uint8'), transform, 'EPSG:32721')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEMO_DIR)
    generate_demo(parser.parse_args().output)
