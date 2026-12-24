# Forest Watch

**Satellite based forest change monitoring with an interactive map.**

Forest Watch compares two Sentinel-2 observations, estimates forest cover with a PyTorch U-Net, and maps areas that the model classifies as forest on the earlier date and non-forest on the later date. The dashboard combines a real-world satellite basemap with local scene previews, dated observations, an area-of-interest outline, and clickable alerts.

The project includes deterministic synthetic images for training and an openly sourced Sentinel-2 sample for the dashboard. Its quick start works without a satellite download or API key. The map basemap uses online tiles, so a network connection is needed to display Esri or OpenStreetMap tiles.

## Start the project

Open the project folder in VS Code. In its PowerShell terminal, set up the Python environment and launch Forest Watch:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --serve
```

The first run creates the demo training images, trains the U-Net for three epochs, analyzes the bundled Sentinel-2 sample, and starts the dashboard. The terminal prints a clickable localhost link. If port 8000 is occupied, the launcher tries nearby ports and prints the link it uses. Press **Ctrl+C** to stop it.

To run the pipeline and web server separately:

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m uvicorn server:app --reload
```

Open the address printed by Uvicorn. For the synthetic demo in the dashboard, use:

```powershell
.\.venv\Scripts\python.exe main.py --demo --serve
```

## Dashboard

- Switch between Esri satellite imagery and OpenStreetMap streets.
- Pan, zoom, inspect coordinates, and fit the map to the area of interest.
- Toggle the dated Sentinel-2 scene imagery over the map.
- Use the before/after thumbnails and slider to compare the two local scenes.
- Turn the clearing-alert layer on or off. Select an alert in the map or review queue to zoom to its location and view its area.
- Export the alert results as GeoJSON or CSV.

The satellite basemap is a worldwide mosaic with its own imagery dates. It does not depict the exact Sentinel-2 observation date. Turn on **Scene imagery** to view the dated Sentinel-2 rasters used for analysis.

## Where the data comes from

### Sentinel-2 imagery

The bundled sample under `data/sentinel_sample/` contains two 10-metre, four-band Sentinel-2 Level-2A Cloud Optimized GeoTIFFs for a forest-frontier area in Rondônia, Brazil:

| File | Earth Search item | Acquisition date |
| --- | --- | --- |
| `t1.tif` | `S2B_T20LNP_20240713T142714_L2A` | 2024-07-13 |
| `t2.tif` | `S2B_T20LNP_20241011T142710_L2A` | 2024-10-11 |

These images are distributed through the [Earth Search STAC catalog](https://earth-search.aws.element84.com/v1) and originate from the European Union’s Copernicus Sentinel-2 programme. The sample files are included so the real-scene dashboard works without a download step.

To fetch another pair, use `src/download_sentinel.py`. It searches Earth Search’s Sentinel-2 Collection 1 L2A catalog for scenes with low cloud cover, selects scenes near the requested dates, clips them to a small bounding box, and aligns the four bands to a shared 10-metre grid. No API key is needed. A suitable cloud-free scene must cover the complete bounding box on each date.

```powershell
.\.venv\Scripts\python.exe -m src.download_sentinel --bbox -62.84 -10.85 -62.825 -10.835 --dates 2024-07-15 2024-10-15 --cloud 30 --window 20 --output data/raw
```

The resulting files are `data/raw/t1.tif` and `data/raw/t2.tif`. To analyze them with the bundled demo-trained model:

```powershell
.\.venv\Scripts\python.exe main.py --t1 data/raw/t1.tif --t2 data/raw/t2.tif --skip-training --serve
```

By default, `main.py --serve` uses the included Sentinel-2 sample. Running `main.py` without `--serve` uses synthetic demo scenes. Supply `--demo` with `--serve` to use the synthetic scenes in the dashboard. Supply `--t1` and `--t2` to use your own aligned scenes.

### Synthetic training data

`src/generate_demo_data.py` creates deterministic four-band GeoTIFFs and matching binary forest masks under `data/demo/`. The images include textured forest, non-forest and a winding river, with simulated clearing in the second date. The rasters have a projected CRS, a 10-metre transform and a reflectance scale tag.

The U-Net trains on patches from the synthetic scenes. It has **not** been trained or evaluated on independently labeled Sentinel-2 imagery. Its real-scene predictions, forest percentages, and alerts are exploratory model estimates and should not be treated as verified deforestation. For meaningful accuracy claims, train and evaluate on representative, independently labeled images.

To regenerate the synthetic data and run training again:

```powershell
.\.venv\Scripts\python.exe main.py --refresh-demo --epochs 5
```

## About the CSV

There is **no CSV dataset** in this project and the model does not read one. When you choose **CSV** in the dashboard, Forest Watch creates a CSV from the detected alert features and downloads it to your browser. It has two columns:

```csv
id,area_km2
1,0.0651
2,0.0472
```

The values come from the current `artifacts/alerts.geojson` output. Alert identifiers and areas are produced by the change-detection pipeline. The CSV does not contain satellite pixels or independently verified deforestation labels. Use **GeoJSON** to download the alert geometry as well.

## How it works

```text
Synthetic GeoTIFFs and forest masks
              │
              ▼
       Train the PyTorch U-Net ──> artifacts/unet_forest.pt
                                        │
Sentinel-2 T1 / T2 ─────────────────────┤
              │                         ▼
              └────────────────> Segment both dates
                                        │
                          Forest at T1, non-forest at T2
                                        │
                           Filter small regions and vectorize
                                        │
                 GeoJSON + summary + before/after PNG previews
                                        │
                              FastAPI and Leaflet dashboard
```

Both rasters must have matching dimensions, CRS, affine transform, and band order. RGB and RGB+NIR inputs are supported. The inference step predicts each date independently, then marks pixels classified as forest in the earlier scene and non-forest in the later scene. Tiny components under roughly 12 pixels are filtered. Connected regions are converted to WGS84 GeoJSON polygons and measured geodesically in square kilometres.

### Area and cover measurements

Forest cover is calculated as the percentage of jointly valid pixels predicted to be forest in the later scene. Newly cleared area is the sum of the filtered alert polygon areas. On a projected 10-metre grid, one pixel is 100 m², or 0.0001 km². Polygon area is measured on the Earth’s surface after transformation to WGS84.

### Generated files

| Path | Purpose |
| --- | --- |
| `artifacts/unet_forest.pt` | Trained U-Net checkpoint |
| `artifacts/alerts.geojson` | Alert polygons in WGS84 |
| `artifacts/summary.json` | Cover, area, dates, and map bounds |
| `artifacts/before.png`, `after.png` | Map-ready scene previews |

The pipeline regenerates these files when it runs. They are excluded from Git by `.gitignore`. The small Sentinel-2 source sample is tracked in `data/sentinel_sample/`.

## Technology

**Machine learning and geospatial processing:** Python 3.10+, PyTorch, torchvision, NumPy, Rasterio, Shapely, GeoPandas, pyproj, Pillow, pandas, and pystac-client.

**Web application:** FastAPI, Uvicorn, vanilla HTML, CSS, and JavaScript, with Leaflet served locally from `web/vendor/`.

**Testing:** pytest.

The local Leaflet library and its license are in `web/vendor/`. Basemap tiles are requested from Esri World Imagery or OpenStreetMap when the dashboard is open.

## API

When the server is running, these endpoints serve the results:

| Endpoint | Returns |
| --- | --- |
| `GET /api/summary` | Summary metrics and AOI bounds |
| `GET /api/alerts` | Alert GeoJSON |
| `GET /api/overlays/before.png` | Earlier scene preview |
| `GET /api/overlays/after.png` | Later scene preview |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests cover U-Net output dimensions, change-mask logic, pixel-area calculations, and generated alert geometries.

## Project structure

```text
deforestation-detection/
├── data/
│   ├── demo/                 # Generated synthetic training scenes
│   ├── raw/                  # Optional downloaded Sentinel-2 scenes
│   └── sentinel_sample/      # Bundled real Sentinel-2 sample
├── artifacts/                # Model and generated detection output
├── src/
│   ├── change_detection.py   # Inference, vectorization, and exports
│   ├── download_sentinel.py  # Earth Search STAC downloader
│   ├── generate_demo_data.py # Synthetic image and label generation
│   ├── geo.py                # Raster and area helpers
│   ├── model.py              # PyTorch U-Net
│   └── train.py              # Training and validation loop
├── tests/test_pipeline.py
├── web/
│   ├── vendor/               # Local Leaflet distribution and license
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── main.py
├── server.py
└── requirements.txt
```

## Attribution

Sentinel-2 imagery is from the Copernicus programme and accessed through [Earth Search](https://element84.com/geospatial/introducing-earth-search-v1-new-datasets-now-available/). Satellite imagery basemap credits are displayed on the map and come from [Esri World Imagery and its listed contributors](https://www.arcgis.com/home/item.html?id=2a060171c43e44888911e0d89145fd0c). Street map data are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Leaflet is distributed under the BSD 2-Clause license, included alongside the local library.

## What I would do differently

I would train and evaluate on independently labeled scenes from multiple forests and seasons. I would add cloud-aware compositing and uncertainty estimates to reduce false alerts. I would use windowed raster processing and mosaics to support larger areas.

## Resume bullet template

Built a satellite forest-change pipeline using PyTorch U-Net, Sentinel-2, Rasterio, and Leaflet, reaching **[validated IoU]** on **[held-out labeled data]** and exporting geospatial change alerts.
