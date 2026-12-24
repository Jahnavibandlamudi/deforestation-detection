# Forest Watch

Deforestation detection from satellite images. This repository trains a compact PyTorch U-Net to segment forest cover, compares two aligned observations, and displays clearing alerts in a Leaflet dashboard.

## Quick start in VS Code

Use Python 3.10 or newer. Python 3.12 is a good default for geospatial wheels. Open this folder in VS Code and run these commands in the PowerShell terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --serve
```

The terminal prints a clickable **http://localhost:8000** link when the dashboard starts. If port 8000 is busy, the launcher tries the next available port and prints its link. Use `--port 8080` to choose a preferred port. The launcher trains on deterministic demo data and analyzes the bundled real Sentinel-2 sample when serving. Use `--demo` to display the synthetic scene instead.

The dashboard opens on Esri World Imagery. Switch to OpenStreetMap with **Streets**, pan and zoom, select an alert, or enable **Scene imagery** to inspect the actual observation dates. The comparison slider and thumbnails reveal the local scene imagery automatically. Basemap tiles require an internet connection and have their own acquisition dates. The bundled Sentinel-2 previews and alerts remain available locally.

To run the steps separately

```powershell
.\.venv\Scripts\python.exe main.py --epochs 5
.\.venv\Scripts\python.exe -m uvicorn server:app --reload
.\.venv\Scripts\python.exe -m pytest
```

Use `--refresh-demo` to regenerate the demo rasters. Without `--serve`, the default pipeline uses synthetic data. The server reads files from `artifacts/` on each request. Refresh the browser after rerunning detection.

## Architecture

```text
Synthetic GeoTIFFs + masks ──> U-Net training ──> checkpoint
           │                                       │
           └──── T1 / T2 ────> tiled inference <──────┘
                                    │
                          forest → nonforest
                                    │
                      filter + vectorize + measure
                                    │
                 GeoJSON / summary / PNG previews
                                    │
                        FastAPI → Leaflet dashboard

Earth Search → aligned Sentinel-2 GeoTIFFs ──> inference
```

The demo uses a 256 × 256 grid at 10 m in UTM zone 21S. The training and validation patches occupy separate columns of the synthetic scene. The slider blends the two observations. Click an alert on the map or in the review queue to inspect it. Export downloads GeoJSON or a CSV of alert IDs and areas.

## Use Sentinel-2 imagery

The optional fetcher searches [Earth Search](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) for low-cloud Sentinel-2 Collection 1 L2A scenes. Supply a small WGS84 bounding box in west, south, east, north order and two ISO dates. Dates are search targets, and the actual acquisition dates are recorded in the output.

```powershell
.\.venv\Scripts\python.exe -m src.download_sentinel --bbox -60.01 -3.01 -60.00 -3.00 --dates 2024-01-15 2024-10-15 --cloud 20 --window 15
.\.venv\Scripts\python.exe main.py --t1 data/raw/t1.tif --t2 data/raw/t2.tif --skip-training
.\.venv\Scripts\python.exe -m uvicorn server:app --reload
```

Run the demo once first to create the default checkpoint. Synthetic training is useful for demonstrating the pipeline and does not establish accuracy on real imagery. For real assessments, train on representative labeled scenes and use the resulting checkpoint with `--checkpoint path/to/model.pt --skip-training`.

The fetcher requires a single tile covering the bbox per date, masks common cloud and shadow classes when a scene classification layer is available, and reprojects both dates onto the same 10 m grid. It limits the output to four million pixels. A search can fail for cloudy dates or a bbox crossing tile boundaries. Try a smaller box or wider search window. Inspect the images and valid coverage before interpreting alerts.

For existing GeoTIFFs, supply `--t1` and `--t2` with identical dimensions, CRS, transform and band order. Use RGB or RGB+NIR. Float reflectance should have a `REFLECTANCE_SCALE=1` raster tag, 16-bit scaled reflectance defaults to 10000, and byte imagery defaults to 255. Set the tag to override the scale. For custom training, provide `t1.tif`, `t2.tif` and matching binary `t1_mask.tif`, `t2_mask.tif` in a directory.

```powershell
.\.venv\Scripts\python.exe -m src.train --data path/to/labeled --epochs 10 --checkpoint artifacts/real.pt
.\.venv\Scripts\python.exe main.py --t1 data/raw/t1.tif --t2 data/raw/t2.tif --checkpoint artifacts/real.pt --skip-training
```

## Outputs and measurements

The pipeline writes `artifacts/unet_forest.pt`, `alerts.geojson`, `summary.json`, `before.png` and `after.png`. Alerts are connected forest-to-nonforest regions with at least approximately 12 pixels. Polygon areas are measured geodesically in km². Forest cover is the fraction of jointly valid pixels classified as forest. For a 10 m projected grid, one pixel is 0.0001 km². For geographic grids, the pixel-area helper estimates area at the raster center; alert polygon areas are measured individually.

The API exposes `/api/summary`, `/api/alerts` and `/api/overlays/{before.png|after.png}`. For large scenes, the current implementation loads the rasters into memory. Use appropriately sized AOIs.

## Attribution

Demo imagery and labels are generated locally and are synthetic. The bundled `data/sentinel_sample/` scenes are `S2B_T20LNP_20240713T142714_L2A` and `S2B_T20LNP_20241011T142710_L2A`, clipped to a forest-frontier area in Rondônia, Brazil. Sentinel-2 data are provided by the European Union’s Copernicus programme and distributed through [Earth Search](https://earth-search.aws.element84.com/v1). Satellite basemap tiles are provided by [Esri World Imagery](https://www.arcgis.com/home/item.html?id=2a060171c43e44888911e0d89145fd0c) and its imagery contributors. Street tiles are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). [Leaflet](https://leafletjs.com/) is distributed under the BSD 2-Clause license, included in `web/vendor/`.

## What I would do differently

I would train and evaluate on independently labeled scenes across multiple forest types and seasons. I would add cloud-aware compositing and uncertainty estimates to reduce false alerts. I would process large AOIs using windowed raster IO and a tiled mosaic workflow.

## Resume bullet template

Built a satellite deforestation monitoring pipeline using PyTorch U-Net, Sentinel-2, Rasterio and Leaflet, achieving **[validated IoU]** on **[held-out dataset]** and exporting geospatial clearing alerts.
