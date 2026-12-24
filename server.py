"""Serve the dashboard and generated artifacts from the repository root."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
app = FastAPI(title='Forest Watch')


def artifact(name: str) -> FileResponse:
    path = ARTIFACTS / name
    if not path.is_file():
        raise HTTPException(404, 'Run python main.py to generate dashboard data.')
    return FileResponse(path)


@app.get('/api/summary')
def summary():
    return artifact('summary.json')


@app.get('/api/alerts')
def alerts():
    return artifact('alerts.geojson')


@app.get('/api/overlays/{name}')
def overlay(name: str):
    if name not in ('before.png', 'after.png'):
        raise HTTPException(404, 'Unknown overlay')
    return artifact(name)


app.mount('/', StaticFiles(directory=ROOT / 'web', html=True), name='web')
