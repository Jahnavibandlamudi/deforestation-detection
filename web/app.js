/* Forest Watch map workspace. Basemap tiles are fetched from public providers. */
const element = id => document.getElementById(id);
const map = L.map('map', { zoomControl: false, maxZoom: 19, zoomSnap: .1 }).setView([-3, -60], 12);
L.control.zoom({position: 'bottomright'}).addTo(map);
map.createPane('scenes');
map.getPane('scenes').style.zIndex = 350;
map.getPane('scenes').style.pointerEvents = 'none';

const basemaps = {
  satellite: L.tileLayer('https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 19,
    attribution: 'Imagery &copy; <a href="https://www.arcgis.com/home/item.html?id=2a060171c43e44888911e0d89145fd0c">Esri, Maxar, Earthstar Geographics and the GIS User Community</a>'
  }),
  street: L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
  })
};
let activeBase = basemaps.satellite;
activeBase.addTo(map);
for (const layer of Object.values(basemaps)) {
  layer.on('tileerror', () => { if (layer === activeBase) element('tile-note').hidden = false; });
  layer.on('tileload', () => { if (layer === activeBase) element('tile-note').hidden = true; });
}
function setBase(name) {
  map.removeLayer(activeBase);
  activeBase = basemaps[name];
  element('tile-note').hidden = true;
  activeBase.addTo(map);
  for (const key of Object.keys(basemaps)) {
    element(key).classList.toggle('active', key === name);
    element(key).setAttribute('aria-pressed', String(key === name));
  }
}
element('satellite').addEventListener('click', () => setBase('satellite'));
element('street').addEventListener('click', () => setBase('street'));
function coordinates(point) {
  element('coords').textContent = point.lat.toFixed(4) + '°, ' + point.lng.toFixed(4) + '°';
}
map.on('mousemove', event => coordinates(event.latlng));
map.on('moveend', () => coordinates(map.getCenter()));

function saveFile(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function load() {
  const responses = await Promise.all(['/api/summary', '/api/alerts'].map(url => fetch(url)));
  if (responses.some(response => !response.ok)) throw new Error('Run python main.py --serve to generate dashboard data.');
  const [summary, alerts] = await Promise.all(responses.map(response => response.json()));
  element('cover').textContent = summary.forest_cover_pct.toFixed(1) + '%';
  element('cleared').textContent = summary.cleared_km2.toFixed(3) + ' km²';
  element('count').textContent = summary.alert_count;
  element('alert-total').textContent = summary.alert_count;
  const source = element('source');
  const sourceText = document.createElement('span');
  sourceText.textContent = summary.data_mode === 'sentinel' ? 'Sentinel-2 L2A · Real imagery'
    : summary.data_mode === 'synthetic' ? 'Synthetic demo imagery' : 'Custom imagery';
  source.replaceChildren(source.firstElementChild, sourceText);
  element('date1').textContent = summary.dates[0];
  element('date2').textContent = summary.dates[1];

  const before = L.imageOverlay('/api/overlays/before.png', summary.bounds, {pane: 'scenes'});
  const after = L.imageOverlay('/api/overlays/after.png', summary.bounds, {pane: 'scenes'});
  function showScenes(show) {
    element('scene').checked = show;
    for (const layer of [before, after]) {
      if (show) layer.addTo(map);
      else map.removeLayer(layer);
    }
  }
  element('scene').addEventListener('change', event => showScenes(event.target.checked));
  function blend(value, reveal = true) {
    element('blend').value = value;
    after.setOpacity(value / 100);
    element('blend-label').textContent = value === 0 ? 'Before' : value === 100 ? 'After' : 'After ' + value + '%';
    element('before').classList.toggle('selected', value === 0);
    element('after').classList.toggle('selected', value === 100);
    if (reveal) showScenes(true);
  }
  element('blend').addEventListener('input', event => blend(Number(event.target.value)));
  element('before').addEventListener('click', () => blend(0));
  element('after').addEventListener('click', () => blend(100));
  blend(100, false);

  const aoi = L.geoJSON(summary.aoi, {
    interactive: false, style: {color: '#86f4c4', weight: 2, dashArray: '7 6', fill: false}
  }).addTo(map);
  const normal = {color: '#ffbc80', weight: 2, fillColor: '#ef7046', fillOpacity: .52};
  const selected = {color: '#fff0a8', weight: 3, fillColor: '#ff9a4d', fillOpacity: .65};
  let selectedLayer = null;
  let selectedButton = null;
  function select(layer, button) {
    if (selectedLayer) selectedLayer.setStyle(normal);
    if (selectedButton) selectedButton.classList.remove('selected');
    selectedLayer = layer;
    selectedButton = button;
    layer.setStyle(selected);
    button.classList.add('selected');
  }
  const orderedAlerts = {...alerts, features: [...alerts.features].sort((a, b) => b.properties.area_km2 - a.properties.area_km2)};
  const alertsLayer = L.geoJSON(orderedAlerts, {
    style: normal,
    onEachFeature(feature, layer) {
      const p = feature.properties;
      const popup = document.createElement('span');
      popup.textContent = 'Alert ' + p.id + ' · ' + p.area_km2.toFixed(4) + ' km²';
      layer.bindPopup(popup);
      const button = document.createElement('button');
      button.className = 'alert-row';
      const label = document.createElement('span');
      label.textContent = 'Alert ' + p.id;
      const size = document.createElement('small');
      size.textContent = p.area_km2.toFixed(4) + ' km²';
      button.append(label, size);
      button.addEventListener('click', () => {
        map.fitBounds(layer.getBounds(), {maxZoom: 17, padding: [40, 40]});
        select(layer, button);
        layer.openPopup();
      });
      layer.on('click', () => select(layer, button));
      element('alert-list').append(button);
    }
  }).addTo(map);
  if (!alerts.features.length) element('alert-list').textContent = 'No clearing alerts detected.';
  element('show-alerts').addEventListener('change', event => {
    if (event.target.checked) alertsLayer.addTo(map);
    else map.removeLayer(alertsLayer);
  });
  const fit = () => map.fitBounds(aoi.getBounds(), {padding: [28, 28], maxZoom: 16});
  element('fit').addEventListener('click', fit);
  fit();
  element('geo').addEventListener('click', () => saveFile('alerts.geojson', JSON.stringify(alerts, null, 2), 'application/geo+json'));
  element('csv').addEventListener('click', () => {
    const rows = ['id,area_km2', ...alerts.features.map(f => f.properties.id + ',' + f.properties.area_km2)];
    saveFile('alerts.csv', rows.join('\n'), 'text/csv');
  });
}
load().catch(error => {
  element('error').hidden = false;
  element('error').textContent = error.message;
});
