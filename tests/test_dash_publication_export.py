"""Browser checks for self-contained dashboard figure exports."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess

import pytest

from RESource.dash.build import build_dashboard


@pytest.mark.skipif(not shutil.which("google-chrome"), reason="Google Chrome is not installed")
def test_publication_exports_include_legends_and_map_layers(tmp_path):
    page = build_dashboard(tmp_path / "dashboard.html")
    text = page.read_text(encoding="utf-8")
    text = re.sub(r'<link[^>]+href="https://[^>]+>', "", text)
    text = re.sub(r'<script src="https://[^>]+></script>', "", text)
    probe = r"""
<script>
(async () => {
  try {
  const result = {}, errors = [];
  window.alert = (message) => errors.push(message);
  const downloads = [];
  const NativeBlob = window.Blob;
  window.Blob = class extends NativeBlob {
    constructor(parts, options) { super(parts, options); this.parts = parts; }
  };
  URL.createObjectURL = (blob) => { downloads.push(blob); return 'blob:publication-test'; };
  URL.revokeObjectURL = () => {};
  HTMLAnchorElement.prototype.click = () => {};
  RD.active = () => ({ meta: { country: 'Test country' }, combined: false });
  RD.subject = () => ['Test region', 'baseline', 2024];
  document.documentElement.dataset.theme = 'dark';
  const chart = RD.ch.card({
    title: 'Capacity', legend: [['Solar', 'solar'], ['Wind', 'wind']],
    svg: RD.ch.bars({ cats: ['A'], series: [
      {name: 'Solar', cls: 's-solar', vals: [1]},
      {name: 'Wind', cls: 's-wind', vals: [2]}
    ], yLabel: 'GW' }),
    note: 'Shown as stored.'
  });
  document.body.appendChild(chart);
  chart.querySelector('[data-x=svg]').click();
  const chartText = downloads[0].parts[0];
  const chartSvg = new DOMParser().parseFromString(chartText, 'image/svg+xml');
  result.chart = {
    valid: !chartSvg.querySelector('parsererror'),
    text: chartSvg.documentElement.textContent,
    background: chartSvg.querySelector('rect').getAttribute('fill'),
    barColors: [...chartSvg.querySelectorAll('rect[style]')].map((n) => n.getAttribute('style'))
  };
  const rampCard = RD.ch.card({
    title: 'Cell values', svg: RD.ch.bars({cats: ['A'], series: [{name: 'A', cls: 's-teal', vals: [1]}]}),
    extra: RD.ch.rampLegend(RD.ch.scale([.2, .8]), 'CF')
  });
  document.body.appendChild(rampCard);
  rampCard.querySelector('[data-x=svg]').click();
  const rampSvg = new DOMParser().parseFromString(downloads[1].parts[0], 'image/svg+xml');
  result.ramp = {text: rampSvg.documentElement.textContent, stops: rampSvg.querySelectorAll('linearGradient stop').length};
  const square = [[[0,0],[1,0],[1,1],[0,1],[0,0]]];
  const summary = {
    meta: {country: 'Test country'},
    cells: {ids: ['a', 'b'], rings: [square, square], cols: {lcoe_solar: [10, 20]}},
    boundary: {rings: [square]}, units: {lcoe: 'USD/MWh'},
    lines: {lines: [{p: [[0,0],[1,1]], v: 220000}], points: [], dropped: 0},
    nodes: {points: [{x: .5, y: .5, type: 'station', v: null}], types: {station: 1}}
  };
  RD.sum = () => summary;
  RD.state.tech = 'solar';
  const map = RD.views.map;
  map.map = {getSize: () => ({x: 640, y: 300}), latLngToContainerPoint: ([lat, lon]) => ({x: lon * 100, y: 200 - lat * 100})};
  map.metric = 'lcoe_solar';
  map.show = {cells: true, boundary: true, lines: false, nodes: true, clusters: false};
  map.export('svg');
  const mapText = downloads[2].parts[0];
  const mapSvg = new DOMParser().parseFromString(mapText, 'image/svg+xml');
  result.map = {valid: !mapSvg.querySelector('parsererror'), text: mapSvg.documentElement.textContent,
    paths: [...mapSvg.querySelectorAll('path')].map((p) => p.getAttribute('d')),
    viewBox: mapSvg.querySelector('svg svg').getAttribute('viewBox').split(' ').map(Number),
    width: +mapSvg.querySelector('svg svg').getAttribute('width'),
    stops: [...mapSvg.querySelectorAll('linearGradient stop')].map((n) => n.getAttribute('stop-color'))};
  result.palettes = ['LandAvailability_ERA5_solar', 'Developable_area_solar', 'solar_CF_mean',
    'wind_CF_mean', 'nearest_station_distance_km', 'lcoe_solar'].map(RD.ch.paletteFor);
  map.show = {cells: false, boundary: false, lines: false, nodes: false, clusters: false};
  map.export('svg');
  const emptyMap = new DOMParser().parseFromString(downloads[3].parts[0], 'image/svg+xml');
  result.emptyMapViewBox = emptyMap.querySelector('svg svg').getAttribute('viewBox').split(' ').map(Number);
  document.body.insertAdjacentHTML('beforeend', '<div id="cl-map"></div><div id="cl-sum"></div><div><div id="cl-leg"></div></div><div id="test-cl-body"></div>');
  const clusters = {
    info: {by: 'both', k: 1, cost_weight: .5, scope: 'store', max_lcoe: 50, seed: 0,
      n_clusters: 1, n_clustered: 2, n_cells: 2, capacity_MW: 3, n_excluded_no_value: 0, n_excluded_over_limit: 0},
    cells: [{cluster: 'C1', rank: 1, lcoe: 10, capacity_MW: 1}, {cluster: 'C1', rank: 1, lcoe: 20, capacity_MW: 2}],
    clusters: [{cluster: 'C1', rank: 1, lon: .5, lat: .5, lcoe: 17, cumulative_MW: 3}]
  };
  RD.views.cluster.draw(document.querySelector('#test-cl-body'), clusters, {options: clusters.info});
  document.querySelector('#cl-leg-toggle').click();
  document.querySelector('#cl-map [data-x=svg]').click();
  const clusterSvg = new DOMParser().parseFromString(downloads[4].parts[0], 'image/svg+xml');
  result.cluster = {valid: !clusterSvg.querySelector('parsererror'), text: clusterSvg.documentElement.textContent,
    stops: [...clusterSvg.querySelectorAll('linearGradient stop')].map((n) => n.getAttribute('stop-color'))};
  RD.active = () => ({meta: {country: 'Test country'}, combined: false, mount: 'store',
    summary: {keys: [{key: 'timeseries/solar'}]}});
  RD.engine.json = async (command) => command === 'compareCluster'
    ? {available: true, member_ids: ['a'], member_diurnal: [Array(24).fill(.2)],
       rep_diurnal: Array(24).fill(.3), member_lcoe: []}
    : {mean: .2, monthly: Array(12).fill(.2), diurnal: Array(24).fill(.2)};
  document.body.insertAdjacentHTML('beforeend', '<div id="pr-cmp"><div class="absent"></div></div><div id="mp-cell"></div>');
  RD.views.profiles.site = 'C1';
  await RD.views.profiles.loadCompare('solar', 'C1');
  await map.cell(0);
  result.profileControls = [document.querySelectorAll('#pr-cmp [data-x=svg]').length,
    document.querySelectorAll('#mp-prof [data-x=svg]').length];
  const constant = RD.ch.scale([.5, .5], RD.ch.paletteFor('solar_CF_mean'));
  result.constant = {colors: constant.colors, color: constant.color(.5)};
  const oldRings = summary.cells.rings;
  summary.cells.rings = [[[[20,20],[21,20],[21,21],[20,20]]]];
  map.show = {cells: true, boundary: false, lines: false, nodes: false, clusters: false};
  map.export('svg');
  const offscreenMap = new DOMParser().parseFromString(downloads.at(-1).parts[0], 'image/svg+xml');
  result.offscreenMapViewBox = offscreenMap.querySelector('svg svg').getAttribute('viewBox').split(' ').map(Number);
  summary.cells.rings = oldRings;
  summary.cells.n = 2;
  summary.cells.cols.LandAvailability_ERA5_solar = [.2, .8];
  summary.cells.cols.Developable_area_solar = [3, 5];
  summary.cells.cols.potential_capacity_solar = [1000, 2000];
  summary.cells.cols.x = [.2, .8];
  summary.cells.cols.y = [.2, .8];
  summary.story = {solar: {capacity_mw: 3000}};
  const reportCalls = [];
  RD.engine.json = async (command, args) => {
    reportCalls.push({command, args});
    if (command === 'recluster') return clusters;
    if (command === 'clusterProfilesSummary') return {profile: {weighted: true, fleet: {monthly: Array(12).fill(.2)}}};
    throw new Error('Unexpected request: ' + command);
  };
  const png = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/lWQAAAAASUVORK5CYII='), c => c.charCodeAt(0));
  RD.state.studies.set('Studies/example.png', {rel: 'Studies/example.png', file: new File([png], 'example.png', {type: 'image/png'})});
  RD.state.studies.set('Studies/bad.png', {rel: 'Studies/bad.png', file: new File(['bad'], 'bad.png', {type: 'image/png'})});
  await RD.report.open();
  result.report = {text: document.querySelector('#report-pages').textContent,
    pages: document.querySelectorAll('.report-page').length,
    ready: !document.querySelector('#report-print').disabled,
    logoReady: document.querySelector('.report-brand img')?.naturalWidth > 0,
    staticLogo: document.querySelector('.report-brand img')?.src === document.querySelector('#brand img').src,
    figures: [...document.querySelectorAll('.report-figure img')].map((n) => n.alt),
    calls: reportCalls.map((c) => ({command: c.command, options: JSON.parse(c.args.payload).options}))};
  result.errors = errors;
  document.body.dataset.publicationResult = JSON.stringify(result);
  } catch (e) { document.body.dataset.publicationError = e.stack || e.message; }
})();
</script>
"""
    text = text.replace("</body>", probe + "</body>")
    page.write_text(text, encoding="utf-8")
    run = subprocess.run(
        [
            shutil.which("google-chrome"),
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            f"--user-data-dir={tmp_path / 'chrome'}",
            "--virtual-time-budget=15000",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "TMPDIR": str(tmp_path.parent.parent)},
    )
    assert run.returncode == 0, run.stderr[-3000:]
    match = re.search(r'data-publication-(result|error)="([^"]*)"', run.stdout)
    assert match, f"No browser result: {run.stderr[-2000:]}"
    assert match[1] == "result", html.unescape(match[2])
    result = json.loads(html.unescape(match[2]))
    assert not result["errors"]
    assert result["chart"]["valid"]
    assert result["chart"]["background"] == "white"
    assert all(
        value in result["chart"]["text"]
        for value in (
            "Capacity",
            "Test country",
            "Test region",
            "Solar",
            "Wind",
            "Shown as stored.",
        )
    )
    assert any("rgb(230, 159, 0)" in style for style in result["chart"]["barColors"])
    assert result["ramp"]["stops"] == 5
    assert all(value in result["ramp"]["text"] for value in ("0.2 CF", "0.8 CF", "2nd–98th"))
    assert result["map"]["valid"]
    assert all(
        value in result["map"]["text"]
        for value in ("lcoe_solar", "USD/MWh", "Test country", "Grid node: station")
    )
    assert "Grid voltage: 200" not in result["map"]["text"]
    assert any("H" in path and "V" in path for path in result["map"]["paths"])
    assert result["map"]["viewBox"] == [0, 90, 110, 120]
    assert result["map"]["width"] == 640
    assert result["map"]["stops"] == ["#160f2e", "#5a1b6a", "#a62c5f", "#e1663a", "#f7d64a"]
    assert result["emptyMapViewBox"] == [0, 0, 640, 300]
    assert result["offscreenMapViewBox"] == [0, 0, 640, 300]
    assert result["palettes"] == ["greens", "area", "solarcf", "windcf", "distance", "heat"]
    assert result["cluster"]["valid"]
    assert result["constant"]["colors"] == [result["constant"]["color"]] * 2
    assert all(
        value in result["cluster"]["text"]
        for value in ("Cluster screening LCOE", "fixed bins", "cheaper", "LCOE limit 50", "Grid voltage: 200")
    )
    # clusters use the five fixed screening-LCOE bin colours, also for a single cluster
    assert len(result["cluster"]["stops"]) == 5
    assert len(set(result["cluster"]["stops"])) == 5
    assert result["profileControls"] == [1, 2]
    assert result["report"]["ready"]
    assert result["report"]["logoReady"] and result["report"]["staticLogo"]
    assert result["report"]["pages"] >= 5
    assert all(
        value in result["report"]["text"]
        for value in (
            "Test country",
            "3.00 GW",
            "Studies/example.png",
            "Studies/bad.png",
            "not been verified",
            "Unavailable or incomplete",
        )
    )
    assert "Developable area · Solar" in result["report"]["figures"]
    assert "Supplementary image" in result["report"]["figures"]
    assert "Exploratory clusters · Solar" in result["report"]["figures"]
    assert "Exploratory profiles · Solar" in result["report"]["figures"]
    assert [call["command"] for call in result["report"]["calls"]] == [
        "recluster",
        "clusterProfilesSummary",
    ]
    assert result["report"]["calls"][0]["options"] == result["report"]["calls"][1]["options"]
