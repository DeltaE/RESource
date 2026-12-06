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
    paths: [...mapSvg.querySelectorAll('path')].map((p) => p.getAttribute('d'))};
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
  const clusterSvg = new DOMParser().parseFromString(downloads[3].parts[0], 'image/svg+xml');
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
            shutil.which("google-chrome"), "--headless", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", f"--user-data-dir={tmp_path / 'chrome'}",
            "--virtual-time-budget=15000", "--dump-dom", page.as_uri(),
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
    assert all(value in result["chart"]["text"] for value in ("Capacity", "Test country", "Test region", "Solar", "Wind", "Shown as stored."))
    assert any("rgb(230, 159, 0)" in style for style in result["chart"]["barColors"])
    assert result["ramp"]["stops"] == 5
    assert all(value in result["ramp"]["text"] for value in ("0.2 CF", "0.8 CF", "2nd–98th"))
    assert result["map"]["valid"]
    assert all(value in result["map"]["text"] for value in ("lcoe_solar", "USD/MWh", "Test country", "Grid node: station"))
    assert "Grid voltage: 200" not in result["map"]["text"]
    assert any("H" in path and "V" in path for path in result["map"]["paths"])
    assert result["cluster"]["valid"]
    assert all(value in result["cluster"]["text"] for value in ("Cluster rank", "only cluster", "LCOE limit 50", "Grid voltage: 200"))
    assert len(result["cluster"]["stops"]) == 2
    assert len(set(result["cluster"]["stops"])) == 1
    assert result["profileControls"] == [1, 2]
