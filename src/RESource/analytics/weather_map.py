"""Build an offline animated map of annual ERA5 cutout fields."""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from plotly.offline.offline import get_plotlyjs

from RESource.analytics.weather_drought import bc_cell_weights

FIELDS = {
    "wnd100m": ("100 m wind speed", "m/s", "mean"),
    "wnd_shear_exp": ("Wind shear exponent", "dimensionless", "mean"),
    "wnd_azimuth": ("100 m wind azimuth", "degrees", "circular"),
    "roughness": ("Surface roughness", "m", "mean"),
    "influx_toa": ("Top-of-atmosphere solar irradiance", "W/m²", "mean"),
    "influx_direct": ("Direct horizontal solar irradiance", "W/m²", "mean"),
    "influx_diffuse": ("Diffuse horizontal solar irradiance", "W/m²", "mean"),
    "albedo": ("Albedo as stored", "dimensionless", "mean"),
    "solar_altitude": ("Solar altitude", "degrees", "degrees"),
    "solar_azimuth": ("Solar azimuth", "degrees", "circular"),
    "temperature": ("2 m air temperature", "°C", "celsius"),
    "soil temperature": ("Soil temperature", "°C", "celsius"),
    "dewpoint temperature": ("2 m dewpoint temperature", "°C", "celsius"),
    "runoff": ("Runoff per hourly timestep", "m/hour", "mean"),
    "height": ("Terrain height", "m", "static"),
}
EXPECTED_UNITS = {
    "wnd100m": "m s**-1",
    "wnd_shear_exp": "",
    "roughness": "m",
    "influx_toa": "W m**-2",
    "influx_direct": "W m**-2",
    "influx_diffuse": "W m**-2",
    "albedo": "(0 - 1)",
    "solar_altitude": "rad",
    "solar_azimuth": "rad",
    "temperature": "K",
    "soil temperature": "K",
    "dewpoint temperature": "K",
    "runoff": "m",
}


def annual_fields(ds: xr.Dataset, minimum_fraction: float = 0.999) -> xr.Dataset:
    """Reduce a fixed hourly year, using circular means for angular directions."""
    outputs = {}
    for name, (_, _, method) in FIELDS.items():
        if name not in ds:
            raise ValueError(f"Missing cutout field {name!r}")
        values = ds[name]
        if method == "static":
            outputs[name] = values
            continue
        valid = values.count("time") >= int(np.ceil(ds.sizes["time"] * minimum_fraction))
        if method == "circular":
            sin = np.sin(values).mean("time", skipna=True)
            cos = np.cos(values).mean("time", skipna=True)
            magnitude = np.hypot(sin, cos)
            mean = np.rad2deg(np.arctan2(sin, cos)) % 360
            outputs[name] = mean.where(valid & (magnitude > 1e-6))
        else:
            mean = values.mean("time", skipna=True).where(valid)
            if method == "celsius":
                mean = mean - 273.15
            elif method == "degrees":
                mean = np.rad2deg(mean)
            outputs[name] = mean
    outputs["solar_global"] = (
        (ds["influx_direct"] + ds["influx_diffuse"])
        .mean("time", skipna=True)
        .where(
            (ds["influx_direct"] + ds["influx_diffuse"]).count("time")
            >= int(np.ceil(ds.sizes["time"] * minimum_fraction))
        )
    )
    return xr.Dataset(outputs)


def load_annual(
    paths: list[Path], years: list[int], boundary: Path
) -> tuple[dict, list[dict], dict]:
    """Compute per-grid-cell annual fields, input metadata, and boundary outline."""
    if len(paths) != len(years) or len(set(years)) != len(years):
        raise ValueError("Provide one unique path per year")
    datasets = []
    try:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            datasets.append(xr.open_dataset(path, chunks={}))
        grid = datasets[0]
        x, y = grid.x.values, grid.y.values
        weights = bc_cell_weights(x, y, boundary)
        mask = weights > 0
        for ds, path in zip(datasets, paths, strict=True):
            if not np.array_equal(ds.x.values, x) or not np.array_equal(ds.y.values, y):
                raise ValueError(f"Inconsistent grid: {path}")
            for name, units in EXPECTED_UNITS.items():
                if name not in ds or ds[name].attrs.get("units") != units:
                    raise ValueError(f"{path}: missing field or unexpected units for {name}")
            index = ds.indexes["time"]
            if not index.is_unique or not index.is_monotonic_increasing:
                raise ValueError(f"Invalid timestamps: {path}")

        arrays = {name: [] for name in (*FIELDS, "solar_global")}
        metadata = []
        for year, path, ds in zip(years, paths, datasets, strict=True):
            print(f"Processing {year}: {path}", flush=True)
            start = pd.Timestamp(year, 1, 1, 8)
            end = pd.Timestamp(year + 1, 1, 1, 8)
            expected = pd.date_range(start, end, freq="h", inclusive="left")
            selected = ds.sel(time=slice(start, end - pd.Timedelta(hours=1)))
            missing = expected.difference(selected.indexes["time"])
            if "height" not in ds or ds["height"].dims != ("y", "x"):
                raise ValueError(f"{path}: height must be a static y/x field")
            supplements = []
            for other in datasets:
                if other is ds or missing.empty:
                    continue
                available = missing.intersection(other.indexes["time"])
                if len(available):
                    supplements.append(other.sel(time=available).drop_vars("height"))
                    missing = missing.difference(available)
            if supplements:
                selected = xr.concat(
                    [selected.drop_vars("height"), *supplements], dim="time", data_vars="all"
                ).sortby("time")
                selected["height"] = ds["height"]
            selected = selected.reindex(time=expected)
            result = annual_fields(selected).compute()
            for name in arrays:
                arr = result[name].where(mask).values.astype(float)
                arrays[name].append(np.where(np.isfinite(arr), arr, np.nan))
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            metadata.append(
                {
                    "year": year,
                    "path": str(path),
                    "sha256": digest,
                    "source": str(ds.attrs.get("module", "unknown")),
                    "expected_hours": 8784 if calendar.isleap(year) else 8760,
                    "missing_utc_hours": [str(t) for t in missing],
                    "supplemented_hours": sum(s.sizes["time"] for s in supplements),
                }
            )
        region = gpd.read_file(boundary)
        if region.crs is None or region.empty:
            raise ValueError("Boundary is empty or lacks a CRS")
        geometry = region.to_crs("EPSG:4326").geometry.union_all().simplify(0.01)
        return (
            {"x": x.tolist(), "y": y.tolist(), "years": years, "values": arrays},
            metadata,
            geometry.__geo_interface__,
        )
    finally:
        for ds in datasets:
            ds.close()


def render_html(data: dict, metadata: list[dict], boundary: dict, boundary_hash: str) -> str:
    """Render a self-contained HTML map with fixed per-layer color ranges."""
    layers = {**FIELDS, "solar_global": ("Global horizontal irradiance", "W/m²", "mean")}
    payload = {"x": data["x"], "y": data["y"], "years": data["years"], "layers": {}}
    for name, (label, units, method) in layers.items():
        values = np.asarray(data["values"][name], dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"No valid data for {name}")
        if method == "circular":
            lo, hi, anomaly = 0.0, 360.0, None
        else:
            lo, hi = float(finite.min()), float(finite.max())
            valid = np.isfinite(values)
            count = valid.sum(axis=0)
            baseline = np.divide(
                np.where(valid, values, 0).sum(axis=0),
                count,
                out=np.full(count.shape, np.nan),
                where=count > 0,
            )
            anomaly = values - baseline

        def lists(array: np.ndarray) -> list:
            return np.where(np.isfinite(array), np.round(array, 5), None).tolist()

        limit = float(np.nanmax(np.abs(anomaly))) if anomaly is not None else None
        payload["layers"][name] = {
            "label": label,
            "units": units,
            "method": method,
            "values": lists(values),
            "anomaly": lists(anomaly) if anomaly is not None else None,
            "min": lo,
            "max": hi,
            "anomaly_limit": limit,
        }
    payload.update({"boundary": boundary, "inputs": metadata, "boundary_hash": boundary_hash})
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    return HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", encoded)


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BC ERA5 annual weather map</title>
<style>
body{margin:0;background:#f2f5f8;color:#142a39;font:15px system-ui,sans-serif}
header,main{max-width:1450px;margin:auto;padding:16px 24px}header{padding-bottom:0}
h1{margin:.25em 0;font-size:1.75rem}p{line-height:1.45}
.controls{display:flex;gap:14px;align-items:end;flex-wrap:wrap;background:white;padding:16px;border-radius:12px}
label{display:flex;flex-direction:column;gap:4px;font-weight:600}
select,button,input{font:inherit}select,button{padding:8px;border:1px solid #9aabba;border-radius:6px;background:white}
button{cursor:pointer;background:#135e75;color:white}input[type=range]{width:260px}
#map{height:74vh;min-height:520px;background:white;border-radius:12px;margin-top:12px}
.note{background:white;border-radius:12px;padding:12px 18px;margin-top:12px}
details{overflow-wrap:anywhere}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid #ddd;padding:5px;text-align:left}
@media(max-width:600px){header,main{padding:10px}#map{height:65vh;min-height:440px}}
</style><script>__PLOTLY__</script></head><body>
<header><h1>British Columbia · ERA5 weather explorer</h1>
<p>Annual spatial patterns, <span id="period"></span>. Select a layer and play through years; hover over a cell for its value.</p></header>
<main><div class="controls">
<label>Weather layer<select id="layer"></select></label>
<label>View<select id="view"><option value="absolute">Annual value</option><option value="anomaly">Difference from 20-year mean</option></select></label>
<label>Color palette<select id="palette"><option value="Viridis">Viridis</option><option value="Cividis">Cividis</option><option value="Plasma">Plasma</option><option value="Turbo">Turbo</option></select></label>
<label>Year <input id="year" type="range" min="0" step="1"></label>
<strong id="year-label"></strong><button id="play" type="button">▶ Play</button>
<label>Speed<select id="speed"><option value="1200">Normal</option><option value="2000">Slow</option><option value="600">Fast</option></select></label>
</div><div id="map" aria-label="Animated ERA5 weather map"></div>
<div class="note"><strong id="scale"></strong><p id="description"></p>
<p>Each raster cell intersecting the GADM 4.1 BC boundary is shown in full, including border and coastal cells; the line is the BC outline. Longitude/latitude is displayed with a local aspect correction, not a projected basemap. Gray gaps are missing or outside BC. ERA5 is a coarse reanalysis, not site-level observations or energy production.</p>
<p>Annual means use fixed UTC−8 calendar years; at least 99.9% of hours must be present in each grid cell. Missing boundary hours are taken from adjacent files when available, preferring the matching year file in overlaps. Any years with missing hours are identified below. Color limits are fixed across all years separately for each layer and view. Anomalies subtract each cell’s available period mean; they are not trend estimates. Direction means are circular and can be unstable when directions cancel; directional anomalies are intentionally unavailable.</p>
<p>Solar altitude includes nighttime. Albedo is averaged as stored including zero nighttime and occasional out-of-range values. Height is static per cutout. Historical files mislabel height and wind azimuth units; atlite computes height in metres and azimuth in radians. Temperature was converted from K to °C. Mixed ERA5-CDS and EDH sources may differ; ERA5/ERA5T finality and licence terms require verification.</p>
<details><summary>Input provenance and coverage</summary><p>Boundary SHA-256: <span id="boundary-hash"></span></p><div id="inputs"></div></details></div>
</main><script>
const data=__DATA__, $=id=>document.getElementById(id);
let index=0,timer=null,ready=false;
$('period').textContent=data.years[0]+'–'+data.years[data.years.length-1];
for(const [key,layer] of Object.entries(data.layers)){let opt=document.createElement('option');opt.value=key;opt.textContent=layer.label; $('layer').appendChild(opt);}
$('year').max=data.years.length-1;
$('boundary-hash').textContent=data.boundary_hash;
let table=document.createElement('table');
let head=table.insertRow();for(const t of ['Year','Source','Missing UTC hours','Supplemented hours','SHA-256','Input path']){let th=document.createElement('th');th.textContent=t;head.appendChild(th);}
for(const item of data.inputs){let row=table.insertRow();for(const value of [item.year,item.source,item.missing_utc_hours.join(', ')||'none',item.supplemented_hours,item.sha256,item.path])row.insertCell().textContent=value;}
$('inputs').appendChild(table);
let bx=[],by=[];function line(ring){for(const p of ring){bx.push(p[0]);by.push(p[1]);}bx.push(null);by.push(null);}
const b=data.boundary;if(b.type==='Polygon')b.coordinates.forEach(line);else if(b.type==='MultiPolygon')b.coordinates.forEach(p=>p.forEach(line));else throw Error('Unsupported BC geometry');
function update(){
  const layer=data.layers[$('layer').value], circular=layer.method==='circular';
  $('view').options[1].disabled=circular;
  if(circular && $('view').value==='anomaly')$('view').value='absolute';
  const diff=$('view').value==='anomaly', values=diff?layer.anomaly:layer.values;
  let low=diff?-layer.anomaly_limit:layer.min, high=diff?layer.anomaly_limit:layer.max;
  if(low===high){low-=0.000001;high+=0.000001;}
  $('year-label').textContent=data.years[index]; $('year').value=index;
  $('scale').textContent=`${layer.label} · ${diff?'anomaly':'annual value'} · ${layer.units} · fixed range ${low.toPrecision(4)} to ${high.toPrecision(4)}`;
  $('description').textContent=circular?'Circular mean direction, clockwise from north. Colors wrap at 0°/360°; weakly concentrated directions can be unstable.':layer.method==='static'?'Static terrain height for each cutout; differences may reflect source processing.':'Annual mean for each ERA5 grid cell.';
  let trace={type:'heatmap',x:data.x,y:data.y,z:values[index],zmin:low,zmax:high,colorscale:circular?'HSV':diff?'RdBu':$('palette').value,reversescale:diff,zsmooth:false,hoverongaps:false,colorbar:{title:{text:layer.units}},hovertemplate:'Longitude %{x:.2f}°<br>Latitude %{y:.2f}°<br>Value %{z:.4f}<extra></extra>'};
  let outline={type:'scatter',mode:'lines',x:bx,y:by,line:{color:'#27384b',width:1.1},hoverinfo:'skip',showlegend:false};
  let layout={title:{text:layer.label+' — '+data.years[index]},margin:{l:65,r:80,t:50,b:55},paper_bgcolor:'#fff',plot_bgcolor:'#e4ebf0',xaxis:{title:{text:'Longitude (°)'},constrain:'domain'},yaxis:{title:{text:'Latitude (°)'},scaleanchor:'x',scaleratio:1/Math.cos(55*Math.PI/180)},uirevision:'bc',showlegend:false};
  if(!ready){Plotly.newPlot('map',[trace,outline],layout,{responsive:true,displaylogo:false});ready=true;}else{Plotly.react('map',[trace,outline],layout,{responsive:true,displaylogo:false});}
}
function stop(){if(timer){clearInterval(timer);timer=null;}$('play').textContent='▶ Play';}
$('year').oninput=e=>{index=Number(e.target.value);update();};
for(const id of ['layer','view','palette'])$(id).onchange=update;
$('speed').onchange=()=>{if(timer){stop();$('play').click();}};
$('play').onclick=()=>{if(timer){stop();return;}$('play').textContent='❚❚ Pause';timer=setInterval(()=>{index=(index+1)%data.years.length;update();},Number($('speed').value));};
update();
</script></body></html>"""


def main() -> None:
    """Create the 2005–2024 BC map without overwriting an existing report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=2005)
    parser.add_argument("--end", type=int, default=2024)
    parser.add_argument(
        "--cutout-dir", type=Path, default=Path("data/downloaded_data/cutout/Canada")
    )
    parser.add_argument(
        "--boundary",
        type=Path,
        default=Path("data/processed_data/regions/gadm41_Canada_L2_BC.geojson"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start > args.end:
        raise ValueError("Start year must not exceed end year")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    years = list(range(args.start, args.end + 1))
    data, metadata, boundary = load_annual(
        [args.cutout_dir / f"BC_{year}.nc" for year in years], years, args.boundary
    )
    with args.boundary.open("rb") as source:
        boundary_hash = hashlib.file_digest(source, "sha256").hexdigest()
    html = render_html(data, metadata, boundary, boundary_hash)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(html)
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
