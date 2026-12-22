# Local credentials

This directory is the canonical location for personal credentials used by a
RESource checkout. Real credential files are local-only and must never be committed,
attached to an issue, pasted into a notebook, or included in logs.

## CODERS API

1. Obtain authorized access to the private modeling inventory.
2. Download
   [`coders_api.yaml`](https://github.com/eliasinul/modeling_inventory/blob/main/PyPSA/coders_api.yaml).
3. Place it at exactly:

   ```text
   credentials/coders_api.yaml
   ```

4. Keep the following structure:

   ```yaml
   api_keys:
     - your_api_key  # optional local note
   ```

5. Run the Canadian workflow normally. RESource reads this path from the `CODERS`
   configuration section.

Use `coders_api.example.yaml` as a schema reference only. Do not put a real key in
the example. The real filename is explicitly ignored by Git.

## Earth Data Hub (ERA5 weather cutouts)

The cutout's ERA5 source is chosen in the config with `weather.cutout.module`:

| `module`   | Source                                | Credentials                 |
|------------|---------------------------------------|-----------------------------|
| `era5-edh` | Earth Data Hub, Zarr mirror (first)   | `credentials/edh_api.yaml`  |
| `era5`     | Copernicus CDS API, queued requests   | `~/.cdsapirc`               |

All `config/*/base.yaml` files use `module: [era5-edh, era5]`: Earth Data Hub first,
Copernicus as the fallback. Every fallback prints a warning. One file never mixes the
two sources: an unfinished file is renamed `*_partial_*.nc` and kept, and the fallback
starts again. A single name, such as `module: era5-edh`, allows no fallback. Earth Data Hub has no CDS
request queue. atlite's `era5-edh` module produces the same cutout variables as
the CDS path.

### 1. Create the account

1. Open <https://earthdatahub.destine.eu/> and register a Destination Earth
   (DestinE) user account.
2. Confirm your email and sign in.

> Not yet verified for this repository: account eligibility, cost, and whether
> ERA5 needs a separate licence acceptance. Check
> <https://earthdatahub.destine.eu/docs/data-access.html> and the dataset page in
> the EDH catalogue. Record the licence terms before you publish results.

### 2. Get a personal access token

1. While signed in, open <https://earthdatahub.destine.eu/account-settings>
   (also linked as `quota-api-keys#my-personal-access-tokens`).
2. Scroll to **My personal access tokens**.
3. Copy the default token, or create a new one named for this machine.

### 3. Store the token for RESource

Create `credentials/edh_api.yaml`. It holds the bare token on a single line:

```yaml
your_earth_data_hub_token
```

The mapping form from `edh_api.example.yaml` also works:

```yaml
api_key: your_earth_data_hub_token
```

Then restrict the file permissions:

```bash
chmod 600 credentials/edh_api.yaml
```

The real filename is ignored by Git. RESource puts the key in
`EARTHDATAHUB_API_KEY` only while a cutout is being prepared, and never prints it.

Alternatives:

- Export `EARTHDATAHUB_API_KEY` in your shell. It takes precedence over the file.
- Point `weather.cutout.edh_credentials_path` in the config at another file.

If no key is found, `[era5-edh, era5]` warns and goes on with CDS. With
`module: era5-edh` alone the run stops with an error that points to this file.

If you keep your keys in [el_claviger](https://github.com/eliasinul/Claviger), link the
key instead of copying it:

```bash
./el_claviger.py link edh /path/to/your/project
```

This puts a link in the project's `credentials/` folder. It refuses if git does not
ignore the file.

### 4. Use only CDS (optional)

In a scenario or base file, set:

```yaml
weather:
  cutout:
    module: era5   # Copernicus CDS API
```

For CDS you need `~/.cdsapirc` (<https://cds.climate.copernicus.eu/how-to-api>)
and an accepted ERA5 licence in the CDS portal. CDS requests run one after
another and are retried while the CDS queue is full.

An existing cutout `.nc` file keeps the source it was created with. To rebuild
it from the other source, move the old file aside first. Do not delete a cutout
that comparison evidence depends on.

### 5. Check that it works

Run one small region and look for this line in the log:

```text
ERA5 cutout source: era5-edh
```

```bash
uv run resource config/WB6/scenarios/baseline.yaml --year 2024 -r MK
```

This command downloads a cutout of a few hundred MB under
`data/downloaded_data/cutout/`.
