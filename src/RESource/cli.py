#!/usr/bin/env python3
"""
RESource — Renewable Energy Resource Analysis Pipeline

Usage:
    resource CONFIG --year YYYY [--regions R1 R2 ...] [--route]

Arguments:
    CONFIG           Path to YAML configuration file (required)
    --year, -y       Weather year to process (overrides 'weather_year' key in config)
    --regions, -r    Region codes to process (default: all regions in config)

Examples:
    resource config/CAN_baseline.yaml --year 2024
    resource config/CAN_baseline.yaml --year 2024 -r BC AB
    resource config/WB6_baseline.yaml --year 2023 -r AL BA XK
"""

import argparse
import logging
import os
import platform
import re
import shutil
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import yaml

# Configure repository-backed process caches before importing geospatial modules.
_CLI_TEMP_DIRECTORY = Path("data/tmp/resource-cli").resolve()
_MATPLOTLIB_CACHE_DIRECTORY = Path("data/tmp/matplotlib").resolve()
_CLI_TEMP_DIRECTORY.mkdir(parents=True, exist_ok=True)
_MATPLOTLIB_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(_CLI_TEMP_DIRECTORY)
os.environ["MPLCONFIGDIR"] = str(_MATPLOTLIB_CACHE_DIRECTORY)

try:
    from colorama import Fore, Style, init

    init(autoreset=True)
except ImportError:

    class _NoColor:
        RED = GREEN = YELLOW = CYAN = MAGENTA = BRIGHT = RESET_ALL = ""

    Fore = Style = _NoColor()

try:
    import psutil

    _PSUTIL = True
except ImportError:
    _PSUTIL = False

import RESource.RESources as RES
from RESource import utility as utils
from RESource.CellCapacityProcessor import build_region_aggregated_capacity

# ── Coloured output ───────────────────────────────────────────────────────────


def _c(color, msg):
    return f"{color}{Style.BRIGHT}{msg}{Style.RESET_ALL}"


def print_error(msg):
    utils.print_error(msg)


def print_success(msg):
    utils.print_update(message=msg)


def print_warning(msg):
    utils.print_update(message=msg, alert=True)


def print_info(msg):
    utils.print_update(message=msg)


def print_hint(msg):
    utils.print_update(message=msg)


# ── Hardware snapshot ─────────────────────────────────────────────────────────


def hw_snapshot() -> dict:
    """
    Capture system and process state at a point in time.
    Returns an empty dict for fields unavailable without psutil.
    """
    snap = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu_logical": os.cpu_count(),  # stdlib fallback
        "cpu_physical": None,
        "ram_total_gb": None,
        "ram_avail_gb": None,
        "proc_rss_gb": None,
    }
    if _PSUTIL:
        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        snap.update(
            {
                "cpu_logical": psutil.cpu_count(logical=True),
                "cpu_physical": psutil.cpu_count(logical=False),
                "ram_total_gb": round(vm.total / 1e9, 1),
                "ram_avail_gb": round(vm.available / 1e9, 1),
                "proc_rss_gb": round(rss / 1e9, 2),
            }
        )
    return snap


# ── Runtime log ───────────────────────────────────────────────────────────────

RUN_LOG_DIR = Path("logs/runs")
LATEST_DETAIL_LOG = Path("logs/resource.log")
LATEST_RUNTIME_LOG = Path("logs/runtime_log.txt")
W = 80  # line width


def _slugify(value: str) -> str:
    """Convert text into a filesystem-safe lowercase slug."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(value).strip()).strip("-").lower()
    return slug or "na"


def _build_run_log_paths(
    *,
    start_dt: datetime,
    config_path: str,
    weather_year: int | str,
    regions: list[str] | None,
    country: str,
) -> tuple[Path, Path]:
    """Generate unique detail/runtime log paths for a single CLI invocation.

    Logs are grouped under a per-country directory (from the config's
    'country' field) so runs for different countries don't pile up together.
    """
    timestamp = start_dt.strftime("%Y%m%d_%H%M%S_%f")
    pid_tag = os.getpid()
    config_tag = _slugify(Path(config_path).stem)
    year_tag = _slugify(weather_year)
    country_dir = RUN_LOG_DIR / _slugify(country)
    if regions is None:
        region_tag = "all"
    elif len(regions) == 0:
        region_tag = "none"
    else:
        region_tag = "-".join(_slugify(region) for region in regions)
    # Keep filenames manageable when many regions are requested.
    region_tag = region_tag[:80]
    run_base = f"{timestamp}_p{pid_tag}_{config_tag}_y{year_tag}_r{region_tag}"
    detail_log = country_dir / f"{run_base}_detail.log"
    runtime_log = country_dir / f"{run_base}_runtime.log"
    return detail_log, runtime_log


def _relative_to_cwd(path: Path) -> Path:
    """Render an absolute log path relative to the project root when possible."""
    try:
        return Path(path).resolve().relative_to(Path.cwd())
    except ValueError:
        return Path(path)


def _write_latest_log_pointer(pointer_file: Path, target_file: Path) -> None:
    """Write/update a small pointer file to the latest generated run log."""
    pointer_file.parent.mkdir(parents=True, exist_ok=True)
    with open(pointer_file, "w", encoding="utf-8") as fh:
        fh.write(f"Latest run log: {target_file.resolve()}\n")


_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class LiveStatus:
    """Minimal print-based progress reporting for long-running regional jobs.

    Writes with plain str.write()/flush() to the real stderr object captured
    at construction time, before RESources.build() redirects sys.stdout for
    log-capture — so status lines can't be swallowed by that redirect.

    Deliberately avoids any terminal-control library (rich, curses, ...):
    those query/alter tty state (cursor position, size, background refresh
    threads) in ways that can raise SIGTTIN/SIGTTOU and suspend the whole
    process under some terminal/job-control setups (observed under VS
    Code's shell-integration wrapper). A bare "\\r"-overwritten line is safe
    because it's only ever a write(), never an ioctl or a read().
    """

    BAR_WIDTH = 24
    STAGES_PER_PIPELINE = 7

    def __init__(self) -> None:
        self.total = 0
        self.done = 0
        self.failed = 0
        self.current_stage = 0
        self._job_started_at = None
        self._spinner_index = 0
        self._line_open = False
        self._stream = sys.stderr
        self._enabled = self._stream.isatty()

    def _write(self, text: str, *, overwrite: bool = False) -> None:
        prefix = "\r" if overwrite else ""
        # "\x1b[K" erases from the cursor to the end of the (real terminal)
        # line, so leftovers from a longer previous line never survive a
        # shorter one — needed because "\r" alone only rewinds the current
        # row, not any wrapped continuation rows.
        suffix = "\x1b[K" if overwrite else "\n"
        try:
            self._stream.write(prefix + text + suffix)
            self._stream.flush()
        except Exception:
            pass

    def _terminal_width(self) -> int:
        try:
            return shutil.get_terminal_size(fallback=(100, 24)).columns
        except Exception:
            return 100

    def _bar(self, completed: int, total: int) -> str:
        total = max(total, 1)
        filled = int(self.BAR_WIDTH * min(completed, total) / total)
        return "█" * filled + "░" * (self.BAR_WIDTH - filled)

    def _end_open_line(self) -> None:
        if self._line_open:
            self._write("")
            self._line_open = False

    def configure(self, total: int) -> None:
        self.total = total
        self._write(f"RESource: {total} pipeline job(s) to run")

    def start(self, region: str, resource: str) -> None:
        self.current_stage = 0
        self._job_started_at = time.monotonic()
        self._write(f"\n=== [{self.done + 1}/{self.total}] {region} / {resource} ===")

    def update(self, message: str) -> None:
        clean = " ".join(str(message).split())
        stage_match = re.match(r"Step\s+(\d+)", clean)
        if stage_match:
            self.current_stage = min(
                self.STAGES_PER_PIPELINE,
                max(self.current_stage, int(stage_match.group(1))),
            )

        if not self._enabled:
            if clean:
                self._write(f"  {clean}")
            return

        self._spinner_index += 1
        spinner = _SPINNER_FRAMES[self._spinner_index % len(_SPINNER_FRAMES)]
        bar = self._bar(self.current_stage, self.STAGES_PER_PIPELINE)
        elapsed = time.monotonic() - self._job_started_at if self._job_started_at else 0
        prefix = (
            f"  {spinner} [{bar}] {self.current_stage}/{self.STAGES_PER_PIPELINE} steps "
            f"{_hms(elapsed)}  "
        )
        # Leave a 1-column margin so the line never touches the terminal's
        # last column, which some terminals treat as an implicit wrap.
        budget = max(0, self._terminal_width() - len(prefix) - 1)
        line = prefix + clean[:budget]
        self._write(line, overwrite=True)
        self._line_open = True

    def complete(self, region: str, resource: str, *, failed: bool = False) -> None:
        self._end_open_line()
        self.done += 1
        self.failed += int(failed)
        elapsed = time.monotonic() - self._job_started_at if self._job_started_at else 0
        self._job_started_at = None
        result = "FAILED" if failed else "done"
        self._write(f"  -> {region} / {resource} {result} in {_hms(elapsed)}")

    def finish(self, status: str, log_path: Path) -> None:
        self._end_open_line()
        display_path = _relative_to_cwd(log_path)
        self._write(
            f"RESource {status}: {self.done}/{self.total} jobs finished (failed {self.failed})"
        )
        self._write(f"Detailed log: {display_path}")


class LogStream:
    """Convert otherwise-unstructured stdout/stderr writes into log records."""

    def __init__(self, logger: logging.Logger, level: int) -> None:
        self.logger = logger
        self.level = level
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text.replace("\r", "\n")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self.logger.log(self.level, "captured terminal output | %s", line.rstrip())
        return len(text)

    def flush(self) -> None:
        if self._buffer.strip():
            self.logger.log(self.level, "captured terminal output | %s", self._buffer.rstrip())
        self._buffer = ""


def _hms(seconds: float) -> str:
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def _fmt(label: str, value, width: int = 22) -> str:
    return f"  {label:<{width}}: {value}\n"


def _na(value, fmt=str) -> str:
    return fmt(value) if value is not None else "n/a (install psutil)"


def write_runtime_log(
    log_file: Path,
    *,
    config_path: str,
    regions: list,
    weather_year,
    resource_types: list,
    status: str,
    start_dt: datetime,
    end_dt: datetime,
    hw_start: dict,
    hw_end: dict,
    region_log: list,  # list of dicts: region, resource, status, elapsed_s, error
):
    log_file.parent.mkdir(parents=True, exist_ok=True)

    runtime_s = (end_dt - start_dt).total_seconds()

    # Peak RSS: the larger of start/end (proxy; exact peak needs a sampling thread)
    rss_start = hw_start.get("proc_rss_gb")
    rss_end = hw_end.get("proc_rss_gb")
    peak_rss = max(filter(None, [rss_start, rss_end]), default=None)

    sep = "═" * W + "\n"
    thin = "─" * W + "\n"

    block = "\n"
    block += sep
    block += "  RESource Pipeline Run\n"
    block += f"  {start_dt:%Y-%m-%d %H:%M:%S}  →  {end_dt:%Y-%m-%d %H:%M:%S}  "
    block += f"({_hms(runtime_s)})\n"
    block += sep

    # ── Run summary ───────────────────────────────────────────────────────────
    block += _fmt("Status", status)
    block += _fmt("Config", config_path)
    block += _fmt("Weather year", weather_year)
    block += _fmt("Regions", ", ".join(str(r) for r in regions) or "—")
    block += _fmt("Resources", ", ".join(resource_types))
    block += thin

    # ── Per-region results ────────────────────────────────────────────────────
    if region_log:
        block += f"  {'Region':<6}  {'Resource':<8}  {'Status':<8}  {'Time':>10}  Error\n"
        block += f"  {'──────':<6}  {'────────':<8}  {'──────':<8}  {'──────':>10}  ─────\n"
        for entry in region_log:
            err = entry.get("error") or ""
            block += (
                f"  {entry['region']:<6}  {entry['resource']:<8}  "
                f"{entry['status']:<8}  {_hms(entry['elapsed_s']):>10}  {err}\n"
            )
        block += thin

    # ── Hardware ──────────────────────────────────────────────────────────────
    cpu_info = (
        f"{_na(hw_start.get('cpu_logical'))} logical  /  "
        f"{_na(hw_start.get('cpu_physical'))} physical"
    )
    ram_avail_start = _na(hw_start.get("ram_avail_gb"), lambda v: f"{v:.1f} GB")
    ram_avail_end = _na(hw_end.get("ram_avail_gb"), lambda v: f"{v:.1f} GB")

    block += _fmt("CPU", cpu_info)
    block += _fmt("RAM total", _na(hw_start.get("ram_total_gb"), lambda v: f"{v:.1f} GB"))
    block += _fmt("RAM avail", f"{ram_avail_start}  →  {ram_avail_end}")
    block += _fmt(
        "Process RSS",
        f"{_na(rss_start, lambda v: f'{v:.2f} GB')}  →  "
        f"{_na(rss_end, lambda v: f'{v:.2f} GB')}  "
        f"(peak ≈ {_na(peak_rss, lambda v: f'{v:.2f} GB')})",
    )
    block += thin

    # ── Environment ───────────────────────────────────────────────────────────
    block += _fmt("Python", hw_start.get("python", "n/a"))
    block += _fmt("Platform", hw_start.get("platform", "n/a"))
    block += _fmt("psutil", "available" if _PSUTIL else "not installed — hw metrics unavailable")
    block += sep

    block += utils.build_timing_report(runtime_s) + "\n"

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(block)
    _write_latest_log_pointer(LATEST_RUNTIME_LOG, log_file)


# ── Argument parsing ──────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Create the RESource command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="RESource — Renewable Energy Resource Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="Path to YAML configuration file")
    parser.add_argument(
        "--year",
        "-y",
        type=int,
        default=2024,
        metavar="YYYY",
        help="Weather year (overrides 'weather_year' in config)",
    )
    parser.add_argument(
        "--regions",
        "-r",
        nargs="*",
        metavar="CODE",
        help="Region codes to process (default: all in config)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed module-and-line logs in the terminal",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the fully resolved configuration and exit",
    )
    parser.add_argument(
        "--show-overrides",
        action="store_true",
        help="Print inherited source files and overridden paths, then exit",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Resolve and validate configuration without running workflows",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Run clustering and export capacity-budgeted top sites (disabled by default)",
    )
    parser.add_argument(
        "--route",
        action="store_true",
        help="Route cells to the grid after scoring, as set in infrastructure.routing "
        "(also on when infrastructure.routing.enabled is true)",
    )
    return parser


# ── Main ──────────────────────────────────────────────────────────────────────


def main(start_dt: datetime | None = None) -> int:
    """Run configured wind and solar assessments.

    Args:
        start_dt: Optional start timestamp used for runtime reporting.

    Raises:
        SystemExit: If arguments or configuration are invalid.
    """

    if start_dt is None:
        start_dt = datetime.now()

    args = build_parser().parse_args()
    hw_start = hw_snapshot()
    live_status = LiveStatus()
    inspection_mode = args.show_config or args.show_overrides or args.validate_only

    # ── Load config ───────────────────────────────────────────────────────────
    # Resolved before log setup so runs can be grouped by the config's country.
    try:
        config, config_provenance = utils.resolve_config(args.config)
        utils.print_update(message=f"Config loaded: {args.config}")
    except FileNotFoundError:
        print_error(f"✗ Config not found: {args.config}")
        sys.exit(1)
    except Exception as exc:
        print_error(f"✗ Error loading config: {exc}")
        sys.exit(1)

    country = config.get("country", "unknown")
    detail_log_path, runtime_log_path = _build_run_log_paths(
        start_dt=start_dt,
        config_path=args.config,
        weather_year=args.year,
        regions=args.regions,
        country=country,
    )
    detail_log = utils.configure_runtime_logging(
        detail_log_path,
        verbose=args.verbose,
        status_sink=None if args.verbose or inspection_mode else live_status.update,
    )
    _write_latest_log_pointer(LATEST_DETAIL_LOG, detail_log)
    _write_latest_log_pointer(LATEST_RUNTIME_LOG, runtime_log_path)
    logger = logging.getLogger("RESource")
    logger.info(
        "Pipeline invocation: config=%s country=%s year=%s regions=%s",
        args.config,
        country,
        args.year,
        args.regions,
    )

    if "region_mapping" not in config:
        print_error("✗ 'region_mapping' missing from config.")
        sys.exit(1)
    from RESource.lands import missing_local_layers
    from RESource.osm_pbf import validate_osm_config
    from RESource.routing_step import routing_settings

    region_configs = {
        code: utils.resolve_region_config(config, code)[0] for code in config["region_mapping"]
    }
    missing_files = []
    for code in args.regions or region_configs:
        try:
            region_config = region_configs.get(code, config)
            osm_cfg = (region_config.get("infrastructure") or {}).get("OSM", {})
            validate_osm_config(osm_cfg)
            if osm_cfg.get("source") == "pbf" and not Path(osm_cfg["pbf_path"]).is_file():
                missing_files.append(
                    f"infrastructure.OSM.pbf_path not found: {osm_cfg['pbf_path']}"
                )
            routing_settings(region_config, force=args.route)
            if args.validate_only:
                missing_files += [
                    f"custom_land_layers '{name}' not found: {path}"
                    for name, path in missing_local_layers(region_config)
                ]
        except ValueError as exc:
            print_error(f"✗ {code}: {exc}")
            sys.exit(f"✗ {code}: {exc}")  # stderr and exit code 1; print_error only logs here
    if missing_files:
        missing_files = list(dict.fromkeys(missing_files))  # regions often share a file
        for message in missing_files:
            print_error(f"✗ {message}")
        # print_error writes only to the log once logging is configured.
        print("Configuration not ready to run:", *missing_files, sep="\n  ", file=sys.stderr)
        sys.exit(1)

    if args.show_config:
        if args.regions and len(args.regions) == 1:  # one region: show what its run would use
            config = region_configs.get(args.regions[0], config)
        print(yaml.safe_dump(config, sort_keys=False), end="")
    if args.show_overrides:
        print(yaml.safe_dump(config_provenance, sort_keys=False), end="")
    if args.validate_only:
        print(f"Configuration valid: {Path(args.config).resolve()}")
    if args.show_config or args.show_overrides or args.validate_only:
        return 0

    available_regions = list(config["region_mapping"].keys())

    # ── Resolve weather year ──────────────────────────────────────────────────
    weather_year = args.year or config.get("weather_year")
    if weather_year is None:
        print_error("✗ No weather year specified.")
        print_hint("  Pass --year YYYY or add 'weather_year: YYYY' to your config.")
        sys.exit(1)
    weather_year = int(weather_year)

    # ── Resolve regions ───────────────────────────────────────────────────────
    if args.regions is None:
        regions = available_regions
    else:
        invalid = [r for r in args.regions if r not in available_regions]
        if invalid:
            print_error(f"✗ Unknown region(s): {invalid}")
            print_warning(f"  Available: {available_regions}")
            sys.exit(1)
        regions = args.regions

    # ── Pipeline loop ─────────────────────────────────────────────────────────
    resource_types = ["wind", "solar"]
    region_log = []
    live_status.configure(len(regions) * len(resource_types))
    utils.reset_timings()

    for region in regions:
        region_store_path = None
        for resource_type in resource_types:
            live_status.start(region, resource_type)
            logger.info("Starting job region=%s resource=%s", region, resource_type)
            t0 = datetime.now()
            builder = None
            # Routing reads both technologies' cells, so it runs once, after the last one.
            is_last = resource_type == resource_types[-1]
            route = (args.route or None) if is_last else False
            utils.set_timing_context(f"{region}/{resource_type}")
            try:
                capture_context = redirect_stdout(LogStream(logger, logging.INFO))
                error_context = redirect_stderr(LogStream(logger, logging.WARNING))
                with capture_context, error_context:
                    builder = RES.RESources_builder(
                        config_file_path=args.config,
                        region_short_code=region,
                        resource_type=resource_type,
                        weather_year=weather_year,
                    )
                    builder.build(
                        select_top_sites=args.cluster,
                        make_clusters=args.cluster,
                        clean_store=False,
                        route=route,
                    )
                region_store_path = builder.store
                elapsed = (datetime.now() - t0).total_seconds()
                region_log.append(
                    {
                        "region": region,
                        "resource": resource_type,
                        "status": "ok",
                        "elapsed_s": elapsed,
                        "error": None,
                    }
                )
                logger.info(
                    "Completed job region=%s resource=%s elapsed=%s",
                    region,
                    resource_type,
                    _hms(elapsed),
                )
                live_status.complete(region, resource_type)

            except Exception as exc:
                elapsed = (datetime.now() - t0).total_seconds()
                region_log.append(
                    {
                        "region": region,
                        "resource": resource_type,
                        "status": "failed",
                        "elapsed_s": elapsed,
                        "error": str(exc),
                    }
                )
                logger.exception("Job failed region=%s resource=%s", region, resource_type)
                live_status.complete(region, resource_type, failed=True)
            finally:
                utils.end_step()
                utils.record_timing("Total job", (datetime.now() - t0).total_seconds())
                utils.set_timing_context("")
                builder = None
                cleanup = utils.release_process_memory()
                logger.info(
                    "Post-job memory cleanup region=%s resource=%s collected=%s",
                    region,
                    resource_type,
                    cleanup["unreachable_objects_collected"],
                )

        # Sub-national capacity rollup, once per region after both resource
        # types have built — best-effort: logs and skips regions/configs that
        # don't resolve a usable admin-unit tag rather than failing the run.
        if region_store_path is not None:
            try:
                build_region_aggregated_capacity(
                    store_path=region_store_path,
                    config=region_configs[region],
                    region_short_code=region,
                )
            except Exception:
                logger.exception("Failed to build aggregated/capacity for region=%s", region)

    # ── Write log ─────────────────────────────────────────────────────────────
    end_dt = datetime.now()
    hw_end = hw_snapshot()
    any_fail = any(e["status"] != "ok" for e in region_log)
    status = "PARTIAL" if any_fail else "SUCCESS"

    logger.info("\n%s", utils.build_timing_report((end_dt - start_dt).total_seconds()))
    live_status.finish(status, detail_log)
    live_status.update(f"Runtime summary: {_relative_to_cwd(runtime_log_path)}")

    write_runtime_log(
        runtime_log_path,
        config_path=args.config,
        regions=regions,
        weather_year=weather_year,
        resource_types=resource_types,
        status=status,
        start_dt=start_dt,
        end_dt=end_dt,
        hw_start=hw_start,
        hw_end=hw_end,
        region_log=region_log,
    )
    return 1 if any_fail else 0


# ── Entry point ───────────────────────────────────────────────────────────────


def entrypoint() -> None:
    """Run the CLI with logging and consistent process exit codes."""
    _start_dt = datetime.now()
    _, fallback_runtime_log = _build_run_log_paths(
        start_dt=_start_dt,
        config_path="unknown",
        weather_year="unknown",
        regions=[],
        country="unknown",
    )
    try:
        exit_code = main(_start_dt)
        if exit_code:
            sys.exit(exit_code)
    except KeyboardInterrupt:
        print_warning("\n  Interrupted (Ctrl+C)")
        write_runtime_log(
            fallback_runtime_log,
            config_path="unknown",
            regions=[],
            weather_year="unknown",
            resource_types=[],
            status="INTERRUPTED",
            start_dt=_start_dt,
            end_dt=datetime.now(),
            hw_start=hw_snapshot(),
            hw_end={},
            region_log=[],
        )
        sys.exit(130)
    except Exception as exc:
        print_error(f"  Unexpected error: {exc}")
        write_runtime_log(
            fallback_runtime_log,
            config_path="unknown",
            regions=[],
            weather_year="unknown",
            resource_types=[],
            status=f"FAILED: {exc}",
            start_dt=_start_dt,
            end_dt=datetime.now(),
            hw_start=hw_snapshot(),
            hw_end={},
            region_log=[],
        )
        sys.exit(1)


if __name__ == "__main__":
    entrypoint()
