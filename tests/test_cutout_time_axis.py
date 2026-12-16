"""Tests for the check that a cached ERA5 cutout matches the region's UTC window."""

import pandas as pd
import pytest

from RESource.era5_cutout import check_cutout_time_axis


def hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h")


def test_matching_window_passes():
    # Etc/GMT-2 (UTC+2): local 2025 = 2024-12-31 22:00 .. 2025-12-31 21:00 UTC.
    times = hours("2024-12-31 22:00", "2025-12-31 21:00")
    assert len(times) == 8760
    check_cutout_time_axis(times, "2024-12-31 22:00:00", "2025-12-31 21:00:00")


def test_window_for_other_time_zone_is_rejected():
    # The stale WB6 cutouts were built for local midnight at UTC-7.
    times = hours("2025-01-01 07:00", "2026-01-01 06:00")
    with pytest.raises(ValueError, match="different time window"):
        check_cutout_time_axis(
            times, "2024-12-31 22:00:00", "2025-12-31 21:00:00", path="AL_2025.nc"
        )


def test_truncated_window_is_rejected():
    times = hours("2024-12-31 22:00", "2025-06-30 21:00")
    with pytest.raises(ValueError):
        check_cutout_time_axis(times, "2024-12-31 22:00:00", "2025-12-31 21:00:00")


def test_empty_axis_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        check_cutout_time_axis([], "2024-12-31 22:00:00", "2025-12-31 21:00:00")
