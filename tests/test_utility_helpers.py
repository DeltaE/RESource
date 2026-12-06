"""Small helpers in ``RESource.utility`` that shape identifiers and files."""

from __future__ import annotations

import pandas as pd
import pytest

from RESource import utility as utils


def test_assign_cell_id_drops_duplicate_pieces_keeping_first() -> None:
    """Pinned (see tests/README.md): two rows with the same region and x, y share an ID.

    Toy: two 'Alberni Clayoquot' pieces at (-125.0, 49.25) with areas 3 and 5.
    Only the first survives, so the 5 km2 piece is lost.
    """
    cells = pd.DataFrame(
        {
            "Region": ["Alberni Clayoquot"] * 2,
            "x": [-125.0, -125.0],
            "y": [49.25] * 2,
            "area": [3, 5],
        }
    )
    out = utils.assign_cell_id(cells, "Region")
    assert list(out.index) == ["AlberniClayoquot_-125.0_49.25"]
    assert out["area"].tolist() == [3]


def test_assign_cell_id_requires_columns() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        utils.assign_cell_id(pd.DataFrame({"x": [0], "y": [0]}), "Region")
    with pytest.raises(ValueError, match="'x' and 'y'"):
        utils.assign_cell_id(pd.DataFrame({"Region": ["A"]}), "Region")


def test_regional_ids_number_sites_within_each_region() -> None:
    """Toy: regions [A, B, A] give site IDs A_1, A_2, B_1."""
    df = pd.DataFrame({"Region": ["A", "B", "A"], "v": [1, 2, 3]})
    out = utils.assign_regional_cell_ids(df, "Region", "site")
    assert sorted(out.index) == ["A_1", "A_2", "B_1"]
    assert out.loc["A_2", "v"] == 3


def test_regional_ids_single_region_is_unchanged() -> None:
    """Pinned: with one region the frame is returned without IDs."""
    df = pd.DataFrame({"Region": ["A", "A"]})
    assert utils.assign_regional_cell_ids(df, "Region", "site") is df


def test_get_available_column_returns_first_match() -> None:
    df = pd.DataFrame(columns=["lon", "longitude"])
    assert utils.get_available_column(df, ["x", "longitude", "lon"]) == "longitude"
    assert utils.get_available_column(df, ["x"]) is None


def test_ensure_path_creates_dir_or_parent(tmp_path) -> None:
    folder = utils.ensure_path(tmp_path / "a/b")
    file_ = utils.ensure_path(str(tmp_path / "c/d.csv"), is_file=True)
    assert folder.is_dir()
    assert file_.parent.is_dir() and not file_.exists()


def test_pickle_and_json_round_trip(tmp_path) -> None:
    data = {"solar": 0.8, "regions": ["BC", "AB"]}
    utils.dict_to_pickle(data, tmp_path / "d.pkl")
    assert utils.pickle_to_dict(tmp_path / "d.pkl") == data
    utils.save_dict_datafile(data, tmp_path / "d.json")
    assert utils.load_dict_datafile(tmp_path / "d.json") == data


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(5, "00h 00m 05s"), (65.4, "00h 01m 05s"), (3725, "01h 02m 05s"), (59.6, "00h 01m 00s")],
)
def test_format_duration(seconds, expected) -> None:
    """Rounded to whole seconds: 59.6 s shows as one minute."""
    assert utils.format_duration(seconds) == expected
