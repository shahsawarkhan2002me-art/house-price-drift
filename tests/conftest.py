import pandas as pd
import pytest

# synthetic rows in the raw Price Paid layout (no header, 16 columns); addresses are made up
ROWS = [
    ("{A1}", 250000, "2021-03-15 00:00", "AB1 2CD", "D", "N", "F", "12", "", "HIGH ST", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A2}", 180000, "2021-06-01 00:00", "ab1  2cd", "F", "Y", "L", "3", "FLAT 1", "LOW RD", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A3}", 300000, "2021-07-20 00:00", "EF3 4GH", "S", "N", "F", "7", "", "MILL LN", "", "TOWN", "DIST", "CNTY", "B", "A"),
    ("{A4}", 400000, "2021-08-02 00:00", "EF3 4GH", "O", "N", "F", "9", "", "MILL LN", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A5}", 5000, "2021-09-09 00:00", "EF3 4GH", "T", "N", "F", "11", "", "MILL LN", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A6}", 220000, "2021-10-10 00:00", "", "T", "N", "F", "2", "", "NEW ST", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A1}", 250000, "2021-03-15 00:00", "AB1 2CD", "D", "N", "F", "12", "", "HIGH ST", "", "TOWN", "DIST", "CNTY", "A", "A"),
    ("{A7}", 260000, "2021-11-11 00:00", "ZZ9 9ZZ", "S", "N", "U", "4", "", "OAK AVE", "", "TOWN", "DIST", "CNTY", "A", "A"),
]


@pytest.fixture
def ppd_csv(tmp_path):
    path = tmp_path / "pp-2021.csv"
    lines = [",".join(f'"{v}"' for v in row) for row in ROWS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def geo():
    return pd.DataFrame({
        "postcode": pd.array(["AB1 2CD", "EF3 4GH", "XY1 1XY"], dtype="string"),
        "country_code": ["E92000001", "W92000004", "E92000001"],
        "region_code": ["E12000007", "W99999999", "E12000007"],
        "lad_code": ["E09000001", "W06000015", "E09000002"],
        "lsoa11": ["E01000001", "W01000001", "E01000002"],
        "lat": [51.5, 51.48, float("nan")],
        "lon": [-0.1, -3.18, float("nan")],
        "nation": ["England", "Wales", "England"],
        "region_name": ["London", "Wales", "London"],
        "lad_name": ["City of London", "Cardiff", "Barking and Dagenham"],
        "imd_rank": pd.array([30000, 500, pd.NA], dtype="Int64"),
        "imd_decile": pd.array([10, 3, pd.NA], dtype="Int64"),
    })


@pytest.fixture
def rates():
    return pd.DataFrame({
        "date": pd.to_datetime(["2020-03-11", "2020-03-19", "2021-12-16", "2022-02-03"]),
        "bank_rate": [0.25, 0.10, 0.25, 0.50],
    })
