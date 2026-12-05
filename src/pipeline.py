import argparse
import json
import time

import pandas as pd

from . import config
from .download import download
from .features import build_features, load_bank_rate
from .geography import attach_geography, build_geography, build_postcodes, load_deprivation
from .ppd import clean_ppd, read_ppd
from .quality import missing_rates, run_checks, write_report


def prepare_reference():
    raw = config.RAW
    download(config.ONSPD_URL, raw / config.ONSPD_ZIP)
    download(config.IMD_EN_URL, raw / config.IMD_EN_FILE)
    download(config.WIMD_URL, raw / config.WIMD_FILE)
    download(config.BANK_RATE_URL, raw / config.BANK_RATE_FILE)

    config.INTERIM.mkdir(parents=True, exist_ok=True)
    geo_path = config.INTERIM / "geography.parquet"
    stats_path = config.INTERIM / "geography_stats.json"
    if geo_path.exists() and stats_path.exists():
        geo = pd.read_parquet(geo_path)
        stats = json.loads(stats_path.read_text())
    else:
        print("building postcode geography from ONSPD")
        postcodes = build_postcodes(raw / config.ONSPD_ZIP)
        deprivation = load_deprivation(raw / config.IMD_EN_FILE, raw / config.WIMD_FILE)
        geo, stats = build_geography(postcodes, deprivation)
        geo.to_parquet(geo_path, index=False)
        stats_path.write_text(json.dumps(stats, indent=2))

    rates = load_bank_rate(raw / config.BANK_RATE_FILE)
    return geo, stats, rates


def process_year(year, geo, rates, keep_raw):
    csv_path = config.RAW / f"pp-{year}.csv"
    download(config.PPD_URL.format(year=year), csv_path)

    sales, steps = clean_ppd(read_ppd(csv_path))
    sales, geo_stats = attach_geography(sales, geo)
    sales = build_features(sales, rates)

    out_dir = config.SALES_DIR / f"year={year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sales.drop(columns="year").to_parquet(out_dir / "part-0.parquet", index=False)

    info = {
        "steps": steps,
        "geography": geo_stats,
        "final": len(sales),
        "checks": run_checks(sales, year),
        "missing": missing_rates(sales),
    }
    if not keep_raw:
        csv_path.unlink()
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the cleaned Price Paid modelling dataset.")
    parser.add_argument("--years", type=int, nargs="*", default=config.YEARS)
    parser.add_argument("--keep-raw", action="store_true", help="keep the yearly CSVs after processing")
    args = parser.parse_args(argv)

    geo, geo_stats, rates = prepare_reference()
    years = {}
    for year in args.years:
        start = time.time()
        years[year] = process_year(year, geo, rates, args.keep_raw)
        failed = [c["check"] for c in years[year]["checks"] if not c["passed"]]
        print(f"{year}: {years[year]['final']:,} rows in {time.time() - start:.0f}s"
              + (f"  FAILED: {failed}" if failed else ""))

    raw_rows = sum(y["steps"]["raw"] for y in years.values())
    cleaned = sum(y["steps"]["after_upper_price"] for y in years.values())
    final = sum(y["final"] for y in years.values())
    summary = {
        "years": years,
        "geography": geo_stats,
        "bank_rate": {"rows": len(rates), "first": str(rates["date"].min().date()),
                      "last": str(rates["date"].max().date())},
        "totals": {"raw": raw_rows, "final": final, "geo_match_rate": final / cleaned},
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "data_quality.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(config.REPORTS / "data_quality.md", summary)

    if summary["totals"]["geo_match_rate"] < config.MIN_GEO_MATCH_RATE:
        raise SystemExit(f"postcode match rate {summary['totals']['geo_match_rate']:.2%} is below threshold")
    print(f"done: {final:,} rows from {raw_rows:,} raw, report in reports/data_quality.md")


if __name__ == "__main__":
    main()
