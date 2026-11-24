#!/usr/bin/env python3
"""Create Ottawa commuting and income rasters for census years."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from create_ottawa_population_layer import (
    CENSUS_SPECS,
    IDRISI_REFERENCE_SYSTEM,
    NODATA,
    TARGET_CRS,
    rasterize_polygons,
    read_idrisi_metadata,
    remove_if_allowed,
    write_idrisi_real,
    write_optional_geotiff,
)


YEAR = 2011
NHS_PATH = Path(
    "data/census/2011/nhs_census/99-004-XWE2011001-401-ONT.csv"
)
DA_BOUNDARY_PATH = Path("data/census/2011/da_boundaries/gda_000a11a_e.shp")
POPULATION_DA_PATH = Path(
    "outputs/ottawa_population/2011/ottawa_population_2011_da.gpkg"
)
LAND_USE_METADATA_PATH = Path("data/LU Ottawa rst/LU2020 Ottawa_b1.rdc")


METRIC_DEFINITIONS = {
    "commute_workers_total": (
        "Mode of transportation",
        "Total employed population aged 15 years and over with a usual place of work or no fixed workplace address by mode of transportation",
        "count",
    ),
    "commute_car_driver": (
        "Mode of transportation",
        "Car, truck or van - as a driver",
        "count",
    ),
    "commute_car_passenger": (
        "Mode of transportation",
        "Car, truck or van - as a passenger",
        "count",
    ),
    "commute_public_transit": (
        "Mode of transportation",
        "Public transit",
        "count",
    ),
    "commute_walked": ("Mode of transportation", "Walked", "count"),
    "commute_bicycle": ("Mode of transportation", "Bicycle", "count"),
    "commute_other": ("Mode of transportation", "Other methods", "count"),
    "median_commute_duration_minutes": (
        "Median commuting duration",
        "Median commuting duration",
        "value",
    ),
    "income_population_15_plus": (
        "Income of individuals in 2010",
        "Total income in 2010 of population aged 15 years and over",
        "count",
    ),
    "median_income": (
        "Income of individuals in 2010",
        "Median income ($)",
        "value",
    ),
    "average_income": (
        "Income of individuals in 2010",
        "Average income ($)",
        "value",
    ),
    "median_after_tax_income": (
        "Income of individuals in 2010",
        "Median after-tax income ($)",
        "value",
    ),
    "average_after_tax_income": (
        "Income of individuals in 2010",
        "Average after-tax income ($)",
        "value",
    ),
    "low_income_population": (
        "Income of individuals in 2010",
        "Population in private households for income status",
        "count",
    ),
    "low_income_count": (
        "Income of individuals in 2010",
        "In low income in 2010 based on after-tax low-income measure (LIM-AT)",
        "count",
    ),
}

COUNT_METRICS = {
    name for name, definition in METRIC_DEFINITIONS.items() if definition[2] == "count"
}

OUTPUT_METRICS = {
    "commute_workers_total": "count",
    "commute_car_driver_share": "share",
    "commute_car_passenger_share": "share",
    "commute_public_transit_share": "share",
    "commute_walked_share": "share",
    "commute_bicycle_share": "share",
    "commute_other_share": "share",
    "median_commute_duration_minutes": "value",
    "median_income": "value",
    "average_income": "value",
    "median_after_tax_income": "value",
    "average_after_tax_income": "value",
    "low_income_share": "share",
}

IVT_METRIC_CODES = {
    2001: {
        "commute_workers_total": 1250,
        "commute_car_driver": 1252,
        "commute_car_passenger": 1253,
        "commute_public_transit": 1254,
        "commute_walked": 1255,
        "commute_bicycle": 1256,
        "commute_other": 1259,
        "income_population_15_plus": 1395,
        "average_income": 1398,
        "median_income": 1399,
        "low_income_share_pct": 1446,
    },
    2006: {
        "commute_workers_total": 1100,
        "commute_car_driver": 1101,
        "commute_car_passenger": 1102,
        "commute_public_transit": 1103,
        "commute_walked": 1104,
        "commute_bicycle": 1105,
        "commute_other": 1108,
        "income_population_15_plus": 1564,
        "average_income": 1584,
        "median_income": 1583,
        "median_after_tax_income": 1648,
        "average_after_tax_income": 1649,
    },
}

CSV_METRIC_LABELS = {
    2016: {
        "commute_workers_total": "Total - Main mode of commuting for the employed labour force aged 15 years and over in private households with a usual place of work or no fixed workplace address - 25% sample data",
        "commute_car_driver": "Car, truck, van - as a driver",
        "commute_car_passenger": "Car, truck, van - as a passenger",
        "commute_public_transit": "Public transit",
        "commute_walked": "Walked",
        "commute_bicycle": "Bicycle",
        "commute_other": "Other method",
        "income_population_15_plus": "Number of total income recipients aged 15 years and over in private households - 100% data",
        "median_income": "Median total income in 2015 among recipients ($)",
        "average_income": "Average total income in 2015 among recipients ($)",
        "median_after_tax_income": "Median after-tax income in 2015 among recipients ($)",
        "average_after_tax_income": "Average after-tax income in 2015 among recipients ($)",
        "low_income_population": "Total - Low-income status in 2015 for the population in private households to whom low-income concepts are applicable - 100% data",
        "low_income_count": "In low income based on the Low-income measure, after tax (LIM-AT)",
    },
    2021: {
        "commute_workers_total": "Total - Main mode of commuting for the employed labour force aged 15 years and over with a usual place of work or no fixed workplace address - 25% sample data",
        "commute_car_driver": "Car, truck or van - as a driver",
        "commute_car_passenger": "Car, truck or van - as a passenger",
        "commute_public_transit": "Public transit",
        "commute_walked": "Walked",
        "commute_bicycle": "Bicycle",
        "commute_other": "Other method",
        "income_population_15_plus": "Number of total income recipients aged 15 years and over in private households in 2020 - 100% data",
        "median_income": "Median total income in 2020 among recipients ($)",
        "average_income": "Average total income in 2020 among recipients ($)",
        "median_after_tax_income": "Median after-tax income in 2020 among recipients ($)",
        "average_after_tax_income": "Average after-tax income in 2020 among recipients ($)",
        "low_income_population": "Total - LIM low-income status in 2020 for the population in private households - 100% data",
        "low_income_count": "In low income based on the Low-income measure, after tax (LIM-AT)",
    },
}

# Census suppression is represented by zero for these income summaries. Zero is
# not a usable income statistic for the socioeconomic layers, so preserve it as
# NoData in the DA GeoPackages and all derived rasters.
INCOME_VALUE_METRICS = {"median_income", "average_income"}
SHARE_METRICS = {
    "commute_car_driver_share",
    "commute_car_passenger_share",
    "commute_public_transit_share",
    "commute_walked_share",
    "commute_bicycle_share",
    "commute_other_share",
    "low_income_share",
}

CSV_CONFIG = {
    2016: {
        "path": Path(
            "data/census/2016/census/98-401-X2016044_ONTARIO_English_CSV_data.csv"
        ),
        "encoding": "utf-8-sig",
        "dauid_column": "GEO_CODE (POR)",
        "characteristic_column": "DIM: Profile of Dissemination Areas (2247)",
        "value_column": "Dim: Sex (3): Member ID: [1]: Total - Sex",
    },
    2021: {
        "path": Path(
            "data/census/2021/census/98-401-X2021006_English_CSV_data_Ontario.csv"
        ),
        "encoding": "cp1252",
        "dauid_column": "ALT_GEO_CODE",
        "characteristic_column": "CHARACTERISTIC_NAME",
        "value_column": "C1_COUNT_TOTAL",
    },
}


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=project_dir,
        help="Project root containing data/ and outputs/.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing commuting and income outputs.",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2011],
        help="Census years to process (available: 2001, 2006, 2011, 2016, 2021).",
    )
    return parser.parse_args()


def normalize_text(value: str | None) -> str:
    return "" if value is None else value.strip()


def normalize_ctuid(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    try:
        return f"{float(text):.2f}"
    except ValueError:
        return text


def parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip().replace(",", "")
    if not value or value in {"...", "..", "x", "X", "F", "-"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def extract_nhs_metrics(path: Path) -> pd.DataFrame:
    """Extract selected NHS values at the census-tract level."""
    lookup = {
        (topic, characteristic): (name, kind)
        for name, (topic, characteristic, kind) in METRIC_DEFINITIONS.items()
    }
    records: dict[str, dict[str, float | None]] = {}
    with path.open("r", encoding="cp1252", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            ctuid = normalize_ctuid(row.get("Geo_Code"))
            if ctuid is None or not ctuid.startswith("505"):
                continue
            key = (normalize_text(row.get("Topic")), normalize_text(row.get("Characteristic")))
            definition = lookup.get(key)
            if definition is None:
                continue
            metric_name, _ = definition
            record = records.setdefault(ctuid, {})
            record[metric_name] = parse_number(row.get("Total"))

    metrics = pd.DataFrame.from_dict(records, orient="index")
    metrics.index.name = "CTUID"
    metrics = metrics.reset_index()
    if metrics.empty:
        raise ValueError(f"No Ottawa NHS tract metrics were found in {path}")
    return metrics


def load_da_crosswalk(project_dir: Path) -> gpd.GeoDataFrame:
    boundary_path = project_dir / DA_BOUNDARY_PATH
    population_path = project_dir / POPULATION_DA_PATH
    if not boundary_path.exists():
        raise FileNotFoundError(boundary_path)
    if not population_path.exists():
        raise FileNotFoundError(
            f"{population_path} is required. Run the population pipeline for 2011 first."
        )

    da = gpd.read_file(boundary_path)
    da["DAUID"] = da["DAUID"].astype(str).str.strip()
    da = da[da["DAUID"].str.startswith("3506")].copy()
    da["CTUID"] = da["CTUID"].map(normalize_ctuid)
    da = da[["DAUID", "CTUID", "geometry"]]

    population = gpd.read_file(population_path)[["DAUID", "population_2011"]]
    population["DAUID"] = population["DAUID"].astype(str).str.strip()
    da = da.merge(population, on="DAUID", how="left", validate="one_to_one")
    if da["CTUID"].isna().any():
        raise ValueError("Some Ottawa DA boundaries do not have a 2011 CTUID.")
    if da["population_2011"].isna().any():
        raise ValueError("Some Ottawa DAs do not have 2011 population values.")
    return da.to_crs(TARGET_CRS)


def add_da_metrics(da: gpd.GeoDataFrame, ct_metrics: pd.DataFrame) -> gpd.GeoDataFrame:
    da = da.merge(ct_metrics, on="CTUID", how="left", validate="many_to_one")
    ct_population = da.groupby("CTUID")["population_2011"].transform("sum")
    da["ct_population_share"] = da["population_2011"] / ct_population.replace(0, np.nan)

    for metric in COUNT_METRICS:
        da[metric] = da[metric] * da["ct_population_share"]

    for mode in (
        "car_driver",
        "car_passenger",
        "public_transit",
        "walked",
        "bicycle",
        "other",
    ):
        da[f"commute_{mode}_share"] = (
            da[f"commute_{mode}"] / da["commute_workers_total"].replace(0, np.nan)
        )
    da["low_income_share"] = (
        da["low_income_count"] / da["low_income_population"].replace(0, np.nan)
    )
    da = clean_income_values(da)
    da = clean_share_values(da)
    da["area_km2"] = da.geometry.area / 1_000_000
    return da


def clean_income_values(da: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Convert suppressed zero income summaries to missing values."""
    for metric in INCOME_VALUE_METRICS:
        if metric in da:
            values = pd.to_numeric(da[metric], errors="coerce")
            da[metric] = values.mask(values <= 0)
    return da


def clean_share_values(da: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Convert impossible shares outside the closed unit interval to NoData."""
    for metric in SHARE_METRICS:
        if metric in da:
            values = pd.to_numeric(da[metric], errors="coerce")
            da[metric] = values.mask((values < 0) | (values > 1))
    return da


def write_metric_raster(
    da: gpd.GeoDataFrame,
    metric_name: str,
    metric_kind: str,
    output_dir: Path,
    grid: dict[str, float | int],
    overwrite: bool,
    year: int = YEAR,
) -> dict[str, object]:
    values = pd.to_numeric(da[metric_name], errors="coerce").to_numpy(dtype="float32")
    if metric_kind == "count":
        values = values / da["area_km2"].replace(0, np.nan).to_numpy(dtype="float32")
    values = np.where(np.isfinite(values), values, NODATA).astype("float32")

    raster = rasterize_polygons(
        np.asarray(da.geometry.to_numpy(), dtype=object),
        values,
        width=int(grid["width"]),
        height=int(grid["height"]),
        resolution=float(grid["resolution"]),
        min_x=float(grid["min_x"]),
        max_y=float(grid["max_y"]),
        fill=NODATA,
    )
    if metric_kind == "count":
        raster = np.where(
            raster == NODATA,
            NODATA,
            raster * float(grid["cell_area_km2"]),
        ).astype("float32")

    stem = f"ottawa_{metric_name}_{year}"
    rst_path = output_dir / f"{stem}.rst"
    rdc_path = output_dir / f"{stem}.rdc"
    tif_path = output_dir / f"{stem}.tif"
    for path in (rst_path, rdc_path, tif_path):
        remove_if_allowed(path, overwrite)

    valid = raster[raster != NODATA]
    if valid.size == 0:
        raise ValueError(f"No valid values available for {metric_name}.")
    write_idrisi_real(
        raster,
        rst_path,
        rdc_path,
        width=int(grid["width"]),
        height=int(grid["height"]),
        resolution=float(grid["resolution"]),
        min_x=float(grid["min_x"]),
        max_x=float(grid["max_x"]),
        min_y=float(grid["min_y"]),
        max_y=float(grid["max_y"]),
        title=f"{year} Ottawa {metric_name}",
        display_min=float(valid.min()),
        display_max=float(valid.max()),
    )
    geotiff_written = write_optional_geotiff(
        tif_path,
        raster,
        width=int(grid["width"]),
        height=int(grid["height"]),
        resolution=float(grid["resolution"]),
        min_x=float(grid["min_x"]),
        max_y=float(grid["max_y"]),
    )

    result: dict[str, object] = {
        "idrisi_rst": str(rst_path),
        "idrisi_rdc": str(rdc_path),
        "valid_cell_count": int(valid.size),
        "min": float(valid.min()),
        "max": float(valid.max()),
    }
    if geotiff_written:
        result["geotiff"] = str(tif_path)
    if metric_kind == "count":
        expected = float(da[metric_name].sum(skipna=True))
        actual = float(valid.sum())
        difference_pct = 100 * (actual - expected) / expected if expected else 0.0
        result.update(
            {
                "expected_da_total": expected,
                "raster_total": actual,
                "difference_pct": difference_pct,
            }
        )
    return result


def generate_year(project_dir: Path, overwrite: bool) -> None:
    nhs_path = project_dir / NHS_PATH
    land_use_metadata_path = project_dir / LAND_USE_METADATA_PATH
    if not nhs_path.exists():
        raise FileNotFoundError(nhs_path)
    if not land_use_metadata_path.exists():
        raise FileNotFoundError(land_use_metadata_path)

    print(f"Extracting 2011 NHS commuting and income metrics from {nhs_path}")
    ct_metrics = extract_nhs_metrics(nhs_path)
    da = load_da_crosswalk(project_dir)
    da = add_da_metrics(da, ct_metrics)
    missing_ct = int(da["commute_workers_total"].isna().sum())
    if missing_ct:
        print(
            f"Warning: {missing_ct} Ottawa DAs have missing NHS commuting/income values; "
            "their affected raster cells will be NODATA."
        )

    grid_metadata = read_idrisi_metadata(land_use_metadata_path)
    grid = {
        "width": int(grid_metadata["columns"]),
        "height": int(grid_metadata["rows"]),
        "resolution": float(grid_metadata["resolution"]),
        "min_x": float(grid_metadata["min. x"]),
        "max_x": float(grid_metadata["max. x"]),
        "min_y": float(grid_metadata["min. y"]),
        "max_y": float(grid_metadata["max. y"]),
    }
    grid["cell_area_km2"] = grid["resolution"] * grid["resolution"] / 1_000_000

    output_dir = project_dir / "outputs" / "ottawa_commuting_income" / str(YEAR)
    output_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = output_dir / f"ottawa_commuting_income_{YEAR}_da.gpkg"
    summary_path = output_dir / f"ottawa_commuting_income_{YEAR}_summary.json"
    remove_if_allowed(gpkg_path, overwrite)
    remove_if_allowed(summary_path, overwrite)

    raster_summary = {}
    for metric_name, metric_kind in OUTPUT_METRICS.items():
        raster_summary[metric_name] = write_metric_raster(
            da,
            metric_name,
            metric_kind,
            output_dir,
            grid,
            overwrite,
        )

    da.to_file(
        gpkg_path,
        layer=f"ottawa_commuting_income_{YEAR}_da",
        driver="GPKG",
    )
    summary = {
        "census_year": YEAR,
        "source_nhs_file": str(nhs_path),
        "source_da_boundary_file": str(project_dir / DA_BOUNDARY_PATH),
        "source_population_da_file": str(project_dir / POPULATION_DA_PATH),
        "land_use_grid_metadata": str(land_use_metadata_path),
        "target_crs": TARGET_CRS,
        "idrisi_reference_system": IDRISI_REFERENCE_SYSTEM,
        "width": grid["width"],
        "height": grid["height"],
        "resolution_m": grid["resolution"],
        "cell_area_km2": grid["cell_area_km2"],
        "nhs_ct_count": int(len(ct_metrics)),
        "ottawa_da_count": int(len(da)),
        "matched_ct_count": int(
            da.loc[da["CTUID"].isin(set(ct_metrics["CTUID"])), "CTUID"].nunique()
        ),
        "crosswalk": "2011 DA boundary CTUID joined to NHS Geo_Code; no spatial approximation",
        "count_allocation": "NHS tract counts allocated to DAs using each DA's share of 2011 population within its tract",
        "value_allocation": "Tract-level median, average, and duration values assigned to DAs within the same tract",
        "data_quality": {
            "low_income_share_denominator": "Population in private households for income status, matching the 2011 low-income universe",
            "suppressed_income_values": "Non-positive median_income and average_income values are written as NoData",
            "commuting_comparability": "2011 commuting layers are not directly comparable with 2021 because of COVID-era work-from-home effects",
        },
        "raster_metrics": raster_summary,
        "da_geopackage": str(gpkg_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Created 2011 commuting and income layers: {output_dir}")


def extract_ivt_direct_metrics(year: int, path: Path) -> pd.DataFrame:
    """Extract selected commuting and income values from a DA-level IVT file."""
    try:
        import pyivt
    except ImportError as exc:
        raise RuntimeError(
            "IVT processing requires pyivt and pyarrow. Install them with "
            "'.venv/bin/python -m pip install pyivt pyarrow'."
        ) from exc

    ivt = pyivt.open(path)
    member_tables = ivt.to_member_tables()
    profile_dimension = next(
        key
        for key, table in member_tables.items()
        if "label_en" in table.column_names
        and table.to_pandas()["label_en"]
        .astype(str)
        .str.match(fr"^Population,\s*{year}\b")
        .any()
    )
    geography = member_tables["geography"].to_pandas()
    geography["DAUID"] = geography["label_en"].astype(str).str.extract(
        r"(3506\d{4})", expand=False
    )
    geography = geography[geography["DAUID"].notna()].copy()
    codes = IVT_METRIC_CODES[year]
    selected_codes = sorted(set(codes.values()))
    values = ivt.to_arrow(
        selection={
            profile_dimension: selected_codes,
            "geography": geography["code"].astype(int).tolist(),
        }
    ).to_pydict()
    value_lookup = {
        (int(row.profile_code), int(row.geography_code)): row.value
        for row in pd.DataFrame(
            {
                "profile_code": values[profile_dimension],
                "geography_code": values["geography"],
                "value": values["value"],
            }
        ).itertuples(index=False)
    }

    records = []
    for row in geography.itertuples(index=False):
        record: dict[str, object] = {"DAUID": row.DAUID}
        for metric, code in codes.items():
            value = value_lookup.get((code, int(row.code)))
            record[metric] = pd.to_numeric(value, errors="coerce")
        records.append(record)
    return pd.DataFrame(records)


def extract_csv_direct_metrics(year: int, path: Path) -> pd.DataFrame:
    """Extract selected DA-level commuting and income values from a census CSV."""
    config = CSV_CONFIG[year]
    labels = CSV_METRIC_LABELS[year]
    label_to_metric = {label: metric for metric, label in labels.items()}
    records: dict[str, dict[str, float | None]] = {}
    with path.open("r", encoding=config["encoding"], newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            dauid = normalize_text(row.get(config["dauid_column"]))
            if len(dauid) != 8 or not dauid.startswith("3506"):
                continue
            label = normalize_text(row.get(config["characteristic_column"]))
            metric = label_to_metric.get(label)
            if metric is None:
                continue
            record = records.setdefault(dauid, {})
            record[metric] = parse_number(row.get(config["value_column"]))

    metrics = pd.DataFrame.from_dict(records, orient="index")
    metrics.index.name = "DAUID"
    metrics = metrics.reset_index()
    if metrics.empty:
        raise ValueError(f"No Ottawa DA metrics were found in {path}")
    return metrics


def load_direct_da(project_dir: Path, year: int) -> gpd.GeoDataFrame:
    spec = CENSUS_SPECS[year]
    boundary_path = project_dir / spec.boundary_path
    if not boundary_path.exists():
        raise FileNotFoundError(boundary_path)
    read_kwargs = {}
    if spec.boundary_layer is not None:
        read_kwargs["layer"] = spec.boundary_layer
    if spec.boundary_bbox is not None:
        read_kwargs["bbox"] = spec.boundary_bbox
    da = gpd.read_file(boundary_path, **read_kwargs)
    da["DAUID"] = da["DAUID"].astype(str).str.strip()
    da = da[da["DAUID"].str.startswith("3506")].copy()
    return da.to_crs(TARGET_CRS)


def derive_general_metrics(da: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    for mode in (
        "car_driver",
        "car_passenger",
        "public_transit",
        "walked",
        "bicycle",
        "other",
    ):
        numerator = f"commute_{mode}"
        if numerator in da and "commute_workers_total" in da:
            da[f"commute_{mode}_share"] = (
                da[numerator]
                / da["commute_workers_total"].replace(0, np.nan)
            )
    if "low_income_share_pct" in da:
        da["low_income_share"] = da["low_income_share_pct"] / 100
    elif {"low_income_count", "low_income_population"}.issubset(da.columns):
        da["low_income_share"] = (
            da["low_income_count"]
            / da["low_income_population"].replace(0, np.nan)
        )
    da = clean_income_values(da)
    da = clean_share_values(da)
    da["area_km2"] = da.geometry.area / 1_000_000
    return da


def generate_direct_year(project_dir: Path, year: int, overwrite: bool) -> None:
    spec = CENSUS_SPECS[year]
    source_path = project_dir / spec.raw_census_path
    land_use_metadata_path = project_dir / LAND_USE_METADATA_PATH
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if not land_use_metadata_path.exists():
        raise FileNotFoundError(land_use_metadata_path)

    if spec.source_format == "ivt":
        metrics = extract_ivt_direct_metrics(year, source_path)
    elif spec.source_format == "csv":
        metrics = extract_csv_direct_metrics(year, source_path)
    else:
        raise ValueError(f"Unsupported source format for {year}: {spec.source_format}")

    da = load_direct_da(project_dir, year)
    da = da.merge(metrics, on="DAUID", how="left", validate="one_to_one")
    da = derive_general_metrics(da)
    if da["commute_workers_total"].isna().any():
        print(
            f"Warning: {int(da['commute_workers_total'].isna().sum())} {year} DAs "
            "have missing commuting values; affected raster cells will be NODATA."
        )

    grid_metadata = read_idrisi_metadata(land_use_metadata_path)
    grid = {
        "width": int(grid_metadata["columns"]),
        "height": int(grid_metadata["rows"]),
        "resolution": float(grid_metadata["resolution"]),
        "min_x": float(grid_metadata["min. x"]),
        "max_x": float(grid_metadata["max. x"]),
        "min_y": float(grid_metadata["min. y"]),
        "max_y": float(grid_metadata["max. y"]),
    }
    grid["cell_area_km2"] = grid["resolution"] * grid["resolution"] / 1_000_000

    output_dir = project_dir / "outputs" / "ottawa_commuting_income" / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = output_dir / f"ottawa_commuting_income_{year}_da.gpkg"
    summary_path = output_dir / f"ottawa_commuting_income_{year}_summary.json"
    remove_if_allowed(gpkg_path, overwrite)
    remove_if_allowed(summary_path, overwrite)

    available_outputs = {
        metric: kind
        for metric, kind in OUTPUT_METRICS.items()
        if metric in da.columns
        and pd.to_numeric(da[metric], errors="coerce").notna().any()
    }
    raster_summary = {}
    for metric_name, metric_kind in available_outputs.items():
        raster_summary[metric_name] = write_metric_raster(
            da,
            metric_name,
            metric_kind,
            output_dir,
            grid,
            overwrite,
            year,
        )

    da.to_file(
        gpkg_path,
        layer=f"ottawa_commuting_income_{year}_da",
        driver="GPKG",
    )
    summary = {
        "census_year": year,
        "source_file": str(source_path),
        "source_boundary_file": str(spec.boundary_path),
        "land_use_grid_metadata": str(land_use_metadata_path),
        "target_crs": TARGET_CRS,
        "idrisi_reference_system": IDRISI_REFERENCE_SYSTEM,
        "width": grid["width"],
        "height": grid["height"],
        "resolution_m": grid["resolution"],
        "cell_area_km2": grid["cell_area_km2"],
        "ottawa_da_count": int(len(da)),
        "source_format": spec.source_format,
        "allocation_method": "direct DA values; uniform within each DA",
        "data_quality": {
            "low_income_share_denominator": (
                "Population to whom low-income concepts apply"
                if "low_income_share" in da.columns
                else "Not available for this year"
            ),
            "suppressed_income_values": "Non-positive median_income and average_income values are written as NoData",
            "commuting_comparability": (
                "2021 commuting layers are retained for within-year analysis but are not comparable across years because of COVID-era work-from-home effects"
                if year == 2021
                else "No COVID comparability flag for this year"
            ),
        },
        "raster_metrics": raster_summary,
        "da_geopackage": str(gpkg_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Created {year} commuting and income layers: {output_dir}")


def generate_for_year(year: int, project_dir: Path, overwrite: bool) -> None:
    if year == 2011:
        generate_year(project_dir, overwrite)
    elif year in {2001, 2006, 2016, 2021}:
        generate_direct_year(project_dir, year, overwrite)
    else:
        raise ValueError(f"Unsupported commuting/income year: {year}")


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir.resolve()
    for year in dict.fromkeys(args.years):
        print(f"\n=== Processing commuting and income for {year} ===")
        generate_for_year(year, project_dir, args.overwrite)


if __name__ == "__main__":
    main()
