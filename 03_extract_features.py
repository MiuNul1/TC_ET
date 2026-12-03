"""Extract 6-hourly IBTrACS and ERA5 features for the existing ET samples.

For each split, write two CSVs under data/processed/features/:
- {split}_features.csv has one row per sample and history time, from the
  earliest time to the prediction time. Rows for the same sample share its ID
  and label.
- {split}_summary.csv has one row per sample with each variable's value at the
  prediction time and its 24-hour and 48-hour changes.
Both keep the input sample order. Missing feature values are written as empty fields.

IBTrACS gives latitude, storm motion (heading and translation speed), and
central pressure. ERA5 gives 200-850 hPa shear, ocean SST, and the cyclone
phase space parameters B and -V_T^U (Hart 2003), all within 500 km.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

ibtracs = import_module("01_ibtracs_stats")
IBTRACS_FILE = ibtracs.TRACK_FILE
SAMPLE_DIR = ibtracs.OUTPUT_DIR
FEATURE_DIR = SAMPLE_DIR / "features"
ERA5_ROOT = Path("/glade/campaign/collections/gdex/data/d633000")
PRESSURE_DIR = ERA5_ROOT / "e5.oper.an.pl"
SST_DIR = ERA5_ROOT / "e5.oper.an.sfc"
INVARIANT_DIR = ERA5_ROOT / "e5.oper.invariant/197901"
LAND_SEA_MASK = INVARIANT_DIR / "e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc"
LAKE_COVER = INVARIANT_DIR / "e5.oper.invariant.128_026_cl.ll025sc.1979010100_1979010100.nc"
WIND_PARAMETERS = {"U": "131_u", "V": "132_v"}
WIND_LEVELS_HPA = (200, 850)
# Geopotential levels for the cyclone phase space. B uses the 900-600 hPa
# thickness. -V_T^U uses the 600-300 hPa levels every 50 hPa.
CPS_UPPER_LEVELS_HPA = (600, 550, 500, 450, 400, 350, 300)
CPS_LEVELS_HPA = (900,) + CPS_UPPER_LEVELS_HPA
GRAVITY = 9.80665  # m/s^2, converts ERA5 geopotential to geopotential height
EARTH_RADIUS_KM = 6371.0
RADIUS_KM = 500.0
STEP, HISTORY = ibtracs.STEP, ibtracs.HISTORY
SPLITS = ("train", "train_all", "val", "test")
# Use the CPU count allocated on Casper. Default to one worker if NCPUS is unset.
WORKERS = int(os.environ.get("NCPUS", "1"))
FEATURE_NAMES = (
    "latitude", "heading_sin", "heading_cos", "translation_speed", "central_pressure",
    "vertical_shear", "sst", "cps_b", "cps_minus_vtu",
)
# The summary file holds the prediction-time value of every feature. These
# also get 24-hour and 48-hour changes. Heading is a direction, so it has none.
CHANGE_FEATURES = (
    "latitude", "translation_speed", "central_pressure", "vertical_shear", "sst",
    "cps_b", "cps_minus_vtu",
)
CHANGE_HOURS = (24, 48)


def great_circle_direction(start_lat, start_lon, end_lat, end_lon):
    """Return the east and north components of the initial great-circle direction.

    Angles are in radians. Let phi1 and phi2 be the start and end latitudes.
    Use the start meridian as zero longitude, so the end longitude is
    delta_lon = lon2 - lon1. On a unit sphere, the endpoint has position vector
    P = (cos(phi2) * cos(delta_lon), cos(phi2) * sin(delta_lon), sin(phi2)).
    At the start, the east unit vector is (0, 1, 0) and the north unit vector
    is (-sin(phi1), 0, cos(phi1)). The dot products of P with these vectors give
    E = cos(phi2) * sin(delta_lon)
    N = cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(delta_lon)
    """
    delta_lon = end_lon - start_lon
    east = np.sin(delta_lon) * np.cos(end_lat)
    north = (np.cos(start_lat) * np.sin(end_lat)
             - np.sin(start_lat) * np.cos(end_lat) * np.cos(delta_lon))
    return east, north


def storm_motion(start_lat, start_lon, end_lat, end_lon, step):
    """Return heading sine, heading cosine, and translation speed (m/s) between two positions.

    Positions are in degrees and `step` is the pandas Timedelta between them.
    The heading is theta = atan2(E, N), measured clockwise from north, so
    sin(theta) = E / length and cos(theta) = N / length. Due east gives (1, 0)
    and due north gives (0, 1). The pair stays continuous through 360 degrees.
    """
    start_lat, start_lon, end_lat, end_lon = np.deg2rad([start_lat, start_lon, end_lat, end_lon])
    east, north = great_circle_direction(start_lat, start_lon, end_lat, end_lon)
    tangent_norm = np.hypot(east, north)
    # Coincident or antipodal points have a near-zero projection and undefined heading.
    tangent_norm[tangent_norm < 1e-12] = np.nan

    # The haversine formula gives the central angle between the two positions.
    half_chord = (np.sin((end_lat - start_lat) / 2) ** 2
                  + np.cos(start_lat) * np.cos(end_lat) * np.sin((end_lon - start_lon) / 2) ** 2)
    angle = 2 * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))
    speed = angle * EARTH_RADIUS_KM * 1000 / step.total_seconds()
    return east / tangent_norm, north / tangent_norm, speed


@cache
def era5_grid():
    """Read the static ERA5 latitude and longitude grid and identify ocean cells."""
    with xr.open_dataset(LAND_SEA_MASK) as source:
        latitude = source["latitude"].to_numpy()
        longitude = source["longitude"].to_numpy()
        land = source["LSM"].isel(time=0).load()
    with xr.open_dataset(LAKE_COVER) as source:
        land, lake = xr.align(land, source["CL"].isel(time=0), join="exact")
        # Include cells with less than 50% combined land and lake cover in the SST average.
        ocean = (land + lake).to_numpy() < 0.5
    return latitude, longitude, ocean


def search_circle(latitude, longitude):
    """Find the ERA5 cells within 500 km of a storm center.

    Return the grid rows and columns of a bounding rectangle, area weights
    (zero outside the circle), the east and north components of the direction
    from the center to each cell, and the ocean mask for the rectangle.
    """
    grid_lat, grid_lon, ocean = era5_grid()
    center_lat, center_lon = np.deg2rad([latitude, longitude])
    lat = np.deg2rad(grid_lat)
    # Wrap longitude differences to [-pi, pi) to include nearby cells across the date line.
    delta_lon = (np.deg2rad(grid_lon) - center_lon + np.pi) % (2 * np.pi) - np.pi
    # Arc length equals Earth radius times the central angle, so convert 500 km to radians.
    radius = RADIUS_KM / EARTH_RADIUS_KM

    # Narrow the search to a latitude-longitude rectangle. Keep all longitudes if
    # the search circle reaches a pole.
    max_lon = np.pi
    if abs(center_lat) + radius < np.pi / 2:
        max_lon = np.arcsin(np.sin(radius) / np.cos(center_lat))
    rows = np.flatnonzero(np.abs(lat - center_lat) <= radius)
    columns = np.flatnonzero(np.abs(delta_lon) <= max_lon)
    lat = lat[rows, None]
    delta_lon = delta_lon[columns]
    # The spherical law of cosines gives the cosine of the central angle d.
    # cos(d) = sin(center_lat) * sin(grid_lat)
    #          + cos(center_lat) * cos(grid_lat) * cos(delta_lon)
    # Cells inside the circle have a smaller d and a larger cos(d) than the
    # boundary. Cell area is proportional to cos(grid_lat) on this regular grid.
    cos_distance = (np.sin(center_lat) * np.sin(lat)
                    + np.cos(center_lat) * np.cos(lat) * np.cos(delta_lon))
    weights = np.where(cos_distance >= np.cos(radius), np.cos(lat), 0.0)
    east, north = great_circle_direction(center_lat, 0.0, lat, delta_lon)
    return rows, columns, weights, east, north, ocean[np.ix_(rows, columns)]


def area_means(circle, u, v, sst):
    """Return 200-850 hPa shear (m/s) and ocean SST (degrees Celsius) within 500 km."""
    rows, columns, weights, _, _, ocean = circle
    # U and V are the eastward and northward wind components. Average both at
    # each level over the same valid cells. The shear in m/s is the length of
    # the difference between the mean wind vectors.
    # shear = sqrt((U200 - U850)**2 + (V200 - V850)**2)
    u, v = u[:, rows[:, None], columns], v[:, rows[:, None], columns]
    wind_cells = (weights > 0) & np.isfinite(u).all(axis=0) & np.isfinite(v).all(axis=0)
    shear = np.nan
    if wind_cells.any():
        u200, u850 = np.average(u[:, wind_cells], axis=1, weights=weights[wind_cells])
        v200, v850 = np.average(v[:, wind_cells], axis=1, weights=weights[wind_cells])
        shear = np.hypot(u200 - u850, v200 - v850)

    sst = sst[np.ix_(rows, columns)]
    water_cells = (weights > 0) & ocean & np.isfinite(sst)
    mean_sst = np.nan
    if water_cells.any():
        # Convert the mean ERA5 SST from kelvin to degrees Celsius.
        mean_sst = np.average(sst[water_cells], weights=weights[water_cells]) - 273.15
    return shear, mean_sst


def cyclone_phase_space(circle, latitude, heading_east, heading_north, geopotential):
    """Return the cyclone phase space parameters B and -V_T^U (Hart 2003) in meters.

    `geopotential` has shape (len(CPS_LEVELS_HPA), latitude, longitude) in m^2/s^2.

    B is the 900-600 hPa thickness to the right of the storm motion minus the
    thickness to the left, averaged over each half of the 500 km circle:
    B = h * (mean(Z600 - Z900)_right - mean(Z600 - Z900)_left), h = +1 north of
    the equator and -1 south. Large B means a frontal, asymmetric storm.

    -V_T^U is the slope of dZ = max(Z) - min(Z) within 500 km against ln(p)
    from 600 to 300 hPa. Positive values mean an upper-level warm core and
    negative values a cold core.
    """
    rows, columns, weights, east, north, _ = circle
    height = geopotential[:, rows[:, None], columns] / GRAVITY
    inside = (weights > 0) & np.isfinite(height).all(axis=0)

    b = np.nan
    if np.isfinite(heading_east) and np.isfinite(heading_north):
        # The cross product of the motion and the direction to a cell is
        # positive for cells to the right of the motion.
        side = east * heading_north - north * heading_east
        thickness = (height[CPS_LEVELS_HPA.index(600)] - height[CPS_LEVELS_HPA.index(900)])
        right, left = inside & (side > 0), inside & (side < 0)
        if right.any() and left.any():
            hemisphere = 1.0 if latitude >= 0 else -1.0
            b = hemisphere * (np.average(thickness[right], weights=weights[right])
                              - np.average(thickness[left], weights=weights[left]))

    minus_vtu = np.nan
    if inside.any():
        upper = [CPS_LEVELS_HPA.index(level) for level in CPS_UPPER_LEVELS_HPA]
        height_range = [np.ptp(height[k][inside]) for k in upper]
        # Least-squares slope of the height range against ln(pressure).
        minus_vtu = np.polyfit(np.log(CPS_UPPER_LEVELS_HPA), height_range, 1)[0]
    return b, minus_vtu


def check_grid(source, path):
    """Raise an error unless a file uses the land-sea mask grid."""
    grid_lat, grid_lon, _ = era5_grid()
    if not (np.array_equal(source["latitude"], grid_lat)
            and np.array_equal(source["longitude"], grid_lon)):
        raise ValueError(f"Grids of {path} and the land-sea mask differ.")


def level_indices(source, levels):
    """Return the positions of the requested pressure levels in a file."""
    indices = source.indexes["level"].get_indexer(levels)
    if (indices < 0).any():
        raise ValueError(f"Missing pressure level in {source.encoding['source']}")
    return indices


def extract_month(storm_times):
    """Read a month of ERA5 data and compute features at the requested storm times."""
    month = storm_times["time"].iloc[0].strftime("%Y%m")
    surface_files = list((SST_DIR / month).glob("e5.oper.an.sfc.128_034_sstk.ll025*.nc"))
    if len(surface_files) != 1:
        raise ValueError(f"Expected one archived SST NetCDF for {month}, found {surface_files}")
    results = []
    with xr.open_dataset(surface_files[0], cache=False) as surface:
        check_grid(surface, surface_files[0])
        for day, day_rows in storm_times.groupby(storm_times["time"].dt.strftime("%Y%m%d")):
            wind_paths = [
                PRESSURE_DIR / month / f"e5.oper.an.pl.128_{parameter}.ll025uv.{day}00_{day}23.nc"
                for parameter in WIND_PARAMETERS.values()
            ]
            height_path = PRESSURE_DIR / month / f"e5.oper.an.pl.128_129_z.ll025sc.{day}00_{day}23.nc"
            with xr.open_dataset(wind_paths[0], cache=False) as zonal, xr.open_dataset(
                wind_paths[1], cache=False
            ) as meridional, xr.open_dataset(height_path, cache=False) as heights:
                for source, path in zip((zonal, meridional, heights), wind_paths + [height_path]):
                    check_grid(source, path)
                winds = []
                for source, name in zip((zonal, meridional), WIND_PARAMETERS):
                    first, last = level_indices(source, WIND_LEVELS_HPA)
                    if first > last:
                        raise ValueError(f"Expected increasing pressure levels in {source.encoding['source']}")
                    # Use a strided slice to read both levels in one pass over the GDEX time chunk.
                    winds.append(source[name].isel(level=slice(first, last + 1, last - first)))
                geopotential = heights["Z"].isel(level=level_indices(heights, CPS_LEVELS_HPA))
                # Read the grids once per time and reuse them for all storms at that time.
                for time, centers in day_rows.groupby("time"):
                    u, v = [wind.sel(time=time).to_numpy() for wind in winds]
                    sst = surface["SSTK"].sel(time=time).to_numpy()
                    z = geopotential.sel(time=time).to_numpy()
                    for center in centers.itertuples():
                        circle = search_circle(center.latitude, center.longitude)
                        shear, mean_sst = area_means(circle, u, v, sst)
                        b, minus_vtu = cyclone_phase_space(
                            circle, center.latitude, center.heading_sin, center.heading_cos, z
                        )
                        results.append((center.Index, shear, mean_sst, b, minus_vtu))
    return np.asarray(results, dtype=float)


def summary_features(features):
    """Return each variable at the prediction time and its 24-hour and 48-hour changes.

    `features` has shape (samples, history times, len(FEATURE_NAMES)) with the
    prediction time last. A change is the current value minus the earlier value.
    """
    columns = {}
    for i, name in enumerate(FEATURE_NAMES):
        current = features[:, -1, i]
        columns[f"{name}_now"] = current
        if name in CHANGE_FEATURES:
            for hours in CHANGE_HOURS:
                lag = int(pd.Timedelta(hours=hours) / STEP)
                columns[f"{name}_d{hours}h"] = current - features[:, -1 - lag, i]
    return pd.DataFrame(columns)


def write_csv(table, path, **kwargs):
    """Write a complete CSV to a temporary file beside the destination before replacing it."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        table.to_csv(temporary, index=False, **kwargs)
        temporary.replace(path)


def write_feature_csv(path, features, times, metadata):
    """Write a (samples, history times, features) array with one row per sample and time."""
    history_steps = times.shape[1]
    # Flatten features and times in sample order, with all history times for
    # each sample together. Repeat each ID and label to match those rows.
    table = pd.DataFrame({
        "sample_id": np.repeat(metadata["sample_id"].to_numpy(dtype=str), history_steps),
        "history_time": times.ravel(),
        "label": np.repeat(metadata["label"].to_numpy(dtype=np.int64), history_steps),
    })
    table[list(FEATURE_NAMES)] = features.reshape(-1, len(FEATURE_NAMES))
    write_csv(table, path, date_format="%Y-%m-%dT%H:%M:%SZ")


def write_summary_csv(path, features, metadata):
    """Write one row per sample with prediction-time values and 24/48-hour changes."""
    table = summary_features(features)
    table.insert(0, "sample_id", metadata["sample_id"].to_numpy(dtype=str))
    table.insert(1, "label", metadata["label"].to_numpy(dtype=np.int64))
    write_csv(table, path)
    return table


if __name__ == "__main__":
    # Load each split's sample list and check that its windows end at the prediction times.
    sample_tables = {}
    for split in SPLITS:
        path = SAMPLE_DIR / f"{split}_samples.csv"
        samples = pd.read_csv(path, keep_default_na=False, dtype={"sid": str, "sample_id": str})
        for field in ("prediction_time", "history_start_time", "history_end_time"):
            samples[field] = pd.to_datetime(samples[field], errors="raise")
        if not samples["history_end_time"].eq(samples["prediction_time"]).all():
            raise ValueError(f"{path} has a history window that does not end at its prediction time.")
        if samples["sample_id"].duplicated().any():
            raise ValueError(f"{path} repeats a sample_id.")
        sample_tables[split] = samples
    samples = pd.concat(sample_tables, names=["split", "row"])

    # Expand each sample to nine times from 48 hours before prediction through
    # the prediction time itself. The training splits overlap, so look up each
    # (storm ID, time) pair just once.
    offsets = np.arange(int(HISTORY / STEP) + 1) * STEP.to_timedelta64()
    times = samples["history_start_time"].to_numpy(dtype="datetime64[ns]")[:, None] + offsets
    keys = pd.MultiIndex.from_arrays(
        [np.repeat(samples["sid"].to_numpy(), len(offsets)), times.ravel()], names=["sid", "time"]
    )
    unique_keys = keys.unique()
    # Map each sample and history time to its row in the deduplicated table.
    row_index = unique_keys.get_indexer(keys).reshape(times.shape)

    columns = ["SID", "ISO_TIME", "TRACK_TYPE", "USA_AGENCY", "USA_LAT", "USA_LON", "USA_PRES"]
    reports = pd.read_csv(IBTRACS_FILE, usecols=columns, skiprows=[1], dtype=str, keep_default_na=False)
    reports = reports.loc[
        reports["SID"].isin(samples["sid"])
        & reports["TRACK_TYPE"].eq("main")
        & reports["USA_AGENCY"].str.strip().ne("")
    ].copy()
    reports["ISO_TIME"] = pd.to_datetime(reports["ISO_TIME"], errors="coerce")
    reports = reports.dropna(subset=["ISO_TIME"]).set_index(["SID", "ISO_TIME"])
    reports = reports[["USA_LAT", "USA_LON", "USA_PRES"]].apply(pd.to_numeric, errors="coerce")
    reports.columns = ["latitude", "longitude", "central_pressure"]
    centers = reports.reindex(unique_keys)
    # USA_PRES is in millibars, numerically equal to hPa. Treat nonpositive values as missing.
    centers["central_pressure"] = centers["central_pressure"].where(centers["central_pressure"] > 0)
    if not np.isfinite(centers[["latitude", "longitude"]]).all().all():
        raise ValueError("A sample history is missing a USA position in IBTrACS.")

    # Storm motion over the previous 6 hours. Use the next 6 hours where no
    # earlier USA position exists or the storm did not move.
    def positions_at(shift):
        shifted = pd.MultiIndex.from_arrays(
            [unique_keys.get_level_values("sid"), unique_keys.get_level_values("time") + shift]
        )
        return reports[["latitude", "longitude"]].reindex(shifted).to_numpy().T

    current = centers[["latitude", "longitude"]].to_numpy().T
    heading_sin, heading_cos, speed = storm_motion(*positions_at(-STEP), *current, STEP)
    following = storm_motion(*current, *positions_at(STEP), STEP)
    use_next = ~np.isfinite(heading_sin)
    heading_sin[use_next] = following[0][use_next]
    heading_cos[use_next] = following[1][use_next]
    speed[use_next] = following[2][use_next]
    centers["heading_sin"], centers["heading_cos"] = heading_sin, heading_cos
    centers["translation_speed"] = speed

    # Process ERA5 months in parallel and place each result at its unique storm-time row index.
    era5_requests = centers[["latitude", "longitude", "heading_sin", "heading_cos"]].reset_index()
    months = [group for _, group in era5_requests.groupby(era5_requests["time"].dt.to_period("M"))]
    environment = np.full((len(centers), 4), np.nan)
    print(f"Extracting {len(centers):,} storm-times from {len(months)} months with {WORKERS} worker(s).",
          flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as workers:
        for count, monthly in enumerate(workers.map(extract_month, months), start=1):
            environment[monthly[:, 0].astype(int)] = monthly[:, 1:]
            if count % 10 == 0 or count == len(months):
                print(f"Processed {count}/{len(months)} ERA5 months.", flush=True)
    for i, name in enumerate(("vertical_shear", "sst", "cps_b", "cps_minus_vtu")):
        centers[name] = environment[:, i]

    # Restore each sample's complete history in FEATURE_NAMES order.
    X = np.stack(
        [centers[name].to_numpy()[row_index] for name in FEATURE_NAMES], axis=-1
    ).astype(np.float32)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        split_mask = samples.index.get_level_values("split") == split
        split_X = X[split_mask]
        path = FEATURE_DIR / f"{split}_features.csv"
        write_feature_csv(path, split_X, times[split_mask], sample_tables[split])
        missing = dict(zip(FEATURE_NAMES, np.isnan(split_X).sum(axis=(0, 1)).tolist()))
        sample_count, history_steps, _ = split_X.shape
        print(f"Saved {path} with {sample_count * history_steps:,} rows "
              f"for {sample_count:,} samples. Missing feature values {missing}", flush=True)
        path = FEATURE_DIR / f"{split}_summary.csv"
        summary = write_summary_csv(path, split_X, sample_tables[split])
        print(f"Saved {path} with {len(summary):,} rows and {summary.shape[1] - 2} features.",
              flush=True)
