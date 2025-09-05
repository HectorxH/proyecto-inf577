# pyright: basic
import math
import os
from random import shuffle

import astropy.units as u
import polars as pl
from astropy.coordinates import SkyCoord

CATALOG_PATH = "data/catalogs.parquet"
DR_DIR = "data/dr23/"
DATASET_PATH = "data/dataset_balanced.parquet"
OBJECTS_PATH = "data/objects.parquet"


def main():
    os.makedirs(DR_DIR, exist_ok=True)

    print("Loading catalogs...")
    catalogs = (
        pl.scan_parquet(CATALOG_PATH)
        .select("ra", "dec", "class", "cat")
        .filter(pl.col("dec") > -30)
        .with_row_index()
        .collect(engine="streaming")
    )
    catalog_coords = SkyCoord(
        ra=catalogs["ra"].to_numpy(),
        dec=catalogs["dec"].to_numpy(),
        unit=(u.deg, u.deg),  # pyright: ignore
    )
    print("Loaded catalogs.")

    print("Loading objects...")
    objects = (
        pl.scan_parquet(DR_DIR + "*.parquet")
        .select(oid="objectid", ra="objra", dec="objdec")
        .unique()
        .collect(engine="streaming")
    )
    object_coords = SkyCoord(
        ra=objects["ra"].to_numpy(),
        dec=objects["dec"].to_numpy(),
        unit=(u.deg, u.deg),  # pyright: ignore
    )
    print("Loaded objects.")

    idx, _, _ = object_coords.match_to_catalog_sky(catalog_coords)
    objects = (
        objects.lazy()
        .with_columns(catalog_index=idx)
        .join(
            catalogs.lazy(),
            left_on="catalog_index",
            right_on="index",
        )
        .select(
            oid="oid",
            ra="ra",
            dec="dec",
            catalog="cat",
            catalog_class="class",
        )
        .collect(engine="streaming")
    )

    print("Writing objects...")
    objects.write_parquet(OBJECTS_PATH)
    print("Writed objects.")

    print("Loading DR23...")
    dr = (
        pl.scan_parquet(DR_DIR + "*.parquet")
        .select(oid="objectid", hmjd="hmjd", mag="mag", magerr="magerr")
        .sort("oid", "hmjd")
        .group_by("oid")
        .agg([pl.col("mag"), pl.col("magerr"), pl.col("hmjd")])
        .with_columns(len=pl.col("mag").list.len())
        .collect(engine="streaming")
    )
    print("Loaded DR23.")

    group_size = 10
    n_groups = math.floor(dr["len"].max() / group_size)
    ranges = [i * group_size for i in range(n_groups + 1)]
    groups = dr["len"].cut(ranges)
    groups = list(enumerate(dr["len"]))
    shuffle(groups)

    bins = {}
    for idx, group in groups:
        if group not in bins:
            bins[group] = []
        bins[group].append(idx)

    sample = []
    for idxs in bins.values():
        sample += idxs[:1000]

    dr = dr.drop("len")[sample]

    print("Writing dataset...")
    dr.write_parquet(DATASET_PATH)
    print("Writen dataset.")


if __name__ == "__main__":
    main()
