# pyright: basic
import logging
import os
import re
import shutil
import sys
from itertools import batched
from typing import Iterable
from venv import logger

import astropy.units as u
import polars as pl
import requests
from astropy.coordinates import SkyCoord
from tqdm import tqdm

API_URL = "https://irsa.ipac.caltech.edu/data/ZTF/lc/lc_dr23"
CATALOG_PATH = "data/catalogs.parquet"
CHECKSUM_PATH = "data/dr23_checksum.md5"
DR_DIR = "data/dr23"

MAX_SEP = 1.5 * u.arcsec
BATCH_SIZE = 10

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

session = requests.Session()

path_pattern = re.compile(
    r"^\.\/[01]\/field(?P<fieldid>\d+)\/ztf_(?P=fieldid)_z(?P<band>[a-z])_c(?P<ccdid>\d+)_q(?P<qid>\d+)_dr23\.parquet$"
)


def build_ztf_dr_url(fieldid: int, ccdid: int, qid: int, band: str) -> str:
    idx = 0 if fieldid < 1000 else 1
    return f"{API_URL}/{idx}/field{fieldid:06d}/ztf_{fieldid:06d}_z{band}_c{ccdid:02d}_q{qid}_dr23.parquet"


def parse_dr23_df(urls: Iterable[str]) -> pl.DataFrame:
    return (
        pl.scan_parquet(urls)
        .with_columns(
            t_length=pl.col("hmjd").list.max() - pl.col("hmjd").list.min(),
            nepochs_approx=pl.col("catflags").list.eval(pl.element() == 0).list.sum(),
        )
        .filter(pl.col("t_length") >= 730)
        .filter(pl.col("nepochs_approx") >= 50)
        .select(
            "objectid",
            "objra",
            "objdec",
            "hmjd",
            "mag",
            "magerr",
            "clrcoeff",
            "catflags",
        )
        .collect()
    )


def disk_usage_ok():
    usage = shutil.disk_usage(DR_DIR)
    return (usage.used / usage.total) < 0.9


def valid_url_generator(df, band: str = "g"):
    if not os.path.exists(CHECKSUM_PATH):
        res = requests.get(f"{API_URL}/checksum.md5")
        res.raise_for_status()
        with open(CHECKSUM_PATH, "wb") as f:
            f.write(res.content)

    valid_fields = set()
    with open(CHECKSUM_PATH) as f:
        for line in f:
            _, path = line.strip().split()
            match = path_pattern.search(path)
            if not match:
                logger.error("Invalid checksum file.")
                sys.exit(1)
            valid_fields.add(
                (
                    int(match.group("fieldid")),
                    int(match.group("ccdid")),
                    int(match.group("qid")),
                    match.group("band"),
                )
            )

    for row in tqdm(df.iter_rows(named=True), desc="URLs Checked", total=len(df)):
        fieldid = row["fieldid"]
        ccdid = row["ccdid"]
        qid = row["qid"]
        if (fieldid, ccdid, qid, band) in valid_fields:
            url = build_ztf_dr_url(fieldid, ccdid, qid, band)
            yield url, pl.Series(row["radec"])


def main():
    catalogs = (
        pl.scan_parquet(CATALOG_PATH)
        .filter(pl.col("dec") > -30)
        .explode("field")
        .group_by("field")
        .agg(radec=pl.struct("ra", "dec"))
        .unnest("field")
        .sort("fieldid", "ccdid", "qid")
        .collect()
    )

    urls = valid_url_generator(catalogs)

    os.makedirs(DR_DIR, exist_ok=True)
    for batch_idx, batch in enumerate(batched(urls, BATCH_SIZE)):
        batch = tuple(zip(*batch))  # I need the transpose
        batch_urls, radecs = batch
        batch_file = os.path.join(DR_DIR, f"batch_{batch_idx:06d}.parquet")
        if os.path.exists(batch_file):
            logging.info(f"Batch {batch_idx=} already exists, skipping.")
            continue

        if not disk_usage_ok():
            logging.error(
                "Disk usage exceeds 90%. Stopping to avoid running out of space."
            )
            sys.exit(1)

        try:
            result_df = parse_dr23_df(batch_urls)
        except Exception as e:
            logging.error(f"Failed to process batch {batch_idx}.")
            logging.error("Urls:")
            for url in batch_urls:
                logging.error(url)
            raise e

        radecs = pl.concat(radecs).struct.unnest()

        src_coords = SkyCoord(
            ra=radecs["ra"].to_numpy(),
            dec=radecs["dec"].to_numpy(),
            unit=(u.deg, u.deg),
        )
        trg_coords = SkyCoord(
            ra=result_df["objra"].to_numpy(),
            dec=result_df["objdec"].to_numpy(),
            unit=(u.deg, u.deg),
        )

        _, d, _ = trg_coords.match_to_catalog_sky(src_coords)
        result_df = (
            result_df.lazy()
            .filter(d < MAX_SEP)
            .explode("hmjd", "mag", "magerr", "clrcoeff", "catflags")
            .filter(pl.col("catflags") == 0)
            .filter(pl.col("magerr") < 1)
            .collect()
        )

        result_df.write_parquet(batch_file)
        logging.info(f"Saved {batch_idx=} to {batch_file=}")


if __name__ == "__main__":
    main()
