import os

import astropy.units as u
import numpy as np
import polars as pl
import requests
import ztffields
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table
from tqdm import tqdm

catalogs = {
    "bzcat5.fits.gz": "https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/fits.gz?VII/274/bzcat5.dat",
    "sdss_dr7_9.fits.gz": "https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/fits.gz?J/ApJS/219/1/table9.dat.gz",
    "milliquas.fits.gz": "https://cdsarc.cds.unistra.fr/viz-bin/nph-Cat/fits.gz?VII/294/catalog.dat.gz",
}

catalog_dir = "data/catalogs"

# bzcat_classes = {
#     "BL Lac": "BLLac",
#     "BL Lac Candidate": "BLLac",
#     "BL Lac-galaxy dominated": "BLLac",
#     "Blazar Uncertain type": "BZU",
#     "QSO RLoud flat radio sp.": "FSRQ",
# }
#
# sdss_classes = {
#     "3": "A",
#     "3G": "A",
#     "3H": "A",
#     "3HG": "A",
#     "G": "A",
#     "H": "A",
#     "HG": "A",
#     "N": "A",
#     "X3": "X",
#     "X3G": "X",
#     "X3HG": "X",
#     "XG": "X",
#     "XHG": "X",
#     "XN": "X",
# }
#
# milliquas_classes = {
#     "2": "-",
#     "2X": "X",
#     "A": "A",
#     "A2": "A",
#     "A2X": "-",
#     "AR": "AR",
#     "AR2": "AR",
#     "AR2X": "-",
#     "ARX": "-",
#     "AX": "-",
#     "B": "BLLac",
#     "B2": "BLLac",
#     "B2X": "-",
#     "BR": "-",
#     "BR2": "-",
#     "BR2X": "-",
#     "BRX": "-",
#     "BX": "-",
#     "K": "type2",
#     "K2": "type2",
#     "K2X": "-",
#     "KR": "type2 R",
#     "KR2": "type2 R",
#     "KR2X": "-",
#     "KRX": "-",
#     "KX": "-",
#     "N": "A",
#     "N2": "A",
#     "N2X": "-",
#     "NR": "AR",
#     "NR2": "AR",
#     "NR2X": "-",
#     "NRX": "-",
#     "NX": "-",
#     "Q": "Q",
#     "Q2": "Q",
#     "Q2X": "-",
#     "QR": "QR",
#     "QR2": "QR",
#     "QR2X": "-",
#     "QRX": "-",
#     "QX": "-",
#     "R": "R",
#     "R2": "R",
#     "R2X": "-",
#     "RX": "-",
#     "SR": "-",
#     "SR2": "-",
#     "SRX": "-",
#     "SX": "-",
#     "X": "X",
# }

max_sep = 10.0 * u.arcsec


def download_catalogs():
    os.makedirs(catalog_dir, exist_ok=True)
    for filename, url in catalogs.items():
        filepath = os.path.join(catalog_dir, filename)

        if os.path.exists(filepath):
            print(f"{filename} already exists.")
            continue

        os.makedirs(catalog_dir, exist_ok=True)
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(filepath, "wb") as f,
                tqdm(total=total, unit="B", unit_scale=True, desc=filename) as pbar,
            ):
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))


def load_bzcat() -> Table:
    filepath = os.path.join(catalog_dir, "bzcat5.fits.gz")
    bzcat: Table = Table.read(filepath)

    bzcat["ra"] = [
        f"{h} {m} {s}"
        for h, m, s in zip(bzcat["RAh"], bzcat["RAm"], bzcat["RAs"])  # pyright: ignore
    ]

    bzcat["dec"] = [
        f"{sign}{d} {m} {s}"
        for sign, d, m, s in zip(bzcat["DE-"], bzcat["DEd"], bzcat["RAm"], bzcat["RAs"])  # pyright: ignore
    ]

    bzcat["RAdeg"] = Angle(bzcat["ra"], unit=u.hourangle).degree
    bzcat["DEdeg"] = Angle(bzcat["dec"], unit=u.deg).degree

    bzcat["Class"] = bzcat["Class"].astype(str)
    bzcat["Class"] = np.char.strip(bzcat["Class"])

    return bzcat


def load_sdss() -> Table:
    filepath = os.path.join(catalog_dir, "sdss_dr7_9.fits.gz")

    sdss = Table.read(filepath)
    sdss["Class"] = sdss["Note"].astype(str)
    sdss["Class"] = np.char.strip(sdss["Class"])

    return sdss


def load_milliquas() -> Table:
    filepath = os.path.join(catalog_dir, "milliquas.fits.gz")

    milliquas = Table.read(filepath)
    milliquas["Class"] = milliquas["Type"].astype(str)
    milliquas["Class"] = np.char.strip(milliquas["Class"])

    mask = np.char.startswith(milliquas["Class"], "S")
    milliquas = milliquas[~mask]

    return milliquas


def main():
    download_catalogs()

    bzcat = load_bzcat()
    sdss = load_sdss()
    milliquas = load_milliquas()

    print("Pre filter:")
    print(f"{len(bzcat)=}, {len(sdss)=}, {len(milliquas)=}")

    bzcat_coords = SkyCoord(ra=bzcat["RAdeg"], dec=bzcat["DEdeg"], unit=(u.deg, u.deg))

    sdss_coords = SkyCoord(ra=sdss["RAdeg"], dec=sdss["DEdeg"], unit=(u.deg, u.deg))

    milliquas_coords = SkyCoord(
        ra=milliquas["RAdeg"], dec=milliquas["DEdeg"], unit=(u.deg, u.deg)
    )

    # Filter duplicates
    # bzcat - sdss
    _, d2d, _ = sdss_coords.match_to_catalog_sky(bzcat_coords)
    match = d2d > max_sep
    sdss = sdss[match]

    # bzcat - milliquas
    _, d2d, _ = milliquas_coords.match_to_catalog_sky(bzcat_coords)
    match = d2d > max_sep
    milliquas = milliquas[match]

    sdss_coords = SkyCoord(ra=sdss["RAdeg"], dec=sdss["DEdeg"], unit=(u.deg, u.deg))

    milliquas_coords = SkyCoord(
        ra=milliquas["RAdeg"], dec=milliquas["DEdeg"], unit=(u.deg, u.deg)
    )

    # sdss - milliquas
    _, d2d, _ = milliquas_coords.match_to_catalog_sky(sdss_coords)
    match = d2d > max_sep
    milliquas = milliquas[match]

    print("Post filter:")
    print(f"{len(bzcat)=}, {len(sdss)=}, {len(milliquas)=}")

    # Join catalogs
    df = pl.DataFrame(
        {
            "ra": np.concat([bzcat["RAdeg"], sdss["RAdeg"], milliquas["RAdeg"]]),
            "dec": np.concat([bzcat["DEdeg"], sdss["DEdeg"], milliquas["DEdeg"]]),
            "class": np.concat([bzcat["Class"], sdss["Class"], milliquas["Class"]]),
            "cat": ["bzcat"] * len(bzcat)
            + ["sdss"] * len(sdss)
            + ["milliquas"] * len(milliquas),
        }
    )

    ras = df["ra"].to_numpy()
    decs = df["dec"].to_numpy()

    radecs = np.array([ras, decs]).T

    fields = ztffields.radec_to_fieldid(radecs, level="quadrant")
    ccdid_qid = ztffields.rcid_to_ccdid_qid(fields["rcid"])

    fields["ccdid"] = ccdid_qid[0]
    fields["qid"] = ccdid_qid[1]

    fields = (
        pl.DataFrame(fields.reset_index())
        .select("index_radec", "fieldid", "ccdid", "qid")
        .group_by("index_radec", maintain_order=True)
        .agg(field=pl.struct("fieldid", "ccdid", "qid"))
    )

    catalogs = (
        df.with_row_index()
        .join(fields, left_on="index", right_on="index_radec", how="right")
        .drop("index_radec")
    )

    catalogs.write_parquet("data/catalogs.parquet")


if __name__ == "__main__":
    main()
