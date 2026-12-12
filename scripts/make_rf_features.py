#!/usr/bin/env python3

# Note: use of AI to write this code
# all notes in rf_plan.md
#
# pixels: the crops of make_crops.py (64 pings x 512 samples), the pixels inside dfo's box (region_mask),
# masked and missing pixels (NaN) left out, so the rf sees the same pixels and surface cut as the cnn
# school pixels: box pixels whose 67 kHz Sv is above SCHOOL_THRESHOLD_DB = -70
#
#
# to call: python scripts/make_rf_features.py              (crops.npz, raw Sv)
#          python scripts/make_rf_features.py --denoised   (have not written this yet)
#
# output in the processed folder of config.yaml:
#   rf_features_raw.csv or rf_features_denoised.csv, one row per key, the columns of FEATURES_A and FEATURES_B
#   plus key, label, week, fold, clipped, n_box (box pixels) and n_school (school pixels)

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from paths import path
from solar import solar_elevation

PING_SECONDS = 12                    
FOLD_SPLIT = "kfold5_week_season"    
CHANNELS = {0: "67", 1: "125"}        
SCHOOL_THRESHOLD_DB = -70        # rousseau el al + asked biologist friend 
BACKGROUND_MARGIN_DB = 10        # background + - db rule

FEATURES_A = ["mean_sv_67", "mean_sv_125", "diff_125_67",
              "sd_sv_67", "sd_sv_125", "skew_sv_67", "skew_sv_125", "kurt_sv_67", "kurt_sv_125",
              "max_sv_67", "max_sv_125", "cv_sv_67",
              "mean_depth_m", "depth_below_surface_m", "height_m", "length_min", "area_m_min"]
# minimum Sv is left out: with the minus 70 dB threshold it sits just above minus 70 in almost every box
FEATURES_B = FEATURES_A + ["hour", "day_of_year", "solar_elevation", "background_sv_67"]


def linear_mean_db(values):
    # mean in the linear domain, back in db, the way the cnn baseline takes it
    return 10 * np.log10(np.mean(10 ** (values / 10)))


# A test: not used in final RF 
def school_pixels(crop, box, rule):
    # box pixels with a value in both channels
    valid = box & np.isfinite(crop[0]) & np.isfinite(crop[1])
    if rule == "none":
        # no cut, every box pixel counts, exploratory check of whether the -70 db cut matters
        return valid, np.nan
    if rule == "fixed":
        cutoff = SCHOOL_THRESHOLD_DB
    else:
        # 10 db above the median 67 sv of the water outside the box never below the -70 db
        # only spring will raise the cutt off 
        water = crop[0][~box]
        cutoff = max(SCHOOL_THRESHOLD_DB, np.median(water[np.isfinite(water)]) + BACKGROUND_MARGIN_DB)
    return valid & (crop[0] > cutoff), cutoff


def box_features(crop, box, bin_m, row0_depth, rule="fixed"):
    # set A features and the background for one region
    # crop (2, rows, pings) in db with NaN, box (rows, pings) bool, row 0 is the shallowest depth
    f = {}
    # school pixels: inside the box, a value in both channels, 67 kHz above the cutoff of the rule
    school, cutoff = school_pixels(crop, box, rule)
    f["school_cutoff_db"] = cutoff
    f["n_box"] = int(box.sum())
    f["n_school"] = int(school.sum())
    for ch, name in CHANNELS.items():
        v = crop[ch][school]
        if v.size == 0:                       # a box with no school pixel gets NaN, flagged by n_school
            for stat in ["mean", "sd", "skew", "kurt", "max"]:
                f[f"{stat}_sv_{name}"] = np.nan
            if name == "67":
                f["cv_sv_67"] = np.nan
            continue
        f[f"mean_sv_{name}"] = linear_mean_db(v)
        f[f"sd_sv_{name}"] = v.std()
        f[f"skew_sv_{name}"] = skew(v) if v.size > 2 else np.nan
        f[f"kurt_sv_{name}"] = kurtosis(v) if v.size > 3 else np.nan   # excess kurtosis, 0 for a normal
        f[f"max_sv_{name}"] = v.max()
        if name == "67":
            lin = 10 ** (v / 10)
            f["cv_sv_67"] = lin.std() / lin.mean()   # coefficient of variation of linear Sv, as rousseau et al. 2022
    f["diff_125_67"] = f["mean_sv_125"] - f["mean_sv_67"]

    # box position and size from every box pixel, masked or not, so a masked pixel does not shrink the box
    rows, cols = np.where(box)
    f["mean_depth_m"] = row0_depth + rows.mean() * bin_m
    f["height_m"] = (rows.max() - rows.min() + 1) * bin_m
    f["length_min"] = (cols.max() - cols.min() + 1) * PING_SECONDS / 60
    f["area_m_min"] = box.sum() * bin_m * PING_SECONDS / 60

    # background for set B: 67 kHz pixels of the whole crop outside the box
    bg = crop[0][~box]
    bg = bg[np.isfinite(bg)]
    f["background_sv_67"] = np.median(bg) if bg.size else np.nan
    return f


def main():
    parser = argparse.ArgumentParser(description="Random forest features per region, as fixed in notes/rf_plan.md.")
    parser.add_argument("--denoised", action="store_true", help="read crops_denoised.npz instead of crops.npz")
    parser.add_argument("--school", choices=["fixed", "background", "none"], default="fixed",
                        help="fixed: minus 70 dB (main), background: 10 dB above the water outside the box, "
                             "none: every box pixel (both exploratory)")
    args = parser.parse_args()

    name = "crops_denoised" if args.denoised else "crops"
    crops_path = path("crops") / f"{name}.npz"
    if not crops_path.exists():
        sys.exit(f"{crops_path} not found, run python pipeline.py crops first"
                 + (" (with denoised Sv)" if args.denoised else ""))
    crops_file = np.load(crops_path)
    crops, masks, keys = crops_file["crops"], crops_file["region_mask"].astype(bool), crops_file["keys"].astype(str)
    index = pd.read_csv(path("crops") / f"{name}_index.csv").set_index("key")
    assert list(index.index) == list(keys), "crops index and crops.npz keys differ, remake the crops"

    manifest = pd.read_csv(path("processed") / FOLD_SPLIT / "regions_manifest.csv",
                           parse_dates=["start_time", "end_time"]).set_index("key")
    assert set(manifest.index) == set(keys), f"crop keys differ from the regions in {FOLD_SPLIT}"

    rows = []
    for i, key in enumerate(keys):
        info = index.loc[key]
        f = {"key": key}
        f.update(box_features(crops[i], masks[i], info["bin_m"], info["row0_depth_m"], args.school))
        rows.append(f)
    feats = pd.DataFrame(rows).set_index("key")

    # set B time features at the middle of each region, instrument clock
    middle = manifest["start_time"] + (manifest["end_time"] - manifest["start_time"]) / 2
    feats["hour"] = middle.dt.hour + middle.dt.minute / 60 + middle.dt.second / 3600
    feats["day_of_year"] = middle.dt.day_of_year
    feats["solar_elevation"] = pd.Series(solar_elevation(middle), index=middle.index)

    # depth below the surface: dfo's surface line (every 10 min) at the middle of each region, subtracted from
    # the mean depth, so the tide is taken out, as rousseau et al. 2022 measured depth
    lines = pd.read_csv(path("dfo_lines"), parse_dates=["start", "end"]).sort_values("start")
    mids = pd.DataFrame({"key": middle.index, "middle": middle.values}).sort_values("middle")
    matched = pd.merge_asof(mids, lines[["start", "end", "surface_depth"]], left_on="middle", right_on="start",
                            direction="backward").set_index("key")
    gap_min = (matched["middle"] - matched["end"]).dt.total_seconds() / 60
    assert (gap_min < 1).all(), "a region has no dfo surface line within 1 min"
    feats["depth_below_surface_m"] = feats["mean_depth_m"] - matched["surface_depth"]

    out = manifest[["label", "week", "fold"]].join(index[["clipped"]]).join(feats)
    extra = ["school_cutoff_db"] if args.school == "background" else []    # the fixed file stays as it was
    out = out[["label", "week", "fold", "clipped", "n_box", "n_school"] + extra + FEATURES_B].reset_index()
    suffix = {"fixed": "", "background": "_background", "none": "_nothreshold"}[args.school]
    out_path = path("processed") / f"rf_features_{'denoised' if args.denoised else 'raw'}{suffix}.csv"
    out.to_csv(out_path, index=False, float_format="%.4f")

    print(f"{len(out)} regions, {len(FEATURES_A)} set A features, {len(FEATURES_B)} set B features")
    print(f"cut off at the crop edge: {int(out['clipped'].sum())}")
    share = out["n_school"] / out["n_box"]
    rule = {"fixed": f"above {SCHOOL_THRESHOLD_DB} dB", "background": f"{BACKGROUND_MARGIN_DB} dB above the water",
            "none": "no cut"}[args.school]
    print(f"school pixels (67 kHz {rule}): median {share.median():.0%} of each box, "
          f"under 10% in {int((share < 0.1).sum())} boxes")
    empty = out[out["n_school"] == 0]
    print(f"boxes with no school pixel: {len(empty)}" + (f" ({', '.join(empty['key'])})" if len(empty) else ""))
    missing = out[FEATURES_B].isna().sum()
    if missing.any():
        print("missing values:", missing[missing > 0].to_dict())
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
