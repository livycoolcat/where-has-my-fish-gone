#!/usr/bin/env python3
# tests whether the background brightness around each dfo box, next to the box brightness, tells herring
# from salmon better than the 67 kHz mean Sv threshold, no cnn
# every rule below was fixed before the script was first run and must not be changed after seeing results
#
# data: the regions of kfold5_week_season with its 5 folds, the test regions of week_season_701515 are
# dropped straight after loading, so nothing is computed for them and they are never scored
#
# features, 67 kHz only, both taken from the same fixed window of crops.npz
# (rows 128 to 384, pings 16 to 48, written here as constants so they stay the same if the cnn window changes)
#   box brightness         the number the threshold baseline logs as baseline_sv67_db, computed by the
#                          notebook's own lines, which this script reads from notebooks/cnn_kfold.ipynb and
#                          runs instead of rewriting them (linear mean of Sv over the window, back in dB)
#   background brightness  the median Sv in dB of the pixels inside that window and outside dfo's box,
#                          leaving out surface mask pixels and missing values (both are NaN in crops.npz)
#   robustness only        the same pixels with the mean in place of the median, the mean is taken the way
#                          the baseline takes it (linear mean, back in dB)
#
# models, fitted on the training folds only, each fold separately
#   A  the existing threshold on box brightness, the notebook's baseline_fold, must give pooled macro F1 0.860
#   B  primary, logistic regression on box and background brightness, standardised on the training fold,
#      sklearn defaults otherwise, the cut off on P(salmon) is chosen by the same baseline_fold rule
#      (midpoint of the class medians in the training folds)
#   C  secondary, the same threshold rule on box brightness minus background brightness (contrast)
#   B with the mean background is reported only and never used to choose anything
#
# second rule, added on 1 dec 2026 after the first result was seen, fixed before its own first run,
# a second look at the same data so it carries less weight than the first
#   called with the word inside, box brightness is the linear mean of Sv, back in dB, over the pixels of the
#   same window that lie inside dfo's box, NaN left out
#   the background, models A, B and C, the cut off rule, the folds and the bootstrap are unchanged
#   the logged threshold on the window mean is still reproduced first and is the main comparison
#
# to call: python scripts/background_test.py           (first rule)
#          python scripts/background_test.py inside    (second rule)
# output: data/processed/background_test_predictions.csv, one row per region
#         data/processed/background_test_inside_predictions.csv for the second rule

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from paths import REPO, path

FOLD_SPLIT = "kfold5_week_season"
TEST_SPLIT = "week_season_701515"
CROP_ROWS = (128, 384)            # fixed here, not read from the notebook settings
CROP_PINGS = (16, 48)
EXPECTED_A = 0.860                # pooled macro F1 of the logged threshold baseline
N_BOOT = 2000
WATCH_WEEKS = [3, 4, 9, 10, 32]
HARD_RUNS = 27                    # a region is hard when it is wrong in this many of the 33 cnn runs or more
NOTEBOOK = REPO / "notebooks" / "cnn_kfold.ipynb"
CNN_PREDICTIONS = path("processed") / "cnn_kfold_predictions.csv"
OUT = path("processed") / "background_test_predictions.csv"


def notebook_lines(must_contain, first, stop):
    # the lines of one notebook code cell, from the line that starts with first up to the line that starts with stop
    for cell in json.load(open(NOTEBOOK))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and must_contain in source:
            lines = source.splitlines()
            a = next(i for i, line in enumerate(lines) if line.startswith(first))
            b = next(i for i, line in enumerate(lines) if line.startswith(stop))
            return "\n".join(lines[a:b])
    sys.exit(f"Error: no code cell with '{must_contain}' in {NOTEBOOK}")


def oriented_auc(y, values):
    # auc for salmon against herring, turned so it is at least one half, with the direction in words
    auc = roc_auc_score(y, values)
    return (auc, "salmon higher") if auc >= 0.5 else (1 - auc, "salmon lower")


def main():
    parser = argparse.ArgumentParser(description="box and background brightness against the mean Sv threshold")
    parser.add_argument("box", nargs="?", default="window", choices=["window", "inside"],
                        help="window: box brightness as the logged baseline (first rule), inside: inside the box only")
    args = parser.parse_args()
    second = args.box == "inside"
    out_file = OUT.with_name("background_test_inside_predictions.csv") if second else OUT

    # same loading steps as the notebook, then the test regions are dropped before anything is computed
    crops_file = np.load(path("crops") / "crops.npz")
    keys = crops_file["keys"]
    index = pd.read_csv(path("crops") / "crops_index.csv")
    assert (index["key"].to_numpy() == keys).all()
    folds = pd.read_csv(path("processed") / FOLD_SPLIT / "regions_manifest.csv")[["key", "fold"]]
    test = pd.read_csv(path("processed") / TEST_SPLIT / "regions_manifest.csv")[["key", "split"]]
    assert set(keys) == set(folds["key"]) and set(keys) == set(test["key"]), "crop keys differ from the split regions"
    index = index.merge(folds, on="key", how="left").merge(test, on="key", how="left")
    assert index[["fold", "split"]].notna().all().all(), "some crops are missing a fold or split"
    keep = (index["split"] != "test").to_numpy()
    n_test = int((~keep).sum())
    crops = crops_file["crops"][keep]
    region_mask = crops_file["region_mask"][keep]
    index = index[keep].reset_index(drop=True)
    index["is_test"] = False                      # the notebook's baseline code asks for this column
    CLASSES = ["Herring", "Salmon"]
    y_all = index["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    fold_of = index["fold"].to_numpy().astype(int)
    fold_ids = sorted(np.unique(fold_of))
    print(f"{len(index)} regions in {index['week'].nunique()} weeks and {len(fold_ids)} folds, "
          f"{n_test} test regions dropped and never scored")

    # box brightness and the threshold rule, the notebook's own lines run as they are
    nb = {"np": np, "pd": pd, "crops": crops, "index": index, "y_all": y_all, "CLASSES": CLASSES,
          "CROP_ROWS": CROP_ROWS, "CROP_PINGS": CROP_PINGS}
    exec(notebook_lines("def baseline_fold(fold):", "window = crops[", "baseline = pd.concat"), nb)
    nb["weeks_run"] = np.sort(index["week"].unique())
    exec(notebook_lines("def f1_from_counts(c):", "def f1_from_counts(c):", "cnn_counts ="), nb)
    window_mean = nb["SV67"].copy()

    def threshold_rule(values):
        # the notebook's baseline_fold on any one number per region, cut off from the training folds of each fold
        nb["SV67"] = np.asarray(values, dtype=float)
        out = pd.concat([nb["baseline_fold"](f) for f in fold_ids], ignore_index=True).sort_values("row")
        assert (out["row"].to_numpy() == np.arange(len(index))).all()
        return out["pred"].to_numpy(), out["threshold_db"].to_numpy()

    # background brightness: same window, 67 kHz, outside the box, NaN (surface mask, missing) left out
    window = crops[:, 0, CROP_ROWS[0]:CROP_ROWS[1], CROP_PINGS[0]:CROP_PINGS[1]].astype(np.float64)
    inside = region_mask[:, CROP_ROWS[0]:CROP_ROWS[1], CROP_PINGS[0]:CROP_PINGS[1]].astype(bool)
    outside = np.where(~inside, window, np.nan).reshape(len(window), -1)
    assert (np.isfinite(outside).sum(axis=1) > 0).all(), "a window has no valid pixel outside the box"
    background = np.nanmedian(outside, axis=1)
    background_mean = 10 * np.log10(np.nanmean(10 ** (outside / 10), axis=1))

    # the logged threshold on the window mean, always reproduced, and the box brightness of the chosen rule
    pred_logged, cut_logged = threshold_rule(window_mean)
    box = window_mean
    if second:
        in_box = np.where(inside, window, np.nan).reshape(len(window), -1)
        assert (np.isfinite(in_box).sum(axis=1) > 0).all(), "a box has no valid pixel inside the window"
        box = 10 * np.log10(np.nanmean(10 ** (in_box / 10), axis=1))
        print("second rule: box brightness is the linear mean inside dfo's box, a second look at the same data")
    contrast = box - background

    def logistic_rule(other):
        # model B: per fold, scale and fit on the training folds, P(salmon) for every region from that fold's
        # model, then the baseline's cut off rule on those probabilities
        X = np.column_stack([box, other])
        prob, pred, cut = np.zeros(len(index)), np.zeros(len(index), dtype=int), np.zeros(len(index))
        coefs = []
        for f in fold_ids:
            train, val = fold_of != f, fold_of == f
            scaler = StandardScaler().fit(X[train])
            model = LogisticRegression().fit(scaler.transform(X[train]), y_all[train])
            p = model.predict_proba(scaler.transform(X))[:, list(model.classes_).index(1)]
            nb["SV67"] = p
            out = nb["baseline_fold"](f)
            prob[val], pred[out["row"].to_numpy()], cut[val] = p[val], out["pred"].to_numpy(), out["threshold_db"].iloc[0]
            coefs.append((f, model.coef_[0][0], model.coef_[0][1], out["threshold_db"].iloc[0]))
        return prob, pred, cut, coefs

    pred_a, cut_a = threshold_rule(box)
    prob_b, pred_b, cut_b, coefs_b = logistic_rule(background)
    pred_c, cut_c = threshold_rule(contrast)
    prob_m, pred_m, cut_m, coefs_m = logistic_rule(background_mean)

    # the logged baseline has to be reproduced before anything else is reported
    f1 = lambda pred: f1_score(y_all, pred, average="macro")
    if round(f1(pred_logged), 3) != EXPECTED_A:
        sys.exit(f"Error: model A gives pooled macro F1 {f1(pred_logged):.4f}, not {EXPECTED_A:.3f}. Stopped, nothing saved.")
    cnn = pd.read_csv(CNN_PREDICTIONS)
    cnn = cnn[cnn["folds"] == FOLD_SPLIT]
    logged = cnn.drop_duplicates("key").set_index("key").loc[index["key"]]
    assert np.abs(logged["baseline_sv67_db"].to_numpy() - window_mean).max() < 0.001, "box brightness differs from the logged baseline"
    assert (logged["baseline_pred"].to_numpy() == np.array(CLASSES)[pred_logged]).all(), "model A differs from the logged baseline"
    if second:
        print(f"the logged baseline is reproduced: F1 {f1(pred_logged):.3f}, same brightness and same prediction for every region")
    else:
        assert (pred_a == pred_logged).all()
        print(f"model A reproduces the logged baseline: F1 {f1(pred_a):.3f}, same brightness and same prediction for every region")

    # week bootstrap, the notebook's own functions and the same draws as the cnn runs
    f1_from_counts, week_counts, weeks_run = nb["f1_from_counts"], nb["week_counts"], nb["weeks_run"]
    boot = np.random.default_rng(0).integers(0, len(weeks_run), size=(N_BOOT, len(weeks_run)))
    interval = lambda values: "{:+.3f} to {:+.3f}".format(*np.percentile(values, [2.5, 97.5]))

    def boot_f1(pred):
        counts = week_counts(pd.DataFrame({"week": index["week"], "true": y_all, "pred": pred}))
        assert abs(f1_from_counts(counts.sum(axis=0)) - f1(pred)) < 1e-9
        return f1_from_counts(counts[boot].sum(axis=1))

    boots = {"A": boot_f1(pred_a), "B": boot_f1(pred_b), "C": boot_f1(pred_c), "B mean": boot_f1(pred_m),
             "logged": boot_f1(pred_logged)}
    preds = {"A": pred_a, "B": pred_b, "C": pred_c, "B mean": pred_m}
    scores = {"A": box, "B": prob_b, "C": contrast, "B mean": prob_m}
    names = {"A": "A  threshold on box brightness", "B": "B  logistic, box + background (median)",
             "C": "C  threshold on contrast", "B mean": "B  with the mean background (check only)"}

    print("\n1. pooled macro F1 and AUC")
    if second:
        auc, way = oriented_auc(y_all, window_mean)
        print(f"   {'logged threshold on the window mean':42s} F1 {f1(pred_logged):.3f}  errors {int((pred_logged != y_all).sum()):3d}  "
              f"95% interval {interval(boots['logged']).replace('+', '')}  AUC {auc:.3f} ({way})")
    for m in ["A", "B", "C", "B mean"]:
        auc, way = oriented_auc(y_all, scores[m])
        print(f"   {names[m]:42s} F1 {f1(preds[m]):.3f}  errors {int((preds[m] != y_all).sum()):3d}  "
              f"95% interval {interval(boots[m]).replace('+', '')}  AUC {auc:.3f} ({way})")
    auc, way = oriented_auc(y_all, background)
    print(f"   background brightness alone, median         AUC {auc:.3f} ({way})")
    auc, way = oriented_auc(y_all, background_mean)
    print(f"   background brightness alone, mean           AUC {auc:.3f} ({way})")
    print("   model B per fold: weight on box, weight on background (standardised), cut off on P(salmon)")
    for f, w_box, w_bg, cut in coefs_b:
        print(f"      fold {f}: {w_box:+.2f}  {w_bg:+.2f}  {cut:.3f}")

    print("\n2. paired week bootstrap, 95%")
    if second:
        for m in ["B", "A", "C"]:
            print(f"   {m} minus the logged threshold: {f1(preds[m]) - f1(pred_logged):+.3f}  ({interval(boots[m] - boots['logged'])})")
    for m in ["B", "C"]:
        print(f"   {m} minus A: {f1(preds[m]) - f1(pred_a):+.3f}  ({interval(boots[m] - boots['A'])})")

    # errors per season and per week
    table = index[["key", "week", "season", "fold", "label"]].copy()
    for m, col in [("A", "wrong_a"), ("B", "wrong_b"), ("C", "wrong_c")]:
        table[col] = (preds[m] != y_all).astype(int)

    def error_table(by):
        out = pd.crosstab(table[by], table["label"]).reindex(columns=CLASSES, fill_value=0)
        out.insert(0, "regions", out.sum(axis=1))
        return out.join(table.groupby(by)[["wrong_a", "wrong_b", "wrong_c"]].sum())

    seasons = [s for s in ["mar_apr", "may", "jun_jul", "aug_sep", "oct_nov", "dec_feb"] if s in set(table["season"])]
    print("\n3. errors per season")
    print(error_table("season").reindex(seasons).to_string())
    by_week = error_table("week")
    print("\n   errors per week")
    print(by_week.to_string())
    print(f"\n   weeks {WATCH_WEEKS}")
    print(by_week.loc[WATCH_WEEKS].to_string())

    # the regions the cnn runs nearly always got wrong
    runs = cnn.groupby(["change", "seed"]).ngroups
    wrong_runs = (cnn["true"] != cnn["pred"]).groupby(cnn["key"]).sum().reindex(index["key"]).to_numpy()
    hard = wrong_runs >= HARD_RUNS
    detail = table[["key", "week", "season", "label"]].copy()
    detail["cnn_wrong"] = wrong_runs
    detail["box_db"], detail["background_db"], detail["contrast_db"] = box.round(1), background.round(1), contrast.round(1)
    detail["p_salmon_b"] = prob_b.round(2)
    mark = lambda wrong: np.where(wrong, "wrong", "right")
    detail["A"], detail["B"], detail["C"] = mark(preds["A"] != y_all), mark(preds["B"] != y_all), mark(preds["C"] != y_all)
    print(f"\n4. the {int(hard.sum())} regions wrong in {HARD_RUNS} or more of the {runs} cnn runs on {FOLD_SPLIT}")
    print(detail[hard].sort_values(["week", "key"]).to_string(index=False))
    a_wrong, b_wrong = preds["A"] != y_all, preds["B"] != y_all
    print(f"   of these: A wrong {int((hard & a_wrong).sum())}, B wrong {int((hard & b_wrong).sum())}, "
          f"B fixes {int((hard & a_wrong & ~b_wrong).sum())} that A misses, "
          f"B breaks {int((hard & ~a_wrong & b_wrong).sum())} that A gets right")
    print(f"   all regions: B fixes {int((a_wrong & ~b_wrong).sum())} that A misses and breaks {int((~a_wrong & b_wrong).sum())} that A gets right")
    print("   regions B gets right and A gets wrong")
    print(detail[a_wrong & ~b_wrong].sort_values(["week", "key"]).to_string(index=False))
    print("   regions B gets wrong and A gets right")
    print(detail[~a_wrong & b_wrong].sort_values(["week", "key"]).to_string(index=False))
    if second:
        l_wrong = pred_logged != y_all
        detail.insert(detail.columns.get_loc("A"), "logged", mark(l_wrong))
        print(f"   against the logged threshold, the hard regions: logged wrong {int((hard & l_wrong).sum())}, "
              f"B fixes {int((hard & l_wrong & ~b_wrong).sum())}, B breaks {int((hard & ~l_wrong & b_wrong).sum())}")
        print(f"   against the logged threshold, all regions: B fixes {int((l_wrong & ~b_wrong).sum())} and breaks {int((~l_wrong & b_wrong).sum())}")
        print("   regions B gets right and the logged threshold gets wrong")
        print(detail[l_wrong & ~b_wrong].sort_values(["week", "key"]).to_string(index=False))
        print("   regions B gets wrong and the logged threshold gets right")
        print(detail[~l_wrong & b_wrong].sort_values(["week", "key"]).to_string(index=False))

    print("\n5. robustness check, model B with the mean background in place of the median")
    auc, way = oriented_auc(y_all, prob_m)
    change = f1(pred_m) - f1(pred_b)
    print(f"   F1 {f1(pred_m):.3f}  AUC {auc:.3f}  mean minus median: {change:+.3f}  ({interval(boots['B mean'] - boots['B'])})")
    print(f"   regions with a different prediction: {int((pred_m != pred_b).sum())}")
    print("   the result changes by more than 0.02, so it depends on the definition" if abs(change) > 0.02
          else "   the result changes by 0.02 or less")

    # one row per region
    saved = index[["key", "week", "season", "fold"]].copy()
    saved["true"] = index["label"]
    saved["box_sv67_db"] = box.round(3)
    saved["background_median_db"] = background.round(3)
    saved["background_mean_db"] = background_mean.round(3)
    saved["contrast_db"] = contrast.round(3)
    saved["a_cutoff_db"], saved["a_pred"] = cut_a.round(3), np.array(CLASSES)[pred_a]
    saved["b_p_salmon"], saved["b_cutoff"], saved["b_pred"] = prob_b.round(5), cut_b.round(5), np.array(CLASSES)[pred_b]
    saved["c_cutoff_db"], saved["c_pred"] = cut_c.round(3), np.array(CLASSES)[pred_c]
    saved["b_mean_p_salmon"], saved["b_mean_cutoff"] = prob_m.round(5), cut_m.round(5)
    saved["b_mean_pred"] = np.array(CLASSES)[pred_m]
    saved["cnn_runs_wrong"] = wrong_runs
    if second:
        # box_sv67_db is the inside box brightness here, the logged window mean and its prediction ride along
        saved["window_sv67_db"], saved["logged_cutoff_db"] = window_mean.round(3), cut_logged.round(3)
        saved["logged_pred"] = np.array(CLASSES)[pred_logged]
    saved.to_csv(out_file, index=False)
    print(f"\n6. saved {len(saved)} rows to {out_file.relative_to(REPO)}")


if __name__ == "__main__":
    main()
