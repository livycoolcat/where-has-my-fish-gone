# Where Oh Where Has My Fish Gone!
Classifying herring and salmon in DFO moored echosounder (AZFP) data from the Malaspina Strait.

---

## Setup (once)

1. **Clone the repo**
   ```bash
   git clone https://github.com/livycoolcat/where-has-my-fish-gone.git
   cd where-has-my-fish-gone
   ```

2. **Install the packages**
   ```bash
   pip install echopype pvlib pyyaml matplotlib
   ```

3. **Put the DFO data in `data/raw/55158`.** The data is confidential, so it is never committed (`data/raw/` is in `.gitignore`).
   If your copy is somewhere else, link to it instead of moving it:
   ```bash
   mkdir -p data/raw
   ln -s "/full/path/to/your/AZFP/55158" data/raw/55158
   ```
   The `55158` folder should contain `DATA/` (raw `.01A` files by month) and `Echoview/Exports/Regions/` (`WeekN.EVR` files).
   You do not need DFO's Echoview cell exports (`WeekN_KrillSv.csv`): the one thing the pipeline takes from them, DFO's surface and near-transducer lines, is already in the repo as `data/region_labels/dfo_lines.csv`.

4. **Check the paths**
   ```bash
   python pipeline.py check
   ```
   Every line should say `OK` (except `weeks` until you run `sort`).

---

## How to run

Run everything from the repo folder with `pipeline.py`. Paths come from `config.yaml`, so nobody edits paths in the code.

| Step | Command | What it does |
|---|---|---|
| Check | `python pipeline.py check` | Shows each path and whether it exists |
| 0 | `python pipeline.py sort` | Sorts raw `.01A` files into `Weeks/week1 ... week54` (Sat-Fri). Add `--dry-run` to preview, `--copy` to copy instead of move. Once you run this `.01A` files will be moved out of DATA |
| Labels | `python pipeline.py count` | Counts DFO regions per species and week |
| Labels | `python pipeline.py regions` | Region CSVs (times, depths, labels) and train/val/test splits, for every split in `config.yaml`, using the frozen tables in `data/splits/`. Add `--split week_species_602020` for just one |
| 1 | `python pipeline.py sv --weeks 1 5` | Weekly Sv with calibration and depth, plus check plots, for the weeks you list |
| 1 | `python pipeline.py sv --all --no-plots` | Sv for every week. Add `--redo` to remake weeks already saved |
| 2 | `python pipeline.py clean --all` | A bad-data mask per week (`data/processed/Sv/weekN_mask.zarr`, same grid as the Sv). Each pixel stores the sum of its reasons: 1 DFO's bad-data regions (.EVR type 0), 2 after the end of deployment (`bad_data_after` in `config.yaml`), 4 above DFO's surface line (raised to the top of a labelled school during that school), 8 below DFO's near-transducer line (110 m), 16 a daytime ping with no DFO surface line within `dfo_line_max_gap_min`. DFO's two lines come from `data/region_labels/dfo_lines.csv`. Lists what was masked in `data/processed/bad_data/`. Use as `Sv.where(mask == 0)`. Rerun it after changing `exclude_regions` or the region labels, since the raised surface line depends on them |
| 4 | `python pipeline.py crops` | CNN inputs: one 64 ping x 512 sample window (about 13 min x 57 m) of Sv around every labelled region, centred on the region, both channels, in raw dB with masked pixels as NaN. The surface mask is cut flat across each window, at the shallowest point of the line in it, so the notch raised around a labelled school does not show. Writes `data/processed/crops/crops.npz` (`crops`, `region_mask`, `keys`) and `crops_index.csv` (not committed). The dB range, floor and resizing are left for the model code |
| 3 | `python pipeline.py solar` | Sunrise and sunset for every day in the instrument clock (`data/processed/daytime/sun_times.csv`), a check of `clock_utc_offset` against DFO's daytime intervals in `data/region_labels/dfo_lines.csv` (it says so when two offsets fit equally well), and a check that every labelled region is in daylight. Only daytime data are used for both models |

**Choosing a split:** every region in a block (a week or a day) goes to the same set, so regions close in time never end up on both sides. Names read as blocks, what is balanced, then the shares: `week_season_701515` is week blocks, each species balanced per season, 70% train / 15% val / 15% test. `602020` is 60% / 20% / 20%. These were called `split_7030`, `split_8020`, `split_day_7030` and so on before, so if your `config.local.yaml` has `split: split_7030`, change it to `split: week_species_701515`.

| Split | Blocks | Balanced on | Sets |
|---|---|---|---|
| `week_species_701515`, `week_species_602020` | week | species | train / val / test |
| `week_season_701515`, `week_season_602020` | week | species in each season | train / val / test |
| `day_season_701515`, `day_season_602020` | day | species in each season | train / val / test |
| `random_species_701515`, `random_species_602020` | none (each region alone) | species | train / val / test, baseline that ignores time |
| `kfold5_week_season`, `kfold5_day_season` | week or day | species in each season | `fold` column 0 to 4 for blocked cross validation, `split` is empty |

**The splits are frozen.** Which week, day or region goes to which set (or fold) is saved for every split in `data/splits/<split name>.csv`, and `python pipeline.py regions` reuses those tables instead of searching again. So the train, validation and test regions stay the same from run to run and scores stay comparable. Before anything is written, the step also checks that no region already in a `regions_manifest.csv` changes set or fold, and stops if one would. A new split is only searched when a split has no table yet, or with `python pipeline.py regions --resplit` (add `--split <name>` for one split). Only use `--resplit` on purpose: it moves regions between train, validation and test, so earlier scores no longer compare and the test set is no longer untouched.

Regions listed under `exclude_regions` in `config.yaml` (with the reason) are left out of every split after the sets are assigned, so leaving a region out removes only that region and moves nothing else. At the moment that is `Week44_r14`, a "Herring" box drawn in Echoview before the night was cut out of the echogram. After the cut, Echoview stretched it across the removed night, so it spans about 18 hours and its real times can't be recovered. To leave out another region, add its key (as in `regions_manifest.csv`) and rerun `python pipeline.py regions`. If DFO add regions in a week or day that has no row in the table yet, the step stops and asks for a row to be added by hand.

When a split is searched (the first time, or with `--resplit`): splits balanced on species only keep the best of 5000 random tries (seed 42). Season balanced splits and the k folds use a search that moves and swaps blocks between sets until each set holds its share of every species, overall and in each season. Each split folder has `split_counts.csv` with regions per set (or fold), species and season. The shared default is `split: week_species_701515` in `config.yaml`. To use another one on your computer only, put `split: day_season_701515` (for example) in your `config.local.yaml`, or add `--split day_season_701515` to a single command.

Outputs: region CSVs in `data/processed/<split>/`, Sv in `data/processed/Sv/weekN_Sv.zarr`, plots in `data/processed/Sv/plots/`.

---

## Repo layout

```
config.yaml          all paths, relative to the repo
config.local.yaml    your own paths or split, if different (not committed)
pipeline.py          one command for each step
scripts/             the code for each step (paths.py reads config.yaml)
data/raw/            DFO data (not committed)
data/calibration/    calibration table and sources
data/region_labels/  region counts, EVR time windows and dfo_lines.csv (DFO's surface and near-transducer lines)
data/splits/         frozen split tables: which week, day or region is in which set or fold
data/processed/      region CSVs per split (Sv outputs not committed)
notes/               background and research notes
```

---

## Adding a new step

1. Write the script in `scripts/`. Get paths with `from paths import path`, e.g. `path("weeks")`, never a typed-in path.
2. Add any new paths to `config.yaml`.
3. Add a command for it in `pipeline.py`.

---

## Final results (test set, run once on 2026-12-12)

All three models were trained on the 299 k-fold regions and tested once on the 53 held out regions (10 weeks, 32 herring, 21 salmon). Scores are macro F1, averaged over 6 seeds, with 95% intervals from a week bootstrap.

| Model | Test macro F1 | 95% interval | k-fold macro F1 |
|---|---|---|---|
| Random forest (set A) | 0.878 | 0.792 to 0.989 | 0.889 |
| CNN (box_only) | 0.795 | 0.721 to 0.866 | 0.833 |
| 67 kHz mean Sv threshold | 0.731 | 0.554 to 0.817 | 0.860 |

| Difference | Value | 95% interval |
|---|---|---|
| RF minus CNN | 0.083 | 0.033 to 0.144 |
| RF minus threshold | 0.147 | 0.061 to 0.279 |
| CNN minus threshold | 0.064 | -0.001 to 0.175 |

The random forest scored highest, and its intervals against the CNN and the threshold both stay above 0. The CNN vs threshold interval includes 0, so the test does not separate those two.

The threshold made 13 of its 14 errors in weeks 5 to 21, when the background is brighter. Weeks 5 and 12 hold 36 of the 53 test regions, which is why the intervals are wide.

The test was run once and nothing was changed after seeing the scores.

Notebooks: `notebooks/cnn_final_test.ipynb`, `notebooks/final_test.ipynb`

---

## Notes

- **Time:** all times are the AZFP instrument clock (no time zone attached). Sv and DFO region times match. The clock is fixed all year with no daylight saving, at UTC-7 (`clock_utc_offset` in `config.yaml`). DFO's daytime windows show there is no daylight saving but fit UTC-8 and UTC-7 equally well (`python pipeline.py solar` reports the tie); UTC-7 comes from matching tide times in the surface echo to tide predictions at nearby stations.
- **Depth:** DFO region depths are depth below the surface. Sv has `echo_range` (distance from the transducer) and `depth` (`INSTRUMENT_DEPTH`, about 116.5 m, minus `echo_range`).
- all plots on olivias laptop secret
