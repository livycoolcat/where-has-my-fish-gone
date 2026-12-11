# Random forest plan (fixed 2026-12-05, before any RF run)


## Data

- Regions: `kfold5_week_season`
- Test set: the 53 test regions of `week_season_701515`, dropped straight after loading, scored once at the very end together with the final CNN
- Pixels: `data/processed/crops/crops.npz` (64 pings x 512 samples), the pixels inside DFO's box (`region_mask`), masked and missing pixels (NaN) left out. Same as CNN pixels with flat surface cut
- School pixels: box pixels whose 67 kHz Sv is above **−70 dB** (the threshold of Rousseau et al. 2022). The Sv features use only these, so they describe the fish and not the water between them. Both channels use the same pixels. Box size and position still come from the whole box. 
  - Still different from Rousseau: we use DFO's hand drawn boxes, not automatically detected schools; there is no multi frequency fish mask or smoothing (median filter and dilation); and some bright spring water (about a quarter) is above −70 dB, so spring features still include some background
- Features are made by `python scripts/make_rf_features.py` the RF script drops the test regions, so nothing is fitted or scored on them

## Features

CNN is built first and one of my concerns was that model would only score well based on what season it is. When you look at the data species change from season to season. For example, salmon schools are more common during the spring so the model could score well partly by guessing "spring so probably salmon". I took that away from CNN by using BOx_ONLY so it get's rid of outside indicators so we should do the same for RF (I'm pretty sure).

### Set A (main run, the comparison with the CNN)

This is answers the question: can the RF tell herring from salmon by looking at the school? Meaning how bright it is, its shape and where it sits in the water, without knowing the date or time or the water around it? The final CNN saw the same school pixels but not depth (a depth input was tested and did not help).

| Feature | Definition |
|---|---|
| `mean_sv_67`, `mean_sv_125` | linear mean of Sv of the school pixels, back in dB |
| `diff_125_67` | `mean_sv_125` minus `mean_sv_67` |
| `sd_sv_67`, `sd_sv_125` | standard deviation of Sv in dB of the school pixels |
| `skew_sv_67`, `skew_sv_125` | skewness of Sv in dB of the school pixels |
| `kurt_sv_67`, `kurt_sv_125` | excess kurtosis of Sv in dB of the school pixels |
| `max_sv_67`, `max_sv_125` | highest Sv in dB of the school pixels |
| `cv_sv_67` | coefficient of variation at 67 kHz: standard deviation divided by mean of linear Sv of the school pixels (Rousseau et al. 2022) |
| `mean_depth_m` | mean depth of the box pixels |
| `depth_below_surface_m` | mean depth minus DFO's surface line, so the tide is taken out (how Rousseau et al. 2022 measured depth) |
| `height_m` | depth extent of the box |
| `length_min` | time extent of the box |
| `area_m_min` | number of box pixels x sample spacing x ping interval |

17 features. The 12 regions cut off at the crop edge keep their cut off size (`clipped` column).

**Depth below surface, how it works:** for each region, take DFO's surface line (from `data/region_labels/dfo_lines.csv`, one value every 10 min) at the middle of the region and subtract it from the mean depth. For example, a school at 50 m when the tide puts the surface at 3 m is 47 m below the surface. Every region has a surface value.

**Minimum Sv is left out** (Rousseau et al. 2022 used it): the Sv features only use pixels above −70 dB, so the faintest pixel sits just above −70 dB in almost every box and would tell the model nothing.

**Analyze features:** Computes the collinearity and VIF for each rf feature following the approach of Rousseau et al. (2022). This doesnt change the RF plan just adds additional context.

- Pearson correlation: Identify linear relationships between pairs of features.
- Spearman correlation: Identify monotonic relationships, including those that are not linear.
- VIF: Identify multicollinearity by measuring how well each feature can be explained by the other features.
- Partial collinearity: Identify relationships involving combinations of features that may not be obvious from pairwise correlations.

While RF can work with correlated features, highly correlated features may contain overlapping information. This can make RF feature importance harder to interpret because the model may distribute importance between similar predictors.

VIF helps identify these relationships beyond looking at features in pairs. This analysis is for understanding feature importance rather than removing features, but can inform design changes as well.

### Set B (reported separately)

This answers: does the RF do better if it also knows when the school was seen? It gets all the information from set A + the time of day, the day of year, the sun's height and how bright the water around the school is.

| Feature | Definition |
|---|---|
| `hour` | time of day of the middle of the region, instrument clock, in hours |
| `day_of_year` | day of year of the middle of the region |
| `solar_elevation` | sun elevation in degrees at the middle of the region (`solar.py`) |
| `background_sv_67` | median Sv in dB at 67 kHz of the crop pixels outside the box, NaN left out |

## Model

- `RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample")`, sklearn defaults otherwise
- No grid search, no feature screening
- Seeds 42 to 47 (`random_state`), the same as the CNN

## Metric

- Pooled macro F1 over all 299 out of fold predictions, per seed, and the mean of the 6 seeds
- 95% interval and paired differences by resampling weeks, as in `cnn_kfold.ipynb`
- Compared with: the 67 kHz mean Sv threshold (0.860) and the final CNN (0.833)
- Differences under 0.03 are not called a difference (seed and week noise, see `notes/cnn_final.md`)
- Fold 2 holds only 24 regions (6 test weeks fell in it), so per fold scores are shown but not averaged

## Runs

1. Raw Sv, set A: the headline
2. Raw Sv, set B
3. Denoised Sv, set A: the Rousseau et al. step, only the input Sv changes

## Denoising (run 3 and the noise removal section)

Not implemented yet. There is no denoise script, no denoised Sv and no crops_denoised.npz, so run 3 cannot be run. The information listed below are just idea on how to approach. s

- Method: De Robertis and Higginbottom 2007, `echopype.clean.remove_background_noise` (echopype 0.11.1)
- Settings: `SNR_threshold = 10 dB` and `background_noise_max = −125 dB`, as Rousseau et al. 2018 (section 2.3.3) and Rousseau et al. 2022
  - `ping_num = 30` (6 min) and `range_sample_num = 90` (about 10 m) are our own choice, neither paper gives the averaging window
- Applied to the whole week Sv, then the crops are remade from the corrected Sv with the same windows
- Impulse noise: `mask_impulse_noise` with defaults (5 m bins, 2 side pings, 10 dB), counted and reported only
- Transient noise: check that `mask_transient_noise` works for an upward looking instrument at 116.5 m before using it (its default `exclude_above` of 250 m assumes a deep downward sounder)
- Report: before and after echograms per season, the change in mean Sv inside each box, and a list of regions whose mean moves by more than 1 dB
- No region is removed from any split, so the folds and the test set stay the same


## New test (exploratory): school threshold relative to the background

Not run yet. This does not replace run 1, which stays the comparison with the CNN.

We set a threshold of −70 dB so the Sv features only use the brighter pixels in each labelled region (the school) and not the faint water between the fish. The main problem is that the background water in spring is brighter than −70 dB and in autumn it is not. So in spring not all the water pixels are removed, and spring salmon are where most RF errors occur.

In Rousseau et al. (2018) a denoising step only keeps signals at least 10 dB above the instrument noise. So tyring to use that idea and set the threshold to be 10 dB above the median Sv outside the labelled region. NOT TUNED

cutoff is never lower than -70 so check if median sv is above and below. 

My concern with this is that it's basically the same as picking a threshold based on season, which we said is not ok (accoding to biologist friend). It's still a cutoff that changes with the season, it's just worked out for each region instead of picked by hand. 

Proble: faint spring schools (often salmon) could lose real fish pixels, and the features would depend partly on the season again, just in a different way. will keep -70 

Results: 
- basically did nothing, actually performed worse
- the season still matters, the model does slightly worse in spring than later in the year

So brighter water inside the boxes does not seem to be the main cause. It could be just noise, schools sitting inside the spring plankton layer (could look different), fewer salmon in spring, young salmon in spring make fainter school that look like herring.
