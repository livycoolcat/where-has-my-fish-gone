# Where has my fish gone: Acoustic classification of Fish from Moored Echosounder Data

**Team:** Olivia Whitelaw, Amanda Tu, Ali Stein-Gagnon, Carson Underhay

## 1. Project Overview

Acoustic surveys are widely used to monitor fish stocks and zooplankton [1]. Primitive research into acoustic fish detection dates back to 1929, when sound waves were used to detect goldfish in a pond [2]. Modern echosounders transmit sound waves and record returning echoes to study the distribution and abundance of aquatic organisms. For example, Rousseau et al. [3] used fixed, autonomous Acoustic Zooplankton Fish Profilers (AZFPs) to monitor juvenile salmon migration in the Discovery Islands and Johnstone Strait, British Columbia.

Acoustic data analysis remains time-consuming and requires expert knowledge to classify biological targets from noise and other acoustic signals [4]. This limits the efficiency of processing large datasets. Our project aims to develop models to classify fish targets in labelled AZFP data provided by Fisheries and Oceans Canada (DFO). This involves preprocessing and standardizing the data, developing models informed by existing research, and evaluating their performance. 

## 2. Problem Statement

This project builds and compares two classifiers that label echogram regions from a single DFO moored echosounder site as herring or salmon: a random forest (RF) trained on per-region acoustic, shape, and context features, and a convolutional neural network (CNN) trained on multi-frequency echogram images. Both models are trained and evaluated on the same data split, so their performance can be directly compared. As stretch goals, we will test how well both models generalize to a second, unseen site without retraining.

## 4. Dataset Description

### Data Collection

The data were provided by Fisheries and Oceans Canada (DFO) and were collected by an autonomous Acoustic Zooplankton Fish Profiler (AZFP; ASL Environmental Sciences) moored on the seafloor in the Malaspina Strait, British Columbia. The instrument was deployed at a depth of 117 m looking upward and recorded continuously at 67 and 125 kHz from 1 March 2025 to 1 March 2026. Acquisition settings are listed in Table 1. They were taken from the deployment's `.XML` and `.DPL` files and remained constant over the year. The raw data consist of 8,745 hourly `.01A` files, totalling about 31 GB.

**Table 1.** Acquisition settings of the Malaspina Strait AZFP deployment (March 2025–March 2026). Pulse durations are given for 67 kHz / 125 kHz.

| Parameter | Value |
|---|---|
| Frequencies | 67, 125 kHz |
| Ping interval | 12 s |
| Pulse duration | 500 µs / 300 µs |
| Digitization rate | 40 kHz |
| Range bin size | 0.109 m |
| Range bins | 1,192 |
| Maximum range | 129.7 m |
| Instrument depth | 117 m | 

### Labelled Regions

DFO analysts annotated the data in Echoview, producing weekly region files (`.evr`) and surface and bottom lines (`.evl`). These contain 427 labelled regions (Table 2). Hake and krill/zooplankton have too few examples to train on, so we use the 352 herring and salmon regions (excluding week44_r14).

**Table 2.** DFO-labelled analysis regions in the Malaspina Strait deployment, by class.

| Class | Regions |
|---|---:|
| Herring | 217 |
| Salmon | 136 |
| Unclassified | 70 |
| Krill/zooplankton | 3 |
| Hake | 1 |
| **Total** | **427** |

## 5. Proposed Methodology

- **Label verification:** count DFO labelled regions per species
- **Acoustic processing:** convert raw AZFP data to Sv; remove bad pings, the surface boundary and background noise; separate day and night
- **Region extraction:** match DFO's labelled regions to cleaned data; compute the dB different
- **Classification models:** random forest on per-region features vs a CNN on region images, using the same train/ test split
- **Evaluation:** per class precision, recall and F1; RF vs CNN comparison

## 6. Tools and Technologies

- **Python and Echopype:** Echopype is an open-source Python library for interoperable and scalable echosounder data processing [5]. It supports conversion of raw AZFP echosounder data files (.01A) into standardized NetCDF datasets which can then be analyzed and processed [6]. It allows for integration with Python machine learning libraries which makes it suitable for this project.
- **Echofilter:** open-source deep-learning tool that detects the surface in upward looking echosounder data 
- **Xarray, Dask and Zarr:** Echopype is built on xarray; Zarr stores data in compressed chunks and Dask processes those chunks in parallel [5]
- **NumPy, Scipy and scikit-image:** used for array processing, filtering and morphological operations
- **Pvlib or astral:** calculate solar elevation from ping timestamps and mooring coordinates
- **Pytorch and torchvision:** used to build and train CNN
- **Pytorch-grad-cam:** Grad-CAM heatmaps for the CNN
- **GPU access**

## 7. Evaluation Metrics

- Balanced Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Learning curve

## 8. Timeline

| Weeks | Tasks |
|---|---|
| 1-2 | Preparation of dataset |
| 3-4 | Model training and tuning |
| 5 | Evaluation |
| 6 | Wrap up, final report and presentation |

## 9. Related Work

- **Rousseau et al. [1]:** DFO study using a seafloor-mounted, upward-looking, multi-frequency AZFP in Okisollo Channel (Discovery Islands), the same setup as our data. A random forest on per-school acoustic, shape and depth features separated juvenile salmon from herring with 98% accuracy, using daytime data only, background noise removal and a multi-frequency fish mask. Our RF baseline, feature set and fish mask follow this paper. 
- **Marques et al. [7]:** Uses Mask R-CNN to outline herring and juvenile salmon schools in 67 kHz echograms from DFO's seafloor AZFP in Okisollo Channel, with 153 herring and 252 salmon examples. Training from scratch performed poorly, so the model started from pretrained weights (transfer learning), which supports our use of a pretrained ResNet-18. 
- **Slonimer [4]; Slonimer et al. [8]:** Trains a U-Net to label every echogram pixel as herring, salmon, bubbles, surface or background, using AZFP data at 67, 125, 200 and 455 kHz stacked as input channels plus depth and solar elevation channels. Reached F1 scores of 93.0% (herring), 87.3% (salmon) and 86.5% (bubbles), and the added depth and solar elevation channels improved accuracy. Source for our fixed dB scaling, context channels and surface detection approach. 
- **Pala et al. [9]:** Their model first learns from unlabelled echogram patches, then is fine-tuned on the few labelled ones. Open-source code exists. Relevant because most of our year-long recordings are unlabelled. 


## 10. Individual Objectives

### Olivia Whitelaw

**Preprocessing**

**Objective 1: Data inventory and label audit**
- PI1 (basic, done): Parse all 53 weekly `.evr` files into a region table and count regions per class and week
- PI2 (basic, done): Extract settings and calibration from every month's `.XML`/`.DPL` files and flag inconsistencies
- PI3 (basic, done): Sort the `.01A` files into weekly folders matching the `.evr` weeks
- PI4 (expected, done): Complete the Sv calibration table by cross-checking with the `.ECS` file
- PI5 (expected, done): Confirm that region times and depths align with the Sv echograms, including the clock time zone

> All 53 weekly Echoview region files were parsed into a single table of 1,054 regions, recording each region's time span, depth range, class and type (PI1). Each file was checked against its expected weekly time window, and all 53 were consistent. After keeping only analysis regions labelled herring or salmon, 352 regions remained (216 herring, 136 salmon). One herring region (Week44_r14) was excluded: it was drawn before the night was cut from the echogram, so Echoview stretched it across about 18 hours, and its real times cannot be recovered. Instrument settings and calibration values were extracted from every month's .XML and .DPL files (PI2). They were constant over the deployment. The only disagreement was the averaged burst pings setting between the two file types, which has no effect with one ping per burst. The raw files were sorted into weekly folders so that each week of Sv data matches its region file (PI3).
> The Sv calibration table is complete (PI4). The transducer coefficients matched DFO's Echoview calibration files in all 12 months, and each month's sound speed and absorption were taken directly from those files, so salinity did not need to be estimated. Echopype's default Sv offset was set to 0 dB to match DFO's Echoview processing. The instrument depth was set to 116.5 m from the co-located RBR logger (monthly means 116.4 to 116.7 m), rather than the 110 m in the file header.
> Region alignment is confirmed (PI5). With depth computed as 116.5 m minus range, DFO's regions line up with schools on the Sv echograms. The instrument clock has no time zone and no daylight saving: DFO's daytime windows shift by exactly one hour on the daylight saving dates. Those windows fit UTC−8 and UTC−7 equally well, so the offset was taken from a comparison of tide times in the surface echo with tide predictions at three nearby stations, which gave UTC−7. With this offset, all 352 labelled regions fall in daylight. The audit also found 24 herring regions drawn partly above DFO's own surface exclusion line. The surface mask was raised over these schools so they are not cut off.

**Objective 2: Boundary removal**
- PI1 (basic, done): Flag and remove bad pings, gaps and Echoview "bad data" regions
- PI2 (basic, done): Mask the surface and near-field using the `.evl` lines where they exist
- PI3 (expected, not needed): Detect the surface automatically for periods without `.evl` lines, first testing Echofilter [10] and then a detector based on the high-frequency Sv gradient [4]
- PI4 (expected, not needed): Validate automatic surface detection against the existing `.evl` lines
- PI5 (advanced, not needed): Mask the seafloor or obstructions if they appear in the echograms

> A bad-data mask was built for each week on the same grid as the Sv data (PI1). All 626 bad-data regions from DFO's region files were masked on both frequencies: 159 whole-ping regions, most under two minutes, which DFO attribute to boats passing over the mooring, 467 regions near the transducer between August 2025 and February 2026, whose cause is unknown.
> All data after 16:59 on 1 March 2026 were also masked, because the signal was lost then. Empty raw files were skipped when reading, and missing pings became no data in the model inputs.
> The surface and near field were masked with DFO's own exclusion lines (PI2). These came from DFO's Echoview cell exports, one line depth per 10 min interval, rather than .evl files, and were interpolated to each ping.
> The surface line ranged from −0.94 to 13.99 m.
> The near-transducer line was 110 m deep, 6.5 m from the transducer.
> DFO drew 24 herring regions partly above their own surface line. There, the line was raised to the top of the school, by up to 1.5 m, so labelled schools were not cut. In the CNN inputs, the surface is cut flat across each image, so the raised line does not reveal where the label is.
> Automatic surface detection was not needed (PI3, PI4). DFO's lines cover their whole daytime window, and every labelled region lies inside it. Daytime pings more than 60 minutes from any DFO line were masked instead, because their surface could not be removed. In practice, this affects the last hour before sunset in winter, and no labelled region. The seafloor never appears, because the instrument sits on the seafloor looking up, so the only obstruction like feature is the near-transducer bad data already masked under PI1 (PI5).

**ML: CNN**

**Objective 3: Build the CNN image dataset**
- PI1 (basic, done: Extract the cleaned Sv inside each labelled region as a fixed-size image
- PI2 (basic, done): Stack Sv at 67 kHz, Sv at 125 kHz and their difference as input channels, using one fixed dB range for all images
- PI3 (expected, not needed): Sample "no fish" background images from empty water
- PI4 (expected, done, did not help): Add data augmentation (crop shifts, time flips and small level offsets) to compensate for the small number of labelled regions
- PI5 (advanced, partly done, did not help): Add context channels for depth below the surface and solar elevation, which improved accuracy in previous work [8]

> One fixed window of Sv was cut around each of the 352 labelled regions (PI1): 64 pings by 512 samples, about 13 minutes by 57 m, centred on the region, for both frequencies.
> The window is the same size for every region, so school size and shape stay comparable, rather than each region being stretched to fill the image.
> Masked pixels and missing pings become no data. The surface mask is cut flat across each window, so the raised surface line cannot show where the label is.
> The CNN uses the central 32 pings by 256 samples.
> In the final model, every pixel outside DFO's box is set to no data, so only the labelled school is seen.
> Sv is clipped to one fixed range for all images, −75 to −20 dB, and the difference to +-20 dB, so differences in backscatter strength between species are preserved [4].
> Each channel is scaled to 0 to 1, resized to 224 by 224 pixels and normalised for the ResNet18 (ImageNet pretrained).
> Background images were not needed (PI3), because the task is herring against salmon, with no "no fish" class.
> Augmentation, intensity jitter and test-time shifts were tested on the same cross-validation folds (PI4), and none improved the score.
> A depth input was also tested and did not help (PI5). Solar elevation was not added: every labelled region is in daylight, so it would mostly encode the season.

### Amanda Tu

**Preprocessing**

**Objective 1: Noise removal**
- PI1 (basic): Apply background noise removal to the Sv data
- PI2 (basic): Produce before/ after echograms
- PI3 (expected): Add transient and impulse noise filtering
- PI4 (expected): Measure how many labelled regions remain after each cleaning step

**Objective 2: Train the CNN**
- PI1 (basic, done): Fine-tune a pretrained CNN (ResNet-18) on the shared split
- PI2 (basic, done approach changed): Apply regularization and early stopping to prevent overfitting
- PI3 (expected, not done): Use a hierarchical output: the model decides in stages (fish or not, then herring or salmon, then adult or juvenile salmon, if enough labels), so "Unclassified" regions still train the first decision
- PI4 (expected, partly done): Report per-class precision, recall, F1 and confusion matrices on the same test set as the RF
- PI5 (advanced, chose not to do): Use hierarchical output to stop at broader label when the model is unsure, and measure how accuracy changes when it's allowed to answer less specifically

> An ImageNet-pretrained ResNet18 was fine-tuned with all layers trained and a new two-class head, for herring against salmon (PI1). It used Adam with a learning rate of 10^-4 and batches of 32.
> Instead of one shared split, the model was evaluated with blocked five-fold cross-validation. Whole weeks were held out together (299 regions in 33 weeks), and each species was balanced per season across folds.
> Held-out test set: a separate test set of 53 regions was set aside and has not been scored.
> Seeds: every setting was run with six random seeds
> Weight decay (10^-4) was used for regularisation (PI2)
> Early stopping was replaced by a fixed seven epochs, the median best epoch across the baseline's folds.
> Freezing the backbone and lowering its learning rate were also tested, and neither helped.
> The hierarchical output was not built (PI3, PI5) because there are no adult or juvenile labels. The unclassified regions were not used, so the task stayed two-class.
> Results so far, on the cross-validation folds (PI4). The final CNN, which sees only the pixels inside DFO's box, scored:
> 1. a pooled macro F1 of 0.833 and an AUC of 0.916, as the mean of six seeds
> 2. on average per seed, 160 of 184 herring (recall 0.87) and 92 of 115 salmon (recall 0.80) correct
> This is below the 67 kHz mean Sv threshold baseline (0.860) :(

### Ali Stein-Gagnon

**Preprocessing**

**Objective 1: Day/ night separation and fish masking**
- PI1 (basic, done): Calculate solar elevation from each ping's timestamp and mooring coordinates
> Solar elevation was calculated for every ping from its timestamp and the mooring coordinates, using the NREL Solar Position Algorithm in pvlib. Checking this showed that the instrument clock is fixed all year with no daylight saving, at UTC−7. That offset came from a comparison with tide times, because DFO's daytime windows couldn't tell UTC−8 from UTC−7.
- PI2 (basic, done, approach changed): Separate day and night data
> Daytime was defined as the sun above 0 deg. Instead of filtering out night data, we checked that all 352 labelled regions fall in daylight, so both models train and test on daytime data only. Night data stays in the Sv files but has no labels, so it is never used.
- PI3 (expected, done): Compute the dB difference between the two frequencies
> The dB difference (125 kHz - 67 kHz) is computed for every crop and given to the CNN as its third input channel.
- PI4 (expected, not done): Apply multi-frequency mask to separate fish from background [1]
> No multi-frequency fish mask was applied. Instead, a bad-data mask removes DFO's bad regions, the surface and near-transducer zones, and data after the end of deployment. The frequency difference is given to the CNN directly, so it can learn its own use of it.
- PI5 (advanced, not done, decided not to do): Use the fish mask to remove background pixels inside each labelled region before the images are made
> Background pixels inside the labelled regions were not removed. The closest step is the final CNN's box only setting
> Made an attempt to create a fish mask that removes krill, zooplankton, "brighter" water (which is part of the reason spring months where doing poorly). This went poorly because pixels that fall within the mask range often overlap with the fish region and it's not worth loosing parts of the fish region to mask the background. 


**ML: Random Forest**

**Objective 2: Feature Extraction**
- PI1 (basic): Per-region features: mean Sv at 67 and 125 kHz, Sv (67-125 kHz), mean depth, height, length, area
- PI2 (basic): Add context features: time of day, day of year, solar elevation, depth below surface
- PI3 (expected): Add shape and texture features: Sv variability, skewness, kurtosis
- PI4 (expected): Correlation/VIF screening to remove redundant features (following Rousseau et al. [1])
- PI5 (advanced): Compare with Echoview's "analysis by region" school descriptor export if DFO has one

**Objective 3: Explore CNN variants**
- PI1 (basic, done): Backbone vs full fine-tuning
- PI2 (basic, partly done): Compare using 67 kHz only vs both frequencies plus their difference
- PI3 (expected): Plot CNN accuracy against the number of training regions for comparison with the RF
- PI4 (advanced): Use Grad-CAM heatmaps to check that the CNN focuses on the school rather than the surface or background

> Eleven variations were tested on the same week-blocked cross-validation folds, with the training settings fixed in advance:
> 1. augmentation
> 2. test-time shifts
> 3. a frozen backbone
> 4. a lower backbone learning rate
> 5. no difference channel
> 6. a lower dB floor
> 7. dB jitter
> 8. box only
> 9. a depth input
> None beat the 67 kHz mean Sv threshold baseline (0.860)
> Lowering the backbone learning rate to 10^-5 was the only variation that probably made the model worse (−0.035)

> Removing the difference channel made no clear difference (PI2)

### Carson Underhay

**Preprocessing**

**Objective 1: Shared train/ validation/ test splits**
- PI1 (basic, done): Split the data by deployment week so no week appears in more than one set
- PI2 (basic, done): Save one split file used by both the RF and the CNN
- PI3 (expected, done): Report the number of regions per species in each split
- PI4 (expected, done): Flag species with too few regions for the CNN
- PI5 (advanced, done): Set up grouped cross-validation by week for more reliable scores on small classes

> The 352 regions were split by whole weeks, with each species balanced per season (PI1). Splits are saved as frozen tables in `data/splits/` and reused by both models (PI2).

| Set | Herring | Salmon |
|---|---|---|
| Train | 151 | 95 |
| Validation | 33 | 20 |
| Test | 32 | 21 |

> Only herring and salmon have enough regions. Unclassified (70), krill (3) and hake (1) were left out, and salmon is the smaller class (PI4). The 53 test regions are held out. The other 299 (33 weeks) are used in week-grouped five-fold cross-validation with six seeds (PI5).

**ML: Random Forest**

**Objective 2: RF training and tuning**
- PI1 (basic): Baseline RF on the shared split
- PI2 (basic): Class weighting or balanced sampling for imbalanced classes
- PI3 (expected): Hyperparameter tuning with grouped cross-validation (never random folds)
- PI4 (expected): Per-class precision, recall, F1 and confusion matrices
- PI5 (advanced): Reproduce Rousseau's random-split setup [1] next to the week-held-out split to measure how much a random split inflates scores

**Objective 3: Interpretation**
- PI1 (basic): Rank feature importance
- PI2 (basic): Check whether depth or date dominate predictions, which would suggest that the model relies on position and season rather than acoustic cues
- PI3 (expected): Identify which species are most often confused
- PI4 (expected): Show example echograms of correctly and incorrectly classified regions
- PI5 (advanced): Plot RF accuracy against the number of training regions for comparison with the CNN

## 11. References

[1] S. Rousseau, S. Gauthier, C. Neville, S. Johnson, and M. Trudel, "Acoustic classification of juvenile Pacific salmon (*Oncorhynchus* spp) and Pacific herring (*Clupea pallasii*) schools using random forests," *Front. Mar. Sci.*, vol. 9, Art. no. 857645, 2022, doi: 10.3389/fmars.2022.857645.

[2] K. A. Johannesson and R. B. Mitson, *Fisheries Acoustics: A Practical Manual for Aquatic Biomass Estimation*, FAO Fisheries Tech. Paper No. 240. Rome, Italy: Food and Agriculture Organization of the United Nations, 1983. [Online]. Available: https://www.fao.org/4/x5818e/x5818e00.htm

> Foundational FAO manual on using echosounders to estimate fish biomass, including the early history of acoustic fish detection cited in our overview.

[3] S. Rousseau, S. Gauthier, S. Johnson, C. Neville, and M. Trudel, "Juvenile salmon acoustic monitoring in the Discovery Islands, British Columbia," Fisheries and Oceans Canada, Can. Tech. Rep. Fish. Aquat. Sci. 3277, 2018. [Online]. Available: https://publications.gc.ca/collections/collection_2018/mpo-dfo/Fs97-6-3277-eng.pdf

[4] A. Slonimer, "Automatic classification of fish and bubbles at pixel-level precision in multi-frequency acoustic echograms using U-Net convolutional neural networks," M.S. thesis, Univ. of Victoria, Victoria, BC, Canada, 2022. [Online]. Available: http://hdl.handle.net/1828/13850

[5] W.-J. Lee, L. Setiawan, C. Tuguinay, E. Mayorga, and V. Staneva, "Interoperable and scalable echosounder data processing with Echopype," *ICES J. Mar. Sci.*, vol. 81, no. 10, pp. 1941–1951, 2024, doi: 10.1093/icesjms/fsae133.

> Paper from the Echopype developers describing the open-source Python package that converts raw echosounder data (including AZFP) into a standard netCDF/Zarr format and computes Sv. Built on xarray with Dask, so it scales from a laptop to the cloud for large datasets like ours.

[6] Echopype Developers, "Converting raw files," Echopype documentation, 2024. [Online]. Available: https://echopype.readthedocs.io/en/stable/convert.html#supported-raw-file-types

> Technical documentation listing the raw file types Echopype supports, including AZFP (.01A) files, which require the deployment's .XML file for conversion via the `sonar_model="AZFP"` setting.

[7] T. P. Marques et al., "Instance segmentation-based identification of pelagic species in acoustic backscatter data," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2021. [Online]. Available: https://openaccess.thecvf.com/content/CVPR2021W/PBVS/papers/Marques_Instance_Segmentation-Based_Identification_of_Pelagic_Species_in_Acoustic_Backscatter_Data_CVPRW_2021_paper.pdf

[8] A. L. Slonimer et al., "Classification of herring, salmon, and bubbles in multifrequency echograms using U-Net neural networks," *IEEE J. Ocean. Eng.*, vol. 48, no. 4, pp. 1236–1254, 2023, doi: 10.1109/JOE.2023.3272393.

[9] A. Pala, A. Oleynik, K. Malde, and N. O. Handegard, "Self-supervised feature learning for acoustic data analysis," *Ecol. Inform.*, vol. 84, Art. no. 102878, 2024, doi: 10.1016/j.ecoinf.2024.102878.

[10] S. C. Lowe et al., "Echofilter: A deep learning segmentation model improves the automation, standardization, and timeliness for post-processing echosounder data in tidal energy streams," *Front. Mar. Sci.*, vol. 9, 2022, doi: 10.3389/fmars.2022.867857.

> Echofilter is an open-source deep-learning tool that draws boundary lines you'd otherwise draw by hand in Echoview for upward-looking moorings. It was trained on Simrad EK80 data, not AZFP, so signal and noise will differ and it might work less well without retraining.

[11] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

> Introduces the random forest, a classifier that combines many decision trees trained on random subsets of the data and features. It is the baseline model we compare against the CNN.

[12] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

> Introduces ResNet, a CNN architecture. ResNet-18, the smallest version, is the pretrained backbone we fine-tune for species classification.

[13] OSOceanAcoustics, *Echoregions*. GitHub. [Online]. Available: https://github.com/OSOceanAcoustics/echoregions

> Open-source Python library that reads Echoview region (`.evr`) and line (`.evl`) files and converts them into masks aligned with Echopype Sv data. Links DFO's Echoview labels to our processed data.

[14] A. Rezvanifar et al., "A deep learning-based framework for the detection of schools of herring in echograms," presented at the NeurIPS 2019 Workshop on Tackling Climate Change with Machine Learning, 2019, arXiv:1910.08215. [Online]. Available: https://arxiv.org/abs/1910.08215

> A two-stage system on AZFP data from Discovery Passage, BC: a rule-based detector (median filtering, adaptive thresholding, morphological opening/closing, dropping small or flat blobs) proposes regions, then a CNN classifies each as herring or background. DenseNet201 performed best (F1 ~ 0.82).

[15] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.

> Introduces Grad-CAM, which produces a heatmap showing which parts of an image a CNN relied on for its prediction. We use it to check that our CNN focuses on the fish school rather than the surface or background.

[16] I. Reda and A. Andreas, "Solar position algorithm for solar radiation applications," *Sol. Energy*, vol. 76, no. 5, pp. 577–589, 2004, doi: 10.1016/j.solener.2003.12.003.
