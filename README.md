# SheetBridge 2

Fill a gap between two annotated papyrus surfaces. Get a stack of proposed labels and a second stack showing where the candidate paths disagree. Neither file changes the original annotations. This runs on a CPU with no model training or CT input.

**New in this revision.** [SheetBridge 1](https://github.com/yajays/sheetbridge/tree/953b8021962a442c85046847dc321cb20a79c211) could propose only the middle slice. Version 2 estimates every interior slice directly from the two observed planes. It keeps multiple possible paths and uses their votes to prioritize manual review. No predicted slice becomes an input to the next.

On **24 additional Vesuvius Challenge label stacks**, full interval foreground Dice rose from **0.92097 to 0.93478** compared with applying v1 recursively. Total pixel errors fell **21.2%**. Precision increased and recall decreased. Review missed thin structures carefully, especially where two layers run close together.

![Pooled Dice by stack for each of the 24 additional files](validation.svg)

## Try an eight slice interval

Use Python 3.12, NumPy, SciPy and Pillow. We tested NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. Run these commands from the repository root. Before downloading, read the [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt) and verify your use is allowed. The optional downloader uses curl. Supply only trusted TIFF files.

```sh
python3 test.py
python3 test_ribbon.py
python3 fetch.py --fetch
python3 ribbon.py inputs/sample_00102.tif 116 124 review_00102
python3 review_grid.py inputs/sample_00102.tif 120 8 local.png
```

The first and last page indices are inclusive and zero based. Page 0 of each output corresponds to source page 117, and page 6 to source page 123. Use a fresh output directory.

* **proposals.tif** contains one uint8 plane per missing slice. Label 0 means background, 1 surface and 2 unknown.
* **review.tif** contains float32 disagreement values. Start with values of 0.8 or higher and inspect unknown areas separately. A NaN denotes an unknown label. Agreement cannot establish correctness. Check against the CT before accepting edits.
* **local.png** is a retrospective comparison for a stack with reference labels. Each row compares signed distance, recursive v1, v2 and the review flags. Orange marks extra foreground, cyan marks misses and yellow marks review locations. Keep generated images local under the data terms. For other cases try sample_00143.tif at page 96, sample_00265.tif at page 120 and sample_00903.tif at page 200 after downloading the additional set.

For Python integration call `labels, disagreement = ribbon.interpolate(a, b, gap)` with equally shaped 2D label arrays in the same coordinates. The output shape is `(gap - 1, height, width)`. Use small gaps. The real data tests cover 4 and 8 only.

## Results on the additional 24 stacks

All interior planes are scored. The comparison uses the same two annotations in each method. The signed distance baseline interpolates Euclidean distance fields linearly with zero counted as foreground. Recursive v1 uses midpoint proposals to bisect each remaining gap. The original midpoint tool is unchanged.

| Input gap | Predictions | Signed distance Dice | Recursive v1 Dice | v2 Dice | Files improved over v1 | v1 / v2 median seconds per gap |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 288 | 0.90786 | 0.93481 | **0.94524** | 24 of 24 | 0.315 / 0.225 |
| 8 | 672 | 0.85199 | 0.91514 | **0.93029** | 24 of 24 | 0.747 / 0.351 |

| Both gaps pooled | Precision | Recall | Extra pixels | Missed pixels | Total errors |
|---|---:|---:|---:|---:|---:|
| Recursive v1 | 0.87146 | **0.97644** | 761,806 | **124,597** | 886,403 |
| v2 | **0.92375** | 0.94608 | **413,052** | 285,214 | **698,266** |

The v2 review threshold flagged **3.44% of known reference pixels** and covered **70.26% of v2 errors**. The denominator includes all known background. This measures concentration of errors, not human correction time. The threshold uses only predictions. Reference labels are used for scoring.

For a rough connectivity check, the additional set had 8 excess joins and 5 excess splits for v1 versus 5 and 1 for v2. At gap 4 alone, v2 had one additional split. Counts are small. These are component overlap events, not verified winding changes. We make no claim about physical sheet identity, ink detection or improved reading accuracy.

### Direct comparison with the original entry

We reproduced the original midpoint counts in all 192 cases using the same 24 files and target locations. We used this first collection for development. The extra 24 files above were reserved for evaluation.

| Midpoint only, original files | v1 Dice | v2 Dice | v1 recall | v2 recall |
|---|---:|---:|---:|---:|
| Gap 4 | 0.93662 | **0.94404** | 0.97120 | 0.96011 |
| Gap 8 | 0.92612 | **0.93415** | 0.96178 | 0.94948 |

## Method

For each pixel p on the midpoint grid consider a path from p − d to p + d. The default search uses all 81 integer vectors with each component from −4 to 4. Ignore pairs where either endpoint is unknown. In a 25 × 25 window let C count foreground pairs and S count foreground votes from the two aligned masks. Require at least two foreground pairs and assign the path weight

```text
weight = (2 C / (S + 4) / (1 + 0.02 ||d||²))⁹
```

At fraction t of the interval, send that weight to p + (2t − 1)d using bilinear weights. Send the same mass times the interpolated endpoint foreground votes to a second accumulator. Divide the second accumulator by the first to get a vote fraction q. Mark a surface at q ≥ 0.475. Report disagreement as 4q(1 − q). It has no probability calibration. Without support return unknown unless both unshifted endpoints are background. Identical planes are copied exactly.

Motion beyond the search radius, nearby sheets, missing labels, strong curvature or features visible only between endpoints can break the path assumptions. The review channel can miss systematic errors. The current implementation uses memory proportional to the number of proposed planes.

## Reproduce the experiment

```sh
python3 fetch.py --fetch --extra
python3 benchmark.py inputs rerun.csv held.csv extra.csv --workers 6
python3 summarize.py rerun.csv > rerun_summary.csv
```

* [Original manifest](held.csv) and [additional manifest](extra.csv) refer to the [public surface labels](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle/labels). Together they use 410.5 MB. For the additional set we excluded the original files and names through sample_00094.tif. We sorted the remaining files by path within each size group, above 6,000,000 bytes (468 files) and at or below that size (307 files). For each group we chose 12 positions using zero based index floor((i + 0.5) × N / 12) for i from 0 to 11. Twelve additional files exceed the original size limit. Different files can share a source scroll.
* For each stack, centers are at 1/8, 3/8, 5/8 and 7/8 of depth. Each gap has its own two observed endpoints. All interior labels are hidden from inference. Each set has 960 predictions covering 672 distinct reference planes because the two spacings overlap. No claim of independent observations is made.
* [Detailed counts](full.csv) and [summaries](report.csv) cover both collections. The field `held` identifies the original development files, `extra` the new evaluation files. Micro Dice is 2TP/(2TP + FP + FN). Unknown references are ignored. Abstention on a true surface counts as a miss. Per file wins pool all relevant planes within each file.
* For each interval we label connected foreground components in the known interior volume using six neighbors. Two components correspond if they overlap by at least ten voxels. Each additional reference component assigned to one prediction counts as an excess join. Reversing the roles yields splits. These counts and elapsed seconds appear once per interval on offset 1. Timings exclude file reads and use six concurrent workers. Rerun times will vary.
* [Original measurements](result.csv), [v1 per file scores](cases.csv), [v1 documentation](https://github.com/yajays/sheetbridge/blob/953b8021962a442c85046847dc321cb20a79c211/README.md) and the original CLI remain available.

## Attribution

Data used in this work were obtained from the EduceLab-Scrolls dataset where applicable. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). See the [Vesuvius Challenge datasets](https://scrollprize.org/data_datasets).

The MIT license covers our software and documentation. Source images, masks and hidden text are excluded. OpenAI Codex implemented the software, ran the experiments and prepared the documentation. No human annotation or adoption is claimed.
