# SheetBridge

Generate a candidate surface label plane between two annotated slices in a papyrus stack. The output is a separate TIFF for review. It can help an annotator follow slanted sheets across a gap without tracing each intermediate plane from scratch.

On 24 public Vesuvius Challenge label stacks, when the two inputs were eight slices apart, this method missed 18,977 labeled foreground pixels versus 81,663 for signed distance interpolation. Extra foreground pixels fell from 70,170 to 57,220. No training, CT input or GPU is needed.

## Try it

Use Python 3.12 with NumPy, SciPy and Pillow (tested with 2.3.5, 1.17.0 and 13.0.0 respectively). Install curl for the optional download. Work in the repository root. Before downloading, read the [data terms](https://dl.ash2txt.org/LICENSE.txt) and confirm that your use is permitted. Use trusted inputs only.

```sh
python3 test.py
python3 fetch.py --fetch
python3 bridge.py inputs/sample_00102.tif 120 4 suggestion.tif
python3 compare.py inputs/sample_00102.tif 120 4 local.png
python3 eval_planes.py inputs held.csv rerun.csv
```

The example reads zero based pages 116 and 124. The reference page at 120 is used only in the comparison and evaluation steps. The input is a grayscale TIFF stack with byte codes 0 for background, 1 for surface and 2 for unknown. The output uses the same codes on one plane. Specify a fresh output path. For integration, call `proposal, support = bridge(a, b)` on two equally sized 2D arrays in the same coordinate system. Support is local matching strength, not calibrated confidence.

To inspect the actual masks side by side locally, compare.py shows an earlier slice copy, signed distance interpolation and SheetBridge against the hidden midpoint. White indicates correctly proposed foreground, orange marks extra pixels, cyan marks missed pixels, and gray marks ignored areas. Try sample_00484.tif at 96 with half gap 4 and sample_00910.tif at 200 with half gap 2 as well. Keep generated images local under the data terms.

## How it works

Two displaced copies of a thin sheet may have little overlap at the same coordinates. Averaging distance fields can remove the sheet entirely. Instead, for every midpoint pixel, shift the two endpoints by equal and opposite offsets, searching up to four pixels per axis in each direction. Score each alignment in a 17 by 17 window by twice the foreground overlap divided by the two foreground counts plus four. Ignore pairs containing an unknown label. Penalize longer shifts by dividing by 1 + 0.012 times squared displacement.

Keep the best valid match with at least two overlapping foreground pixels in the window. Take the union at the aligned center. Where no match is supported, output unknown unless both unshifted centers show background. Inspect candidate masks against the source volume before accepting any change.

## Real data comparison

Pooled foreground Dice on the same four withheld planes per stack, with all 24 stacks included at both spacings. Gap is the distance in slice indices between the two input planes.

| Input gap | Earlier | Later | Union | Signed distance > 0 | Signed distance ≥ 0 | SheetBridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | .83611 | .83618 | .85637 | .87781 | .90971 | **.93662** |
| 8 | .69229 | .69230 | .72669 | .76009 | .84532 | **.92612** |

The signed distance baselines average the two Euclidean fields (inside distance minus outside distance), with two conventions for ties. Both use the binary surface masks. Unknown endpoint pixels are outside these masks. SheetBridge also uses the endpoints' validity flags. All methods exclude unknown reference pixels. An abstention on true foreground counts as a miss. Dice equals twice the intersection divided by the sum of the two foreground counts.

Across the four planes pooled within each stack, SheetBridge improved Dice over both distance baselines on all 24 stacks at both gaps. At gap 4 the improvement over the inclusive baseline came from precision (.85426 to .90442) with slightly lower recall (.97287 to .97120). At gap 8 both improved. The strict baseline has higher precision at both gaps. Median time per proposal was 0.110 seconds in a three process CPU run, excluding file reads. See [per stack scores](cases.csv), [all counts](result.csv) and [summary](summary.txt).

[Inputs](held.csv) were selected from the [public surface collection](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle/labels). After inspecting three early examples, the benchmark was restricted to TIFF files after sample_00094.tif no larger than 6,000,000 bytes for download efficiency. From 331 eligible files in listing order, the sample takes the midpoint index of each of 24 equal bins, rounded down. The four center indices are 1/8, 3/8, 5/8 and 7/8 of each stack's depth, allowing for both 256 and 320 slice stacks. This selects compressed examples and may bias the result. The files may share scrolls. No inference of independent scroll counts is intended.

These are interpolated label suggestions. The test measures recovery of withheld annotations, not ink detection, raw CT segmentation, proof of winding continuity or time saved by people. Nearby parallel layers can be confused. Strong curvature or shifts beyond the search radius can leave gaps or join sheets. Avoid recursive propagation without review.

## Attribution and disclosure

Source: [Vesuvius Challenge surface labels](https://scrollprize.org/data_datasets). Where applicable, data used in this work were obtained from the EduceLab-Scrolls dataset, Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). No source data, derived masks or hidden text are distributed here. The MIT license covers the software and accompanying documentation only.

This independent project was developed, documented and tested with OpenAI Codex. The measurements come from actual runs. No human annotation work or adoption is claimed.
