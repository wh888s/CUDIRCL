# CUDIRCL

**Multi-client diagnostic image reconstruction and analysis via proxy sharing in unified deep models**

PyTorch reference code for CUDIRCL. Each experiment is contained in one script and can be run through `main.py` or directly.

## Experiments

| Experiment | Script | Clients |
| --- | --- | --- |
| T1 CT reconstruction and T6 external-client adaptation | `T1_T6_ct_reconstruction.py` | 1–6 |
| T1 clinical CT denoising | `T1_ct_denoising.py` | 25–28 |
| T2 MRI reconstruction | `T2_mri_reconstruction.py` | 7–10 |
| T3 abdominal multi-organ CT segmentation | `T3_ct_segmentation.py` | 11–14, 3 |
| T4 prostate MRI segmentation | `T4_mri_segmentation.py` | 15–20 |
| T5 peripheral blood cell classification | `T5_pathology_classification.py` | 21–24 |
| T7 segmentation with and without proxy DP | `T7_privacy_protection.py` | 15–20 |

## Installation

Use Python 3.12. Install matching PyTorch and torchvision builds for your CUDA environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

CT segmentation uses [nnU-Net v1](https://pypi.org/project/nnunet/1.7.1/); MRI reconstruction uses [fastMRI](https://pypi.org/project/fastmri/0.3.0/). CT reconstruction uses precomputed FBP inputs and a native differentiable backprojection layer.

## Data

| Task | Data type | Source |
| --- | --- | --- |
| T1 / T6 reconstruction | CT sinograms and images | NIH-AAPM-Mayo, Low-Dose CT Image and Projection Data, AbdomenCT-1K, CTSpine1K; two private hospital cohorts for T6 |
| T1 denoising | Real low-dose CT images | Four private hospital cohorts |
| T2 | T1-weighted brain MRI k-space/images | fastMRI, M4Raw, Calgary-Campinas-359, BraTS |
| T3 | Abdominal CT volumes and organ masks | CHAOS-CT, BTCV, WORD, AMOS, AbdomenCT-1K; annotations from AbdomenAtlas 1.0 |
| T4 / T7 | T2-weighted prostate MRI and masks | PROMISE12 (BIDMC/HK), I2CVB, NCI-ISBI 2013 (ISBI/ISBI15), MSD |
| T5 | RGB peripheral blood cell images | PBC dataset, Hospital Clinic of Barcelona |

## Usage

```bash
python main.py --help
python main.py T2_mri_reconstruction --help
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest split.csv --output runs/ct
python main.py T1_T6_ct_reconstruction test --data-root DATA --manifest split.csv --output runs/ct
```

Run from the repository folder using prepared data and split manifests. Select a script name without `.py`; use its `--help` for task-specific options. For T6, add `--task T6` and optionally `--initialize-from` with a T1 checkpoint.

## CT ablations

Use the same T1 manifest for the Figure 8 runs. The isolated CL-SI mode trains one model per client on its own split. The fully shared mode passes the whole dual-domain model through the client sequence and shares its learnable backprojection gain. Each client supplies its own acquisition geometry. The fully shared run selects one checkpoint by the mean validation score across the four clients.

```bash
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest t1_split.csv --output runs/fig8-clsi --training-mode cl-si
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest t1_split.csv --output runs/fig8-shared --training-mode fully-shared
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest t1_split.csv --output runs/fig8-fixed --fixed-order
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest t1_split.csv --output runs/fig8-cudircl
```

Use `--fixed-order` with `--training-mode fully-shared` to select a fixed client sequence for that configuration. The Table 9 backbone settings use CUDIRCL and are selected with `--backbone-setup 1` through `--backbone-setup 5`.

| Setup | Projection model | Image model | Proxy |
| --- | --- | --- | --- |
| 1 | ResNet | ResNet | ResNet |
| 2 | U-Net | U-Net | ResNet |
| 3 | Deeper ResNet | Deeper U-Net | ResNet |
| 4 | #1 Deeper U-Net; #2 Deeper ResNet; #3 U-Net; #4 ResNet | #1 Deeper ResNet; #2 Deeper U-Net; #3 U-Net; #4 ResNet | ResNet |
| 5 | ResNet | ResNet | U-Net |

```bash
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest t1_split.csv --output runs/table9-setup4 --backbone-setup 4
python main.py T1_T6_ct_reconstruction test --data-root DATA --manifest t1_split.csv --output runs/table9-setup4
```

The deeper residual variants use 12 blocks. The projection U-Net uses three encoder/decoder stages (four in its deeper variant) with detector-axis filters and additive skips. The image U-Net uses four resolution levels (five in its deeper variant). The U-Net proxy retains geometry-conditioned feature modulation.

Test reconstructs the selected backbone from checkpoint metadata and loads its weights strictly. A missing or differing filter tag is reported as a warning. Exports record the checkpoint tag and the filter applied by the current inference code.

## T2 undersampling masks

For retrospective MRI data, `--generate-mask` creates a centered binary mask for each k-space grid shape. The generator rasterizes full radial spokes at a golden-angle increment of about 111.246 degrees, keeps a fully sampled square auto-calibration region (ACS), and meets the nearest integer sample count for nominal `R=10`, including the ACS. The default ACS is 7 by 7 and the first spoke is horizontal. Use `--mask-acs-width` and `--mask-rotation-deg` to record different settings explicitly.

```bash
python main.py T2_mri_reconstruction train --data-root DATA --manifest t2_split.csv --generate-mask --output runs/t2
python mri_undersampling_mask.py --shape 320 320 --acceleration 10 --output masks/cartesian_golden_angle_r10_320x320.npz
```

The included `masks/cartesian_golden_angle_r10_256x256.npz` is a generated 256 by 256 example. Supply an explicit mask through the manifest `mask_path` column, `--mask-file`, or the source's inline `mask`. Paths are absolute or relative to `--data-root`. Store both `mask` and `acs_mask` in an explicit binary mask archive when the ACS is known. Use the acquisition mask for already undersampled data.

The reconstruction backbone uses the [official fastMRI VarNet implementation](https://github.com/facebookresearch/fastMRI/tree/v0.3.0/fastmri_examples/varnet). The VarNet paper describes equispaced and random Cartesian line masks. The retrospective radial generator follows the manuscript's mask description and uses [full-spoke golden-angle sampling](https://doi.org/10.1002/jmri.28187) rasterized onto a [Cartesian grid](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10086.pdf#page=9).

## Outputs

Checkpoints are saved under `--output`. Testing exports predictions, probabilities where applicable, and necessary metadata. Evaluate these exports separately:

```bash
python evaluation.py T1 --results runs/ct/results --ct-protocol normalized-255 --output metrics/ct
python evaluation.py T4 --results runs/prostate/results --references prostate.csv --data-root DATA --output metrics/prostate
python evaluation.py --help
```

`evaluation.py` covers reconstruction PSNR/SSIM/RMSE, segmentation DSC/ASSD/JC, classification ACC/ROC/AUC, clinical CT CNR, and supplied reader ratings. Ground-truth labels, CNR ROIs and reader scores are supplied externally when needed; `--help` lists their inputs.

### CT metrics and reconstruction confidence intervals

Table 2 reports the mean and standard deviation across test images for each CT client in T1 and T6. Both tasks use `normalized-255`, the default CT evaluation protocol. It crops each prediction and reference to the central 256 by 256 pixels and independently min-max normalizes them to 0-255 before computing PSNR, SSIM and RMSE in that scale. The optional `fixed-hu` protocol uses a 3000-HU range over the full image and was not used for Table 2. `samples.csv` and `protocol.json` record the region, scale and units. The CT training-time validation score continues to use its original scaling.

```bash
python evaluation.py T1 --results runs/ct/results --ct-protocol normalized-255 --output metrics/ct
python evaluation.py T6 --results runs/t6/results --ct-protocol normalized-255 --output metrics/t6
python evaluation.py T2 --results runs/t2/results --output metrics/mri
python evaluation.py T2 --metric-samples metrics/mri/samples.csv --bootstrap --output metrics/mri-ci
```

For T1 and T6, the evaluator uses the training mode, backbone setup and order policy recorded in each CT export to label the method. Use `--method` to override the label or identify a run with missing metadata.

For the MRI intervals in Table 3, use `--metric-samples` with one or more CSVs that have one row per test image. Include `method`, `client`, `case_id` and the relevant metric columns. Include `source` and `slice` to identify images and repeated acquisitions. Use the same `case_id` for all slices and acquisitions belonging to the same person within a client.

`--bootstrap` writes `subject_bootstrap_ci.csv`. Table 3 reports 95% confidence intervals for RMSE and SSIM in T2. Bootstrap intervals for CT PSNR and SSIM are optional and are not reported in Table 2. Each of the 5,000 default resamples draws the same number of subjects with replacement, keeping all images and repeated acquisitions from each subject together. This preserves the image-weighted mean as the estimand. The code returns the empirical 2.5th and 97.5th percentiles, reports the numbers of images and subjects, and leaves the interval blank when the group contains only one subject or the metric is nonfinite. `--bootstrap-seed` and `--bootstrap-resamples` record the calculation settings.

## License

MIT License. See [LICENSE.txt](LICENSE.txt). Datasets and trained weights are not included.
