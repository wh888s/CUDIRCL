# CUDIRCL

**Multi-client diagnostic image reconstruction and analysis via proxy sharing in unified deep models**

This PyTorch implementation of CUDIRCL provides seven experiment scripts. Run each script directly or through `main.py`.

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

Use Python 3.12 and install PyTorch and torchvision builds compatible with your CUDA environment. Then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Data

| Task | Data type | Source |
| --- | --- | --- |
| T1 / T6 reconstruction | CT sinograms and images | NIH-AAPM-Mayo, Low-Dose CT Image and Projection Data, AbdomenCT-1K, CTSpine1K. T6 uses two private hospital cohorts |
| T1 denoising | Real low-dose CT images | Four private hospital cohorts |
| T2 | T1-weighted brain MRI k-space/images | fastMRI, M4Raw, Calgary-Campinas-359, BraTS |
| T3 | Abdominal CT volumes and organ masks | CHAOS-CT, BTCV, WORD, AMOS, AbdomenCT-1K. Annotations from AbdomenAtlas 1.0 |
| T4 / T7 | T2-weighted prostate MRI and masks | PROMISE12 (BIDMC/HK), I2CVB, NCI-ISBI 2013 (ISBI/ISBI15), MSD |
| T5 | RGB peripheral blood cell images | PBC dataset, Hospital Clinic of Barcelona |

## Usage

Run the commands from the repository root. Replace `DATA` and `split.csv` with the paths to your prepared data and split manifest. Use the script name without `.py` to select an experiment.

```bash
python main.py --help
python main.py T2_mri_reconstruction --help
python main.py T1_T6_ct_reconstruction train --data-root DATA --manifest split.csv --output runs/ct
python main.py T1_T6_ct_reconstruction test --data-root DATA --manifest split.csv --output runs/ct
```

For external-client adaptation, add `--task T6` and use a T6 manifest and a separate output directory. To initialize T6 training from the T1 run above, add `--initialize-from runs/ct/last.pt`.

## Outputs

Training saves checkpoints under `--output`. Testing exports predictions, class probabilities where applicable, and required metadata. Run `evaluation.py` separately to compute metrics.

```bash
python evaluation.py T1 --results runs/ct/results --output metrics/ct
python evaluation.py --help
```

## License

MIT License. See [LICENSE.txt](LICENSE.txt). Datasets and trained weights are not included.
