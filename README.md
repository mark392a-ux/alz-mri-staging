# alz-mri-staging

Four-class Alzheimer's disease staging from axial MRI slices with three ImageNet-pretrained CNNs
(MobileNetV2, ResNet-18, EfficientNet-B0), a one-factor ablation on ResNet-18, and Grad-CAM.

**Research code, not a medical device. Do not use it for diagnosis.**

## Data (not included)

The experiments use the `OriginalDataset` folder (6,400 slices: NonDemented, VeryMildDemented,
MildDemented, ModerateDemented) of the Kaggle collection
[Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset).
Download it yourself and check its licence on the Kaggle page.

## Install and run

```bash
pip install -r requirements.txt

# check the data first (duplicates, class counts), then stop
python main.py --data-root /path/to/OriginalDataset --output-dir ./outputs --prepare-only

# full experiment: 3 models x 3 seeds + 3 ResNet-18 ablations x 3 seeds = 18 runs
python main.py --data-root /path/to/OriginalDataset --output-dir ./outputs
```

A GPU is recommended. Rerun the same command with the same `--output-dir` to resume after an interruption.
Default seeds are 42, 123 and 2025; the data split uses seed 42. Settings live in `config.py`.

## What it does

- Stratified train/validation/test split, pixel-hash duplicate check, near-duplicate report.
- Two-stage transfer learning: head only, then fine-tuning with a lower backbone learning rate.
- Model selection on validation macro-F1; the test set is used once per run.
- Ablations on ResNet-18: frozen backbone, no class weights, no augmentation.
- Metrics (mean ± SD over seeds), confusion matrices, ROC/PR curves, bootstrap intervals, Grad-CAM.

## Limitations

- The dataset has no subject identifiers, so the split is image-level. Slices of the same subject can fall
  in both training and test data, which makes absolute accuracy optimistic.
- The moderate class has only 9 test slices.
- All models share one fixed learning-rate setting that was not tuned per model, and the baselines are
  under-trained, so rankings and ablation results describe this setup only.
- Grad-CAM maps are qualitative and are not clinical evidence.
