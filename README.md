# LeafLens

LeafLens is a plant-leaf disease classification prototype. It classifies an uploaded image into one of 38 plant/disease categories, shows the top three predictions, and visualizes regions that influenced the top prediction with Grad-CAM. It is an educational prototype, not professional agricultural diagnosis.

## Features

- ResNet18 inference on CPU or CUDA when available
- JPG, JPEG, PNG, and JFIF upload and preview
- Top-three labels and softmax scores
- Grad-CAM heatmap and overlay
- Checks that class labels and indices agree

## Model and preprocessing

The active checkpoint is `artifacts/models/leaflens_resnet18_stage2_best.pth`. The application recreates a ResNet18 with 38 output classes and loads the checkpoint without downloading pretrained weights. Input images are converted to RGB, resized to 224 × 224, converted to tensors, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Training augmentation is not applied during inference.

The class list, label-to-index map, inference configuration, and exported evaluation summary are in `artifacts/`. The application validates the 38-class mapping and coverage of indices 0–37.

## Dataset and reported evaluation

Dataset source: [New Plant Diseases Dataset on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset). Dataset images are not included in this repository. Kaggle identifies the files as copyright of the original authors; no explicit redistribution license was established during this review. Check the source terms before downloading or redistributing data.

The supplied Kaggle evaluation export reports these results on a held-out test set of 4,732 images across 38 classes:

| Metric | Reported value |
| --- | ---: |
| Accuracy | 98.16% |
| Macro precision | 98.29% |
| Macro recall | 97.58% |
| Macro F1 | 97.88% |
| Weighted F1 | 98.14% |

These are values from the provided Kaggle export; this repository review did not independently reproduce the full evaluation. The checked-in notebook is an earlier training/evaluation experiment using the dataset's supplied train and validation folders. It reports a separate validation result and does not implement UUID-grouped splitting. Do not treat that notebook result as an independent confirmation of the Stage 2 test metrics. Neither result establishes performance on field photos.

## Install and run locally

Use Python 3.11. In PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For notebook and evaluation dependencies, install `python -m pip install -r requirements-dev.txt` after the runtime requirements. Keep datasets and local environment files out of Git.

## Streamlit Community Cloud

Deploy `app.py` from the repository root, select Python 3.11 in the app settings, and use the root `requirements.txt`. The checkpoint and its JSON metadata must remain in `artifacts/`. The cloud build itself has not been run as part of this review.

## Project structure

- `app.py` — Streamlit interface
- `src/prediction.py` — model loading, preprocessing, and top-three inference
- `src/grad_cam.py` — Grad-CAM heatmap and overlay
- `artifacts/models/` — model checkpoints
- `artifacts/class_names.json` and `artifacts/class_to_idx.json` — class mappings
- `artifacts/inference_config.json` — architecture and preprocessing configuration
- `artifacts/evaluation_metrics.json` — supplied Kaggle evaluation summary
- `notebooks/` — training and evaluation notebook
- `data/` — local dataset files, excluded from Git
- `docs/` — project documentation

## Limitations

The model uses curated, PlantVillage-derived images and offline augmentations. Field images differ in lighting, background, camera, crop, and disease severity. Confidence scores are not calibrated probabilities of correctness. Grad-CAM is a coarse feature-importance visualization, not a causal explanation. A qualified agricultural specialist should confirm suspected disease.
