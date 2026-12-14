# LeafLens

LeafLens is a plant-leaf disease classification prototype. It predicts one of 38 plant/disease classes, shows the top three predictions, and provides a Grad-CAM visualization. It is an educational tool, not professional agricultural diagnosis.

> **🌿 Live Demo: LeafLens – Plant Disease Detection:** [Open the app](https://leaflens-resnet-demo.streamlit.app/)
>
> **Recommended training notebook:** [LeafLens Final Training and Evaluation](notebooks/LeafLens_Final_Training_and_Evaluation.ipynb)

## Features

- ResNet18 inference on CPU or CUDA when available
- JPG, JPEG, PNG, and JFIF upload and preview
- Top-three labels and softmax scores
- Grad-CAM heatmap and overlay
- Validation of the 38-class mapping

## Dataset and split

The project uses the [New Plant Diseases Dataset (Augmented) on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset). Dataset files are not included in this repository. Kaggle identifies the files as copyright of the original authors; check the source terms before redistributing them.

The supplied train/validation folders contain augmented versions whose filenames share an original-image UUID. The audit found **8,685 UUIDs** in both folders, with **11,083 validation images** belonging to groups also present in training. Splitting by file could therefore place near-duplicate variants on both sides and inflate validation results. The final notebook assigns each UUID group wholly to one split, stratifies assignments by class with seed 42, keeps all variants for training groups, and selects one representative image for each validation/test group.

| Split | Images | UUID groups |
| --- | ---: | ---: |
| Train | 70,205 | 37,610 |
| Validation | 4,690 | 4,690 |
| Held-out test | 4,732 | 4,732 |

The split contains all 38 classes. The notebook checks UUID disjointness between all three splits before training and evaluation.

## Model and results

The final pipeline uses ImageNet-pretrained ResNet18 with 224 × 224 RGB inputs and ImageNet normalization. In **Stage 1**, the backbone is frozen and the final classifier is trained. In **Stage 2**, `layer4` and the classifier are fine-tuned with separate learning rates. BatchNorm running statistics remain frozen during both stages.

The best Stage 2 checkpoint was selected using validation accuracy (**98.3156%**). The held-out test set was kept out of training and checkpoint selection. Its saved Kaggle evaluation reports:

| Held-out test metric | Result |
| --- | ---: |
| Accuracy | 98.16% |
| Macro precision | 0.9829 |
| Macro recall | 0.9758 |
| Macro F1 | 0.9788 |
| Weighted F1 | 0.9814 |

These metrics and training logs are saved outputs from the Kaggle run included in the notebook; the full notebook was not rerun as part of this documentation update. They describe this dataset split, not external field-image performance.

### Notebook history

[LeafLens Final Training and Evaluation](notebooks/LeafLens_Final_Training_and_Evaluation.ipynb) is the recommended notebook. The original [leaflens_model_training_and_evaluation.ipynb](notebooks/leaflens_model_training_and_evaluation.ipynb) remains as a **legacy experiment**. Its CNN and ResNet18 runs use Kaggle's supplied train/validation folders, which have UUID overlap. Its 98.99% ResNet18 result is validation accuracy on that split, not the final grouped-split test result.

## Grad-CAM

Grad-CAM uses gradients from the final ResNet18 convolutional block to highlight image regions associated with a selected class score. It is a coarse visualization of model sensitivity, not proof that the model identified a biological disease feature. The final notebook demonstrates it on grouped validation images.

## Application and inference

**Live application:** [LeafLens – Plant Disease Detection](https://leaflens-resnet-demo.streamlit.app/).

Upload a JPG, PNG, or JFIF leaf image to view the model’s top predictions and its Grad-CAM visualization.

The active checkpoint is `artifacts/models/leaflens_resnet18_stage2_best.pth`. The app reconstructs ResNet18 with 38 outputs and loads this checkpoint without downloading pretrained weights. Images are converted to RGB, resized to 224 × 224, converted to tensors, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. The notebook's deployment export writes the checkpoint and metadata in the `artifacts/` structure used by the app.

## Install and run locally

Use Python 3.11. In PowerShell from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For notebook and evaluation dependencies, install `python -m pip install -r requirements-dev.txt` after the runtime requirements. Keep dataset files and local environment files out of Git.

For Streamlit Community Cloud, select Python 3.11, use the repository root as the app directory, and set `app.py` as the entrypoint. The cloud build has not been run as part of this notebook update.

## Project structure

- `app.py` — Streamlit interface
- `src/prediction.py` — model loading, preprocessing, and top-three inference
- `src/grad_cam.py` — Grad-CAM heatmap and overlay
- `artifacts/models/` — model checkpoints
- `artifacts/class_names.json` and `artifacts/class_to_idx.json` — class mappings
- `artifacts/inference_config.json` — architecture and preprocessing settings
- `artifacts/evaluation_metrics.json` — saved Kaggle test metrics
- `notebooks/LeafLens_Final_Training_and_Evaluation.ipynb` — recommended training/evaluation notebook
- `notebooks/leaflens_model_training_and_evaluation.ipynb` — legacy experiment
- `data/` — local datasets, excluded from Git

## Limitations

The model uses curated, PlantVillage-derived images and offline augmentations. Field images differ in lighting, background, camera, crop, and disease severity. Confidence scores are not calibrated probabilities of correctness. Confirm suspected disease with a qualified agricultural specialist.
