# LeafLens

LeafLens is an educational plant leaf disease classification project. It uses a fine-tuned ResNet18 model to rank likely diseases from an uploaded leaf image and displays a Grad-CAM visualization of image regions that influenced the prediction. It is a learning and screening prototype, not agricultural or diagnostic advice.

## Features

- Streamlit interface for uploading JPG, JPEG, PNG, or JFIF leaf images.
- Top three predicted classes with confidence scores.
- Grad-CAM heatmap overlay for model explainability.
- Separate evaluation script for a selected set of labeled images.

## Technology

Python 3.11, PyTorch, Torchvision, Streamlit, Pillow, NumPy, OpenCV, Pandas, scikit-learn, and Jupyter.

## Workflow and architecture

1. `app.py` accepts a leaf image and calls the prediction and Grad-CAM modules.
2. `src/prediction.py` loads the class mapping and fine-tuned ResNet18 checkpoint, applies the validation image preprocessing, and returns the three highest-scoring classes.
3. `src/grad_cam.py` uses gradients and activations from the final ResNet18 convolutional block to create a heatmap overlay for the predicted class.
4. `evaluate_model.py` compares predictions with labels for the local reliability test set and reports classification metrics.

The prediction module currently runs inference on CPU. Grad-CAM highlights regions that influenced a model score; it does not establish the biological location or cause of disease.

## Dataset and reported results

The project uses a PlantVillage-derived dataset with 38 classes, approximately 70,295 training images, and 17,572 validation images. The dataset is not included in this repository. See the [New Plant Diseases Dataset on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) for the dataset source.

The training notebook records these validation results:

- Custom CNN baseline: **77.56% validation accuracy**.
- ResNet18 transfer learning and fine-tuning: **98.99% validation accuracy**.

The 98.99% figure is validation accuracy on the PlantVillage-derived dataset. It is not evidence of equivalent accuracy on real-world field images. The separate 10-image evaluation uses selected validation images and is a small smoke/reliability check, not an independent or representative test set.

The evaluation script reports accuracy, macro precision, macro recall, macro F1, and a per-class classification report. It writes per-image predictions to `data/reliability_test/evaluation_results.csv`; that folder is local and excluded from Git.

## Project structure

```text
LeafLens/
├── .streamlit/config.toml
├── artifacts/
│   ├── class_names.json
│   └── models/leaflens_resnet18_finetuned_best.pth
├── data/                         # local datasets and evaluation files; ignored
├── docs/
│   └── PotatoEarlyBlight2.jfif    # input used by the manual smoke checks
├── notebooks/
│   └── leaflens_model_training_and_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── grad_cam.py
│   └── prediction.py
├── app.py
├── evaluate_model.py
├── manual_test_gradcam.py
├── manual_test_prediction.py
├── requirements.txt
└── LICENSE
```

## Setup on Windows

Use Python 3.11. From PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, allow the script for the current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate the environment again.

## Model checkpoint

The fine-tuned checkpoint is included at `artifacts/models/leaflens_resnet18_finetuned_best.pth`; a normal Git clone or GitHub source download contains it. The application also requires `artifacts/class_names.json`, which is included. The separate `leaflens_resnet18_best.pth` baseline/backup checkpoint is not needed by the application and is not committed. If the fine-tuned checkpoint is absent from a copy of the project, obtain that original file from the project maintainer and place it at the path above. The app does not download model files automatically.

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, upload a leaf image, and select **Analyze Leaf**.

## Run model evaluation

The evaluation script expects `data/reliability_test/labels.csv` with `filename` and `actual_class` columns, plus the referenced images in the same folder. The repository intentionally does not include these local evaluation files. After placing the selected 10 validation images and matching labels there, run:

```powershell
python evaluate_model.py
```

The script prints the metrics and class report, then writes the per-image predictions CSV to the same folder.

## Limitations and future work

- Validation performance does not establish performance on field photographs, other devices, or unseen growing conditions.
- The 10-image selected-validation evaluation is too small to support broad performance claims.
- Grad-CAM is an approximate visual explanation, not a disease localization or causal explanation.
- The current local inference path uses CPU and requires the included checkpoint file to remain at its documented path.
- Future work could evaluate a larger independent field-image set, measure calibration, and document repeatable training and evaluation splits.
