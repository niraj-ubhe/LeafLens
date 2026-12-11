# LeafLens

Educational plant disease classification from leaf images using ResNet18 and Grad-CAM. LeafLens is a screening prototype, not agricultural advice.

**Features:** Streamlit image upload, top-three predictions, confidence scores, and Grad-CAM heatmap. **Stack:** Python 3.11, PyTorch, Torchvision, Streamlit, OpenCV, Pillow, NumPy, Pandas, scikit-learn, Jupyter.

## Dataset and results

PlantVillage-derived dataset: 38 classes, about 70,295 training images and 17,572 validation images ([source](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)). The training notebook records **77.56%** validation accuracy for the custom CNN baseline and **98.99%** for ResNet18 transfer learning and fine-tuning. The 98.99% is validation accuracy on this dataset, not proven real-world accuracy.

`evaluate_model.py` reports accuracy, macro precision, macro recall, macro F1, and a per-class report. Its 10-image check uses selected validation images, so it is not an independent or representative test. The reliability-test images and `data/reliability_test/labels.csv` are local and not included in Git.

## Setup and run (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For evaluation, place the 10 images and a `data/reliability_test/labels.csv` with `filename` and `actual_class` columns in that folder, then run `python evaluate_model.py`.

The fine-tuned checkpoint and class map are included at `artifacts/models/leaflens_resnet18_finetuned_best.pth` and `artifacts/class_names.json`. If the checkpoint is absent from a project copy, obtain the original from the project maintainer and place it at that path. The backup checkpoint is not required by the app. Inference currently runs on CPU.

## Structure

`app.py` is the Streamlit UI; `src/prediction.py` handles model inference; `src/grad_cam.py` creates the heatmap; `evaluate_model.py` evaluates the selected local images; `notebooks/` contains the training notebook; `artifacts/` contains the class map and model checkpoint.

Grad-CAM highlights regions influencing the model score; it does not locate disease biologically. Future work: evaluate an independent field-image set and assess confidence calibration. See [LICENSE](LICENSE) for licensing.
