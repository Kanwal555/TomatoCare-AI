**Live app:** https://tomatocare-ai1.streamlit.app/

# TomatoCare AI: Tomato Leaf Disease Classification

A custom CNN built from scratch in PyTorch that classifies tomato leaf images into 10 classes
(9 diseases + healthy). Hyperparameters are tuned with Optuna, every experiment is tracked with MLflow,
and predictions are served through a Streamlit web app.

Course: PAI | Author: Kanwal Fatima, Pakiza Noor, Sara Sohail

## Results
| Metric | Value |
|---|---|
| Best validation accuracy | 94.09% |
| Test accuracy | 94.23% |
| Test macro F1 | 0.929 |

Best hyperparameters (Optuna, 5 trials x 2 epochs): learning rate 5.6e-4, batch size 32, dropout 0.38,
weight decay 2.9e-6, Adam. Final model trained for 8 epochs on CPU.

## Dataset
- PlantVillage tomato subset: 10 classes, 18,160 raw images.
- Cleaning: corrupt files and exact duplicates removed (md5 hash), leaving <VALID> images.
- Stratified split 70 / 15 / 15 (train / validation / test), seed 42. Split CSVs are in `data/processed/`.
- Classes are imbalanced (373 to 5,357 images). Handled with a class-weighted loss and train-only augmentation.
- The raw images are not included in this repository.

## Model
`TomatoCNN` (`src/model.py`): 4 conv blocks (Conv3x3, BatchNorm, ReLU, MaxPool; channels 32/64/128/256),
global average pooling, then Linear(256,128), ReLU, Dropout, Linear(128,10). About 424k parameters.
Input `[B,3,128,128]`, output `[B,10]` logits. Loss: class-weighted `CrossEntropyLoss`.
The best checkpoint is chosen by lowest validation loss.

## Project structure
```
data/processed/      split CSVs
notebooks/           01_EDA.ipynb, 02_Experiments.ipynb
src/                 data_preprocessing, dataset, model, train, tune, evaluate, predict, export_dataset_stats
ui/                  Streamlit styling and data/model loaders
models/              best_model.pt
results/             plots/ and metrics/
assets/samples/      sample images for the app
app.py               Streamlit app (TomatoCare AI)
start_demo.bat       starts MLflow UI and the app together (Windows)
```

## How to run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-full.txt

python src/data_preprocessing.py        # needs data/raw/PlantVillage/ (not in repo)
python src/train.py --epochs 8
python src/tune.py --n_trials 5 --tune_epochs 2 --final_epochs 8
python src/evaluate.py
python src/predict.py <image_path>
python src/export_dataset_stats.py

streamlit run app.py                                  # web app
mlflow ui --backend-store-uri sqlite:///mlflow.db     # MLflow UI at http://127.0.0.1:5000
```
On Windows, `.\start_demo.bat` starts both the MLflow UI and the app.

## MLflow
For every run: parameters, per-epoch train/validation metrics, plots, class names and the trained model.
Tuning trials are child runs of `optuna_tuning`; the final model is in `final_best`; test results are in
`test_evaluation`. Run metadata is stored in `mlflow.db` and artifacts in `mlruns/` (both git-ignored,
local only). The deployed app shows the exported results in `results/metrics/`.

## Limitations
PlantVillage photos are taken in controlled conditions, and near-identical photos of one leaf can fall into
different splits, so real-field accuracy will likely be lower than the test score. Predictions are an AI
estimate, not a guaranteed diagnosis.
