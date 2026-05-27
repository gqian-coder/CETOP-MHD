# MARS/ML: Multi-Task Surrogate Model for DIII-D QH-Regime Plasma Stability

This repository implements a multi-task machine learning surrogate model for MARS (linear resistive MHD) simulations of DIII-D quiescent H-mode (QH-regime) plasma stability.

Instead of running slow numerical simulations, this surrogate model predicts stability scalar targets (growth rates and mode frequencies) and spatial mode structure profiles ($B_n$, $B_p$, and displacement $X_1$) directly from plasma equilibrium shapes and profile features in milliseconds.

---

## Directory Structure

```
/Users/smadireddy/Documents/Projects/CETOP/MARS/
├── README.md               # This documentation file
├── .gitignore              # Ignores local dataset directories and results pickles
├── data/
│   └── root1/             # Symlink pointing to the full MATLAB Root1 dataset
├── src/
│   ├── dataset.py         # Parses MATLAB files, applies scaling, returns DataLoaders
│   ├── model.py           # Shared-encoder multi-task PyTorch architecture
│   ├── train.py           # Training, Plateau LR scheduling, and metric calculation
│   ├── evaluate.py        # Generates loss, parity, and spatial profile plots
│   └── predict.py         # CLI inference script on new MAT files
├── plots/                 # Generated diagnostic plots (.png)
│   ├── loss_curve_root1.png
│   ├── parity_plots_root1.png
│   ├── train_parity_plots_root1.png
│   ├── profile_predictions_root1.png
│   └── train_profile_predictions_root1.png
├── mars_model_root1.pt    # Saved weights of the best trained PyTorch model for Root 1
├── scalers_root1.pkl      # Pickled scikit-learn StandardScalers for Root 1
└── report.pdf             # Compiled LaTeX report documenting results and architecture sweep
```

---

## Setup & Environment

The project runs under the `jarvis_env` Miniconda environment on your system, which includes the required packages:
* Python 3.10+
* PyTorch
* SciPy
* NumPy
* Pandas
* Scikit-Learn
* Matplotlib

To run the commands, activate your conda environment and run the scripts using the Python interpreter:
```bash
conda activate jarvis_env
```
Or run directly using the environment binary path:
```bash
/Users/smadireddy/miniconda3/envs/jarvis_env/bin/python <script_path>
```

---

## How to Run

### 1. Data Preparation
The data preprocessing and scaling is automated inside `src/dataset.py`.
- **Inputs extracted (351 dimensions):** Toroidal mode number $n$, equilibrium boundary shape coordinates ($R, Z$ for 50 points), and profiles for pressure gradient (`pprime`), current (`ffprime`), density (`ne`), rotation (`rot`), and resistivity (each of length 50).
- **Targets extracted (202 dimensions):** Growth rate, mode frequency, normal magnetic perturbation ($B_n$, length 50), poloidal magnetic perturbation ($B_p$, length 50), and plasma displacement ($X_1$, length 100).
- **Scaling:** Data is scaled using scikit-learn's `StandardScaler` (fit only on the training set). Scalers are saved to `scalers_root1.pkl`.

To test the data loading independently:
```bash
python src/dataset.py
```

### 2. Model Training & Architecture Study
The model is a multi-task neural network with a shared multi-layer encoder and individual prediction heads for scalar and profile targets. `src/train.py` supports running hyperparameter studies to evaluate different hidden layer layouts:

```bash
python src/train.py --data_dir data/root1 --hidden_dims 512 512 256 256 --batch_size 64 --epochs 300
```

Available CLI arguments:
* `--data_dir`: Path to the MATLAB data folder (default: `data/root1`).
* `--epochs`: Maximum number of training epochs (default: `300`).
* `--batch_size`: Batch size (default: `64`).
* `--lr`: Learning rate (default: `0.002`).
* `--dropout`: Dropout rate (default: `0.1`).
* `--patience`: Early stopping patience (default: `40`).
* `--hidden_dims`: List of integers representing hidden layer units in the shared encoder (default: `256 128`).

Training automatically generates:
* Pickled scalers: `scalers_{root_name}_{hidden_dims}.pkl`
* Model weights checkpoint: `mars_model_{root_name}_{hidden_dims}.pt`
* Training history & evaluation results: `results_{root_name}_{hidden_dims}.pkl` (ignored by Git via `.gitignore`)

### 3. Evaluation & Diagnostic Plots
To generate loss curves, training/test parity plots, and spatial profile comparison plots, run:
```bash
python src/evaluate.py --results_path results_root1.pkl --root_name root1
```

Available CLI arguments:
* `--results_path`: Path to the pickle file containing training results (default: `test_results.pkl`).
* `--output_dir`: Output directory for plots (default: `plots`).
* `--root_name`: Name suffix for output file naming (e.g. `root1`).

This saves five plots to the `plots/` directory:
* `plots/loss_curve_root1.png`
* `plots/parity_plots_root1.png` (Test parity)
* `plots/train_parity_plots_root1.png`
* `plots/profile_predictions_root1.png` (Test spatial profiles)
* `plots/train_profile_predictions_root1.png` (Train spatial profiles)

### 4. Real-time Inference
You can run predictions on any MATLAB case using the command-line inference script:
```bash
python src/predict.py data/root1/QHDB_115062.04500_1_1_1_1.mat
```

Available CLI arguments:
* `mat_path`: (Positional) Path to the MATLAB `.mat` file.
* `--model_path`: Path to saved model weights (default: `mars_model_root1.pt`).
* `--scalers_path`: Path to pickled scalers (default: `scalers_root1.pkl`).
* `--hidden_dims`: List of integers representing the shared encoder units matching the trained model (default: `512 512 256 256`).

This prints the predicted vs. actual growth rate and mode frequency, along with Mean Squared Errors (MSE) for $B_n$, $B_p$, and $X_1$ spatial profiles.
