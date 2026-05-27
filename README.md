# MARS/ML: Multi-Task Surrogate Model for DIII-D QH-Regime Plasma Stability

This repository implements a multi-task machine learning surrogate model for MARS (linear resistive MHD) simulations of DIII-D quiescent H-mode (QH-regime) plasma stability.

Instead of running slow numerical simulations, this surrogate model predicts stability scalar targets (growth rates and mode frequencies) and spatial mode structure profiles ($B_n$, $B_p$, and displacement $X_1$) directly from plasma equilibrium shapes and profile features in milliseconds.

---

## Directory Structure

```
/Users/smadireddy/Documents/Projects/CETOP/MARS/
├── README.md               # This documentation file
├── data/
│   └── root1/             # Folder containing curated Matlab (.mat) dataset files
├── src/
│   ├── dataset.py         # Parses MATLAB files, applies scaling, returns DataLoaders
│   ├── model.py           # Shared-encoder multi-task PyTorch architecture
│   ├── train.py           # Training, Plateau LR scheduling, and metric calculation
│   ├── evaluate.py        # Generates loss, parity, and spatial profile plots
│   └── predict.py         # CLI inference script on new MAT files
├── plots/                 # Generated diagnostic plots (.png)
├── mars_model.pt          # Saved weights of the trained PyTorch model
├── scalers.pkl            # Pickled scikit-learn StandardScalers
└── test_results.pkl       # Saved test set predictions and metrics
```

---

## Setup & Environment

The project runs under the `mars_ml_env` Miniconda environment on your system, which includes the required packages:
* Python 3.10+
* PyTorch
* SciPy
* NumPy
* Pandas
* Scikit-Learn
* Matplotlib

To run the commands, activate your conda environment and run the scripts using the Python interpreter:
```bash
conda activate mars_ml_env
```
Or run directly using the environment binary path:
```bash
/Users/smadireddy/miniconda3/envs/mars_ml_env/bin/python <script_path>
```

---

## How to Run

### 1. Data Preparation
The data preprocessing and scaling is automated inside `src/dataset.py`.
- **Inputs extracted (351 dimensions):** Toroidal mode number $n$, equilibrium boundary shape coordinates ($R, Z$ for 50 points), and profiles for pressure gradient (`pprime`), current (`ffprime`), density (`ne`), rotation (`rot`), and resistivity (each of length 50).
- **Targets extracted (202 dimensions):** Growth rate, mode frequency, normal magnetic perturbation ($B_n$, length 50), poloidal magnetic perturbation ($B_p$, length 50), and plasma displacement ($X_1$, length 100).
- **Scaling:** Data is scaled using scikit-learn's `StandardScaler` (fit only on the training set). Scalers are saved to `scalers.pkl`.

To test the data loading independently:
```bash
python src/dataset.py
```

### 2. Model Training
The model is a multi-task neural network with a shared multi-layer encoder (LayerNorm + ReLU + Dropout) and individual prediction heads for scalar and profile targets.

To train the model (performs validation checks, Plateau learning rate scheduling, early stopping, and saves the best model to `mars_model.pt`):
```bash
python src/train.py
```
This also saves predictions on both the training and test sets to `test_results.pkl`.

### 3. Evaluation & Diagnostic Plots
To generate loss curves, training/test parity plots, and spatial profile comparison plots, run:
```bash
python src/evaluate.py
```
This saves five plots to the `plots/` directory:
- `plots/loss_curve.png`
- `plots/parity_plots.png` (Test parity)
- `plots/train_parity_plots.png`
- `plots/profile_predictions.png` (Test spatial profiles)
- `plots/train_profile_predictions.png` (Train spatial profiles)

### 4. Real-time Inference
You can run predictions on any MATLAB case using the command-line inference script:
```bash
python src/predict.py data/root1/QHDB_115062.04500_1_1_1_1.mat
```
This prints the predicted vs. actual growth rate and mode frequency, along with Mean Squared Errors (MSE) for $B_n$, $B_p$, and $X_1$ spatial profiles.
