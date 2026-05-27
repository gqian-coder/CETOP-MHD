import os
import pickle
import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class MARSDataset(Dataset):
    """PyTorch Dataset for MARS simulation cases."""
    def __init__(self, inputs, scalar_targets, bn_targets, bp_targets, x1_targets):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.scalar_targets = torch.tensor(scalar_targets, dtype=torch.float32)
        self.bn_targets = torch.tensor(bn_targets, dtype=torch.float32)
        self.bp_targets = torch.tensor(bp_targets, dtype=torch.float32)
        self.x1_targets = torch.tensor(x1_targets, dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return (
            self.inputs[idx],
            self.scalar_targets[idx],
            self.bn_targets[idx],
            self.bp_targets[idx],
            self.x1_targets[idx]
        )

def load_mat_data(data_dir):
    """Loads all MATLAB .mat files and extracts inputs and targets."""
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".mat")])
    if not files:
        raise ValueError(f"No .mat files found in {data_dir}")

    inputs = []
    scalar_targets = []
    bn_targets = []
    bp_targets = []
    x1_targets = []
    file_names = []

    for file in files:
        path = os.path.join(data_dir, file)
        try:
            mat = scipy.io.loadmat(path)
            struct = mat['QHDB'][0, 0]
            
            # --- EXTRACT INPUTS ---
            n = struct['n'][0, 0]  # scalar
            bound = struct['bound'].flatten()  # 50x2 -> 100
            pprime = struct['pprime'].flatten()  # 50x1 -> 50
            ffprime = struct['ffprime'].flatten()  # 50x1 -> 50
            ne = struct['ne'].flatten()  # 50x1 -> 50
            rot = struct['rot'].flatten()  # 50x1 -> 50
            resistivity = struct['resistivity'].flatten()  # 50x1 -> 50
            
            # Concatenate all inputs: size = 1 + 100 + 50 + 50 + 50 + 50 + 50 = 351
            inp = np.concatenate([[n], bound, pprime, ffprime, ne, rot, resistivity])
            
            # --- EXTRACT TARGETS ---
            # RESULT has shape (5,) or (1, 5) depending on loader squeeze_me flag
            res = struct['RESULT'].flatten()
            growth_rate = res[3]
            frequency = res[4]
            scalars = np.array([growth_rate, frequency]) # shape (2,)
            
            bn = struct['Bn'].flatten()  # 50x1 -> 50
            bp = struct['Bp'].flatten()  # 50x1 -> 50
            x1 = struct['X1'].flatten()  # 1x100 -> 100
            
            inputs.append(inp)
            scalar_targets.append(scalars)
            bn_targets.append(bn)
            bp_targets.append(bp)
            x1_targets.append(x1)
            file_names.append(file)
            
        except Exception as e:
            print(f"Warning: Skipping file {file} due to error: {e}")

    return (
        np.array(inputs),
        np.array(scalar_targets),
        np.array(bn_targets),
        np.array(bp_targets),
        np.array(x1_targets),
        file_names
    )

def prepare_data(data_dir, save_scalers_path=None, test_size=0.1, val_size=0.1, random_seed=42):
    """Loads, splits, scales, and wraps data in PyTorch Datasets and DataLoaders."""
    # Load raw data
    inputs, scalar_targets, bn_targets, bp_targets, x1_targets, file_names = load_mat_data(data_dir)
    print(f"Loaded dataset: inputs={inputs.shape}, scalars={scalar_targets.shape}, Bn={bn_targets.shape}, Bp={bp_targets.shape}, X1={x1_targets.shape}")

    # Set random seed
    np.random.seed(random_seed)
    
    # Split indices first to keep track of splits
    num_samples = len(inputs)
    indices = np.arange(num_samples)
    
    # Train / Temp Split
    temp_size = test_size + val_size
    idx_train, idx_temp = train_test_split(indices, test_size=temp_size, random_state=random_seed)
    
    # Val / Test Split of the temp set
    val_prop = val_size / temp_size
    idx_val, idx_test = train_test_split(idx_temp, test_size=(1.0 - val_prop), random_state=random_seed)

    # Slice data
    X_train, y_scalar_train, y_bn_train, y_bp_train, y_x1_train = inputs[idx_train], scalar_targets[idx_train], bn_targets[idx_train], bp_targets[idx_train], x1_targets[idx_train]
    X_val, y_scalar_val, y_bn_val, y_bp_val, y_x1_val = inputs[idx_val], scalar_targets[idx_val], bn_targets[idx_val], bp_targets[idx_val], x1_targets[idx_val]
    X_test, y_scalar_test, y_bn_test, y_bp_test, y_x1_test = inputs[idx_test], scalar_targets[idx_test], bn_targets[idx_test], bp_targets[idx_test], x1_targets[idx_test]

    # Initialize and fit scalers only on training data
    scaler_x = StandardScaler()
    scaler_y_scalar = StandardScaler()
    scaler_y_bn = StandardScaler()
    scaler_y_bp = StandardScaler()
    scaler_y_x1 = StandardScaler()

    # Fit and transform train
    X_train_scaled = scaler_x.fit_transform(X_train)
    y_scalar_train_scaled = scaler_y_scalar.fit_transform(y_scalar_train)
    y_bn_train_scaled = scaler_y_bn.fit_transform(y_bn_train)
    y_bp_train_scaled = scaler_y_bp.fit_transform(y_bp_train)
    y_x1_train_scaled = scaler_y_x1.fit_transform(y_x1_train)

    # Transform val
    X_val_scaled = scaler_x.transform(X_val)
    y_scalar_val_scaled = scaler_y_scalar.transform(y_scalar_val)
    y_bn_val_scaled = scaler_y_bn.transform(y_bn_val)
    y_bp_val_scaled = scaler_y_bp.transform(y_bp_val)
    y_x1_val_scaled = scaler_y_x1.transform(y_x1_val)

    # Transform test
    X_test_scaled = scaler_x.transform(X_test)
    y_scalar_test_scaled = scaler_y_scalar.transform(y_scalar_test)
    y_bn_test_scaled = scaler_y_bn.transform(y_bn_test)
    y_bp_test_scaled = scaler_y_bp.transform(y_bp_test)
    y_x1_test_scaled = scaler_y_x1.transform(y_x1_test)

    # Save scalers if path is provided
    if save_scalers_path:
        scalers = {
            'scaler_x': scaler_x,
            'scaler_y_scalar': scaler_y_scalar,
            'scaler_y_bn': scaler_y_bn,
            'scaler_y_bp': scaler_y_bp,
            'scaler_y_x1': scaler_y_x1
        }
        with open(save_scalers_path, 'wb') as f:
            pickle.dump(scalers, f)
        print(f"Saved scalers to {save_scalers_path}")

    # Create PyTorch Datasets
    train_dataset = MARSDataset(X_train_scaled, y_scalar_train_scaled, y_bn_train_scaled, y_bp_train_scaled, y_x1_train_scaled)
    val_dataset = MARSDataset(X_val_scaled, y_scalar_val_scaled, y_bn_val_scaled, y_bp_val_scaled, y_x1_val_scaled)
    test_dataset = MARSDataset(X_test_scaled, y_scalar_test_scaled, y_bn_test_scaled, y_bp_test_scaled, y_x1_test_scaled)

    # Create metadata dict for diagnostics
    train_meta = {
        'indices': idx_train,
        'file_names': [file_names[i] for i in idx_train],
        'raw_inputs': X_train,
        'raw_scalar_targets': y_scalar_train,
        'raw_bn_targets': y_bn_train,
        'raw_bp_targets': y_bp_train,
        'raw_x1_targets': y_x1_train,
    }

    test_meta = {
        'indices': idx_test,
        'file_names': [file_names[i] for i in idx_test],
        'raw_inputs': X_test,
        'raw_scalar_targets': y_scalar_test,
        'raw_bn_targets': y_bn_test,
        'raw_bp_targets': y_bp_test,
        'raw_x1_targets': y_x1_test,
    }

    return train_dataset, val_dataset, test_dataset, train_meta, test_meta

if __name__ == "__main__":
    # Test script locally
    data_dir = "/Users/smadireddy/Documents/Projects/CETOP/MARS/data/root1"
    train_ds, val_ds, test_ds, train_meta, test_meta = prepare_data(data_dir, save_scalers_path="scalers.pkl")
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
