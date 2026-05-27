import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_absolute_error

from dataset import prepare_data
from model import MARSSurrogateModel

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_model(data_dir, epochs=300, batch_size=64, lr=0.001, weight_decay=1e-4, hidden_dims=[256, 128], dropout_rate=0.1, patience=30):
    set_seed(42)
    
    # Extract root name dynamically (e.g. 'root1' or 'root2')
    root_name = os.path.basename(os.path.normpath(data_dir)).lower()
    if root_name not in ['root1', 'root2']:
        root_name = 'root1' # fallback
        
    # Build unique suffix for architecture layout
    arch_suffix = "_".join(map(str, hidden_dims))
    
    # Paths isolated by root and architecture layout
    scalers_path = f"scalers_{root_name}_{arch_suffix}.pkl"
    model_path = f"mars_model_{root_name}_{arch_suffix}.pt"
    results_path = f"results_{root_name}_{arch_suffix}.pkl"
    
    print(f"=== Starting MARS/ML Training for {root_name.upper()} ===")
    print(f"Architecture:   Shared Encoder hidden dims {hidden_dims}")
    print(f"Data directory: {data_dir}")
    print(f"Scalers path:   {scalers_path}")
    print(f"Model path:     {model_path}")
    print(f"Results path:   {results_path}")
    print("-" * 50)
    
    # 1. Prepare Data
    train_dataset, val_dataset, test_dataset, train_meta, test_meta = prepare_data(
        data_dir, save_scalers_path=scalers_path
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Load scalers for physical metrics
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
        
    scaler_y_scalar = scalers['scaler_y_scalar']
    scaler_y_bn = scalers['scaler_y_bn']
    scaler_y_bp = scalers['scaler_y_bp']
    scaler_y_x1 = scalers['scaler_y_x1']

    # 2. Instantiate Model and Loss/Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = MARSSurrogateModel(
        input_dim=351, 
        hidden_dims=hidden_dims, 
        scalar_dim=2, 
        bn_dim=50, 
        bp_dim=50, 
        x1_dim=100, 
        dropout_rate=dropout_rate
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # Multi-task loss weights (can be adjusted to balance learning rates of tasks)
    w_scalar = 1.0
    w_bn = 1.0
    w_bp = 1.0
    w_x1 = 1.0
    
    # 3. Training Loop
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': []}
    
    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            inputs, y_scalar, y_bn, y_bp, y_x1 = [b.to(device) for b in batch]
            
            optimizer.zero_grad()
            
            pred_scalar, pred_bn, pred_bp, pred_x1 = model(inputs)
            
            loss_scalar = criterion(pred_scalar, y_scalar)
            loss_bn = criterion(pred_bn, y_bn)
            loss_bp = criterion(pred_bp, y_bp)
            loss_x1 = criterion(pred_x1, y_x1)
            
            loss = w_scalar * loss_scalar + w_bn * loss_bn + w_bp * loss_bp + w_x1 * loss_x1
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
        train_loss /= len(train_dataset)
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs, y_scalar, y_bn, y_bp, y_x1 = [b.to(device) for b in batch]
                
                pred_scalar, pred_bn, pred_bp, pred_x1 = model(inputs)
                
                loss_scalar = criterion(pred_scalar, y_scalar)
                loss_bn = criterion(pred_bn, y_bn)
                loss_bp = criterion(pred_bp, y_bp)
                loss_x1 = criterion(pred_x1, y_x1)
                
                loss = w_scalar * loss_scalar + w_bn * loss_bn + w_bp * loss_bp + w_x1 * loss_x1
                val_loss += loss.item() * inputs.size(0)
                
        val_loss /= len(val_dataset)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        # Adjust Learning Rate
        scheduler.step(val_loss)
        
        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
        # Checkpoint / Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.4f}")
                break
                
    # 4. Evaluation on Test Set
    print("\nTraining complete. Evaluating best model on test set...")
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    test_inputs = []
    test_pred_scalar, test_true_scalar = [], []
    test_pred_bn, test_true_bn = [], []
    test_pred_bp, test_true_bp = [], []
    test_pred_x1, test_true_x1 = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, y_scalar, y_bn, y_bp, y_x1 = [b.to(device) for b in batch]
            pred_scalar, pred_bn, pred_bp, pred_x1 = model(inputs)
            
            test_inputs.append(inputs.cpu().numpy())
            test_pred_scalar.append(pred_scalar.cpu().numpy())
            test_true_scalar.append(y_scalar.cpu().numpy())
            test_pred_bn.append(pred_bn.cpu().numpy())
            test_true_bn.append(y_bn.cpu().numpy())
            test_pred_bp.append(pred_bp.cpu().numpy())
            test_true_bp.append(y_bp.cpu().numpy())
            test_pred_x1.append(pred_x1.cpu().numpy())
            test_true_x1.append(y_x1.cpu().numpy())
            
    # Concatenate results
    test_inputs = np.vstack(test_inputs)
    test_pred_scalar = np.vstack(test_pred_scalar)
    test_true_scalar = np.vstack(test_true_scalar)
    test_pred_bn = np.vstack(test_pred_bn)
    test_true_bn = np.vstack(test_true_bn)
    test_pred_bp = np.vstack(test_pred_bp)
    test_true_bp = np.vstack(test_true_bp)
    test_pred_x1 = np.vstack(test_pred_x1)
    test_true_x1 = np.vstack(test_true_x1)
    
    # Inverse-transform test to physical units
    raw_pred_scalar = scaler_y_scalar.inverse_transform(test_pred_scalar)
    raw_true_scalar = scaler_y_scalar.inverse_transform(test_true_scalar)
    raw_pred_bn = scaler_y_bn.inverse_transform(test_pred_bn)
    raw_true_bn = scaler_y_bn.inverse_transform(test_true_bn)
    raw_pred_bp = scaler_y_bp.inverse_transform(test_pred_bp)
    raw_true_bp = scaler_y_bp.inverse_transform(test_true_bp)
    raw_pred_x1 = scaler_y_x1.inverse_transform(test_pred_x1)
    raw_true_x1 = scaler_y_x1.inverse_transform(test_true_x1)
    
    # Compute Metrics on Physical (Unscaled) Units (Test Set)
    gr_true = raw_true_scalar[:, 0]
    gr_pred = raw_pred_scalar[:, 0]
    gr_r2 = r2_score(gr_true, gr_pred)
    gr_mae = mean_absolute_error(gr_true, gr_pred)
    
    fr_true = raw_true_scalar[:, 1]
    fr_pred = raw_pred_scalar[:, 1]
    fr_r2 = r2_score(fr_true, fr_pred)
    fr_mae = mean_absolute_error(fr_true, fr_pred)
    
    bn_r2 = r2_score(raw_true_bn.flatten(), raw_pred_bn.flatten())
    bn_mae = mean_absolute_error(raw_true_bn.flatten(), raw_pred_bn.flatten())
    
    bp_r2 = r2_score(raw_true_bp.flatten(), raw_pred_bp.flatten())
    bp_mae = mean_absolute_error(raw_true_bp.flatten(), raw_pred_bp.flatten())
    
    x1_r2 = r2_score(raw_true_x1.flatten(), raw_pred_x1.flatten())
    x1_mae = mean_absolute_error(raw_true_x1.flatten(), raw_pred_x1.flatten())
    
    print(f"\n================== TEST SET PERFORMANCE ({root_name.upper()}) ==================")
    print(f"Growth Rate (scalars[0]):  R² = {gr_r2:.4f}  |  MAE = {gr_mae:.4e}")
    print(f"Mode Frequency (scalars[1]): R² = {fr_r2:.4f}  |  MAE = {fr_mae:.4e}")
    print(f"Bn profile:                  R² = {bn_r2:.4f}  |  MAE = {bn_mae:.4e}")
    print(f"Bp profile:                  R² = {bp_r2:.4f}  |  MAE = {bp_mae:.4e}")
    print(f"X1 profile:                  R² = {x1_r2:.4f}  |  MAE = {x1_mae:.4e}")
    print("==========================================================")
    
    # 4b. Evaluation on Training Set
    print("\nEvaluating best model on training set...")
    train_loader_eval = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    
    train_inputs_arr = []
    train_pred_scalar, train_true_scalar = [], []
    train_pred_bn, train_true_bn = [], []
    train_pred_bp, train_true_bp = [], []
    train_pred_x1, train_true_x1 = [], []
    
    with torch.no_grad():
        for batch in train_loader_eval:
            inputs, y_scalar, y_bn, y_bp, y_x1 = [b.to(device) for b in batch]
            pred_scalar, pred_bn, pred_bp, pred_x1 = model(inputs)
            
            train_inputs_arr.append(inputs.cpu().numpy())
            train_pred_scalar.append(pred_scalar.cpu().numpy())
            train_true_scalar.append(y_scalar.cpu().numpy())
            train_pred_bn.append(pred_bn.cpu().numpy())
            train_true_bn.append(y_bn.cpu().numpy())
            train_pred_bp.append(pred_bp.cpu().numpy())
            train_true_bp.append(y_bp.cpu().numpy())
            train_pred_x1.append(pred_x1.cpu().numpy())
            train_true_x1.append(y_x1.cpu().numpy())
            
    # Concatenate results
    train_inputs_arr = np.vstack(train_inputs_arr)
    train_pred_scalar = np.vstack(train_pred_scalar)
    train_true_scalar = np.vstack(train_true_scalar)
    train_pred_bn = np.vstack(train_pred_bn)
    train_true_bn = np.vstack(train_true_bn)
    train_pred_bp = np.vstack(train_pred_bp)
    train_true_bp = np.vstack(train_true_bp)
    train_pred_x1 = np.vstack(train_pred_x1)
    train_true_x1 = np.vstack(train_true_x1)
    
    # Inverse-transform train to physical units
    raw_train_pred_scalar = scaler_y_scalar.inverse_transform(train_pred_scalar)
    raw_train_true_scalar = scaler_y_scalar.inverse_transform(train_true_scalar)
    raw_train_pred_bn = scaler_y_bn.inverse_transform(train_pred_bn)
    raw_train_true_bn = scaler_y_bn.inverse_transform(train_true_bn)
    raw_train_pred_bp = scaler_y_bp.inverse_transform(train_pred_bp)
    raw_train_true_bp = scaler_y_bp.inverse_transform(train_true_bp)
    raw_train_pred_x1 = scaler_y_x1.inverse_transform(train_pred_x1)
    raw_train_true_x1 = scaler_y_x1.inverse_transform(train_true_x1)
    
    # Compute Metrics on Physical (Unscaled) Units (Train Set)
    tr_gr_true = raw_train_true_scalar[:, 0]
    tr_gr_pred = raw_train_pred_scalar[:, 0]
    tr_gr_r2 = r2_score(tr_gr_true, tr_gr_pred)
    tr_gr_mae = mean_absolute_error(tr_gr_true, tr_gr_pred)
    
    tr_fr_true = raw_train_true_scalar[:, 1]
    tr_fr_pred = raw_train_pred_scalar[:, 1]
    tr_fr_r2 = r2_score(tr_fr_true, tr_fr_pred)
    tr_fr_mae = mean_absolute_error(tr_fr_true, tr_fr_pred)
    
    tr_bn_r2 = r2_score(raw_train_true_bn.flatten(), raw_train_pred_bn.flatten())
    tr_bn_mae = mean_absolute_error(raw_train_true_bn.flatten(), raw_train_pred_bn.flatten())
    
    tr_bp_r2 = r2_score(raw_train_true_bp.flatten(), raw_train_pred_bp.flatten())
    tr_bp_mae = mean_absolute_error(raw_train_true_bp.flatten(), raw_train_pred_bp.flatten())
    
    tr_x1_r2 = r2_score(raw_train_true_x1.flatten(), raw_train_pred_x1.flatten())
    tr_x1_mae = mean_absolute_error(raw_train_true_x1.flatten(), raw_train_pred_x1.flatten())
    
    print(f"\n================== TRAIN SET PERFORMANCE ({root_name.upper()}) ==================")
    print(f"Growth Rate (scalars[0]):  R² = {tr_gr_r2:.4f}  |  MAE = {tr_gr_mae:.4e}")
    print(f"Mode Frequency (scalars[1]): R² = {tr_fr_r2:.4f}  |  MAE = {tr_fr_mae:.4e}")
    print(f"Bn profile:                  R² = {tr_bn_r2:.4f}  |  MAE = {tr_bn_mae:.4e}")
    print(f"Bp profile:                  R² = {tr_bp_r2:.4f}  |  MAE = {tr_bp_mae:.4e}")
    print(f"X1 profile:                  R² = {tr_x1_r2:.4f}  |  MAE = {tr_x1_mae:.4e}")
    print("==========================================================")
    
    # Save final results and history for evaluate.py
    results_to_save = {
        'history': history,
        'train_meta': train_meta,
        'test_meta': test_meta,
        'pred_scalar': test_pred_scalar,
        'true_scalar': test_true_scalar,
        'pred_bn': test_pred_bn,
        'true_bn': test_true_bn,
        'pred_bp': test_pred_bp,
        'true_bp': test_true_bp,
        'pred_x1': test_pred_x1,
        'true_x1': test_true_x1,
        'raw_pred_scalar': raw_pred_scalar,
        'raw_true_scalar': raw_true_scalar,
        'raw_pred_bn': raw_pred_bn,
        'raw_true_bn': raw_true_bn,
        'raw_pred_bp': raw_pred_bp,
        'raw_true_bp': raw_true_bp,
        'raw_pred_x1': raw_pred_x1,
        'raw_true_x1': raw_true_x1,
        
        # Train values for evaluate.py
        'train_pred_scalar': train_pred_scalar,
        'train_true_scalar': train_true_scalar,
        'raw_train_pred_scalar': raw_train_pred_scalar,
        'raw_train_true_scalar': raw_train_true_scalar,
        'raw_train_pred_bn': raw_train_pred_bn,
        'raw_train_true_bn': raw_train_true_bn,
        'raw_train_pred_bp': raw_train_pred_bp,
        'raw_train_true_bp': raw_train_true_bp,
        'raw_train_pred_x1': raw_train_pred_x1,
        'raw_train_true_x1': raw_train_true_x1,
        
        'metrics': {
            'growth_rate': {'r2': gr_r2, 'mae': gr_mae},
            'frequency': {'r2': fr_r2, 'mae': fr_mae},
            'bn': {'r2': bn_r2, 'mae': bn_mae},
            'bp': {'r2': bp_r2, 'mae': bp_mae},
            'x1': {'r2': x1_r2, 'mae': x1_mae}
        },
        'train_metrics': {
            'growth_rate': {'r2': tr_gr_r2, 'mae': tr_gr_mae},
            'frequency': {'r2': tr_fr_r2, 'mae': tr_fr_mae},
            'bn': {'r2': tr_bn_r2, 'mae': tr_bn_mae},
            'bp': {'r2': tr_bp_r2, 'mae': tr_bp_mae},
            'x1': {'r2': tr_x1_r2, 'mae': tr_x1_mae}
        }
    }
    
    with open(results_path, 'wb') as f:
        pickle.dump(results_to_save, f)
    print(f"Saved evaluation results and training history to {results_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MARS/ML surrogate model.")
    parser.add_argument("--data_dir", type=str, default="/Users/smadireddy/Documents/Projects/CETOP/MARS/data/root1", 
                        help="Path to MATLAB data folder.")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")
    parser.add_argument("--patience", type=int, default=40, help="Early stopping patience.")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 128],
                        help="List of hidden layer dimensions for the shared encoder.")
    
    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout,
        patience=args.patience
    )
