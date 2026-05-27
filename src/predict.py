import os
import sys
import pickle
import numpy as np
import scipy.io
import torch

from model import MARSSurrogateModel

def load_scalers_and_model(scalers_path="scalers.pkl", model_path="mars_model.pt"):
    """Loads saved scalers and trained PyTorch model."""
    if not os.path.exists(scalers_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Model or scalers file not found. Please train the model first.")
        
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = MARSSurrogateModel(
        input_dim=351, 
        hidden_dims=[256, 128], 
        scalar_dim=2, 
        bn_dim=50, 
        bp_dim=50, 
        x1_dim=100, 
        dropout_rate=0.1
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    return scalers, model, device

def predict_single_file(mat_file_path, scalers, model, device):
    """Predicts outputs for a single MATLAB file."""
    # Load and parse MATLAB file
    mat = scipy.io.loadmat(mat_file_path)
    struct = mat['QHDB'][0, 0]
    
    # 1. Extract inputs
    n = struct['n'][0, 0]
    bound = struct['bound'].flatten()
    pprime = struct['pprime'].flatten()
    ffprime = struct['ffprime'].flatten()
    ne = struct['ne'].flatten()
    rot = struct['rot'].flatten()
    resistivity = struct['resistivity'].flatten()
    
    # Concatenate inputs
    inp = np.concatenate([[n], bound, pprime, ffprime, ne, rot, resistivity])
    
    # Scale inputs
    inp_scaled = scalers['scaler_x'].transform([inp])
    inp_tensor = torch.tensor(inp_scaled, dtype=torch.float32).to(device)
    
    # 2. Run prediction
    with torch.no_grad():
        pred_scalar, pred_bn, pred_bp, pred_x1 = model(inp_tensor)
        
    # 3. Inverse transform targets to physical units
    raw_pred_scalar = scalers['scaler_y_scalar'].inverse_transform(pred_scalar.cpu().numpy())[0]
    raw_pred_bn = scalers['scaler_y_bn'].inverse_transform(pred_bn.cpu().numpy())[0]
    raw_pred_bp = scalers['scaler_y_bp'].inverse_transform(pred_bp.cpu().numpy())[0]
    raw_pred_x1 = scalers['scaler_y_x1'].inverse_transform(pred_x1.cpu().numpy())[0]
    
    # Check if ground truth exists in file
    has_truth = 'RESULT' in struct.dtype.names
    truth_dict = {}
    if has_truth:
        res = struct['RESULT'].flatten()
        truth_dict['growth_rate'] = res[3]
        truth_dict['frequency'] = res[4]
        truth_dict['bn'] = struct['Bn'].flatten()
        truth_dict['bp'] = struct['Bp'].flatten()
        truth_dict['x1'] = struct['X1'].flatten()
        
    return {
        'pred_growth_rate': raw_pred_scalar[0],
        'pred_frequency': raw_pred_scalar[1],
        'pred_bn': raw_pred_bn,
        'pred_bp': raw_pred_bp,
        'pred_x1': raw_pred_x1,
        'has_truth': has_truth,
        'truth': truth_dict
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_mat_file>")
        sys.exit(1)
        
    mat_path = sys.argv[1]
    if not os.path.exists(mat_path):
        print(f"Error: File not found at {mat_path}")
        sys.exit(1)
        
    try:
        scalers, model, device = load_scalers_and_model()
        results = predict_single_file(mat_path, scalers, model, device)
        
        print(f"\n================ Predictions for {os.path.basename(mat_path)} ================")
        print(f"Predicted Growth Rate:  {results['pred_growth_rate']:.6f}")
        print(f"Predicted Frequency:    {results['pred_frequency']:.6f}")
        
        if results['has_truth']:
            truth = results['truth']
            print("-" * 50)
            print(f"Actual Growth Rate:     {truth['growth_rate']:.6f}  (Diff: {abs(results['pred_growth_rate'] - truth['growth_rate']):.6f})")
            print(f"Actual Frequency:       {truth['frequency']:.6f}  (Diff: {abs(results['pred_frequency'] - truth['frequency']):.6f})")
            
            # Compute profile MSEs
            bn_mse = np.mean((results['pred_bn'] - truth['bn'])**2)
            bp_mse = np.mean((results['pred_bp'] - truth['bp'])**2)
            x1_mse = np.mean((results['pred_x1'] - truth['x1'])**2)
            print("-" * 50)
            print(f"Bn Profile Mean Squared Error: {bn_mse:.6e}")
            print(f"Bp Profile Mean Squared Error: {bp_mse:.6e}")
            print(f"X1 Profile Mean Squared Error: {x1_mse:.6e}")
            
        print("========================================================================\n")
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
