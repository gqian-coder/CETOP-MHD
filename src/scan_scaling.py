import os
import pickle
import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt

from model import MARSSurrogateModel
from predict import load_scalers_and_model, predict_single_file

def scan_parameter_scaling(mat_file_path, scalers_path="scalers_root1.pkl", model_path="mars_model_root1.pt", hidden_dims=[512, 512, 256, 256], output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load trained model and scalers
    print(f"Loading model and scalers...")
    scalers, model, device = load_scalers_and_model(
        scalers_path=scalers_path,
        model_path=model_path,
        hidden_dims=hidden_dims
    )
    
    # 2. Load MATLAB file baseline data
    print(f"Loading baseline MAT file: {mat_file_path}")
    mat = scipy.io.loadmat(mat_file_path)
    struct = mat['QHDB'][0, 0]
    
    # Extract baseline inputs
    n = struct['n'][0, 0]
    bound = struct['bound'].flatten()
    pprime = struct['pprime'].flatten()
    ffprime = struct['ffprime'].flatten()
    ne = struct['ne'].flatten()
    rot_base = struct['rot'].flatten()
    res_base = struct['resistivity'].flatten()
    
    # Identify Toroidal Mode number
    n_number = int(n)
    file_basename = os.path.basename(mat_file_path)
    file_name_no_ext = os.path.splitext(file_basename)[0]
    
    # --- APPLICATION 1: 1D Parameter sweeps ---
    print("Running 1D parameter sweeps...")
    scale_factors = np.linspace(0.0, 5.0, 100) # scan from 0x to 5x baseline amplitude
    
    # Sweep Resistivity (fixing rotation at 1x baseline)
    gr_sweep_res = []
    fr_sweep_res = []
    for s in scale_factors:
        res_scanned = res_base * s
        inp = np.concatenate([[n], bound, pprime, ffprime, ne, rot_base, res_scanned])
        inp_scaled = scalers['scaler_x'].transform([inp])
        inp_tensor = torch.tensor(inp_scaled, dtype=torch.float32).to(device)
        with torch.no_grad():
            pred_scalar, _, _, _ = model(inp_tensor)
        raw_pred = scalers['scaler_y_scalar'].inverse_transform(pred_scalar.cpu().numpy())[0]
        gr_sweep_res.append(raw_pred[0])
        fr_sweep_res.append(raw_pred[1])
        
    # Sweep Rotation (fixing resistivity at 1x baseline)
    gr_sweep_rot = []
    fr_sweep_rot = []
    for s in scale_factors:
        rot_scanned = rot_base * s
        inp = np.concatenate([[n], bound, pprime, ffprime, ne, rot_scanned, res_base])
        inp_scaled = scalers['scaler_x'].transform([inp])
        inp_tensor = torch.tensor(inp_scaled, dtype=torch.float32).to(device)
        with torch.no_grad():
            pred_scalar, _, _, _ = model(inp_tensor)
        raw_pred = scalers['scaler_y_scalar'].inverse_transform(pred_scalar.cpu().numpy())[0]
        gr_sweep_rot.append(raw_pred[0])
        fr_sweep_rot.append(raw_pred[1])

    # Plot 1D Sweeps
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Res scan vs Growth Rate
    axes[0, 0].plot(scale_factors, gr_sweep_res, color='#d62728', linewidth=2.5)
    axes[0, 0].axvline(1.0, color='gray', linestyle='--', label='Baseline')
    axes[0, 0].set_title(f'Growth Rate vs. Resistivity Scaling', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Resistivity Scaling Factor (relative to baseline)', fontsize=10)
    axes[0, 0].set_ylabel('Growth Rate ($\gamma$)', fontsize=10)
    axes[0, 0].grid(True, ls="--", alpha=0.5)
    axes[0, 0].legend()
    
    # Res scan vs Frequency
    axes[0, 1].plot(scale_factors, fr_sweep_res, color='#bcbd22', linewidth=2.5)
    axes[0, 1].axvline(1.0, color='gray', linestyle='--')
    axes[0, 1].set_title(f'Frequency vs. Resistivity Scaling', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Resistivity Scaling Factor (relative to baseline)', fontsize=10)
    axes[0, 1].set_ylabel('Mode Frequency ($\omega$)', fontsize=10)
    axes[0, 1].grid(True, ls="--", alpha=0.5)
    
    # Rot scan vs Growth Rate
    axes[1, 0].plot(scale_factors, gr_sweep_rot, color='#1f77b4', linewidth=2.5)
    axes[1, 0].axvline(1.0, color='gray', linestyle='--')
    axes[1, 0].set_title(f'Growth Rate vs. Rotation Scaling', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Rotation Scaling Factor (relative to baseline)', fontsize=10)
    axes[1, 0].set_ylabel('Growth Rate ($\gamma$)', fontsize=10)
    axes[1, 0].grid(True, ls="--", alpha=0.5)
    
    # Rot scan vs Frequency
    axes[1, 1].plot(scale_factors, fr_sweep_rot, color='#9467bd', linewidth=2.5)
    axes[1, 1].axvline(1.0, color='gray', linestyle='--')
    axes[1, 1].set_title(f'Frequency vs. Rotation Scaling', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Rotation Scaling Factor (relative to baseline)', fontsize=10)
    axes[1, 1].set_ylabel('Mode Frequency ($\omega$)', fontsize=10)
    axes[1, 1].grid(True, ls="--", alpha=0.5)
    
    plt.suptitle(f'1D Scaling Scans (Baseline: {file_basename}, n={n_number})', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    scan_1d_path = os.path.join(output_dir, f"scan_1d_scaling_{file_name_no_ext}.png")
    plt.savefig(scan_1d_path, dpi=200)
    plt.close()
    print(f"Saved 1D scaling scans plot to {scan_1d_path}")
    
    # --- APPLICATION 2: 2D Sweep & Marginal Stability Contours ---
    print("Running 2D grid scan...")
    rot_factors = np.linspace(0.0, 4.0, 50)
    res_factors = np.linspace(0.0, 4.0, 50)
    
    ROT, RES = np.meshgrid(rot_factors, res_factors)
    GR = np.zeros_like(ROT)
    FR = np.zeros_like(ROT)
    
    for i in range(len(res_factors)):
        for j in range(len(rot_factors)):
            res_val = res_base * res_factors[i]
            rot_val = rot_base * rot_factors[j]
            
            inp = np.concatenate([[n], bound, pprime, ffprime, ne, rot_val, res_val])
            inp_scaled = scalers['scaler_x'].transform([inp])
            inp_tensor = torch.tensor(inp_scaled, dtype=torch.float32).to(device)
            with torch.no_grad():
                pred_scalar, _, _, _ = model(inp_tensor)
            raw_pred = scalers['scaler_y_scalar'].inverse_transform(pred_scalar.cpu().numpy())[0]
            GR[i, j] = raw_pred[0]
            FR[i, j] = raw_pred[1]
            
    # Plot 2D Contours
    plt.figure(figsize=(8, 6.5))
    
    # Draw growth rate contours
    contour = plt.contourf(ROT, RES, GR, levels=30, cmap='RdYlBu_r')
    cbar = plt.colorbar(contour)
    cbar.set_label('Predicted Growth Rate ($\gamma$)', fontsize=11)
    
    # Highlight the marginal stability curve (where growth rate is exactly 0)
    # Check if there is both stable and unstable regions in our sweep space to draw contour at 0
    if GR.min() < 0.0 and GR.max() > 0.0:
        plt.contour(ROT, RES, GR, levels=[0.0], colors='black', linewidths=3, linestyles='-')
        # Add label for marginal stability
        plt.text(1.2, 1.2, 'Marginal Stability ($\gamma = 0$)', color='black', fontsize=12, fontweight='bold',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'))
        
    # Mark baseline case (1.0, 1.0)
    plt.scatter(1.0, 1.0, color='lime', marker='*', s=250, edgecolor='black', zorder=5, label='Baseline Simulation')
    
    plt.title(f'Marginal Stability Boundary in (Rotation, Resistivity) Plane', fontsize=13, fontweight='bold')
    plt.xlabel('Rotation Scaling Factor (relative to baseline)', fontsize=11)
    plt.ylabel('Resistivity Scaling Factor (relative to baseline)', fontsize=11)
    plt.grid(True, ls=":", color='black', alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    
    scan_2d_path = os.path.join(output_dir, f"marginal_stability_contour_{file_name_no_ext}.png")
    plt.savefig(scan_2d_path, dpi=200)
    plt.close()
    print(f"Saved 2D marginal stability contour plot to {scan_2d_path}")

if __name__ == "__main__":
    import sys
    # Use first file in dataset as baseline
    mat_file = "data/root1/QHDB_115062.04500_1_1_1_1.mat"
    if len(sys.argv) > 1:
        mat_file = sys.argv[1]
        
    scan_parameter_scaling(mat_file)
