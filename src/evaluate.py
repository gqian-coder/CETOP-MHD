import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def generate_plots(results_path="test_results.pkl", output_dir="plots", root_name=None):
    suffix = f"_{root_name}" if root_name else ""
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Load results
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
        
    history = results['history']
    test_meta = results['test_meta']
    
    # Test set predictions and truths
    raw_true_scalar = results['raw_true_scalar']
    raw_pred_scalar = results['raw_pred_scalar']
    raw_true_bn = results['raw_true_bn']
    raw_pred_bn = results['raw_pred_bn']
    raw_true_bp = results['raw_true_bp']
    raw_pred_bp = results['raw_pred_bp']
    raw_true_x1 = results['raw_true_x1']
    raw_pred_x1 = results['raw_pred_x1']
    metrics = results['metrics']
    
    # Train set predictions and truths
    train_meta = results.get('train_meta', None)
    raw_train_true_scalar = results.get('raw_train_true_scalar', None)
    raw_train_pred_scalar = results.get('raw_train_pred_scalar', None)
    raw_train_true_bn = results.get('raw_train_true_bn', None)
    raw_train_pred_bn = results.get('raw_train_pred_bn', None)
    raw_train_true_bp = results.get('raw_train_true_bp', None)
    raw_train_pred_bp = results.get('raw_train_pred_bp', None)
    raw_train_true_x1 = results.get('raw_train_true_x1', None)
    raw_train_pred_x1 = results.get('raw_train_pred_x1', None)
    train_metrics = results.get('train_metrics', None)
    
    # ----------------------------------------------------
    # Plot 1: Loss Curve
    # ----------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_loss'], label='Train Loss', color='#1f77b4', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', color='#ff7f0e', linewidth=2)
    plt.yscale('log')
    plt.title('Multi-Task Model Training Loss Curve', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (Log Scale MSE)', fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_path = os.path.join(output_dir, f"loss_curve{suffix}.png")
    plt.savefig(loss_path, dpi=200)
    plt.close()
    print(f"Saved loss curve to {loss_path}")
    
    # ----------------------------------------------------
    # Plot 2: Test Parity Plots (Growth Rate and Frequency)
    # ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    
    # Growth Rate
    gr_true = raw_true_scalar[:, 0]
    gr_pred = raw_pred_scalar[:, 0]
    gr_r2 = metrics['growth_rate']['r2']
    
    axes[0].scatter(gr_true, gr_pred, color='#2ca02c', alpha=0.7, edgecolors='k', s=60)
    # Diagonal line
    gr_min = min(gr_true.min(), gr_pred.min())
    gr_max = max(gr_true.max(), gr_pred.max())
    axes[0].plot([gr_min, gr_max], [gr_min, gr_max], 'r--', linewidth=2)
    axes[0].set_title(f'Growth Rate Parity Plot (R² = {gr_r2:.4f})', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('True Growth Rate', fontsize=11)
    axes[0].set_ylabel('Predicted Growth Rate', fontsize=11)
    axes[0].grid(True, ls="--", alpha=0.5)
    
    # Frequency
    fr_true = raw_true_scalar[:, 1]
    fr_pred = raw_pred_scalar[:, 1]
    fr_r2 = metrics['frequency']['r2']
    
    axes[1].scatter(fr_true, fr_pred, color='#9467bd', alpha=0.7, edgecolors='k', s=60)
    # Diagonal line
    fr_min = min(fr_true.min(), fr_pred.min())
    fr_max = max(fr_true.max(), fr_pred.max())
    axes[1].plot([fr_min, fr_max], [fr_min, fr_max], 'r--', linewidth=2)
    axes[1].set_title(f'Mode Frequency Parity Plot (R² = {fr_r2:.4f})', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('True Mode Frequency', fontsize=11)
    axes[1].set_ylabel('Predicted Mode Frequency', fontsize=11)
    axes[1].grid(True, ls="--", alpha=0.5)
    
    plt.suptitle('Test Set Parity Plots', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    parity_path = os.path.join(output_dir, f"parity_plots{suffix}.png")
    plt.savefig(parity_path, dpi=200)
    plt.close()
    print(f"Saved test parity plots to {parity_path}")
    
    # ----------------------------------------------------
    # Plot 2b: Train Parity Plots (Growth Rate and Frequency)
    # ----------------------------------------------------
    if raw_train_true_scalar is not None and train_metrics is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        
        # Growth Rate
        tr_gr_true = raw_train_true_scalar[:, 0]
        tr_gr_pred = raw_train_pred_scalar[:, 0]
        tr_gr_r2 = train_metrics['growth_rate']['r2']
        
        axes[0].scatter(tr_gr_true, tr_gr_pred, color='#2ca02c', alpha=0.7, edgecolors='k', s=60)
        tr_gr_min = min(tr_gr_true.min(), tr_gr_pred.min())
        tr_gr_max = max(tr_gr_true.max(), tr_gr_pred.max())
        axes[0].plot([tr_gr_min, tr_gr_max], [tr_gr_min, tr_gr_max], 'r--', linewidth=2)
        axes[0].set_title(f'Growth Rate Parity Plot (R² = {tr_gr_r2:.4f})', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('True Growth Rate', fontsize=11)
        axes[0].set_ylabel('Predicted Growth Rate', fontsize=11)
        axes[0].grid(True, ls="--", alpha=0.5)
        
        # Frequency
        tr_fr_true = raw_train_true_scalar[:, 1]
        tr_fr_pred = raw_train_pred_scalar[:, 1]
        tr_fr_r2 = train_metrics['frequency']['r2']
        
        axes[1].scatter(tr_fr_true, tr_fr_pred, color='#9467bd', alpha=0.7, edgecolors='k', s=60)
        tr_fr_min = min(tr_fr_true.min(), tr_fr_pred.min())
        tr_fr_max = max(tr_fr_true.max(), tr_fr_pred.max())
        axes[1].plot([tr_fr_min, tr_fr_max], [tr_fr_min, tr_fr_max], 'r--', linewidth=2)
        axes[1].set_title(f'Mode Frequency Parity Plot (R² = {tr_fr_r2:.4f})', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('True Mode Frequency', fontsize=11)
        axes[1].set_ylabel('Predicted Mode Frequency', fontsize=11)
        axes[1].grid(True, ls="--", alpha=0.5)
        
        plt.suptitle('Training Set Parity Plots', fontsize=15, fontweight='bold', y=0.98)
        plt.tight_layout()
        train_parity_path = os.path.join(output_dir, f"train_parity_plots{suffix}.png")
        plt.savefig(train_parity_path, dpi=200)
        plt.close()
        print(f"Saved training parity plots to {train_parity_path}")
    
    # ----------------------------------------------------
    # Plot 3: Test Profile Predictions Comparison (Bn, Bp, X1)
    # ----------------------------------------------------
    num_samples_to_plot = min(3, len(raw_true_bn))
    fig, axes = plt.subplots(num_samples_to_plot, 3, figsize=(15, 4 * num_samples_to_plot))
    
    if num_samples_to_plot == 1:
        axes = np.expand_dims(axes, axis=0) # ensure 2D array for indexing
        
    for i in range(num_samples_to_plot):
        file_name = test_meta['file_names'][i]
        n_number = int(test_meta['raw_inputs'][i, 0])
        
        # Bn Plot (column 0)
        axes[i, 0].plot(raw_true_bn[i], 'k-', label='True MARS', linewidth=2)
        axes[i, 0].plot(raw_pred_bn[i], 'r--', label='ML Predict', linewidth=2)
        axes[i, 0].set_title(f'{file_name} | Bn (n={n_number})', fontsize=10, fontweight='bold')
        axes[i, 0].set_xlabel('Radial Grid Index', fontsize=9)
        axes[i, 0].set_ylabel('Magnitude', fontsize=9)
        axes[i, 0].grid(True, ls="--", alpha=0.5)
        if i == 0:
            axes[i, 0].legend(fontsize=8)
            
        # Bp Plot (column 1)
        axes[i, 1].plot(raw_true_bp[i], 'k-', label='True MARS', linewidth=2)
        axes[i, 1].plot(raw_pred_bp[i], 'r--', label='ML Predict', linewidth=2)
        axes[i, 1].set_title(f'Bp profile', fontsize=10, fontweight='bold')
        axes[i, 1].set_xlabel('Radial Grid Index', fontsize=9)
        axes[i, 1].grid(True, ls="--", alpha=0.5)
        if i == 0:
            axes[i, 1].legend(fontsize=8)
            
        # X1 Plot (column 2)
        axes[i, 2].plot(raw_true_x1[i], 'k-', label='True MARS', linewidth=2)
        axes[i, 2].plot(raw_pred_x1[i], 'r--', label='ML Predict', linewidth=2)
        axes[i, 2].set_title(f'X1 Displacement', fontsize=10, fontweight='bold')
        axes[i, 2].set_xlabel('Displacement Grid Index', fontsize=9)
        axes[i, 2].grid(True, ls="--", alpha=0.5)
        if i == 0:
            axes[i, 2].legend(fontsize=8)
            
    plt.suptitle('Test Set Spatial Mode Structure Prediction vs. MARS Simulations', fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    profile_path = os.path.join(output_dir, f"profile_predictions{suffix}.png")
    plt.savefig(profile_path, dpi=200)
    plt.close()
    print(f"Saved test profile predictions to {profile_path}")

    # ----------------------------------------------------
    # Plot 3b: Train Profile Predictions Comparison (Bn, Bp, X1)
    # ----------------------------------------------------
    if train_meta is not None:
        num_samples_to_plot_train = min(3, len(raw_train_true_bn))
        fig, axes = plt.subplots(num_samples_to_plot_train, 3, figsize=(15, 4 * num_samples_to_plot_train))
        if num_samples_to_plot_train == 1:
            axes = np.expand_dims(axes, axis=0)
            
        for i in range(num_samples_to_plot_train):
            file_name = train_meta['file_names'][i]
            n_number = int(train_meta['raw_inputs'][i, 0])
            
            # Bn Plot
            axes[i, 0].plot(raw_train_true_bn[i], 'k-', label='True MARS', linewidth=2)
            axes[i, 0].plot(raw_train_pred_bn[i], 'r--', label='ML Predict', linewidth=2)
            axes[i, 0].set_title(f'{file_name} | Bn (n={n_number})', fontsize=10, fontweight='bold')
            axes[i, 0].set_xlabel('Radial Grid Index', fontsize=9)
            axes[i, 0].set_ylabel('Magnitude', fontsize=9)
            axes[i, 0].grid(True, ls="--", alpha=0.5)
            if i == 0:
                axes[i, 0].legend(fontsize=8)
                
            # Bp Plot
            axes[i, 1].plot(raw_train_true_bp[i], 'k-', label='True MARS', linewidth=2)
            axes[i, 1].plot(raw_train_pred_bp[i], 'r--', label='ML Predict', linewidth=2)
            axes[i, 1].set_title(f'Bp profile', fontsize=10, fontweight='bold')
            axes[i, 1].set_xlabel('Radial Grid Index', fontsize=9)
            axes[i, 1].grid(True, ls="--", alpha=0.5)
            if i == 0:
                axes[i, 1].legend(fontsize=8)
                
            # X1 Plot
            axes[i, 2].plot(raw_train_true_x1[i], 'k-', label='True MARS', linewidth=2)
            axes[i, 2].plot(raw_train_pred_x1[i], 'r--', label='ML Predict', linewidth=2)
            axes[i, 2].set_title(f'X1 Displacement', fontsize=10, fontweight='bold')
            axes[i, 2].set_xlabel('Displacement Grid Index', fontsize=9)
            axes[i, 2].grid(True, ls="--", alpha=0.5)
            if i == 0:
                axes[i, 2].legend(fontsize=8)
                
        plt.suptitle('Training Set Spatial Mode Structure Prediction vs. MARS Simulations', fontsize=14, fontweight='bold', y=0.99)
        plt.tight_layout()
        train_profile_path = os.path.join(output_dir, f"train_profile_predictions{suffix}.png")
        plt.savefig(train_profile_path, dpi=200)
        plt.close()
        print(f"Saved training profile predictions to {train_profile_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate MARS/ML model.")
    parser.add_argument("--results_path", type=str, default="test_results.pkl",
                        help="Path to pickle file containing training results.")
    parser.add_argument("--output_dir", type=str, default="plots",
                        help="Directory to save the generated plots.")
    parser.add_argument("--root_name", type=str, default=None,
                        help="Root name to suffix the output files (e.g. root1).")
    
    args = parser.parse_args()
    generate_plots(
        results_path=args.results_path,
        output_dir=args.output_dir,
        root_name=args.root_name
    )
