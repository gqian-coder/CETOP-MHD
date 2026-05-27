import torch
import torch.nn as nn

class MARSSurrogateModel(nn.Module):
    """Multi-task PyTorch Neural Network for MARS simulations.
    
    Predicts scalar outputs (growth rate, frequency) and spatial profile outputs
    (Bn, Bp, X1) from a combined vector of equilibrium features, profiles, and
    mode numbers.
    """
    def __init__(self, input_dim=351, hidden_dims=[256, 128], scalar_dim=2, bn_dim=50, bp_dim=50, x1_dim=100, dropout_rate=0.1):
        super(MARSSurrogateModel, self).__init__()
        
        # Build Shared Encoder
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
            
        self.encoder = nn.Sequential(*layers)
        
        # Define multi-task heads
        last_hidden_dim = hidden_dims[-1]
        
        # Head for scalar outputs (growth rate, mode frequency)
        self.scalar_head = nn.Sequential(
            nn.Linear(last_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, scalar_dim)
        )
        
        # Head for Bn profile (shape 50)
        self.bn_head = nn.Sequential(
            nn.Linear(last_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, bn_dim)
        )
        
        # Head for Bp profile (shape 50)
        self.bp_head = nn.Sequential(
            nn.Linear(last_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, bp_dim)
        )
        
        # Head for X1 profile (shape 100)
        self.x1_head = nn.Sequential(
            nn.Linear(last_hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, x1_dim)
        )

    def forward(self, x):
        # Extract features through shared encoder
        shared_features = self.encoder(x)
        
        # Compute individual task predictions
        scalars = self.scalar_head(shared_features)
        bn = self.bn_head(shared_features)
        bp = self.bp_head(shared_features)
        x1 = self.x1_head(shared_features)
        
        return scalars, bn, bp, x1

if __name__ == "__main__":
    # Test local architecture instantiation
    model = MARSSurrogateModel()
    dummy_input = torch.randn(8, 351)
    scalars, bn, bp, x1 = model(dummy_input)
    
    print("Model Output Dimensions for batch size 8:")
    print(f"  dummy_input: {dummy_input.shape}")
    print(f"  scalars (growth, freq): {scalars.shape}")
    print(f"  Bn profile: {bn.shape}")
    print(f"  Bp profile: {bp.shape}")
    print(f"  X1 profile: {x1.shape}")
