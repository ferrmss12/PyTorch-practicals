import torch
import torch.nn as nn

# nn.Module is the base class for all neural network modules in PyTorch
# nn.Linear is a fully connected layer
# nn.ReLU is the rectified linear unit activiation function
# nn.Dropout is a regularization that randomly sets a fraction of input units to 0 to prevent overfitting
# Output is 12 logits (one per cancer type)

class CancerClassifier(nn.Module):
    """Multilayer perceptron for classifying cancer types from gene expression data"""
# ReLU adds non-linearity, as two linear layers in a row can be combined into one linear layer, which would limit the model's expressiveness
# hidden = 256 is the number of neurons , its a hiddne layer as its not the input (genes) nor the output (classes)

    def __init__(self, n_genes: int, n_classes: int,
                 hidden1: int = 256, hidden2: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            # Hidden layer 1: genes -> 256 "programs"
            nn.Linear(n_genes, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Hidden layer 2: 256 programs -> 64 patterns
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Output: 64 patterns -> 12 cancer-type scores (no ReLU!)
            nn.Linear(hidden2, n_classes),
        )

    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = CancerClassifier(n_genes=5000, n_classes=12)
    fake_batch = torch.randn(4, 5000)  # 4 random samples
    print("Output shape:", model(fake_batch).shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    

