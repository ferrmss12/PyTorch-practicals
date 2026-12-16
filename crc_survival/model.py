import torch
import torch.nn as nn

# C-index is a metric for survival models, measuring the concordance between predicted risk scores and actual survival times. A higher C-index indicates better predictive performance
# Cox loss is a loss function used to train survival models based on the Cox proportional hazards model. 
# It maximizes the partial likelihood of the observed survival times given the predicted risk scores, allowing the model to learn to predict relative risk of events (e.g., death) over time

class RiskNet(nn.Module):
    """Log-hazard model for survival analysis. Predicts a single risk score per patient."""

    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),  # Risk
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # [n, 1] -> [n]


def cox_ph_loss(risk, time, event):
    """Log-verosimilitud parcial de Cox (negativa, para minimizarla)."""
    order = torch.argsort(time, descending=True)  
    risk, event = risk[order], event[order]
    # cunsum of the exponentials of the risk scores, in log-space for numerical stability
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    # only deceased patients contribute to the loss, and we subtract the log-cumsum of the risk scores of all patients who survived longer than them
    return -((risk - log_cumsum) * event).sum() / event.sum().clamp(min=1)


def c_index(risk, time, event):
    """Concordance index: fraction of comparable pairs that are concordant (higher risk = shorter survival)"""
    n = len(time)
    concordant = comparable = 0.0
    for i in range(n):
        if event[i] == 0:
            continue  # We can only compare patients that died (event=1) with those that survived longer (event=0)
        for j in range(n):
            if time[j] > time[i]:  
                comparable += 1
                concordant += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return concordant / comparable if comparable else float("nan")


if __name__ == "__main__":
    torch.manual_seed(0)
    time = torch.tensor([100., 200., 300., 400., 500.])
    event = torch.tensor([1., 0., 1., 1., 0.])
    good = torch.tensor([2., 1., 0.5, 0., -1.])   
    bad = -good                                    
    for name, r in [("good", good), ("bad", bad)]:
        print(f"{name}: loss {cox_ph_loss(r, time, event):.3f} | c-index {c_index(r, time, event):.2f}")