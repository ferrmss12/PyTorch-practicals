import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from data import load_features
from model import RiskNet, cox_ph_loss, c_index
import pandas as pd

torch.manual_seed(42)
EPOCHS, LR, FOLDS = 150, 1e-3, 5


def train_fold(X_tr, y_tr, X_te, y_te, weight_decay):
    model = RiskNet(n_features=X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    t_tr, e_tr = y_tr
    for _ in range(EPOCHS):  # full-batch gradient descent (no mini-batches) 
        # cox networks are usually trained with full-batch gradient descent, since the loss function is based on the entire dataset
        model.train()
        loss = cox_ph_loss(model(X_tr), t_tr, e_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        risk = model(X_te)
    return c_index(risk.numpy(), y_te[0].numpy(), y_te[1].numpy())


def evaluate(name, X, surv, weight_decay=1e-3):
    X = X.values.astype(np.float32)
    time = surv["time"].values.astype(np.float32)
    event = surv["event"].values.astype(np.float32)
    scores = []
    for tr, te in KFold(n_splits=FOLDS, shuffle=True, random_state=42).split(X):
        scaler = StandardScaler().fit(X[tr])
        to_t = lambda a: torch.tensor(a, dtype=torch.float32)
        scores.append(train_fold(
            to_t(scaler.transform(X[tr])), (to_t(time[tr]), to_t(event[tr])),
            to_t(scaler.transform(X[te])), (to_t(time[te]), to_t(event[te])),
            weight_decay))
    print(f"{name:10s} ({X.shape[1]:4d} features): c-index {np.mean(scores):.3f} ± {np.std(scores):.3f}")


if __name__ == "__main__":
    features, surv = load_features()
    for name, X in features.items():
        if X is not None:
            evaluate(name, X, surv)
    combo = pd.concat([features["clinical"], features["vae"]], axis=1)
    evaluate("clin+vae", combo, surv)