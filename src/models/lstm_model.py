"""LSTM training, prediction, and artifact persistence.

Reads the 4 observation weeks of a user in order (`(users, 4, features)`, already
standardized by `load_lstm_all`) and returns one churn score per user.

`train_lstm` returns the model at its best epoch (highest val PR-AUC) and a dict with the
per-epoch history. `save_artifacts` writes the weights (.pt), the fitted scaler (joblib),
predictions (parquet) and metrics (JSON) under `models/<name>_*`. The scaler belongs to the
model: new data has to be scaled with it before scoring.

Hyperparameters live in `src.models.config` (`LSTM_PARAMS`, `LSTM_TRAIN_PARAMS`,
`LSTM_SEEDS`). They are the values planned before the first run, not the result of a search.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import LSTM_PARAMS, LSTM_TRAIN_PARAMS, MODELS_DIR, SEED
from .data_loaders import class_imbalance_ratio
from .evaluate import compute_metrics, find_best_threshold


class ChurnLSTM(nn.Module):
    """LSTM over the weeks, then a small head on the last hidden state. Returns logits."""

    def __init__(
        self, n_features: int, hidden_size: int, num_layers: int, dropout: float, head_hidden: int
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,  # between the LSTM layers
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1]).squeeze(-1)  # h_n[-1]: last week, top layer


def seed_everything(seed: int) -> None:
    """Seed every random source and force deterministic torch operations.

    The number of threads still matters: it changes the order of floating-point sums, so the
    last digits can differ. `notebooks/phase4_lstm.ipynb` trains with one thread per model.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _predict_logits(model: ChurnLSTM, X: np.ndarray, batch_size: int = 4096) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in torch.from_numpy(X).split(batch_size)])


def predict_proba(model: ChurnLSTM, X: np.ndarray) -> np.ndarray:
    """Churn score per user. `X` must already be scaled with the model's scaler."""
    return torch.sigmoid(_predict_logits(model, X)).numpy()


def train_lstm(
    data: dict,
    params: dict | None = None,
    train_params: dict | None = None,
    seed: int = SEED,
) -> tuple[ChurnLSTM, dict]:
    """Train on `data["train"]`, early-stop on val PR-AUC, return the best epoch's model.

    `data` is the output of `load_lstm_all`. Only the train and val entries are read.
    """
    params = dict(params or LSTM_PARAMS)
    tp = dict(train_params or LSTM_TRAIN_PARAMS)
    seed_everything(seed)

    X_train = torch.from_numpy(data["train"]["X"])
    y_train = torch.from_numpy(data["train"]["y"])
    X_val, y_val = data["val"]["X"], data["val"]["y"]

    model = ChurnLSTM(n_features=X_train.shape[2], **params)
    pos_weight = class_imbalance_ratio(data["train"]["y"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=tp["learning_rate"], weight_decay=tp["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",  # PR-AUC: higher is better
        factor=tp["lr_scheduler_factor"],
        patience=tp["lr_scheduler_patience"],
    )

    history: list[dict] = []
    best_epoch, best_pr_auc, best_state = 0, -1.0, None
    for epoch in range(1, tp["max_epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        loss_sum = 0.0
        for idx in torch.randperm(len(X_train)).split(tp["batch_size"]):
            optimizer.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tp["grad_clip_norm"])
            optimizer.step()
            loss_sum += loss.item() * len(idx)

        val_logits = _predict_logits(model, X_val)
        val_pr_auc = float(average_precision_score(y_val, val_logits.numpy()))
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(X_train),
                "val_loss": float(loss_fn(val_logits, torch.from_numpy(y_val))),
                "val_pr_auc": val_pr_auc,
                "learning_rate": lr,
            }
        )

        if val_pr_auc > best_pr_auc:
            best_epoch, best_pr_auc = epoch, val_pr_auc
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= tp["early_stopping_patience"]:
            break
        scheduler.step(val_pr_auc)

    model.load_state_dict(best_state)
    model.eval()
    fit_info = {
        "seed": seed,
        "torch_threads": torch.get_num_threads(),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "pos_weight": pos_weight,
        "history": history,
        "val_metrics": compute_metrics(y_val, predict_proba(model, X_val)),
    }
    return model, fit_info


def save_artifacts(
    model: ChurnLSTM,
    scaler: StandardScaler,
    feature_names: list[str],
    name: str,
    val_predictions: tuple[pd.Series, np.ndarray],  # (y_true indexed by user_id, y_proba)
    test_predictions: tuple[pd.Series, np.ndarray],
    fit_info: dict,
    params: dict | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Save weights, scaler, predictions, and metrics under `<models_dir>/<name>_*`.

    Same policy as the XGBoost version: the threshold maximises F1 on val and is then
    frozen for test. Returns {val: {...}, test: {...}, paths: {...}}.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": models_dir / f"{name}.pt",
        "scaler": models_dir / f"{name}_scaler.joblib",
        "metrics": models_dir / f"{name}_metrics.json",
        "predictions": models_dir / f"{name}_predictions.parquet",
    }

    torch.save(model.state_dict(), paths["model"])
    joblib.dump(scaler, paths["scaler"])

    y_val_true, y_val_proba = val_predictions
    y_test_true, y_test_proba = test_predictions
    threshold, _ = find_best_threshold(y_val_true.to_numpy(), y_val_proba)
    val_metrics = compute_metrics(y_val_true.to_numpy(), y_val_proba, threshold=threshold)
    test_metrics = compute_metrics(y_test_true.to_numpy(), y_test_proba, threshold=threshold)

    payload = {
        "model": "lstm",
        "name": name,
        # Needed to rebuild the network and feed it columns in the right order.
        "model_params": {"n_features": len(feature_names), **(params or LSTM_PARAMS)},
        "feature_names": list(feature_names),
        "fit_info": fit_info,
        "threshold": threshold,
        "val": val_metrics,
        "test": test_metrics,
    }
    with open(paths["metrics"], "w") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame(
        {
            "user_id": list(y_val_true.index) + list(y_test_true.index),
            "split": ["val"] * len(y_val_true) + ["test"] * len(y_test_true),
            "y_true": np.concatenate([y_val_true.to_numpy(), y_test_true.to_numpy()]),
            "y_proba": np.concatenate([y_val_proba, y_test_proba]),
        }
    ).to_parquet(paths["predictions"], index=False)

    return {
        "val": val_metrics,
        "test": test_metrics,
        "paths": {k: str(p) for k, p in paths.items()},
    }


def load_model(name: str, models_dir: Path = MODELS_DIR) -> tuple[ChurnLSTM, StandardScaler]:
    """Rebuild a saved model and its scaler from the files `save_artifacts` wrote."""
    with open(models_dir / f"{name}_metrics.json") as f:
        model = ChurnLSTM(**json.load(f)["model_params"])
    model.load_state_dict(torch.load(models_dir / f"{name}.pt", weights_only=True))
    model.eval()
    return model, joblib.load(models_dir / f"{name}_scaler.joblib")
