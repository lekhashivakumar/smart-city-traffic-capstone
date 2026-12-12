"""Rolling one-hour demand forecasts and exact grouped SHAP for the LSTM."""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error, r2_score

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "demand_lstm.pt"
GROUPS = [f"lag_{i}" for i in range(6, 0, -1)] + ["calendar"]


def windows():
    frame = pd.read_csv(HERE.parent / "data/processed/traffic_features.csv",
                        usecols=["date_time", "traffic_volume"], parse_dates=["date_time"])
    s = frame.set_index("date_time").traffic_volume.sort_index()
    if not s.index.is_unique or s.isna().any():
        raise ValueError("Expected unique hours with known traffic")
    rows = pd.concat([s.shift(freq=pd.Timedelta(hours=h)).reindex(s.index)
                      for h in range(6, -1, -1)], axis=1)
    rows.columns = GROUPS[:-1] + ["actual"]
    complete = rows.dropna()
    logger.warning("Excluded %d targets without six consecutive prior hours", len(s)-len(complete))
    dt = complete.index
    x = complete.iloc[:, :6].to_numpy(dtype=np.float32)
    y = complete.actual.to_numpy(dtype=np.float32)
    angle = dt.hour * 2 * np.pi / 24
    cal = np.column_stack([np.sin(angle), np.cos(angle), dt.dayofweek >= 5])
    raw = np.column_stack([x, cal]).astype("float32")
    split = np.select([dt.year < 2017, dt.year == 2017], ["train", "validation"], "test")
    logger.info("Eligible hours %s", pd.Series(split).value_counts().to_dict())
    return dt, raw, y, split


class Demand(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = nn.LSTM(4, 24, batch_first=True)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        # Known target calendar is repeated alongside the six historical counts.
        seq = torch.cat([x[:, :6, None], x[:, None, 6:].expand(-1, 6, -1)], dim=2)
        return self.head(self.memory(seq)[0][:, -1]).flatten()


def scale(raw, mean, std):
    x = torch.tensor(raw, dtype=torch.float32)
    x[:, :6] = (x[:, :6] - mean) / std
    return x


@torch.no_grad()
def predict(model, raw, mean, std):
    x = scale(raw, mean, std)
    return torch.cat([model(batch) for batch in x.split(1024)]).numpy() * std + mean


def fit(raw, y, split):
    torch.manual_seed(42)
    train, val = split == "train", split == "validation"
    mean, std = float(y[train].mean()), float(y[train].std())
    x = scale(raw[train], mean, std)
    target = torch.tensor((y[train] - mean) / std)
    model = Demand()
    opt = torch.optim.Adam(model.parameters(), lr=.006)
    history = []
    best = np.inf
    for epoch in range(1, 16):
        model.train()
        for ids in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x[ids]), target[ids])
            loss.backward()
            opt.step()
        model.eval()
        mae = mean_absolute_error(y[val], predict(model, raw[val], mean, std))
        history.append(dict(epoch=epoch, validation_mae=mae))
        if mae < best:
            best = mae
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            chosen = epoch
    MODEL.parent.mkdir(exist_ok=True)
    torch.save(dict(state=state, mean=mean, std=std, epoch=chosen, version="1.0",
                    inputs=GROUPS[:-1]+["hour_sin","hour_cos","is_weekend"]), MODEL)
    logger.info("Selected epoch %d by 2017 MAE", chosen)
    pd.DataFrame(history).to_csv(HERE / "lstm_history.csv", index=False)


def restore():
    checkpoint = torch.load(MODEL, weights_only=True, map_location="cpu")
    model = Demand()
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["mean"], checkpoint["std"]


def explain(bundle, background, sample, dates):
    import shap
    # Explain a binary inclusion game. Missing groups come from the same reference hour.
    group_id = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6])
    model, mean, std = bundle

    def game(masks):
        keep = masks[:, group_id].astype(bool)[:, None, None, :]
        mixed = np.where(keep, sample[None, :, None, :], background[None, None, :, :])
        out = predict(model, mixed.reshape(-1, 9), mean, std)
        return out.reshape(len(masks), len(sample), len(background)).mean(axis=2, dtype=float)

    explainer = shap.Explainer(game, np.zeros((1, 7)), algorithm="exact")
    values = explainer(np.ones((1, 7)), max_evals=128, batch_size=128)
    parts = pd.DataFrame(values.values[0].T, columns=GROUPS, index=dates)
    parts["baseline"] = values.base_values[0]
    parts["forecast"] = predict(model, sample, mean, std)
    np.testing.assert_allclose(parts[GROUPS].sum(axis=1)+parts.baseline, parts.forecast,
                               rtol=0, atol=.02)
    parts.to_csv(HERE / "lstm_shap.csv", index_label="date_time")
    logger.info("Verified SHAP additivity for %d forecasts", len(sample))
    return parts


def run():
    torch.set_num_threads(2)
    dt, raw, y, split = windows()
    fit(raw, y, split)
    bundle = restore()
    test = split == "test"
    forecasts = pd.DataFrame({"actual": y[test], "persistence": raw[test, 5],
                              "lstm": predict(bundle[0], raw[test], *bundle[1:])}, index=dt[test])
    forecasts.to_csv(HERE / "lstm_predictions.csv", index_label="date_time")
    scores = pd.DataFrame([dict(model=name, MAE=mean_absolute_error(forecasts.actual, forecasts[name]),
                                R2=r2_score(forecasts.actual, forecasts[name]))
                           for name in ["persistence", "lstm"]])
    scores.to_csv(HERE / "lstm_metrics.csv", index=False)
    rng = np.random.default_rng(42)
    bg = rng.choice(np.flatnonzero(split == "train"), 32, replace=False)
    ids = np.sort(rng.choice(np.flatnonzero(test), 64, replace=False))
    parts = explain(bundle, raw[bg], raw[ids], dt[ids])
    return scores, forecasts, parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
