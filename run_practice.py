#!/usr/bin/env python3
"""
День 5 · Практика: временные ряды · RNN vs LSTM · аномалии
Автор: Расим <texno1st@gmail.com>
Воспроизводимый эксперимент по пошаговому руководству.
"""

import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# 0. Настройки и воспроизводимость
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"Output dir: {OUT}")

# ---------------------------------------------------------------------------
# 1. Источник данных (синтетический ряд по инструкции)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
n = 24 * 120  # 120 суток почасовых данных
t = np.arange(n)
daily = 12 * np.sin(2 * np.pi * t / 24)
weekly = 5 * np.sin(2 * np.pi * t / (24 * 7))
trend = 0.01 * t
noise = rng.normal(0, 2, n)
values_raw = 50 + daily + weekly + trend + noise
# Инъекция редких аномалий (чтобы был положительный класс)
anom_idx = rng.choice(n, size=25, replace=False)
values_raw[anom_idx] += rng.choice([-1, 1], size=25) * rng.uniform(25, 40, size=25)
frame = pd.DataFrame({
    "timestamp": pd.date_range("2025-01-01", periods=n, freq="h"),
    "value": values_raw,
})
frame.to_csv(OUT / "series.csv", index=False)
print(f"Синтетический ряд сохранён: {OUT / 'series.csv'} ({len(frame)} строк, anomalies injected: 25)")

# ---------------------------------------------------------------------------
# 2. Осмотр и очистка
# ---------------------------------------------------------------------------
df = pd.read_csv(OUT / "series.csv", parse_dates=["timestamp"])
df = df[["timestamp", "value"]].dropna(subset=["timestamp"])
df["value"] = pd.to_numeric(df["value"], errors="coerce")
df = df.dropna(subset=["value"]).sort_values("timestamp")
df = df.groupby("timestamp", as_index=False)["value"].mean()
df = df.set_index("timestamp").sort_index()

print("period:", df.index.min(), "—", df.index.max())
print("duplicates:", int(df.index.duplicated().sum()))
print("missing values (raw):", int(df["value"].isna().sum()))

hourly = df["value"].resample("h").mean()
missing_share = float(hourly.isna().mean())
print("missing hours:", int(hourly.isna().sum()), "share:", round(missing_share, 3))

hourly = hourly.interpolate(method="time", limit=3, limit_area="inside")
hourly = hourly.dropna()
values = hourly.to_numpy(dtype="float32").reshape(-1, 1)

assert len(values) >= 500, "Для окон и трёх split нужно больше точек"
assert np.isfinite(values).all(), "Остались NaN или бесконечности"
print("usable rows:", len(values))

# Визуализация исходного ряда
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(hourly.index, hourly.values, linewidth=0.8)
ax.set_title("Синтетический временной ряд (value)")
ax.set_xlabel("timestamp")
ax.set_ylabel("value")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "series_overview.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Временной split → окна
# ---------------------------------------------------------------------------
n = len(values)
train_end = int(0.70 * n)
val_end = int(0.85 * n)
WINDOW = 48  # последние 48 часов → прогноз следующего часа

mean = values[:train_end].mean(axis=0)
std = values[:train_end].std(axis=0)
std[std == 0] = 1.0
scaled = (values - mean) / std

def make_windows(arr, start, end, lookback):
    target_ids = range(max(start, lookback), end)
    X = np.stack([arr[t - lookback:t] for t in target_ids])
    y = np.stack([arr[t] for t in target_ids])
    return X.astype("float32"), y.astype("float32")

X_train, y_train = make_windows(scaled, 0, train_end, WINDOW)
X_val, y_val = make_windows(scaled, train_end, val_end, WINDOW)
X_test, y_test = make_windows(scaled, val_end, n, WINDOW)

print("shapes:")
print("  X_train, y_train:", X_train.shape, y_train.shape)
print("  X_val,   y_val:  ", X_val.shape, y_val.shape)
print("  X_test,  y_test: ", X_test.shape, y_test.shape)

# ---------------------------------------------------------------------------
# 4. Dataset / DataLoader
# ---------------------------------------------------------------------------
def make_loader(X, y, batch_size=64, shuffle=False):
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=False)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)

xb, yb = next(iter(train_loader))
assert xb.ndim == 3 and xb.shape[1:] == (WINDOW, 1)
assert yb.ndim == 2 and yb.shape[1] == 1
print("batch X:", tuple(xb.shape), "batch y:", tuple(yb.shape))
print("last input -> target:", round(xb[0, -1, 0].item(), 4), "->", round(yb[0, 0].item(), 4))

# ---------------------------------------------------------------------------
# 5. Модели RNN / LSTM
# ---------------------------------------------------------------------------
class SequenceRegressor(nn.Module):
    def __init__(self, cell="rnn", hidden=32, num_layers=1, dropout=0.0):
        super().__init__()
        common = dict(
            input_size=1,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
        )
        if cell == "rnn":
            self.rnn = nn.RNN(**common, nonlinearity="tanh")
        elif cell == "lstm":
            self.rnn = nn.LSTM(**common, dropout=dropout if num_layers > 1 else 0.0)
        else:
            raise ValueError(f"Unknown cell: {cell}")
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _state = self.rnn(x)
        return self.head(out[:, -1, :])

# ---------------------------------------------------------------------------
# 6–7. Обучение + early stopping
# ---------------------------------------------------------------------------
def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    seen = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            pred = model(xb)
            loss = loss_fn(pred, yb)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * len(xb)
        seen += len(xb)
    return total_loss / seen


def fit_with_early_stopping(
    model,
    max_epochs=100,
    patience=8,
    min_delta=1e-4,
    lr=1e-3,
    train_loader=train_loader,
    val_loader=val_loader,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = {"train": [], "val": []}

    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        tr = run_epoch(model, train_loader, loss_fn, optimizer)
        va = run_epoch(model, val_loader, loss_fn)
        history["train"].append(tr)
        history["val"].append(va)
        if va < best_loss - min_delta:
            best_loss = va
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    elapsed = time.perf_counter() - t0

    if best_state is None:
        raise RuntimeError("No validation checkpoint was saved")
    model.load_state_dict(best_state)
    return model, history, best_epoch, best_loss, elapsed


# Базовое сравнение RNN vs LSTM (одинаковые условия)
print("\n=== Базовое сравнение RNN vs LSTM ===")
rnn_model = SequenceRegressor("rnn", hidden=32, num_layers=1).to(DEVICE)
lstm_model = SequenceRegressor("lstm", hidden=32, num_layers=1).to(DEVICE)

rnn_model, rnn_hist, rnn_epoch, rnn_val, rnn_time = fit_with_early_stopping(rnn_model)
lstm_model, lstm_hist, lstm_epoch, lstm_val, lstm_time = fit_with_early_stopping(lstm_model)

print(f"RNN  best_epoch={rnn_epoch}, val_MSE={rnn_val:.5f}, time={rnn_time:.1f}s")
print(f"LSTM best_epoch={lstm_epoch}, val_MSE={lstm_val:.5f}, time={lstm_time:.1f}s")

best_model = lstm_model if lstm_val <= rnn_val else rnn_model
best_name = "LSTM" if lstm_val <= rnn_val else "RNN"
print("selected by validation:", best_name)

# Кривые обучения
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(rnn_hist["train"], label="RNN train")
ax.plot(rnn_hist["val"], label="RNN validation")
ax.plot(lstm_hist["train"], label="LSTM train")
ax.plot(lstm_hist["val"], label="LSTM validation")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (scaled target)")
ax.legend()
ax.grid(alpha=0.25)
ax.set_title("Learning curves · RNN vs LSTM")
fig.tight_layout()
fig.savefig(OUT / "learning_curves.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------------------
# 8. Контролируемые эксперименты (один фактор за раз)
# ---------------------------------------------------------------------------
print("\n=== Эксперименты ===")
experiments = []

def run_experiment(name, cell, hidden=32, num_layers=1, dropout=0.0, lr=1e-3, window=WINDOW):
    # Пересобираем окна, если window изменился
    Xtr, ytr = make_windows(scaled, 0, train_end, window)
    Xva, yva = make_windows(scaled, train_end, val_end, window)
    tr_loader = make_loader(Xtr, ytr, shuffle=False)
    va_loader = make_loader(Xva, yva)

    model = SequenceRegressor(cell, hidden=hidden, num_layers=num_layers, dropout=dropout).to(DEVICE)
    model, hist, best_ep, best_va, elapsed = fit_with_early_stopping(
        model, lr=lr, train_loader=tr_loader, val_loader=va_loader
    )

    # MAE на validation в исходных единицах
    @torch.no_grad()
    def val_mae(m, loader):
        m.eval()
        preds, acts = [], []
        for xb, yb in loader:
            preds.append(m(xb.to(DEVICE)).cpu().numpy())
            acts.append(yb.numpy())
        pred = np.concatenate(preds) * std[0] + mean[0]
        act = np.concatenate(acts) * std[0] + mean[0]
        return float(np.mean(np.abs(act - pred)))

    mae = val_mae(model, va_loader)
    n_params = sum(p.numel() for p in model.parameters())
    rec = {
        "run": name,
        "cell": cell,
        "window": window,
        "hidden": hidden,
        "layers": num_layers,
        "dropout": dropout,
        "lr": lr,
        "best_epoch": best_ep,
        "val_MSE_scaled": round(best_va, 6),
        "val_MAE_orig": round(mae, 4),
        "time_s": round(elapsed, 1),
        "n_params": n_params,
    }
    experiments.append(rec)
    print(f"  {name}: epoch={best_ep}, val_MAE={mae:.3f}, time={elapsed:.1f}s, params={n_params}")
    return model, rec


# Базовые
run_experiment("RNN-0", "rnn", hidden=32, num_layers=1, dropout=0.0, lr=1e-3)
run_experiment("LSTM-0", "lstm", hidden=32, num_layers=1, dropout=0.0, lr=1e-3)

# Длина окна
run_experiment("LSTM-w24", "lstm", hidden=32, window=24)
run_experiment("LSTM-w168", "lstm", hidden=32, window=168)

# Hidden
run_experiment("LSTM-h16", "lstm", hidden=16)
run_experiment("LSTM-h64", "lstm", hidden=64)

# Глубина + dropout
run_experiment("LSTM-l2", "lstm", hidden=32, num_layers=2, dropout=0.1)
run_experiment("LSTM-l2d03", "lstm", hidden=32, num_layers=2, dropout=0.3)

# Learning rate
run_experiment("LSTM-lr3e4", "lstm", hidden=32, lr=3e-4)

exp_df = pd.DataFrame(experiments)
exp_df.to_csv(OUT / "experiments.csv", index=False)
print("\nТаблица экспериментов:")
print(exp_df.to_string(index=False))

# Лучшая конфигурация по val MAE
best_exp = min(experiments, key=lambda r: r["val_MAE_orig"])
print(f"\nЛучшая по val MAE: {best_exp['run']} (MAE={best_exp['val_MAE_orig']})")

# Переобучаем лучшую конфигурацию для test-оценки
best_cell = best_exp["cell"]
best_window = best_exp["window"]
best_hidden = best_exp["hidden"]
best_layers = best_exp["layers"]
best_dropout = best_exp["dropout"]
best_lr = best_exp["lr"]

X_train_b, y_train_b = make_windows(scaled, 0, train_end, best_window)
X_val_b, y_val_b = make_windows(scaled, train_end, val_end, best_window)
X_test_b, y_test_b = make_windows(scaled, val_end, n, best_window)
train_loader_b = make_loader(X_train_b, y_train_b, shuffle=False)
val_loader_b = make_loader(X_val_b, y_val_b)
test_loader_b = make_loader(X_test_b, y_test_b)

final_model = SequenceRegressor(
    best_cell, hidden=best_hidden, num_layers=best_layers, dropout=best_dropout
).to(DEVICE)
final_model, final_hist, final_epoch, final_val, final_time = fit_with_early_stopping(
    final_model, lr=best_lr, train_loader=train_loader_b, val_loader=val_loader_b
)
torch.save(final_model.state_dict(), OUT / "best_model.pt")
print(f"Финальная модель сохранена: best_model.pt (epoch={final_epoch})")

# ---------------------------------------------------------------------------
# 9. Метрики в исходных единицах + baseline
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, actual = [], []
    for xb, yb in loader:
        preds.append(model(xb.to(DEVICE)).cpu().numpy())
        actual.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(actual)


pred_scaled, actual_scaled = predict(final_model, test_loader_b)
pred = pred_scaled * std[0] + mean[0]
actual = actual_scaled * std[0] + mean[0]
mae = float(np.mean(np.abs(actual - pred)))
rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
print(f"\nTest MAE={mae:.3f}; RMSE={rmse:.3f}")

# last-value baseline
last_scaled = X_test_b[:, -1, 0:1]
last_value = last_scaled * std[0] + mean[0]
baseline_mae = float(np.mean(np.abs(actual - last_value)))
baseline_rmse = float(np.sqrt(np.mean((actual - last_value) ** 2)))
print(f"last-value MAE={baseline_mae:.3f}; RMSE={baseline_rmse:.3f}")

# График прогноза
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(actual[:300], label="actual", linewidth=1.5)
ax.plot(pred[:300], label="forecast", linewidth=1.2)
ax.set_xlabel("test time step")
ax.set_ylabel("value (original units)")
ax.legend()
ax.grid(alpha=0.25)
ax.set_title(f"Test forecast · {best_exp['run']}")
fig.tight_layout()
fig.savefig(OUT / "test_forecast.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------------------
# 10–11. Классификация аномалий
# ---------------------------------------------------------------------------
print("\n=== Классификация аномалий ===")
train_values = values[:train_end, 0]
median = np.median(train_values)
mad = np.median(np.abs(train_values - median))
scale_mad = 1.4826 * mad
if scale_mad == 0:
    q25, q75 = np.quantile(train_values, [0.25, 0.75])
    scale_mad = (q75 - q25) / 1.349
if scale_mad == 0:
    raise ValueError("Train-сигнал постоянный")

threshold_anom = 3.5
labels = (np.abs(values[:, 0] - median) / scale_mad > threshold_anom).astype("float32")
print("train positive rate:", round(float(labels[:train_end].mean()), 4))
print("overall positive rate:", round(float(labels.mean()), 4))


def make_class_windows(arr, target_labels, start, end, lookback):
    ids = range(max(start, lookback), end)
    X = np.stack([arr[t - lookback:t] for t in ids])
    y = np.array([target_labels[t] for t in ids], dtype="float32")
    return X.astype("float32"), y


Xc_train, yc_train = make_class_windows(scaled, labels, 0, train_end, WINDOW)
Xc_val, yc_val = make_class_windows(scaled, labels, train_end, val_end, WINDOW)
Xc_test, yc_test = make_class_windows(scaled, labels, val_end, n, WINDOW)

train_class_loader = make_loader(Xc_train, yc_train.reshape(-1, 1), shuffle=False)
val_class_loader = make_loader(Xc_val, yc_val.reshape(-1, 1))
test_class_loader = make_loader(Xc_test, yc_test.reshape(-1, 1))


class AnomalyClassifier(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.rnn = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


positive = float(yc_train.sum())
negative = float(len(yc_train) - positive)
if positive == 0:
    raise ValueError("В train нет положительного класса")
pos_weight = torch.tensor([negative / positive], device=DEVICE)
classifier = AnomalyClassifier().to(DEVICE)
loss_fn_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def run_class_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, seen = 0.0, 0
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE).squeeze(-1)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += loss.item() * len(xb)
        seen += len(xb)
    return total / seen


optimizer_cls = torch.optim.Adam(classifier.parameters(), lr=1e-3)
best_val_cls, best_state_cls, stale = float("inf"), None, 0
for epoch in range(50):
    run_class_epoch(classifier, train_class_loader, loss_fn_cls, optimizer_cls)
    val_loss = run_class_epoch(classifier, val_class_loader, loss_fn_cls)
    if val_loss < best_val_cls - 1e-4:
        best_val_cls = val_loss
        best_state_cls = copy.deepcopy(classifier.state_dict())
        stale = 0
    else:
        stale += 1
        if stale >= 6:
            break
if best_state_cls is None:
    raise RuntimeError("No classifier checkpoint")
classifier.load_state_dict(best_state_cls)
torch.save(classifier.state_dict(), OUT / "anomaly_classifier.pt")


@torch.no_grad()
def collect_probabilities(model, loader):
    model.eval()
    probs, targets = [], []
    for xb, yb in loader:
        logits = model(xb.to(DEVICE))
        probs.extend(torch.sigmoid(logits).cpu().numpy())
        targets.extend(yb.squeeze(-1).numpy())
    return np.asarray(probs), np.asarray(targets).astype(int)


val_prob, val_truth = collect_probabilities(classifier, val_class_loader)


def f1_at_threshold(probabilities, targets, threshold):
    guess = (probabilities >= threshold).astype(int)
    tp = ((guess == 1) & (targets == 1)).sum()
    fp = ((guess == 1) & (targets == 0)).sum()
    fn = ((guess == 0) & (targets == 1)).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


threshold = max(
    np.arange(0.1, 0.91, 0.05),
    key=lambda value: f1_at_threshold(val_prob, val_truth, value),
)
prob, truth = collect_probabilities(classifier, test_class_loader)
pred_cls = (prob >= threshold).astype(int)
tp = int(((pred_cls == 1) & (truth == 1)).sum())
fp = int(((pred_cls == 1) & (truth == 0)).sum())
tn = int(((pred_cls == 0) & (truth == 0)).sum())
fn = int(((pred_cls == 0) & (truth == 1)).sum())
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-12)

cls_metrics = {
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn,
    "threshold": float(threshold),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "F1": round(f1, 4),
}
print("Classification metrics:", cls_metrics)

# ---------------------------------------------------------------------------
# 12. Итоговый отчёт
# ---------------------------------------------------------------------------
report = {
    "author": "Расим",
    "email": "texno1st@gmail.com",
    "seed": SEED,
    "source": "synthetic (daily+weekly+trend+noise), 2025-01-01.., hourly",
    "n_points": int(len(values)),
    "period": f"{hourly.index.min()} — {hourly.index.max()}",
    "frequency": "1H",
    "units": "arbitrary (synthetic)",
    "missing_handling": "resample mean + time-interpolate limit=3, then dropna",
    "split": {
        "train": f"[0, {train_end}) = 70%",
        "validation": f"[{train_end}, {val_end}) = 15%",
        "test": f"[{val_end}, {n}) = 15%",
    },
    "window": best_window,
    "horizon": 1,
    "scaler": "StandardScaler fit on train only (mean/std)",
    "best_model": {
        "run": best_exp["run"],
        "cell": best_cell,
        "hidden": best_hidden,
        "layers": best_layers,
        "dropout": best_dropout,
        "lr": best_lr,
        "best_epoch": final_epoch,
        "val_MAE": best_exp["val_MAE_orig"],
    },
    "test_metrics": {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "baseline_last_value_MAE": round(baseline_mae, 4),
        "baseline_last_value_RMSE": round(baseline_rmse, 4),
    },
    "anomaly": {
        "rule": f"|value - train_median| / (1.4826*MAD) > {threshold_anom}",
        "train_positive_rate": round(float(labels[:train_end].mean()), 4),
        "metrics": cls_metrics,
    },
    "files": [
        "series.csv",
        "series_overview.png",
        "learning_curves.png",
        "test_forecast.png",
        "experiments.csv",
        "best_model.pt",
        "anomaly_classifier.pt",
        "report.json",
        "REPORT.md",
    ],
}

with open(OUT / "report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# Markdown-отчёт
md = f"""# День 5 · Практика · Временные ряды · RNN vs LSTM · Аномалии

**Автор:** Расим  
**Email:** texno1st@gmail.com  
**Seed:** {SEED}  
**Device:** {DEVICE}

---

## 1. Данные

| Поле | Значение |
|------|----------|
| Источник | Синтетический ряд (daily + weekly + trend + noise) |
| Период | {hourly.index.min()} — {hourly.index.max()} |
| Частота | 1 час |
| Точек после очистки | {len(values)} |
| Пропуски | resample mean + time-interpolate (limit=3), затем dropna |
| Единицы | произвольные (синтетика) |

## 2. Split и окна

| Split | Индексы | Доля |
|-------|---------|------|
| Train | [0, {train_end}) | 70% |
| Validation | [{train_end}, {val_end}) | 15% |
| Test | [{val_end}, {n}) | 15% |

- Окно (lookback): **{best_window}** шагов  
- Горизонт: **1**  
- Scaler: mean/std **только на train** (без утечки)

## 3. Сравнение RNN vs LSTM (базовые)

| Модель | Best epoch | Val MSE (scaled) | Время, с |
|--------|------------|------------------|----------|
| RNN    | {rnn_epoch} | {rnn_val:.5f} | {rnn_time:.1f} |
| LSTM   | {lstm_epoch} | {lstm_val:.5f} | {lstm_time:.1f} |

Выбрана по validation: **{best_name}**

Кривые обучения: `learning_curves.png`

## 4. Контролируемые эксперименты

Один фактор за раз. Полная таблица: `experiments.csv`

Лучшая конфигурация по **val MAE**:
- Run: **{best_exp['run']}**
- Cell: {best_cell}, window={best_window}, hidden={best_hidden}, layers={best_layers}, dropout={best_dropout}, lr={best_lr}
- Best epoch: {final_epoch}
- Val MAE (исходные единицы): {best_exp['val_MAE_orig']}

## 5. Test-метрики (исходные единицы)

| Метрика | Модель | last-value baseline |
|---------|--------|---------------------|
| MAE     | {mae:.4f} | {baseline_mae:.4f} |
| RMSE    | {rmse:.4f} | {baseline_rmse:.4f} |

График прогноза (первые 300 test-точек): `test_forecast.png`

## 6. Классификация аномалий

**Правило метки (только train):**  
`|value − median_train| / (1.4826 · MAD) > 3.5`

- Доля положительного класса в train: {report['anomaly']['train_positive_rate']}
- Порог вероятности выбран по **validation** (max F1): {threshold:.2f}

| TP | FP | TN | FN | Precision | Recall | F1 |
|----|----|----|----|-----------|--------|----|
| {tp} | {fp} | {tn} | {fn} | {precision:.4f} | {recall:.4f} | {f1:.4f} |

## 7. Воспроизводимость и ограничения

- Seed = {SEED}, shuffle=False, один и тот же временной split.
- Test открывался один раз в конце; гиперпараметры и epoch выбирались только по validation.
- Синтетический ряд удобен для проверки pipeline, но выводы на реальных данных (энергопотребление / погода) могут отличаться.
- Глобальный MAD-порог на сезонном ряде может помечать нормальные пики; в production лучше residual после сезонного baseline.

**Главный вывод:** на данном ряду, горизонте H=1 и временном split модель {best_exp['run']} дала test MAE = {mae:.3f} (baseline last-value = {baseline_mae:.3f}). Ограничение — синтетика и простой критерий аномалии.

---
Файлы: series.csv, *.png, experiments.csv, best_model.pt, anomaly_classifier.pt, report.json
"""

with open(OUT / "REPORT.md", "w", encoding="utf-8") as f:
    f.write(md)

print("\n=== Готово ===")
print(f"Все артефакты в: {OUT}")
print("REPORT.md и report.json созданы.")
