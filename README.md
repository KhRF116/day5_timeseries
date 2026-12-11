# День 5 · Практика: временные ряды · RNN vs LSTM · аномалии

**Автор:** Расим  
**Email:** texno1st@gmail.com  
**Seed:** 42  

Пошаговый практикум по инструкции «Учимся помнить»: подготовка ряда, сравнение RNN и LSTM, подбор гиперпараметров, прогноз и классификация аномальных окон.

---

## Быстрый старт

```bash
# 1. Зависимости
pip install -r requirements.txt

# 2. Запуск всего pipeline
python run_practice.py
```

Скрипт сам:
- генерирует синтетический почасовой ряд (+ 25 инжектированных аномалий);
- чистит данные, делает временной split 70/15/15;
- обучает RNN и LSTM с early stopping;
- проводит контролируемые эксперименты;
- считает MAE/RMSE в исходных единицах и сравнивает с last-value baseline;
- обучает sequence-classifier аномалий;
- сохраняет графики, веса, таблицу экспериментов и отчёт.

---

## Структура проекта

| Файл | Описание |
|------|----------|
| `run_practice.py` | Весь pipeline одной командой |
| `series.csv` | Исходный (синтетический) временной ряд |
| `experiments.csv` | Таблица экспериментов (один фактор за раз) |
| `learning_curves.png` | Кривые train/val MSE для RNN и LSTM |
| `test_forecast.png` | Actual vs forecast на test (первые 300 точек) |
| `series_overview.png` | Обзор исходного ряда |
| `best_model.pt` | Веса лучшей модели (по val MAE) |
| `anomaly_classifier.pt` | Веса классификатора аномалий |
| `REPORT.md` | Итоговый отчёт с метриками |
| `report.json` | То же в машиночитаемом виде |
| `requirements.txt` | Зависимости |

---

## Протокол эксперимента (кратко)

1. **Данные** — синтетика: daily + weekly + trend + noise, частота 1 час, период 2025-01-01 … 2025-04-30.  
2. **Split** — строго по времени: train 70 %, validation 15 %, test 15 %. Scaler (mean/std) обучается **только на train**.  
3. **Окно** — lookback = 48 (или 24 / 168 в экспериментах), горизонт = 1.  
4. **Модели** — `SequenceRegressor` с ячейкой RNN или LSTM, head = Linear(hidden → 1).  
5. **Обучение** — Adam, MSE, gradient clipping = 1.0, early stopping по validation (patience = 8).  
6. **Выбор модели** — по validation MAE; test открывается один раз в конце.  
7. **Baseline** — last-value (прогноз = последнее значение в окне).  
8. **Аномалии** — метка 1, если `|value − median_train| / (1.4826·MAD) > 3.5`. Порог вероятности выбирается по validation (max F1).

---

## Главные результаты (seed=42)

| Метрика | Значение |
|---------|----------|
| Лучшая модель | LSTM, 2 слоя, hidden=32, dropout=0.1 (`LSTM-l2`) |
| Test MAE | ≈ 3.38 |
| Test RMSE | ≈ 5.13 |
| Baseline (last-value) MAE / RMSE | ≈ 3.51 / 5.80 |
| Доля аномалий в train | ≈ 0.15 % |

Подробности — в `REPORT.md` и `experiments.csv`.

---

## Воспроизводимость

- Фиксированный seed (`42`) для NumPy и PyTorch.  
- `shuffle=False` в DataLoader.  
- Один и тот же временной split для всех моделей.  
- Test не участвует в выборе эпохи и гиперпараметров.

```bash
python run_practice.py   # повторный запуск даст те же метрики
```

---

## Ограничения

- Ряд синтетический — удобен для проверки pipeline, но выводы на реальных данных (энергопотребление, погода) могут отличаться.  
- Глобальный MAD-порог на сезонном сигнале может помечать нормальные пики; в production лучше residual после сезонного baseline.  
- Класс аномалий очень редкий → accuracy легко «обмануть»; ориентируйтесь на precision / recall / F1 и confusion matrix.

---

## Требования

- Python ≥ 3.9  
- `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn` (см. `requirements.txt`)  
- CUDA опциональна (скрипт сам выбирает `cpu` / `cuda`)
