# Multi-Class Prediction of Cirrhosis Outcomes (Playground S3E26)

[Русский](#русский) · [English](#english)

Competition: [playground-series-s3e26](https://www.kaggle.com/competitions/playground-series-s3e26)

| | Score |
|---|---|
| Public | **0.41586** |
| Private | **0.40998** |
| OOF (CV) | 0.4373 |

---

## Русский

Мультиклассовая классификация исходов цирроза: **C / CL / D**.  
Метрика: **multi-class log loss** (меньше — лучше).

### Подход

1. Данные соревнования + **original** Mayo cirrhosis (`cirrhosis.csv`)  
2. Feature engineering (мед. отношения, log-трансформы)  
3. Stratified 5-fold CV  
4. Ансамбль **LightGBM + XGBoost + CatBoost**  
5. Soft-blend весов по OOF (итог: XGB 0.7 + CatBoost 0.3)

### Структура

```
train_ensemble.py                 # обучение + submission.csv
cirrhosis_s3e26_ensemble.ipynb    # обёртка для Kaggle
requirements.txt
data/                             # не в git — скачать отдельно
  train.csv
  test.csv
  sample_submission.csv
  cirrhosis.csv                   # original (опционально, улучшает скор)
```

### Данные

1. Kaggle → [playground-series-s3e26](https://www.kaggle.com/competitions/playground-series-s3e26/data) → `train.csv`, `test.csv`, `sample_submission.csv` в `data/`  
2. Original: [cirrhosis-patient-survival-prediction](https://www.kaggle.com/datasets/joebeachcapital/cirrhosis-patient-survival-prediction) → `data/cirrhosis.csv`

### Запуск

```bash
pip install -r requirements.txt
python train_ensemble.py
```

Результат: `submission.csv` (`id`, `Status_C`, `Status_CL`, `Status_D`).

### Стек

Python, pandas, numpy, scikit-learn, LightGBM, XGBoost, CatBoost.

---

## English

Multi-class cirrhosis outcome prediction: **C / CL / D**.  
Metric: **multi-class log loss** (lower is better).

### Approach

1. Competition data + **original** Mayo cirrhosis (`cirrhosis.csv`)  
2. Feature engineering (clinical ratios, log transforms)  
3. Stratified 5-fold CV  
4. Ensemble **LightGBM + XGBoost + CatBoost**  
5. Soft-blend on OOF (final: XGB 0.7 + CatBoost 0.3)

### Layout

```
train_ensemble.py                 # training + submission.csv
cirrhosis_s3e26_ensemble.ipynb    # Kaggle wrapper
requirements.txt
data/                             # not in git — download separately
  train.csv
  test.csv
  sample_submission.csv
  cirrhosis.csv                   # original (optional, improves score)
```

### Data

1. Competition files from [playground-series-s3e26](https://www.kaggle.com/competitions/playground-series-s3e26/data) into `data/`  
2. Original from [cirrhosis-patient-survival-prediction](https://www.kaggle.com/datasets/joebeachcapital/cirrhosis-patient-survival-prediction) as `data/cirrhosis.csv`

### Run

```bash
pip install -r requirements.txt
python train_ensemble.py
```

Writes `submission.csv` (`id`, `Status_C`, `Status_CL`, `Status_D`).

### Stack

Python, pandas, numpy, scikit-learn, LightGBM, XGBoost, CatBoost.
