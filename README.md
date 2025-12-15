# Fraud Detection with CatBoost

## Описание
Модель для обнаружения фрода в логин-активности пользователей. Использует CatBoost для классификации (target: 0 — норм, 1 — фрод). 

Ключевые фичи:
- **Feature Engineering**: Создание 20+ фич (соотношения логинов 7d/30d, burstiness, OS/device changes, risk_score, night logins и т.д.) для захвата аномалий.
- **Обработка imbalance**: Class weights [1, 25], threshold=0.3 для предсказаний.
- **Метрики**: ROC-AUC ~0.99, PR-AUC ~0.78, Recall ~0.80 на minority class (из CV и теста).
- **Cross-Validation**: 5-fold StratifiedKFold для стабильности.
- **Результаты**: Confusion Matrix показывает низкий FP/FN на фроде; модель сохранена в `model.pkl`.

Данные: Синтетический/анонимизированный датасет `final_dataset.csv` с фичами вроде logins_last_7_days, monthly_os_changes и т.д.

## Установка
1. Клонируй репу: `git clone https://github.com/ArkisOnet/fraud-detection-catboost.git`

## Запуск
- Модель: `model.pkl'
- Датасет: `final_dataset.csv`
- Скрипт: `catboost_script.py`
- Ноутбук для экспериментов: `fraud_detection_catboost.ipynb` (открой в Jupyter/Colab).

## Метрики (из последнего запуска)
- Test ROC-AUC: 0.9958
- PR-AUC: 0.7765
- Precision (class 1): 0.67
- Recall (class 1): 0.80
- Confusion Matrix: [[2500, 12], [6, 24]]

## Лицензия
MIT