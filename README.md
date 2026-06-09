# 🚁 UAV Visual Odometry & Cross-View Localization

## 📌 О проекте
Комплексная система автономной навигации для БПЛА в условиях отсутствия GPS-сигнала (GPS-denied environments). Проект реализует полный end-to-end пайплайн: от генерации парного датасета до инференса на edge-устройствах (Raspberry Pi 4). 

В основе лежит сиамская нейронная сеть на базе MobileNetV2, которая в реальном времени сопоставляет кадры с камеры дрона со спутниковыми снимками для точного позиционирования. Для стабилизации трекинга и компенсации дрейфа между предсказаниями нейросети реализован гибридный алгоритм на основе оптического потока (SLAM/Optical Flow).

## 🚀 Ключевые фичи
- **End-to-End Pipeline**: Сборка датасета с компенсацией параллакса, обучение модели, экспорт графа и хардверный деплой.
- **Edge AI**: Оптимизированный инференс на одноплатных компьютерах через ONNX Runtime.
- **Hybrid Tracking**: Умная комбинация нейросетевого матчинга (Cross-View Matching) и классического Computer Vision (LK Optical Flow).
- **Ground Control Station**: GUI-приложение для подготовки офлайн-карт и векторизации маршрута.
- **Hardware Integration**: Прямая трансляция фейковых GPS-координат в полетный контроллер по протоколу MAVLink.

## 🛠 Стек технологий
- **Deep Learning**: PyTorch, Torchvision, ONNX
- **Computer Vision**: OpenCV (Optical Flow, Feature Extraction)
- **Geospatial & Mapping**: GeoPandas, Rasterio, KML
- **UAV Comm**: MAVLink (pymavlink)
- **UI & Tools**: Tkinter, NumPy, Matplotlib (Grad-CAM)

## 📂 Архитектура репозитория

### 1. Data Preparation & Mapping
* `prepare_all_missions_v4.py` — Парсинг телеметрии и нарезка спутниковых/UAV изображений.
* `gpkg_to_kml.py` — Утилита конвертации пространственных данных миссии из `.gpkg` в `.kml` для Google Earth.
* `GroundStation.py` — Графическая станция (Tkinter) для генерации векторной базы данных маршрута (`map_db.npy`), используемой дроном в офлайн-режиме.

### 2. Model Training & Evaluation
* `train_triplet.py` — Обучение сиамской сети (MobileNetV2) с использованием Batch Hard Triplet Loss и L2-нормализации эмбеддингов.
* `calculate_accuracy.py` — Расчет метрик Retrieval (Recall@1, Recall@3, Recall@5) для оценки точности позиционирования модели.
* `visualize_attention.py` — Генерация тепловых карт Grad-CAM для интерпретируемости (показывает, на какие паттерны ландшафта опирается модель).

### 3. Edge Inference & Deployment
* `export_onnx.py` — Конвертация весов PyTorch (`.pth`) в оптимизированный формат `.onnx` с constant folding.
* `pi_hybrid_slam.py` — Главный скрипт для Raspberry Pi. Захватывает видеопоток, матчит координаты через ONNX-модель, интерполирует траекторию через оптический поток и отправляет MAVLink-пакеты в автопилот.
* `drone_model_v2_best.onnx` — Скомпилированные веса обученной модели.

## 📈 Результаты работы
Модель успешно решает задачу Cross-View Image Matching. Анализ с помощью Grad-CAM подтвердил, что сеть фокусируется на релевантных структурных объектах (перекрестки, контуры зданий, уникальные текстуры ландшафта), обеспечивая устойчивую навигацию даже при наличии визуального шума.

---
*Developed for robust and autonomous UAV edge navigation.*