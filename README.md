# 🚗 Car Resale Price Prediction

A production-ready, end-to-end machine learning project that predicts the **resale price of a used car** in India (₹) using a K-Nearest Neighbours regression model.

![EDA Overview](outputs/plots.png)

---

## 📑 Table of Contents
- [Demo](#demo)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Features Used](#features-used)
- [Model Performance](#model-performance)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
  - [Train the Model](#1-train-the-model)
  - [Predict via Python](#2-predict-via-python)
  - [Run the Streamlit App](#3-run-the-streamlit-app)
- [Tech Stack](#tech-stack)
- [Contributing](#contributing)

---

## Demo

```
streamlit run app/app.py
```

The app lets you select insurance type, fuel, transmission, ownership, and kilometres driven — and returns an instant resale price estimate.

---

## Project Structure

```
car-price-prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── car_data.csv          ← processed dataset (1,499 rows)
│
├── notebooks/
│   └── EDA.ipynb             ← exploratory data analysis
│
├── models/
│   └── final_model.pkl       ← serialised KNN model
│
├── src/
│   ├── train_model.py        ← preprocessing + training pipeline
│   └── predict.py            ← inference function + CLI
│
├── app/
│   └── app.py                ← Streamlit web application
│
└── outputs/
    └── plots.png             ← EDA visualisations
```

---

## Dataset

| Property      | Detail                                  |
|---------------|-----------------------------------------|
| Source        | Processed used-car listings (India)     |
| Rows          | 1,499                                   |
| Target column | `price(in lakhs)`                       |
| Key features  | insurance type, fuel, kms, ownership, transmission |

---

## Features Used

| Feature              | Type        | Description                             |
|----------------------|-------------|-----------------------------------------|
| `insurance_validity` | Categorical | Comprehensive / Third Party / Zero Dep … |
| `fuel_type`          | Categorical | Petrol / Diesel / CNG                   |
| `kms_driven`         | Numeric     | Total kilometres driven                 |
| `ownsership`         | Categorical | First / Second / Third … Owner          |
| `transmission`       | Categorical | Manual / Automatic                      |

---

## Model Performance

| Metric             | Value  |
|--------------------|--------|
| Algorithm          | K-Nearest Neighbours (k = 3) |
| R² (test set)      | ~0.88  |
| MAE                | ~1.4 Lakhs |
| 5-Fold CV R²       | ~0.85  |

Three models were compared during EDA (Linear Regression, KNN-3, SVM-Poly). **KNN-3 gave the best generalisation** and was chosen for production.

---

## Setup & Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/car-price-prediction.git
cd car-price-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Train the Model

```bash
python src/train_model.py
```

This will:
- Load `data/car_data.csv`
- Encode categorical features
- Train a KNN model on 80 % of the data
- Print evaluation metrics on the 20 % test split
- Save the model to `models/final_model.pkl`

### 2. Predict via Python

```python
from src.predict import predict_price

price = predict_price({
    "insurance_validity": "Comprehensive",
    "fuel_type":          "Petrol",
    "kms_driven":         45000,
    "ownership":          "First Owner",
    "transmission":       "Manual",
})

print(f"Estimated price: ₹{price:,}")
```

Or via CLI:

```bash
python src/predict.py \
    --insurance "Comprehensive" \
    --fuel "Petrol" \
    --kms 45000 \
    --ownership "First Owner" \
    --transmission "Manual"
```

### 3. Run the Streamlit App

```bash
streamlit run app/app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Tech Stack

| Layer         | Library / Tool            |
|---------------|---------------------------|
| Data          | pandas, NumPy             |
| Modelling     | scikit-learn              |
| Visualisation | Matplotlib, Seaborn       |
| App           | Streamlit                 |
| Serialisation | pickle (stdlib)           |
| Notebook      | Jupyter                   |

---

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

> Made with ❤️ · Model trained on Indian used-car market data
