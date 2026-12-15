# Customer Churn Prediction with Customer Segmentation

A machine learning project on the Telco Customer Churn dataset (7,043 customers, 21 columns). It does two things:

1. **Segmentation (unsupervised):** K-Means groups customers into 3 segments by tenure and charges.
2. **Churn prediction (supervised):** Logistic Regression, Decision Tree and Random Forest are compared, each trained on the plain data and on the data with the cluster label added. The best one is saved.

A **Streamlit dashboard ("Churn Galaxy")** shows the data, the segments, the model results and lets you predict churn for one customer or a whole CSV file.

The full write-up (architecture diagram, lab concepts, hyperparameters, results, fairness and ethics) is in [`reports/Customer_Churn_Prediction_Project_Report.docx`](reports/Customer_Churn_Prediction_Project_Report.docx).

## Results at a glance

| Item | Result |
|---|---|
| Segments (K-Means, K = 3) | silhouette score 0.451 |
| Best model | Logistic Regression on the plain data (cluster label gave no gain) |
| Best model, test set | accuracy 0.740, precision 0.507, recall 0.786, F1 0.616, ROC-AUC 0.841 |
| App model (7 inputs) | accuracy 0.732, recall 0.781, F1 0.608, ROC-AUC 0.835 |

The three segments: **Steady low-bill** (12% churn), **Loyal long-term** (15% churn) and **New high-bill** (47% churn, the high-risk group).

## Project structure

```
Customer_Churn_Project/
├── README.md                     <- this file
├── app.py                        <- Streamlit dashboard
├── train_lite_model.py           <- trains the 7-input model used by the app
├── inspect_clusters.py           <- prints a summary of the clustered data
├── inspect_model.py              <- checks the saved model against feature_columns.json
├── requirements.txt              <- Python packages (scikit-learn is pinned)
├── feature_columns.json          <- the 30 encoded input columns of the full model
├── notebooks/
│   ├── 01_Data_Preprocessing.ipynb   <- cleaning, encoding, split, scaling, EDA
│   ├── 02_segmentation.ipynb         <- K-Means customer segments
│   └── 03_churn_prediction.ipynb     <- model comparison, selection and saving
├── data/
│   ├── raw/                      <- put the Kaggle CSV here (not included)
│   ├── cleaned_dataset.csv       <- output of notebook 01
│   ├── clustering_scaled.csv     <- output of notebook 01
│   ├── clean_with_clusters.csv   <- output of notebook 02
│   ├── model_comparison.csv      <- output of notebook 03
│   └── figures/                  <- elbow/silhouette plot shown in the app
├── models/
│   ├── best_churn_model.pkl      <- selected full model (notebook 03)
│   ├── model_info.pkl            <- name, dataset and columns of the selected model
│   ├── churn_model_lite.pkl      <- 7-input model used by the app
│   ├── churn_model_lite_info.json
│   ├── churn_scaler.pkl          <- scaler from notebook 01
│   └── clustering_scaler.pkl     <- scaler used to assign segments in the app
└── reports/                      <- project report and generated figures
```

## Setup

**Hardware:** an ordinary laptop is enough (CPU only, about 4 GB RAM, no GPU).
**Software:** Python 3.13 or newer. The saved models were made with **scikit-learn 1.9.x**, so keep the pinned version in `requirements.txt`; a different version may fail to load them or give a warning.

```bash
# conda
conda create -n churn python=3.13 -y
conda activate churn
pip install -r requirements.txt

# or plain pip / venv
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start: run the dashboard

All the data and model files needed by the app are already in the project, so you can start it directly from the project folder:

```bash
streamlit run app.py
```

Then open http://localhost:8501. The pages are:

| Page | What it shows |
|---|---|
| Overview | customer count, churn rate, churn by contract |
| About Project | the 5-stage pipeline and key results |
| Explore Data | filters, tenure and charge charts, churn rate by category |
| Customer Segments | 3D view of the clusters and a summary of each segment |
| Model Performance | the six-model comparison table and chart |
| Predict Churn | one customer (7 inputs) or a CSV upload with the columns `Contract, tenure, MonthlyCharges, InternetService, PaymentMethod, TechSupport, OnlineSecurity`; a sample template can be downloaded in the app |

## Reproduce everything from scratch

1. Download **WA_Fn-UseC_-Telco-Customer-Churn.csv** from Kaggle ([Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)) and put it in `data/raw/`.
2. Start Jupyter **from the `notebooks/` folder** (the notebooks use paths like `../data/...`) and run the notebooks in this order:

```bash
cd notebooks
jupyter notebook
```

| Order | Notebook | Reads | Writes |
|---|---|---|---|
| 1 | `01_Data_Preprocessing.ipynb` | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | `data/cleaned_dataset.csv`, `data/clustering_scaled.csv`, `data/churn_train.csv`, `data/churn_test.csv`, `models/*_scaler.pkl`, `feature_columns.json`, `reports/EDA/*.png` |
| 2 | `02_segmentation.ipynb` | `data/cleaned_dataset.csv`, `data/clustering_scaled.csv` | `data/clean_with_clusters.csv`, `data/figures/elbow_silhouette_curve.png`, `reports/figures/*.png` |
| 3 | `03_churn_prediction.ipynb` | `data/cleaned_dataset.csv`, `data/clean_with_clusters.csv` | `models/best_churn_model.pkl`, `models/model_info.pkl`, `data/model_comparison.csv` |

3. Back in the project folder, build the app's 7-input model and start the app:

```bash
cd ..
python train_lite_model.py      # writes models/churn_model_lite.pkl and its info JSON
streamlit run app.py
```

Notebook 02 also saves the elbow/silhouette plot to `data/figures/`, which the app shows on the Customer Segments page.

Optional checks:

```bash
python inspect_clusters.py      # cluster columns and counts
python inspect_model.py         # saved model vs feature_columns.json
```

## Method in short

- **Cleaning:** `TotalCharges` was text with 11 blank values; they were set to 0 (new customers not yet billed). `customerID` was dropped and `Churn` was turned into 1/0.
- **Encoding and split:** one-hot encoding (`drop_first=True`) gives 30 features; stratified 80/20 split with `random_state=42` (5,634 train, 1,409 test).
- **Scaling:** `StandardScaler` inside the Logistic Regression pipeline, so it is fitted on training data only.
- **Imbalance:** only 26.5% of customers churn, so all models use `class_weight="balanced"` and are judged on recall and F1, not accuracy.
- **Selection:** six model and dataset combinations are sorted by F1, then recall, then precision; the winner is saved with joblib.
- **App model:** a Logistic Regression with only 7 inputs, so users answer 7 questions instead of 19, at a cost of about 0.01 ROC-AUC.

## Limitations and ethics

- The data is a single company's snapshot, so it cannot show *when* a customer decides to leave.
- No hyperparameter search was run; a tuned Random Forest or a boosting model could do better.
- Precision is about 0.5, so roughly half of the customers flagged as churners would have stayed anyway.
- Clustering was fitted on all rows before the train/test split (the churn label is not used).
- Senior citizens are flagged far more often than other customers. Use the scores only to *offer* benefits such as discounts, keep a human in the loop and audit results by group. See section 8 of the report.
- The dataset is a public sample; do not use real customer data without protecting it.

## Troubleshooting

- **`InconsistentVersionWarning` or an error when loading a `.pkl` file:** install the pinned version, `pip install scikit-learn==1.9.1`.
- **`FileNotFoundError` for a CSV:** run the notebooks from the `notebooks/` folder and `streamlit run app.py` from the project root.
- **Notebook 01 cannot find the raw CSV:** check that it is saved as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
