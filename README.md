# Mall Customer Segmentation

An introductory **unsupervised machine learning** project that groups mall customers using K-Means clustering. The model uses annual income and spending score to assign a customer to a segment.

> **Dataset note:** The included 300-row CSV is synthetic classroom/demo data. It is not a real mall customer dataset and should not be used to make real business decisions.

## Project highlights

- Exploratory data analysis with Pandas and Matplotlib
- Feature scaling with `StandardScaler`
- K-Means clustering with a fixed teaching choice of `K=5`
- Comparison of candidate cluster counts using inertia and silhouette score
- Cluster profiles and visualizations
- Saved scikit-learn pipeline with Joblib
- Streamlit app for assigning a new customer to a cluster

## Dataset

`data/Mall_Customers.csv` contains 300 synthetic records and these columns:

| Column | Description | Used by model? |
|---|---|---|
| `CustomerID` | Row/customer identifier | No |
| `Age` | Customer age | No; profile analysis only |
| `Annual_Income_k` | Annual income in thousands | Yes |
| `Spending_Score` | Spending score | Yes |

## Repository structure

```text
Mall-Customer-Segmentation/
├── data/
│   └── Mall_Customers.csv
├── models/
│   ├── customer_pipeline.pkl
│   └── metadata.json
├── outputs/
│   ├── before_clustering.png
│   ├── customer_segments.png
│   ├── cluster_profiles.csv
│   ├── customer_segments.csv
│   ├── elbow.png
│   ├── k_comparison.csv
│   └── silhouette.png
├── app.py
├── eda.py
├── train.py
├── requirements.txt
└── README.md
```

## Run locally (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python eda.py
python train.py
streamlit run app.py
```

Run `train.py` before opening the Streamlit app if you want to regenerate the saved model and reports.

## Method

1. Load the CSV and inspect its shape, summary statistics and missing values.
2. Select `Annual_Income_k` and `Spending_Score`; exclude the identifier.
3. Scale both features because K-Means uses distance calculations.
4. Compare `K=2` through `K=7` using inertia and silhouette score.
5. Fit the demonstration pipeline with `K=5`, assign cluster labels and calculate cluster profiles.
6. Save the pipeline and visual reports.

`K=5` is the project's chosen demonstration setting, not a claim that five segments are universally optimal. Cluster numbers are arbitrary labels, not rankings. Interpret each group from its profile.

## Outputs

The `outputs/` folder contains the before-clustering plot, elbow curve, silhouette comparison, assigned customer segments and cluster summary. The reported silhouette score is calculated on this dataset and should not be treated as evidence of real-world business value.

## Limitations

- Synthetic, small dataset; results may not generalize to real customers.
- Only two variables are used for clustering.
- No customer privacy, fairness or business validation is performed.
- Cluster IDs can change when the data or model settings change.

## Tech stack

Python, Pandas, NumPy, Matplotlib, scikit-learn, Joblib and Streamlit.
