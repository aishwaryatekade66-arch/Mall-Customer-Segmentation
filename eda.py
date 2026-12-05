from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data/Mall_Customers.csv")
print(df.head())
print("Shape:",df.shape)
print(df.info())
print(df.describe())
print("Missing values:\n",df.isnull().sum())
plt.scatter(df["Annual_Income_k"],df["Spending_Score"])
plt.xlabel("Annual Income (thousands)")
plt.ylabel("Spending Score")
plt.title("Customers Before Clustering")
plt.tight_layout()
plt.savefig(ROOT/"outputs/before_clustering.png")
plt.show()
