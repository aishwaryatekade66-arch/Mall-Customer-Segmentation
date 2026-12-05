from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data/Mall_Customers.csv")
features=["Annual_Income_k","Spending_Score"]
X=df[features]
scaler=StandardScaler()
Xs=scaler.fit_transform(X)

# Compare candidate K values using inertia and silhouette
ks=list(range(2,8))
inertias=[]; silhouettes=[]
for k in ks:
    km=KMeans(n_clusters=k,random_state=42,n_init=10)
    labels=km.fit_predict(Xs)
    inertias.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(Xs,labels)))
pd.DataFrame({"K":ks,"Inertia":inertias,"Silhouette":silhouettes}).to_csv(ROOT/"outputs/k_comparison.csv",index=False)

# Teaching choice; students should inspect the elbow and silhouette plots
BEST_K=5
pipeline=Pipeline([("scaler",StandardScaler()),("kmeans",KMeans(n_clusters=BEST_K,random_state=42,n_init=10))])
labels=pipeline.fit_predict(X)
out=df.copy()
out["Cluster"]=labels
out.to_csv(ROOT/"outputs/customer_segments.csv",index=False)
profile=out.groupby("Cluster").agg(Customer_Count=("CustomerID","count"),Average_Age=("Age","mean"),Average_Income=("Annual_Income_k","mean"),Average_Spending=("Spending_Score","mean")).round(2)
profile.to_csv(ROOT/"outputs/cluster_profiles.csv")
sil=float(silhouette_score(pipeline.named_steps["scaler"].transform(X),labels))
joblib.dump(pipeline,ROOT/"models/customer_pipeline.pkl")
(ROOT/"models/metadata.json").write_text(json.dumps({"features":features,"algorithm":"KMeans","n_clusters":BEST_K,"silhouette_score":sil},indent=2),encoding="utf-8")

plt.figure(figsize=(7,5)); plt.plot(ks,inertias,marker="o"); plt.xlabel("K"); plt.ylabel("Inertia"); plt.title("Elbow Method"); plt.tight_layout(); plt.savefig(ROOT/"outputs/elbow.png"); plt.close()
plt.figure(figsize=(7,5)); plt.plot(ks,silhouettes,marker="o"); plt.xlabel("K"); plt.ylabel("Silhouette Score"); plt.title("Silhouette Scores"); plt.tight_layout(); plt.savefig(ROOT/"outputs/silhouette.png"); plt.close()
plt.figure(figsize=(8,5)); plt.scatter(out["Annual_Income_k"],out["Spending_Score"],c=out["Cluster"],s=35); plt.xlabel("Annual Income (thousands)"); plt.ylabel("Spending Score"); plt.title("Mall Customer Segments"); plt.tight_layout(); plt.savefig(ROOT/"outputs/customer_segments.png"); plt.close()
print("K comparison:\n",pd.read_csv(ROOT/"outputs/k_comparison.csv").round(3))
print("\nCluster profiles:\n",profile)
print("\nSilhouette score:",round(sil,3))
print("Model and outputs saved.")
