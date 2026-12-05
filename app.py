from pathlib import Path
import json, joblib, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models/customer_pipeline.pkl"
if not MODEL.exists():
    st.error("Run python train.py first.")
    st.stop()
pipeline=joblib.load(MODEL)
meta=json.loads((ROOT/"models/metadata.json").read_text())
st.set_page_config(page_title="Mall Customer Segmentation",page_icon="🛍️",layout="wide")
st.title("🛍️ Mall Customer Segmentation")
st.write("Discover customer groups using K-Means clustering.")
a,b,c=st.columns(3)
a.metric("Algorithm",meta["algorithm"])
b.metric("Clusters",meta["n_clusters"])
c.metric("Silhouette",f'{meta["silhouette_score"]:.3f}')
st.subheader("Find a customer's segment")
income=st.number_input("Annual income (thousands)",min_value=0.0,max_value=300.0,value=60.0)
spending=st.slider("Spending score",1,100,50)
if st.button("Find segment",type="primary"):
    sample=pd.DataFrame({"Annual_Income_k":[income],"Spending_Score":[spending]})
    cluster=int(pipeline.predict(sample)[0])
    st.success(f"This customer belongs to Cluster {cluster}.")
    st.caption("Cluster IDs are arbitrary. Use the cluster profile to interpret the group.")
st.subheader("Cluster profiles")
profile=ROOT/"outputs/cluster_profiles.csv"
if profile.exists(): st.dataframe(pd.read_csv(profile),use_container_width=True)
st.subheader("Cluster visualization")
chart=ROOT/"outputs/customer_segments.png"
if chart.exists(): st.image(str(chart),use_container_width=True)
st.info("Synthetic classroom data only. Validate real data and business meaning before using segments for decisions.")
