import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

from pyqsar import data_tools as dt
from pyqsar import clustering as cl
from pyqsar import feature_selection_single as fss
from pyqsar import feature_selection_multi as fsm

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression

st.title("QSAR MLR App with Advanced Feature Selection")

# =========================
# SIDEBAR SETTINGS
# =========================
st.sidebar.header("⚙️ Clustering Settings")

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["average", "single", "complete"]
)

cluster_threshold = st.sidebar.slider(
    "Cluster Distance Threshold",
    0.1, 5.0, 3.0
)

st.sidebar.header("⚙️ Feature Selection Settings")

method = st.sidebar.selectbox(
    "Feature Selection Method",
    ["Single Core", "Multi Core"]
)

learning = st.sidebar.number_input(
    "Learning (Iterations)",
    min_value=1,
    max_value=1000,
    value=3,
    step=1
)

bank = st.sidebar.number_input(
    "Bank (Feature Pool Size)",
    min_value=1,
    max_value=500,
    value=3,
    step=1
)

component = st.sidebar.number_input(
    "Component",
    min_value=1,
    max_value=10,
    value=1,
    step=1
)

if learning > 50:
    st.sidebar.warning("⚠️ High learning may slow down computation")
if bank > 100:
    st.sidebar.warning("⚠️ High bank size may increase computation time significantly")

if method == "Multi Core":
    n_core = st.sidebar.slider("Number of Cores", 1, 8, 4)
    run_job = st.sidebar.slider("Run Jobs (Iterations)", 1, 20, 5)

st.sidebar.info("""
🔹 Linkage:
- average → balanced (recommended)
- single → loose clustering
- complete → strict clustering

🔹 Multicore:
- More runs = better feature selection
- More cores = faster execution
""")

# =========================
# FILE UPLOAD
# =========================
uploaded_file = st.file_uploader("Upload Descriptor CSV", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.write("### Dataset Preview")
    st.write(data.head())

    # Split data
    X_data = data.iloc[:, :-1]
    y_data = data.iloc[:, -1]

    # =========================
    # CLEANING
    # =========================
    X_data = dt.rm_empty_feature(X_data)
    X_data = dt.rmNaN(X_data)

    st.write("After Cleaning Shape:", X_data.shape)

    # =========================
    # SCALING
    # =========================
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_data)
    X_data = pd.DataFrame(X_scaled, columns=X_data.columns)

    st.write("After Scaling Shape:", X_data.shape)

    # =========================
    # CLUSTERING
    # =========================
    clust = cl.FeatureCluster(X_data, linkage_method, cluster_threshold)
    clust_info = clust.set_cluster()

    st.success(f"Clustering done using '{linkage_method}' linkage (threshold={cluster_threshold})")

    # =========================
    # FEATURE SELECTION
    # =========================
    st.write("### Running Feature Selection...")

    if method == "Single Core":

        select = fss.selection(
            X_data, y_data,
            clust_info,
            model='regression',
            learning=learning,
            bank=bank,
            component=component
        )

    else:
        try:
            select_m = fsm.MultiSelection(
                X_data, y_data,
                clust_info,
                model='regression',
                learning=learning,
                bank=bank,
                component=component
            )

            st.write(f"Running multicore with {n_core} cores and {run_job} runs")
            select_m.run(n_core=n_core, run_job=run_job)

            # Safe extraction
            if isinstance(select_m.result, list):
                select = select_m.result[0]
            else:
                select = select_m.result

        except Exception as e:
            st.error(f"Multicore failed: {e}")
            st.stop()

    st.write("### Selected Features:")
    st.write(select)

    # =========================
    # MODEL BUILDING
    # =========================
    X_selected = X_data[select]

    lr = LinearRegression()
    lr.fit(X_selected, y_data)
    y_pred = lr.predict(X_selected)

    # =========================
    # EQUATION
    # =========================
    equation = "y = " + str(round(lr.intercept_, 4))
    for i, col in enumerate(select):
        coef = round(lr.coef_[i], 4)
        equation += f" + ({coef} * {col})"

    st.write("### 📘 MLR Equation")
    st.code(equation)

    # =========================
    # PERFORMANCE
    # =========================
    r2 = lr.score(X_selected, y_data)
    st.write(f"R² Score: {round(r2,4)}")

    # =========================
    # PLOT
    # =========================
    fig, ax = plt.subplots()
    ax.scatter(y_data, y_pred)
    min_val = min(min(y_data), min(y_pred))
    max_val = max(max(y_data), max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], color="red")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

    # =========================
    # DOWNLOAD RESULTS CSV
    # =========================
    results_df = X_selected.copy()
    results_df["Actual"] = y_data
    results_df["Predicted"] = y_pred

    csv_buffer = io.StringIO()
    results_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode()

    st.download_button(
        label="📥 Download Results as CSV",
        data=csv_bytes,
        file_name="QSAR_results.csv",
        mime="text/csv"
    )

    # =========================
    # DOWNLOAD PLOT
    # =========================
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    st.download_button(
        label="📥 Download Plot as PNG",
        data=buf,
        file_name="Actual_vs_Predicted.png",
        mime="image/png"
    )

    st.success("QSAR Model Built Successfully!")
