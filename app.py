import sys
import time
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from uplift_audit.cate_net import predict_cate, train_cate_network
from uplift_audit.data_gen import generate_experiment_tables
from uplift_audit.experiment import ExperimentFactory, SampleRatioMismatchError
from uplift_audit.metrics import (
    compute_qini_curve,
    decile_uplift_reduceat,
    net_incremental_value,
    rolling_uplift_view,
)
from uplift_audit.modeling import (
    SLearnerPipeline,
    TLearnerPipeline,
    fit_did_model,
    fit_heterogeneous_ols,
)
from uplift_audit.storage_viz import (
    load_exposures_hdf5,
    plot_uplift_diagnostics,
    read_memmap_scores,
    save_exposures_hdf5,
    segment_bootstrap_summary,
    write_memmap_scores,
)

st.set_page_config(page_title="Promo Uplift Platform", layout="wide")
st.title("Dynamic Promotional Coupon & Uplift Modeling Platform")

with st.sidebar:
    st.header("Experiment Configuration")
    n_users = st.slider("Simulated Users", min_value=3000, max_value=40000, value=12000, step=1000)
    treatment_share = st.slider("Actual Treatment Split", min_value=0.35, max_value=0.65, value=0.50, step=0.01)
    srm_alpha = st.select_slider("SRM Alpha Threshold", options=[0.05, 0.01, 0.001, 0.0001], value=0.001)
    n_boot = st.slider("Bootstrap Iterations (@njit)", min_value=100, max_value=1000, value=300, step=100)
    epochs = st.slider("CATE Network Epochs", min_value=5, max_value=25, value=10, step=1)
    seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)


@st.cache_data
def load_sim_data(n: int, share: float, s: int):
    return generate_experiment_tables(n_users=n, treatment_share=share, seed=s, save_dir=Path("data"))


tables = load_sim_data(n_users, treatment_share, int(seed))
exp = ExperimentFactory.create(
    kind="coupon_abn",
    experiment_id="promo_live_audit",
    expected_ratios={"control": 0.5, "promo_low": 0.3, "promo_high": 0.2},
    srm_alpha=srm_alpha,
)

reconciled = exp.reconcile_logs(
    tables["eligibility"],
    tables["exposures"],
    tables["redemptions"],
    tables["margins"],
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Experiment & SRM Audit",
        "2. Econometrics & Learners",
        "3. Qini, HDF5 & Diagnostics",
        "4. PyTorch CATE & PySpark ETL",
    ]
)

with tab1:
    st.subheader("Sample Ratio Mismatch (SRM) Verification")
    try:
        srm = exp.validate_assignment(tables["exposures"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Eligible Exposed Users", f"{srm['total_users']:,}")
        c2.metric("Chi-Square Statistic", f"{srm['chi2_stat']:.4f}")
        c3.metric("p-value", f"{srm['p_value']:.4f}")
        st.success("Assignment ratios match expected traffic allocation.")
    except SampleRatioMismatchError as err:
        st.error(str(err))

    summary_df, pivot_df = exp.summarize(reconciled)
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("**Variant x Segment Reconciliation**")
        st.dataframe(summary_df, use_container_width=True)
    with col_right:
        st.markdown("**Net Margin Pivot by Variant**")
        st.dataframe(pivot_df, use_container_width=True)

with tab2:
    st.subheader("Heterogeneous Treatment OLS (Cluster-Robust SEs)")
    _, ols_table, diag = fit_heterogeneous_ols(reconciled)
    m1, m2, m3 = st.columns(3)
    m1.metric("R-Squared", f"{diag['r_squared']:.4f}")
    m2.metric("Clusters", diag["n_clusters"])
    m3.metric("Residual Std", f"{diag['residual_std']:.2f}")
    st.dataframe(ols_table, use_container_width=True)

    st.subheader("Difference-in-Differences (Pre vs Post Spend)")
    _, did_table = fit_did_model(reconciled)
    st.dataframe(did_table, use_container_width=True)

    st.subheader("Scikit-Learn S-Learner vs T-Learner")
    train_df, test_df = train_test_split(
        reconciled, test_size=0.3, random_state=int(seed), stratify=reconciled["treated"]
    )
    num_cols = ["tenure_days", "prior_orders", "pre_spend", "discount_pct"]
    cat_cols = ["segment"]

    s_model = SLearnerPipeline(num_cols, cat_cols, random_state=int(seed)).fit(train_df)
    t_model = TLearnerPipeline(num_cols, cat_cols, random_state=int(seed)).fit(train_df)

    s_pred = s_model.predict_uplift(test_df)
    t_pred = t_model.predict_uplift(test_df)

    q_s = compute_qini_curve(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), s_pred)
    q_t = compute_qini_curve(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), t_pred)

    comp = pd.DataFrame(
        {
            "Learner": ["S-Learner", "T-Learner"],
            "Mean Predicted Uplift": [float(s_pred.mean()), float(t_pred.mean())],
            "Qini Coefficient": [q_s["qini_coeff"], q_t["qini_coeff"]],
        }
    )
    st.dataframe(comp, use_container_width=True)

with tab3:
    st.subheader("Vectorized Qini, Numba Bootstrap & HDF5 Persistence")
    t0 = time.perf_counter()
    deciles = decile_uplift_reduceat(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), t_pred)
    net_val = net_incremental_value(
        t_pred,
        test_df["gross_margin_rate"].to_numpy(dtype=np.float64),
        test_df["fixed_coupon_cost"].to_numpy(dtype=np.float64),
    )
    roll = rolling_uplift_view(t_pred, window=200)
    vec_ms = (time.perf_counter() - t0) * 1000.0

    h5_path = save_exposures_hdf5(reconciled, Path("artifacts/exposures.h5"))
    loaded_h5 = load_exposures_hdf5(h5_path)
    mm_path = write_memmap_scores(t_pred, Path("artifacts/uplift_scores.dat"))
    loaded_mm = read_memmap_scores(mm_path, len(t_pred))

    b0 = time.perf_counter()
    seg_ci = segment_bootstrap_summary(test_df, n_boot=n_boot)
    boot_ms = (time.perf_counter() - b0) * 1000.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vectorized Metrics Time", f"{vec_ms:.2f} ms")
    k2.metric("@njit Bootstrap Time", f"{boot_ms:.1f} ms")
    k3.metric("HDF5 Records Stored", f"{len(loaded_h5):,}")
    k4.metric("Memmap Mean Score", f"{float(loaded_mm.mean()):.2f}")

    fig = plot_uplift_diagnostics(q_t, deciles, seg_ci, save_path=Path("artifacts/uplift_diagnostics.png"))
    st.pyplot(fig)

    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Segment Bootstrap 95% CIs**")
        st.dataframe(seg_ci, use_container_width=True)
    with c_b:
        st.markdown("**Net Incremental Value Summary**")
        st.write(
            {
                "mean_net_value": round(float(net_val.mean()), 2),
                "profitable_user_share": round(float((net_val > 0).mean()), 4),
                "top_window_mean_uplift": round(float(roll[0]), 2),
            }
        )

with tab4:
    st.subheader("Dual-Head PyTorch CATE Network")
    if st.button("Train Dual-Head CATE Model"):
        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(sparse_output=False), cat_cols),
            ]
        )
        X_tr = prep.fit_transform(train_df[num_cols + cat_cols])
        X_te = prep.transform(test_df[num_cols + cat_cols])

        model, losses = train_cate_network(
            X_tr,
            train_df["treated"].to_numpy(),
            train_df["spend"].to_numpy(),
            epochs=epochs,
            seed=int(seed),
        )
        dl_scores = predict_cate(model, X_te)
        q_dl = compute_qini_curve(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), dl_scores)

        st.metric("Dual-Head CATE Qini Coefficient", f"{q_dl['qini_coeff']:.2f}")
        st.line_chart(pd.DataFrame({"Training MSE Loss": losses}))

    st.divider()
    st.subheader("PySpark Impression-Conversion ETL & Catalyst Plan")
    if st.button("Run PySpark ETL Job"):
        try:
            from uplift_audit.spark_etl import run_spark_impression_etl

            spark_out = run_spark_impression_etl(
                Path("data/exposures.csv"),
                Path("data/redemptions.csv"),
                Path("data/eligibility.csv"),
                Path("artifacts/spark_features.parquet"),
            )
            st.markdown("**Spark Aggregated Impressions & Conversions**")
            st.dataframe(spark_out["summary_df"], use_container_width=True)
            st.markdown("**RDD Variant Counts**")
            st.write(spark_out["rdd_variant_counts"])
            with st.expander("Catalyst Query Execution Plan"):
                st.code(spark_out["catalyst_plan"], language="text")
        except Exception as exc:
            st.warning(f"PySpark requires a local Java (JDK 11/17) runtime. Details: {exc}")
