import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from uplift_audit.cate_net import predict_cate, train_cate_network
from uplift_audit.data_gen import generate_experiment_tables
from uplift_audit.experiment import ExperimentFactory
from uplift_audit.metrics import compute_qini_curve, decile_uplift_reduceat, net_incremental_value
from uplift_audit.modeling import (
    SLearnerPipeline,
    TLearnerPipeline,
    fit_did_model,
    fit_heterogeneous_ols,
)
from uplift_audit.storage_viz import (
    plot_uplift_diagnostics,
    save_exposures_hdf5,
    segment_bootstrap_summary,
    write_memmap_scores,
)


def main():
    data_dir = Path("data")
    art_dir = Path("artifacts")
    art_dir.mkdir(exist_ok=True)

    tables = generate_experiment_tables(n_users=15000, treatment_share=0.5, save_dir=data_dir)

    exp = ExperimentFactory.create(
        kind="coupon_abn",
        experiment_id="promo_q4_01",
        expected_ratios={"control": 0.5, "promo_low": 0.3, "promo_high": 0.2},
    )
    srm_report = exp.validate_assignment(tables["exposures"])
    print("SRM Check Passed:", srm_report["p_value"])

    reconciled = exp.reconcile_logs(
        tables["eligibility"],
        tables["exposures"],
        tables["redemptions"],
        tables["margins"],
    )
    _, pivot_df = exp.summarize(reconciled)
    print("\nSegment Margin Pivot:\n", pivot_df)

    _, _, diag = fit_heterogeneous_ols(reconciled)
    _, did_table = fit_did_model(reconciled)
    print(f"\nOLS R2: {diag['r_squared']:.4f} | Clusters: {diag['n_clusters']}")
    print("DiD Interaction Coef:", did_table.loc[did_table["term"] == "treated:post", "coef"].values[0])

    train_df, test_df = train_test_split(reconciled, test_size=0.3, random_state=42, stratify=reconciled["treated"])
    num_cols = ["tenure_days", "prior_orders", "pre_spend", "discount_pct"]
    cat_cols = ["segment"]

    s_learner = SLearnerPipeline(num_cols, cat_cols).fit(train_df)
    t_learner = TLearnerPipeline(num_cols, cat_cols).fit(train_df)

    _ = s_learner.predict_uplift(test_df)
    t_scores = t_learner.predict_uplift(test_df)

    qini = compute_qini_curve(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), t_scores)
    deciles = decile_uplift_reduceat(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), t_scores)
    net_val = net_incremental_value(
        t_scores,
        test_df["gross_margin_rate"].to_numpy(dtype=np.float64),
        test_df["fixed_coupon_cost"].to_numpy(dtype=np.float64),
    )
    print(f"\nT-Learner Qini Coeff: {qini['qini_coeff']:.2f} | Mean Net Incremental Value: {net_val.mean():.2f}")

    h5_path = save_exposures_hdf5(reconciled, art_dir / "exposures.h5")
    mm_path = write_memmap_scores(t_scores, art_dir / "uplift_scores.dat")
    seg_ci = segment_bootstrap_summary(test_df, n_boot=300)
    plot_uplift_diagnostics(qini, deciles, seg_ci, save_path=art_dir / "uplift_diagnostics.png")
    print(f"Saved HDF5: {h5_path}, Memmap: {mm_path}")

    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(sparse_output=False), cat_cols),
        ]
    )
    X_train = prep.fit_transform(train_df[num_cols + cat_cols])
    X_test = prep.transform(test_df[num_cols + cat_cols])

    net, losses = train_cate_network(
        X_train,
        train_df["treated"].to_numpy(),
        train_df["spend"].to_numpy(),
        epochs=12,
    )
    dl_cate = predict_cate(net, X_test)
    dl_qini = compute_qini_curve(test_df["spend"].to_numpy(), test_df["treated"].to_numpy(), dl_cate)
    print(f"Dual-Head CATE Net Final Loss: {losses[-1]:.2f} | Qini Coeff: {dl_qini['qini_coeff']:.2f}")


if __name__ == "__main__":
    main()
