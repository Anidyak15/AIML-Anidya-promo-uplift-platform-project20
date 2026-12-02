import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import pytest

from uplift_audit.cate_net import predict_cate, train_cate_network
from uplift_audit.data_gen import generate_experiment_tables
from uplift_audit.experiment import ExperimentFactory, SampleRatioMismatchError
from uplift_audit.metrics import compute_qini_curve, decile_uplift_reduceat, net_incremental_value
from uplift_audit.modeling import (
    SLearnerPipeline,
    TLearnerPipeline,
    fit_did_model,
    fit_heterogeneous_ols,
)
from uplift_audit.storage_viz import (
    bootstrap_uplift_ci,
    load_exposures_hdf5,
    read_memmap_scores,
    save_exposures_hdf5,
    write_memmap_scores,
)


def test_srm_error_raised_on_skewed_traffic():
    tables = generate_experiment_tables(n_users=4000, treatment_share=0.62, seed=7)
    exp = ExperimentFactory.create(
        "coupon_abn",
        "exp_skew",
        {"control": 0.5, "promo_low": 0.3, "promo_high": 0.2},
        srm_alpha=0.001,
    )
    with pytest.raises(SampleRatioMismatchError):
        exp.validate_assignment(tables["exposures"])


def test_end_to_end_models_and_storage(tmp_path: Path):
    tables = generate_experiment_tables(n_users=2500, treatment_share=0.5, seed=11)
    exp = ExperimentFactory.create(
        "coupon_abn",
        "exp_ok",
        {"control": 0.5, "promo_low": 0.3, "promo_high": 0.2},
    )
    reconciled = exp.reconcile_logs(
        tables["eligibility"],
        tables["exposures"],
        tables["redemptions"],
        tables["margins"],
    )

    _, _, diag = fit_heterogeneous_ols(reconciled)
    _, did_tbl = fit_did_model(reconciled)
    assert diag["n_obs"] == len(reconciled)
    assert "treated:post" in set(did_tbl["term"])

    num_cols = ["tenure_days", "prior_orders", "pre_spend", "discount_pct"]
    cat_cols = ["segment"]
    s_pred = SLearnerPipeline(num_cols, cat_cols).fit(reconciled).predict_uplift(reconciled)
    t_pred = TLearnerPipeline(num_cols, cat_cols).fit(reconciled).predict_uplift(reconciled)
    assert s_pred.shape == t_pred.shape == (len(reconciled),)

    qini = compute_qini_curve(reconciled["spend"].to_numpy(), reconciled["treated"].to_numpy(), t_pred)
    deciles = decile_uplift_reduceat(reconciled["spend"].to_numpy(), reconciled["treated"].to_numpy(), t_pred)
    niv = net_incremental_value(t_pred, np.full_like(t_pred, 0.25), np.full_like(t_pred, 10.0))
    assert len(deciles["uplift"]) == 10
    assert niv.shape == t_pred.shape
    assert np.isfinite(qini["qini_coeff"])

    h5_file = save_exposures_hdf5(reconciled, tmp_path / "exp.h5")
    arr = load_exposures_hdf5(h5_file)
    assert len(arr) == len(reconciled)

    mm_file = write_memmap_scores(t_pred, tmp_path / "scores.dat")
    mm = read_memmap_scores(mm_file, len(t_pred))
    assert np.allclose(mm[:10], t_pred[:10], atol=1e-4)

    boots = bootstrap_uplift_ci(reconciled["spend"].to_numpy(), reconciled["treated"].to_numpy(dtype=np.int8), n_boot=50)
    assert boots.shape == (50,)

    X = reconciled[num_cols].to_numpy(dtype=np.float32)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    net, losses = train_cate_network(X, reconciled["treated"].to_numpy(), reconciled["spend"].to_numpy(), epochs=3)
    preds = predict_cate(net, X)
    assert preds.shape == (len(reconciled),)
    assert len(losses) == 3
