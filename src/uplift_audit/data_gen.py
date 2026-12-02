from pathlib import Path
import numpy as np
import pandas as pd


def generate_experiment_tables(
    n_users: int = 20000,
    treatment_share: float = 0.5,
    seed: int = 42,
    save_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    user_ids = np.arange(1, n_users + 1, dtype=np.int64)

    segments = rng.choice(["high_value", "regular", "price_sensitive"], size=n_users, p=[0.2, 0.5, 0.3])
    clusters = rng.integers(1, 26, size=n_users)
    tenure_days = rng.integers(15, 900, size=n_users)
    prior_orders = rng.poisson(lam=4.0, size=n_users)
    pre_spend = np.clip(rng.normal(650.0, 220.0, size=n_users) + prior_orders * 45.0, 50.0, None)

    eligibility = pd.DataFrame(
        {
            "user_id": user_ids,
            "segment": segments,
            "cluster_id": clusters,
            "tenure_days": tenure_days,
            "prior_orders": prior_orders,
            "pre_spend": np.round(pre_spend, 2),
            "is_eligible": rng.random(n_users) > 0.05,
        }
    )

    eligible_users = eligibility.loc[eligibility["is_eligible"], "user_id"].to_numpy()
    n_elig = len(eligible_users)

    treated = (rng.random(n_elig) < treatment_share).astype(np.int8)
    discount_tiers = rng.choice([0.05, 0.10, 0.15, 0.20], size=n_elig, p=[0.25, 0.35, 0.25, 0.15])
    variant = np.where(treated == 0, "control", np.where(discount_tiers <= 0.10, "promo_low", "promo_high"))

    exposures = pd.DataFrame(
        {
            "user_id": eligible_users,
            "variant": variant,
            "treated": treated,
            "discount_pct": discount_tiers,
            "exposure_ts": rng.integers(1700000000, 1705000000, size=n_elig),
        }
    )

    merged = exposures.merge(eligibility, on="user_id", how="inner")

    seg_lift = merged["segment"].map({"high_value": 40.0, "regular": 95.0, "price_sensitive": 180.0}).to_numpy()
    true_tau = seg_lift * (0.6 + 2.5 * merged["discount_pct"].to_numpy()) + 0.08 * merged["tenure_days"].to_numpy()

    base_spend = 0.72 * merged["pre_spend"].to_numpy() + 120.0 + rng.normal(0.0, 140.0, size=n_elig)
    post_spend = np.clip(base_spend + merged["treated"].to_numpy() * true_tau, 0.0, None)

    redeem_prob = np.clip(0.15 + 0.45 * merged["treated"].to_numpy() + 1.2 * merged["discount_pct"].to_numpy(), 0.0, 0.95)
    redeemed = (rng.random(n_elig) < redeem_prob).astype(np.int8)

    redemptions = pd.DataFrame(
        {
            "user_id": merged["user_id"].to_numpy(),
            "redeemed": redeemed,
            "spend": np.round(post_spend, 2),
            "true_tau": np.round(true_tau, 2),
        }
    )

    margins = pd.DataFrame(
        {
            "segment": ["high_value", "regular", "price_sensitive"],
            "gross_margin_rate": [0.34, 0.28, 0.22],
            "fixed_coupon_cost": [15.0, 12.0, 10.0],
        }
    )

    tables = {
        "eligibility": eligibility,
        "exposures": exposures,
        "redemptions": redemptions,
        "margins": margins,
    }

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)

    return tables
