from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chisquare


class SampleRatioMismatchError(Exception):
    def __init__(self, expected: dict[str, float], observed: dict[str, int], p_value: float):
        self.expected = expected
        self.observed = observed
        self.p_value = p_value
        super().__init__(
            f"Sample ratio mismatch detected (p={p_value:.6g}). Expected={expected}, Observed={observed}"
        )


class BaseExperiment(ABC):
    def __init__(self, experiment_id: str, expected_ratios: dict[str, float], srm_alpha: float = 0.001):
        self.experiment_id = experiment_id
        self.expected_ratios = expected_ratios
        self.srm_alpha = srm_alpha

    @abstractmethod
    def validate_assignment(self, exposures: pd.DataFrame) -> dict:
        pass

    @abstractmethod
    def reconcile_logs(
        self,
        eligibility: pd.DataFrame,
        exposures: pd.DataFrame,
        redemptions: pd.DataFrame,
        margins: pd.DataFrame,
    ) -> pd.DataFrame:
        pass

    @abstractmethod
    def summarize(self, reconciled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        pass


class CouponABnExperiment(BaseExperiment):
    def validate_assignment(self, exposures: pd.DataFrame) -> dict:
        counts = exposures["variant"].value_counts().to_dict()
        total = sum(counts.values())
        variants = list(self.expected_ratios.keys())

        obs = np.array([counts.get(v, 0) for v in variants], dtype=np.float64)
        exp = np.array([self.expected_ratios[v] * total for v in variants], dtype=np.float64)

        stat, p_val = chisquare(f_obs=obs, f_exp=exp)
        if p_val < self.srm_alpha:
            raise SampleRatioMismatchError(self.expected_ratios, counts, float(p_val))

        return {
            "experiment_id": self.experiment_id,
            "total_users": int(total),
            "chi2_stat": float(stat),
            "p_value": float(p_val),
            "observed_counts": counts,
        }

    def reconcile_logs(
        self,
        eligibility: pd.DataFrame,
        exposures: pd.DataFrame,
        redemptions: pd.DataFrame,
        margins: pd.DataFrame,
    ) -> pd.DataFrame:
        return (
            exposures.merge(
                eligibility.loc[eligibility["is_eligible"]],
                on="user_id",
                how="inner",
                validate="one_to_one",
            )
            .merge(redemptions, on="user_id", how="left", validate="one_to_one")
            .merge(margins, on="segment", how="left", validate="many_to_one")
            .assign(
                redeemed=lambda d: d["redeemed"].fillna(0).astype(np.int8),
                spend=lambda d: d["spend"].fillna(0.0),
                discount_cost=lambda d: d["treated"] * d["redeemed"] * (d["spend"] * d["discount_pct"] + d["fixed_coupon_cost"]),
                gross_margin=lambda d: d["spend"] * d["gross_margin_rate"],
                net_margin=lambda d: d["spend"] * d["gross_margin_rate"] - (
                    d["treated"] * d["redeemed"] * (d["spend"] * d["discount_pct"] + d["fixed_coupon_cost"])
                ),
            )
        )

    def summarize(self, reconciled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        by_variant = (
            reconciled.groupby(["variant", "segment"], as_index=False)
            .agg(
                users=("user_id", "count"),
                redemption_rate=("redeemed", "mean"),
                avg_spend=("spend", "mean"),
                avg_gross_margin=("gross_margin", "mean"),
                avg_net_margin=("net_margin", "mean"),
            )
            .sort_values(["segment", "variant"])
        )

        pivot_margin = by_variant.pivot_table(
            index="segment",
            columns="variant",
            values="avg_net_margin",
            aggfunc="mean",
        )
        return by_variant, pivot_margin

    @staticmethod
    def load_csv_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
        base = Path(data_dir)
        names = ["eligibility", "exposures", "redemptions", "margins"]
        loaded = {}
        for name in names:
            path = base / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing required log file: {path}")
            loaded[name] = pd.read_csv(path)
        return loaded


class ExperimentFactory:
    _registry = {
        "coupon_abn": CouponABnExperiment,
    }

    @classmethod
    def create(
        cls,
        kind: str,
        experiment_id: str,
        expected_ratios: dict[str, float],
        srm_alpha: float = 0.001,
    ) -> BaseExperiment:
        if kind not in cls._registry:
            raise ValueError(f"Unknown experiment type: {kind}")
        return cls._registry[kind](experiment_id, expected_ratios, srm_alpha=srm_alpha)
