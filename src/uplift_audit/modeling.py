import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_heterogeneous_ols(df: pd.DataFrame, formula: str = "spend ~ treated * C(segment) * discount_pct"):
    y, X = patsy.dmatrices(formula, data=df, return_type="dataframe")
    model = sm.OLS(y, X)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": df["cluster_id"]})

    coef_table = pd.DataFrame(
        {
            "term": res.params.index,
            "coef": res.params.values,
            "cluster_se": res.bse.values,
            "t_stat": res.tvalues.values,
            "p_value": res.pvalues.values,
        }
    )
    diagnostics = {
        "r_squared": float(res.rsquared),
        "adj_r_squared": float(res.rsquared_adj),
        "n_obs": int(res.nobs),
        "n_clusters": int(df["cluster_id"].nunique()),
        "residual_std": float(np.std(res.resid)),
    }
    return res, coef_table, diagnostics


def fit_did_model(df: pd.DataFrame):
    pre_df = df[["user_id", "treated", "segment", "cluster_id", "pre_spend"]].copy()
    pre_df["post"] = 0
    pre_df = pre_df.rename(columns={"pre_spend": "spend"})

    post_df = df[["user_id", "treated", "segment", "cluster_id", "spend"]].copy()
    post_df["post"] = 1

    panel = pd.concat([pre_df, post_df], ignore_index=True)
    y, X = patsy.dmatrices("spend ~ treated * post + C(segment)", data=panel, return_type="dataframe")
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": panel["cluster_id"]})

    did_table = pd.DataFrame(
        {
            "term": res.params.index,
            "coef": res.params.values,
            "cluster_se": res.bse.values,
            "p_value": res.pvalues.values,
        }
    )
    return res, did_table


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


class SLearnerPipeline:
    def __init__(self, num_cols: list[str], cat_cols: list[str], random_state: int = 42):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.pipe = Pipeline(
            [
                ("prep", _build_preprocessor(num_cols + ["treated"], cat_cols)),
                ("reg", GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=random_state)),
            ]
        )

    def fit(self, df: pd.DataFrame, target_col: str = "spend"):
        cols = self.num_cols + ["treated"] + self.cat_cols
        self.pipe.fit(df[cols], df[target_col].to_numpy())
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        cols = self.num_cols + ["treated"] + self.cat_cols
        df1 = df[cols].copy()
        df0 = df[cols].copy()
        df1["treated"] = 1
        df0["treated"] = 0
        return self.pipe.predict(df1) - self.pipe.predict(df0)


class TLearnerPipeline:
    def __init__(self, num_cols: list[str], cat_cols: list[str], random_state: int = 42):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.m0 = Pipeline(
            [
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                ("reg", GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=random_state)),
            ]
        )
        self.m1 = Pipeline(
            [
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                ("reg", GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=random_state)),
            ]
        )

    def fit(self, df: pd.DataFrame, target_col: str = "spend"):
        cols = self.num_cols + self.cat_cols
        c_mask = df["treated"] == 0
        t_mask = df["treated"] == 1
        self.m0.fit(df.loc[c_mask, cols], df.loc[c_mask, target_col].to_numpy())
        self.m1.fit(df.loc[t_mask, cols], df.loc[t_mask, target_col].to_numpy())
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        cols = self.num_cols + self.cat_cols
        return self.m1.predict(df[cols]) - self.m0.predict(df[cols])
