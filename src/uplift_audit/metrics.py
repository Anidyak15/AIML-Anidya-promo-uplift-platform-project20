import numpy as np
from numba import float64, vectorize
from numpy.lib.stride_tricks import sliding_window_view

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


@vectorize([float64(float64, float64, float64)], nopython=True)
def net_incremental_value(uplift, margin_rate, coupon_cost):
    return uplift * margin_rate - coupon_cost


def compute_qini_curve(
    y: np.ndarray,
    treated: np.ndarray,
    uplift_scores: np.ndarray,
) -> dict[str, np.ndarray | float]:
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    t_arr = np.ascontiguousarray(treated, dtype=np.float64)
    s_arr = np.ascontiguousarray(uplift_scores, dtype=np.float64)

    order = np.argsort(-s_arr)
    y_s = y_arr[order]
    t_s = t_arr[order]
    c_s = 1.0 - t_s

    cum_t = np.add.accumulate(t_s)
    cum_c = np.add.accumulate(c_s)
    cum_yt = np.add.accumulate(y_s * t_s)
    cum_yc = np.add.accumulate(y_s * c_s)

    scale = np.where(cum_c > 0.0, cum_t / cum_c, 0.0)
    qini = cum_yt - cum_yc * scale

    n = len(y_arr)
    frac = np.arange(1, n + 1, dtype=np.float64) / n
    random_curve = frac * qini[-1]

    qini_area = float(_trapezoid(qini, frac))
    random_area = float(_trapezoid(random_curve, frac))
    qini_coeff = qini_area - random_area

    return {
        "fraction": frac,
        "qini": qini,
        "random": random_curve,
        "qini_coeff": qini_coeff,
    }


def decile_uplift_reduceat(
    y: np.ndarray,
    treated: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 10,
) -> dict[str, np.ndarray]:
    order = np.argsort(-uplift_scores)
    y_s = np.ascontiguousarray(y[order], dtype=np.float64)
    t_s = np.ascontiguousarray(treated[order], dtype=np.float64)
    c_s = 1.0 - t_s

    n = len(y_s)
    edges = np.linspace(0, n, n_bins + 1, dtype=np.int64)[:-1]

    t_cnt = np.add.reduceat(t_s, edges)
    c_cnt = np.add.reduceat(c_s, edges)
    yt_sum = np.add.reduceat(y_s * t_s, edges)
    yc_sum = np.add.reduceat(y_s * c_s, edges)

    mean_t = np.where(t_cnt > 0, yt_sum / t_cnt, 0.0)
    mean_c = np.where(c_cnt > 0, yc_sum / c_cnt, 0.0)
    uplift = mean_t - mean_c

    return {
        "decile": np.arange(1, n_bins + 1),
        "treated_mean": mean_t,
        "control_mean": mean_c,
        "uplift": uplift,
    }


def rolling_uplift_view(uplift_scores: np.ndarray, window: int = 250) -> np.ndarray:
    ordered = np.sort(np.ascontiguousarray(uplift_scores, dtype=np.float64))[::-1]
    if len(ordered) < window:
        return ordered
    windows = sliding_window_view(ordered, window_shape=window)
    return windows.mean(axis=1)
