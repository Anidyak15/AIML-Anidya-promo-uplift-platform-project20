from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numba import njit, prange


EXPOSURE_DTYPE = np.dtype(
    [
        ("user_id", np.int64),
        ("treated", np.int8),
        ("segment_code", np.int8),
        ("discount_pct", np.float32),
        ("spend", np.float32),
        ("net_margin", np.float32),
    ]
)

SEGMENT_MAP = {"high_value": 0, "regular": 1, "price_sensitive": 2}


def to_structured_exposures(df: pd.DataFrame) -> np.ndarray:
    arr = np.empty(len(df), dtype=EXPOSURE_DTYPE)
    arr["user_id"] = df["user_id"].to_numpy(dtype=np.int64)
    arr["treated"] = df["treated"].to_numpy(dtype=np.int8)
    arr["segment_code"] = df["segment"].map(SEGMENT_MAP).fillna(-1).to_numpy(dtype=np.int8)
    arr["discount_pct"] = df["discount_pct"].to_numpy(dtype=np.float32)
    arr["spend"] = df["spend"].to_numpy(dtype=np.float32)
    arr["net_margin"] = df["net_margin"].to_numpy(dtype=np.float32)
    return arr


def save_exposures_hdf5(df: pd.DataFrame, filepath: str | Path, dataset_name: str = "exposures") -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    structured = to_structured_exposures(df)
    with h5py.File(path, "w") as hf:
        hf.create_dataset(dataset_name, data=structured, compression="gzip", compression_opts=4)
    return path


def load_exposures_hdf5(filepath: str | Path, dataset_name: str = "exposures") -> np.ndarray:
    with h5py.File(filepath, "r") as hf:
        return hf[dataset_name][:]


def write_memmap_scores(scores: np.ndarray, filepath: str | Path) -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(scores, dtype=np.float32)
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    return path


def read_memmap_scores(filepath: str | Path, length: int) -> np.memmap:
    return np.memmap(filepath, dtype=np.float32, mode="r", shape=(length,))


@njit(parallel=True)
def bootstrap_uplift_ci(y: np.ndarray, treated: np.ndarray, n_boot: int = 500) -> np.ndarray:
    n = y.shape[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in prange(n_boot):
        yt_sum = 0.0
        yc_sum = 0.0
        t_cnt = 0
        c_cnt = 0
        for _ in range(n):
            idx = np.random.randint(0, n)
            if treated[idx] == 1:
                yt_sum += y[idx]
                t_cnt += 1
            else:
                yc_sum += y[idx]
                c_cnt += 1
        m1 = yt_sum / t_cnt if t_cnt > 0 else 0.0
        m0 = yc_sum / c_cnt if c_cnt > 0 else 0.0
        diffs[b] = m1 - m0
    return diffs


def segment_bootstrap_summary(df: pd.DataFrame, n_boot: int = 400) -> pd.DataFrame:
    rows = []
    for seg, grp in df.groupby("segment"):
        y = grp["spend"].to_numpy(dtype=np.float64)
        t = grp["treated"].to_numpy(dtype=np.int8)
        boots = bootstrap_uplift_ci(y, t, n_boot=n_boot)
        rows.append(
            {
                "segment": seg,
                "ate": float(np.mean(boots)),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def plot_uplift_diagnostics(
    qini_dict: dict,
    decile_dict: dict,
    seg_ci_df: pd.DataFrame,
    save_path: str | Path | None = None,
):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    step = max(1, len(qini_dict["fraction"]) // 400)
    axes[0].plot(qini_dict["fraction"][::step], qini_dict["qini"][::step], label="Model Qini", lw=2)
    axes[0].plot(qini_dict["fraction"][::step], qini_dict["random"][::step], "--", label="Random", color="gray")
    axes[0].set_title(f"Qini Gain Curve (AUUC={qini_dict['qini_coeff']:.1f})")
    axes[0].set_xlabel("Targeted Population Fraction")
    axes[0].set_ylabel("Cumulative Incremental Spend")
    axes[0].legend()

    sns.barplot(x=decile_dict["decile"], y=decile_dict["uplift"], ax=axes[1], color="#2b6cb0")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_title("Decile Uplift (reduceat)")
    axes[1].set_xlabel("Score Decile (1 = Highest)")
    axes[1].set_ylabel("Mean Treatment Effect")

    x_pos = np.arange(len(seg_ci_df))
    err_low = seg_ci_df["ate"] - seg_ci_df["ci_low"]
    err_high = seg_ci_df["ci_high"] - seg_ci_df["ate"]
    axes[2].bar(x_pos, seg_ci_df["ate"], yerr=[err_low, err_high], capsize=5, color="#2f855a")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(seg_ci_df["segment"])
    axes[2].set_title("Segment ATE with 95% Bootstrap CI")
    axes[2].set_ylabel("Incremental Spend")

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
