# Dynamic Promotional Coupon & Uplift Modeling Platform

End-to-end experimentation, causal inference, vectorized Qini evaluation, HDF5/memmap storage, PySpark ETL, and PyTorch CATE modeling platform.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Build Wheel

```bash
python -m build
```

## Run

```bash
pytest -q
python run_pipeline.py
streamlit run app.py
```
