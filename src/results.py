"""Results table: every method against the hand count. This is the table the defense is built on."""
import pandas as pd

CELLS = ["bike_dir1", "bike_dir2", "scooter_dir1", "scooter_dir2"]


def error_row(truth, pred):
    """truth/pred: dict cell -> count. Returns per-cell signed error, total abs error, total relative error."""
    row = {c: pred.get(c, 0) - truth[c] for c in CELLS}
    row["abs_err_total"] = sum(abs(v) for v in row.values())
    row["rel_err_%"] = 100 * row["abs_err_total"] / max(1, sum(truth.values()))
    row["net_total_err"] = sum(pred.get(c, 0) for c in CELLS) - sum(truth.values())  # errors can cancel!
    return row


def results_table(truth, methods, extra=None):
    """methods: {name: pred_dict}; extra: {name: dict(time_s=..., cost_usd=...)}"""
    rows = {}
    for name, pred in methods.items():
        rows[name] = {**error_row(truth, pred), **((extra or {}).get(name, {}))}
    return pd.DataFrame(rows).T
