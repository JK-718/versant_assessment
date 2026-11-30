"""Point-in-time member snapshots for forward-looking utilization prediction.

For a cutoff date ``t`` and horizon ``h`` days:

* **Population**: members with at least one claim line *processed* before ``t``
  (members the plan already knows about).
* **Features**: computed only from lines processed before ``t`` -- what an analyst
  could actually see on that date -- and only from the *member* and the member's own
  claims history.
* **Targets**: utilization with service dates in ``[t, t + h)``.

Deliberately excluded: provider office, submission channel, provider state, processing
lags and anything built on ``ClaimId`` spanning several dates. Office and channel are not
known before care happens (they are part of the outcome), channel is a processing
attribute rather than a cost driver, and ClaimId-based counts read the data generator's
date shifts rather than member behavior.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from .data import REGIONS, SERVICE_CATEGORIES

VISIT_KEY = ["MemberId", "ServiceDateFrom"]
MATERIALS = ["Frame", "Lens", "LensOption", "Contacts"]

# ---------------------------------------------------------------- feature sets
DEMOGRAPHIC_FEATURES = (
    ["MemberAge", "age_40_plus", "is_female", "is_diabetic"]
    + [f"region_{r.lower()}" for r in REGIONS]
)

HISTORY_FEATURES = [
    # volume, spend and recency
    "hist_visits", "hist_lines", "hist_pay", "hist_pay_per_visit", "hist_max_visit_pay",
    "days_since_first_visit", "days_since_last_visit", "mean_gap_days",
    "visits_last_30d", "pay_last_30d", "seen_last_30d", "hist_visits_ge3",
    "last_visit_pay", "last_visit_lines",
    # what the member has used so far
    *[f"ever_{c.lower()}" for c in SERVICE_CATEGORIES], "ever_progressive",
    "exam_no_materials",
    *[f"last_has_{c.lower()}" for c in SERVICE_CATEGORIES],
    *[f"share_pay_{c.lower()}" for c in SERVICE_CATEGORIES],
]

FEATURE_SETS = {
    "Demographics only": DEMOGRAPHIC_FEATURES,
    "Demographics + history": DEMOGRAPHIC_FEATURES + HISTORY_FEATURES,
}

TARGETS = ["y_any", "y_pay", "y_visits"]
ID_COLS = ["MemberId", "cutoff"]


# ---------------------------------------------------------------- builders
def _visits(lines: pd.DataFrame) -> pd.DataFrame:
    """Aggregate claim lines to member service dates."""
    cat_pay = (
        lines.pivot_table(index=VISIT_KEY, columns="ServiceCategory", values="ProviderPay",
                          aggfunc="sum", fill_value=0)
        .reindex(columns=SERVICE_CATEGORIES, fill_value=0)
        .add_prefix("pay_")
    )
    v = lines.groupby(VISIT_KEY).agg(
        pay=("ProviderPay", "sum"),
        n_lines=("ProviderPay", "size"),
        progressive=("is_progressive", "any"),
    )
    return v.join(cat_pay).reset_index().sort_values(VISIT_KEY)


def _demographics(members: pd.DataFrame) -> pd.DataFrame:
    d = members[["MemberAge", "is_female", "is_diabetic"]].copy()
    d["age_40_plus"] = (d["MemberAge"] >= 40).astype(int)  # presbyopia onset
    for r in REGIONS:
        d[f"region_{r.lower()}"] = (members["Region"] == r).astype(int)
    return d


def _history(hist: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    v = _visits(hist)
    g = v.groupby("MemberId")
    days_since = (cutoff - v["ServiceDateFrom"]).dt.days
    by_member = v["MemberId"]

    f = pd.DataFrame({
        "hist_visits": g.size(),
        "hist_lines": g["n_lines"].sum(),
        "hist_pay": g["pay"].sum(),
        "hist_max_visit_pay": g["pay"].max(),
        "days_since_first_visit": days_since.groupby(by_member).max(),
        "days_since_last_visit": days_since.groupby(by_member).min(),
        "visits_last_30d": (days_since <= 30).groupby(by_member).sum(),
        "pay_last_30d": v["pay"].where(days_since <= 30, 0).groupby(by_member).sum(),
        "ever_progressive": g["progressive"].any().astype(int),
    })
    f["hist_pay_per_visit"] = f["hist_pay"] / f["hist_visits"]
    f["mean_gap_days"] = g["ServiceDateFrom"].diff().dt.days.groupby(by_member).mean().reindex(f.index).fillna(0)
    f["seen_last_30d"] = (f["days_since_last_visit"] <= 30).astype(int)
    f["hist_visits_ge3"] = (f["hist_visits"] >= 3).astype(int)

    # Services used so far
    cat_tot = g[[f"pay_{c}" for c in SERVICE_CATEGORIES]].sum()
    for c in SERVICE_CATEGORIES:
        f[f"ever_{c.lower()}"] = (cat_tot[f"pay_{c}"] > 0).astype(int)
        f[f"share_pay_{c.lower()}"] = cat_tot[f"pay_{c}"] / f["hist_pay"]
    f["exam_no_materials"] = (
        (f["ever_exam"] == 1) & (f[[f"ever_{c.lower()}" for c in MATERIALS]].sum(axis=1) == 0)
    ).astype(int)

    # Most recent visit
    last = g.tail(1).set_index("MemberId")
    f["last_visit_pay"] = last["pay"]
    f["last_visit_lines"] = last["n_lines"]
    for c in SERVICE_CATEGORIES:
        f[f"last_has_{c.lower()}"] = (last[f"pay_{c}"] > 0).astype(int)
    return f


def _targets(lines: pd.DataFrame, cutoff: pd.Timestamp, horizon_days: int) -> pd.DataFrame:
    end = cutoff + pd.Timedelta(days=horizon_days)
    fut = lines[(lines["ServiceDateFrom"] >= cutoff) & (lines["ServiceDateFrom"] < end)]
    return fut.groupby("MemberId").agg(
        y_pay=("ProviderPay", "sum"),
        y_visits=("ServiceDateFrom", "nunique"),
    )


def make_snapshot(lines: pd.DataFrame, members: pd.DataFrame, cutoff: str | pd.Timestamp,
                  horizon_days: int = 30) -> pd.DataFrame:
    """Features as of ``cutoff`` plus targets over the following ``horizon_days``."""
    cutoff = pd.Timestamp(cutoff)
    hist = lines[(lines["DateProcessed"] < cutoff) & (lines["ServiceDateFrom"] < cutoff)]
    X = _history(hist, cutoff)
    X = _demographics(members).loc[X.index].join(X)
    y = _targets(lines, cutoff, horizon_days).reindex(X.index).fillna(0)
    out = X.join(y)
    out["y_any"] = (out["y_visits"] > 0).astype(int)
    out.insert(0, "cutoff", cutoff)
    return out.rename_axis("MemberId").reset_index()


def build_snapshots(lines: pd.DataFrame, members: pd.DataFrame, cutoffs: Iterable,
                    horizon_days: int = 30) -> pd.DataFrame:
    return pd.concat(
        [make_snapshot(lines, members, c, horizon_days) for c in cutoffs], ignore_index=True
    )


def feature_columns(feature_set: str = "Demographics + history") -> list[str]:
    return list(FEATURE_SETS[feature_set])
