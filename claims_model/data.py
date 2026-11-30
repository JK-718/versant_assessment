"""Loading, cleaning and de-replicating the sample vision claims data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PATH = Path("files/Sample Dataset v2/Claim Utilization_Sample Claims Dataset.xlsx")

# One physical claim line on one service date. The raw extract repeats each line under every
# ServiceClass tier of its procedure code (a fan-out join) with noise added to the amounts;
# see exploration.ipynb section 10. Service dates are kept as recorded.
LINE_KEY = ["MemberId", "ServiceDateFrom", "ClaimId", "LineNumber", "ProcedureCode"]

SERVICE_CATEGORIES = ["Exam", "Frame", "Lens", "LensOption", "Contacts", "Other"]

# Progressive (no-line multifocal) lenses: a presbyopia marker, strongly age-driven
PROGRESSIVE_CODES = {"V2781", "S0581"}

REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_TO_REGION = {st: region for region, states in REGIONS.items() for st in states.split()}


def load_raw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read the claims sheet exactly as delivered."""
    return pd.read_excel(path, sheet_name="Sample Dataset")


def service_category(code: str) -> str:
    """Map a CPT/HCPCS vision code to a broad service category."""
    code = str(code)
    if code.startswith(("92", "99", "S06")):
        return "Exam"
    if code.startswith("S050"):
        return "Contacts"
    if code.startswith("V20"):
        return "Frame"
    if code.startswith(("V21", "V22", "V23", "V2410", "V2430")):
        return "Lens"
    if code.startswith(("V25", "V26")):
        return "Contacts"
    if code.startswith("V27"):
        return "LensOption"
    return "Other"


def collapse_lines(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates, then collapse tier-replicated rows to one row per physical line.

    Dollar amounts of the copies are averaged (the noise is symmetric around the true value);
    the earliest received/processed dates are kept so features never use information
    later than when the line first became known. ``ServiceClass`` is dropped: the tier label
    is assigned by the join, not by the member, so it carries no information.
    """
    df = raw.drop_duplicates().copy()
    lines = (
        df.groupby(LINE_KEY, as_index=False)
        .agg(
            Charged=("Charged", "mean"),
            PatientLiability=("PatientLiability", "mean"),
            ProviderPay=("ProviderPay", "mean"),
            DateReceived=("DateReceived", "min"),
            DateProcessed=("DateProcessed", "min"),
            SourceType=("SourceType", "first"),
            OfficeName=("OfficeName", "first"),
            State=("State", "first"),
            n_copies=("ProviderPay", "size"),
        )
    )
    lines["ServiceCategory"] = lines["ProcedureCode"].map(service_category)
    lines["is_progressive"] = lines["ProcedureCode"].isin(PROGRESSIVE_CODES)
    return lines


def build_members(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per member with static attributes (constant across rows, except one diabetic flag)."""
    m = raw.groupby("MemberId").agg(
        MemberAge=("MemberAge", "first"),
        AgeBand=("AgeBand", "first"),
        Gender=("Gender", "first"),
        MemberHasDiabetic=("MemberHasDiabetic", lambda s: "Yes" if (s == "Yes").any() else "No"),
        MemberState=("MemberState", "first"),
    )
    m["is_female"] = (m["Gender"] == "F").astype(int)
    m["is_diabetic"] = (m["MemberHasDiabetic"] == "Yes").astype(int)
    m["Region"] = m["MemberState"].map(STATE_TO_REGION).fillna("Other")
    return m


def load_clean(path: str | Path = DEFAULT_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience: return (raw, collapsed lines, members)."""
    raw = load_raw(path)
    return raw, collapse_lines(raw), build_members(raw)
