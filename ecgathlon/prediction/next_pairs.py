"""Identify disjoint age, sex and follow-up matched PTB-XL pairs locally."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def select(metadata_csv, excluded_patients):
    """Exclusions must cover every study, visit and representation used elsewhere."""
    used = set(excluded_patients)
    df = pd.read_csv(metadata_csv, parse_dates=["recording_date"])
    if df.patient_id.isna().any() or df.ecg_id.duplicated().any():
        raise ValueError("Missing patient or duplicated ECG")
    df["sinus"] = df.scp_codes.str.contains(r"'(?:SR|SARRH|STACH|SBRAD)'")
    df["af"] = df.scp_codes.str.contains("'AFIB'")
    df["flutter"] = df.scp_codes.str.contains("'AFLT'")
    df["flag"] = (
        df.report.astype("string")
        .fillna("")
        .str.contains(r"(?i)flimm|flatt|\bvhf\b|fibrillation|\bafib")
    )
    df = df.sort_values(["recording_date", "ecg_id"])
    df["day"] = df.recording_date.dt.floor("D")
    df["dt"] = (df.day - df.groupby("patient_id").day.transform("min")).dt.days
    bad = set(df.query("dt==0 and (af or flutter or flag)").patient_id)
    b = (
        df.drop_duplicates("patient_id")
        .set_index("patient_id")
        .query("18<=age<=89 and sinus and not af and not flutter")
    )
    yr = df.query("1<=dt<=365").drop_duplicates("patient_id").set_index("patient_id")
    b = b[b.index.isin(yr.index) & ~b.index.isin(used | bad)].copy()
    b["days"] = yr.dt
    b["pos"] = yr.af & ~yr.flutter & ~yr.sinus
    b["neg"] = yr.sinus & ~yr.af & ~yr.flutter & ~yr.flag
    b["next"] = yr.ecg_id
    b["both_valid"] = b.validated_by_human & yr.validated_by_human
    b = b.sort_values("ecg_id")
    c = b[b.pos == True]
    r = b[b.neg == True]
    diff = abs(c.age.to_numpy()[:, None] - r.age.to_numpy()[None, :])
    sec = c.sex.to_numpy()[:, None] == r.sex.to_numpy()[None, :]
    lag = abs(np.log(c.days.to_numpy()[:, None] / r.days.to_numpy()[None, :]))
    valid = sec & (diff <= 3) & (lag <= np.log(2) + 1e-10)
    cost = np.where(valid, diff + 2 * lag, 1e6)
    j, k = linear_sum_assignment(cost)
    matches = [(c.iloc[a], r.iloc[b]) for a, b in zip(j, k) if valid[a, b]]
    if not matches:
        raise ValueError("No eligible matched pairs")
    stats = dict(
        candidate_cases=len(c),
        candidate_controls=len(r),
        pairs=len(matches),
        median_age_diff=float(np.median([abs(a.age - b.age) for a, b in matches])),
        max_age_diff=int(max(abs(a.age - b.age) for a, b in matches)),
        days_median_AF=float(np.median([a.days for a, b in matches])),
        days_median_control=float(np.median([b.days for a, b in matches])),
        same_sex=sum(int(a.sex == b.sex) for a, b in matches),
        human_both_times=sum(int(a.both_valid) + int(b.both_valid) for a, b in matches),
    )
    return matches, stats
