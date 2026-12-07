"""SegmentAI machine-learning pipeline.

CSV -> feature detection -> scaling -> choose K (silhouette + elbow) -> K-Means
     -> compare with other algorithms -> profile and name segments from the data
     -> PCA for plotting -> persistable model details for later predictions.
"""
import io
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MAX_FEATURES = 12
MAX_PCA_POINTS = 2000
SILHOUETTE_SAMPLE = 5000
HIERARCHICAL_MAX_ROWS = 3000  # Ward linkage needs O(n^2) memory

PALETTE = ["#6366f1", "#22d3ee", "#f59e0b", "#10b981", "#ef4444", "#ec4899", "#8b5cf6", "#14b8a6"]

# Segment "types" are decided from the data (see _segment_key), never from the cluster number.
SEGMENT_STYLES = {
    "premium": ("Premium Customers", "👑", "#6366f1",
                "Exclusive VIP programs, early access and personalised offers"),
    "untapped": ("Untapped High Earners", "💎", "#10b981",
                 "Premium product showcases and personalised outreach to convert their purchasing power"),
    "enthusiast": ("Enthusiastic Spenders", "🛍️", "#ec4899",
                   "Loyalty points, bundles and instalment offers that reward frequent buying"),
    "budget": ("Budget Conscious", "💡", "#f59e0b",
               "Flash sales, bundles and discount-led messaging"),
    "active": ("Active Buyers", "🚀", "#22d3ee",
               "Cross-sell campaigns and loyalty rewards to grow basket size"),
    "dormant": ("Low Engagement", "⚠️", "#ef4444",
                "Win-back campaigns, re-engagement emails and targeted incentives"),
    "mainstream": ("Mainstream Shoppers", "📊", "#8b5cf6",
                   "Steady engagement campaigns and seasonal promotions"),
    "generic": ("Segment", "🔹", "#14b8a6", "Targeted campaigns based on the traits listed for this segment"),
}


# ───────────────────────────── feature detection ─────────────────────────────

def column_role(col: str) -> str:
    """Guess what a column means from its name: income, age, spend (behaviour) or other."""
    c = col.lower()
    if any(k in c for k in ("income", "salary", "wage")):
        return "income"
    if re.search(r"(^|[^a-z])age($|[^a-z])", c):
        return "age"
    if any(k in c for k in ("spend", "score", "amount", "purchase", "order", "frequency",
                            "monetary", "sales", "revenue", "visit", "basket")):
        return "spend"
    return "other"


def _is_id_like(df: pd.DataFrame, col: str) -> bool:
    name = col.lower().strip()
    if re.search(r"(^|[_\s\-])id$", name) or name in ("id", "index", "unnamed: 0") or col.endswith(("ID", "Id")):
        return True
    s = df[col].dropna()
    return bool(len(s) > 10 and pd.api.types.is_integer_dtype(df[col]) and s.is_unique and s.is_monotonic_increasing)


def detect_features(df: pd.DataFrame, requested: Optional[List[str]] = None) -> Tuple[List[str], List[Dict[str, str]]]:
    """Pick numeric behavioural columns. Returns (features, excluded-with-reasons)."""
    excluded: List[Dict[str, str]] = []
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    candidates: List[str] = []
    for c in numeric:
        if _is_id_like(df, c):
            excluded.append({"column": c, "reason": "looks like an identifier"})
        elif df[c].isna().mean() > 0.5:
            excluded.append({"column": c, "reason": "more than 50% missing"})
        elif df[c].nunique(dropna=True) < 2:
            excluded.append({"column": c, "reason": "constant column"})
        else:
            candidates.append(c)
    for c in df.columns:
        if c not in numeric:
            excluded.append({"column": c, "reason": "not numeric"})

    if requested:
        chosen = [c for c in requested if c in candidates]
        if len(chosen) >= 2:
            excluded += [{"column": c, "reason": "not selected"} for c in candidates if c not in chosen]
            return chosen[:MAX_FEATURES], excluded

    if len(candidates) > MAX_FEATURES:
        excluded += [{"column": c, "reason": f"feature limit ({MAX_FEATURES})"} for c in candidates[MAX_FEATURES:]]
        candidates = candidates[:MAX_FEATURES]
    return candidates, excluded


# ───────────────────────────── choosing K ─────────────────────────────

def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    sample = SILHOUETTE_SAMPLE if len(X) > SILHOUETTE_SAMPLE else None
    return float(silhouette_score(X, labels, sample_size=sample, random_state=RANDOM_STATE))


def _elbow_k(rows: List[Dict[str, float]]) -> int:
    """Elbow via the 'distance to the line joining the end points' method."""
    if len(rows) < 3:
        return int(rows[0]["k"])
    ks = np.array([r["k"] for r in rows], dtype=float)
    inertia = np.array([r["inertia"] for r in rows], dtype=float)
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min() + 1e-12)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    d = p2 - p1
    dist = np.abs(d[0] * (y - p1[1]) - d[1] * (x - p1[0])) / (np.hypot(*d) + 1e-12)
    return int(ks[int(np.argmax(dist))])


def find_optimal_k(X: np.ndarray, max_k: int) -> Tuple[int, int, List[Dict[str, float]]]:
    """Return (chosen K, elbow K, per-K metrics).

    K is chosen by the highest silhouette score among K >= 3 (two segments are rarely
    useful for marketing). The elbow K is reported alongside for comparison.
    """
    rows = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 2),
                     "silhouette": round(_silhouette(X, km.labels_), 4)})
    min_k = 3 if max_k >= 3 else 2
    eligible = [r for r in rows if r["k"] >= min_k] or rows
    best = int(max(eligible, key=lambda r: r["silhouette"])["k"])
    return best, _elbow_k(rows), rows


# ───────────────────────────── algorithm comparison ─────────────────────────────

def compare_algorithms(X: np.ndarray, k: int) -> List[Dict[str, Any]]:
    models = {
        "K-Means": KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10),
        "Gaussian Mixture": GaussianMixture(n_components=k, random_state=RANDOM_STATE, n_init=3),
    }
    if len(X) <= HIERARCHICAL_MAX_ROWS:
        models["Hierarchical (Ward)"] = AgglomerativeClustering(n_clusters=k, linkage="ward")

    out = []
    for name, model in models.items():
        t0 = time.time()
        labels = model.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        out.append({
            "algorithm": name,
            "silhouette": round(_silhouette(X, labels), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 1),
            "time_ms": int((time.time() - t0) * 1000),
        })
    if out:
        best = max(out, key=lambda r: r["silhouette"])["algorithm"]
        for r in out:
            r["best"] = r["algorithm"] == best
    return out


# ───────────────────────────── profiling & naming ─────────────────────────────

def _avg(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def _segment_key(z: Dict[str, float], roles: Dict[str, str]) -> Tuple[str, Optional[str]]:
    """Decide the segment type from how far the cluster sits from the overall average (z-scores)."""
    inc = _avg([z[c] for c in z if roles[c] == "income"])
    sp = _avg([z[c] for c in z if roles[c] == "spend"])
    hi, lo = 0.4, -0.4
    if inc is not None and sp is not None:
        if inc > hi and sp > hi: return "premium", None
        if inc > hi and sp < lo: return "untapped", None
        if inc < lo and sp > hi: return "enthusiast", None
        if inc < lo and sp < lo: return "budget", None
        if sp > hi: return "active", None
        if sp < lo: return "dormant", None
        return "mainstream", None
    if sp is not None:
        return ("active" if sp > hi else "dormant" if sp < lo else "mainstream"), None
    col = max(z, key=lambda c: abs(z[c]))
    label = f"{'High' if z[col] >= 0 else 'Low'} {col.replace('_', ' ')}"
    return "generic", label


def _traits(z: Dict[str, float]) -> List[str]:
    notable = sorted((c for c in z if abs(z[c]) >= 0.5), key=lambda c: -abs(z[c]))[:3]
    if not notable:
        return ["Close to the overall average on every feature"]
    return [f"{'Higher' if z[c] > 0 else 'Lower'} {c.replace('_', ' ')} ({z[c]:+.1f}σ)" for c in notable]


def build_segments(X: pd.DataFrame, labels: np.ndarray, features: List[str]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    n = len(X)
    roles = {c: column_role(c) for c in features}
    overall_mean = X.mean()
    overall_std = X.std(ddof=0).replace(0, 1)

    # column used to estimate each segment's share of customer value
    value_col = None
    for key in ("amount", "monetary", "revenue", "sales", "spend", "order", "purchase"):
        value_col = next((c for c in features if key in c.lower()), None)
        if value_col:
            break
    total_value = float(X[value_col].sum()) if value_col else 0.0

    segs: List[Dict[str, Any]] = []
    for k in sorted(set(int(v) for v in labels)):
        mask = labels == k
        sub = X[mask]
        z = ((sub.mean() - overall_mean) / overall_std).round(2).to_dict()
        key, custom_name = _segment_key(z, roles)
        name, icon, color, strategy = SEGMENT_STYLES[key]
        segs.append({
            "id": k, "key": key, "name": custom_name or name, "icon": icon, "color": color,
            "count": int(mask.sum()), "percentage": round(int(mask.sum()) / n * 100, 1),
            "strategy": strategy, "avg_features": sub.mean().round(2).to_dict(),
            "profile": z, "traits": _traits(z),
            "value_share": round(float(sub[value_col].sum()) / total_value * 100, 1) if value_col and total_value else None,
        })

    # make duplicate names unique (e.g. two "Active Buyers" clusters)
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for s in segs:
        by_name.setdefault(s["name"], []).append(s)
    age_cols = [c for c in features if roles[c] == "age"]
    for group in by_name.values():
        if len(group) < 2:
            continue
        if len(group) == 2 and age_cols:
            group.sort(key=lambda s: np.mean([s["profile"][c] for c in age_cols]))
            suffixes = [" (Younger)", " (Older)"]
        else:
            group.sort(key=lambda s: -s["count"])
            suffixes = [f" {chr(65 + j)}" for j in range(len(group))]
        for s, suf in zip(group, suffixes):
            s["name"] += suf

    # unique colours so charts stay readable
    used: set = set()
    for s in segs:
        if s["color"] in used:
            s["color"] = next((c for c in PALETTE if c not in used), "#8b5cf6")
        used.add(s["color"])

    # priority = commercial weight (share of value if known, else share of customers)
    ranked = sorted(segs, key=lambda s: -(s["value_share"] if s["value_share"] is not None else s["percentage"]))
    for rank, s in enumerate(ranked):
        s["priority"] = "High" if rank == 0 else "Medium" if rank == 1 else "Normal"

    segs.sort(key=lambda s: -(s["value_share"] if s["value_share"] is not None else s["percentage"]))
    return segs, value_col


def separation_importance(Xs: np.ndarray, labels: np.ndarray, features: List[str]) -> List[Dict[str, Any]]:
    """How strongly each feature separates the clusters (between-cluster variance / total variance)."""
    grand = Xs.mean(axis=0)
    ss_total = ((Xs - grand) ** 2).sum(axis=0)
    ss_between = np.zeros(Xs.shape[1])
    for k in np.unique(labels):
        m = labels == k
        ss_between += m.sum() * (Xs[m].mean(axis=0) - grand) ** 2
    eta = ss_between / np.where(ss_total == 0, 1, ss_total)
    total = float(eta.sum()) or 1.0
    rows = [{"feature": f, "importance": round(float(e) / total, 4), "eta_squared": round(float(e), 4)}
            for f, e in zip(features, eta)]
    return sorted(rows, key=lambda r: -r["importance"])


# ───────────────────────────── main pipeline ─────────────────────────────

def _read_csv(file_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise ValueError(f"Could not read the CSV file: {exc}")
    raise ValueError("Could not decode the CSV file.")


def run_segmentation(file_bytes: bytes, filename: str, requested_features: Optional[List[str]] = None) -> Dict[str, Any]:
    start = time.time()
    df = _read_csv(file_bytes)
    df.columns = [str(c).strip() for c in df.columns]
    n = len(df)
    if n < 5:
        raise ValueError("CSV must have at least 5 rows for clustering.")

    features, excluded = detect_features(df, requested_features)
    if len(features) < 2:
        raise ValueError("CSV must have at least 2 usable numeric columns for segmentation.")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    missing = int(X.isna().sum().sum())
    X = X.fillna(X.median())

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    max_k = max(2, min(8, n // 5))
    optimal_k, elbow_k, elbow_data = find_optimal_k(Xs, max_k)

    km = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10).fit(Xs)
    labels = km.labels_
    sil = _silhouette(Xs, labels)

    comparison = compare_algorithms(Xs, optimal_k)
    segments, value_col = build_segments(X, labels, features)
    importance = separation_importance(Xs, labels, features)

    pca = PCA(n_components=min(2, Xs.shape[1]), random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    idx = np.arange(n)
    if n > MAX_PCA_POINTS:
        idx = np.random.RandomState(RANDOM_STATE).choice(n, MAX_PCA_POINTS, replace=False)
    pca_points = [{"x": round(float(coords[i, 0]), 4),
                   "y": round(float(coords[i, 1]), 4) if coords.shape[1] == 2 else 0.0,
                   "cluster": int(labels[i])} for i in idx]

    extras = {
        "features": features,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "centroids": km.cluster_centers_.tolist(),
        "model_comparison": comparison,
        "elbow_k": elbow_k,
        "pca_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "value_metric": value_col,
        "feature_stats": {f: {"min": round(float(X[f].min()), 2), "max": round(float(X[f].max()), 2),
                              "mean": round(float(X[f].mean()), 2)} for f in features},
        "data_quality": {"rows": n, "columns": len(df.columns), "missing_cells_filled": missing,
                         "duplicate_rows": int(df.duplicated().sum()), "excluded_columns": excluded},
    }

    return {
        "total_customers": n,
        "optimal_k": optimal_k,
        "silhouette": round(sil, 4),
        "inertia": round(float(km.inertia_), 2),
        "processing_time": int((time.time() - start) * 1000),
        "filename": filename,
        "features_used": features,
        "segments": segments,
        "pca_points": pca_points,
        "elbow_data": elbow_data,
        "feature_importance": importance,
        "extras": extras,
    }


# ───────────────────────────── prediction ─────────────────────────────

def predict_segment(extras: Dict[str, Any], segments: List[Dict[str, Any]], values: Dict[str, float]) -> Dict[str, Any]:
    """Assign a new customer to the nearest stored K-Means centroid."""
    feats = extras["features"]
    mean = np.array(extras["scaler_mean"])
    scale = np.array(extras["scaler_scale"])
    centroids = np.array(extras["centroids"])

    raw = np.array([float(values[f]) if values.get(f) is not None else mean[i] for i, f in enumerate(feats)])
    z = (raw - mean) / np.where(scale == 0, 1, scale)
    dist = np.linalg.norm(centroids - z, axis=1)
    weights = 1.0 / (dist + 1e-6)
    share = weights / weights.sum()

    by_id = {s["id"]: s for s in segments}
    ranking = sorted(
        ({"segment_id": i, "name": by_id[i]["name"], "color": by_id[i]["color"], "icon": by_id[i]["icon"],
          "confidence": round(float(share[i]), 3), "distance": round(float(dist[i]), 3)} for i in range(len(centroids))),
        key=lambda r: -r["confidence"],
    )
    best = by_id[ranking[0]["segment_id"]]
    return {"segment": {"id": best["id"], "name": best["name"], "color": best["color"], "icon": best["icon"],
                        "strategy": best["strategy"], "traits": best["traits"]},
            "confidence": ranking[0]["confidence"], "ranking": ranking,
            "used_defaults": [f for f in feats if values.get(f) is None]}
