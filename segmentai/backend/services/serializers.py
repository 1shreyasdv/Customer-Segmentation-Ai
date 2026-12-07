"""Turn stored rows into the JSON the API returns."""
import json
from typing import Any, Dict

from models import Upload


def extras_of(upload: Upload) -> Dict[str, Any]:
    return json.loads(upload.extras.extras_json) if upload.extras else {}


def serialize_result(upload: Upload) -> Dict[str, Any]:
    r = upload.result
    extras = extras_of(upload)
    return {
        "upload_id": upload.id,
        "filename": upload.original_filename,
        "analyzed_on": upload.completed_at.strftime("%B %d, %Y") if upload.completed_at else "",
        "total_customers": r.total_customers,
        "optimal_k": r.optimal_k,
        "silhouette": r.silhouette_score,
        "inertia": r.inertia,
        "processing_time": r.processing_time_ms,
        "segments": json.loads(r.segments_json),
        "pca_points": json.loads(r.pca_points_json),
        "elbow_data": json.loads(r.elbow_data_json),
        "feature_importance": json.loads(r.feature_importance_json),
        # fields added by the AI upgrade (empty for analyses made before it)
        "features_used": extras.get("features", []),
        "feature_stats": extras.get("feature_stats", {}),
        "model_comparison": extras.get("model_comparison", []),
        "data_quality": extras.get("data_quality", {}),
        "elbow_k": extras.get("elbow_k"),
        "value_metric": extras.get("value_metric"),
        "pca_variance": extras.get("pca_variance", []),
    }
