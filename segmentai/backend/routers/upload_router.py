import json
import os
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from auth import get_current_user
from config import settings
from models import SegmentExtras, SegmentResult, SessionLocal, Upload, User, get_db
from services.ml_service import run_segmentation
from services.serializers import serialize_result

router = APIRouter(tags=["uploads"])
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)


def process_upload(upload_id: int, file_bytes: bytes, filename: str, features: Optional[list] = None):
    """Background task: run the ML pipeline and store everything it produced."""
    db = SessionLocal()
    try:
        upload = db.query(Upload).filter(Upload.id == upload_id).first()
        if not upload:
            return
        try:
            upload.status = "processing"
            db.commit()

            data = run_segmentation(file_bytes, filename, features)

            db.add(SegmentResult(
                upload_id=upload_id,
                total_customers=data["total_customers"],
                optimal_k=data["optimal_k"],
                silhouette_score=data["silhouette"],
                inertia=data["inertia"],
                processing_time_ms=data["processing_time"],
                segments_json=json.dumps(data["segments"]),
                pca_points_json=json.dumps(data["pca_points"]),
                elbow_data_json=json.dumps(data["elbow_data"]),
                feature_importance_json=json.dumps(data["feature_importance"]),
            ))
            db.add(SegmentExtras(upload_id=upload_id, extras_json=json.dumps(data["extras"])))
            upload.status = "done"
            upload.completed_at = datetime.utcnow()
            upload.row_count = data["total_customers"]
            db.commit()
        except Exception as exc:
            db.rollback()
            upload = db.query(Upload).filter(Upload.id == upload_id).first()
            upload.status = "failed"
            upload.error_message = str(exc)
            db.commit()
    finally:
        db.close()


@router.post("/upload")
async def upload_csv(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    features: Optional[str] = Form(None, description="Optional comma-separated column names to cluster on"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")

    file_bytes = await file.read()
    if len(file_bytes) > settings.MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    safe_name = f"{current_user.id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{os.path.basename(file.filename)}"
    with open(os.path.join(settings.UPLOAD_DIR, safe_name), "wb") as f:
        f.write(file_bytes)

    upload = Upload(
        user_id=current_user.id, filename=safe_name, original_filename=file.filename,
        file_size=len(file_bytes), status="pending",
    )
    db.add(upload)
    db.commit()
    db.refresh(upload)

    chosen = [c.strip() for c in features.split(",") if c.strip()] if features else None
    background_tasks.add_task(process_upload, upload.id, file_bytes, file.filename, chosen)
    return {"upload_id": upload.id, "status": "processing", "message": "File uploaded, ML pipeline running..."}


@router.get("/uploads/status/{upload_id}")
def get_upload_status(upload_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    upload = db.query(Upload).filter(Upload.id == upload_id, Upload.user_id == current_user.id).first()
    if not upload:
        raise HTTPException(status_code=404, detail="Upload not found")
    return {"id": upload.id, "status": upload.status, "filename": upload.original_filename, "error": upload.error_message}


@router.get("/results/latest")
def get_latest_result(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    upload = (
        db.query(Upload)
        .filter(Upload.user_id == current_user.id, Upload.status == "done")
        .order_by(Upload.created_at.desc())
        .first()
    )
    if not upload or not upload.result:
        return None
    return serialize_result(upload)


@router.get("/results/history")
def get_history(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    uploads = (
        db.query(Upload).filter(Upload.user_id == current_user.id)
        .order_by(Upload.created_at.desc()).limit(20).all()
    )
    return [
        {
            "id": u.id, "filename": u.original_filename, "status": u.status, "file_size": u.file_size,
            "row_count": u.row_count, "created_at": u.created_at.isoformat(),
            "silhouette": u.result.silhouette_score if u.result else None,
            "optimal_k": u.result.optimal_k if u.result else None,
        }
        for u in uploads
    ]


@router.get("/results/{upload_id}")
def get_result_by_id(upload_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    upload = db.query(Upload).filter(Upload.id == upload_id, Upload.user_id == current_user.id).first()
    if not upload:
        raise HTTPException(status_code=404, detail="Not found")
    if not upload.result:
        raise HTTPException(status_code=404, detail="No result yet")
    return serialize_result(upload)
