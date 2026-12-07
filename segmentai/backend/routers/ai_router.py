import json
from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth import get_current_user
from config import settings
from models import AIInsight, Upload, User, get_db
from services import ai_service
from services.ml_service import predict_segment
from services.serializers import extras_of, serialize_result

router = APIRouter(prefix="/ai", tags=["ai"])


def _load_upload(db: Session, user: User, upload_id: Optional[int]) -> Upload:
    q = db.query(Upload).filter(Upload.user_id == user.id, Upload.status == "done")
    upload = q.filter(Upload.id == upload_id).first() if upload_id else q.order_by(Upload.created_at.desc()).first()
    if not upload or not upload.result:
        raise HTTPException(status_code=404, detail="No completed analysis found. Upload a CSV first.")
    return upload


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    upload_id: Optional[int] = None
    message: str = Field(min_length=1, max_length=1000)
    history: List[ChatMessage] = []


class PredictRequest(BaseModel):
    upload_id: Optional[int] = None
    values: Dict[str, Optional[float]]


@router.get("/status")
def ai_status(_: User = Depends(get_current_user)):
    return {"claude_enabled": ai_service.ai_enabled(),
            "model": settings.ANTHROPIC_MODEL if ai_service.ai_enabled() else None}


@router.post("/insights/{upload_id}")
def get_insights(upload_id: int, refresh: bool = False, db: Session = Depends(get_db),
                 user: User = Depends(get_current_user)):
    upload = _load_upload(db, user, upload_id)
    if upload.insight and not refresh:
        content = json.loads(upload.insight.content_json)
        content["cached"] = True
        content["generated_at"] = upload.insight.created_at.isoformat()
        return content

    ctx = ai_service.build_context(serialize_result(upload))
    content = ai_service.generate_insights(ctx)

    row = upload.insight or AIInsight(upload_id=upload.id)
    row.content_json = json.dumps(content)
    row.source = content.get("source", "rule-based")
    row.created_at = datetime.utcnow()
    db.add(row)
    db.commit()
    content["cached"] = False
    content["generated_at"] = row.created_at.isoformat()
    return content


@router.post("/chat")
def chat(req: ChatRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    upload = _load_upload(db, user, req.upload_id)
    ctx = ai_service.build_context(serialize_result(upload))
    return ai_service.chat(req.message, ctx, [m.model_dump() for m in req.history])


@router.post("/predict")
def predict(req: PredictRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    upload = _load_upload(db, user, req.upload_id)
    extras = extras_of(upload)
    if not extras:
        raise HTTPException(status_code=400, detail="This analysis predates the prediction feature. Re-upload the file.")
    unknown = [k for k in req.values if k not in extras["features"]]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown feature(s): {', '.join(unknown)}")
    return predict_segment(extras, json.loads(upload.result.segments_json), req.values)
