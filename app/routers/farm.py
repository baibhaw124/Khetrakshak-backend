from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field as PydanticField
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import get_current_farmer
from app.database import get_db
from app.models import Alert, Crop, DiseaseDetection, Farmer, Field

router = APIRouter(tags=["Farm & Dashboard"])


# ---- Schemas ----

class FieldCreate(BaseModel):
    field_name: str = PydanticField(..., min_length=2, max_length=100)
    area_acres: float | None = PydanticField(None, gt=0)
    latitude: float | None = PydanticField(None, ge=-90, le=90)
    longitude: float | None = PydanticField(None, ge=-180, le=180)
    soil_type: str | None = PydanticField(None, max_length=50)


class FieldResponse(BaseModel):
    id: int
    field_name: str
    area_acres: float | None
    latitude: float | None
    longitude: float | None
    soil_type: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class CropCreate(BaseModel):
    crop_name: str = PydanticField(..., min_length=2, max_length=100)
    variety: str | None = PydanticField(None, max_length=100)
    sowing_date: str | None = PydanticField(None, max_length=20)
    expected_harvest_date: str | None = PydanticField(None, max_length=20)
    growth_stage: str | None = PydanticField(None, max_length=50)


class CropResponse(BaseModel):
    id: int
    field_id: int
    crop_name: str
    variety: str | None
    sowing_date: str | None
    expected_harvest_date: str | None
    growth_stage: str | None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class DetectionResponse(BaseModel):
    id: int
    crop_id: int | None
    crop_name: str
    disease_name: str
    confidence: float
    severity: str
    risk_level: str
    risk_score: int
    weather_applied: bool
    ai_guidance_status: str
    detected_at: datetime

    model_config = {"from_attributes": True}


class AlertResponse(BaseModel):
    id: int
    detection_id: int | None
    title: str
    message: str
    severity: str
    is_read: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ---- Fields ----

@router.get("/fields", response_model=list[FieldResponse])
def list_fields(
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    return (
        db.query(Field)
        .filter(Field.farmer_id == current_farmer.id)
        .order_by(Field.created_at.desc())
        .all()
    )


@router.post("/fields", response_model=FieldResponse, status_code=status.HTTP_201_CREATED)
def create_field(
    payload: FieldCreate,
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    field = Field(farmer_id=current_farmer.id, **payload.model_dump())
    db.add(field)
    db.commit()
    db.refresh(field)
    return field


# ---- Crops (BOLA-verified via Field ownership) ----

@router.get("/fields/{field_id}/crops", response_model=list[CropResponse])
def list_crops(
    field_id: int,
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    field = (
        db.query(Field)
        .filter(Field.id == field_id, Field.farmer_id == current_farmer.id)
        .first()
    )
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    return (
        db.query(Crop)
        .filter(Crop.field_id == field.id)
        .order_by(Crop.created_at.desc())
        .all()
    )


@router.post(
    "/fields/{field_id}/crops",
    response_model=CropResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_crop(
    field_id: int,
    payload: CropCreate,
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    field = (
        db.query(Field)
        .filter(Field.id == field_id, Field.farmer_id == current_farmer.id)
        .first()
    )
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")

    crop = Crop(field_id=field.id, **payload.model_dump())
    db.add(crop)
    db.commit()
    db.refresh(crop)
    return crop


# ---- Detection History (Paginated) ----

@router.get("/detections", response_model=list[DetectionResponse])
def list_detections(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    return (
        db.query(DiseaseDetection)
        .filter(DiseaseDetection.farmer_id == current_farmer.id)
        .order_by(DiseaseDetection.detected_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


# ---- Alerts ----

@router.get("/alerts", response_model=list[AlertResponse])
def list_alerts(
    unread_only: bool = Query(False),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    query = db.query(Alert).filter(Alert.farmer_id == current_farmer.id)
    if unread_only:
        query = query.filter(Alert.is_read.is_(False))
    return query.order_by(Alert.created_at.desc()).limit(limit).all()


@router.patch("/alerts/{alert_id}/read", response_model=AlertResponse)
def mark_alert_read(
    alert_id: int,
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    alert = (
        db.query(Alert)
        .filter(Alert.id == alert_id, Alert.farmer_id == current_farmer.id)
        .first()
    )
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    alert.is_read = True
    db.commit()
    db.refresh(alert)
    return alert


# ---- Dashboard Summary (Real Scoped Aggregates) ----

@router.get("/dashboard/summary")
def dashboard_summary(
    db: Session = Depends(get_db),
    current_farmer: Farmer = Depends(get_current_farmer),
):
    total_fields = (
        db.query(func.count(Field.id))
        .filter(Field.farmer_id == current_farmer.id)
        .scalar()
        or 0
    )
    total_crops = (
        db.query(func.count(Crop.id))
        .join(Field, Crop.field_id == Field.id)
        .filter(Field.farmer_id == current_farmer.id)
        .scalar()
        or 0
    )
    total_detections = (
        db.query(func.count(DiseaseDetection.id))
        .filter(DiseaseDetection.farmer_id == current_farmer.id)
        .scalar()
        or 0
    )
    high_risk_detections = (
        db.query(func.count(DiseaseDetection.id))
        .filter(
            DiseaseDetection.farmer_id == current_farmer.id,
            DiseaseDetection.risk_level == "High",
        )
        .scalar()
        or 0
    )
    active_alerts = (
        db.query(func.count(Alert.id))
        .filter(Alert.farmer_id == current_farmer.id, Alert.is_read.is_(False))
        .scalar()
        or 0
    )

    return {
        "scope": "farmer",
        "farmer_id": current_farmer.id,
        "as_of": datetime.now(timezone.utc).isoformat(),
        "total_fields": total_fields,
        "total_crops": total_crops,
        "total_detections": total_detections,
        "high_risk_detections": high_risk_detections,
        "active_alerts": active_alerts,
    }