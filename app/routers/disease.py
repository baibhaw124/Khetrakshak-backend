import asyncio
import io
import json
import logging
import os
import uuid
import warnings
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.auth import get_optional_farmer
from app.database import get_db
from app.limiter import limiter
from app.models import Alert, Crop, DiseaseDetection, Farmer, Field
from app.services.gemini_guidance import generate_treatment_guidance
from app.services.product_links import enrich_product_suggestions
from ml.inference.leaf_validator import validate_leaf
from ml.inference.predictor import predict_image
from ml.inference.risk_assessment import assess_risk
from ml.inference.treatment_engine import get_treatment

router = APIRouter(prefix="/disease", tags=["Disease Detection"])

MAX_CONCURRENT_INFERENCE = int(os.getenv("MAX_CONCURRENT_INFERENCE", "2"))
INFERENCE_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)

Image.MAX_IMAGE_PIXELS = 25_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _validate_image_bytes(image_data: bytes) -> str:
    """Verify actual image bytes via Pillow instead of trusting filename/MIME."""
    try:
        with Image.open(io.BytesIO(image_data)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image content. Upload a valid JPG, PNG, or WEBP image.",
                )
            img.verify()
            return img_format
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(
            status_code=400,
            detail="Image resolution exceeds the allowed safety limit.",
        )
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Corrupted or unreadable image file.",
        )


@router.post("/analyze")
@limiter.limit("10/minute")
async def analyze_disease(
    request: Request,
    file: UploadFile = File(...),
    crop_id: int | None = Form(None),
    temperature: float | None = Form(None),
    humidity: float | None = Form(None),
    rain: float | None = Form(None),
    precipitation: float | None = Form(None),
    language: str = Form("en"),
    db: Session = Depends(get_db),
    current_farmer: Farmer | None = Depends(get_optional_farmer),
):
    """Analyze a plant-leaf image and persist the result if the farmer is authenticated."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No image file provided.")

    extension = Path(file.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    # BOLA check: if crop_id is supplied, verify it belongs to the authenticated farmer
    verified_crop_id = None
    if crop_id is not None:
        if not current_farmer:
            raise HTTPException(
                status_code=401,
                detail="Authentication required to link a detection to a crop.",
            )
        owned_crop = (
            db.query(Crop)
            .join(Field, Crop.field_id == Field.id)
            .filter(Crop.id == crop_id, Field.farmer_id == current_farmer.id)
            .first()
        )
        if not owned_crop:
            raise HTTPException(
                status_code=404,
                detail="Crop not found or does not belong to your account.",
            )
        verified_crop_id = owned_crop.id

    image_data = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if not image_data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    await asyncio.to_thread(_validate_image_bytes, image_data)

    temp_dir = Path("ml/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    image_path = temp_dir / f"{uuid.uuid4().hex}{extension}"

    try:
        await asyncio.to_thread(image_path.write_bytes, image_data)

        async with INFERENCE_SEMAPHORE:
            validation = await asyncio.to_thread(validate_leaf, image_path)

            if not validation["is_leaf"]:
                return {
                    "status": "rejected",
                    "reason": "non_leaf",
                    "classification": "non_leaf",
                    "confidence": round(float(validation["confidence"]), 2),
                    "message": "Please upload a clear image of a plant leaf.",
                }

            predictions = await asyncio.to_thread(predict_image, image_path, 1)

        prediction = predictions[0]
        crop = prediction["crop"]
        disease = prediction["disease"]
        confidence = float(prediction["confidence"])

        treatment = get_treatment(crop, disease)

        weather_context = {
            k: v
            for k, v in {
                "temperature": temperature,
                "humidity": humidity,
                "rain": rain,
                "precipitation": precipitation,
            }.items()
            if v is not None
        } or None

        risk_result = assess_risk(
            confidence=confidence,
            disease=disease,
            severity=treatment["severity"],
            weather=weather_context,
        )

        treatment_steps = treatment["recommendations"]
        ai_prevention = treatment["prevention"]
        product_suggestions = []
        ai_caution = ""
        ai_guidance_status = "not_needed"

        normalized_disease = str(disease).strip().lower()
        is_healthy = normalized_disease in {"healthy", "healthy leaf", "healthy plant"}

        if not is_healthy:
            ai_guidance_status = "fallback"
            product_suggestions = [
                {
                    "category": "garden gloves",
                    "purpose": "Protect hands while handling infected leaves.",
                },
                {
                    "category": "pruning shears",
                    "purpose": "Remove severely infected leaves safely.",
                },
                {
                    "category": "debris collection bags",
                    "purpose": "Collect affected plant debris for disposal.",
                },
            ]

            try:
                guidance = await asyncio.to_thread(
                    generate_treatment_guidance,
                    crop=crop,
                    disease=disease,
                    confidence=confidence,
                    severity=treatment["severity"],
                    symptoms=treatment["symptoms"],
                    recommendations=treatment["recommendations"],
                    prevention=treatment["prevention"],
                    language=language,
                )
                treatment_steps = guidance.get("treatment_steps") or treatment["recommendations"]
                ai_prevention = guidance.get("prevention") or treatment["prevention"]
                if guidance.get("product_suggestions"):
                    product_suggestions = guidance["product_suggestions"]
                ai_caution = guidance.get("caution", "")
                ai_guidance_status = "available"
            except Exception:
                logging.exception("Gemini treatment guidance failed")
                ai_caution = (
                    "AI treatment guidance is temporarily unavailable. "
                    "Local recommendations and product search links are provided. "
                    "Consult a local agricultural expert before applying crop-protection products."
                )

        # Persist detection and high-risk alert for authenticated farmers
        detection_id = None
        if current_farmer:
            try:
                detection = DiseaseDetection(
                    farmer_id=current_farmer.id,
                    crop_id=verified_crop_id,
                    crop_name=crop,
                    disease_name=disease,
                    confidence=round(confidence, 2),
                    severity=treatment["severity"],
                    risk_level=risk_result["risk_level"],
                    risk_score=risk_result["risk_score"],
                    weather_applied=risk_result["weather_applied"],
                    ai_guidance_status=ai_guidance_status,
                    recommendation=json.dumps(treatment_steps),
                )
                db.add(detection)
                db.flush()

                if not is_healthy and risk_result["risk_level"] == "High":
                    alert = Alert(
                        farmer_id=current_farmer.id,
                        detection_id=detection.id,
                        title=f"High Risk: {crop} - {disease}",
                        message=risk_result["message"],
                        severity="High",
                    )
                    db.add(alert)

                db.commit()
                db.refresh(detection)
                detection_id = detection.id
            except Exception:
                db.rollback()
                logging.exception("Failed to persist detection record")

        return {
            "status": "success",
            "detection_id": detection_id,
            "persisted": detection_id is not None,
            "classification": "leaf",
            "crop": crop,
            "disease": disease,
            "confidence": round(confidence, 2),
            "prediction_confidence": risk_result["prediction_confidence"],
            "risk": risk_result["risk"],
            "risk_level": risk_result["risk_level"],
            "risk_score": risk_result["risk_score"],
            "weather_applied": risk_result["weather_applied"],
            "uncertainty_flag": risk_result["uncertainty_flag"],
            "message": risk_result["message"],
            "severity": treatment["severity"],
            "symptoms": treatment["symptoms"],
            "recommendations": treatment["recommendations"],
            "prevention": treatment["prevention"],
            "treatment_steps": treatment_steps,
            "ai_prevention": ai_prevention,
            "product_suggestions": enrich_product_suggestions(product_suggestions),
            "ai_caution": ai_caution,
            "ai_guidance_status": ai_guidance_status,
        }

    except HTTPException:
        raise
    except Exception:
        logging.exception("Disease analysis failed")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while analyzing the image.",
        )
    finally:
        if image_path.exists():
            image_path.unlink(missing_ok=True)