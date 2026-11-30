from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class Farmer(Base):
    __tablename__ = "farmers"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    phone = Column(String(15), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    village = Column(String(100), nullable=True)
    district = Column(String(100), nullable=True)
    state = Column(String(100), nullable=True)
    preferred_language = Column(String(30), default="Hindi")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    fields = relationship("Field", back_populates="farmer", cascade="all, delete-orphan")
    detections = relationship("DiseaseDetection", back_populates="farmer", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="farmer", cascade="all, delete-orphan")


class Field(Base):
    __tablename__ = "fields"

    id = Column(Integer, primary_key=True, index=True)
    farmer_id = Column(Integer, ForeignKey("farmers.id", ondelete="CASCADE"), index=True, nullable=False)
    field_name = Column(String(100), nullable=False)
    area_acres = Column(Float, nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    soil_type = Column(String(50), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    farmer = relationship("Farmer", back_populates="fields")
    crops = relationship("Crop", back_populates="field", cascade="all, delete-orphan")


class Crop(Base):
    __tablename__ = "crops"

    id = Column(Integer, primary_key=True, index=True)
    field_id = Column(Integer, ForeignKey("fields.id", ondelete="CASCADE"), index=True, nullable=False)
    crop_name = Column(String(100), nullable=False)
    variety = Column(String(100), nullable=True)
    sowing_date = Column(String(20), nullable=True)
    expected_harvest_date = Column(String(20), nullable=True)
    growth_stage = Column(String(50), nullable=True)
    status = Column(String(30), default="Active")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    field = relationship("Field", back_populates="crops")
    detections = relationship("DiseaseDetection", back_populates="crop")


class DiseaseDetection(Base):
    __tablename__ = "disease_detections"

    id = Column(Integer, primary_key=True, index=True)
    farmer_id = Column(Integer, ForeignKey("farmers.id", ondelete="CASCADE"), index=True, nullable=False)
    crop_id = Column(Integer, ForeignKey("crops.id", ondelete="SET NULL"), index=True, nullable=True)
    crop_name = Column(String(100), nullable=False)
    disease_name = Column(String(150), nullable=False)
    confidence = Column(Float, nullable=False)
    severity = Column(String(30), nullable=False, default="Unknown")
    risk_level = Column(String(30), nullable=False)
    risk_score = Column(Integer, nullable=False, default=0)
    weather_applied = Column(Boolean, default=False, nullable=False)
    ai_guidance_status = Column(String(30), default="not_needed", nullable=False)
    recommendation = Column(Text, nullable=True)
    detected_at = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)

    farmer = relationship("Farmer", back_populates="detections")
    crop = relationship("Crop", back_populates="detections")


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    farmer_id = Column(Integer, ForeignKey("farmers.id", ondelete="CASCADE"), index=True, nullable=False)
    detection_id = Column(Integer, ForeignKey("disease_detections.id", ondelete="SET NULL"), nullable=True)
    title = Column(String(150), nullable=False)
    message = Column(Text, nullable=False)
    severity = Column(String(30), nullable=False, default="Medium")
    is_read = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)

    farmer = relationship("Farmer", back_populates="alerts")