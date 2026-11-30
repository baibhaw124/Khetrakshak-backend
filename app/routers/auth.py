from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth import (
    create_access_token,
    get_current_farmer,
    hash_password,
    verify_password,
)
from app.database import get_db
from app.models import Farmer

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    phone: str = Field(..., min_length=10, max_length=15)
    password: str = Field(..., min_length=8, max_length=72)
    village: str | None = Field(None, max_length=100)
    district: str | None = Field(None, max_length=100)
    state: str | None = Field(None, max_length=100)
    preferred_language: str = Field("Hindi", max_length=30)


class LoginRequest(BaseModel):
    phone: str = Field(..., min_length=10, max_length=15)
    password: str = Field(..., min_length=1, max_length=72)


class FarmerResponse(BaseModel):
    id: int
    name: str
    phone: str
    village: str | None
    district: str | None
    state: str | None
    preferred_language: str

    model_config = {"from_attributes": True}


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    farmer: FarmerResponse


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register_farmer(payload: RegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(Farmer).filter(Farmer.phone == payload.phone).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A farmer account with this phone number already exists.",
        )

    farmer = Farmer(
        name=payload.name.strip(),
        phone=payload.phone.strip(),
        password_hash=hash_password(payload.password),
        village=payload.village,
        district=payload.district,
        state=payload.state,
        preferred_language=payload.preferred_language,
    )
    db.add(farmer)
    db.commit()
    db.refresh(farmer)

    token = create_access_token(farmer.id)
    return AuthResponse(access_token=token, farmer=farmer)


@router.post("/login", response_model=AuthResponse)
def login_farmer(payload: LoginRequest, db: Session = Depends(get_db)):
    farmer = db.query(Farmer).filter(Farmer.phone == payload.phone.strip()).first()
    if not farmer or not verify_password(payload.password, farmer.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid phone number or password.",
        )

    token = create_access_token(farmer.id)
    return AuthResponse(access_token=token, farmer=farmer)


@router.get("/me", response_model=FarmerResponse)
def get_me(current_farmer: Farmer = Depends(get_current_farmer)):
    return current_farmer