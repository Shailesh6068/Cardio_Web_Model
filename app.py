import os
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional, Tuple

import httpx
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel, Field
from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker


load_dotenv()

APP_VERSION = "2.0.0"
RISK_SCORE_MIN = 0.0
RISK_SCORE_MAX = 100.0

CATEGORY_SCORE_ANCHORS = {
    "low": 20.0,
    "medium": 55.0,
    "high": 85.0,
}

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-me-in-production")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./cardio_app.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# pbkdf2_sha256 is stable across environments and avoids bcrypt backend issues
# seen on some Python/Windows combinations.
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
bearer_scheme = HTTPBearer(auto_error=False)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    predictions = relationship("PredictionHistory", back_populates="user", cascade="all, delete-orphan")


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    input_payload = Column(JSON, nullable=False)
    risk_score = Column(Float, nullable=False)
    risk_category = Column(String(40), nullable=False)
    ai_suggestion = Column(Text, nullable=False)
    ai_source = Column(String(20), nullable=False, default="fallback")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)

    user = relationship("User", back_populates="predictions")


Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Cardiovascular Risk Prediction API",
    version=APP_VERSION,
)

cors_origins_env = os.getenv("CORS_ORIGINS", "*").strip()
allow_origins = ["*"] if cors_origins_env == "*" else [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def read_root():
    return FileResponse("static/index.html")


try:
    oh_encoder = joblib.load("preprocessors/encoder_oh.pkl")
    label_encoder = joblib.load("preprocessors/encoder_la.pkl")
    poly = joblib.load("preprocessors/poly_features.pkl")
    scaler = joblib.load("preprocessors/scaler_st.pkl")

    reg_model = joblib.load("models/heart_Regression.pkl")
    clf_model = joblib.load("models/heart_classification.pkl")
except Exception as exc:
    raise RuntimeError(f"Error loading models: {exc}")


class RegisterInput(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class LoginInput(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class UserOut(BaseModel):
    id: int
    full_name: str
    email: str
    created_at: datetime


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class PatientInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    bmi: float = Field(..., ge=10, le=80)
    systolic_bp: int = Field(..., ge=80, le=250)
    diastolic_bp: int = Field(..., ge=40, le=160)
    cholesterol_mg_dl: int = Field(..., ge=80, le=500)
    resting_heart_rate: int = Field(..., ge=30, le=220)

    smoking_status: Literal["Never", "Former", "Current"]

    daily_steps: int = Field(..., ge=0, le=50000)
    stress_level: int = Field(..., ge=1, le=10)
    physical_activity_hours_per_week: float = Field(..., ge=0, le=80)
    sleep_hours: float = Field(..., ge=0, le=18)

    family_history_heart_disease: Literal["Yes", "No"]

    diet_quality_score: int = Field(..., ge=1, le=10)
    alcohol_units_per_week: float = Field(..., ge=0, le=80)


class PredictionResponse(BaseModel):
    prediction_id: int
    risk_score: float
    risk_category: str
    ai_suggestion: str
    ai_source: str
    created_at: datetime


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    risk_score: float
    risk_category: str
    ai_suggestion: str
    ai_source: str
    input_payload: dict


def model_to_dict(payload_model: BaseModel) -> dict:
    if hasattr(payload_model, "model_dump"):
        return payload_model.model_dump()
    return payload_model.dict()


def get_inference_feature_columns() -> List[str]:
    if hasattr(scaler, "feature_names_in_"):
        return list(scaler.feature_names_in_)
    if hasattr(poly, "feature_names_in_"):
        return list(poly.feature_names_in_)
    return [
        "age",
        "bmi",
        "systolic_bp",
        "diastolic_bp",
        "cholesterol_mg_dl",
        "resting_heart_rate",
        "daily_steps",
        "stress_level",
        "physical_activity_hours_per_week",
        "sleep_hours",
        "family_history_heart_disease",
        "diet_quality_score",
        "alcohol_units_per_week",
        "smoking_status_Former",
        "smoking_status_Never",
    ]


def category_anchor_score(category: str) -> float:
    key = category.strip().lower()
    if "low" in key:
        return CATEGORY_SCORE_ANCHORS["low"]
    if "med" in key:
        return CATEGORY_SCORE_ANCHORS["medium"]
    if "high" in key:
        return CATEGORY_SCORE_ANCHORS["high"]
    return 50.0


def probability_based_score(X_classification: np.ndarray, category: str) -> float:
    if not hasattr(clf_model, "predict_proba"):
        return category_anchor_score(category)

    try:
        probs = clf_model.predict_proba(X_classification)[0]
        class_ids = getattr(clf_model, "classes_", None)
        if class_ids is None:
            return category_anchor_score(category)

        class_labels = label_encoder.inverse_transform(class_ids.astype(int))
        weighted = 0.0
        for label, prob in zip(class_labels, probs):
            weighted += category_anchor_score(str(label)) * float(prob)
        return float(weighted)
    except Exception:
        return category_anchor_score(category)


def score_band(score: float) -> str:
    if score < 34:
        return "Low"
    if score < 67:
        return "Medium"
    return "High"


def score_band_guidance(score: float) -> str:
    if score < 34:
        return "Overall estimated risk is in a lower range, so focus on consistency and prevention."
    if score < 67:
        return "Estimated risk is in a moderate range; reducing key lifestyle and metabolic risks can lower future risk."
    return "Estimated risk is in a higher range; active risk reduction and clinician follow-up are strongly advised."


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please provide a valid email address.",
        )
    return cleaned


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return pwd_context.verify(plain_password, hashed_password)
    except Exception:
        return False


def create_access_token(user_id: int) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": str(user_id), "exp": expire}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")

    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_id = int(payload.get("sub", 0))
    except (JWTError, TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token.")

    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account not found.")
    return user


def build_feature_frame(data: PatientInput) -> pd.DataFrame:
    df = pd.DataFrame([model_to_dict(data)])

    smoking = oh_encoder.transform(df[["smoking_status"]])
    if hasattr(smoking, "toarray"):
        smoking = smoking.toarray()
    smoking_df = pd.DataFrame(smoking, columns=oh_encoder.get_feature_names_out(), index=df.index)

    df = pd.concat([df.drop(columns=["smoking_status"]), smoking_df], axis=1)

    df["family_history_heart_disease"] = df["family_history_heart_disease"].str.lower().map({"yes": 1, "no": 0})

    ordered_columns = get_inference_feature_columns()
    df = df.reindex(columns=ordered_columns, fill_value=0.0)
    return df.astype(np.float64)


def preprocess_input(data: PatientInput, for_classification: bool = False):
    df = build_feature_frame(data)

    X = df
    if for_classification:
        return scaler.transform(X)
    return poly.transform(X)


def run_predictions(patient: PatientInput) -> Tuple[float, str]:
    category_input = preprocess_input(patient, for_classification=True)
    pred = clf_model.predict(category_input)[0]
    category = str(label_encoder.inverse_transform([pred])[0])

    score_input = preprocess_input(patient, for_classification=False)
    raw_score = float(reg_model.predict(score_input)[0])

    if raw_score < RISK_SCORE_MIN or raw_score > RISK_SCORE_MAX:
        # Regression can extrapolate outside target bounds for some profiles.
        score = probability_based_score(category_input, category)
    else:
        score = raw_score

    score = float(np.clip(score, RISK_SCORE_MIN, RISK_SCORE_MAX))
    return round(score, 2), category


def fallback_ai_suggestion(patient: PatientInput, score: float, category: str) -> str:
    score_band_name = score_band(score)
    score_text = f"{score:.1f}/100"

    drivers: List[str] = []
    priorities: List[str] = []
    week_plan: List[str] = []

    if patient.systolic_bp >= 140 or patient.diastolic_bp >= 90:
        drivers.append(
            f"Blood pressure is elevated (current {patient.systolic_bp}/{patient.diastolic_bp} mmHg), which is a major cardiovascular risk driver."
        )
        priorities.append("Start home BP logging (morning/evening) and discuss treatment targets with your clinician.")
    elif patient.systolic_bp >= 130 or patient.diastolic_bp >= 85:
        drivers.append(
            f"Blood pressure is above optimal range (current {patient.systolic_bp}/{patient.diastolic_bp} mmHg)."
        )
        priorities.append("Track blood pressure regularly and reduce sodium-heavy processed foods.")

    if patient.cholesterol_mg_dl >= 240:
        drivers.append(f"Cholesterol is high ({patient.cholesterol_mg_dl} mg/dL).")
        priorities.append("Request a lipid profile review and discuss nutrition and medication options if needed.")
    elif patient.cholesterol_mg_dl >= 200:
        drivers.append(f"Cholesterol is above target ({patient.cholesterol_mg_dl} mg/dL).")
        priorities.append("Shift meals toward fiber-rich foods, legumes, nuts, and unsaturated fats.")

    if patient.smoking_status == "Current":
        drivers.append("Current smoking status significantly increases cardiac and vascular risk.")
        priorities.append("Begin a quit plan this week with clinician-supported nicotine replacement if needed.")

    if patient.daily_steps < 7000:
        drivers.append(f"Daily movement is low ({patient.daily_steps} steps/day).")
        priorities.append("Increase steps gradually toward 7,000+ and then toward 10,000 as tolerated.")

    if patient.physical_activity_hours_per_week < 2.5:
        drivers.append(
            f"Weekly activity is below target ({patient.physical_activity_hours_per_week:.1f} h/week; target at least 2.5 h/week)."
        )
        priorities.append("Build aerobic activity to 150 minutes/week using 20 to 30 minute sessions.")

    if patient.sleep_hours < 7:
        drivers.append(f"Sleep duration is below ideal ({patient.sleep_hours:.1f} h/night).")
        priorities.append("Stabilize sleep schedule to reach 7 to 8 hours nightly.")

    if patient.stress_level >= 7:
        drivers.append(f"Stress level is high ({patient.stress_level}/10).")
        priorities.append("Use a daily stress routine: breathing, 10-minute walk breaks, and reduced late-night screen time.")

    if patient.diet_quality_score <= 5:
        drivers.append(f"Diet quality is currently low-to-moderate ({patient.diet_quality_score}/10).")
        priorities.append("Improve plate balance: more vegetables/protein/fiber, fewer fried and sugary foods.")

    if patient.alcohol_units_per_week > 10:
        drivers.append(f"Alcohol intake may be contributing ({patient.alcohol_units_per_week:.1f} units/week).")
        priorities.append("Reduce alcohol intake and keep at least 3 alcohol-free days each week.")

    if patient.family_history_heart_disease == "Yes":
        drivers.append("Family history is positive, so preventive control of modifiable risks is especially important.")

    if not priorities:
        priorities.append("Maintain your current healthy routine and continue periodic preventive checkups.")

    if score >= 67:
        week_plan.append("Day 1: Book a clinician follow-up to review BP, cholesterol, and personalized risk-reduction targets.")
        week_plan.append("Days 1 to 7: Record blood pressure twice daily and keep a symptom/activity log.")
    elif score >= 34:
        week_plan.append("Day 1: Start a weekly tracking sheet for BP, steps, sleep, and activity minutes.")
        week_plan.append("Days 2 to 7: Complete at least 20 to 30 minutes of brisk activity on most days.")
    else:
        week_plan.append("Day 1: Keep current routine and define one measurable prevention goal for this week.")
        week_plan.append("Days 2 to 7: Continue regular movement, healthy meals, and stable sleep timing.")

    week_plan.extend(
        [
            "Nutrition goal: Build at least one heart-healthy meal daily (vegetables + lean protein + fiber source).",
            "Sleep goal: Keep a fixed sleep/wake time and target 7 to 8 hours nightly.",
            "Stress goal: Practice 10 minutes/day of breathing, stretching, or mindfulness.",
        ]
    )

    lines: List[str] = [
        "Summary",
        f"- Predicted risk score: {score_text}",
        f"- Model risk category: {category}",
        f"- Score band: {score_band_name}",
        f"- Interpretation: {score_band_guidance(score)}",
        "",
        "Why This Score",
    ]

    if drivers:
        lines.extend([f"- {item}" for item in drivers[:7]])
    else:
        lines.append("- No major red flags were detected from the entered values.")

    lines.extend(
        [
            "",
            "Top Priorities",
        ]
    )
    lines.extend([f"{idx}. {item}" for idx, item in enumerate(priorities[:6], start=1)])

    lines.extend(
        [
            "",
            "Next 7 Days Plan",
        ]
    )
    lines.extend([f"{idx}. {item}" for idx, item in enumerate(week_plan[:5], start=1)])

    lines.extend(
        [
            "",
            "Tracking Targets",
            f"- Steps: current {patient.daily_steps} per day; near-term target at least 7,000/day.",
            f"- Activity: current {patient.physical_activity_hours_per_week:.1f} h/week; target at least 2.5 h/week.",
            f"- Sleep: current {patient.sleep_hours:.1f} h/night; target 7 to 8 h/night.",
            f"- Stress: current {patient.stress_level}/10; target lower daily burden with recovery routines.",
            "",
            "Safety Note",
            "This suggestion is educational and not a diagnosis. Seek urgent medical care for chest pain, severe breathlessness, fainting, or stroke warning signs.",
        ]
    )
    return "\n".join(lines)


async def groq_ai_suggestion(
    patient: PatientInput,
    score: float,
    category: str,
    override_api_key: Optional[str] = None,
) -> Tuple[str, str]:
    api_key = (override_api_key or GROQ_API_KEY or "").strip()
    fallback = fallback_ai_suggestion(patient, score, category)

    score_context = score_band_guidance(score)
    if not api_key:
        return fallback, "rule_no_key"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a cardiovascular wellness assistant. Provide concise, practical, non-diagnostic lifestyle "
                "guidance in simple language. Mention urgent clinician follow-up when risk is high. "
                "Never claim this replaces medical advice."
            ),
        },
        {
            "role": "user",
            "content": (
                "Create a personalized suggestion based on this prediction and patient profile. "
                "Return plain text with these sections exactly: Summary, Why This Score, Top Priorities, "
                "Next 7 Days Plan, Tracking Targets, Safety Note.\n\n"
                f"Risk score: {score}\n"
                f"Risk category: {category}\n"
                f"Score interpretation: {score_context}\n"
                f"Patient profile: {model_to_dict(patient)}"
            ),
        },
    ]

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": 450,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        response.raise_for_status()

        response_data = response.json()
        content = (
            response_data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        if content:
            return content, "groq"
    except Exception:
        return fallback, "rule_unavailable"

    return fallback, "rule_unavailable"


def to_user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        created_at=user.created_at,
    )


def to_history_item(row: PredictionHistory) -> HistoryItem:
    return HistoryItem(
        id=row.id,
        created_at=row.created_at,
        risk_score=round(float(row.risk_score), 2),
        risk_category=row.risk_category,
        ai_suggestion=row.ai_suggestion,
        ai_source=row.ai_source,
        input_payload=row.input_payload,
    )


@app.post("/auth/register", response_model=AuthResponse)
def register_user(payload: RegisterInput, db: Session = Depends(get_db)):
    email = normalize_email(payload.email)

    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    user = User(
        full_name=payload.full_name.strip(),
        email=email,
        password_hash=hash_password(payload.password),
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id)
    return AuthResponse(access_token=token, user=to_user_out(user))


@app.post("/auth/login", response_model=AuthResponse)
def login_user(payload: LoginInput, db: Session = Depends(get_db)):
    email = normalize_email(payload.email)
    user = db.query(User).filter(User.email == email).first()

    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    token = create_access_token(user.id)
    return AuthResponse(access_token=token, user=to_user_out(user))


@app.get("/auth/me", response_model=UserOut)
def auth_me(current_user: User = Depends(get_current_user)):
    return to_user_out(current_user)


@app.post("/predict/score")
def predict_score(patient: PatientInput):
    try:
        score, _ = run_predictions(patient)
        return {"risk_score": score}
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/predict/category")
def predict_category(patient: PatientInput):
    try:
        _, category = run_predictions(patient)
        return {"risk_category": category}
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/predict/complete", response_model=PredictionResponse)
async def predict_complete(
    patient: PatientInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    x_groq_api_key: Optional[str] = Header(default=None),
):
    try:
        score, category = run_predictions(patient)
        ai_text, ai_source = await groq_ai_suggestion(patient, score, category, x_groq_api_key)

        history = PredictionHistory(
            user_id=current_user.id,
            input_payload=model_to_dict(patient),
            risk_score=score,
            risk_category=category,
            ai_suggestion=ai_text,
            ai_source=ai_source,
        )
        db.add(history)
        db.commit()
        db.refresh(history)

        return PredictionResponse(
            prediction_id=history.id,
            risk_score=round(float(score), 2),
            risk_category=category,
            ai_suggestion=ai_text,
            ai_source=ai_source,
            created_at=history.created_at,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.get("/history/me", response_model=List[HistoryItem])
def get_my_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    records = (
        db.query(PredictionHistory)
        .filter(PredictionHistory.user_id == current_user.id)
        .order_by(PredictionHistory.created_at.desc())
        .limit(limit)
        .all()
    )
    return [to_history_item(row) for row in records]


@app.get("/health")
def health():
    return {
        "status": "running",
        "version": APP_VERSION,
        "database": "connected",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
