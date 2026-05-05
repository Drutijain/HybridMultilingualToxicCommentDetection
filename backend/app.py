from html import escape
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from detoxify import Detoxify

app = FastAPI(
    title="Detoxify Browser Extension API",
    description="Local prediction API for the Detoxify browser extension.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = Detoxify("unbiased", device="cpu")

TOXIC_KEYWORDS = {
    "hate",
    "stupid",
    "idiot",
    "kill",
    "trash",
    "worthless",
    "dumb",
    "loser",
    "threat",
    "insult",
    "abuse",
    "filth",
    "attack",
    "obscene",
    "dirty",
    "sick",
    "ugly",
    "shame",
    "liar",
    "cheat",
}


class PredictRequest(BaseModel):
    text: str
    model_name: str = "unbiased"


class PredictResponse(BaseModel):
    text: str
    severity: str
    highlight: list[str]
    scores: dict[str, float]
    selected_html: str


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    return {label: float(value) for label, value in scores.items()}


def _severity_from_scores(scores: dict[str, float]) -> str:
    severe = max(scores.get("severe_toxicity", 0), scores.get("severe_toxic", 0))
    toxicity = max(scores.get("toxicity", 0), scores.get("toxic", 0))
    abusive = max(
        scores.get("obscene", 0),
        scores.get("threat", 0),
        scores.get("insult", 0),
        scores.get("identity_attack", 0),
        scores.get("sexual_explicit", 0),
    )

    if severe >= 0.25:
        return "Severe toxic"
    if toxicity >= 0.25:
        return "Toxic"
    if abusive >= 0.20:
        return "Harmful / abusive"
    return "Not toxic"


def _extract_highlights(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z']+", text)
    highlights = []
    for token in words:
        if token.lower() in TOXIC_KEYWORDS and token.lower() not in highlights:
            highlights.append(token.lower())
    return highlights


def _render_highlighted_html(text: str) -> str:
    escaped_text = escape(text)

    def replace_token(match: re.Match) -> str:
        token = match.group(0)
        if token.lower() in TOXIC_KEYWORDS:
            return f'<span class="detoxify-highlight">{escape(token)}</span>'
        return escape(token)

    return re.sub(r"[A-Za-z']+", replace_token, escaped_text)


@app.post("/api/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if request.model_name not in {"original", "unbiased", "multilingual"}:
        raise HTTPException(status_code=400, detail="Unsupported model_name.")

    scores = MODEL.predict(text)
    severity = _severity_from_scores(scores)
    highlight = _extract_highlights(text)
    selected_html = _render_highlighted_html(text)

    return PredictResponse(
        text=text,
        severity=severity,
        highlight=highlight,
        scores=_normalize_scores(scores),
        selected_html=selected_html,
    )
