import hmac
import os
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from language_gpt import ConversationMemory


app = FastAPI(
    title="Language-GPT API",
    version="0.1.0",
    description="Vietnamese text restoration and language processing API.",
)
memory = ConversationMemory()
bearer_auth = HTTPBearer(auto_error=False)


class ProcessRequest(BaseModel):
    text: str = Field(max_length=10_000)
    session_id: Optional[str] = Field(default=None, max_length=128)


class ProcessResponse(BaseModel):
    input: str
    output: str
    engine: str
    status: str
    unknown_words: list[str]
    uncertain_words: list[str]
    score: float
    session_id: str
    turn: int


@app.get("/health")
def health():
    return {"status": "online"}


def require_api_key(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_auth),
):
    expected_key = os.environ.get("LANGUAGE_GPT_API_KEY")
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )
    if credentials is None or not hmac.compare_digest(
        credentials.credentials, expected_key
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.post("/v1/process", response_model=ProcessResponse)
def process_text(
    data: ProcessRequest,
    _: None = Depends(require_api_key),
):
    result = memory.process(data.text, data.session_id)
    return ProcessResponse(
        input=data.text,
        output=result["text"],
        engine="Language-GPT",
        status=result["status"],
        unknown_words=result["unknown_words"],
        uncertain_words=result["uncertain_words"],
        score=result["score"],
        session_id=result["session_id"],
        turn=result["turn"],
    )
