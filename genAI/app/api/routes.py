from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agents.orchestrator import run_financial_analysis


router = APIRouter()


class AnalysisRequest(BaseModel):
    ticker: str


@router.post("/analyze")
def analyze(request: AnalysisRequest):

    try:
        result = run_financial_analysis(
            request.ticker
        )

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )