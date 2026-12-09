"""Typed request/response models for the API (shapes follow API_CONTRACT.md exactly)."""
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator


class AskRequest(BaseModel):
    question: StrictStr = Field(
        min_length=1,
        max_length=1000,
        description="The employee's question, 1-1000 characters.",
    )

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"question": "How much paternity leave do I get?"}]}
    )

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        # Reject whitespace-only questions, but keep the original text: the
        # contract requires the response to echo the question exactly as received.
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class Citation(BaseModel):
    doc_id: str = Field(description="Policy file name without .md, e.g. 04_business_travel_policy.")
    section: str = Field(description='Top-level section number from the heading, e.g. "4".')
    quote: str = Field(description="Text copied word for word from that document section.")


class AskResponse(BaseModel):
    question: str = Field(description="The question exactly as received.")
    answered: bool = Field(
        description="true if the answer comes from the documents; false if the documents do not "
        "contain it (a refusal)."
    )
    answer: str = Field(
        description="Plain-language answer. When answered is false, a short statement that the "
        "documents do not cover the question."
    )
    citations: list[Citation] = Field(
        description="At least one citation when answered is true; empty when answered is false."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "question": "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit?",
                    "answered": True,
                    "answer": "Yes. The domestic hotel limit is NGN 80,000 per night, so NGN 70,000 is within it.",
                    "citations": [
                        {
                            "doc_id": "04_business_travel_policy",
                            "section": "4",
                            "quote": "Domestic hotels: maximum **NGN 80,000 per night**.",
                        }
                    ],
                },
                {
                    "question": "Can I bring my dog to the office?",
                    "answered": False,
                    "answer": "The policy documents do not contain information about this.",
                    "citations": [],
                },
            ]
        }
    )


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])


class ErrorResponse(BaseModel):
    error: str = Field(description="Short description of what went wrong.")
