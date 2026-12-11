"""Schémas Pydantic : sorties structurées de l'assistant, identités, tickets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str = Field(description="Identifiant du document cité, ex. GD-PC-200")
    title: str = ""
    page: int = Field(ge=1)
    figure: str | None = Field(default=None, description="Figure citée, ex. 'Figure 2'")
    version: str | None = None
    excerpt: str = Field(default="", description="Court extrait justifiant l'affirmation")


class ProposedAction(BaseModel):
    type: Literal["none", "create_ticket", "consult_history"] = "none"
    equipment_id: str | None = None
    title: str | None = None
    description: str | None = None


class MaintiDocAnswer(BaseModel):
    """Sortie structurée imposée au LLM (cf. prompts/rag_answer.yaml)."""

    status: Literal["answered", "needs_clarification", "insufficient_evidence", "refused"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: ProposedAction = Field(default_factory=ProposedAction)


class Identity(BaseModel):
    user_id: str
    display_name: str
    role: Literal["operateur", "technicien", "expert", "superviseur"]
    families: list[str]
    max_access_level: Literal["public", "technicien", "expert"]
    can_create_tickets: bool = False
    telegram_ids: list[int] = Field(default_factory=list)
    discord_ids: list[int] = Field(default_factory=list)


class TicketDraft(BaseModel):
    draft_id: str
    user_id: str
    equipment_id: str
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    content_hash: str
    status: Literal["pending", "approved", "created", "cancelled", "expired"] = "pending"
    ticket_id: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    equipment_id: str | None = None
    thread_id: str | None = None


class AssistantResponse(BaseModel):
    thread_id: str
    result: MaintiDocAnswer
    images: list[dict] = Field(default_factory=list)
    history: list[dict] = Field(default_factory=list)
    open_tickets: list[dict] = Field(default_factory=list)
    ticket_draft: TicketDraft | None = None
    awaiting_approval: bool = False
    trace: list[str] = Field(default_factory=list)
    budgets: dict = Field(default_factory=dict)
    prompt_version: str | None = None
    versions: dict = Field(default_factory=dict)  # modèles, reranker et index associés à cette exécution
    latency_s: float = 0.0
