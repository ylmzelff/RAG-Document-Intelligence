"""REST endpoints for conversation management.

Conversations act as named chat sessions. Each QA request can optionally
belong to a conversation, which accumulates history used to provide context
in subsequent questions.
"""

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from app.auth.dependencies import get_current_user
from app.auth.models import UserOut
from app.config import settings
from app.conversations import storage as conv_storage

router = APIRouter(prefix="/v1/conversations", tags=["conversations"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ConversationCreate(BaseModel):
    title: str | None = Field(None, max_length=255)


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: str  # ISO-8601 string


class ConversationOut(BaseModel):
    id: int
    title: str | None
    created_at: str
    updated_at: str
    message_count: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
)
def create_conversation(
    body: ConversationCreate,
    current_user: UserOut = Depends(get_current_user),
) -> ConversationOut:
    row = conv_storage.create_conversation(settings.database_url, current_user.id, body.title)
    return ConversationOut(
        id=row["id"],
        title=row["title"],
        created_at=row["created_at"].isoformat(),
        updated_at=row["updated_at"].isoformat(),
        message_count=row["message_count"],
    )


@router.get(
    "/",
    response_model=list[ConversationOut],
    summary="List all conversations",
)
def list_conversations(current_user: UserOut = Depends(get_current_user)) -> list[ConversationOut]:
    rows = conv_storage.list_conversations(settings.database_url, current_user.id)
    return [
        ConversationOut(
            id=r["id"],
            title=r["title"],
            created_at=r["created_at"].isoformat(),
            updated_at=r["updated_at"].isoformat(),
            message_count=r["message_count"],
        )
        for r in rows
    ]


@router.get(
    "/{conversation_id}/messages",
    response_model=list[MessageOut],
    summary="List all messages in a conversation",
)
def get_messages(
    conversation_id: int,
    current_user: UserOut = Depends(get_current_user),
) -> list[MessageOut]:
    if not conv_storage.conversation_exists(settings.database_url, conversation_id, current_user.id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found.",
        )
    rows = conv_storage.get_messages(settings.database_url, conversation_id)
    return [
        MessageOut(
            id=r["id"],
            role=r["role"],
            content=r["content"],
            created_at=r["created_at"].isoformat(),
        )
        for r in rows
    ]


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a conversation and all its messages",
)
def delete_conversation(
    conversation_id: int,
    current_user: UserOut = Depends(get_current_user),
) -> Response:
    deleted = conv_storage.delete_conversation(settings.database_url, conversation_id, current_user.id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
