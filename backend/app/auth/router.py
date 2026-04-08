from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from psycopg.errors import UniqueViolation
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.auth import storage as user_storage
from app.auth.dependencies import get_current_user
from app.auth.models import RegisterRequest, TokenResponse, UserOut
from app.auth.security import create_access_token, verify_password
from app.config import settings

router = APIRouter(prefix="/v1/auth", tags=["auth"])
_limiter = Limiter(key_func=get_remote_address)


@router.post(
    "/register",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
@_limiter.limit("10/minute")
def register(request: Request, body: RegisterRequest) -> UserOut:
    try:
        row = user_storage.create_user(settings.database_url, body.email, body.password)
    except UniqueViolation:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    return UserOut(id=row["id"], email=row["email"], is_active=row["is_active"])


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="Obtain a JWT access token (OAuth2 password flow)",
)
@_limiter.limit("10/minute")
def login(request: Request, form: OAuth2PasswordRequestForm = Depends()) -> TokenResponse:
    user = user_storage.get_user_by_email(settings.database_url, form.username)
    if user is None or not verify_password(form.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled",
        )

    token = create_access_token(
        subject=user["email"],
        secret=settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.access_token_expire_minutes,
    )
    return TokenResponse(access_token=token)


@router.get(
    "/me",
    response_model=UserOut,
    summary="Return the currently authenticated user",
)
def me(current_user: UserOut = Depends(get_current_user)) -> UserOut:
    return current_user
