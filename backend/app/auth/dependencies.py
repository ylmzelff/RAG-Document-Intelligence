"""FastAPI dependency that extracts and validates the JWT bearer token."""

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError

from app.auth import storage as user_storage
from app.auth.models import UserOut
from app.auth.security import decode_access_token
from app.config import settings

_oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/v1/auth/token")


def get_current_user(request: Request, token: str = Depends(_oauth2_scheme)) -> UserOut:
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        email = decode_access_token(
            token,
            settings.jwt_secret,
            settings.jwt_algorithm,
        )
    except JWTError:
        raise credentials_exc

    user = user_storage.get_user_by_email(settings.database_url, email)
    if user is None or not user["is_active"]:
        raise credentials_exc

    request.state.user_id = user["id"]  # available to trace middleware post-response
    return UserOut(id=user["id"], email=user["email"], is_active=user["is_active"])
