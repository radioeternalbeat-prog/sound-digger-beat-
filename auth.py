"""Validación de tokens Bearer emitidos por Supabase Auth.

Estrategia:
1. Si SUPABASE_JWT_SECRET existe, valida localmente HS256 sin llamar a Supabase.
2. Si no existe, consulta /auth/v1/user usando SUPABASE_URL y
   SUPABASE_ANON_KEY.

Nunca se acepta un user_id enviado por el cliente como identidad.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized(detail: str = "Token de autenticación inválido o ausente") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def _decode_hs256(token: str, secret: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise _unauthorized()

    encoded_header, encoded_payload, encoded_signature = parts
    try:
        header = json.loads(_b64url_decode(encoded_header))
        payload = json.loads(_b64url_decode(encoded_payload))
        signature = _b64url_decode(encoded_signature)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _unauthorized() from exc

    if header.get("alg") != "HS256":
        raise _unauthorized("El algoritmo del token no está permitido")

    signing_input = f"{encoded_header}.{encoded_payload}".encode("ascii")
    expected = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise _unauthorized()

    now = int(time.time())
    try:
        exp = int(payload["exp"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _unauthorized("El token no contiene una expiración válida") from exc
    if exp <= now:
        raise _unauthorized("El token ha expirado")

    if "nbf" in payload:
        try:
            if int(payload["nbf"]) > now:
                raise _unauthorized("El token todavía no es válido")
        except (TypeError, ValueError) as exc:
            raise _unauthorized("El token contiene un nbf inválido") from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise _unauthorized("El token no contiene sub")

    expected_audience = os.getenv("SUPABASE_JWT_AUD", "authenticated")
    audience = payload.get("aud")
    if expected_audience and audience != expected_audience:
        raise _unauthorized("Audiencia del token no válida")

    return {"id": subject, "role": payload.get("role"), "email": payload.get("email")}


def _verify_with_auth_api(token: str) -> dict[str, Any]:
    supabase_url = os.getenv("SUPABASE_URL", "").rstrip("/")
    anon_key = os.getenv("SUPABASE_ANON_KEY", "")
    if not supabase_url or not anon_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="La autenticación no está configurada en el backend.",
        )

    request = Request(
        f"{supabase_url}/auth/v1/user",
        headers={
            "Authorization": f"Bearer {token}",
            "apikey": anon_key,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (400, 401, 403):
            raise _unauthorized() from exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se pudo validar el token con Supabase Auth.",
        ) from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Auth no está disponible para validar el token.",
        ) from exc

    subject = data.get("id")
    if not isinstance(subject, str) or not subject:
        raise _unauthorized()
    return {"id": subject, "role": data.get("role"), "email": data.get("email")}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    """Devuelve la identidad verificada; nunca usa user_id del body/query."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    token = credentials.credentials.strip()
    if not token:
        raise _unauthorized()

    jwt_secret = os.getenv("SUPABASE_JWT_SECRET", "")
    if jwt_secret:
        return _decode_hs256(token, jwt_secret)
    return _verify_with_auth_api(token)
