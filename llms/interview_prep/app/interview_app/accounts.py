"""Who is asking? Sign in with Google, the class code, and the account itself.

After the sign-in the browser holds a cookie with the person's id. The cookie is signed: it can be read, but not changed.
There are no passwords here: Google checks the person and sends us a number and a first name, and we ask it for nothing else.
"""
import asyncio
import hmac
from typing import Annotated, Literal

from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Depends, Request
from fastapi.requests import HTTPConnection
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from interview_app import config, shared
from interview_app.errors import log
from interview_app.limits import Refused

router = APIRouter()
oauth = OAuth()
oauth.register(
    "google",
    client_id=config.GOOGLE_CLIENT_ID,
    client_secret=config.GOOGLE_CLIENT_SECRET,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid profile"},                   # a number and a name, not the email address
)


# ---------------------------------------------------------------- who is asking
def signed_in(connection: HTTPConnection):                       # a request or a WebSocket: both carry the cookie
    user_id = connection.session.get("user")
    user = user_id and shared.database.read_user(user_id)
    if not user:
        raise Refused(401, "signed_out", "Sign in first.")
    shared.request_limit.check(user_id)
    return user


def member(user: Annotated[dict, Depends(signed_in)]):
    if needs_code(user):
        raise Refused(403, "no_code", "Enter the class code first.")
    return user


def needs_code(user):
    return bool(config.CLASS_CODE) and user["joined_at"] is None


SignedIn = Annotated[dict, Depends(signed_in)]
Member = Annotated[dict, Depends(member)]                        # what almost every request needs


# ---------------------------------------------------------------- in and out
@router.get("/login")
async def login(request: Request):
    if config.LOGIN == "demo":
        return await come_in(request, "demo", "Demo")
    return await oauth.google.authorize_redirect(request, f"{config.PUBLIC_URL}/login/done")


@router.get("/login/done")
async def login_done(request: Request):
    """Google sends the person back here, with a code that we exchange for the name."""
    if config.LOGIN != "google":
        raise Refused(404, "not_found", "There is no such page.")
    try:
        token = await oauth.google.authorize_access_token(request)
    except OAuthError as error:                                  # "Cancel" on Google's page, or an old link
        log.warning("sign-in: %s", error.error)
        return RedirectResponse("/#/login_failed")
    person = token["userinfo"]
    return await come_in(request, person["sub"], person.get("given_name") or person["name"])


async def come_in(request, google_id, name):
    user = await asyncio.to_thread(shared.database.sign_in, google_id, name)
    request.session.clear()
    request.session["user"] = str(user["id"])
    return RedirectResponse("/")


@router.post("/logout")
async def logout(request: Request):
    request.session.clear()


# ---------------------------------------------------------------- the account
class Code(BaseModel):
    code: str = Field(max_length=100)


class Settings(BaseModel):
    language: Literal["hy", "en"]


@router.get("/me")
def me(user: SignedIn):
    return {
        "name": user["name"],
        "language": user["language"],
        "needs_code": needs_code(user),
        "allowance": config.MONTHLY_ALLOWANCE,
        "left": shared.budget.left(user),
    }


@router.post("/me/code")
def join(given: Code, user: SignedIn):
    shared.code_limit.check(user["google_id"])                   # nobody tries out a thousand codes
    if not hmac.compare_digest(given.code.strip().lower().encode(), config.CLASS_CODE.strip().lower().encode()):
        raise Refused(403, "wrong_code", "This is not the class code.")
    shared.database.join(user["id"])


@router.patch("/me")
def change(settings: Settings, user: SignedIn):
    shared.database.set_language(user["id"], settings.language)


@router.delete("/me")
def delete_everything(request: Request, user: SignedIn):
    shared.database.delete_user(user["id"])
    request.session.clear()
