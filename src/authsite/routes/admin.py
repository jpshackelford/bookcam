from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import admin_page_user, admin_user_csrf, app_state, get_db
from ..models import AuthProvider, User
from ..providers.base import ProviderError
from ..security.ssrf import BlockedURL
from ..services import audit
from ..services import providers as provider_service
from ..services.providers import InvalidProvider, ProviderForm, Refused
from ..web import render

router = APIRouter(prefix="/admin")

NOTICES = {
    "created": "Provider created. It is disabled: test the connection, then enable it.",
    "saved": "Changes saved.",
    "enabled": "Provider enabled.",
    "disabled": "Provider disabled.",
    "deleted": "Provider deleted.",
}

PRESETS = {
    "google": ProviderForm(
        id="google", kind="oidc", name="Google", issuer="https://accounts.google.com"
    ),
    "microsoft": ProviderForm(
        id="microsoft",
        kind="oidc",
        name="Microsoft",
        issuer="https://login.microsoftonline.com/TENANT-ID/v2.0",
    ),  # fmt: skip
    "github": ProviderForm(id="github", kind="github", name="GitHub"),
    "okta": ProviderForm(id="okta", kind="oidc", name="Okta", issuer="https://YOUR-ORG.okta.com"),
    "oidc": ProviderForm(kind="oidc"),
}


def provider_form(
    id: str = Form(""),
    kind: str = Form("oidc"),
    name: str = Form(""),
    client_id: str = Form(""),
    client_secret: str = Form(""),
    issuer: str = Form(""),
    authorization_url: str = Form(""),
    token_url: str = Form(""),
    api_base_url: str = Form(""),
    scopes: str = Form(""),
    allowed_email_domains: str = Form(""),
) -> ProviderForm:
    return ProviderForm(
        id.strip().lower(), kind, name, client_id, client_secret, issuer, authorization_url,
        token_url, api_base_url, scopes, allowed_email_domains,
    )  # fmt: skip


def _callback_url(request: Request, provider_id: str) -> str:
    return f"{app_state(request).settings.base_url}/auth/{provider_id or '<id>'}/callback"


async def _list_page(
    request: Request,
    db: AsyncSession,
    user: User,
    notice: str | None = None,
    error: str | None = None,
    status_code: int = 200,
):
    state = app_state(request)
    rows = list((await db.execute(select(AuthProvider).order_by(AuthProvider.id))).scalars())
    env_ids = {c.id for c in state.providers.env_configs}
    return render(
        request,
        "admin/providers.html",
        status_code,
        user=user,
        env_providers=state.providers.env_configs,
        db_providers=[r for r in rows if r.id not in env_ids],
        counts=await provider_service.identity_counts(db),
        callback_url=lambda pid: _callback_url(request, pid),
        notice=NOTICES.get(notice or ""),
        error=error,
    )


def _form_page(
    request: Request,
    user: User,
    form: ProviderForm,
    *,
    creating: bool,
    errors: list[str] | None = None,
    row: AuthProvider | None = None,
    status_code: int = 200,
):
    return render(
        request,
        "admin/provider_form.html",
        status_code,
        user=user,
        form=form,
        creating=creating,
        errors=errors or [],
        row=row,
        presets=list(PRESETS),
        callback_url=_callback_url(request, form.id),
    )


def _form_from_row(row: AuthProvider) -> ProviderForm:
    return ProviderForm(
        id=row.id,
        kind=row.kind,
        name=row.name,
        client_id=row.client_id,
        issuer=row.issuer or "",
        authorization_url=row.authorization_url or "",
        token_url=row.token_url or "",
        api_base_url=row.api_base_url or "",
        scopes=" ".join(row.scopes or []),
        allowed_email_domains=" ".join(row.allowed_email_domains or []),
    )


async def _db_provider(request: Request, db: AsyncSession, provider_id: str) -> AuthProvider:
    env_ids = {c.id for c in app_state(request).providers.env_configs}
    row = await db.get(AuthProvider, provider_id)
    if row is None or row.id in env_ids:
        raise HTTPException(404, "provider not found")
    return row


@router.get("")
async def admin_home(_: User = Depends(admin_page_user)):
    return RedirectResponse("/admin/providers", status_code=303)


@router.get("/providers")
async def providers_page(
    request: Request,
    notice: str | None = None,
    user: User = Depends(admin_page_user),
    db: AsyncSession = Depends(get_db),
):
    return await _list_page(request, db, user, notice)


@router.get("/providers/new")
async def new_provider_page(request: Request, preset: str = "oidc", user=Depends(admin_page_user)):
    form = PRESETS.get(preset, PRESETS["oidc"])
    return _form_page(request, user, ProviderForm(**vars(form)), creating=True)


@router.post("/providers")
async def create_provider(
    request: Request,
    form: ProviderForm = Depends(provider_form),
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    state = app_state(request)
    taken = {c.id for c in state.providers.env_configs}
    if form.id and await db.get(AuthProvider, form.id) is not None:
        taken.add(form.id)
    try:
        values = provider_service.clean(form, creating=True, taken_ids=taken)
    except InvalidProvider as exc:
        form.client_secret = ""
        return _form_page(request, user, form, creating=True, errors=exc.errors, status_code=422)
    await provider_service.create(db, state.keyring, user, values)
    return RedirectResponse("/admin/providers?notice=created", status_code=303)


@router.get("/providers/{provider_id}")
async def edit_provider_page(
    request: Request,
    provider_id: str,
    user: User = Depends(admin_page_user),
    db: AsyncSession = Depends(get_db),
):
    row = await _db_provider(request, db, provider_id)
    return _form_page(request, user, _form_from_row(row), creating=False, row=row)


@router.post("/providers/{provider_id}")
async def update_provider(
    request: Request,
    provider_id: str,
    form: ProviderForm = Depends(provider_form),
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    row = await _db_provider(request, db, provider_id)
    form.id, form.kind = row.id, row.kind  # immutable
    try:
        values = provider_service.clean(form, creating=False, taken_ids=set())
    except InvalidProvider as exc:
        form.client_secret = ""
        return _form_page(
            request, user, form, creating=False, errors=exc.errors, row=row, status_code=422
        )
    await provider_service.update(db, app_state(request).keyring, user, row, values)
    return RedirectResponse("/admin/providers?notice=saved", status_code=303)


async def _toggle(request: Request, db: AsyncSession, user: User, provider_id: str, enabled: bool):
    row = await _db_provider(request, db, provider_id)
    try:
        await provider_service.set_enabled(db, app_state(request).providers, user, row, enabled)
    except Refused as exc:
        return await _list_page(request, db, user, error=str(exc), status_code=409)
    return RedirectResponse(
        f"/admin/providers?notice={'enabled' if enabled else 'disabled'}", status_code=303
    )


@router.post("/providers/{provider_id}/enable")
async def enable_provider(
    request: Request,
    provider_id: str,
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    return await _toggle(request, db, user, provider_id, True)


@router.post("/providers/{provider_id}/disable")
async def disable_provider(
    request: Request,
    provider_id: str,
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    return await _toggle(request, db, user, provider_id, False)


@router.post("/providers/{provider_id}/delete")
async def delete_provider(
    request: Request,
    provider_id: str,
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    row = await _db_provider(request, db, provider_id)
    try:
        await provider_service.delete(db, app_state(request).providers, user, row)
    except Refused as exc:
        return await _list_page(request, db, user, error=str(exc), status_code=409)
    return RedirectResponse("/admin/providers?notice=deleted", status_code=303)


@router.post("/providers/{provider_id}/test")
async def test_provider(
    request: Request,
    provider_id: str,
    user: User = Depends(admin_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    registry = app_state(request).providers
    config = next((c for c in await registry.configs(db) if c.id == provider_id), None)
    if config is None:
        raise HTTPException(404, "provider not found")
    try:
        message, ok = await registry.build(config).check(), True
    except ProviderError as exc:
        cause = exc.__cause__
        message = str(cause) if isinstance(cause, BlockedURL) else str(exc)
        ok = False
    audit.record(db, user, "provider.test", provider_id, {"ok": ok})
    await db.commit()
    return render(
        request, "admin/test_result.html", user=user, provider=config, ok=ok, message=message
    )


@router.get("/audit")
async def audit_page(
    request: Request, user: User = Depends(admin_page_user), db: AsyncSession = Depends(get_db)
):
    return render(request, "admin/audit.html", user=user, events=await audit.recent(db))
