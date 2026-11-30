import pytest
from fastapi import HTTPException

from bookcam_server.models import Library, LibraryMember, User
from bookcam_server.permissions import ROLE_PERMISSIONS, Permission, authorize


# (b) Database test over permissions.py. Iterates `Permission` programmatically, so a new
# permission added without updating `ROLE_PERMISSIONS` (and these assertions) fails here.
def test_role_permissions_cover_every_permission():
    assert ROLE_PERMISSIONS["viewer"] == frozenset({Permission.LIBRARY_READ})
    assert ROLE_PERMISSIONS["writer"] == frozenset(
        {
            Permission.LIBRARY_READ,
            Permission.CAPTURES_WRITE,
            Permission.BOOKS_WRITE,
            Permission.BOOKS_DELETE,
            Permission.REFINE_RUN,
        }
    )
    assert ROLE_PERMISSIONS["owner"] == frozenset(Permission)

    for permission in Permission:
        holders = [role for role, perms in ROLE_PERMISSIONS.items() if permission in perms]
        assert holders, f"{permission} is not granted to any role"


async def _create(browser, name="Home"):
    return await browser.post("/api/libraries", json={"name": name})


async def test_creator_is_owner_and_sees_the_library_listed(signed_in):
    resp = await _create(signed_in)
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == "Home" and body["role"] == "owner"

    listing = (await signed_in.client.get("/api/libraries")).json()
    assert [(lib["name"], lib["role"]) for lib in listing] == [("Home", "owner")]


# (c) A non-member gets 404 from GET /api/libraries/{id}; a member with an insufficient role
# gets 403 for a permission check that is not `library:read` (every member passes that one).
async def test_non_member_gets_404(app, idp, signed_in):
    created = (await _create(signed_in)).json()

    other = type(signed_in)(app, idp)
    try:
        idp.identity = {**idp.identity, "sub": "u-2", "email": "bob@example.com", "name": "Bob"}
        await other.login()
        resp = await other.client.get(f"/api/libraries/{created['id']}")
        assert resp.status_code == 404
        assert (await other.client.get("/api/libraries")).json() == []
    finally:
        await other.aclose()


async def test_member_without_permission_is_403_not_library_read(app, signed_in):
    created = (await _create(signed_in)).json()
    async with app.state.bookcam.sessionmaker() as db:
        viewer = User(email="viewer@example.com", name="Viewer")
        db.add(viewer)
        await db.flush()
        db.add(LibraryMember(library_id=created["id"], user_id=viewer.id, role="viewer"))
        await db.commit()

        member = await authorize(db, viewer, created["id"], Permission.LIBRARY_READ)
        assert member.role == "viewer"

        with pytest.raises(HTTPException) as exc_info:
            await authorize(db, viewer, created["id"], Permission.CAPTURES_WRITE)
        assert exc_info.value.status_code == 403


# (d) The 10th library succeeds; the 11th fails with a clear error.
async def test_library_limit_is_enforced(signed_in):
    for i in range(10):
        resp = await _create(signed_in, name=f"Library {i}")
        assert resp.status_code == 201, resp.text
    resp = await _create(signed_in, name="One too many")
    assert resp.status_code == 422
    assert "too many" in resp.json()["detail"]


async def test_html_form_create_and_list(signed_in):
    resp = await signed_in.post("/libraries", data={"name": "Home"})
    assert resp.status_code == 200 and "Home" in resp.text and "owner" in resp.text

    page = await signed_in.client.get("/libraries")
    assert "Home" in page.text


async def test_html_detail_page_shows_role_and_hides_from_non_members(app, idp, signed_in):
    created = (await _create(signed_in)).json()
    detail = await signed_in.client.get(f"/libraries/{created['id']}")
    assert detail.status_code == 200 and "owner" in detail.text

    other = type(signed_in)(app, idp)
    try:
        idp.identity = {**idp.identity, "sub": "u-3", "email": "eve@example.com", "name": "Eve"}
        await other.login()
        resp = await other.client.get(f"/libraries/{created['id']}")
        assert resp.status_code == 404
    finally:
        await other.aclose()


async def test_anonymous_cannot_use_library_api(browser):
    assert (await browser.client.get("/api/libraries")).status_code == 401
    assert (await browser.post("/api/libraries", json={"name": "x"})).status_code == 401


async def test_cross_site_requests_cannot_create_libraries(signed_in):
    body = {"name": "x"}
    assert (await signed_in.client.post("/api/libraries", json=body)).status_code == 403


async def test_db_rows_match_the_created_library(app, signed_in):
    created = (await _create(signed_in)).json()
    async with app.state.bookcam.sessionmaker() as db:
        library = await db.get(Library, created["id"])
        assert library is not None and library.name == "Home"
        member = await db.get(LibraryMember, (created["id"], library.created_by))
        assert member is not None and member.role == "owner"
