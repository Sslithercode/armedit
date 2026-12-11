import re
import warnings

import pytest
with warnings.catch_warnings():   # starlette nags to use httpx2; the project pins httpx
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from dashboard import server


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


def test_page_and_assets_are_served_offline(client):
    html = client.get("/").text
    for s in ("Original", "Edited", "Test set", "Active during the episode", "Save as new model"):
        assert s in html or s in client.get("/static/app.js").text
    assert "cdn" not in html.lower()
    assert client.get("/static/vendor/three.module.min.js").status_code == 200


def test_page_modules_reference_only_vendored_code(client):
    for f in ("app.js", "agent.js", "viewer.js", "style.css", "vendor/OrbitControls.js"):
        r = client.get(f"/static/{f}")
        assert r.status_code == 200, f
        urls = [u for u in re.findall(r"https?://[^\s'\"]+", r.text) if not u.startswith("http://www.w3.org/")]
        assert "cdn." not in r.text.lower() and not urls, (f, urls)   # only XML namespace names, nothing fetched
    assert "from './three.module.min.js'" in client.get("/static/vendor/OrbitControls.js").text


def test_new_request_view_present(client):
    html = client.get("/").text
    for i in ("new-request", "nr-network", "nr-upload", "nr-description", "nr-environment", "nr-request", "nr-ask",
              "nr-start"):
        assert f'id="{i}"' in html, i
    assert re.search(r'<script type="module" src="/static/agent\.js"></script>', html)
    assert html.index("/static/app.js") < html.index("/static/agent.js")   # agent.js uses window.armlens from app.js
    r = client.get("/static/agent.js")
    assert r.status_code == 200
    assert not re.findall(r"https?://", r.text) and "cdn." not in r.text.lower()
    found = re.findall(r"""['"`](/[^'"`\s]*)""", r.text)   # every path-like string literal
    assert found and all(p.startswith("/api/") for p in found), found


def test_tabs_home_screen_and_viewer_header(client):
    html = client.get("/").text
    for i in ("tab-saved", "tab-new", "home", "home-list", "main-view", "v-back", "pick-task", "pick-edit"):
        assert f'id="{i}"' in html, i
    assert 'id="nr-open"' not in html                                  # the old New request button is gone
    assert re.search(r'id="tab-saved" href="#saved"', html) and re.search(r'id="tab-new" href="#new-request"', html)
    assert re.search(r'<main class="body" id="main-view" hidden>', html)
    assert re.search(r'<main class="body home" id="home" hidden>', html)       # the page opens on New request
    assert html.index('id="tab-new"') < html.index('id="tab-saved"')       # New request is the left tab
    assert html.index('id="home"') < html.index('id="main-view"')
    assert html.index('id="pick-task"') > html.index('id="main-view"')    # the pickers live in the viewer's header
    app = client.get("/static/app.js").text
    assert "showMain" in app and "openEdit" in app and "view/" in app
    assert "nr-open" not in client.get("/static/agent.js").text


def test_product_name_and_new_request_layout(client):
    html = client.get("/").text
    assert "<title>armedit</title>" in html and "<b>armedit</b>" in html
    assert "armlens" not in html.lower()                                   # the old name is not shown anywhere
    assert 'id="nr-back"' not in html and 'id="nr-where"' not in html      # no breadcrumb row on this view
    assert html.count(">New request<") == 2                               # the tab, and the run view's way back
    assert re.search(r'<button class="btn tall" id="nr-new" type="button" hidden>', html)   # hidden on the form
    for i in ("nr-title", "nr-sub", "nr-upload-btn", "nr-runs", "nr-runs-empty", "nr-runs-count"):
        assert f'id="{i}"' in html, i
    assert "Runs you start appear here, newest first." in html
    js = client.get("/static/agent.js").text
    assert "__upload" not in js and "nr-upload-btn" in js                # Upload is a button, not a select option
    assert "nr-back" not in js
