import threading

import pytest
from werkzeug.serving import make_server

from tests.fixtures.synthetic_data import (
    SYNTHETIC_DISTRESS_TEXT,
    SYNTHETIC_NORMAL_TEXT,
    make_dummy_jpeg_bytes,
)


def test_flask_endpoints_mock_mode(tmp_path, monkeypatch):
    """Test Flask routes, /api/classify, /api/further_classify, and /api/xai_keywords using mock inference."""
    monkeypatch.setenv("ESMS_TESTING_MOCK", "true")
    import importlib
    import src.app.app as app_mod

    importlib.reload(app_mod)
    monkeypatch.setattr(app_mod, "UPLOAD_TMP", str(tmp_path))
    client = app_mod.app.test_client()

    # Landing and selection routes
    assert client.get("/").status_code == 200
    assert client.get("/select").status_code == 200
    assert client.get("/unimodal").status_code == 200
    assert client.get("/multimodal").status_code == 200

    # Normal text-only submission -> verify /result trace shows MB_BINARY
    r_norm = client.post("/api/classify", data={"text": SYNTHETIC_NORMAL_TEXT})
    assert r_norm.status_code == 200
    j_norm = r_norm.get_json()
    assert j_norm["status"] == "ok"
    assert j_norm["label"] == 0
    assert j_norm["mode"] == "text"

    res_page = client.get("/result")
    assert res_page.status_code == 200
    assert b"MB_BINARY" in res_page.data
    assert b"RESNET_BINARY" not in res_page.data

    # Stage 2 should reject Normal result
    r_reject = client.post("/api/further_classify")
    assert r_reject.status_code == 400

    # Multimodal distress submission -> Stage 1 -> Stage 2 -> /detailed -> /api/xai_keywords
    img_buf = make_dummy_jpeg_bytes()
    r_multi = client.post(
        "/api/classify",
        data={
            "text": SYNTHETIC_DISTRESS_TEXT,
            "image": (img_buf, "synthetic_test.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert r_multi.status_code == 200
    j_multi = r_multi.get_json()
    assert j_multi["status"] == "ok"
    assert j_multi["label"] == 1
    assert j_multi["mode"] == "multimodal"

    r_stage2 = client.post("/api/further_classify")
    assert r_stage2.status_code == 200
    j_stage2 = r_stage2.get_json()
    assert j_stage2["status"] == "ok"
    assert j_stage2["disorder"] == "Anxiety"

    det_page = client.get("/detailed")
    assert det_page.status_code == 200
    assert b"Mistral-7B" not in det_page.data
    assert b"C:\\DATA" not in det_page.data

    # Verify previously unreachable /api/xai_keywords route responds 200
    r_xai = client.get("/api/xai_keywords")
    assert r_xai.status_code == 200
    assert len(r_xai.get_json()["top_words"]) > 0


@pytest.mark.playwright
def test_browser_multimodal_flow(tmp_path, monkeypatch):
    """End-to-end Playwright browser test using synthetic fixtures and mock inference mode."""
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    monkeypatch.setenv("ESMS_TESTING_MOCK", "true")
    import importlib
    import src.app.app as app_mod

    importlib.reload(app_mod)
    server = make_server("127.0.0.1", 5055, app_mod.app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    img_path = tmp_path / "synthetic_input.jpg"
    img_path.write_bytes(make_dummy_jpeg_bytes().getvalue())

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto("http://127.0.0.1:5055/multimodal")
            page.fill("textarea#txt", SYNTHETIC_DISTRESS_TEXT)
            page.set_input_files("input#img-in", str(img_path))
            page.wait_for_selector("button#clf-btn:not([disabled])", timeout=5000)
            page.click("button#clf-btn")
            page.wait_for_url("http://127.0.0.1:5055/result", timeout=15000)
            assert "Mental Disorder Detected" in page.content()

            further_btn = page.locator("button.btn-further")
            assert further_btn.count() == 1
            further_btn.first.click()
            page.wait_for_url("http://127.0.0.1:5055/detailed", timeout=15000)
            content = page.content()
            assert "Anxiety" in content
            assert "Mistral-7B" not in content
            browser.close()
    finally:
        server.shutdown()
