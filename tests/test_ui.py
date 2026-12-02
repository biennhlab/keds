import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from keds.api.proxy import GradioUploadProgressMiddleware, PublicSchemeMiddleware
from keds.utils.config import load_config


def test_demo_examples_use_cirr_queries_with_both_images_in_the_gallery(tmp_path):
    from scripts.run_demo import demo_examples

    report = tmp_path / "quality.json"
    report.write_text(json.dumps({"categories": {"everyday": {"gallery": {"gallery_id": "demo"}}}}))
    examples = demo_examples(report)
    manifest = json.loads(Path("configs/cirr_demo.json").read_text(encoding="utf-8"))
    expected_queries = {(entry["reference_id"], entry["modification"]) for entry in manifest["examples"]}
    assert len(expected_queries) > 1
    for entry in manifest["examples"]:
        assert {entry["reference_id"], entry["target_id"]} <= manifest["images"].keys()
    for gallery_id in ("cirr-demo", "cirr"):
        assert {(entry["reference_id"], entry["modification"])
                for entry in examples if entry["gallery_id"] == gallery_id} == expected_queries
    assert all(entry["gallery_id"] != "demo" for entry in examples)


def test_product_workspace_and_gradio_share_the_ui_mount(monkeypatch):
    import gradio as gr

    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    product_spec = importlib.util.spec_from_file_location("keds_product", Path("app/product_ui.py"))
    product = importlib.util.module_from_spec(product_spec)
    product_spec.loader.exec_module(product)
    app = FastAPI()
    examples = [{"modification": "with </script> on it", "gallery_id": "dress", "reference_id": "example"}]
    product.mount_product(app, load_config(), examples)
    with gr.Blocks(analytics_enabled=False) as lab:
        gr.Markdown("KEDs Lab")
    app = gr.mount_gradio_app(app, lab, path="/ui")
    app.add_middleware(PublicSchemeMiddleware, scheme="https")
    with TestClient(app, base_url="http://public.example") as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/ui/"
        page = client.get("/ui/")
        assert page.status_code == 200
        assert 'id="query-fields"' in page.text and 'id="image-dialog"' in page.text
        settings = page.text.split('<script id="product-settings" type="application/json">')[1].split("</script>")[0]
        model = json.loads(settings)
        assert model["examples"] == examples
        assert model["comparison"]["profile"] == "gallery_union_text"
        comparisons = model["comparison"]["examples"]
        assert len({row["query_id"] for row in comparisons}) == 5
        assert all(row["reference_id"] != row["target_id"] for row in comparisons)
        assert 'id="p4-result-grid"' in page.text and 'id="target-outcome"' in page.text
        assert "</script>" not in settings
        for asset in ("product.css", "product.js"):
            response = client.get("/ui/product/" + asset)
            assert response.status_code == 200 and response.content
        assert client.get("/ui/config").json()["root"] == "https://public.example/ui"
        lab_page = client.get("/ui/?view=lab")
        assert lab_page.status_code == 200 and "KEDs Lab" in lab_page.text
    lab.close()


def test_gradio_interface_builds_without_loading_a_second_model():
    path = Path("app/gradio_app.py")
    spec = importlib.util.spec_from_file_location("keds_gradio", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.create_demo("http://127.0.0.1:8000")
    config = demo.get_config_file()
    assert sum(c["type"] == "gallery" for c in config["components"]) == 2
    assert any(c["type"] == "image" for c in config["components"])
    reference = next(c for c in config["components"] if c["type"] == "image")
    assert reference["props"]["type"] == "filepath" and reference["props"].get("image_mode") is None
    demo.close()


def test_orphaned_upload_progress_does_not_intercept_valid_upload():
    app = FastAPI()
    app.add_middleware(GradioUploadProgressMiddleware)

    @app.get("/ui/gradio_api/upload_progress")
    def progress(upload_id: str):
        return {"tracked": upload_id}

    with TestClient(app) as client:
        path = "/ui/gradio_api/upload_progress"
        orphaned = client.get(path, params={"upload_id": "undefined"})
        assert orphaned.status_code == 200
        assert orphaned.headers["content-type"].startswith("text/event-stream")
        assert orphaned.text.startswith(":") and "done" not in orphaned.text
        assert client.get(path, params={"upload_id": "live"}).json() == {"tracked": "live"}


def test_example_and_refresh_recover_without_existing_gradio_session(tmp_path, monkeypatch):
    import gradio as gr

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("keds_gradio_presets", Path("app/gradio_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    png = io.BytesIO()
    Image.new("RGB", (8, 8), color="white").save(png, format="PNG")
    galleries = [{"gallery_id": "dress", "count": 3817, "version": "active"}]
    examples = [{"label": "dress 2", "gallery_id": "dress", "reference_id": "real",
                 "modification": "is lighter colored"},
                {"label": "missing", "gallery_id": "dress", "reference_id": "missing",
                 "modification": "another caption"},
                {"label": "CIRR", "gallery_id": "cirr", "reference_id": "unavailable",
                 "modification": "another caption"}]

    def backend(request):
        match request.url.path:
            case "/api/v1/gallery":
                return httpx.Response(200, json=galleries)
            case "/api/v1/model/info":
                return httpx.Response(200, json={"model_version": "test"})
            case "/api/v1/gallery/dress/images/real":
                assert request.url.params["version"] == "active"
                return httpx.Response(200, content=png.getvalue())
            case "/api/v1/gallery/dress/images/missing":
                return httpx.Response(404, json={"detail": "not found"})
        raise AssertionError(request.url)

    monkeypatch.setattr(module, "httpx", SimpleNamespace(
        Client=lambda **kwargs: httpx.Client(transport=httpx.MockTransport(backend), **kwargs),
        HTTPError=httpx.HTTPError, TimeoutException=httpx.TimeoutException))
    demo = module.create_demo(examples=examples)
    app = gr.mount_gradio_app(FastAPI(), demo, path="/ui")
    with TestClient(app) as client:
        # The browser was already displaying `dress`; the new worker has empty choices.
        refreshed = client.post("/ui/gradio_api/run/refresh",
                                json={"data": ["dress"], "session_hash": "old-browser"})
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["data"][0]["value"] == "dress"
        assert refreshed.json()["data"][4]["choices"] == [["dress 2", "dress 2"], ["missing", "missing"]]
        preset = client.post("/ui/gradio_api/run/load_example", json={"data": ["dress 2"]})
        assert preset.status_code == 200, preset.text
        preview, caption, gallery, status, *_ = preset.json()["data"]
        assert Path(preview["path"]).is_file()
        assert caption == "is lighter colored"
        assert gallery["value"] == "dress" and gallery["choices"] == [["Fashion-IQ · Đầm · 3,817 ảnh", "dress"]]
        assert "Đã tải ví dụ" in status
        invalid = client.post("/ui/gradio_api/run/load_example", json={"data": ["missing"]})
        assert invalid.status_code == 200, invalid.text
        data = invalid.json()["data"]
        assert all(data[i] == {"__type__": "update"} for i in (0, 1, 2))
        assert "Chưa tải được ví dụ" in data[3]
        assert data[4:] == [[], [], None]
    demo.close()


def test_search_only_fetches_images_from_the_ranked_gallery_generation(tmp_path, monkeypatch):
    import gradio as gr

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("keds_gradio_result_paths", Path("app/gradio_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    png = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(png, format="PNG")
    outcome = {"gallery_id": "cirr-demo", "gallery_version": "ranked", "latency_ms": 15, "results": [
        {"rank": 1, "image_id": "other", "score": .9, "image_url": "/api/v1/gallery/shirt/images/other?version=ranked"},
        {"rank": 2, "image_id": "old", "score": .6, "image_url": "/api/v1/gallery/cirr-demo/images/old?version=old"},
        {"rank": 3, "image_id": "right", "score": .5, "image_url": "/api/v1/gallery/cirr-demo/images/right?version=ranked"},
    ]}

    def backend(request):
        if request.url.path == "/api/v1/search":
            assert b"cirr-demo" in request.read()
            return httpx.Response(200, json=outcome)
        assert request.url.path == "/api/v1/gallery/cirr-demo/images/right"
        assert request.url.params["version"] == "ranked"
        return httpx.Response(200, content=png.getvalue())

    monkeypatch.setattr(module, "httpx", SimpleNamespace(
        Client=lambda **kwargs: httpx.Client(transport=httpx.MockTransport(backend), **kwargs),
        HTTPError=httpx.HTTPError, TimeoutException=httpx.TimeoutException, Timeout=httpx.Timeout))
    demo = module.create_demo(initial_galleries=[{"gallery_id": "cirr-demo", "count": 4}])
    app = gr.mount_gradio_app(FastAPI(), demo, path="/ui")
    with TestClient(app) as client:
        base = "/ui/gradio_api"
        upload = client.post(base + "/upload", files={"files": ("reference.png", png.getvalue(), "image/png")})
        data = [{"path": upload.json()[0], "meta": {"_type": "gradio.FileData"}},
                "show it from <above>", "cirr-demo", 3, "keds", .5, 16, "E0"]
        response = client.post(base + "/run/run_search", json={"data": data})
        assert response.status_code == 200, response.text
        images, _, status = response.json()["data"]
        assert [image["caption"] for image in images] == ["#3 · Cosine 0.5000\nright"]
        assert "2 ảnh chưa tải được" in status and "&lt;above&gt;" in status
        outcome["results"] = []
        empty = client.post(base + "/run/run_search", json={"data": data})
        assert empty.status_code == 200, empty.text
        assert empty.json()["data"][0] == []
        assert "Không tìm thấy ảnh phù hợp" in empty.json()["data"][2]
    demo.close()


@pytest.mark.parametrize("forwarded_host", [False, True])
def test_proxy_https_config_and_real_gradio_upload(tmp_path, monkeypatch, forwarded_host):
    """Reproduce Modal's plain HTTP hop and verify Gradio uses HTTPS URLs."""
    import gradio as gr

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("keds_gradio_proxy", Path("app/gradio_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.create_demo()
    app = gr.mount_gradio_app(FastAPI(), demo, path="/ui")
    app.add_middleware(PublicSchemeMiddleware, scheme="https")
    headers = {"x-forwarded-proto": "http"}
    if forwarded_host:
        headers["x-forwarded-host"] = "public.example"
    with TestClient(app, base_url="http://public.example") as client:
        config = client.get("/ui/config", headers=headers).json()
        assert config["root"] == "https://public.example/ui"
        assert client.get("/ui/", headers=headers).status_code == 200
        content = io.BytesIO()
        Image.new("RGB", (8, 8), color="blue").save(content, format="PNG")
        uploaded = client.post("/ui/gradio_api/upload", headers=headers,
                               files={"files": ("reference.png", content.getvalue(), "image/png")})
        assert uploaded.status_code == 200, uploaded.text
        uploaded_path = uploaded.json()[0]
        response = client.get("/ui/gradio_api/file=" + uploaded_path, headers=headers)
        assert response.status_code == 200
        assert response.content == content.getvalue()
    demo.close()


def test_reuploaded_image_reuses_the_existing_preview_cache(tmp_path):
    spec = importlib.util.spec_from_file_location("keds_gradio_upload_cache", Path("app/gradio_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = tmp_path / "upload.tmp"
    preview = tmp_path / "preview.jpg"
    original.write_bytes(b"photo bytes")
    preview.write_bytes(original.read_bytes())
    modified = preview.stat().st_mtime_ns
    module._publish_uploads([original], [preview])
    assert preview.read_bytes() == b"photo bytes"
    assert preview.stat().st_mtime_ns == modified
    assert not original.exists()

    original.write_bytes(b"photo bytes")
    preview.write_bytes(b"incomplete")
    module._publish_uploads([original], [preview])
    assert preview.read_bytes() == b"photo bytes"
    assert list(tmp_path.iterdir()) == [preview]

