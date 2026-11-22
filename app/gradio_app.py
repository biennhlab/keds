from __future__ import annotations

import io
import logging
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import gradio as gr
import httpx
from PIL import Image, ImageOps

ASSETS = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

HEADER = """
<a class="keds-skip" href="#keds-workspace">Đến vùng tìm ảnh</a>
<div class="keds-brand" translate="no"><span class="keds-mark" aria-hidden="true"></span>KEDs</div>
"""

INTRO = """
<div class="keds-intro-copy">
    <h1>Tìm ảnh theo mô tả</h1>
    <p>Dùng ảnh tham chiếu và mô tả bằng tiếng Anh để tìm ảnh trong bộ sưu tập.</p>
</div>
<div class="keds-intro-meta">
    <strong lang="en">Composed Image Retrieval</strong>
    <span translate="no">CLIP ViT-L/14 · CC3M 500K</span>
</div>
"""

VIEWER = """
<dialog id="keds-viewer" aria-labelledby="keds-viewer-title">
    <div class="keds-viewer-header">
        <h2 id="keds-viewer-title" aria-live="polite">Xem ảnh</h2>
        <button type="button" data-viewer="close" autofocus>Đóng</button>
    </div>
    <img width="960" height="640" alt="">
    <p class="keds-viewer-error" role="status" hidden>Không tải được ảnh. Hãy đóng và mở lại.</p>
    <div class="keds-viewer-controls">
        <button type="button" data-viewer="previous">Ảnh trước</button>
        <a data-viewer="original" target="_blank" rel="noopener">Mở ảnh đầy đủ</a>
        <button type="button" data-viewer="next">Ảnh sau</button>
    </div>
</dialog>
"""


def _check(response):
    if response.is_success:
        return
    try:
        detail = response.json().get("detail")
    except (TypeError, ValueError, AttributeError):
        detail = None
    message = {
        404: "Ảnh hoặc bộ sưu tập đã thay đổi. Hãy làm mới bộ sưu tập và thử lại.",
        413: "Ảnh vượt giới hạn dung lượng hoặc kích thước. Hãy chọn ảnh nhỏ hơn.",
        422: "Ảnh hoặc mô tả không hợp lệ. Hãy kiểm tra định dạng và độ dài.",
        503: "Model hoặc bộ sưu tập chưa sẵn sàng. Hãy thử lại sau.",
    }.get(response.status_code, "Máy chủ chưa thể xử lý yêu cầu. Hãy thử lại.")
    if response.status_code == 422 and isinstance(detail, str):
        message += f" ({detail})"
    request_id = response.headers.get("x-request-id")
    raise gr.Error(f"{message} Mã yêu cầu {request_id}." if request_id else message)


def _photo(response):
    _check(response)
    with Image.open(io.BytesIO(response.content)) as decoded:
        return ImageOps.exif_transpose(decoded).convert("RGB")


def _gallery_choices(galleries):
    names = {"demo": "Ảnh đời thường", "cirr": "CIRR · Validation", "cirr-demo": "CIRR · Bộ ảnh mẫu",
             "dress": "Fashion-IQ · Đầm", "shirt": "Fashion-IQ · Sơ mi", "toptee": "Fashion-IQ · Áo",
             "fashion-demo-dress-32": "Fashion-IQ · Đầm (mẫu)",
             "fashion-demo-shirt-32": "Fashion-IQ · Sơ mi (mẫu)",
             "fashion-demo-toptee-32": "Fashion-IQ · Áo (mẫu)"}
    return [(f"{names.get(row['gallery_id'], row['gallery_id'])} · {row['count']:,} ảnh", row["gallery_id"])
            for row in galleries]


def _service(state, message):
    return (f'<span class="keds-service {state}" role="status">'
            f'<span aria-hidden="true"></span>{escape(message)}</span>')


def _message(state, title, description, *, field=None):
    focus = f' data-focus="{field}"' if field else ""
    hint = ' id="keds-error-tip"' if field else ""
    role = "alert" if state == "error" else "status"
    return (f'<div class="keds-message {state}" role="{role}"{focus}>'
            f'<div class="keds-message-icon" aria-hidden="true"></div>'
            f'<h3>{escape(title)}</h3><p{hint}>{escape(description)}</p></div>')


def _summary(output, items, top_k):
    gallery = escape(output["gallery_id"])
    description = escape(output["modification"])
    missing = len(output["results"]) - len(items)
    if not items and missing:
        return _message("error", "Chưa tải được ảnh kết quả",
                        "Đã xếp hạng ảnh nhưng ảnh không còn khả dụng. Hãy làm mới bộ sưu tập và thử lại.")
    if not items:
        return _message("empty", "Không tìm thấy ảnh phù hợp",
                        f"Bộ sưu tập {output['gallery_id']} không còn ảnh sau khi loại ảnh tham chiếu. "
                        "Hãy chọn bộ sưu tập khác.")
    note = f" · {missing} ảnh chưa tải được" if missing else ""
    return (f'<div class="keds-summary" role="status">'
            f'<div><strong>{len(items)} / {int(top_k)} ảnh</strong> · <span translate="no">{gallery}</span>{note}'
            f'<span class="keds-latency">API {output["latency_ms"]:,.0f}&nbsp;ms</span></div>'
            f'<p lang="en">{description}</p></div>')


def _result_photo(client, gallery_id, version, row):
    image_id = row["image_id"]
    path = f"/api/v1/gallery/{gallery_id}/images/{image_id}?version={version}"
    if row["image_url"] != path:
        logger.warning("Skipping result with mismatched image URL (gallery=%s, rank=%s)", gallery_id, row["rank"])
        return None
    try:
        photo = _photo(client.get(path, timeout=15))
    except (gr.Error, httpx.HTTPError, OSError, ValueError):
        logger.warning("Could not load result image (gallery=%s, rank=%s)", gallery_id, row["rank"])
        return None
    cosine = row.get("score_type", "cosine").startswith("cosine")
    label = "Cosine" if cosine else "Relevance"
    score = f"#{row['rank']} · {label} {row['score']:.4f}"
    if not cosine and row.get("cosine_score") is not None:
        score += f" · Cosine {row['cosine_score']:.4f}"
    return photo, f"{score}\n{image_id}"


def _publish_uploads(files, destinations):
    """Keep Gradio's content-addressed previews readable throughout a re-upload."""
    for source, destination in zip(map(Path, files), map(Path, destinations), strict=True):
        if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
            # Publish cross-volume copies atomically as well.
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
                staged_path = Path(staged.name)
                try:
                    with source.open("rb") as data:
                        shutil.copyfileobj(data, staged)
                    staged.close()
                    os.replace(staged_path, destination)
                finally:
                    staged.close()
                    staged_path.unlink(missing_ok=True)
        source.unlink(missing_ok=True)


def create_demo(api_url="http://127.0.0.1:8000", *, upload_mb=10, defaults=None, examples=(),
                experimental=False, initial_galleries=()):
    if os.name == "nt":
        from gradio import routes

        # Gradio 5.49.1 falls back to a background shutil.move when Windows
        # refuses to rename onto an existing path. That copy truncates the live preview.
        routes.move_uploaded_files_to_cache = _publish_uploads
    api_url = api_url.rstrip("/")
    defaults = defaults or {}
    examples_by_label = {row["label"]: row for row in examples}
    max_text_length = defaults.get("max_text_length", 500)
    max_top_k = min(50, defaults.get("max_top_k", 50))

    idle = _message("empty", "Kết quả sẽ hiện ở đây",
                    "Tải ảnh hoặc chọn một ví dụ, sau đó bấm Tìm ảnh để xem các kết quả được xếp hạng.")

    def get_galleries(client):
        response = client.get("/api/v1/gallery")
        _check(response)
        return response.json()

    def example_choices(galleries):
        ids = {row["gallery_id"] for row in galleries}
        return [label for label, row in examples_by_label.items() if row["gallery_id"] in ids]

    def refresh(current=None):
        try:
            with httpx.Client(base_url=api_url, timeout=20, trust_env=False) as client:
                galleries = get_galleries(client)
                model = client.get("/api/v1/model/info")
                info = model.json() if model.is_success else {}
            ids = [row["gallery_id"] for row in galleries]
            first = next((name for name in ids if name == "dress" or name.startswith("fashion-demo-dress-")),
                         ids[0] if ids else None)
            service = _service("ready", "Sẵn sàng tìm kiếm")
            if not info:
                service = _service("unavailable", "Model chưa sẵn sàng")
            elif not ids:
                service = _service("unavailable", "Chưa có bộ sưu tập")
            profiles = info.get("available_rag_profiles", ["E0"]) if experimental else ["E0"]
            presets = example_choices(galleries)
            return (gr.update(choices=_gallery_choices(galleries), value=current if current in ids else first),
                    info, gr.update(choices=profiles, value="E0"), service,
                    gr.update(choices=presets, visible=bool(presets)))
        except (gr.Error, httpx.HTTPError, ValueError):
            return (gr.skip(), gr.skip(), gr.skip(),
                    _service("unavailable", "Mất kết nối · Bấm làm mới"), gr.skip())

    def load_example(label):
        if label is None:
            return (gr.skip(),) * 7
        example = examples_by_label.get(label) if isinstance(label, str) else None
        try:
            if example is None:
                raise gr.Error("Hãy chọn lại ví dụ từ danh sách.")
            gallery_id = example["gallery_id"]
            with httpx.Client(base_url=api_url, timeout=20, trust_env=False) as client:
                galleries = get_galleries(client)
                gallery_row = next((row for row in galleries if row["gallery_id"] == gallery_id), None)
                if gallery_row is None:
                    raise gr.Error("Bộ sưu tập của ví dụ chưa có. Hãy thử một ví dụ khác.")
                path = f"/api/v1/gallery/{gallery_id}/images/{example['reference_id']}"
                photo = _photo(client.get(path, params={"version": gallery_row["version"]}
                                         if gallery_row.get("version") else None))
        except (gr.Error, httpx.HTTPError, OSError, ValueError) as exc:
            message = exc.message if isinstance(exc, gr.Error) else "Hãy thử lại hoặc chọn ví dụ khác."
            return (gr.skip(), gr.skip(), gr.skip(), _message("error", "Chưa tải được ví dụ", message),
                    [], [], None)
        return (photo, example["modification"], gr.update(choices=_gallery_choices(galleries), value=gallery_id),
                _message("empty", "Đã tải ví dụ", "Bấm Tìm ảnh để chạy truy vấn."), [], [], None)

    def validate(image, text, gallery_id, top_k):
        if not image:
            return _message("error", "Cần ảnh tham chiếu", "Tải một ảnh lên hoặc chọn ví dụ.",
                            field="keds-reference")
        if not (text or "").strip():
            return _message("error", "Cần mô tả thay đổi", "Nhập bằng tiếng Anh phần bạn muốn thay đổi.",
                            field="keds-modification")
        if len(text.strip()) > max_text_length:
            return _message("error", "Mô tả quá dài", f"Rút gọn mô tả còn tối đa {max_text_length} ký tự.",
                            field="keds-modification")
        if not gallery_id:
            return _message("error", "Cần chọn bộ sưu tập", "Chọn nơi tìm ảnh hoặc bấm Làm mới.",
                            field="keds-gallery")
        if top_k is None or not 1 <= top_k <= max_top_k:
            return _message("error", "Số kết quả ngoài phạm vi", f"Nhập số từ 1 đến {max_top_k}.",
                            field="keds-top-k")
        return None

    def search_api(image, text, gallery_id, top_k, mode, alpha, knowledge_k, rag_profile, progress,
                   completed=0, stages=2):
        progress((completed, stages), desc="Đang xếp hạng ảnh…", unit="giai đoạn")
        try:
            with httpx.Client(base_url=api_url, timeout=httpx.Timeout(300, connect=10), trust_env=False) as client:
                with open(image, "rb") as original:
                    response = client.post("/api/v1/search",
                        data={"modification": text, "gallery_id": gallery_id, "top_k": int(top_k),
                              "mode": mode, "alpha": float(alpha), "knowledge_k": int(knowledge_k),
                              "rag_profile": rag_profile},
                        files={"image": (Path(image).name, original)})
                _check(response)
                output = response.json()
                if output["gallery_id"] != gallery_id:
                    raise gr.Error("Máy chủ trả về sai bộ sưu tập. Hãy làm mới và thử lại.")
                rows = output["results"]
                items = []
                if rows:
                    progress((completed + 1, stages), desc="Đang tải ảnh kết quả…", unit="giai đoạn")
                    with ThreadPoolExecutor(max_workers=min(6, len(rows))) as pool:
                        pending = [pool.submit(_result_photo, client, gallery_id, output["gallery_version"], row)
                                   for row in rows]
                        for future in pending:
                            item = future.result()
                            if item:
                                items.append(item)
        except httpx.TimeoutException as exc:
            raise gr.Error("Tìm kiếm quá thời gian chờ. Hãy thử lại.") from exc
        except FileNotFoundError as exc:
            raise gr.Error("Ảnh tham chiếu hết hiệu lực. Hãy tải lại ảnh hoặc chọn lại ví dụ.") from exc
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Retrieval request failed (%s)", type(exc).__name__)
            raise gr.Error("Không đọc được kết quả từ máy chủ. Hãy thử lại.") from exc
        output["modification"] = text
        progress((completed + 2, stages), desc="Đang hiển thị kết quả…", unit="giai đoạn")
        return items, output, _summary(output, items, top_k)

    def run_search(image, text, gallery_id, top_k, mode, alpha, knowledge_k, rag_profile="E0",
                   progress=gr.Progress()):
        error = validate(image, text, gallery_id, top_k)
        if error:
            return [], None, error
        try:
            return search_api(image, text.strip(), gallery_id, top_k, mode, alpha, knowledge_k,
                              rag_profile, progress)
        except gr.Error as exc:
            return [], None, _message("error", "Chưa tìm được ảnh", exc.message)

    def compare(image, text, gallery_id, top_k, alpha, knowledge_k, rag_profile="E0", progress=gr.Progress()):
        error = validate(image, text, gallery_id, top_k)
        if error:
            return [], [], None, error
        try:
            baseline, _, _ = search_api(image, text.strip(), gallery_id, top_k, "fusion", alpha,
                                         knowledge_k, "E0", progress, stages=4)
            composed, details, status = search_api(image, text.strip(), gallery_id, top_k, "keds", alpha,
                                                    knowledge_k, rag_profile, progress, completed=2, stages=4)
            return baseline, composed, details, status
        except gr.Error as exc:
            return [], [], None, _message("error", "Chưa so sánh được kết quả", exc.message)

    def begin():
        return ([], [], None, _message("loading", "Đang tìm ảnh…",
                                     "KEDs đang xử lý truy vấn. Lần tìm đầu tiên có thể lâu hơn."),
                gr.update(interactive=False), gr.update(interactive=False))

    def recover():
        return [], [], None, _message("error", "Truy vấn chưa hoàn tất",
                                     "Hãy tải lại ảnh tham chiếu hoặc chọn lại ví dụ rồi bấm Tìm ảnh.")

    def unlock():
        return gr.update(interactive=True), gr.update(interactive=True)

    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="violet",
                           font=["Segoe UI", "system-ui", "sans-serif"])
    presets = example_choices(initial_galleries)
    with gr.Blocks(title="KEDs | Tìm ảnh theo mô tả", theme=theme, delete_cache=(3600, 3600),
                   css_paths=ASSETS / "workspace.css", js=(ASSETS / "workspace.js").read_text(encoding="utf-8"),
                   head='<meta name="theme-color" content="#f6f4fa">', analytics_enabled=False) as demo:
        with gr.Row(elem_id="keds-masthead"):
            gr.HTML(HEADER, elem_id="keds-brand")
            service = gr.HTML(_service("waiting", "Đang kết nối…"), elem_id="keds-service")
        gr.HTML(INTRO, elem_id="keds-intro")
        with gr.Row(equal_height=False, elem_id="keds-workspace"):
            with gr.Column(elem_id="keds-query", min_width=0):
                with gr.Row(elem_id="keds-query-heading"):
                    gr.HTML('<h2>Truy vấn</h2>', elem_classes="keds-panel-heading")
                    refresh_button = gr.Button("Làm mới bộ sưu tập", size="sm", elem_id="keds-refresh")
                with gr.Column(elem_id="keds-inputs", min_width=0):
                    example = gr.Dropdown(presets, value=None, label="Ví dụ truy vấn", visible=bool(presets),
                                          elem_id="keds-example")
                    gr.HTML('<p id="keds-reference-label" class="keds-field-label">Ảnh tham chiếu</p>')
                    reference = gr.Image(type="filepath", image_mode=None, format="png",
                                         sources=["upload", "clipboard"], label="Ảnh tham chiếu", show_label=False,
                                         show_download_button=False, height=150, elem_id="keds-reference")
                    gr.HTML(f'<p id="keds-reference-help" class="keds-help">JPEG, PNG, WebP hoặc BMP · '
                            f'tối đa {upload_mb}&nbsp;MiB</p>')
                    modification = gr.Textbox(label="Mô tả thay đổi", info="Viết bằng tiếng Anh.",
                                              lines=2, max_lines=5, max_length=max_text_length,
                                              placeholder="Ví dụ: make it blue with longer sleeves…",
                                              elem_id="keds-modification")
                    gallery = gr.Dropdown(choices=_gallery_choices(initial_galleries), value=None,
                                          label="Bộ sưu tập đích", min_width=0, elem_id="keds-gallery")
                with gr.Row(elem_id="keds-actions", equal_height=False):
                    top_k = gr.Number(value=min(5, max_top_k), step=1, precision=0, min_width=0,
                                      label="Top-K", elem_id="keds-top-k")
                    search = gr.Button("Tìm ảnh", variant="primary", elem_id="keds-search")
            with gr.Column(elem_id="keds-board", min_width=0):
                gr.HTML('<h2>Kết quả tìm kiếm</h2>'
                        '<p>Chọn ảnh để xem lớn. Điểm tương đồng dùng để xếp hạng.</p>',
                        elem_classes="keds-panel-heading")
                status = gr.HTML(idle, elem_id="keds-status")
                results = gr.Gallery(label="Kết quả theo thứ hạng", show_label=False, interactive=False,
                                     columns=3, object_fit="contain", format="png", elem_id="keds-results",
                                     elem_classes="keds-photo-grid")
        with gr.Accordion("So sánh và thiết lập nghiên cứu", open=False, elem_id="keds-settings",
                          elem_classes="keds-disclosure"):
            mode = gr.Dropdown(choices=[("KEDs BEST", "keds"), ("Chỉ ảnh", "image"), ("Chỉ văn bản", "text"),
                                        ("CLIP fusion", "fusion"), ("Phi-M", "phi_m"), ("Phi-A", "phi_a")],
                               value="keds", label="Phương pháp")
            rag_profile = gr.Dropdown(["E0"], value="E0", visible=experimental,
                                      label="Profile RAG", info="E0 là cấu hình mặc định.")
            with gr.Row():
                alpha = gr.Slider(0, 1, value=defaults.get("alpha", 0.5), label="Alpha · trọng số Phi-M")
                knowledge_k = gr.Dropdown([4, 8, 16, 32], value=defaults.get("knowledge_k", 16),
                                          label="Số láng giềng CC3M")
            comparison = gr.Button("So sánh CLIP fusion và KEDs", elem_id="keds-compare")
            baseline_results = gr.Gallery(label="CLIP fusion", columns=3, object_fit="contain", interactive=False,
                                          elem_id="keds-baseline", elem_classes="keds-photo-grid")
        with gr.Accordion("Chi tiết truy vấn và model", open=False, elem_classes="keds-disclosure"):
            details = gr.JSON(label="Truy vấn")
            inspector = gr.JSON(label="Model")
        gr.HTML(VIEWER, elem_id="keds-viewer-host")

        refresh_outputs = [gallery, inspector, rag_profile, service, example]
        clear_outputs = [baseline_results, results, details, status]
        buttons = [search, comparison]
        refresh_button.click(refresh, [gallery], refresh_outputs, preprocess=False, queue=False,
                             show_progress_on=service)
        demo.load(refresh, [gallery], refresh_outputs, preprocess=False, queue=False, api_name=False,
                  show_progress="hidden")
        example.input(load_example, [example], [reference, modification, gallery, status, *clear_outputs[:3]],
                      preprocess=False, queue=False, trigger_mode="always_last", show_progress_on=reference)
        search_event = search.click(begin, outputs=[*clear_outputs, *buttons], queue=False,
                                    api_name=False, show_progress="hidden").success(
            run_search, [reference, modification, gallery, top_k, mode, alpha, knowledge_k, rag_profile],
            [results, details, status], concurrency_limit=1, concurrency_id="inference", api_name="run_search",
            show_progress_on=results)
        compare_event = comparison.click(begin, outputs=[*clear_outputs, *buttons], queue=False,
                                         api_name=False, show_progress="hidden").success(
            compare, [reference, modification, gallery, top_k, alpha, knowledge_k, rag_profile],
            clear_outputs, concurrency_limit=1, concurrency_id="inference", api_name="compare",
            show_progress_on=results)
        for event in (search_event, compare_event):
            event.failure(recover, outputs=clear_outputs, queue=False, api_name=False, show_progress="hidden")
            event.then(unlock, outputs=buttons, queue=False, api_name=False, show_progress="hidden")
    return demo


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    create_demo(args.api_url).launch(server_name="127.0.0.1", server_port=args.port, max_file_size=10 * 1024**2)
