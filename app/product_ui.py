"""Serve the search workspace alongside the existing Gradio mount."""

import json
from pathlib import Path
from urllib.parse import parse_qs

from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from keds.utils.io import read_json

PRODUCT = Path(__file__).resolve().parent / "product"
COMPARISON = PRODUCT.parents[1] / "configs/p4_demo.json"


class ProductPage:
    def __init__(self, app, page):
        self.app = app
        self.page = page

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] in ("GET", "HEAD"):
            if scope["path"] == "/":
                return await RedirectResponse("/ui/")(scope, receive, send)
            if scope["path"] == "/ui/":
                query = parse_qs(scope["query_string"].decode("latin-1"))
                if query.get("view") != ["lab"]:
                    return await HTMLResponse(self.page, headers={"Cache-Control": "no-cache"})(scope, receive, send)
        return await self.app(scope, receive, send)


def mount_product(app, config, examples):
    comparison = read_json(COMPARISON)
    settings = {
        "maxUploadMb": config["api"]["max_upload_mb"],
        "maxPixels": config["api"]["max_image_pixels"],
        "maxTopK": min(50, config["api"]["max_top_k"]),
        "maxTextLength": config["inference"]["max_text_length"],
        "examples": examples,
        "comparison": comparison,
    }
    data = json.dumps(settings, ensure_ascii=False).replace("<", r"\u003c")
    page = (PRODUCT / "index.html").read_text(encoding="utf-8").replace("<!-- product-settings -->", data)
    app.mount("/ui/product", StaticFiles(directory=PRODUCT / "assets"), name="product-assets")
    app.add_middleware(ProductPage, page=page)
