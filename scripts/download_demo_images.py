"""Download source photographs for a functional demo gallery."""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

from PIL import Image

CIRR_DEMO_MANIFEST = Path(__file__).resolve().parents[1] / "configs/cirr_demo.json"

URLS = {
    "dog.jpg": "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    "cats.png": "https://raw.githubusercontent.com/huggingface/transformers/main/tests/fixtures/tests_samples/COCO/000000039769.png",
    "bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    "football.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
    "dog1.jpg": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg",
    "dog2.jpg": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg",
}


def verify(data, name, expected_hash=None):
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    if expected_hash is None:
        return
    with Image.open(io.BytesIO(data)) as image:
        pixels = list(image.convert("L").resize((8, 8), Image.Resampling.LANCZOS).getdata())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel > average else "0" for pixel in pixels)
    if f"{int(bits, 2):016x}" != expected_hash:
        raise ValueError(f"{name} does not match the original NLVR2 image hash")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output")
    p.add_argument("--cirr", action="store_true", help="Download verified CIRR val images for the demo gallery")
    args = p.parse_args()
    root = Path(args.output or ("data/cirr-demo" if args.cirr else "data/demo"))
    root.mkdir(parents=True, exist_ok=True)
    report = []
    if args.cirr:
        manifest = json.loads(CIRR_DEMO_MANIFEST.read_text(encoding="utf-8"))
        sources = {f"{image_id}.png": (image["url"], image["hash"]) for image_id, image in manifest["images"].items()}
    else:
        sources = {name: (url, None) for name, url in URLS.items()}
    for name, (url, expected_hash) in sources.items():
        path = root / name
        exists = path.is_file()
        if exists:
            data = path.read_bytes()
        else:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 KEDs research demo"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        verify(data, name, expected_hash)
        if not exists:
            path.write_bytes(data)
        report.append({"name": name, "source": url, "sha256": hashlib.sha256(data).hexdigest()})
    if args.cirr:
        (root / "image_ids.json").write_text(json.dumps([Path(name).stem for name in sources]), encoding="utf-8")
    target = Path("reports/cirr_demo_images.json" if args.cirr else "reports/demo_images.json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validated {len(report)} real photographs in {root}")

