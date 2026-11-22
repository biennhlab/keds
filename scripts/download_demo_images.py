"""Download source photographs for a functional demo gallery."""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

from PIL import Image

URLS = {
    "dog.jpg": "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    "cats.png": "https://raw.githubusercontent.com/huggingface/transformers/main/tests/fixtures/tests_samples/COCO/000000039769.png",
    "bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    "football.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
    "dog1.jpg": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg",
    "dog2.jpg": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg",
}

# IDs, source URLs and average hashes from the NLVR2 dev metadata.
CIRR_IMAGES = {
    "dev-105-0-img1.png": ("https://c1.staticflickr.com/4/3946/15368916487_7063f08a82_b.jpg", "ffe7c38384040480"),
    "dev-105-1-img1.png": ("https://c1.staticflickr.com/4/3945/15452888118_d1f36db7fb_b.jpg", "ffcfc783010c040c"),
    "dev-287-0-img0.png": ("https://farm4.staticflickr.com/3955/15502564831_a2d6362f95_b.jpg", "c0e0f8f838f4f6ff"),
    "dev-661-0-img0.png": ("https://farm4.staticflickr.com/3105/2679045200_1e83c5df22.jpg", "1e3e1e7c1e423c1c"),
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
    p.add_argument("--cirr", action="store_true", help="Download four verified CIRR val images for a demo")
    args = p.parse_args()
    root = Path(args.output or ("data/cirr-demo" if args.cirr else "data/demo"))
    root.mkdir(parents=True, exist_ok=True)
    report = []
    sources = CIRR_IMAGES if args.cirr else {name: (url, None) for name, url in URLS.items()}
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

