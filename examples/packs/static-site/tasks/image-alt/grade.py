import sys
from html.parser import HTMLParser
from pathlib import Path

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
    def handle_starttag(self, tag, attrs):
        self.tags.append((tag.lower(), dict(attrs)))

html = Path("index.html").read_text() if Path("index.html").exists() else ""
parser = Parser()
parser.feed(html)
images = [a for t, a in parser.tags if t == "img"]
errors = []
if len(images) != 1:
    errors.append(f"expected exactly one image, found {len(images)}")
if images:
    img = images[0]
    if img.get("src") != "hero.jpg":
        errors.append("image src is not hero.jpg")
    if "skyline" not in img.get("alt", "").lower():
        errors.append("image alt text does not mention skyline")
    for key in ("width", "height"):
        try:
            if int(img.get(key, "0")) <= 0:
                raise ValueError
        except ValueError:
            errors.append(f"image {key} is not a positive integer")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS")
