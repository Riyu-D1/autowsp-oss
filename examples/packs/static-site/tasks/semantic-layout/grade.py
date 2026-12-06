import sys
from html.parser import HTMLParser
from pathlib import Path

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sequence = []
    def handle_starttag(self, tag, attrs):
        self.sequence.append(tag.lower())

html = Path("index.html").read_text() if Path("index.html").exists() else ""
parser = Parser()
parser.feed(html)
errors = []
positions = {}
for tag in ("header", "nav", "main", "footer"):
    if tag not in parser.sequence:
        errors.append(f"missing <{tag}>")
    else:
        positions[tag] = parser.sequence.index(tag)
if len(positions) == 4 and not (positions["header"] < positions["nav"] < positions["main"] < positions["footer"]):
    errors.append(f"semantic elements out of order: {positions}")
if "h1" not in parser.sequence:
    errors.append("missing <h1>")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS")
