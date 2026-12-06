import sys
from html.parser import HTMLParser
from pathlib import Path

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.footer_depth = 0
        self.footer_count = 0
        self.footer_text = []
        self.footer_links = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() == "footer":
            self.footer_count += 1
            self.footer_depth += 1
        elif self.footer_depth and tag.lower() == "a":
            self.footer_links.append(dict(attrs).get("href", ""))
    def handle_endtag(self, tag):
        if tag.lower() == "footer" and self.footer_depth:
            self.footer_depth -= 1
    def handle_data(self, data):
        if self.footer_depth:
            self.footer_text.append(data)

html = Path("index.html").read_text() if Path("index.html").exists() else ""
parser = Parser()
parser.feed(html)
text = " ".join("".join(parser.footer_text).split())
errors = []
if parser.footer_count != 1:
    errors.append(f"expected one footer, found {parser.footer_count}")
if "© 2025 Ada Lovelace" not in text:
    errors.append(f"footer text mismatch: {text!r}")
if "mailto:ada@example.com" not in parser.footer_links:
    errors.append("missing mailto link in footer")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS")
