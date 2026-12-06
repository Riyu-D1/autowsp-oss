import re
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
css = Path("styles.css").read_text() if Path("styles.css").exists() else ""
parser = Parser()
parser.feed(html)
links = [a for t, a in parser.tags if t == "link"]
errors = []
if not any(a.get("href") == "styles.css" and "stylesheet" in a.get("rel", "").lower().split() for a in links):
    errors.append("missing stylesheet link to styles.css")
compact = re.sub(r"\s+", "", css.lower())
if not re.search(r"body\{[^}]*font-family:", compact):
    errors.append("styles.css does not set font-family on body")
if not re.search(r"(^|[}\s])nav\{", compact):
    errors.append("styles.css has no nav rule")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS")
