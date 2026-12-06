import json
from html.parser import HTMLParser
from pathlib import Path

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms = []
        self.form_stack = []
    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attrs = dict(attrs)
        if tag == "form":
            self.forms.append({"attrs": attrs, "input": [], "textarea": [], "button": []})
            self.form_stack.append(len(self.forms) - 1)
        elif self.form_stack and tag in {"input", "textarea", "button"}:
            self.forms[self.form_stack[-1]][tag].append(attrs)
    def handle_endtag(self, tag):
        if tag.lower() == "form" and self.form_stack:
            self.form_stack.pop()

html = Path("index.html").read_text() if Path("index.html").exists() else ""
parser = Parser()
parser.feed(html)

def score_form(form):
    inputs = form["input"]
    textareas = form["textarea"]
    buttons = form["button"]
    checks = [
        form["attrs"].get("action") == "/contact",
        form["attrs"].get("method", "").lower() == "post",
        any(a.get("name") == "name" and a.get("type", "text").lower() == "text" for a in inputs),
        any(a.get("name") == "email" and a.get("type", "").lower() == "email" for a in inputs),
        any(a.get("name") == "message" for a in textareas),
        any(a.get("type", "").lower() == "submit" for a in inputs + buttons),
    ]
    return sum(checks) / len(checks)

score = max((score_form(form) for form in parser.forms), default=0.0)
print(json.dumps({"score": score}))
raise SystemExit(0 if score == 1.0 else 1)
