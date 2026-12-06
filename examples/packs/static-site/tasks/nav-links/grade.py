import sys
from html.parser import HTMLParser
from pathlib import Path

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

class Node:
    def __init__(self, tag, attrs, parent):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.data = []

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes = []
        self.stack = []
    def handle_starttag(self, tag, attrs):
        parent = self.stack[-1] if self.stack else None
        node = Node(tag.lower(), attrs, parent)
        idx = len(self.nodes)
        self.nodes.append(node)
        if parent is not None:
            self.nodes[parent].children.append(idx)
        if node.tag not in VOID:
            self.stack.append(idx)
    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag.lower() not in VOID and self.stack:
            self.stack.pop()
    def handle_endtag(self, tag):
        tag = tag.lower()
        while self.stack:
            idx = self.stack.pop()
            if self.nodes[idx].tag == tag:
                break
    def handle_data(self, data):
        if self.stack:
            self.nodes[self.stack[-1]].data.append(data)

def text_of(parser, idx):
    node = parser.nodes[idx]
    return "".join(node.data + [text_of(parser, child) for child in node.children])

def descendants(parser, idx):
    out = []
    for child in parser.nodes[idx].children:
        out.append(child)
        out.extend(descendants(parser, child))
    return out

html = Path("index.html").read_text() if Path("index.html").exists() else ""
parser = Parser()
parser.feed(html)
navs = [i for i, n in enumerate(parser.nodes) if n.tag == "nav"]
errors = []
if len(navs) != 1:
    errors.append(f"expected exactly one nav, found {len(navs)}")
links = []
if navs:
    links = [i for i in descendants(parser, navs[0]) if parser.nodes[i].tag == "a"]
    got = [(parser.nodes[i].attrs.get("href", ""), " ".join(text_of(parser, i).split())) for i in links]
    want = [("#home", "Home"), ("#about", "About"), ("#contact", "Contact")]
    if got != want:
        errors.append(f"nav links mismatch: {got!r}")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS")
