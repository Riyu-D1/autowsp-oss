"""Extract a markdown table from a cpu_smoke bench_report.json."""
import json
import sys

rep = json.load(open(sys.argv[1]))
rows = rep["compress"]["rows"]
res = rep["methods"]
print("| method | val KL | val acc | loop | refusal | payload bpw | repair-incl bpw | state |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for name in rep["methods"]:
    r = rows.get(name, {})
    m = res.get(name, {})
    if "error" in m:
        print(f"| {name} | — | — | — | — | — | — | error |")
        continue
    def f(x, n=4):
        return f"{x:.{n}f}" if isinstance(x, (int, float)) else "—"
    print(f"| {name} | {f(r.get('kl'))} | {f(r.get('accuracy'))} "
          f"| {f(m.get('loop_rate'))} | {f(m.get('refusal_rate'))} "
          f"| {f(r.get('linear_bpw'), 3)} | {f(r.get('linear_bpw_with_repair'), 3)} "
          f"| {r.get('state', '?')} |")
vetoed = {n: r.get("veto") for n, r in rows.items() if r.get("veto")}
if vetoed:
    print("\nvetoed:")
    for n, v in vetoed.items():
        print(f"- {n}: {v}")
print("\ncertified:", rep.get("certified", {}).get("autowsp_certified_win"))
print("duplicate_edit_groups:", rep.get("duplicate_edit_groups"))
