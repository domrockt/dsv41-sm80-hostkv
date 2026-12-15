#!/usr/bin/env python3
"""make_charts.py - draw the charts in this directory from docs/data/*.json (standard library only).

Every chart is written twice, for the light and the dark theme of GitHub.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e6e6e6", "s": ["#257de0", "#f47230", "#00b894"], "mute": "#b5b5b5"},
    "dark": {"bg": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#333333", "s": ["#338ced", "#e76624", "#00a888"], "mute": "#6b6b6b"},
}
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""
KINDS = (("code", "Code"), ("structured", "Structured (JSON, YAML, CSV)"), ("prose", "Prose"))


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, color, size=13, anchor="start", weight=400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{esc(s)}</text>'


def frame(w, h, t, title, sub, body, desc) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" {FONT}>'
            f'<title>{esc(title)}</title><desc>{esc(desc)}</desc><rect width="{w}" height="{h}" rx="8" fill="{t["bg"]}"/>'
            + txt(28, 36, title, t["ink"], 18, weight=600) + txt(28, 58, sub, t["soft"]) + "".join(body) + "</svg>\n")


def lines(t, title, sub, series, top, step, ref=None) -> str:
    """series: list of (name, {streams: value}, end label offset)."""
    w, h, left, right, up, down = 860, 440, 72, 70, 112, 52
    x = lambda c: left + (c - 1) / 19 * (w - left - right)  # noqa: E731
    y = lambda v: h - down - v / top * (h - up - down)  # noqa: E731
    b = []
    lx = 28
    for i, (name, _, _) in enumerate(series):
        b.append(f'<line x1="{lx}" y1="83" x2="{lx + 18}" y2="83" stroke="{t["s"][i]}" stroke-width="3" stroke-linecap="round"/>')
        b.append(txt(lx + 26, 87.5, name, t["ink"]))
        lx += 26 + 7.2 * len(name) + 26
    for v in range(0, top + 1, step):
        b.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{w - right}" y2="{y(v):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        b.append(txt(left - 10, y(v) + 4.5, f"{v:,}", t["soft"], 12, "end"))
    for c in (1, 4, 8, 12, 16, 20):
        b.append(txt(x(c), h - down + 20, str(c), t["soft"], 12, "middle"))
    b.append(txt((left + w - right) / 2, h - 12, "parallel streams", t["soft"], 12, "middle"))
    if ref:
        at, label = ref
        b.append(f'<line x1="{x(at):.1f}" y1="{up}" x2="{x(at):.1f}" y2="{h - down}" stroke="{t["soft"]}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        b.append(txt(x(at) + 8, up + 20, label, t["soft"], 12))
    for i, (_, d, dy) in enumerate(series):
        pts = " ".join(f"{x(c):.1f},{y(d[c]):.1f}" for c in sorted(d))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{t["s"][i]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        last = max(d)
        b.append(f'<circle cx="{x(last):.1f}" cy="{y(d[last]):.1f}" r="5" fill="{t["s"][i]}" stroke="{t["bg"]}" stroke-width="2"/>')
        b.append(txt(x(last) + 11, y(d[last]) + 4.5 + dy, f"{d[last]:,.0f}", t["ink"], 13, weight=600))
    return frame(w, h, t, title, sub, b, "; ".join(f"{n}: " + ", ".join(f"{c}={d[c]:.0f}" for c in sorted(d)) for n, d, _ in series))


def bars(t, title, sub, rows, top) -> str:
    """rows: list of (label, value, shown value, highlighted)."""
    w, left = 860, 250
    h = 84 + 44 * len(rows) + 12
    b = []
    for i, (label, v, shown, hot) in enumerate(rows):
        cy, n = 84 + 44 * i + 16, max(6.0, v / top * (w - left - 110))
        b.append(txt(left - 14, cy + 4.5, label, t["ink"], 13, "end"))
        b.append(f'<path d="M{left},{cy - 10} h{n - 4:.1f} a4,4 0 0 1 4,4 v12 a4,4 0 0 1 -4,4 h-{n - 4:.1f} z" fill="{t["s"][0] if hot else t["mute"]}"/>')
        b.append(txt(left + n + 10, cy + 4.5, shown, t["ink"], 13, weight=600))
    return frame(w, h, t, title, sub, b, "; ".join(f"{a}: {s}" for a, _, s, _ in rows))


def table(name: str, test: str) -> dict:
    out: dict = {}
    for r in json.loads((DATA / name).read_text(encoding="utf-8"))["rows"]:
        if r.get("test", test) == test:
            out.setdefault(r["kind"], {})[r["streams"]] = r["total"]
    out["mean"] = {c: sum(out[k][c] for k, _ in KINDS) / 3 for c in out["code"]}
    return out


def main() -> None:
    short, deep = table("decode-short.json", "short"), table("decode-long.json", "long")
    for theme, t in THEMES.items():
        charts = {
            "decode-by-kind": lines(t, "Decode throughput by kind of text", "Total tok/s, short prompts, 512 output tokens",
                                    [(n, short[k], 0) for k, n in KINDS], 2500, 500),
            "decode-spill": lines(t, "When the context no longer fits on the GPUs",
                                  "Total tok/s, mean of code, structured output and prose",
                                  [("Short prompts", short["mean"], 0), ("About 287k tokens of own context per stream", deep["mean"], 0)],
                                  2500, 500, (6.5, "more than 1.8M tokens: KV is also read from host RAM")),
            "reload": bars(t, "Bringing a 115k-token session back", "Time to first token, lower is better", [
                ("Recomputed", 9.0, "about 9 s", False), ("NVMe, after a restart", 0.89, "0.86-0.92 s", True),
                ("NVMe tier", 0.58, "0.56-0.60 s", True), ("RAM tier", 0.485, "0.45-0.52 s", True)], 9.0),
        }
        for name, svg in charts.items():
            (HERE / f"{name}-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
