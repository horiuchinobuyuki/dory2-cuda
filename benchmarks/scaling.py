"""Render throughput and tail latency for the K=2 serving baselines."""

import csv
import math

from serving import CONFIGS, HERE

C_D2C = "#059669"
C_VLLM = "#d97706"
C_LLAMA = "#7e22ce"


def render():
    with (HERE / "serving.csv").open() as f:
        rows = list(csv.DictReader(f))
    # Match engine colors with overview.svg: Green = d2c, Orange = vLLM, Purple = llama.cpp
    # Dashed + hollow circle = BF16; Solid + filled circle = Quantized
    palette = [C_D2C, C_D2C, C_VLLM, C_VLLM, C_LLAMA, C_LLAMA]
    W, H = 880, 340
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Aggregate decode throughput and TTFT P95 against concurrency at K=2">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #1f2328; font-size: 11px; }',
        "    .title { font-size: 13.5px; font-weight: 600; }",
        "    .tick { font-size: 10px; fill: #57606a; }",
        "    .axis { font-size: 11px; font-weight: 500; fill: #24292f; }",
        "  </style>",
        f'  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <line x1="440" y1="48" x2="440" y2="322" stroke="#eaeef2" stroke-width="1.2"/>',
    ]
    for j, (label, color) in enumerate(zip(CONFIGS.values(), palette)):
        x = 26 + 142 * j
        is_bf16 = j % 2 == 0
        dash = 'stroke-dasharray="5 3"' if is_bf16 else ""
        fill = "#ffffff" if is_bf16 else color
        parts.append(
            f'  <path d="M{x} 26 h24" stroke="{color}" stroke-width="2.2" {dash}/>'
            f'<circle cx="{x + 12}" cy="26" r="3.4" stroke="{color}" stroke-width="1.6" fill="{fill}"/>'
            f'<text x="{x + 30}" y="30" style="font-weight:{"500" if is_bf16 else "600"};fill:{color}">{label}</text>'
        )
    for left, key, title, step, scale in [
        (
            58,
            "aggregate_decode_tok_s",
            "Aggregate decode throughput (tok/s)",
            max(
                200,
                100
                * math.ceil(
                    max(float(r["aggregate_decode_tok_s"]) for r in rows) / 400
                ),
            ),
            1,
        ),
        (498, "ttft_ms_p95", "TTFT P95 (seconds, lower is faster)", 6, 1000),
    ]:
        parts.append(f'  <text class="title" x="{left}" y="66">{title}</text>')
        for t in range(5):
            y = 274 - t * 46
            parts.append(
                f'  <path d="M{left} {y} h345" stroke="#eaeef2"/><text class="tick" x="{left - 9}" y="{y + 3.5}" text-anchor="end">{t * step}</text>'
            )
        parts.append(
            f'  <line x1="{left}" y1="90" x2="{left}" y2="274" stroke="#8c959f" stroke-width="1.1"/>'
        )
        parts.append(
            f'  <line x1="{left}" y1="274" x2="{left + 345}" y2="274" stroke="#8c959f" stroke-width="1.1"/>'
        )
        for i, c in enumerate([1, 2, 4, 8, 16, 32]):
            xp = left + i * 69
            parts.append(
                f'  <line x1="{xp}" y1="274" x2="{xp}" y2="278" stroke="#8c959f"/><text class="tick" x="{xp}" y="292" text-anchor="middle">{c}</text>'
            )
        for j, (label, color) in enumerate(zip(CONFIGS.values(), palette)):
            series = [
                float(row[key]) / scale for row in rows if row["configuration"] == label
            ]
            assert len(series) == 6
            points = [
                (left + 69 * i, 274 - 46 * v / step) for i, v in enumerate(series)
            ]
            pairs = " ".join(f"{x},{y:.2f}" for x, y in points)
            is_bf16 = j % 2 == 0
            dash = 'stroke-dasharray="5 3"' if is_bf16 else ""
            sw = "2.5" if not is_bf16 else "1.9"
            op = "0.78" if is_bf16 else "1.0"
            parts.append(
                f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}" opacity="{op}" points="{pairs}" {dash}/>'
            )
            for (x, y), v in zip(points, series):
                fill = "#ffffff" if is_bf16 else color
                parts.append(
                    f'  <circle cx="{x}" cy="{y:.2f}" r="{3.7 if is_bf16 else 3.8}" stroke-width="1.7" stroke="{color}" fill="{fill}"><title>{label}: {v:.2f}</title></circle>'
                )
        parts.append(
            f'  <text class="axis" x="{left + 172}" y="318" text-anchor="middle">Concurrent requests (C)</text>'
        )
    parts.append("</svg>\n")
    (HERE / "scaling.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    render()
