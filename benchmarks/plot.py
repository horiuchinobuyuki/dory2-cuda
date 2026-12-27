"""Generate benchmarks/overview.svg from measured benchmark JSON and CSV files."""

import csv
import json
import statistics
from pathlib import Path

from baselines import combine

HERE = Path(__file__).resolve().parent

C_D2C = "#059669"
C_VLLM = "#d97706"
C_LLAMA = "#7e22ce"


def load_engine_points():
    timings = json.loads((HERE / "timings.json").read_text())
    for tag in ("nv", "lq", "db", "dq", "dn", "df"):
        timings[tag] = json.loads((HERE / "serving" / f"{tag}-speed.json").read_text())[
            "rows"
        ]

    def decode_tps(key):
        rows = timings[key]
        return statistics.median(255.0 / r["decode_window"] for r in rows)

    by_engine = {}
    for r in combine():
        by_engine.setdefault((r["engine"], int(r["rep"])), []).append(int(r["correct"]))

    def acc(engine, reps):
        vals = [v for rep in reps for v in by_engine[engine, rep]]
        assert len(vals) == 600 * len(reps)
        return 100.0 * sum(vals) / len(vals)

    specs = [
        ("llama", "g1/llama-bf16-per_loop-bf16-short-2-0", "BF16", C_LLAMA),
        ("vllm", "g1/vllm-bf16-per_loop-bf16-short-2-0", "BF16", C_VLLM),
        ("vllm-nvfp4", "nv", "NVFP4", C_VLLM),
        ("llama-q5_k_m", "lq", "Q5_K_M", C_LLAMA),
        ("d2c", "db", "BF16", C_D2C),
        ("d2c-fp8", "df", "FP8", C_D2C),
        ("d2c-nvfp4", "dn", "NVFP4", C_D2C),
        ("d2c-q5h", "dq", "Q5H", C_D2C),
    ]
    out = {}
    for eng, tkey, quant, color in specs:
        out[eng] = {
            "id": eng,
            "quant": quant,
            "color": color,
            "tps": decode_tps(tkey),
            "greedy": acc(eng, [-1]),
            "sampling": acc(eng, [1, 2, 3]),
        }
    return out


def load_loop_points():
    lt = json.loads((HERE / "loop-timings.json").read_text())
    rows_by_cfg = {}
    with (HERE / "loops.csv").open() as f:
        for r in csv.DictReader(f):
            rows_by_cfg.setdefault(r["config"], []).append(r)

    out = {}
    for cfg in ["11", "22", "33", "44", "14", "24"]:
        sub = rows_by_cfg[cfg]
        t16 = lt[f"speed-0-{cfg}-16384"]
        out[cfg] = {
            "cfg": cfg,
            "ttft_ms": t16["first_text_ms"],
            "tps_16k": t16["tokens_per_second"],
            "em": 100.0 * sum(int(r["exact"]) for r in sub) / len(sub),
            "f1": 100.0 * sum(float(r["f1"]) for r in sub) / len(sub),
        }
    return out


def render_svg():
    engines = load_engine_points()
    loops = load_loop_points()

    W, H = 880, 405
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="d2c speed and accuracy benchmarks">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #1f2328; }',
        "    .title { font-size: 13.5px; font-weight: 600; }",
        "    .sub { font-size: 11px; fill: #57606a; }",
        "    .axis { font-size: 11px; font-weight: 500; fill: #24292f; }",
        "    .tick { font-size: 10px; fill: #57606a; }",
        "    .lbl { font-size: 11px; font-weight: 600; }",
        "    .lbl-sub { font-size: 10px; fill: #57606a; font-weight: 400; }",
        "    .legend { font-size: 10.5px; fill: #24292f; }",
        "    .eng-leg { font-size: 11px; font-weight: 600; }",
        "    .badge { font-size: 10.5px; font-weight: 600; fill: #065f46; }",
        "  </style>",
        "  <defs>",
        '    <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_D2C}"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <line x1="440" y1="20" x2="440" y2="385" stroke="#eaeef2" stroke-width="1.2"/>',
    ]

    # ---------------- Left Panel: Engine Color + Direct Quantization Labels ----------------
    lx0, lx1 = 52, 418
    ly0, ly1 = 80, 338  # Aligned baseline with Right Panel (ry1 = 338)
    x_min, x_max = 85.0, 278.0
    y_min, y_max = 45.0, 85.0

    def lx(v):
        return lx0 + (v - x_min) / (x_max - x_min) * (lx1 - lx0)

    def ly(v):
        return ly1 - (v - y_min) / (y_max - y_min) * (ly1 - ly0)

    lines += [
        '  <text x="22" y="30" class="title">Decode throughput vs. 600-question accuracy (K=2)</text>',
        '  <text x="22" y="47" class="sub">4,096 + 256 tokens · Thinking ON for JNLI · RTX PRO 6000 Blackwell Max-Q</text>',
        # Engine color legend + Greedy/Sampling legend in header
        f'  <rect x="22" y="57" width="9" height="9" rx="2" fill="{C_D2C}"/>',
        f'  <text x="35" y="65.5" class="eng-leg" style="fill:{C_D2C}">d2c</text>',
        f'  <rect x="68" y="57" width="9" height="9" rx="2" fill="{C_VLLM}"/>',
        f'  <text x="81" y="65.5" class="eng-leg" style="fill:{C_VLLM}">vLLM</text>',
        f'  <rect x="124" y="57" width="9" height="9" rx="2" fill="{C_LLAMA}"/>',
        f'  <text x="137" y="65.5" class="eng-leg" style="fill:{C_LLAMA}">llama.cpp</text>',
        '  <line x1="204" y1="56" x2="204" y2="68" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <circle cx="218" cy="61.5" r="3.6" fill="#24292f"/>',
        '  <text x="226" y="65.5" class="legend">Greedy</text>',
        '  <circle cx="277" cy="61.5" r="3.4" fill="#ffffff" stroke="#24292f" stroke-width="1.8"/>',
        '  <text x="285" y="65.5" class="legend">Sampling (3×)</text>',
        f'  <rect x="{lx0}" y="{ly(74.2):.1f}" width="{lx1 - lx0}" height="{ly(68.4) - ly(74.2):.1f}" fill="#f0fdf4" opacity="0.85"/>',
    ]

    for yv in [45, 55, 65, 75, 85]:
        yp = ly(yv)
        lines.append(
            f'  <line x1="{lx0}" y1="{yp:.1f}" x2="{lx1}" y2="{yp:.1f}" stroke="#eaeef2" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 6}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>'
        )

    for xv in [100, 140, 180, 220, 260]:
        xp = lx(xv)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ly0}" x2="{xp:.1f}" y2="{ly1}" stroke="#f3f5f7" stroke-width="1"/>'
        )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ly1}" x2="{xp:.1f}" y2="{ly1 + 4}" stroke="#8c959f" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{xp:.1f}" y="{ly1 + 16}" text-anchor="middle" class="tick">{xv}</text>'
        )

    lines += [
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <text x="{(lx0 + lx1) / 2:.1f}" y="380" text-anchor="middle" class="axis">Decode throughput (tok/s, higher is faster →)</text>',
        f'  <text x="15" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 15 {(ly0 + ly1) / 2:.1f})" class="axis">Accuracy (%)</text>',
    ]

    # Fair quantized-to-quantized speedup arrow: vLLM NVFP4 -> d2c Q5H
    p_vnv = engines["vllm-nvfp4"]
    p_q5h = engines["d2c-q5h"]
    ratio = p_q5h["tps"] / p_vnv["tps"]
    ay = ly(55.0)
    mid_x = (lx(p_vnv["tps"]) + lx(p_q5h["tps"])) / 2
    lines += [
        f'  <line x1="{lx(p_vnv["tps"]) + 4:.1f}" y1="{ay:.1f}" x2="{lx(p_q5h["tps"]) - 6:.1f}" y2="{ay:.1f}" stroke="{C_D2C}" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arrow-green)"/>',
        f'  <rect x="{mid_x - 62:.1f}" y="{ay - 21:.1f}" width="124" height="17" rx="4" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>',
        f'  <text x="{mid_x:.1f}" y="{ay - 9:.1f}" text-anchor="middle" class="badge">{ratio:.2f}× vs vLLM NVFP4</text>',
    ]

    # Plot dots for all 8 configurations
    for e in engines.values():
        xp = lx(e["tps"])
        yg, ys = ly(e["greedy"]), ly(e["sampling"])
        c = e["color"]
        if e["id"] == "d2c-q5h":
            lines.append(
                f'  <circle cx="{xp:.1f}" cy="{yg:.1f}" r="9.5" fill="{c}" opacity="0.16"/>'
            )
            lines.append(
                f'  <circle cx="{xp:.1f}" cy="{ys:.1f}" r="9.5" fill="{c}" opacity="0.16"/>'
            )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{yg:.1f}" x2="{xp:.1f}" y2="{ys:.1f}" stroke="{c}" stroke-width="1.4" opacity="0.45"/>'
        )
        lines.append(
            f'  <circle cx="{xp:.1f}" cy="{yg:.1f}" r="4.3" fill="{c}" stroke="#ffffff" stroke-width="1.1"/>'
        )
        lines.append(
            f'  <circle cx="{xp:.1f}" cy="{ys:.1f}" r="4.0" fill="#ffffff" stroke="{c}" stroke-width="1.9"/>'
        )

    # Direct in-plot quantization callouts (alternating above/below so zero overlap!)
    def callout(eng_id, side, dx_line, dy_line, anchor, label_text=None, sub_text=None):
        e = engines[eng_id]
        xp = lx(e["tps"])
        y_ref = ly(e["greedy"]) if side == "top" else ly(e["sampling"])
        y_start = y_ref - 6 if side == "top" else y_ref + 6
        tx, ty_line = xp + dx_line, y_ref + dy_line
        lbl = label_text or e["quant"]
        sub = sub_text if sub_text is not None else f'{e["tps"]:.0f} tok/s'
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{y_start:.1f}" x2="{tx:.1f}" y2="{ty_line:.1f}" stroke="{e["color"]}" stroke-width="1" opacity="0.7"/>'
        )
        if side == "top":
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line - 14:.1f}" text-anchor="{anchor}" class="lbl" style="fill:{e["color"]}">{lbl}</text>'
            )
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line - 3:.1f}" text-anchor="{anchor}" class="lbl-sub">{sub}</text>'
            )
        else:
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line + 11:.1f}" text-anchor="{anchor}" class="lbl" style="fill:{e["color"]}">{lbl}</text>'
            )
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line + 22:.1f}" text-anchor="{anchor}" class="lbl-sub">{sub}</text>'
            )

    # Left cluster (105..148 tok/s): alternate bottom / top / bottom / top / right
    callout("llama", "bottom", -6, 18, "middle")        # 105 tok/s (Purple BF16)
    callout("vllm", "top", -6, -18, "middle")           # 118 tok/s (Orange BF16)
    callout("vllm-nvfp4", "bottom", 4, 18, "middle")    # 131 tok/s (Orange NVFP4)
    callout("llama-q5_k_m", "top", -2, -16, "middle")   # 146 tok/s (Purple Q5_K_M)

    # d2c BF16 (148 tok/s): project rightward into the wide open 150..215 tok/s space!
    e_db = engines["d2c"]
    xdb, ydb = lx(e_db["tps"]), (ly(e_db["greedy"]) + ly(e_db["sampling"])) / 2
    lines += [
        f'  <line x1="{xdb + 6:.1f}" y1="{ydb:.1f}" x2="{xdb + 20:.1f}" y2="{ydb:.1f}" stroke="{C_D2C}" stroke-width="1" opacity="0.7"/>',
        f'  <text x="{xdb + 23:.1f}" y="{ydb - 1:.1f}" class="lbl" style="fill:{C_D2C}">BF16</text>',
        f'  <text x="{xdb + 23:.1f}" y="{ydb + 10:.1f}" class="lbl-sub">{e_db["tps"]:.0f} tok/s</text>',
    ]

    # Right d2c quantized cluster (216, 247, 256 tok/s): alternate top / bottom / top
    callout("d2c-fp8", "top", -6, -16, "middle")        # 216 tok/s (Green FP8)
    callout("d2c-nvfp4", "bottom", -6, 18, "middle")    # 247 tok/s (Green NVFP4)
    callout("d2c-q5h", "top", 0, -18, "middle", "Q5H (default)")  # 256 tok/s (Green Q5H)

    # ---------------- Right Panel: Long-Context Loop Schedule ----------------
    rx0, rx1 = 498, 858
    ry0, ry1 = 80, 338
    rx_min, rx_max = 340.0, 1120.0
    ry_min, ry_max = 45.0, 65.0

    def rx(v):
        return rx0 + (v - rx_min) / (rx_max - rx_min) * (rx1 - rx0)

    def ry(v):
        return ry1 - (v - ry_min) / (ry_max - ry_min) * (ry1 - ry0)

    lines += [
        '  <text x="462" y="30" class="title">16K prefill latency vs. LongBench F1 (d2c Q5H)</text>',
        '  <text x="462" y="47" class="sub">16,384-token TTFT · 100 questions (HotpotQA + Qasper) · last_loop</text>',
        '  <circle cx="468" cy="61.5" r="3.8" fill="#475569"/>',
        '  <text x="476" y="65.5" class="legend">Fixed K (prefix = tail/decode)</text>',
        f'  <circle cx="642" cy="61.5" r="4.2" fill="{C_D2C}"/>',
        '  <text x="650" y="65.5" class="legend">Split-K (fast prefix + K=4 tail/decode)</text>',
    ]

    for yv in [45, 50, 55, 60, 65]:
        yp = ry(yv)
        lines.append(
            f'  <line x1="{rx0}" y1="{yp:.1f}" x2="{rx1}" y2="{yp:.1f}" stroke="#eaeef2" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>'
        )

    for xv in [400, 600, 800, 1000]:
        xp = rx(xv)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ry0}" x2="{xp:.1f}" y2="{ry1}" stroke="#f3f5f7" stroke-width="1"/>'
        )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ry1}" x2="{xp:.1f}" y2="{ry1 + 4}" stroke="#8c959f" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{xp:.1f}" y="{ry1 + 16}" text-anchor="middle" class="tick">{xv}</text>'
        )

    lines += [
        f'  <line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <text x="{(rx0 + rx1) / 2:.1f}" y="380" text-anchor="middle" class="axis">16K-token TTFT (ms, ← faster first token)</text>',
        f'  <text x="458" y="{(ry0 + ry1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 458 {(ry0 + ry1) / 2:.1f})" class="axis">LongBench F1 (%)</text>',
    ]

    poly = " ".join(
        f"{rx(loops[c]['ttft_ms']):.1f},{ry(loops[c]['f1']):.1f}"
        for c in ["11", "22", "33", "44"]
    )
    lines.append(
        f'  <polyline points="{poly}" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4 3"/>'
    )

    p44 = loops["44"]
    p14 = loops["14"]
    p24 = loops["24"]
    x44, y44 = rx(p44["ttft_ms"]), ry(p44["f1"])
    x14, y14 = rx(p14["ttft_ms"]), ry(p14["f1"])
    x24, y24 = rx(p24["ttft_ms"]), ry(p24["f1"])
    arch_ctrl_x = rx(780)
    arch_ctrl_y = ry(64.8)
    badge_x = rx(805)
    badge_y = ry(61.0)
    pct_drop14 = 100.0 * (1.0 - p14["ttft_ms"] / p44["ttft_ms"])
    pct_drop24 = 100.0 * (1.0 - p24["ttft_ms"] / p44["ttft_ms"])
    lines += [
        f'  <path d="M {x44 - 3:.1f} {y44 - 8:.1f} Q {arch_ctrl_x:.1f} {arch_ctrl_y:.1f} {x14 + 10:.1f} {y14 - 5:.1f}" fill="none" stroke="{C_D2C}" stroke-width="1.6" marker-end="url(#arrow-green)"/>',
        f'  <rect x="{badge_x - 56:.1f}" y="{badge_y - 12:.1f}" width="112" height="17" rx="4" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>',
        f'  <text x="{badge_x:.1f}" y="{badge_y:.1f}" text-anchor="middle" class="badge">−{pct_drop14:.0f}% TTFT vs K=4</text>',
    ]

    for cfg in ["11", "22", "33", "44"]:
        p = loops[cfg]
        lines.append(
            f'  <circle cx="{rx(p["ttft_ms"]):.1f}" cy="{ry(p["f1"]):.1f}" r="4.5" fill="#475569" stroke="#ffffff" stroke-width="1.2"/>'
        )

    p11 = loops["11"]
    x11, y11 = rx(p11["ttft_ms"]), ry(p11["f1"])
    lines.append(
        f'  <text x="{x11 + 9:.1f}" y="{y11 + 4:.1f}" class="lbl" style="fill:#475569">K=1 <tspan class="lbl-sub">({p11["ttft_ms"]:.0f} ms · {p11["f1"]:.1f}%)</tspan></text>'
    )

    p22 = loops["22"]
    x22, y22 = rx(p22["ttft_ms"]), ry(p22["f1"])
    lines += [
        f'  <line x1="{x22:.1f}" y1="{y22 + 6:.1f}" x2="{x22 + 3:.1f}" y2="{y22 + 20:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{x22 + 4:.1f}" y="{y22 + 32:.1f}" text-anchor="middle" class="lbl" style="fill:#475569">K=2</text>',
        f'  <text x="{x22 + 4:.1f}" y="{y22 + 43:.1f}" text-anchor="middle" class="lbl-sub">{p22["ttft_ms"]:.0f} ms · {p22["f1"]:.1f}%</text>',
    ]

    p33 = loops["33"]
    x33, y33 = rx(p33["ttft_ms"]), ry(p33["f1"])
    lines += [
        f'  <line x1="{x33:.1f}" y1="{y33 + 6:.1f}" x2="{x33:.1f}" y2="{y33 + 18:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{x33:.1f}" y="{y33 + 30:.1f}" text-anchor="middle" class="lbl" style="fill:#475569">K=3</text>',
        f'  <text x="{x33:.1f}" y="{y33 + 41:.1f}" text-anchor="middle" class="lbl-sub">{p33["ttft_ms"]:.0f} ms · {p33["f1"]:.1f}%</text>',
    ]

    lines += [
        f'  <line x1="{x44:.1f}" y1="{y44 + 6:.1f}" x2="{x44 + 6:.1f}" y2="{y44 + 18:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{rx1 - 4:.1f}" y="{y44 + 30:.1f}" text-anchor="end" class="lbl" style="fill:#475569">K=4</text>',
        f'  <text x="{rx1 - 4:.1f}" y="{y44 + 41:.1f}" text-anchor="end" class="lbl-sub">{p44["ttft_ms"]:.0f} ms · {p44["f1"]:.1f}%</text>',
    ]

    lines += [
        f'  <circle cx="{x24:.1f}" cy="{y24:.1f}" r="9.5" fill="{C_D2C}" opacity="0.14"/>',
        f'  <circle cx="{x24:.1f}" cy="{y24:.1f}" r="5.2" fill="{C_D2C}" stroke="#ffffff" stroke-width="1.3"/>',
        f'  <line x1="{x24 + 5:.1f}" y1="{y24 - 4:.1f}" x2="{x24 + 18:.1f}" y2="{y24 - 13:.1f}" stroke="{C_D2C}" stroke-width="1.1"/>',
        f'  <text x="{x24 + 21:.1f}" y="{y24 - 20:.1f}" class="lbl" style="fill:#047857">K=2→4 (−{pct_drop24:.0f}% TTFT)</text>',
        f'  <text x="{x24 + 21:.1f}" y="{y24 - 8:.1f}" class="lbl-sub">{p24["ttft_ms"]:.0f} ms · {p24["f1"]:.1f}% F1 · {p24["em"]:.0f}% EM</text>',
    ]

    lbl14_y = ry(62.2)
    lines += [
        f'  <circle cx="{x14:.1f}" cy="{y14:.1f}" r="10.5" fill="{C_D2C}" opacity="0.16"/>',
        f'  <circle cx="{x14:.1f}" cy="{y14:.1f}" r="5.6" fill="{C_D2C}" stroke="#ffffff" stroke-width="1.5"/>',
        f'  <line x1="{x14 - 1:.1f}" y1="{y14 - 8:.1f}" x2="{x14 - 1:.1f}" y2="{lbl14_y + 17:.1f}" stroke="{C_D2C}" stroke-width="1.1"/>',
        f'  <text x="{rx0 + 10:.1f}" y="{lbl14_y:.1f}" class="lbl" style="fill:#047857">K=1→4</text>',
        f'  <text x="{rx0 + 10:.1f}" y="{lbl14_y + 12:.1f}" class="lbl-sub">{p14["ttft_ms"]:.0f} ms · {p14["f1"]:.1f}% F1 · {p14["em"]:.0f}% EM</text>',
    ]

    lines.append("</svg>\n")
    (HERE / "overview.svg").write_text("\n".join(lines))


if __name__ == "__main__":
    render_svg()
