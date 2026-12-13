#!/usr/bin/env python3
"""Generate the static dashboard prototype at dashboard/index.html.

Everything shown is read from results/ artifacts produced by the real
pipeline (metrics.json, lot_alerts.json, sample_report.md, predictions.npz).
Anything not yet produced is rendered as an explicit placeholder.
"""
import html
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_json(name):
    p = ROOT / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    metrics = load_json("metrics.json")
    alerts = load_json("lot_alerts.json") or []
    report_path = ROOT / "results" / "sample_report.md"
    report = report_path.read_text() if report_path.exists() else "(报告未生成)"

    example = {"map": None, "true": "—", "pred": "—"}
    pred_path = ROOT / "results" / "predictions.npz"
    if pred_path.exists():
        d = np.load(pred_path, allow_pickle=False)
        y_true, y_pred, maps = d["y_true"], d["y_pred"], d["maps"]
        cand = [i for i in range(len(y_true))
                if y_true[i] == y_pred[i] and y_true[i] != "none"]
        i = cand[0] if cand else 0
        example = {"map": maps[i].tolist(), "true": str(y_true[i]), "pred": str(y_pred[i])}

    if metrics:
        per_class_rows = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{v['recall']:.3f}</td>"
            f"<td>{v['precision']:.3f}</td><td>{v['f1']:.3f}</td><td>{v['support']}</td></tr>"
            for k, v in metrics["per_class"].items())
        metrics_html = f"""
        <p class="big">macro-F1 = <b>{metrics['macro_f1']:.4f}</b>
        <span class="muted">(lot-disjoint 测试集 {metrics['test_wafers']} 张；总准确率按诚信口径不作 headline)</span></p>
        <table><tr><th>类别</th><th>Recall</th><th>Precision</th><th>F1</th><th>Support</th></tr>
        {per_class_rows}</table>
        <img src="../results/confusion_matrix.png" alt="confusion matrix" style="max-width:520px;width:100%">"""
    else:
        metrics_html = '<p class="placeholder">占位：基线指标未生成（metrics.json 不存在）</p>'

    real_grid = ROOT / "results" / "sample_grid.png"
    if real_grid.exists():
        grid_html = ('<img src="../results/sample_grid.png" alt="real WM-811K sample grid" '
                     'style="max-width:100%">'
                     '<p class="muted">真实 WM-811K 样本（来自 results/sample_grid.png，'
                     '由 prepare 后的真实数据渲染）。绿色=通过 die，红色=失效 die。</p>')
    else:
        grid_html = ('<img src="../results/sample_grid_SYNTHETIC.png" alt="synthetic sample grid" '
                     'style="max-width:100%">'
                     '<p class="placeholder">当前为 SYNTHETIC 示例图（非真实数据，仅占位版式）。</p>')

    alert_rows = "".join(
        f"<tr><td>{html.escape(a['lot'])}</td><td>{html.escape(a['dominant_pattern'])}</td>"
        f"<td>{a['wafers']}</td><td>{a['share']:.0%}</td></tr>" for a in alerts[:10])
    alerts_html = (f"<table><tr><th>Lot</th><th>主导缺陷图案</th><th>晶圆数</th><th>占比</th></tr>{alert_rows}</table>"
                   if alerts else '<p class="placeholder">占位/无告警：当前无 Lot 达到告警阈值或告警未生成</p>')

    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WaferLens · 晶圆缺陷图谱智能分析平台（原型）</title>
<style>
body{{font-family:system-ui,'PingFang SC','Microsoft YaHei',sans-serif;margin:0;background:#0e1116;color:#e6e9ee}}
header{{padding:20px 24px;border-bottom:1px solid #232a35}}
h1{{font-size:20px;margin:0}} .sub{{color:#8b94a3;font-size:13px;margin-top:4px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px 24px}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
.card{{background:#151a21;border:1px solid #232a35;border-radius:10px;padding:16px}}
.card h2{{font-size:15px;margin:0 0 10px;color:#7ee2a8}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #2a323f;padding:4px 8px;text-align:left}}
.muted,.placeholder{{color:#8b94a3;font-size:12px}} .big{{font-size:15px}}
pre{{white-space:pre-wrap;font-size:12.5px;line-height:1.55;color:#c9d1d9}}
canvas{{image-rendering:pixelated;width:192px;height:192px;border:1px solid #2a323f}}
</style></head><body>
<header><h1>WaferLens · 晶圆缺陷图谱智能分析平台</h1>
<div class="sub">Phase 1 原型 · 数据：WM-811K 真实产线晶圆图 · 指标口径：macro-F1 / per-class recall / 混淆矩阵（不用总准确率充门面）</div></header>
<div class="grid">
<section class="card"><h2>① 晶圆图网格</h2>
{grid_html}</section>
<section class="card"><h2>② 单张预测结果（测试集真实样本）</h2>
<canvas id="wafer" width="32" height="32"></canvas>
<p>真实标签：<b>{html.escape(example['true'])}</b> · 模型预测：<b>{html.escape(example['pred'])}</b></p>
{metrics_html}</section>
<section class="card"><h2>③ Lot 级异常告警</h2>{alerts_html}
<p class="muted">规则：同一 Lot 中某缺陷图案预测占比 ≥40% 且晶圆数 ≥5 时告警（Phase 1 规则，来源 results/lot_alerts.json）。</p></section>
<section class="card"><h2>④ AI 根因报告</h2><pre>{html.escape(report)}</pre>
<p class="muted">Phase 1 为规则模板生成并已标注；LLM Agent 报告为 Phase 3。</p></section>
</div>
<script>
const m={json.dumps(example['map'])};
if(m){{const c=document.getElementById('wafer').getContext('2d');
const colors=['#111418','#3ddc84','#ff5252'];
for(let y=0;y<32;y++)for(let x=0;x<32;x++){{c.fillStyle=colors[m[y][x]];c.fillRect(x,y,1,1);}}}}
</script></body></html>"""
    out = ROOT / "dashboard" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
