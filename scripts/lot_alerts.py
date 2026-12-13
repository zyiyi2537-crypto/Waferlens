#!/usr/bin/env python3
"""Lot-level anomaly alerts + a rule-based root-cause report draft.

Phase 1 scope, stated honestly: alerts are computed from the baseline
model's predictions on the lot-disjoint test split. A lot is flagged when
one defect pattern reaches >=40% of its predicted wafers AND the lot has
>=5 predicted wafers. The report is a deterministic rule template that maps
patterns to *possibly related* process areas — it is NOT an LLM agent yet
(that is Phase 3) and it never states a definitive root cause.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PATTERN_PROCESS_HINT = {
    "Center": "中心区域集中失效，可能与沉积/涂布均匀性或中心工艺参数相关，需结合机台日志核查",
    "Donut": "环状失效，可能与旋转涂布、边缘工艺或温场分布相关，需核查",
    "Edge-Loc": "边缘局部失效，可能与边缘清洗、夹持或对准相关，需核查",
    "Edge-Ring": "边缘环状失效，可能与刻蚀/清洗的边缘效应或边缘去除工艺相关，需核查",
    "Loc": "局部聚集失效，可能与局部污染、颗粒或局部工艺异常相关，需核查",
    "Near-full": "近全片失效，可能与整片级工艺或测试异常相关，需优先核查",
    "Random": "随机散布失效，可能与随机颗粒污染或电测噪声相关，需核查",
    "Scratch": "划痕状失效，可能与搬运、机械臂或清洗刷相关，需核查",
}


def main() -> int:
    d = np.load(ROOT / "results" / "predictions.npz", allow_pickle=False)
    y_pred, lots = d["y_pred"], d["lot"]
    by_lot: dict[str, list[str]] = defaultdict(list)
    for lab, lot in zip(y_pred.tolist(), lots.tolist()):
        by_lot[str(lot)].append(str(lab))

    alerts = []
    for lot, preds in sorted(by_lot.items()):
        if len(preds) < 5:
            continue
        top, cnt = Counter(preds).most_common(1)[0]
        share = cnt / len(preds)
        if top != "none" and share >= 0.40:
            alerts.append({
                "lot": lot, "dominant_pattern": top, "wafers": len(preds),
                "pattern_count": cnt, "share": round(share, 3),
                "hint": PATTERN_PROCESS_HINT.get(top, ""),
            })
    alerts.sort(key=lambda a: -a["share"])
    (ROOT / "results" / "lot_alerts.json").write_text(
        json.dumps(alerts, indent=2, ensure_ascii=False))

    lines = ["# 交班分析报告（Phase 1 规则模板生成，非 LLM Agent）", ""]
    lines.append(f"数据来源：基线模型在 lot-disjoint 测试集上的预测，共 {len(by_lot)} 个 Lot、"
                 f"{len(y_pred)} 张晶圆图。触发告警 Lot 数：{len(alerts)}。")
    lines.append("")
    if alerts:
        lines.append("## 重点告警")
        for a in alerts[:10]:
            lines.append(f"- Lot {a['lot']}：预测 {a['wafers']} 张中 {a['pattern_count']} 张为 "
                         f"{a['dominant_pattern']}（占比 {a['share']:.0%}）。{a['hint']}。")
    else:
        lines.append("## 重点告警\n- 本批次无 Lot 达到告警阈值。")
    lines += ["", "## 说明",
              "- 以上为模型预测的聚合结果，可能关联方向仅供工程师排查参考，不构成根因结论。",
              "- 根因判定必须结合机台日志、工艺参数与人工复判（Phase 3 将接入 LLM Agent 生成）。"]
    (ROOT / "results" / "sample_report.md").write_text("\n".join(lines) + "\n")
    print(f"lots analysed: {len(by_lot)}  alerts: {len(alerts)}")
    print("saved results/lot_alerts.json, results/sample_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
