#!/usr/bin/env python3
"""Phase 3: LLM-agent root-cause report over Phase 1 evidence.

Design (evidence red line):
- Every number in the report must come from a deterministic evidence bundle
  computed here from Phase 1 artifacts (results/metrics.json,
  results/lot_alerts.json, results/confusion_matrix.csv,
  results/predictions.npz, data/prepared.npz when present).
- The LLM only narrates/interprets that bundle. It is instructed to copy
  numbers verbatim, never compute new ones, and to label every process-level
  root-cause idea as a hypothesis to verify, never as a conclusion.
- After generation, a verifier extracts every number from the report and
  checks it against the numbers present in the evidence bundle. Unverified
  numbers are reported (and fail the run under --strict).

LLM endpoint (any OpenAI-compatible API), via environment:
  WAFERLENS_LLM_BASE_URL   default https://api.openai.com/v1
  WAFERLENS_LLM_MODEL      default gpt-4o-mini (set to your relay's model)
  WAFERLENS_LLM_API_KEY    bearer key (never hard-code a key in this repo)
  WAFERLENS_LLM_REASONING  reasoning_effort, default "xhigh"; automatically
                           retried without it if the endpoint rejects it.
  WAFERLENS_LLM_SURROGATE  optional local-dev hook: name of a registered
                           credential surrogate (Muse custom connector)
                           used instead of an API key on this machine only.

Usage:
  python scripts/root_cause_report.py --dry-run   # evidence + prompt only
  python scripts/root_cause_report.py             # generate + verify
"""
import argparse
import csv
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Pattern -> process areas worth checking. These are *hypotheses to verify*,
# carried over from the Phase 1 rule template; the report must label them so.
PATTERN_HYPOTHESES = {
    "Center": "沉积/涂布均匀性、中心区域工艺参数",
    "Donut": "旋转涂布、边缘工艺、温场分布",
    "Edge-Loc": "边缘清洗、夹持、对准",
    "Edge-Ring": "刻蚀/清洗的边缘效应、边缘去除工艺",
    "Loc": "局部污染、颗粒、局部工艺异常",
    "Near-full": "整片级工艺异常或测试异常",
    "Random": "随机颗粒污染、电测噪声",
    "Scratch": "搬运、机械臂、清洗刷",
}

LABELS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
          "Near-full", "Random", "Scratch", "none"]


def pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def build_evidence() -> dict:
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    alerts = json.loads((RESULTS / "lot_alerts.json").read_text())

    import numpy as np

    pred = np.load(RESULTS / "predictions.npz", allow_pickle=False)
    y_true, lots = pred["y_true"], pred["lot"]
    test_lots = len(set(lots.tolist()))

    evidence: dict = {
        "dataset": "WM-811K",
        "phase_of_evidence": 1,
        "phase_of_this_report": 3,
        "model": "RandomForest（手工几何特征）",
        "split": "lot-disjoint（GroupShuffleSplit 按 Lot 切分，训练/测试 Lot 交集为 0）",
        "test_wafers": int(len(y_true)),
        "test_lots": int(test_lots),
        "macro_f1": metrics["macro_f1"],
        "per_class": {
            name: {
                "recall": m["recall"],
                "recall_pct": pct(m["recall"], 1),
                "precision": m["precision"],
                "support": m["support"],
            }
            for name, m in metrics["per_class"].items()
        },
        "alert_rule": "同一 Lot 预测晶圆 ≥5 张，且某一缺陷图案占比 ≥40%（none 不触发）",
        "alert_rule_min_wafers": 5,
        "alert_rule_min_share_pct": "40%",
        "alerted_lots": len(alerts),
        "alerted_lots_pct_of_test_lots": pct(len(alerts), test_lots),
        "wafers_in_alerted_lots": sum(a["wafers"] for a in alerts),
        "dominant_pattern_wafers_in_alerted_lots": sum(
            a["pattern_count"] for a in alerts
        ),
        "alerts_share_100pct_lots": sum(1 for a in alerts if a["share"] == 1.0),
        "alerts_share_ge_80pct_lots": sum(1 for a in alerts if a["share"] >= 0.8),
        "alert_share_80pct_threshold": "80%",
        "alert_share_100pct_label": "100%",
    }

    prepared_path = ROOT / "data" / "prepared.npz"
    if prepared_path.exists():
        prep = np.load(prepared_path, allow_pickle=False)
        retained = int(len(prep["y"]))
        retained_lots = len(set(prep["lot"].tolist()))
        evidence["retained_wafers_after_capping"] = retained
        evidence["retained_lots"] = retained_lots
        evidence["train_wafers"] = retained - int(len(y_true))
        evidence["train_lots"] = retained_lots - test_lots
        evidence["retained_label_counts"] = dict(
            sorted(Counter(prep["y"].tolist()).items())
        )

    by_pattern = Counter(a["dominant_pattern"] for a in alerts)
    evidence["alerts_by_dominant_pattern"] = [
        {
            "pattern": pattern,
            "alerted_lots": count,
            "pct_of_alerted_lots": pct(count, len(alerts)),
            "hypothesis_process_areas_to_verify": PATTERN_HYPOTHESES.get(pattern, ""),
        }
        for pattern, count in by_pattern.most_common()
    ]

    top_lots = sorted(alerts, key=lambda a: -a["pattern_count"])[:10]
    evidence["top_alerted_lots_by_pattern_wafers"] = [
        {
            "lot": a["lot"],
            "dominant_pattern": a["dominant_pattern"],
            "wafers": a["wafers"],
            "pattern_count": a["pattern_count"],
            "share_pct": pct(a["share"], 1),
        }
        for a in top_lots
    ]

    # Largest off-diagonal confusions, straight from the confusion matrix.
    with open(RESULTS / "confusion_matrix.csv", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    confusions = []
    for i, row in enumerate(rows):
        support = sum(int(v) for v in row)
        for j, v in enumerate(row):
            if i != j and int(v) > 0:
                confusions.append({
                    "true": LABELS[i],
                    "predicted_as": LABELS[j],
                    "wafers": int(v),
                    "pct_of_true_class": pct(int(v), support),
                })
    confusions.sort(key=lambda c: -c["wafers"])
    evidence["largest_confusions"] = confusions[:8]
    return evidence


SYSTEM_PROMPT = """你是一名半导体智能制造数据分析助手，负责根据给定的证据包撰写晶圆缺陷 Lot 级分析报告。

证据红线（必须严格遵守）：
1. 报告中出现的每一个数字（计数、占比、指标）都必须原样复制自证据包，不许自己计算、不许四舍五入改写、不许补充证据包之外的任何数字。需要占比时用证据包里预先算好的百分比字符串。
2. 工艺层面的根因一律只能写成假设：每条都以「【假设·待验证】」开头，并说明需要什么额外数据（机台日志、工艺参数、人工复判等）才能验证。不许把猜测写成结论，不许用「导致」「原因是」这类断言措辞描述工艺根因。
3. 明确指出模型盲区对结论可信度的影响（例如某类召回低意味着该类告警可能漏检）。
4. 不写日期；列表编号用中文序号（一、二、三）或项目符号，不要用阿拉伯数字编号；不要出现证据包之外的年份、温度、尺寸等数字。
5. 用中文撰写，面向工艺工程师，简洁、可执行。"""

USER_TEMPLATE = """以下是 Phase 1 实际计算出的证据包（JSON）。请基于它撰写 Phase 3 根因分析报告，结构如下：

# 晶圆缺陷 Lot 级分析报告（LLM Agent 生成，证据驱动）
## 一、摘要
## 二、告警格局（按主导缺陷图案解读）
## 三、重点 Lot
## 四、模型可信度与盲区（结合 per-class 召回与混淆情况，说明哪些结论可信、哪些可能漏检）
## 五、根因假设与待验证方向（每条以【假设·待验证】开头，注明验证所需数据）
## 六、建议排查顺序
## 七、证据与局限（数据来源、切分方式、规则阈值、报告不构成根因结论的声明）

证据包：
{evidence}
"""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def call_llm(system: str, user: str) -> tuple[str, dict]:
    base = os.environ.get("WAFERLENS_LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("WAFERLENS_LLM_MODEL", "gpt-4o-mini")
    reasoning = os.environ.get("WAFERLENS_LLM_REASONING", "xhigh")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 4000,
    }
    if reasoning:
        payload["reasoning_effort"] = reasoning

    def attempt(body: dict) -> dict:
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            method="POST",
        )
        req.add_header("Content-Type", "application/json")
        surrogate = os.environ.get("WAFERLENS_LLM_SURROGATE")
        opener = urllib.request.build_opener(_NoRedirect())
        if surrogate:
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import add_surrogate_to_request, read_json_response

            add_surrogate_to_request(
                req, surrogate, allowed_hosts=[urlparse(base).hostname]
            )
            with opener.open(req, timeout=300) as resp:
                return read_json_response(resp)
        key = os.environ.get("WAFERLENS_LLM_API_KEY")
        if not key:
            raise SystemExit(
                "Set WAFERLENS_LLM_API_KEY (or WAFERLENS_LLM_SURROGATE for local dev)."
            )
        req.add_header("Authorization", f"Bearer {key}")
        with opener.open(req, timeout=300) as resp:
            return json.loads(resp.read().decode())

    try:
        out = attempt(payload)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        if "reasoning" in detail.lower() and reasoning:
            payload.pop("reasoning_effort", None)
            out = attempt(payload)
        else:
            raise SystemExit(f"LLM endpoint HTTP {exc.code}: {detail}")
    text = out["choices"][0]["message"]["content"]
    return text, {"model": model, "usage": out.get("usage", {})}


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _numbers_in(text: str) -> list[str]:
    text = re.sub(r"lot\d+", "lot", text)  # lot ids are identifiers, not data
    return [m.replace(",", "") for m in _NUMBER_RE.findall(text)]


def verify_numbers(report: str, evidence: dict) -> list[str]:
    """Return report numbers that do not appear in the evidence bundle."""
    allowed = set(_numbers_in(json.dumps(evidence, ensure_ascii=False)))
    return sorted({n for n in _numbers_in(report) if n not in allowed})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print evidence bundle and prompt, do not call the LLM")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if the report contains unverified numbers")
    ap.add_argument("--out", default=str(RESULTS / "root_cause_report_llm.md"))
    ap.add_argument("--evidence-out",
                    default=str(RESULTS / "root_cause_evidence.json"))
    args = ap.parse_args()

    evidence = build_evidence()
    Path(args.evidence_out).write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    user = USER_TEMPLATE.format(
        evidence=json.dumps(evidence, indent=2, ensure_ascii=False))

    if args.dry_run:
        print("=== evidence bundle ===")
        print(json.dumps(evidence, indent=2, ensure_ascii=False))
        print("\n=== system prompt ===\n" + SYSTEM_PROMPT)
        print(f"\nevidence written to {args.evidence_out} (no LLM call made)")
        return 0

    report, meta = call_llm(SYSTEM_PROMPT, user)
    unverified = verify_numbers(report, evidence)
    footer = (
        "\n\n---\n"
        f"生成方式：Phase 3 LLM Agent（模型 {meta['model']}），输入为代码确定性计算的"
        "证据包 `results/root_cause_evidence.json`（源自 Phase 1 产物 metrics.json / "
        "lot_alerts.json / confusion_matrix.csv / predictions.npz）。\n"
        "数字核对：报告正文每个数字均与证据包比对，"
        + ("全部可溯源，无未核实数字。\n" if not unverified
           else f"未核实数字：{', '.join(unverified)}（需人工复核）。\n")
        + "工艺根因均为假设，须结合机台日志与人工复判验证，不构成根因结论。\n"
    )
    Path(args.out).write_text(report.rstrip() + footer)
    print(f"report written to {args.out}")
    print(f"model: {meta['model']}  usage: {meta['usage']}")
    if unverified:
        print(f"UNVERIFIED numbers in report: {unverified}")
        return 1 if args.strict else 0
    print("number verification: all report numbers trace to the evidence bundle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
