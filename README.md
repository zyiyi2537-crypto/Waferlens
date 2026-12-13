# WaferLens · 晶圆缺陷图谱智能分析平台

一个面向半导体智能制造场景的完整系统（不是 Kaggle notebook）：对晶圆图
（WaferMap）做缺陷图案分类，按 Lot 聚合做异常告警，并生成给工艺工程师的
分析报告。作者为 AI 工程师向半导体智能制造方向转型的作品集项目，设计重点
是「产线怎么用」：分类只是第一步，后面接着看板、告警和报告的完整链路。

## 系统架构

```
WM-811K 真实产线数据
      │
      ▼
数据准备 (scripts/prepare_data.py)
  有标签子集抽取（稀有类全保留、大类封顶）+ 几何特征提取
      │
      ▼
分类模型 (scripts/train_baseline.py)
  Phase 1 基线：手工几何特征 + RandomForest
  （径向/角向失效分布、连通域、拉长率等可解释特征）
  Phase 2（暂缓，未跑）：小 CNN 脚本与 Colab notebook 已备
      │
      ├──► 评估 (scripts/evaluate.py)：macro-F1 / per-class recall / 混淆矩阵
      ▼
看板原型 (dashboard/index.html，由 scripts/make_dashboard.py 生成)
  ① 晶圆图网格  ② 单张预测  ③ Lot 级异常告警  ④ 根因报告
      ▲
Lot 告警 (scripts/lot_alerts.py)
  同 Lot 某缺陷图案占比 ≥40% 且 ≥5 张 → 告警
      │
      ▼
根因报告 (scripts/root_cause_report.py，Phase 3 LLM Agent)
  代码先确定性计算证据包（指标/告警聚合/混淆），LLM 只做叙述与解读；
  工艺根因一律标注「假设·待验证」；生成后自动核对报告每个数字可溯源
```

## 数据说明

- 数据集：**WM-811K**（Wu, Jang & Chen, IEEE Trans. Semiconductor
  Manufacturing, 2015），811,457 张真实产线晶圆图、46,293 个 Lot，其中
  172,950 张有专家标注，9 类：Center / Donut / Edge-Loc / Edge-Ring /
  Loc / Near-full / Random / Scratch / none。
- 类别极度不均衡：`none` 147,431 张 vs `Near-full` 149 张（约 989:1）。
  这是本项目最重要的工程约束，决定了抽样、加权和指标口径。

**WM-811K 原始有标签分布（总计 172,950 张）**——注意：这是数据集原始
标注分布，**不是**本项目 15,263 张保留集（稀有类全保留、大类封顶 2,500
后）的分布，两者不要混淆：

| 类别 | 数量 | 占比 |
|---|---:|---:|
| none | 147,431 | 85.3% |
| Edge-Ring | 9,680 | 5.6% |
| Edge-Loc | 5,189 | 3.0% |
| Center | 4,294 | 2.5% |
| Loc | 3,593 | 2.1% |
| Scratch | 1,193 | 0.7% |
| Random | 866 | 0.5% |
| Donut | 555 | 0.3% |
| Near-full | 149 | 0.09% |

- **已核实的下载路线（2026-12-11 本机实测）**：
  - ✅ MIR Lab 官方：`http://mirlab.org/dataset/public/MIR-WM811K.zip`
    HTTP 200，344,542,743 字节，sha256
    `81431a81ceac0e96caef08f50aaecc4970edc56e7df7703ee17fb9e321853eef`，
    内含 `MIR-WM811K/Python/WM811K.pkl`（2,022,961,642 字节）。
  - ❌ 常见教程里的 `http://mirlab.org/dataset/public/LSWMD.pkl` → 404。
  - Kaggle `qingyi/wm811k-wafer-map`（LSWMD.pkl 2.1 GB）需 Kaggle 账号
    凭据，仅作备选。
- ℹ️ pickle 说明：官方 Python 版数据是 pickle 格式，`pickle.load` 在加载
  外部文件时可执行任意代码，初次运行曾被本机安全检查拦截。用户在核对
  来源与校验值后已于 2026-12-11 明确批准加载该官方文件，基线已跑通
  （见下方运行结果）。同压缩包内 MATLAB 版 `WM811K.mat`（HDF5）的替代
  路线也已验证就绪（`scripts/prepare_data_mat.py`），保留备选。

## 指标诚信口径（本项目的红线）

- 只报告实际跑出的 **macro-F1、各类别 recall/precision、混淆矩阵**
  （`results/metrics.json`、`results/confusion_matrix.png/csv`）。
- **不使用总准确率（overall accuracy）作 headline**：`none` 占标注集
  85%，总准确率会系统性虚高、掩盖稀有缺陷类的真实表现。
- 没跑出的指标就写「未跑」，不预填、不估算、不引用他人论文数字冒充
  本项目结果。看板中的合成图明确标注 SYNTHETIC，不得冒充真实数据。

## 数据划分：为什么按 Lot 切分

同一 Lot 的晶圆经过相同批次工艺，图案高度相似。若随机切分 train/test，
同 Lot 晶圆会同时出现在两侧，造成数据泄漏、指标虚高。本项目用
`GroupShuffleSplit(groups=lotName)` 做 **lot-disjoint** 切分，训练脚本会
断言两侧 Lot 交集为 0 并写入日志。

## 运行方法

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt   # 注意 numpy 必须 1.26.x（见文件内说明）
.venv/bin/python scripts/download_data.py   # 下载并校验 MIR-WM811K.zip
.venv/bin/python scripts/prepare_data.py --cap 2500   # 需先获准加载 pickle，见上
.venv/bin/python scripts/train_baseline.py
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/make_visuals.py    # 真实样本网格
.venv/bin/python scripts/lot_alerts.py      # Lot 告警 + 规则模板报告草稿
.venv/bin/python scripts/make_dashboard.py  # 生成 dashboard/index.html

# Phase 3 LLM 根因报告（任意 OpenAI 兼容端点，密钥只走环境变量）：
export WAFERLENS_LLM_BASE_URL=https://api.openai.com/v1
export WAFERLENS_LLM_MODEL=<你的模型名>
export WAFERLENS_LLM_API_KEY=<你的密钥>
.venv/bin/python scripts/root_cause_report.py --dry-run  # 只看证据包，不调模型
.venv/bin/python scripts/root_cause_report.py --strict   # 生成 + 数字溯源核对
```

本机条件（实测）：磁盘充足（~140 GB 可用），内存为共享单元（约 6 GB
上限）、CPU 约 1.5 核、无 torch。Phase 1 因此选「特征 + 传统 ML」路线，
先跑通全链路；全量 CNN 训练脚本按 GitHub Actions / 用户自有机器设计
（Phase 2）。

## 运行结果（Phase 1 基线，2026-12-11 实测）

- 数据准备：有标签 172,950 张中，稀有类全保留、大类封顶 2,500，保留
  15,263 张（59 维几何特征，7,356 个 Lot）。
- 切分：按 Lot 分组切分，训练 11,346 张 / 5,517 个 Lot，测试 3,917 张 /
  1,839 个 Lot，两侧 Lot 交集为 0。
- 指标（lot-disjoint 测试集，源文件 `results/metrics.json`）：
  **macro-F1 = 0.8142**；per-class recall：Center 0.933、Donut 0.800、
  Edge-Loc 0.825、Edge-Ring 0.936、Loc 0.722、Near-full 1.000（support 35）、
  Random 0.928、Scratch 0.266、none 0.934。
- 已知弱项：Scratch 与 Loc 混淆严重（312 张中 147 张误判为 Loc），是
  Phase 2 上 CNN 的首要改进目标。
- Lot 告警：测试集 1,839 个 Lot 中 170 个触发告警；规则模板交班报告见
  `results/sample_report.md`。看板 `dashboard/index.html` 四区块已回填
  全部真实结果与真实样本图。

## 运行结果（Phase 3 LLM 根因报告，2026-12-12 实测）

- 输入：代码从 Phase 1 产物（`metrics.json` / `lot_alerts.json` /
  `confusion_matrix.csv` / `predictions.npz`）确定性计算的证据包
  `results/root_cause_evidence.json`；LLM 只做叙述与解读，不产生数字。
- 输出：`results/root_cause_report_llm.md`（摘要、告警格局、重点 Lot、
  模型可信度与盲区、根因假设、排查顺序、证据与局限）。
- 证据红线：工艺根因全部标注「【假设·待验证】」并注明验证所需数据
  （机台日志/工艺参数/人工复判），不下根因结论；报告正文每个数字生成后
  自动与证据包比对，本次 `--strict` 核对全部可溯源、无未核实数字，
  并经人工逐项复核语境无误。Scratch 召回 0.266 的盲区在报告中明确
  指出：Scratch 告警仅 1 个 Lot，很可能漏检，不能据此排除该类问题。

## 路线图

- **Phase 1（已完成）**：骨架、下载路线核实、基线训练与诚信评估、
  看板原型（真实结果回填）。
- **Phase 2（暂缓，未跑）**：小 CNN（32×32 渲染图输入）+ MixedWM38
  混合缺陷多标签扩展；看板支持上传任意晶圆图推理。Colab 免费 T4 路线
  已备好（2026-12-11）：`scripts/train_cnn.py` + `colab/phase2_cnn.ipynb`，
  输入就是 Phase 1 的 `data/prepared.npz`（3.8 MB），无需重下 2 GB 数据；
  作者决定暂不跑，**没有任何 Phase 2 指标**，目标仍是 macro-F1 > 0.8142、
  Scratch 召回 > 0.266。
- **Phase 3（报告部分已完成，2026-12-12）**：LLM Agent 根因报告，证据包
  确定性计算 + 数字溯源核对 + 假设标注（见上方运行结果）。未做：告警
  推送与交班报告导出、Lot 时间趋势（当前证据为单批次测试集快照）。

## 引用

[1] Wu, Jang & Chen, "Wafer Map Failure Pattern Recognition and
Similarity Ranking for Large-Scale Data Sets", IEEE TSM 28(1), 2015.
[2] MIR-WM811K dataset, MIR Lab, NTU. http://mirlab.org/dataset/public/
