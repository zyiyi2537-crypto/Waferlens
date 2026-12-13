# PROGRESS · WaferLens Phase 1

更新时间：2026-12-11 14:2x（Asia/Shanghai）—— 基线已真跑通，以下数字全部来自实际运行输出。

## 基线运行结果（2026-12-11，用户批准加载官方 pickle 后执行）

批准与校验：用户于 2026-12-11 14:15 CST 明确批准在本机加载已校验的官方
`WM811K.pkl`。加载前复核：zip 344,542,743 字节、sha256
`81431a81ceac0e96caef08f50aaecc4970edc56e7df7703ee17fb9e321853eef` 与官方一致；
pkl 2,022,961,642 字节，路径 `data/extracted/MIR-WM811K/Python/WM811K.pkl` 无误。

执行顺序与耗时（实测）：
1. `prepare_data.py --cap 2500`：pickle 加载 61s，全程 101s。
   原始 811,457 行；有标签 172,950 张，分布与论文一致
   （none 147,431 / Edge-Ring 9,680 / Edge-Loc 5,189 / Center 4,294 /
   Loc 3,593 / Scratch 1,193 / Random 866 / Donut 555 / Near-full 149）。
   稀有类全保留、大类封顶 2,500 后保留 **15,263 张**，59 维几何特征，
   涉及 7,356 个 Lot，输出 `data/prepared.npz`（3.8 MB）。
2. `train_baseline.py`：RandomForest（300 棵，class_weight=balanced_subsample）。
   按 Lot 切分（GroupShuffleSplit，test_size=0.25）：训练 **11,346 张 / 5,517 个 Lot**，
   测试 **3,917 张 / 1,839 个 Lot**，**两侧 Lot 交集 = 0（断言通过）**。训练 26s。
3. `evaluate.py` → `results/metrics.json`（lot-disjoint 测试集）：
   - **macro-F1 = 0.8142**
   - per-class recall：Center 0.933 / Donut 0.800 / Edge-Loc 0.825 /
     Edge-Ring 0.936 / Loc 0.722 / Near-full 1.000（support 仅 35）/
     Random 0.928 / Scratch **0.266** / none 0.934
   - 混淆矩阵见 `results/confusion_matrix.png/csv`。总准确率按诚信口径不作 headline。
   - 已知弱项（混淆矩阵实测）：Scratch 312 张仅 83 张判对，147 张被误判为 Loc、
     38 张误判为 none——细长划痕的几何特征与局部聚集（Loc）重叠，是 Phase 2
     上 CNN 的首要改进目标，不掩饰。
4. `make_visuals.py` → `results/sample_grid.png`：真实 WM-811K 样本网格（已替换合成占位图）。
5. `lot_alerts.py`：分析测试集 1,839 个 Lot，触发告警 **170 个 Lot**，
   输出 `results/lot_alerts.json` 与规则模板交班报告 `results/sample_report.md`
   （报告已明确标注为 Phase 1 规则模板、非 LLM Agent）。
6. `make_dashboard.py`：看板四区块已全部回填真实结果（真实样本网格、单张真实
   预测、macro-F1 与 per-class 表、混淆矩阵图、170 条 Lot 告警、报告全文），
   页面中 SYNTHETIC 引用已清零。

遇到的问题与修复：
- pickle 加载时内存吃紧（8 GB 内存几乎占满、swap 用掉约 0.5 GB），但加载
  成功（61s），后续特征提取在子集上运行、内存平稳。
- 看板生成脚本的晶圆网格区块原本硬编码合成图：真实样本图已生成后仍显示
  SYNTHETIC。已修复 `make_dashboard.py`：优先使用 `results/sample_grid.png`
  （真实图），不存在时才回退合成占位图；重新生成后验证 SYNTHETIC 引用为 0。

## 已完成且验证过的（Phase 1 全部）

- [x] 机器条件实测与 .venv（sklearn 1.5.2，numpy 钉 1.26.4，见 requirements.txt 说明）
- [x] 下载路线核实：MIR Lab 官方 zip 可通且校验一致；旧 LSWMD.pkl 直链 404；Kaggle 需凭据未用
- [x] 数据准备、基线训练、诚信评估、真实样本图、Lot 告警与报告、看板回填（见上）
- [x] 项目骨架与全部脚本，README 含架构/数据说明/诚信口径/lot-disjoint 理由/路线图

## 未完成的（Phase 2/3，非本阶段范围）

- [ ] Phase 2：小 CNN（32×32 渲染输入）与 MixedWM38 混合缺陷扩展；重点改进 Scratch recall
- [ ] Phase 2：看板支持上传任意晶圆图在线推理（当前单张预测为测试集真实样本回放）
- [x] Phase 3：LLM Agent 根因报告（2026-12-12 完成：scripts/root_cause_report.py，证据包确定性计算 + 数字溯源核对 --strict 通过 + 假设标注；样本报告 results/root_cause_report_llm.md，证据包 results/root_cause_evidence.json；模型 gpt-6.2-sol 经 Jojocode 中转站，单次调用约 10.7k tokens）
- [ ] Phase 3 剩余：告警推送、交班报告导出、Lot 时间趋势
- [ ] 未推送 GitHub（尚未建仓）

## 历史卡点（已解决，留档）

初次运行时 `pickle.load` 被安全检查拦截；用户在了解 pickle 固有风险、文件
来源与校验值后，于 2026-12-11 14:15 CST 明确批准加载该官方文件，卡点解除。
替代的 .mat/HDF5 路线（`scripts/prepare_data_mat.py`）已验证就绪，保留备选。
