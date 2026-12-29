# Frugal Intelligence

[English](README.md) | 中文

研究一个问题：在计入全系统成本的前提下，外部脚手架与外部蒸馏能否让弱模型以更低的开销达到强模型的效果。

仓库包含 60 道开发题 / 60 道测试题的基准、23 种方法、用于可控压力测试的机制模拟器，以及用 DeepSeek API 跑真实弱/强模型对（`deepseek-flash` vs `deepseek-v4-pro`）的脚本。所有成本按每次调用的 token 用量计算，采用一次性记账：路由、检索、重试、验证和教师建库的 token 各自只计一次，不重复计费。

## 方法

比较两种约束下的系统：

- Token 支配：$Q(\Pi \circ M_L) \ge Q(M_H) - \varepsilon$ 且 $T(\Pi \circ M_L) < T(M_H)$。外部结构既要提升准确率，又要把总 token 压到强模型基线以下。
- 成本支配：$Q(\Pi \circ M_L) \ge Q(M_H) - \varepsilon$ 且 $\mathrm{Cost}(\Pi \circ M_L) < \mathrm{Cost}(M_H)$。弱模型可以多花 token 和时间，只要总费用低于强模型基线。

在成本支配约束下，表现最好的方法由四段串联：先过确定性的公开题面证书（安全算术求值、字面格式契约），再对弱模型多次采样的结果做谓词门控的一致投票，然后由选择性短裁判（强模型或蒸馏出的学生验证器）只看规范化后的候选答案，最后必要时才回退到强模型完整求解。

模拟器也用来检验这套系统的失效条件：稳定错误认知下的无保护共识、冗长错误答案对裁判的锚定、没有可用谓词的分布外流量，以及裁判放水导致成本和准确率同时下降的情况。一个部署候选只有在留出数据上满足廉价错误放行率 $\mathrm{CFA} \le \mathrm{FE} + \delta$ 时才会被接受。

<img src="results/figures/accuracy_vs_tokens.svg" width="60%">

## 结果

下面的模拟数字来自校准后的机制环境，不是商业大模型的实测，用于检验控制逻辑与记账规则；DeepSeek 一节才是真实模型对的结果。

### Token 支配（机制模拟）

给强模型套上和弱模型相同的简洁提示协议和长度约束，15 个随机种子的结果如下（`results/strong_baseline_audit.json`）：

| 系统 | 准确率 | 平均 token |
|---|---:|---:|
| `weak + EXO` | 0.8089 ± 0.0542 | 267.6 |
| `strong direct` | 0.8667 ± 0.0439 | 323.7 |
| `strong + protocol + concision` | 0.8800 ± 0.0418 | 248.7 |

只靠提示脚手架，在总 token 上打不过做过简洁优化的强模型。学习式密度路由器（`budgeted_router`，按每多花一个 token 的期望收益排序）能把期望差距缩到 0.8374 对 0.8512、token 减少 3.5%（`results/budgeted_router.json`），但在 15 个种子的实际准确率上仍低于优化后的强基线。

### 成本支配（机制模拟）

去掉裁判的真值泄漏，并限定只有精确证书以及带一致投票的归因谓词才能作为放行依据后：

- `cert_first_distill` 在基准混合上达到 0.983 准确率、0.183× 强模型成本。去掉在线裁判的变体达到 0.950、0.052×，在零提示遵从率和置信度失准下仍 15/15 达标（`results/certificate_coverage.json`、`results/compliance_falsification.json`）。
- `distilled_verifier_distill`（学生验证器）在 600 个任务上摊销后达到 0.986、0.215×；60 个任务时强模型短裁判更便宜。交叉点约在 N ≈ 200–300（`results/literature_anchored_audit.json`）。
- `cost_router`（仅在 DEV 上调参的分层级联）在 TEST 上达到 0.9789、0.202×（`results/cost_router.json`）；但把提示不遵从、置信度失准和证书攻击叠加后，会失去成本支配（`results/cost_router_falsification.json`）。
- 在无可用谓词的新分布外流量上（$\pi_0 = 1$），本仓库没有任何架构能实现可靠的成本支配（`results/certificate_mix_phase.json`、`results/soundness_constrained_feasibility.json`）。
- 不做裸答案归一化时，裁判锚定（$\beta = 0.30$）会让 `hybrid_distill` 的朴素可行性判定从 0/15 翻到 13/15，同时准确率下降。只把规范化的裸答案交给裁判，零额外 token 即可消除该效应（`results/judge_anchoring_attack.json`）。加上廉价错误预算后，624 个朴素可行性判定中有 61 个被推翻（`results/soundness_constrained_feasibility.json`）。开放式答案无法剥离文本时，可用证据锁或两票裁判，代价更高；两种防御叠加可能超出预算（`results/open_ended_judge_defence.json`）。

### 真实 DeepSeek 模型对（60 道留出测试题）

弱档：`deepseek-flash`，关闭思考；强档：`deepseek-v4-pro`，`reasoning_effort=low`。按官方人民币高峰价与流式 `usage` 计费。原始响应缓存在 `results/deepseek_real_cache.jsonl`，重跑分析会直接回放缓存，不产生新 API 费用。详见 [`docs/DEEPSEEK_REAL_AUDIT.md`](docs/DEEPSEEK_REAL_AUDIT.md)。

档位校准（`results/deepseek_real_baseline.json`）：

| 档位 | 严格准确率 | 规范准确率 | 平均费用（元/题） |
|---|---:|---:|---:|
| `flash_none` | 0.8167 | 0.8167 | 0.00019 |
| `flash_low` | 0.7667 | 0.8167 | 0.00101 |
| `flash_high` | 0.7833 | 0.8333 | 0.00098 |
| `pro_low` | 0.8333 | 0.8667 | 0.00370 |
| `pro_high` | 0.8000 | 0.8500 | 0.00536 |

`pro_high` 费用是 `flash_none` 的 28 倍，严格格式匹配下的准确率反而更低，因为长推理输出破坏格式契约并触发 token 截断。因此强基线取 `pro_low`。

外部蒸馏结果（`results/deepseek_real_distillation.json`）：

| 方法 | 严格准确率 | 规范准确率 | 费用（元/题） | 成本比 | 强模型调用率 |
|---|---:|---:|---:|---:|---:|
| `direct_weak` | 0.8167 | 0.8333 | 0.000184 | 0.053× | 0.00 |
| `direct_strong` (`pro_low`) | 0.8167 | 0.8667 | 0.003488 | 1.000× | 1.00 |
| `cost_router` | 0.8667 | 0.9000 | 0.002259 | 0.648× | 0.28 |
| `cert_first_distill` | 0.8667 | 0.9000 | 0.002493 | 0.715× | 0.25 |
| `distilled_verifier_distill` | 0.8667 | 0.9000 | 0.003039 | 0.871× | 0.20 |
| `hybrid_distill` | 0.8667 | 0.9000 | 0.004762 | 1.366× | 1.00 |

与 `direct_strong` 配对比较：救回 4 题、丢失 1 题，McNemar 精确检验 $p = 0.375$。这支持的是**成本支配下的持平**（点估计准确率持平或略高，成本 0.65–0.87×），不是 $n = 60$ 下统计显著的更优。廉价错误放行率 $\mathrm{CFA} = 0.0167$，在 $\mathrm{FE} + 0.05 = 0.1667$ 预算内。

两项诊断与模拟器默认值不同（`results/deepseek_real_diagnostics.json`）：

1. 错误答案碰撞率 $q$（两次错误采样给出同一答案字符串的概率）在 `flash` 的四个温度下为 0.7333，模拟器中为 $q \approx 0$。在这类模型上无保护的自洽投票不可靠，一致门必须挂在谓词下。
2. 模拟中的短裁判展示锚定攻击在这组 `pro_low` 裁判上未复现：面对 84 词精心包装的错误候选，原始呈现和裸答案呈现的误放行率均为 0.00，正确放行率均为 0.85。

## 环境准备

需要 Python >= 3.10。运行时只依赖标准库，`pytest` 仅用于测试。

```bash
git clone https://github.com/RazorEdge-wyh/frugal-intelligence.git
cd frugal-intelligence
pip install -e ".[dev]"
frugal doctor
pytest -q tests
```

## 运行实验

### 模拟器

模拟器实验在 CPU 上离线运行，结果写入 `results/`：

```bash
make ablation            # 主测试集消融
make strong-audit        # EXO 对比简洁优化强基线，15 种子
make budgeted-router     # 密度排序的 token 预算路由器
make certs               # 证书覆盖率与 certificate-first 蒸馏
make lit-anchor          # 学生验证器对比强裁判，N 扫描
make cost-router         # 分层成本感知路由器
make judge-anchoring     # 展示锚定攻击与裸答案防御
make soundness-constrained
make open-ended-defence
make figures             # 重新生成 results/figures/*.svg
python scripts/check_results.py
```

全部 `make` 目标和脚本见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。

### 真实 DeepSeek API

```bash
python experiments/deepseek_real_distillation.py --stage baseline
python experiments/deepseek_real_distillation.py --stage architectures
python experiments/deepseek_real_distillation.py --stage diagnostics
# 或一次运行全部阶段：
make deepseek-real
```

其他 OpenAI 兼容接口可用 `experiments/run_real_models.py`，通过 `FRUGAL_BASE_URL`、`FRUGAL_API_KEY` 以及模型和价格参数配置。

## 目录结构

```text
benchmarks/          任务 JSONL（60 dev / 60 test）、检索语料、冻结配置
docs/                理论、限制、参考文献、实验索引与审计报告
experiments/         机制模拟与真实 API 实验脚本
results/             生成的 JSON 结果、轨迹与 SVG 图
scripts/             基准生成、绘图、结果引用检查
src/frugal/          方法、模型接口（模拟 / OpenAI 兼容 / DeepSeek）、证书、账本、CLI
tests/               单元测试与不变量测试
```

主要文档：

- [`docs/THEORY.md`](docs/THEORY.md) — 形式化设定、可行性条件与定理 8–19
- [`docs/LIMITS.md`](docs/LIMITS.md) — 已知局限、被证伪的结论与未证明的部分
- [`docs/EXTERNAL_DISTILLATION.md`](docs/EXTERNAL_DISTILLATION.md) — 外部蒸馏方法与裁判协议
- [`docs/TAXONOMY.md`](docs/TAXONOMY.md) — 外部脚手架方法分类
- [`docs/LITERATURE_AND_COMMUNITY_AUDIT.md`](docs/LITERATURE_AND_COMMUNITY_AUDIT.md) — 相关工作与开源项目对照
- [`docs/REFERENCES.md`](docs/REFERENCES.md) — 参考文献
- [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) — 实验与修正的时间记录

## 协议

MIT 附加 Anthropic/Claude 使用限制（源码可得，非 OSI 开源协议）。允许商用、修改、分发与再授权，但禁止 Anthropic PBC 及其关联方，以及任何用于开发、训练、评测或提供 Claude 的使用。见 [LICENSE](./LICENSE)。

## 引用

```bibtex
@software{frugal_intelligence2026,
  title={Frugal Intelligence: External Scaffolding and Distillation Under Cost Constraints},
  author={RazorEdge-wyh},
  year={2026},
  url={https://github.com/RazorEdge-wyh/frugal-intelligence}
}
```
