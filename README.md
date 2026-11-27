# 四级阅读错题专项训练 Agent

《机器学习》课程期末项目。面向四级仔细阅读的错题处理，在 [cet-practice](https://github.com/o-Sakurajimamai-o/cet-practice) 练习底座上连接技能确认、原文定位、跨文推荐与再练回写。应用总标题为“英语真题练习平台”，本项目专项入口为“四级阅读错题专项训练”。

本目录是 **GitHub 公开演示版**，包含完整的项目扩展源码、4 篇自编文章与 16 道题、演示测试和不含题文的实验记录。命令行演示可独立运行；网页另需准备固定版本的上游应用。受限真题、真实训练模型、个人练习数据库及原始复核表留在本机，公开记录支持核算指标，但不能独立重现真题训练或核验标注质量。

## 任务与方法

输入是交卷后的有效四级阅读错题；输出是技能建议、候选原文段落、最多三道跨文练习及再练记录。系统面向单人本地使用，六级和考研材料仅辅助训练。

```mermaid
flowchart LR
    A[交卷后错题] --> B[规则建议与模型候选]
    B --> C[用户确认或修改技能]
    C --> D[候选依据段落]
    D --> E[跨文跨卷推荐]
    E --> F[再练判分与记录回写]
    C --> G[暂时无法判断]
```

分类采用题干词一元、二元组 TF-IDF 与逻辑回归（C=1、类别权重平衡、随机种子42）；规则在开发对照中更稳，因此作为默认建议，LR 提供候选与排序参考分。推荐使用独立的、仅在训练题干加选项上拟合的词表，按 `0.5 × 技能兼容度 + 0.5 × 余弦相似度` 排序；技能兼容度为规则匹配与 LR 分的等权组合。模型分未经概率校准。

所有技能均需确认；规则未命中时仅显示模型候选，可暂不确认。定位以段号和词项重合返回候选，不声称精确到行。推荐过滤同卷、同文、已做题与无效答案；候选不足时返回少于三道。未交卷、非法输入、模型缺失和重复请求均有处理。做题错因、技能异议、依据纠正及推荐排除分开留痕，支持撤回，反馈不自动用于重训。

## 快速运行自编演示

已验证环境：Windows、Python 3.14.3、scikit-learn 1.9.0，CPU 即可。以下命令在项目根目录的 PowerShell 中执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.lock.txt
.\.venv\Scripts\python.exe -B -X utf8 -m cet_reading.demo --output run-demo
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -X utf8 tools/verify_results.py
```

演示预期：`demo-library-q2` 判错，确认推理技能后返回 `p3`、`p1`，推荐 `demo-bikes-q2`；再练判对，重复提交复用记录，原判分保留。输出 `run-demo/trace.json`、模型包和临时数据库。每次重跑请选择新输出目录，网页也须指向对应的 `--model-dir`。演示参数来自 [演示策略](configs/demo-policy.json)，与真实发布策略一致，但演示模型仅由自编数据训练。

公开版包含 **49 项测试**，包括判分、输入校验、确认、反馈撤回、推荐排除、重复请求和状态恢复。报告中的 **89 项** 属于完整本地工作区。自编数据及功能测试用于验证软件流程，不是考试效果证据。

## 运行自编网页

网页还需 Node.js、npm 和上游后端依赖。下载 [固定提交源码 ZIP](https://codeload.github.com/o-Sakurajimamai-o/cet-practice/zip/2e6c3234ba0b38d5adc8cb6e839d6f0cf6be591b)，解压到 `artifacts/upstream/`，使源码目录与下方 `$cetSource` 一致，然后执行：

```powershell
$cetSource = 'artifacts/upstream/cet-practice-2e6c3234ba0b38d5adc8cb6e839d6f0cf6be591b'
.\.venv\Scripts\python.exe -m pip install --target artifacts/upstream-python -r "$cetSource/backend/requirements-runtime.txt"
.\.venv\Scripts\python.exe -B -X utf8 -m cet_reading prepare-ui
npm.cmd --prefix "$cetSource/frontend" ci --no-audit --no-fund
npm.cmd --prefix "$cetSource/frontend" run build
.\.venv\Scripts\python.exe -B -X utf8 -m cet_reading serve --demo --model-dir run-demo/model
```

先完成上一节的 `run-demo` 生成步骤，再启动网页。访问 [本地练习](http://127.0.0.1:8765)，选“自编阅读”试卷；`demo-library-q2` 对应第47题，选择 A、交卷后打开“四级阅读错题专项训练”。确认“推理判断”，查看候选段落，开始 `demo-bikes-q2` 的再练并选择 A，交卷后回到原会话查看回写。源题参考答案为 C，再练题参考答案为 A，此例仅用于演示。

`prepare-ui` 会修改上游源码副本以接入面板，修改面板后须重新执行并构建。服务仅监听本机，终端按 `Ctrl+C` 停止。公开版双击启动脚本会选择自编模式并使用 `run-demo/model`；首次运行前仍须完成依赖安装和网页构建。

## 实验结果与可核查范围

训练材料为跨考试40篇200题，按文章、同卷和近重复关联组划分，32篇训练可用159题，另1题排除；8篇40题用于开发验证。训练集仍为 AI 辅助标签，验证集已由成员各主标20题并互查定稿。旧100题已查看 AI 模拟结果，不能继续称为未见测试集。

| 任务与口径 | 结果 | 范围 |
|---|---|---|
| 人工复评规则分类 | Macro-F1 0.8122，准确率85.0% | 40题开发验证 |
| 人工复评题干LR | Macro-F1 0.7344，准确率80.0% | 同40题 |
| 人工依据定位 | Hit@1 34/37，Hit@2 37/37 | 37题局部依据 |
| 人工技能重新推荐 | 同技能P@3 0.8417，技能宏0.4944 | 40查询，返回114项 |
| 保存预测上的人工盲审 | P@3 0.8333，技能宏0.4806 | 40查询，118对 |
| 当前软排序去掉LR分 | 开发代理P@3 0.8167 → 0.7667 | 同分类器、候选池和门槛 |
| 新增隔离文章 | 分类4/5，定位Hit@2 2/5 | 1篇5题，单人标注 |

公开 [逐项数字记录](evidence/report-records.json) 不含题文，可用 `tools/verify_results.py` 重算分类、定位、两种推荐口径和消融指标。该脚本不依赖 scikit-learn；记录带来源文件 SHA-256，详情见 [证据说明](evidence/README.md)。完整训练复现仍需合法取得的本地材料。

P@3 按每查询三个位置计算，空位计零，技能宏对固定四类等权。盲审快照以原 AI 技能模拟确认，与人工技能重新推荐的114项不是同一结果集。盲审分技能为细节0.978、推理0.389、主旨0.556、词义0.000，少数类不足；五题隔离集全预测细节也能得到4/5，固定四类Macro-F1仅0.2222，且没有可用跨卷候选，不能评价推荐。开发集参与过分析和选型，这些结果不能证明总体泛化或学习提分。

已知失败包括比较关系题误判细节、关键词重合遗漏实际依据、含 infer 的题干仍可能只是明示事实。改进优先补充少数类和新文章评估、加强比较推断与长文对照。三人demo试用仅提供交互反馈，原表题号已另附更正说明，约值用时和5题答对4题不作为提分或节时证据。

## 目录与复现说明

```text
cet_reading/                 分类、检索、推荐、服务扩展与实验代码
integration/                 React 专项面板
data/demo/                   可公开的自编文章、题目和样例作答
configs/demo-policy.json     与真实发布参数一致的演示配置
annotations/                 标注指南与开发对照协议
evidence/                    不含题文的数字记录、哈希与口径说明
tests/                       当前目录所附测试
tools/                       指标核算、交付检查与白名单打包工具
DELIVERY.md                  公开版与本地版的复现范围
THIRD_PARTY_NOTICES.md       组件、版本、来源与许可
```

`data/private/`、`artifacts/`、`run-*` 和数据库被 Git 忽略。公开版未附真实模型和本地发布清单，`release-status` 仅适用于完整工作区。只为运行自编演示时，无需执行真题实验、数据冻结或人工标注命令。

## 来源与贡献

底座使用 [cet-practice](https://github.com/o-Sakurajimamai-o/cet-practice) 提交 `2e6c3234ba0b38d5adc8cb6e839d6f0cf6be591b`，真题实验使用 v1.5.0 NoAudio 发布包。上游承担选卷、页面和基础判分，本项目新增专项面板、分类、确认、定位、推荐、反馈与实验。组件输入输出、适配及行为核验详见 [来源说明](THIRD_PARTY_NOTICES.md)。

成员A负责算法、检索推荐、实验和报告统稿；成员B负责界面适配、接口集成和功能测试。两人共同讨论需求与结果，并完成验证集主标与互查。OpenAI Codex 辅助设计、编码、数据初标和报告整理，DeepSeek 参与标签复核与反馈功能开发；人工复核与 AI 模拟分别记录。课程报告另行登记成员身份。学生应能解释所提交的设计、代码和实验。

上游未对完整应用和考试材料授予统一开源许可证。本仓库的来源记录不替代权利人授权，题文、解析、上游副本与个人记录不随公开版分发；本项目也未额外声明统一的 MIT 等许可证。仅加载自己生成或可信来源的 joblib 模型。
