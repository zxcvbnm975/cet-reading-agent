# 交付与复现说明

课程要求提交报告 PDF、可访问的代码仓库（README、依赖和运行步骤）、演示材料或可运行原型，以及报告附录中的组件来源与许可证清单。代码目录提供原型和复现材料；最终 PDF 与仓库链接需要一并提交。文件命名沿用“学号_姓名_项目名称”。

## 两个目录的用途

| 内容 | GitHub公开版 | 完整本地工作区 |
|---|---|---|
| 项目扩展Python源码、React面板 | 包含 | 包含 |
| 自编4篇16题、配置与演示 | 包含 | 包含 |
| 自动测试 | 49项 | 89项 |
| 无题文指标记录及核算脚本 | 包含 | 包含 |
| 真题、个人数据库、真实训练模型 | 不含 | 保留本机 |
| 上游源码及依赖 | 按README另行准备 | 已在artifacts中准备 |
| 完整真题实验复现 | 需要额外授权材料 | 使用现有冻结输入 |

## 最小可运行验证

运行 README 的虚拟环境安装命令，然后执行：

```powershell
python -B -X utf8 -m cet_reading validate data/demo/reading_demo.json
python -B -X utf8 -m cet_reading.demo --output run-demo
python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 tools/verify_results.py
python -B -X utf8 tools/check_submission.py
```

命令中的 `python` 应为已安装依赖的环境，例如 `.\.venv\Scripts\python.exe`。演示输出目录必须不存在；重复运行改用新目录。`check_submission.py` 检查公开打包文件、相对文档链接、配置和敏感文件名，不能代替人工判断数据权利与来源。

README 的网页步骤需要固定版本上游源码、Node.js、npm与后端依赖，并显式选择自编模型 `run-demo/model`。默认真题模式只适用于完整工作区。启动脚本在完整工作区选择真题模式，在无本地发布清单的公开版选择自编模式。

## 报告结果的核查

`evidence/report-records.json` 保存40题人工标签对应的分类与段落预测、118对盲审快照、人工技能重排结果、九种开发排序记录及五题隔离结果。题号已替换为内部编号，不含正文、题干、选项、解析、个人答题或试用者信息。`evidence/manifest.json` 固定记录哈希与主要期望值，核算脚本从逐项记录计算指标，不把自编结果冒充真题成绩。

这些记录使报告指标可以核算，不能取代私有题库、训练过程或原始人工判断。训练AI标签、开发人工复评、历史AI模拟和单篇隔离评估必须分别解释。五题隔离集已经评估，不能重新冻结后称作新的独立测试。

## 完整本地工作区

运行 `python -B -X utf8 -m cet_reading release-status` 验证当前 r5 清单。整理版本保持真实模型 `reading-cls-1ada43401fb9`，仅更新说明、演示交付和最终评估登记。报告评估时的身份为 r4。

主要输入与证据位置：

- `data/private/development_v2/dataset_v2.json`：训练159题、开发验证40题及排除记录。
- `artifacts/feedback-v1/runtime-model/`：报告所用真实模型与配置。
- `data/private/optimization-review/development/human-final/`：40题及118对人工转换记录。
- 同级人工复核材料目录：完成表、转换脚本、最终人工指标及试用题号更正。
- `artifacts/prospective-final-freeze.json` 及 `.sha256`：原r4评估前冻结记录。
- `artifacts/prospective-final/results/`：五题隔离评估原始结果。
- `artifacts/submission-audit-v1/historical-r4/`：原r4 README与交付说明。

旧r4清单将当时文档也纳入哈希；不要覆盖旧清单来让新文档冒充旧冻结输入。需要重跑其五题评估时，执行仅在完整工作区提供的命令：

```powershell
python -B -X utf8 tools/reproduce_frozen.py --output artifacts/report-reproduction-new
```

该脚本在新目录重建冻结输入、还原当时文档并核对r4哈希，再运行已有隔离评估代码，保留原结果且不重新选样或训练。重跑已见数据仅属复现。新目录含受限材料，不能上传。开发排序直接消融已在整理时用原模型重算，数值与报告一致；公开版可核算其无题文记录。

## 发布包

```powershell
python -B -X utf8 tools/package_demo.py run-package
```

打包使用文件白名单，排除真实数据、实验缓存、数据库、模型、密钥和上游副本。生成 ZIP 后自动解压到新目录，运行公开版测试、自编演示、指标核算和交付检查。GitHub上传应使用该ZIP解压后的文件，或直接上传已经整理的 `GitHub上传版/` 内容。`run-package/` 本身不进仓库。

项目未配置统一开放源码许可证；组件授权与考试材料权利见 `THIRD_PARTY_NOTICES.md`。仓库可访问不等于所有材料获得再分发授权。
