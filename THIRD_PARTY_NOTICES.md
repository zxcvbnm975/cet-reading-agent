# 来源与组件记录

整理日期：2026年11月27日。本文记录组件来源及实际使用范围，不替代权利人的许可证。

## 组件清单

| 组件 | 已验证版本或提交 | 来源 | 许可与用途 |
|---|---|---|---|
| cet-practice | 2e6c3234ba0b38d5adc8cb6e839d6f0cf6be591b；题库发布v1.5.0 NoAudio | [上游仓库](https://github.com/o-Sakurajimamai-o/cet-practice) | 上游未为完整应用和考试材料授予统一许可证；本地练习底座 |
| Python | 3.14.3 | [Python](https://www.python.org/) | PSF License Agreement；命令行、SQLite和测试 |
| scikit-learn | 1.9.0 | [项目](https://scikit-learn.org/) | BSD-3-Clause；TF-IDF、LR、SVM、分组CV和指标 |
| NumPy | 2.4.4 | [项目](https://numpy.org/) | BSD-3-Clause及随包声明；数值依赖 |
| SciPy | 1.17.1 | [项目](https://scipy.org/) | BSD-3-Clause及随包声明；稀疏和数值依赖 |
| joblib | 1.5.3 | [项目](https://joblib.readthedocs.io/) | BSD-3-Clause；模型保存 |
| React / React DOM | 18.3.1，上游package-lock.json | [React](https://react.dev/) | MIT；原页面与AgentPanel |
| FastAPI | 0.162.0，上游requirements-runtime.txt | [FastAPI](https://fastapi.tiangolo.com/) | MIT；分析、反馈和再练接口 |
| Uvicorn | 0.54.0，上游requirements-runtime.txt | [Uvicorn](https://www.uvicorn.org/) | BSD-3-Clause；本机HTTP服务 |
| SQLite核心 | 由Python sqlite3提供 | [权利声明](https://www.sqlite.org/copyright.html) | 公有领域；作答、反馈与训练轨迹 |

机器学习版本固定在 `requirements-ml.lock.txt`；网页依赖由固定上游提交的运行依赖和npm锁文件确定。公开版没有打包上游源码、第三方安装包或模型；本地副本的原始声明保留在上游 `LICENSE-NOTICE.md`、`THIRD_PARTY_NOTICES.md` 与 `third_party_licenses/`。

## cet-practice的输入输出和适配

底座输入为考试类型、试卷、题目和作答，输出判分、解析和历史会话。它依赖本机FastAPI、浏览器和SQLite文件读写；NoAudio发布包不包含听力音频。没有统一的考试材料再分发授权，不能把可下载理解为可任意公开。

本项目阅读固定版本的页面、路由、判分与会话结构，保留基础判分，在 `prepare_ui` 中接入 `integration/AgentPanel.tsx` 和段落跳转，增加分析、技能确认、依据纠正、推荐异议、跨文练习与记录回写。新接口复用原始会话，重复请求保持幂等。系统只为单人本地使用设计，不提供多账号权限隔离，网页分析故障时原练习仍可用。

功能核验包括自编完整流程、SQLite状态与反馈测试，以及完整工作区原有HTTP、浏览器和前端构建记录。公开版49项测试可独立重跑；89项测试及历史浏览器记录属于完整工作区，不因说明整理而声称完成新的浏览器验收。外部webapp-testing Skill没有接入运行程序。

## 数据与人工核验

`data/demo/` 为AI辅助自编的4篇16题，可随本项目展示。真实开发材料为四级、六级与考研40篇200题，训练159题可用、1题排除、开发验证40题；训练仍使用AI辅助标签。验证集40题由两名成员各主标20题后互查；118对推荐由成员人工判断并互查。没有完整保留逐题独立双标原始记录，不宣称人工双标一致性。

原100题已查看AI模拟结果，后续人工复核也不会使其重新成为未见数据；新增1篇5题已由单人标注并完成冒烟评估。三人自编demo试用仅作交互反馈，原始题号误填另有更正说明。公开证据仅包含无题文标签、预测、排名及聚合数字；真题正文、选项、解析、个人数据库和复核表留在本机。

## 项目与AI贡献

上游承担原练习页面、基础判分与会话；项目新增数据契约、分类与排序实验、专项交互和反馈留痕。成员分工见README与报告附录。OpenAI Codex辅助设计、编码、数据初标、调试和报告整理；DeepSeek参与标签复核与反馈功能开发。AI标签、模拟判断与人工核验分开登记，不将AI模拟写成人工实验。

本项目未额外声明统一MIT等开源许可证；公开访问、课堂评审及参考不改变各部分权利归属。
