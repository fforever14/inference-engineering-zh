# 推理工程

> **Inference Engineering** — Philip Kiely（Baseten）著，2026 年 1 月定稿
> 中文翻译版 · 按章节拆分 · Docsify 站点
> 在线阅读：<https://fforever14.github.io/inference-engineering-zh/>

---

## 这本书讲什么

「推理」（inference）是生成式 AI 模型生命周期的第二阶段：第一阶段是训练，用数据学习模型权重；第二阶段是把训练好的模型在生产环境中跑起来，稳定、快速、低成本地服务真实流量。

这本书讨论的是第二个阶段里的工程问题。作者 Philip Kiely 在 Baseten 负责推理业务，书中内容来自四年的一线实践、对工程团队的访谈、在 NVIDIA GTC、PyTorch Conference、AWS re:Invent 等会议的技术演讲，以及大量客户交流。

全书把推理系统分成三层，并用一条线索贯穿始终：

| 层次 | 关注点 | 对应章节 |
| --- | --- | --- |
| Runtime（运行时） | 单个模型在单台 GPU 实例上的性能 | 第 2、4、5、6 章 |
| Infrastructure（基础设施） | 跨集群、跨区域、跨云的扩展与容错 | 第 3、7 章 |
| Tooling（工具链） | 给工程师的控制力与生产力之间的平衡 | 第 4、7 章 |

## 全书结构

站点首页、各章正文与 89 张插图随站点一起发布，打开网页即可阅读。

| 章节 | 标题 | 内容概要 |
| --- | --- | --- |
| — | [前言](preface.md) | 开源模型的兴起，为什么现在需要推理工程 |
| 0 | [推理](chapter-0-inference.md) | 推理技术栈的三层结构，全书导读 |
| 1 | [前置条件](chapter-1-prerequisites.md) | 用例定义、延迟与成本预算、模型选型与评估 |
| 2 | [模型](chapter-2-models.md) | 神经网络与 Transformer 结构、图像生成机制、瓶颈计算 |
| 3 | [硬件](chapter-3-hardware.md) | GPU 架构、NVIDIA 各代产品、实例形态、本地推理 |
| 4 | [软件](chapter-4-software.md) | CUDA、PyTorch、推理引擎、NVIDIA Dynamo、压测 |
| 5 | [技术](chapter-5-techniques.md) | 量化、投机解码、KV 缓存复用、模型并行、分离式架构 |
| 6 | [多模态](chapter-6-modalities.md) | VLM、Embedding、ASR、TTS、图像与视频生成 |
| 7 | [生产](chapter-7-production.md) | 容器化、自动扩缩容、多云容量、灰度发布、客户端 |
| 附录 A | [推理术语表](appendix-a-glossary.md) | 全书术语的中英对照与解释 |
| 附录 B | [推荐阅读](appendix-b-reading.md) | 按主题分类的论文、博客与文档 |
| — | [致谢](acknowledgements.md) | 作者致谢 |

## 原始文档

本书原文为英文版《Inference Engineering》，由 Baseten 免费在线发布：

- 原文地址：<https://www.baseten.co/inference-engineering/>
- 作者：Philip Kiely（Baseten）

本仓库是同名中文译本，按原文章节顺序逐章翻译，正文结构、图表编号（Figure 编号）与原文一一对应，便于对照阅读。译文如与原文有出入，以原文为准。

## 翻译约定

- 有通用中文译名、且译名在中文技术语境中已稳定的术语，译为中文，例如 inference（推理）、latency（延迟）、throughput（吞吐）。
- 没有通行中文直译名的专有名词保留原文，尤其是大写缩写和产品名：TTFT、TPS、KV cache、CUDA、vLLM、SGLang、TensorRT-LLM、Hopper、Blackwell、NIM、Dynamo 等。
- 首次出现时采用「中文（English）」形式，后文只保留一种写法，避免同一概念多种译名混用。
- 原文 89 张图（Figure）已从 PDF 逐张提取为 PNG，按图号嵌入对应位置，图注为译文；图中标注文字为原书英文，未作改动。
- 原文表格在 PDF 抽取时丢失了结构，翻译版按语义重建为 Markdown 表格。
- 译文以准确传达技术含义为先，不逐字硬译；英文长句按中文表达习惯拆分，但不删减论证步骤。

## 如何阅读本站

- 左侧边栏按章节组织，顶部导航可在目录与术语表之间跳转。
- 右上角搜索框支持全文搜索（首次搜索需要加载索引，稍等片刻）。
- 每页底部有「上一章 / 下一章」翻页。
- 阅读顺序建议：前言 → 第 0 章 → 第 1 至 7 章 → 附录 A。第 2 章与第 3 章是后续所有优化技术的物理基础，值得精读。

## 关于本站

本站是纯静态的 Docsify 站点，直接由 GitHub Pages 托管，从 `main` 分支根目录发布：

- 在线地址：<https://fforever14.github.io/inference-engineering-zh/>
- GitHub Pages 无需构建步骤，`main` 分支根目录的 Markdown 与 `assets/` 更新推送后自动发布。
- `.nojekyll` 让 GitHub Pages 跳过 Jekyll 处理，否则以 `_` 开头的 `_sidebar.md`、`_navbar.md` 会被忽略。
- docsify 与插件放在 `assets/vendor/`，插图在 `assets/figures/`，不依赖第三方 CDN。

---

*原书版权归作者与出版方所有，本中文译本仅供学习研究使用。*
