# 第 4 章 软件

NVIDIA 在推理领域的市场主导地位，很大程度上来自围绕其硬件建立的健壮、成熟的软件生态。

硬件迭代周期很慢。Apple、NVIDIA 这样的顶级硬件公司最多每年发布一次新架构或新一代产品，两年一发的周期更常见。

但软件迭代很快。通常，要在某个新发布的开放模型上线当天就把它跑起来，你需要为每一项软件依赖安装 nightly 构建或其他预发布版本，才能获得对新模型的支持。

软件迭代快、进入门槛低，极大地拓展了推理工程的版图。硬件集中在 NVIDIA 和少数竞争者手里，而推理栈的各个层次上都有无数公司在做软件。

对推理工程师来说，以下是几个关键参与者：

- **NVIDIA**：在自有（有时是专有的）软件生态上大量投入，从 CUDA 一直到 Dynamo。
- **Hugging Face**：维护所有开放模型的模型仓库，以及 transformers 和 diffusers。
- **Linux 基金会**：维护 PyTorch、vLLM 等与硬件无关的项目。
- **LMSYS Org**：开发推理与评估的关键工具，最著名的是 SGLang。

此外还有数千家公司、大学和研究机构在为推理做出重要的开源贡献。

软件领域太大、发展太快，任何一本书都无法穷尽记录，更不用说短短一章。因此本章只介绍具备长期价值的基础技术。

全章按抽象层次由低到高组织：

- **CUDA**：直接与 GPU 通信，显式控制计算与显存（4.1 节）。
- **深度学习框架**：对 CUDA 的抽象，用于用 Python 训练、导出和运行神经网络（4.2 节）。
- **推理引擎**：由 PyTorch 支撑、高度可配置的推理框架，覆盖常见架构（4.3 节）。
- **NVIDIA Dynamo**：位于推理引擎之上，支撑大规模部署（4.4 节）。

今天大多数推理工程发生在较高的抽象层次：配置和部署推理引擎，在多个 GPU 上编排推理。无论你在栈的哪一层工作，都必须对相邻的抽象层有清晰的心智模型，才能指导自己的工作。

## 4.1 CUDA

CUDA 是你为 NVIDIA GPU 编写代码的方式。

更正式地说，CUDA 是 NVIDIA 专有的计算平台与编程模型，用于在 GPU 上执行并行任务。「平台」和「编程模型」都是很宽泛的定义，从组成部分来看更容易理解 CUDA：

- **CUDA kernel**：用户定义的函数，在 GPU 上执行并行化的代码。
- **CUDA graph**：由 kernel 和其他 GPU 操作构成的有向无环图（DAG），用于优化重复执行的工作流。
- **CUDA driver（驱动）**：应用与 GPU 硬件之间的底层接口，负责管理显存与执行。
- **CUDA runtime（运行时）**：面向开发者的 API，用于启动 kernel、管理显存。

CUDA 全称 Compute Unified Device Architecture，今天这个缩写已经很少展开写了。它是 NVIDIA GPU 上整个生成式 AI 生态的基础。

CUDA 不是一门编程语言。CUDA 程序用某种编程语言书写——最常见的是 C++——再由 nvcc 之类的编译器分别编译成 CPU 代码和 GPU 代码。

kernel 就是一个做并行计算的函数。每当看到「CUDA kernel」，你都可以把它替换成「一段为 NVIDIA GPU 编写的代码」。一个「Hello, World!」级别的 kernel，可以用下面这六行 C++ 代码表示：接收长度为 n 的数组，把其中每个元素翻倍。

![图 4.1](assets/figures/fig-4-1.png)

> 图 4.1：示例 CUDA kernel，把数组中每个值翻倍。

在 CPU 上，这个函数原本是线性时间运行，逐个把数组元素翻倍。但在 GPU 上，上千个元素可以同时处理，函数效率高得多。

编写 CUDA kernel 会把推理工程从「思考算法」转向「思考实现」。例如，生成式 AI 核心的传统注意力算法只需几十行代码就能表达；而 FlashAttention 做的是同样的数学运算，却要用数万行代码，才能针对特定 GPU 以更省显存的方式实现该算法。

### 4.1.1 用于推理的 CUDA Kernel

编写 CUDA kernel 并不意味着从零开始。

可供借鉴的先行工作比 CUDA 早了几十年。BLAS（Basic Linear Algebra Subprograms）最早于 1970 年代用 Fortran 实现，是点积到矩阵乘法等常见线性代数运算的规范。

cuBLAS 是 BLAS 的 CUDA 实现，把这些规范以预构建 kernel 的形式带到 CUDA 上，覆盖关键线性代数运算。类似地，cuDNN（CUDA Deep Neural Network）提供神经网络的底层原语。

在 BLAS 中，推理最常用的运算是 GEMM（General Matrix-Matrix Multiplication，通用矩阵乘法）。模型中每个线性层都用矩阵乘法，cuBLAS 提供了很好的起点。

但你不必局限于 cuBLAS 的实现。像 GEMM 这样的运算对推理太关键，你可能需要更细粒度的控制：为不同形状的矩阵编写不同的 GEMM kernel，或者针对特定 GPU 架构做更好的适配。

CUTLASS 是一个模板库，提供编写高性能 kernel 的构件。例如 FlashAttention 3 就用到了 CUTLASS。

另一个模板库 CuTe 为较新的架构引入了分块 tensor 运算的抽象。借助 CUTLASS、CuTe 这类工具，可以在更高抽象层编写 kernel，同时保持很强的性能。

kernel 的另一个来源是 FlashInfer，这个库提供 LLM 推理的高性能 kernel 实现，包括许多优化过的注意力 kernel 和融合采样函数。

### 4.1.2 CUDA Kernel 的选择

大多数推理工程师永远不需要自己写 kernel。但从一系列候选中挑出最合适的 kernel——kernel selection——是推理优化的重要环节。

kernel 实现高度专门化。CUDA 暴露了显存管理与并行计算的底层 API，kernel 工程师会依据所针对硬件的精确规格做实现决策。

理解 kernel 实现与具体硬件细节绑定得有多紧很重要。kernel 里常有基于某块 GPU 的显存带宽、Tensor Core 数量或布局而硬编码的数值。

为 H100 编写的 kernel，很可能无法利用 B200 的架构特性和更大显存；而为 B200 编写的 kernel 可能不向下兼容上一代 Hopper 架构。每一代 GPU 出来，把手写 kernel 移植到新架构并达到最优，都需要大量工程投入。

多数 kernel 选择是自动的。深度学习框架和推理引擎为各种架构预置了 kernel，PyTorch 和 TensorRT-LLM 在编译步骤中包含自动 kernel 选择。

不过，你可能会为关键算法手动挑选几个 kernel 来加速推理。

例如，多数生产级 GEMM kernel 来自 cuBLAS。但在 DeepSeek 发布新版 DeepSeek-V3 时，他们也发布了 DeepGEMM，为 Hopper 架构上以 FP8 运行矩阵乘法提供更高效的 GEMM kernel。

手动选择 kernel 可以让你把 DeepGEMM 作为插件插入，加速推理中的某个特定步骤，例如两个特定维度矩阵的相乘。但要注意兼容性：如果升级到 B200，你要么换回原 kernel，要么等 DeepGEMM 支持 Blackwell（截至本书写作时已支持），要么自己移植。

### 4.1.3 用 Kernel 融合减少显存访问

在同一份数据上连续运行两个不同的 kernel，会带来多余的显存读写。

举个简单的例子，设想两个 kernel：`multiply_by_2` 和 `multiply_by_3`。如果连续运行，序列是：

1. 从显存读取输入向量 `[1, 2, 3]`。
2. 对向量运行 `multiply_by_2`。
3. 把输出向量 `[2, 4, 6]` 写回显存。
4. 从显存读取新的输入向量 `[2, 4, 6]`。
5. 对向量运行 `multiply_by_3`。
6. 把最终输出向量 `[6, 12, 18]` 写回显存。

低效之处很明显：第 3、4 步是一次毫无必要的显存往返。在 decode 这个受显存带宽限制的推理阶段，推理引擎经不起多余的显存读写。

kernel 融合（kernel fusion）是把两个或多个 kernel 重新实现为一个同时处理这些操作的单一 kernel。本例中，融合后的 kernel 是 `multiply_by_6`，新的执行顺序是：

1. 从显存读取输入向量 `[1, 2, 3]`。
2. 对向量运行 `multiply_by_6`。
3. 把最终输出向量 `[6, 12, 18]` 写回显存。

实践中 kernel 融合要复杂得多：函数更复杂，数据重叠也不那么干净。但推理中的 kernel 融合有一些常见模式，例如把矩阵乘法、偏置加法和激活函数合并在一起。

![图 4.2](assets/figures/fig-4-2.png)

> 图 4.2：kernel 融合减少了 GPU 内显存与计算之间的读写。

kernel 融合可以是自动的，也可以是手动的。编译器能识别简单的融合机会，自动生成融合 kernel。但更复杂的算法（例如 FlashAttention）需要手写融合 kernel，在推理时以插件方式调用。

## 4.2 深度学习框架与库

深度学习框架和库，是「直接在 CUDA 上工作」与「使用 vLLM 这类现成推理引擎」之间的桥梁。这些库在训练和推理中都会用到。

过去几年，PyTorch 在这一层已成为明确的领导者。另外两个框架，为简洁起见只简要提及：

- **TensorFlow**：Google 官方支持的端到端机器学习平台，在 2010 年代的 ML 时代很有影响力，但今天已不再受青睐。
- **JAX**：与 Google 有非正式关联的研究项目，接口更简单，遗留特性和操作更少。但正如其文档所警告的，要做好被棱角划伤的准备。

本节其余部分聚焦 PyTorch 及其在栈中上下相邻的技术。

### 4.2.1 PyTorch

PyTorch 是一个用 Python 描述 tensor 运算的包。最初在 Meta 创建，现在是 Linux 基金会的一部分，PyTorch 是生成式 AI 模型训练与推理共同的业界标准底层技术。

就我个人而言，我整个职业生涯都在写 Python，觉得写底层 C++ 很吃力。有了 PyTorch，我可以用 Python 为 CPU 和 GPU 编写高性能推理代码，同时随时可以在必要时插入特定 kernel，下探到 CUDA。

PyTorch 能训练任何类型的神经网络。PyTorch 文档给出了一个基础神经网络示例：

![图 4.3](assets/figures/fig-4-3.png)

> 图 4.3：PyTorch 中的基础神经网络，改编自 PyTorch 文档。

例子很简单，但你能认出第 2 章讨论过的线性层和 ReLU 激活函数——它们正是神经网络的关键构件。

PyTorch 通过 autograd 模块自动为任何可微函数计算梯度。这正是 PyTorch 在训练上如此强大的原因：你定义一张计算图，就得到一个可用于训练的梯度。

但 PyTorch 的特别之处在于，它不仅擅长训练，在推理上同样强大。它在内置函数与自动性能优化之间做平衡，并在你需要的地方保留手动控制。

把模型从训练态转为推理态的关键步骤是编译。PyTorch 编译（`torch.compile`）针对特定 GPU，执行自动 kernel 选择和 kernel 融合，以确保性能最优。

`torch.compile` 无法融合 DeepGEMM、FlashAttention 或自定义这类插件 kernel。这限制了它在 LLM 推理中的用处——LLM 推理中大多数 kernel 都是定制的。不过 PyTorch 编译对优化不常见的模型架构、编译由大量轻量 kernel 组成的长序列仍然有用。当你优化的模型架构比较冷门或自定义时，可能需要把函数改写得更加抽象——尤其要避开 Python 特有的语言特性——编译才能成功。

单靠 PyTorch 就已经是构建高性能推理服务的强大而灵活的工具。但 PyTorch 之上还有一个丰富的生态，让你能更快地为常见模型架构实现、编译和执行优化后的代码。

### 4.2.2 模型文件格式

序列化模型权重的主流文件格式是 Hugging Face 创建的 safetensors。

safetensors 是 `bin` 这类通用格式的替代品，专门用于存放模型权重。它的「safe」来自一个事实：通用格式在反序列化时可能执行任意 Python 代码，而 safetensors 只保存 tensor 数据，不含可执行代码。

生成式 AI 模型的权重有数百 GB，会拆分成几十个 safetensors 文件。safetensors 格式使用内存映射，确保加载文件时无需分配完整内存，从而让权重加载更快、更安全。

另一个主流格式 ONNX（Open Neural Network Exchange）会把权重和模型的执行图一起保存。safetensors 把权重与架构分开，ONNX 则把二者打包在一起。

ONNX 文件可移植性很强。得益于与 PyTorch 的深度集成和对多种硬件的支持，当你不仅想保存权重、还想保存模型图时，ONNX 是 safetensors 之外的好选择。

### 4.2.3 ONNX Runtime 与 TensorRT

ONNX Runtime 和 TensorRT 是高性能推理运行时。

PyTorch 模型可以导出为 ONNX 格式，ONNX Runtime 能直接执行它，TensorRT 则能把它编译成高度优化的引擎。

| ONNX Runtime | TensorRT |
| --- | --- |
| 开源，隶属 Linux 基金会 | 专有与开源组件混合，由 NVIDIA 构建 |
| PyTorch 生态中的一等导出目标 | 通过 Torch-TensorRT 与 PyTorch 集成 |
| 支持多种 GPU | 仅支持 NVIDIA GPU |

ONNX Runtime 是开放的社区标准，TensorRT 则专属于 NVIDIA GPU。

导出过程看起来有点像 Torch 编译。但这些标准并不支持 PyTorch 中的每一种数据结构、类型和操作。导出过程能识别 PyTorch 代码中的这些问题，但模型越复杂处理起来越棘手。

一个例子是 DeepSeek V3，它引入了多潜变量注意力（Multi-Latent Attention，MLA）。PyTorch 中实现的 MLA 很难导出，但 transformer 架构整体上足够简单，手工融合 kernel 是可行的。

今天，对推理引擎已支持的模型，越来越流行的做法是从 PyTorch 直接跳到 vLLM、TensorRT-LLM 这类推理引擎，跳过中间表示步骤，只以 safetensors 导出权重。ONNX Runtime 和 TensorRT 仍被广泛使用——TensorRT 尤其因为它在图像和视频模型上有强大的开箱即用运行时——但行业正在分化：一边是手写 PyTorch 代码的控制力，一边是预构建推理引擎的便利。

### 4.2.4 Transformers 与 Diffusers

Hugging Face 的 transformers 和 diffusers 库构建在 PyTorch 之上，但并非为大规模生产推理而设计。它们提供模型的参考实现，供推理工程师学习与改造。

这些库是用于试验的工具箱，但也包含模型的关键信息和构建推理服务时有用的工具。为 transformers 和 diffusers 实现的模型所附带的 `config.json` 包含关键信息，这些库中用于下载模型权重等 Hugging Face 操作的工具也被广泛使用。

在 Hugging Face 上多数流行开放模型的 model card 里，都能找到 transformers 或 diffusers 的示例代码。这些代码很适合用来理解模型确切的输入输出规范，或在本地运行推理、写 notebook。但上生产时，你要么直接编写并编译 PyTorch 代码，要么使用生产级推理引擎。

## 4.3 推理引擎

市场上有三个有竞争力的推理引擎：vLLM、SGLang 和 TensorRT-LLM。

这些框架对 LLM 以及架构相似的其他模态（第 6 章）提供良好的开箱即用性能。

2025 年下半年，vLLM 和 SGLang 也开始分别通过 vLLM Omni 和 SGLang Diffusion 支持部分图像与视频生成模型。TensorRT-LLM 不支持图像或视频生成模型。

推理工程师也可以直接用 TensorRT 或 PyTorch 运行这些模型（6.5 节）。

推理引擎之所以强大，是因为它们可配置。推理工程师在更高抽象层使用预先优化好的组件，可以把时间花在测试各种技术组合上，而不是重复做常规实现。

从很高层次看，vLLM 和 SGLang 是更通用的工具，更容易上手，对新模型的支持是「第零天」级别的；TensorRT-LLM 学习曲线更陡，但通常能达到最好的性能。

| 引擎 | vLLM | SGLang | TensorRT-LLM |
| --- | --- | --- | --- |
| 性能 | 好 | 好 | 最好 |
| 易用性 | 容易 | 容易 | 困难 |
| 模型支持 | 最多 | 最多 | 部分 |
| 硬件 | GPU、TPU | NVIDIA、AMD | 仅 NVIDIA |
| 许可证 | Apache 2.0 | Apache 2.0 | Apache 2.0 |

每个框架都开箱即用地具备连续批处理等核心特性，并支持主要的性能优化技术：训练后量化、投机解码、前缀缓存、并行、分离式架构。

在 Baseten，我们三个框架都在用，其中 TensorRT-LLM 用得最多。推理工程师应当熟悉这三者，并按每次部署的具体情况选择。

### 4.3.1 vLLM

vLLM 在推理引擎中市场份额最大。GitHub star 数只是流行度的粗略指标，但截至本书写作时，vLLM 的 star 数是 SGLang 与 TensorRT-LLM 之和的两倍。

vLLM 于 2023 年夏天首次发布，是这三个引擎里最早的一个，领先其他两个几个月。它最初在 UC Berkeley 创建，现在由 Linux 基金会下的 The PyTorch Project 托管。

vLLM 最大的卖点是支持面广：它支持的硬件选项最多——NVIDIA、AMD、Intel GPU 以及 Google TPU——支持的模型和架构也最多。几乎所有开放 LLM 都能在发布当天与 vLLM 集成。vLLM 还通过 vLLM Omni 支持多模态推理，把引擎扩展到图像、音频、视频的输入输出。

推理工程的核心原则之一是：你能引入的约束越多，能实现的性能就越好。vLLM 的平台很宽，配置得当时能达到令人印象深刻的性能；但以我的经验，它达不到 TensorRT-LLM 这类窄范围框架的顶级性能。

vLLM 的开发者体验围绕 `vllm serve` 命令构建，服务配置通过命令行参数传入。

![图 4.4](assets/figures/fig-4-4.png)

> 图 4.4：在八块 GPU 上使用 vLLM 的推理示例。

vLLM 可以通过 pip 安装，也提供官方 Docker 镜像，预置依赖并支持多种硬件架构。

在以下情况应使用 vLLM：

- 你想快速搭起一个模型服务，对几乎任何开放模型都能开箱即用地提供可靠性能。
- 你想运行输入输出包含多种模态的「Omni」模型。
- 你使用的 GPU 较小或架构较旧，TensorRT-LLM 带来的性能收益有限。

### 4.3.2 SGLang

SGLang 是另一个由社区驱动的主要快速推理框架。

它于 2023 年 12 月首次发布，伴随 DeepSeek、Qwen 等中国开放模型一起崛起，也是 xAI 推理时的首选引擎。

SGLang 在模型服务问题上的独特切入点体现在开发者体验上：快速的后端运行时搭配灵活的前端语言。实践中，这意味着你可以挑选引擎中的单个组件做深度定制，而不必从头重写其余部分。

SGLang 支持 NVIDIA 和 AMD GPU，对广泛的模型有很强的第零天支持。它与 DeepSeek、Qwen、Kimi、Z AI 等实验室紧密合作，发布诸如 DeepSeek 多潜变量注意力这类新架构特性的优化实现。

SGLang 在支持 MoE 大模型的大规模部署上投入很大，尤其是 GB200 NVL72 这类系统上的多节点部署，以换取高吞吐。这类系统为流量可观的大模型提供极具成本效率的推理。

SGLang 的开发者体验围绕 `sglang.launch_server` 命令构建，服务配置通过参数传入。

![图 4.5](assets/figures/fig-4-5.png)

> 图 4.5：在八块 GPU 上使用 SGLang 的推理示例。

SGLang 还通过 SGLang Diffusion 支持图像与视频生成模型推理。

SGLang Diffusion 引入了流水线抽象，用于编排多个阶段。这种灵活的方式与图像、视频生成模型的架构高度对应。在性能方面，SGLang Diffusion 支持多种扩散专用并行方法，并复用主 SGLang 包中的调度器和优化 kernel。

在以下情况应使用 SGLang：

- 你想在 DeepSeek、Kimi 这类大型 MoE 模型上获得极佳的开箱即用吞吐，同时保持不错的延迟。
- 你想要面向图像与视频生成模型的推理引擎体验。
- 你想要控制力和定制能力，并乐于参与 SGLang 社区。

### 4.3.3 TensorRT-LLM

TensorRT-LLM 是 NVIDIA 的开源推理引擎。在三个主要选项中，TensorRT-LLM 为专家用户提供最高的性能和最大的灵活性。

关于命名需要说明一点：TensorRT-LLM 有两个大版本，只有旧版本才真正与 TensorRT 有关：

- **TensorRT-LLM V0（0.X.Y）**：主版本号从 0 开始，是 NVIDIA TensorRT 的插件。
- **TensorRT-LLM V1（1.X.Y）**：主版本号从 1 开始，是独立的 PyTorch 基础包，不依赖 TensorRT。

最初，TensorRT-LLM 会构建 TensorRT 引擎来服务语言模型。在现代的 PyTorch 版本中，TensorRT-LLM 绕过 TensorRT 的中间表示，直接使用 PyTorch。

TensorRT-LLM V1 于 2025 年夏天发布。上一大版本的部署仍很常见——务必确认你用的是哪个版本。

TensorRT-LLM 能达到最佳性能，很大程度是因为它能用到 NVIDIA 工程师编写的 kernel，其中一些是闭源 kernel。这些手写、手工融合的 kernel 对 Hopper 和 Blackwell 等最新架构、对 NVFP4 这类 NVIDIA 专有数字格式都有出色支持。

TensorRT-LLM 提供了健壮的 in-flight batching（token 级连续批处理）实现，有助于吞吐。它还支持你想要的几乎每一种模型性能优化设置，包括量化、投机算法、前缀缓存、分块 prefill、灵活并行和分离式架构。

在 V1 中，TensorRT-LLM 的开发者体验看起来很像 vLLM 和 SGLang。不过除了 `trtllm-serve` 命令的参数，它还期望一个 `config.yaml` 文件用于更深入的定制。

![图 4.6](assets/figures/fig-4-6.png)

> 图 4.6：在八块 GPU 上使用 TensorRT-LLM 的推理示例。

安装 TensorRT-LLM 的最好方式，是通过 NVIDIA 官方 Docker 容器运行。

在以下情况使用 TensorRT-LLM：

- 你在 Hopper 或更新架构的 GPU 上运行受良好支持的模型架构。
- 你愿意投入额外的工程工作，换取尽可能最好的性能。
- 可选：你计划用 NVIDIA Dynamo 做服务，并希望使用集成最深的引擎。

## 4.4 NVIDIA Dynamo

NVIDIA Dynamo 是面向模型服务的分布式系统，于 2025 年 3 月在 NVIDIA GTC 上首次发布。

Dynamo 可以与每一种推理引擎配合——vLLM、SGLang、TensorRT-LLM 作为后端，Dynamo 本身则为大规模部署提供编排层。

Dynamo 支持关键的模型性能技术：

- **KV cache 复用**：在请求之间保留 KV 信息，并基于前缀匹配路由请求。
- **分离式架构**：把 prefill 和 decode 拆到各自优化、独立扩缩容的引擎上。
- **多节点并行**：可选地在单个模型副本中使用两个或更多 GPU 节点，通常配合专家并行。

这些技术都会在第 5 章详述。与推理引擎一样，推理工程师要为具体用例配置 Dynamo、达到最高性能，仍有大量工作要做。

Dynamo 为分布式 KV 路由、分离式架构、多节点模型并行提供了周到的抽象，能在运行时高性能地汇总信息，从而随流量波动实时调整配置。例如，你可以用基于 SLA 的规划器，按用户定义的 TTFT 和 TPS 约束，自动扩缩 prefill 与 decode worker。

一般原则是：规模越大，你能用来做推理优化的工具和技术就越多。

Dynamo 是为规模而生的：大模型、大流量。它擅长把 Kimi 家族这类万亿参数基础模型服务给大量并发用户。对较小的模型，Dynamo 在大规模部署下仍能带来中等程度的性能提升。

如果你为从零训练的基础模型构建推理 API，或在用户量很大的产品中服务某个开放模型，Dynamo 是很好的选择。

但很多部署并不需要 Dynamo 额外的复杂性。除非你的流量大到让分离式架构和 KV 感知路由真正发挥作用，否则 Dynamo 只是多余的工作和额外的开销。在这些情况下，直接使用推理引擎即可。

Dynamo 是本章介绍的最新项目，功能仍在持续建设中。Dynamo 以 Apache 2.0 许可证开源。

Dynamo 社区很活跃，项目欢迎贡献，配有公开 CI 并得到 NVIDIA 工程师的支持。

## 4.5 性能基准测试与压力测试

基准测试（benchmarking）是模型性能优化中不可或缺的一环。没有精确、准确的性能基准，就无从判断你的优化是否真的有效。

高质量的基准应尽可能贴近真实场景。最好的基准是把真实的生产流量影子复制到被测系统上。影子复制（shadowing）是指把进入的请求同时复制一份到测试系统，这样就能在不影响原始请求的前提下测量其性能。

如果无法影子复制真实流量，就需要模拟。LLM 的性能受多个因素影响，模拟流量时需要在多个维度上匹配预期的生产负载：

- **序列长度**：TTFT 和显存占用取决于输入序列长度（ISL）与输出序列长度（OSL），即提示词和回复中的 token 数。
- **流量的规模与模式**：批处理和服务器负载取决于并发请求数。加入抖动（jitter）以模拟真实使用。
- **请求内容**：每个请求里的实际提示词会影响缓存命中率、草稿 token 接受率等性能因素。
- **输入参数**：温度、推理强度（reasoning effort）这类影响推理的设置，应设为预期的生产取值。

记住，优化是关于取舍与约束的。如果你是在用糟糕的输入把基准成绩最大化，生产性能不会符合预期。

### 4.5.1 性能基准测试工具

由于基准测试应紧密反映生产流量，每个人的测试环境都应当略有不同。但有几个常用工具：

- **SGLang Genai-bench**：SGLang 团队推出的 CLI 与仪表盘，可对任意推理框架部署的模型做基准测试。
- **NVIDIA GenAI-Perf**：NVIDIA 的客户端工具，用于在各种流量下测量延迟与吞吐。
- **Locust**：开源负载测试工具，并非专为生成式 AI 系统设计，可模拟多达数百万并发用户。

另一个很好的基准素材是开源评估数据集——从 MMLU、gsm8k 这类通用评估，到 SWE-bench 这类领域专用评估。

基准测试的目的是测性能，不是测模型输出质量，但这些评估数据集有两个用处：充当一组多样、真实的输入；顺带检查性能优化没有影响模型输出质量。

条件允许时，选择与生产系统预期用途匹配的评估数据集，例如为代码补全系统降低延迟时使用 HumanEval。

### 4.5.2 基准测试建议

除了真实，好的基准还要一致。确保基准施加的流量足以对性能做出可靠判断，又不被离群值左右。拿不准时，多跑几次基准并取平均。

在开始任何性能优化工作之前，先做一份扎实的基线基准。测试各项优化时，基准配置要保持一致，并分别单独测试每项优化、再测试它们的组合，从而完整理解性能提升来自哪里。某些优化之间会相互抵消，例如在大 batch size 下使用投机解码。

「一次只改一个变量」的原则同样适用于基准配置。经常需要测试多种流量模式或序列形状，但和任何实验一样，一次只改一个变量，才能得到清晰的结果。

### 4.5.3 性能剖析

性能剖析（profiling）比基准测试再深入一层。基准给出一个数字（例如 P90 TTFT 是 350 毫秒），剖析工具则显示这几百毫秒分别花在推理过程的哪个环节。

基准告诉你系统表现如何，剖析告诉你为什么是这样。

![图 4.7](assets/figures/fig-4-7.png)

> 图 4.7：kernel 剖析器显示 kernel 内每个操作执行了多久，从而暴露瓶颈。

多数推理工程师的日常工作中不需要做性能剖析。使用 TensorRT-LLM 这类本身已很高性能的工具时，你的工作流就是「配置—基准」循环，剖析是多余的。

但如果你在为 vLLM、SGLang 这类推理框架做贡献，用 PyTorch 自己写推理服务，或者工作在视频生成这类新模态的前沿，性能剖析就应当成为工具箱的一部分。

最流行的推理剖析工具有：

- **PyTorch Profiler**：易用的剖析库，可采集推理过程中逐步的性能指标（CPU 时间、GPU 时间、显存占用）。
- **NVIDIA Nsight Systems（NSys）**：功能丰富但较复杂，用于 GPU 与 CPU 的采样与追踪，可跨多块 GPU 及其互联做系统级分析。
- **NVIDIA Nsight Compute（NCU）**：剖析工具与 CLI，可对单个 CUDA kernel 的算力与显存使用做深入分析。

此外，TensorFlow、TensorRT 等框架自带内建剖析器。

剖析器的价值在于给出算力与显存使用的细粒度信息，指引你把优化工作对准推理流水线中最昂贵的步骤。

例如，用 PyTorch Profiler 你可能发现激活函数因为多余的显存读取而耗时异常长，进而想出如何写一个融合 kernel，让激活与注意力一起执行以避免多余读取。然后你把新 kernel 插入 PyTorch 代码，重跑系统级基准，看是否达到了延迟目标。

剖析与基准合在一起，提供改进系统性能所需的信息，并最终给你把优化部署到生产环境的信心。
