# 附录 A 推理术语表

**Activation function（激活函数）**：ReLU 这类（大部分）可微的非线性函数，插在线性层之间，防止多层神经网络坍缩成一个 matmul。

**Active-active（双活）**：多个区域/集群同时服务实时流量的高可用姿态。任一平面故障，流量无缝转移到其他平面继续。

**Active-passive（主备）**：保持一个「热备」集群或区域就绪但空闲的故障转移姿态。主平面故障时，流量切到备平面。

**Ada Lovelace（架构）**：NVIDIA 面向图形的 GPU 架构，2022 年与 Hopper 同期发布。适合小模型和成本敏感负载，不适合大规模 LLM 推理。

**Agent**：采取行动而不只是提供信息的 AI 应用。Agent 工作流通常依赖多次推理调用，往往跨多个模型和模态，并且需要访问工具。

**AI-native application（AI 原生应用）**：核心用户体验和价值依赖生成式模型的产品。推理选择由应用约束决定：模态、延迟预算、单位经济性和使用模式。

**Ampere（架构）**：较旧的 NVIDIA GPU 架构，仍用于遗留或小规模部署。Hopper 和 Blackwell 在原始速度和规模化成本上通常都优于 Ampere。

**Application Programming Interface（API，应用程序接口）**：发送请求、接收响应的结构化接口。推理引擎对外暴露 API，用于向模型发起查询。

**Arithmetic intensity（算术强度）**：给定算法每搬运一字节所执行的运算次数。与 GPU 的 ops:byte 比相比，可判断一个 kernel 是计算受限还是显存受限。

**Attention（注意力）**：Transformer 的核心机制，通过 Q/K/V 投影和 softmax 把 token 与先前 token 关联起来。由于算力和显存需求大，注意力是主要的优化对象。

**Automatic Speech Recognition（ASR，自动语音识别）**：音频输入、文本输出的转写模型（例如 Whisper）。运行时间主要由解码器占据，可受益于 LLM 式优化和 in-flight batching。

**Autoregressive token generation（自回归 token 生成）**：逐个生成 token，每个 token 都依赖此前所有 token。自回归生成分两个阶段：处理输入 token 的 prefill 阶段，和生成输出 token 的 decode 阶段。

**Autoscaling（自动扩缩容）**：依据流量或利用率，自动增减服务某个模型的副本数。自动扩缩容让容量匹配需求，维持延迟 SLA 并把浪费降到最低。

**Autoscaling window（扩缩容窗口）**：用于决定扩容/缩容动作的滚动时间范围。窗口越长副本数越稳定，越短对尖峰反应越快。

**B200**：NVIDIA 基于 Blackwell 的数据中心 GPU，192 GB VRAM、8 TB/s 显存带宽、5 petaFLOPS FP8 算力。

**B300**：NVIDIA 基于 Blackwell 的数据中心 GPU，288 GB VRAM、8 TB/s 显存带宽、5 petaFLOPS FP8 算力。

**Bandwidth（带宽）**：VRAM 或 NVLink 这类互联每秒能通过的数据量。

**Baselines（基线）**：施加优化之前，仔细记录的性能与质量初始测量值。有基线才能清晰归因收益或回退。

**Basic Linear Algebra Subprograms（BLAS，基础线性代数子程序）**：线性代数基本运算的标准接口。

**Batch（批）**：同时处理多个输入，在 LLM 推理中很常见。

**Batch sizing（批大小设定）**：推理引擎在延迟与吞吐之间的核心杠杆。更大的 batch 提高总吞吐，但恶化单用户延迟。

**Benchmark（intelligence，智能基准）**：衡量模型正确回答问题或采取恰当行动能力的测试（例如 MMLU）。

**Benchmark（performance，性能基准）**：在既定工作负载下，衡量某模型推理服务延迟与吞吐的测试。

**BF16**：16 位浮点格式，指数位比 FP16 多，用于训练，有时也用于推理。更高的动态范围有助于保留离群值。

**Bin packing（multi-cloud，装箱）**：把跨云、跨区域、跨集群的异构 GPU 池视为单一可调度资源的做法，依赖多云容量管理基础设施实现。

**Blackwell（架构）**：NVIDIA 2024 年底的 GPU 世代，支持 FP4、微缩放格式（MXFP8、MXFP4、NVFP4）和高显存带宽。

**Blue-green deployment（蓝绿部署）**：两套并行生产环境（「蓝」与「绿」），在两者之间切换流量，实现零停机部署与快速回滚。

**Cache-aware routing（缓存感知路由）**：把请求导向已有匹配前缀或所需 LoRA 的副本。缓存命中率越高，TTFT 越低。

**Canary deployment（金丝雀部署）**：新的生产部署先承接一小部分实时流量，以验证稳定性与性能，随后逐步吸收全部生产流量。

**Causal language model（CLM，因果语言模型）**：decoder-only transformer，基于先前上下文预测下一个 token。本书中所有生成式 LLM 都是 CLM。

**Central Processing Unit（CPU，中央处理器）**：为串行负载优化的通用处理器。CPU 负责编排、调度、网络和预处理，很少直接承担生成式 AI 推理。

**Chat template（对话模板）**：模型特定的消息格式化与序列化方式（角色、分隔符、序列起止 token）。

**Chunked prefill（分块 prefill）**：把长输入切成块，让 prefill 与 decode 或其他工作重叠，避免单个长序列独占资源。

**Classifier-free guidance（无分类器引导）**：在图像生成的每一步平衡无条件与提示条件去噪。引导强度低增强创造力，高则强化提示遵循。

**CLIP（text encoder，文本编码器）**：早期图像流水线（如 SDXL）使用的文本/图像编码器。现代系统常用完整的 LLM 替换它，以获得更强的提示理解。

**Closed model（闭源模型）**：权重不公开的专有模型，例如 GPT-5、Claude Sonnet、Google Gemini。

**Cold start（冷启动）**：把副本从零扩到首次成功响应所需的时间（包括 GPU 开通、容器启动、模型加载、推理引擎编译等步骤）。

**ComfyUI**：用于组装图像流水线（基础模型、refiner、LoRA、ControlNet）的工作流工具，鼓励模块化、可替换的组件。

**Compute-bound（计算受限）**：算法受可用 FLOPS 而非显存带宽限制。LLM prefill 和图像/视频生成通常是计算受限的。

**Context Parallelism（CP，上下文并行）**：把权重复制到多块 GPU 上，并切分注意力上下文。对注意力要作用于巨大潜空间的视频模型不可或缺。

**Context window（上下文窗口）**：单个请求中模型可处理的输入、推理与输出 token 总数上限。

**Continuous batching（in-flight，连续批处理）**：在 token 级别交织请求，使 GPU 槽位始终被利用，把批处理对单用户延迟的惩罚降到最低。

**Control plane（multi-cloud，控制平面）**：部署模型、分配资源的全局编排器。

**Core（CUDA，CUDA 核心）**：通用算术单元，执行各类标量与逐元素运算。

**Core（Tensor，Tensor 核心）**：为混合精度矩阵乘加（MMA）优化的专用硬件单元。Tensor Core 是推理中最重要的算力类型。

**Cross-attention（交叉注意力）**：用一个序列的 K/V 调制另一个序列的 Q（例如用文本条件化图像）。常见于多模态和去噪流水线。

**cuBLAS**：CUDA 的 BLAS 实现，提供高质量 GEMM 及相关原语。

**CUDA**：NVIDIA 的编程模型与平台，覆盖 GPU kernel、图、显存与执行。

**CUDA driver（CUDA 驱动）**：应用与 GPU 硬件之间的底层接口，管理显存与执行。

**CUDA graph（CUDA 图）**：由 kernel 和其他 GPU 操作构成的有向无环图（DAG），用于优化重复工作流。

**CUDA kernel**：在 GPU 上执行并行代码的用户定义函数。

**CUDA runtime（CUDA 运行时）**：面向开发者、用于启动 kernel 和管理显存的 API。

**cuDNN**：在 CUDA 中构建深度神经网络的底层原语。

**CuTe**：领域专用的 C++ 模板库，抽象分块 tensor 运算，帮助开发者组合精度感知、硬件优化的 GEMM 与融合 kernel。

**CUTLASS**：CUDA C++ 模板库，提供编写高性能、面向架构调优的 GEMM 及相关 kernel 的构件。

**Data sovereignty（数据主权）**：关于模型输入输出在何处处理与存储的地理法律约束。

**Decode**：LLM 推理中受显存限制的阶段，自回归生成循环每次前向传播产出一个 token。

**DeepGEMM**：DeepSeek AI 团队创建的 GEMM kernel 库，代码简洁高效，FP8 下性能很强。

**Denoising model（去噪模型）**：扩散流水线的核心，迭代地把潜空间噪声细化为图像或视频。

**Diarization（说话人分离）**：按说话人切分音频（「谁在什么时候说话」），常与 VAD 配合用于 ASR 流水线。

**Diffusers（库）**：图像与视频生成流水线的参考实现。

**Disaggregation（分离式架构）**：把 prefill 与 decode 拆到独立扩缩容、运行在各自硬件资源上的引擎。

**Distillation（蒸馏）**：基于概率分布而不只是输出，训练较小的学生模型模仿较大的教师模型，以更少参数保留模型行为。

**Docker**：容器化技术，用于把推理服务与其依赖打包成标准化产物。

**Dockerfile**：人类可读的文件，用明确、机器可解释的指令创建镜像。

**Dynamic batching（动态批处理）**：batch 装满或短计时器到期（以先到者为准）即开始批处理。在延迟稳定性与利用率之间做平衡；对 LLM 已被连续批处理取代。

**Dynamic range（quantization，动态范围）**：某种数字格式能表示的绝对值范围。同样字节数下，浮点数依靠指数-尾数结构获得比整数更高的动态范围。

**EAGLE（speculation）**：专门训练的小型草稿模型，接收隐藏状态并提出多个 token，在投机解码中获得高接受率。

**Elo（quality meta-metric，质量元指标）**：以两两胜率方式比较模型质量。在智能基准之外提供有用的方向性信号。

**Embedding model（Embedding 模型）**：把文本或图像输入编码为固定维度向量以计算语义相似度，用于 RAG 和 Agent 记忆。现代变体常用 LLM 骨干和 Matryoshka 表示。

**Encoder（编码器）**：把原始输入转换为内部表示的网络（例如 Whisper 中的音频特征）。在 encoder-decoder 模型中与解码器配对。

**Evals（评估）**：模拟模型真实用例的任务专用测试，用于针对产品的模型智能测试。

**Expert Parallelism（EP，专家并行）**：把 MoE 的专家分片到多块 GPU，每块 GPU 承载多个完整专家。以较低的 GPU 间通信开销提升总吞吐。

**Few-step image generation（少步图像生成）**：八步或更少即可产出可用图像的模型。快 80% 到 90%，但有明显的质量取舍，很适合实时应用。

**Feynman（架构）**：Rubin 之后 NVIDIA 的未来世代。细节有限，预期会继续强调低精度和显存带宽。

**Fine-tuning（微调）**：把预训练基础模型适配到某个领域，往往让小得多的模型也能满足质量需求。

**FlashAttention**：一系列把显存流量降到最低的优化注意力 kernel。FlashAttention 3 为 Hopper 编写，FlashAttention 4 面向 Blackwell。

**Floating-point data formats（浮点数据格式）**：FP16、FP8、FP4 等推理用精度格式，具有高动态范围和指数-尾数结构。

**FLOPS**：每秒浮点运算次数，通常在 Tensor Core 上测量。

**Foundation model（基础模型）**：在广泛数据上训练、可作为多个下游任务基座的模型。基础模型（如 GPT、Claude、Llama）通常通过微调或直接提示使用。

**Function calling（函数调用）**：也叫工具调用（tool calling）或工具使用（tool use），给定一组可用函数与提示词，模型返回结构化输出，包含所选函数及对应参数。

**GB200**：NVIDIA 超级芯片，通过高带宽 NVLink 芯片间连接把 Grace CPU 与 B200 GPU 配对。GB200 用于 NVL72 这类机架级 NVLink 系统，适合 KV cache 卸载、LoRA 切换等受益于 NVLink-C2C 的技术。

**General matrix-matrix multiplication（GEMM，通用矩阵乘法）**：BLAS 中的一种算法，也是推理的关键运算。

**Generative AI（生成式 AI）**：与预测型 ML 模型相对的一类模型，通过学习训练数据的底层模式，跨模态（文本、图像、音频、视频、代码）创造新内容。

**Generative Pretrained Transformer（GPT）**：OpenAI 创建的文本生成大语言模型家族。

**GH200**：NVIDIA 超级芯片，通过高带宽 NVLink 芯片间连接把 Grace CPU 与 H200 GPU 配对。GH200 用于 NVL72 这类机架级 NVLink 系统，适合 KV cache 卸载、LoRA 切换等受益于 NVLink-C2C 的技术。

**Goodhart's Law（古德哈特定律）**：「当一个度量变成目标，它就不再是一个好的度量。」

**GPU node（GPU 节点）**：由 NVLink 和 NVSwitch 互联的八卡标准机箱。

**Grace CPU**：NVIDIA 基于 ARM 的 CPU，CPU 与 GPU 之间具有高带宽芯片间互联。与 Hopper、Blackwell GPU 配合使用。

**Graphics Processing Unit（GPU，图形处理器）**：高度并行的处理器，最初为图形渲染设计，现在广泛用于生成式 AI 模型的训练与推理。

**gRPC**：结构化、schema 优先的双向流式协议。

**Head（attention，注意力头）**：层内一次独立的注意力计算。

**High-Bandwidth Memory（HBM，高带宽内存）**：数据中心 GPU 上用作 VRAM 的内存。近几代包括 HBM3、HBM3e、HBM4。

**Hopper（架构）**：NVIDIA 2022 年的 GPU 世代，支持 FP8 和异步编程特性。

**Hyperscaler（超大规模云厂商）**：AWS、GCP 这类通用云服务商。

**Image generation pipeline（图像生成流水线）**：图像生成基础模型是由多个模型组成的流水线：文本编码器、迭代去噪器和 VAE。

**Inference（推理）**：在生产环境中服务 AI 模型。

**Inference engine（推理引擎）**：高性能运行时（vLLM、SGLang、TensorRT-LLM），支持批处理、缓存、量化、投机等优化技术。

**InfiniBand**：节点间互联，用于跨多个节点扩展推理与训练。带宽高于以太网等替代方案，但远低于 NVLink。

**Input sequence（输入序列）**：作为请求一部分提供给模型的 token，在推理的 prefill 阶段处理。

**Input Sequence Length（ISL，输入序列长度）**：某请求输入序列中的 token 数。

**Instance（cloud，实例）**：已开通的虚拟机，包含 GPU、CPU 与 RAM 资源、存储、网络和互联。

**Integer data formats（整数数据格式）**：INT8、INT4 这类动态范围有限的数字格式。

**Inter-token latency（ITL，token 间延迟）**：decode 期间相邻生成 token 之间的时间。可换算为感知 TPS（例如 2 毫秒 ITL 等于 500 TPS）。

**In-flight batching**：见 continuous batching。在 token 级别交织，兼顾高利用率与稳定延迟。

**Iterative denoising（diffusion，迭代去噪）**：从噪声出发，在潜空间中逐步细化为图像或视频。

**Jitter traffic（bench，抖动流量）**：给到达时间和序列形状加入随机性，比均匀或突发式合成负载更贴近真实流量。

**Kernel fusion（kernel 融合）**：把两个或多个 kernel 重新实现为同时处理这些操作的单一 kernel，避免不必要的显存往返。

**KV cache**：为每个 token 保存的 K/V tensor，避免重算注意力，把注意力公式从二次时间变为线性时间。

**L0/L1/L2 caches（GPU 缓存）**：片上的指令、共享内存与全局缓存层级。

**Large Language Model（LLM，大语言模型）**：接收文本提示、返回新文本序列的生成式 AI 模型。GPT、Claude、Llama、DeepSeek 等著名模型家族都是 LLM。

**Latency percentiles（延迟分位数）**：按分位数（P50/P90/P95/P99）度量延迟，以同时了解平均与最差用户体验。

**Latent consistency（潜空间一致性）**：少步策略，直接预测目标潜变量，可重复若干次以精修。速度极快，保真度低于完整扩散。

**Latent space（images/videos，潜空间）**：进行去噪的低维表示（例如 128×128）。

**LLM**：大语言模型（例如 GPT-5、Llama、DeepSeek）。

**Load testing（负载测试）**：持续施加大流量，探测吞吐上限、队列行为和自动扩缩容表现。

**Local (edge) inference（本地/边缘推理）**：在手机、电脑等终端用户设备上运行推理。

**Logit biasing**：微调或约束 token 概率以引导结构化输出（如 JSON/工具调用）。在采样之前、logits 之后施加。

**Logits**：未经归一化的概率向量，模型词表中每个 token 对应一个，在 decode 的每次前向传播中生成。

**Lookahead decoding**：在推理过程中构建 n-gram，从而无需独立模型即可预测草稿 token。

**LoRA**：低秩适配（Low-rank adaptation），一种轻量微调方法，对模型产生小改动。推理服务常需要为单个基础模型在数千个 LoRA 之间切换。

**Machine learning（ML，机器学习）**：分类、趋势预测这类预测建模，与创造新输出的生成式 AI 相对。

**Matmul**：矩阵乘法。

**Matryoshka representations（embeddings，嵌套表示）**：允许可变维度的嵌套向量方案，向量的前段编码更多语义。可在向量大小与 Embedding 质量之间取舍。

**Medusa（speculation）**：通过微调增加额外解码头，每次前向传播生成多个草稿 token。

**Microscaling formats（微缩放格式）**：MXFP8、MXFP4、NVFP4 等浮点数据格式，使用块级量化与小块缩放因子（例如每 32 个元素）提升精度。

**Mixture of Experts（MoE，混合专家）**：一种模型架构，把线性层权重拆成稀疏的专家，路由器在每次前向传播中激活其中一部分。

**Model parallelism（overview，模型并行概览）**：通过张量并行、专家并行或流水线并行把工作切分到多块 GPU。并行策略取决于模型大小、拓扑结构以及延迟与吞吐目标。

**Multi-cloud capacity management（多云容量管理）**：跨供应商、跨区域放置工作负载的全局调度器。

**Multi-Instance GPU（MIG，多实例 GPU）**：较大 Ampere、Hopper、Blackwell、Rubin GPU 上的一项能力，可把 GPU 切成最多八个显存切片和七个算力切片。

**Multi-node inference（多节点推理）**：当一个八卡节点的 VRAM 不足以容纳权重、激活值和 KV cache 时，用 InfiniBand 跨两个或更多节点扩展。需要合适的并行策略——节点间用 PP 或 EP，因为 TP 的 all-to-all 通信对 InfiniBand 来说负担过重。

**Neocloud（新型云）**：Coreweave、Nebius 这类专注 GPU 的专业云服务商。

**Neural audio codec（神经音频编解码器）**：学习得到的编码器，把音频压缩成 token；配对的解码器把 token 还原成音频。

**NIM**：NVIDIA 创建的、针对特定模型预打包的容器化微服务。

**Node（节点）**：带 NVLink/NVSwitch 的物理八卡基础单元。多节点则在节点之间增加 InfiniBand。

**NVFP4**：NVIDIA 的 4 位浮点微缩放数字格式，具有双缩放因子，块大小为 16。

**NVIDIA Dynamo**：开源分布式服务平台，提供 KV 复用、分离式架构和多 GPU/多节点编排。

**NVL72**：机架级 Blackwell 系统，互联 72 块 GPU 与 36 颗 CPU。专为以极高吞吐服务超大模型而构建。

**NVLink**：GPU 之间的点对点通信层，Blackwell 上最高 1800 GB/s，Hopper 上 900 GB/s。

**NVSwitch**：架在 NVLink 之上的全互联通信层，用于节点内所有 GPU 之间的协调。

**N-gram speculation（N-gram 投机）**：利用 prefill 中观察到的 n-gram，在 decode 期间提出长草稿序列。对代码补全极其有效。

**Offline inference（离线推理）**：对大任务做异步批处理，优化吞吐与成本而非单请求延迟。

**Omni-modal（全模态）**：接受多种模态输入（文本、图像、视频、音频）、并能产出多种模态输出的模型。

**Online inference（在线推理）**：实时服务请求，针对严格的延迟预算优化。

**ONNX**：模型的中间表示与运行时。

**Open model（开放模型）**：权重可自由获取的模型，例如 Llama、DeepSeek、Whisper。

**Ops:byte ratio（GPU，ops:byte 比）**：给定精度下，GPU 峰值运算数与其显存带宽字节数之比。与算术强度比较即可诊断瓶颈。

**Output sequence（输出序列）**：模型在推理的 decode 阶段生成的 token。

**Output Sequence Length（OSL，输出序列长度）**：某请求中模型生成的输出序列 token 数。

**Out-of-memory error（OOM，显存不足）**：GPU 的 VRAM 不足以加载权重或执行推理的常见故障。

**PagedAttention**：一种注意力优化，把 KV 块存进固定大小的页以提升性能，长上下文时尤其明显。

**PCIe（GPU 形态）**：数据中心 GPU 的一种形态，通过标准 PCI Express 插槽连接。PCIe GPU 的基础规格和互联选项往往低于同款 GPU 的 SXM 版本。

**Perceived TPS（感知 TPS）**：流式输出时单个用户观察到的每秒 token 数。这个延迟指标更精确地表达了人们通常所说的 TPS。

**Pipeline Parallelism（PP，流水线并行）**：把层切成阶段分到多块 GPU。在稠密模型的多节点场景尚可接受；PP 会在流水线中产生气泡，一些 GPU 在等待其他步骤完成时闲置。

**Prefill**：LLM 推理中受计算限制的阶段，处理输入序列并构建 KV cache。

**Prefix caching（前缀缓存）**：跨请求复用共享前缀的 KV，跳过 prefill。对代码补全、多轮对话和 Agent 的 TTFT 改善显著。

**Pretraining（预训练）**：在广泛语料上做大规模（通常自监督）训练，得到基础模型。

**Prompt（提示词）**：给模型的指令；对扩散模型还包括反向提示词以及步数、引导强度参数。

**PyTorch compile（torch.compile）**：针对特定 GPU 的图捕获与 kernel 选择/融合。缓存编译好的引擎可缩短冷启动时间。

**PyTorch Profiler**：开发者工具，测量每个操作的 CPU 时间、GPU 时间和显存占用。

**Quantization（post-training，训练后量化）**：降低权重、激活值乃至 KV cache 的精度，以减少算力和显存带宽需求。

**Quantization-aware training（量化感知训练）**：在训练中同时计算量化缩放因子并优化权重，使最终模型已针对低精度部署完成校准。

**Queue（request，请求队列）**：在自动扩缩容把副本拉起之前，暂存超量流量。

**Real-time factor（RTF，实时系数）**：衡量 ASR 模型转写速度的指标。六秒转写一小时音频，RTF 为 600。

**Retrieval-augmented generation（RAG，检索增强生成）**：常见的应用模式，为 LLM 获取提示词之外的额外上下文。

**Ring attention（环形注意力）**：一种上下文并行机制，各 GPU 以环形传递部分注意力结果，缓解超大上下文下的 all-to-all 压力。

**Roofline model（roofline 模型）**：把算术强度与带宽上限、算力上限画在一起，用可视化方式指引你该优化显存还是算力。

**Rotary positional embeddings（RoPE，旋转位置编码）**：把位置编码为学习到的旋转，改善长上下文外推，代价是推理时注意力需要更多显存。

**Routing（inference，推理路由）**：依据负载、KV cache、可用 LoRA 和序列形状把请求放到副本上，以提升速度与利用率。

**Rubin（架构）**：NVIDIA 下一代架构（2026 年），引入 HBM4 和面向计算受限负载的 CPX。

**Sampling（decode，采样）**：基于生成的 logits 选择输出 token 的过程。常见策略包括贪心（argmax）、基于温度的采样、top-k 和 top-p（核采样）。

**Scale factor（quantization，缩放因子）**：把低精度数值映射回原数字格式的乘数。

**Scale to zero（缩容到零）**：空闲时关闭所有副本，按需再拉起。需要快速冷启动和健壮排队；最适合可预测负载或开发环境。

**SDXL**：一个很有教学价值的早期扩散图像流水线（base + refiner + CLIP）。现代系统保留其结构，但组件更大、更强。

**Service Level Agreement（SLA，服务等级协议）**：关于系统延迟、吞吐、可用性或其他性能因素的合同承诺。

**Service Level Objective（SLO，服务等级目标）**：为满足或超过给定系统 SLA 而设定的内部目标。

**SGLang**：快速推理引擎，前后端灵活，对 MoE 支持很强。

**Shadow traffic（影子流量）**：把真实生产请求镜像到候选部署。

**SNAC（audio decoder，音频解码器）**：常与 TTS token 流配合使用的高性能音频解码路径。

**Softmax**：在注意力中把分数转成概率，在解码中把 logits 归一化为概率分布。

**Sparsity（FLOPS，稀疏）**：在 2:4 结构化稀疏的 tensor 中，50% 的值为 0，Tensor Core 可跳过与 0 的乘法。多数推理是稠密而非稀疏的。

**Special Function Unit（SFU，特殊功能单元）**：专用硬件单元，加速正弦、余弦等特定数学运算，让这些运算不占用 CUDA Core。

**Speculative decoding（投机解码）**：生成并校验草稿 token，使 decode 阶段每次前向传播产出多个 token 的一类策略。

**Streaming Multiprocessor（SM，流式多处理器）**：包含核心与缓存的 GPU 计算单元。

**Structured output（结构化输出）**：遵循特定 schema 的 LLM 输出。通过 logit biasing 把生成约束到给定 schema，而非依赖提示词。

**SXM（GPU 形态）**：插槽式 GPU 模块，支持更高带宽连接、供电能力也强于 PCIe。SXM 形态 GPU 基础规格往往更高，是推理的标准形态。

**Temperature（温度）**：控制 token 选择的随机性：取值越低（如 0.1）输出越确定，越高（如 1.5）多样性越强。

**Tensor Parallelism（TP，张量并行）**：在节点内把 tensor 运算切分到多块 GPU。单用户延迟最佳，但需要频繁的 all-reduce 同步。

**TensorRT**：NVIDIA 的优化运行时，通过融合 kernel、量化等实现高性能推理。

**TensorRT-LLM**：NVIDIA 构建的推理引擎，提供 Python API，以及 TensorRT 引擎和 PyTorch 后端两条执行路径，支持融合 kernel、量化和投机解码。

**Thread（线程）**：GPU 上的最小执行单元。kernel 启动大量线程以实现大规模并行。

**Throughput（吞吐）**：单位时间完成的总工作量（例如每秒总 token 数）。

**Time to first byte（TTFB，首字节时间）**：到返回输出第一个字节所需的时间，属延迟指标。

**Time to first token（TTFT，首 token 时间）**：到返回输出第一个 token 所需的时间，属延迟指标。

**Token**：LLM 文本处理的原子单位。token 是一个表示若干字符的整数。对多数 tokenizer，英文中 token 与单词之比约为 4:3。

**Tokenizer**：确定性地把字符串转换成 token 序列，反之亦然。不同模型使用不同 tokenizer，更高效的 tokenizer 能改善端到端延迟。

**Tokens per second（TPS，每秒 token 数）**：见 perceived TPS。衡量每秒流式送达终端用户的 token 数的延迟指标。

**Training（训练）**：用反向传播和优化从数据中学习模型权重的过程。训练算力密集，通常在大型 GPU 集群上运行，产出推理所用的权重。

**Transformer**：生成式 AI 模型的基础架构。

**Transformers（库）**：LLM 及其他基于 transformer 的模型的参考实现。

**Triton Inference Server**：NVIDIA 的生产级服务框架，支持多种后端。

**VAE（variational autoencoder，变分自编码器）**：在图像与视频生成模型推理中，用于从潜空间解码到像素空间（训练时也用于从像素编码到潜空间）。

**Vector database（向量数据库）**：存储和查询 Embedding 模型生成的语义向量的数据库。

**Vector similarity（向量相似度）**：基于余弦相似度等公式检查两个向量的接近程度。相似度高的向量编码了相近的语义。

**Vera CPU**：NVIDIA 基于 ARM 的 CPU，CPU 与 GPU 之间具有高带宽芯片间互联。随 Rubin GPU 架构世代接替 Grace。

**Vision-language model（VLM，视觉语言模型）**：接受图像、视频加文本提示，输出文本。

**vLLM**：被广泛采用的推理引擎，模型与硬件支持面广，默认配置表现强。

**Vocabulary（词表）**：LLM 用来表示数据的全部 token 集合，通常超过 10 万个。

**Voice activity detection（VAD，语音活动检测）**：轻量模型，把音频流或文件切分成含语音的块，供 ASR 使用。

**VRAM（device memory，显存）**：GPU 上的内存，用于权重、KV 和激活值。显存总量决定模型大小与 KV 余量，带宽决定 decode TPS。

**WebSocket**：轻量双向流式传输，适合非结构化音频块和实时交互。

**Weights-only quantization（仅权重量化）**：只降低线性层模型权重的精度，把 KV cache、注意力等其他组件保留在更高精度。最保守的量化方式，质量保持最好，性能提升最小。

**Workload plane（multi-cloud，工作负载平面）**：拥有算力资源、运行推理并处理请求的单个集群。
