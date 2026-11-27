# 附录 B 推荐阅读

本书只是推理工程领域的一份入门。支撑大规模高性能推理的每一项技术与方法，都有无尽的深度可以挖掘。

如果你想再找一本书继续学习，我有三个推荐：

- **《AI Engineering: Building Applications with Foundation Models》**，Chip Huyen 著（O'Reilly Media，2025）：这本极受欢迎的书全面介绍了 AI 工程的各个主题。
- **《Build a Large Language Model (From Scratch)》**，Sebastian Raschka 著（Manning，2024）：这本动手型书籍详细拆解了 LLM 架构。
- **《AI Systems Performance Engineering: Optimizing Model Training and Inference Workloads with GPUs, CUDA, and PyTorch》**，Chris Fregly 著（O'Reilly Media，2025）：这本新书聚焦于为性能而构建。

AI 行业变化很快，新模型、新研究、新实现不断发布。我和同事会把最新工作发布在 Baseten 博客上：<https://www.baseten.com/blog>。

本附录按主题整理了论文、文档、书籍和博客，供你作为推理工程师继续深入。各主题内的条目按标题字母顺序排列。

## 架构

- "Attention is All You Need"，Ashish Vaswani 等（NeurIPS，2017），<https://arxiv.org/abs/1706.03762>
- "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"，Jacob Devlin 等（NAACL，2019），<https://arxiv.org/abs/1810.04805>
- "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models"，Junnan Li 等（ICML，2023），<https://arxiv.org/abs/2301.12597>
- 《Deep Learning》，Ian Goodfellow、Yoshua Bengio、Aaron Courville 著（The MIT Press，2016），<https://www.deeplearningbook.org/>
- 《Deep Learning with Python（第 2 版）》，François Chollet 著（Manning，2021），<https://www.manning.com/books/deep-learning-with-python-second-edition>
- "Denoising Diffusion Probabilistic Models"，Jonathan Ho 等（arXiv abs/2006.11239，2020），<https://arxiv.org/abs/2006.11239>
- "DiT: Scalable Diffusion Models with Transformers"，William Peebles、Saining Xie（ICCV，2022），<https://arxiv.org/abs/2212.09748>
- "FlashAttention: Fast and Memory-Efficient Exact Attention with IO Awareness"，Tri Dao 等（arXiv abs/2205.14135，2022），<https://arxiv.org/abs/2205.14135>
- "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"，Tri Dao（arXiv abs/2307.08691，2023），<https://arxiv.org/abs/2307.08691>
- "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"，Jay Shah 等（arXiv abs/2407.08608，2024），<https://arxiv.org/abs/2407.08608>
- Flash-Attention-4，Tri Dao（Dao AI Research Lab，2025），<https://github.com/Dao-AILab/flash-attention>
- "Imagen Video: High Definition Video Generation with Diffusion Models"，Jonathan Ho 等（arXiv abs/2210.02303，2022），<https://arxiv.org/abs/2210.02303>
- "Language Models Are Few-Shot Learners"，Tom Brown 等（arXiv abs/2005.14165），<https://arxiv.org/abs/2005.14165>
- "Learning Transferable Visual Models from Natural Language Supervision"，Alec Radford 等（ICML，2021），<https://arxiv.org/abs/2103.00020>
- "Longformer: The Long-Document Transformer"，Iz Beltagy 等（arXiv abs/2004.05150，2020），<https://arxiv.org/abs/2004.05150>
- "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"，Albert Gu、Tri Dao（arXiv abs/2312.00752，2023），<https://arxiv.org/abs/2312.00752>
- "Matryoshka Representation Learning"，Aditya Kusupati 等（NeurIPS，2022），<https://arxiv.org/abs/2205.13147>
- "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"，Noam Shazeer 等（arXiv abs/1701.06538，2017），<https://arxiv.org/abs/1701.06538>
- "Reformer: The Efficient Transformer"，Nikita Kitaev 等（arXiv abs/2001.04451，2020），<https://arxiv.org/abs/2001.04451>
- "Robust Speech Recognition via Large-Scale Weak Supervision"，Alec Radford 等（ICML，2022），<https://arxiv.org/abs/2212.04356>
- "RoFormer: Enhanced Transformer with Rotary Position Embedding"，Jianlin Su 等（arXiv abs/2104.09864，2021），<https://arxiv.org/abs/2104.09864>
- "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis"，Dustin Podell 等（arXiv abs/2307.01952，2023），<https://arxiv.org/abs/2307.01952>
- "Segment Anything"，Alexander Kirillov 等（ICCV，2023），<https://arxiv.org/abs/2304.02643>
- "Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks"，Nils Reimers、Iryna Gurevych（arXiv abs/1908.10084，2019），<https://arxiv.org/abs/1908.10084>
- "The Llama 3 Herd of Models"，Aaron Grattafiori 等（arXiv 2407.21783，2024），<https://arxiv.org/abs/2407.21783>
- "Video Diffusion Models"，Jonathan Ho 等（arXiv abs/2204.03458，2022），<https://arxiv.org/abs/2204.03458>
- "Visual Instruction Tuning"，Haotian Liu 等（arXiv abs/2304.08485，2023），<https://arxiv.org/abs/2304.08485>

## 开发者工具

- BitsAndBytes，bitsandbytes-foundation，<https://github.com/TimDettmers/bitsandbytes>
- ComfyUI，comfyanonymous，<https://github.com/comfyanonymous/ComfyUI>
- 《CUDA by Example: An Introduction to General Purpose GPU Programming》，Jason Sanders、Edward Kandrot（NVIDIA developer，2025），<https://developer.nvidia.com/cuda-example>
- 《CUDA C++ Programming Guide Release 13.0》，NVIDIA（2025），<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- 《CUDA cuBLAS Release 13.0》，NVIDIA（2025），<https://docs.nvidia.com/cuda/cublas/>
- CUTLASS，NVIDIA，<https://github.com/NVIDIA/cutlass>
- DeepGEMM，DeepSeek-ai，<https://github.com/deepseek-ai/DeepGEMM>
- Hugging Face Diffusers，Hugging Face，<https://huggingface.co/docs/diffusers/index>
- LMCache，LMCache Project，<https://github.com/LMCache/LMCache>
- 《NVIDIA Dynamo Documentation》，NVIDIA（2025），<https://docs.nvidia.com/dynamo/latest/index.html>
- NVIDIA Nsight Systems，NVIDIA，<https://developer.nvidia.com/nsight-systems>
- NVIDIA Triton Inference Server，NVIDIA，<https://github.com/triton-inference-server/server>
- ONNX Runtime，Microsoft，<https://onnxruntime.ai/>
- "PyTorch Performance Tuning Guide"，Szymon Migacz（PyTorch Foundation，2020），<https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html>
- "PyTorch Profiler"，Shivam Raikundalia（PyTorch Foundation，2021），<https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html>
- SGLang Project，LMSYS Org，<https://github.com/sgl-project/sglang>
- 《TensorRT Documentation》，NVIDIA（2025），<https://docs.nvidia.com/deeplearning/tensorrt/>
- TensorRT-LLM，NVIDIA，<https://github.com/NVIDIA/TensorRT-LLM>
- Transformers，Hugging Face，<https://huggingface.co/docs/transformers/index>
- vLLM Project，The Linux Foundation，<https://github.com/vllm-project/vllm>

## 前沿开放模型

- DeepSeek，DeepSeek AI，<https://huggingface.co/deepseek-ai>
- FLUX，Black Forest Labs，<https://huggingface.co/blackforest-labs>
- Gemma，Google，<https://huggingface.co/google>
- GLM，Z.ai，<https://huggingface.co/zai-org>
- GPT OSS，OpenAI，<https://huggingface.co/openai>
- Kimi，Moonshot AI，<https://huggingface.co/moonshotai>
- Llama，Meta Llama，<https://huggingface.co/meta-llama>
- MiniMax，MiniMax AI，<https://huggingface.co/MiniMaxAI>
- Mistral，Mistral AI，<https://huggingface.co/mistralai>
- Nemotron，NVIDIA，<https://huggingface.co/nvidia>
- Orpheus，Canopy Labs，<https://huggingface.co/canopylabs>
- Qwen，Alibaba Qwen，<https://huggingface.co/Qwen>
- Wan，Wan-AI，<https://huggingface.co/Wan-AI>
- Whisper，OpenAI，<https://huggingface.co/openai>

## GPU 基础设施

- 《Designing Data-Intensive Applications》，Martin Kleppmann 著（O'Reilly Media，2017），<https://dataintensive.net/>
- Grace Hopper / Grace Blackwell Systems，NVIDIA，<https://www.nvidia.com/en-us/data-center/grace-cpu/>
- GPU Glossary，Frye 等（Modal，2025），<https://modal.com/gpu-glossary>
- InfiniBand，NVIDIA，<https://www.nvidia.com/en-us/networking/products/infiniband/>
- 《Kubernetes Documentation》，The Kubernetes Authors（The Linux Foundation，2025），<https://kubernetes.io/docs/home/>
- 《NVIDIA Blackwell Architecture Technical Brief: Built for the Age of AI Reasoning》，NVIDIA（2025），<https://resources.nvidia.com/en-us-blackwell-architecture>
- 《NVIDIA H100 Tensor Core GPU Architecture: Exceptional Performance, Scalability and Security for the Data Center》，NVIDIA（2023），<https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c>
- "NVIDIA Tesla: A Unified Graphics and Computing Architecture"，E. Lindholm 等（IEEE Micro，2008 年 3–4 月），<https://ieeexplore.ieee.org/document/4523358>
- NVLink / NVSwitch，NVIDIA，<https://www.nvidia.com/en-us/data-center/nvlink/>
- 《Programming Massively Parallel Processors: A Hands-on Approach》，Wen-mei Hwu、David Kirk、Izzat El Hajj 著（Morgan Kaufmann，2022）
- SemiAnalysis，Dylan Patel（SemiAnalysis，2025），<https://semianalysis.com/>
- 《Site Reliability Engineering: How Google Runs Production Services》，Betsy Beyer 等编（O'Reilly Media，2017），<https://sre.google/books/>

## 推理优化研究

- "Adversarial Diffusion Distillation"，Axel Sauer 等（ECCV，2023），<https://arxiv.org/abs/2311.17042>
- "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"，Ofir Press、Noah Smith、Mike Lewis（arXiv abs/2108.12409，2021），<https://arxiv.org/abs/2108.12409>
- "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"，Song Han（MIT，2024），<https://github.com/mit-han-lab/llm-awq>
- Cache-DIT，Vipshop，<https://github.com/vipshop/cache-dit>
- "CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion"，Jiayi Yao 等（EuroSys，2024），<https://arxiv.org/abs/2405.16444>
- "Adding Conditional Control to Text-to-Image Diffusion Models"，Lvmin Zhang 等（ICCV，2023），<https://arxiv.org/abs/2302.05543>
- "Beyond the Buzz: A Pragmatic Take on Inference Disaggregation"，Tiyasa Mitra 等（arXiv abs/2506.05508，2025），<https://arxiv.org/abs/2506.05508>
- "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding"，Yichao Fu 等（arXiv abs/2402.02057，2024），<https://arxiv.org/abs/2402.02057>
- "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"，Yuhui Li 等（arXiv abs/2401.15077，2024），<https://arxiv.org/abs/2401.15077>
- "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees"，Yuhui Li 等（EMNLP，2024），<https://arxiv.org/abs/2406.16858>
- "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test"，Yuhui Li 等（arXiv abs/2503.01840，2025），<https://arxiv.org/abs/2503.01840>
- "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"，Ye 等（arXiv abs/2501.01005，2025），<https://arxiv.org/abs/2501.01005>
- "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"，Elias Frantar（arXiv abs/2210.17323，2022），<https://arxiv.org/abs/2210.17323>
- "High-Resolution Image Synthesis with Latent Diffusion Models"，Robin Rombach 等（CVPR，2021），<https://arxiv.org/abs/2112.10752>
- "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference"，Simian Luo（arXiv abs/2310.04378，2023），<https://arxiv.org/abs/2310.04378>
- "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale"，Tim Dettmers 等（arXiv abs/2208.07339，2022），<https://arxiv.org/abs/2208.07339>
- "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"，Tianle Cai 等（arXiv abs/2401.10774，2024），<https://arxiv.org/abs/2401.10774>
- "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"，Mohammad Shoeybi 等（arXiv abs/1909.08053，2019），<https://arxiv.org/abs/1909.08053>
- "Efficient Memory Management for Large Language Model Serving with PagedAttention"，Woosuk Kwon 等（SOSP，2023），<https://arxiv.org/abs/2309.06180>
- "Fast Inference from Transformers via Speculative Decoding"，Yaniv Leviathan 等（ICML，2022），<https://arxiv.org/abs/2211.17192>
- "Ring Attention with Blockwise Transformers for Near-Infinite Context"，Hao Lin 等（arXiv abs/2310.01889，2023），<https://arxiv.org/abs/2310.01889>
- "SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"，Jintao Zhang 等（arXiv abs/2410.02367，2024），<https://arxiv.org/abs/2410.02367>
- Sequence/Context Parallelism，Megatron-LM for NVIDIA，<https://github.com/NVIDIA/Megatron-LM>
- SmoothQuant，Song Han（MIT），<https://github.com/mit-han-lab/smoothquant>
- "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot"，Elias Frantar、Dan Alistarh（arXiv abs/2301.00774，2023），<https://arxiv.org/abs/2301.00774>
- "SpecVLM: Fast Speculative Decoding in Vision-Language Models"，Haiduo Huang 等（arXiv abs/2509.11815，2025），<https://arxiv.org/abs/2509.11815>
- "TeaCache: Efficient KV Cache Compression via Tensor Decomposition"，Feng Lu 等（阿里巴巴通义视觉智能实验室，arXiv abs/2411.19108，2025），<https://github.com/ali-vilab/TeaCache>

## 智能评估

- ARC AGI Prize，Greg Kamradt（2025），<https://arcprize.org/>
- 《Evals for AI Engineers: Systematically Measuring and Improving AI Applications》，Shreya Shankar、Hamel Husain 著（O'Reilly Media，预计 2026 年出版），<https://www.oreilly.com/library/view/evals-for-ai/9798341660717/>
- Grade School Math: Training Verifiers to Solve Math Word Problems，Karl Cobbe、Vineet Kosaraju（arXiv abs/2110.14168，2021），<https://github.com/openai/grade-school-math>
- "How to Fine-Tune Qwen3 to GPT-4o Level Performance"，Greg Schoeninger（Fine-Tune Fridays，Oxen AI，2025），<https://ghost.oxen.ai/how-to-fine-tune-qwen3-to-gpt-4o-level-performance/>
- "Humanity's Last Exam"，Long Phan 等（Center for AI Safety 与 Scale AI，arXiv abs/2501.14249，2025），<https://www.lastexam.ai/>
- "HumanEval: Evaluating Large Language Models Trained on Code"，Michelle Pokrass、Qiming Yuan、Yichen Xu（OpenAI，2021），<https://github.com/openai/human-eval>
- "MMLU: Measuring Massive Multitask Language Understanding"，Dan Hendrycks 等（ICLR，2021），<https://github.com/hendrycks/test>
- "MTEB: Massive Text Embedding Benchmark"，Niklas Muennighoff 等（EACL，2022），<https://arxiv.org/abs/2210.07316>
- "SWE-Bench: Can Language Models Resolve Real-World Github Issues?"，Carlos Jimenez 等（ICLR，2024），<https://www.swebench.com/>
