# 1. Large Language Models and Emergent Abilities

## 1.1 Evolutionary History of GPT Models

### 1.1.1 Early Pre-trained Models: GPT and GPT-2

#### 1.1.1.1 GPT (2018): Architecture and Foundations
The initial Generative Pre-trained Transformer (GPT) model, released in 2018, established the foundational paradigm of pre-training a language model on unannotated text corpora followed by task-specific fine-tuning. Architecturally, GPT is a standard Transformer decoder model trained auto-regressively on a standard causal language modeling objective.

Given a sequence of input tokens represented as feature vectors $\overrightarrow{x} = (x_1, x_2, \dots, x_N)$, the auto-regressive objective minimizes the negative log-likelihood over the sequence length $N$:

$$\mathcal{L}_{LM}(\theta) = -\sum\limits_{i=1}^{N} \log P(x_i \mid x_1, x_2, \dots, x_{i-1}; \theta)$$

In terms of scale and capability, early GPT was a fairly conventional pre-trained language model, sharing similarities in spirit with contemporary contextual representation models such as word embeddings, ELMo, and BERT. The baseline GPT model consisted of 12 Transformer decoder layers and contained approximately 170 million parameters ($170 \times 10^6$ parameters).

#### 1.1.1.2 GPT-2 (2019): Scale Expansion and Unsupervised Multitask Learning
Released in 2019, GPT-2 retained an architectural design mostly identical to GPT—utilizing a multi-layer Transformer decoder—with only minor structural adjustments. However, GPT-2 represented a major shift in empirical scale:
* **Parameter Scale:** GPT-2 expanded the model depth to 48 layers, containing approximately 1,542 million parameters ($\sim 1.54 \text{ billion}$ parameters), roughly a $9\times$ increase in parameter capacity over GPT.
* **Pre-training Volume:** The pre-training dataset size was increased by approximately $10\times$ compared to the corpus seen by original GPT.

The landmark paper introducing GPT-2, titled *"Language Models are Unsupervised Multitask Learners"*, highlighted the emergence of natural multi-task execution capabilities. When pre-trained on a sufficiently large and diverse web corpus, a language model naturally observes instances of various NLP tasks (e.g., translation, summarization, question answering) embedded within plain text. Consequently, the model learns to perform multiple tasks simultaneously without requiring task-specific structural modifications or explicit fine-tuning pipelines.

### 1.1.2 The Emergence of LLMs: GPT-3, ChatGPT, and GPT-4

#### 1.1.2.1 GPT-3 (2020): Few-Shot Learning at 175B Scale
GPT-3 marked the transition into the modern Large Language Model (LLM) regime. Introduced in the 2020 paper *"Language Models are Few-Shot Learners"*, GPT-3 contains 175 billion parameters ($175 \times 10^9$), representing a $100\times$ parameter scale increase over GPT-2 and more than a $10\times$ increase over any non-sparse language model of its time.

GPT-3 demonstrated that scaling model capacity and pre-training data enables **In-Context Learning (ICL)** or **Few-Shot Learning** without any backpropagation or gradient updates:
* **Zero-Update Adaptation:** The model adapts to new tasks purely through natural language instructions and $k$-shot task demonstrations provided directly in the input sequence.
* **Task Versatility:** GPT-3 achieved competitive state-of-the-art results across translation, reading comprehension, cloze tasks, word unscrambling, on-the-fly arithmetic, and human-like news article generation.

#### 1.1.2.2 ChatGPT (2022): Instruction Tuning and RLHF Alignment
Released in late 2022, ChatGPT popularized LLMs worldwide. While built upon large-scale auto-regressive pre-training similar to GPT-3, ChatGPT integrated explicit alignment fine-tuning paradigms:
1. **Supervised Fine-Tuning (SFT):** Fine-tuning the base language model on curated human-written instruction and dialogue pairs.
2. **Reinforcement Learning from Human Feedback (RLHF):** Aligning model outputs with human preferences regarding helpfulness, accuracy, and safety using reward modeling and Policy Gradient methods (such as PPO).

#### 1.1.2.3 GPT-4 (2023): Multimodality and Benchmark Advances
Introduced in 2023, GPT-4 expanded the capabilities of large language models from single-modality text processing to **multimodal learning**. GPT-4 accepts both textual inputs and visual image inputs, generating text outputs. Benchmark evaluations (such as MMLU across multiple languages) demonstrated a significant jump in reasoning, academic performance, and domain-specific accuracy compared to GPT-3.5.

## 1.2 Defining "Large" in Language Models and Emergent Properties

### 1.2.1 Qualitative vs. Quantitative Scale Thresholds
In natural language processing, there is no rigid mathematical or parametric boundary that formally defines when a model becomes a "Large Language Model." The threshold is largely empirical and evolves over time:
* **Pre-trained Language Models (PLMs):** Models such as GPT (170M) and GPT-2 (1.5B) are historically categorized as standard pre-trained language models rather than LLMs.
* **Large Language Models (LLMs):** Models at the scale of GPT-3 (175B), ChatGPT, and GPT-4 represent the true LLM regime, characterized by hundreds of billions of parameters trained on multi-terabyte token corpora.

### 1.2.2 Emergent Abilities in Scaling
An **emergent ability** is a capability that is absent in smaller language models but spontaneously appears when scaling the model parameter count and training data beyond a critical threshold. Scaling up model size leads not merely to quantitative drops in cross-entropy loss, but to qualitative shifts in problem-solving performance—such as multi-step arithmetic, symbolic manipulation, instruction following, and few-shot in-context adaptation.

## 1.3 Practical Limitations and Risk Factors

### 1.3.1 Hallucinations and Factuality Risks
Despite state-of-the-art fluency, LLMs exhibit a fundamental flaw known as **hallucination**—generating outputs that sound plausible and authoritative but are factually incorrect, ungrounded, or completely fabricated.
* **High-Stakes Domains:** In safety-critical fields such as medicine, law, or financial engineering, unverified LLM usage poses significant risks. Users and engineers must implement verification protocols or avoid relying solely on raw model outputs.

### 1.3.2 Context Window Constraints
LLMs operate under a finite maximum context length constraint. A model cannot ingest arbitrarily long text sequences (e.g., entire books or massive code repositories) in a single forward pass without exceeding memory bounds or token attention limits.

### 1.3.3 Language Coverage and Low-Resource Gaps
The capabilities of LLMs heavily depend on the distribution of their pre-training data. High-resource languages (e.g., English) dominate performance benchmarks, whereas low-resource or underrepresented regional languages suffer from performance degradation due to sparse training data.

## 1.4 Open-Source and Accessible LLM Ecosystem

### 1.4.1 Open-Weight Models: LLaMA, Vicuna, and BLOOM
Alongside proprietary closed-API models (e.g., GPT-3.5, GPT-4), the open-source community provides open-weight models that democratize LLM research and deployment:
* **LLaMA Series (Meta):** Highly optimized base models designed for efficient local execution and academic research.
* **Vicuna:** An instruction-tuned conversational model derived from fine-tuning LLaMA on user-shared conversations.
* **BLOOM:** A massively multilingual, open-access language model developed by BigScience, explicitly trained on dozens of diverse natural and programming languages.

# 2. Parameter-Efficient Fine-Tuning (PEFT)

## 2.1 Motivation for Parameter-Efficient Adaptation

### 2.1.1 Computational, Memory, and Time Bottlenecks of Full Fine-Tuning
Large Language Models (LLMs) are characterized by billions of trainable parameters. Standard or full fine-tuning requires updating all weight matrices within the network during downstream task adaptation. While effective, updating every parameter introduces severe operational bottlenecks:
* **Memory Footprint:** Training requires storing not only the base model weights, but also optimizer states (such as momentum and variance vectors in Adam/AdamW), activation maps, and gradient tensors. For a model with $N$ parameters, the memory overhead during training is typically $4 \times$ to $6 \times$ larger than that required for inference alone.
* **Storage Overhead:** Storing full copies of fine-tuned weights for each distinct downstream task requires gigabytes to tens of gigabytes of disk space per application.
* **Compute and Time Demands:** Backpropagating gradients through all layers across massive datasets demands high-end distributed GPU infrastructure, taking days or weeks on standard hardware.

### 2.1.2 Key Practical Benefits: Cost Efficiency, Training Speed, and Data Privacy
Parameter-Efficient Fine-Tuning (PEFT) strategies address these computational bottlenecks by keeping the vast majority of the pre-trained model weights frozen ($\nabla_{\Theta_{\text{base}}} \mathcal{L} = \overrightarrow{0}$) and updating only a tiny fraction ($\le 1\%$) of new or selected parameters:
* **Cost Efficiency:** Reduces GPU VRAM consumption dramatically, enabling fine-tuning of multi-billion parameter models on single commercial or desktop-grade GPUs.
* **Training Speed:** Decreases backpropagation time and gradient calculation overhead, accelerating experimental cycles.
* **Data Privacy and On-Premise Execution:** Allows organizations to keep sensitive data in-house by fine-tuning models on local infrastructure, eliminating the necessity of transmitting confidential inputs to third-party cloud API providers.
* **Modular Storage:** Task adaptation yields lightweight parameter files (often only a few megabytes), facilitating seamless task switching in production servers.

## 2.2 Taxonomy of PEFT Techniques

### 2.2.1 Parameter Addition Methods
Parameter addition techniques introduce small, trainable auxiliary modules into the architecture while leaving the pre-trained base parameters frozen.

#### 2.2.1.1 Adapters: Bottleneck Architectures and Freezing Backbone Weights
Adapter modules (Houlsby et al., 2019) insert lightweight bottleneck feed-forward layers directly after the Multi-Head Attention (MHA) and Feed-Forward Network (FFN) blocks of Transformer layers. 

Let $\overrightarrow{h} \in \mathbb{R}^{d}$ represent the hidden state vector output from a Transformer layer sub-component. An adapter module projects $\overrightarrow{h}$ down to a lower-dimensional bottleneck space $m$ (where $m \ll d$), applies a non-linear activation function $\sigma(\cdot)$, and projects it back to the original dimension $d$:

$$\overrightarrow{h}\_{\text{adapter}} = \overrightarrow{h} + \sigma\left(\overrightarrow{h} \mathbf{W}\_{\text{down}}\right) \mathbf{W}\_{\text{up}}$$

where $\mathbf{W}\_{\text{down}} \in \mathbb{R}^{d \times m}$ and $\mathbf{W}\_{\text{up}} \in \mathbb{R}^{m \times d}$.

During fine-tuning, the base Transformer parameters $W_0$ remain strictly frozen, and gradients are updated exclusively for $\mathbf{W}\_{\text{down}}$ and $\mathbf{W}\_{\text{up}}$. While adapters reduce storage and training memory, they introduce sequential operations into the network path, resulting in non-negligible inference latency.

### 2.2.2 Soft Prompting Methods
Soft prompting approaches perform adaptation in the continuous embedding space rather than modifying model weight layers.

#### 2.2.2.1 Prefix Tuning and Prompt Tuning: Trainable Task Prefix Vectors
Prefix Tuning (Li and Liang, 2021) and Prompt Tuning (Lester et al., 2021) prepends a sequence of continuous trainable vectors—termed soft prompts or prefixes—to the input token representations or to the key ($\mathbf{K}$) and value ($\mathbf{V}$) matrices within Multi-Head Attention blocks across Transformer layers.

For an attention mechanism receiving key matrix $\mathbf{K} \in \mathbb{R}^{L \times d}$ and value matrix $\mathbf{V} \in \mathbb{R}^{L \times d}$ (where $L$ is sequence length), trainable prefix matrices $\mathbf{P}_K \in \mathbb{R}^{P \times d}$ and $\mathbf{P}_V \in \mathbb{R}^{P \times d}$ of prefix length $P$ are prepended:

$$\mathbf{K}_{\text{new}} = \left[\mathbf{P}_K \,;\, \mathbf{K}\right], \quad \mathbf{V}_{\text{new}} = \left[\mathbf{P}_V \,;\, \mathbf{V}\right]$$

During training, only the prefix parameter vectors are updated via backpropagation. Key trade-offs include:
* Soft prompts consume a portion of the available input sequence context window (reducing maximum prompt space by length $P$).
* Additional key and value computations at every layer add slight inference processing overhead.

### 2.2.3 Selective Parameter Masking
Selective parameter masking adapts pre-trained models by training a sparse subset of existing weights without adding new structural modules.

#### 2.2.3.1 Individual vs. Group-based Parameter Selection by Importance
Parameter selection methods identify and unfreeze a sparse fraction of parameters determined by importance criteria (such as gradient magnitude or sensitivity analysis):
* **Individual Parameter Masking (Unstructured Sparsity):** Selects scattered individual scalar weights across matrices. While parameter counts are low, unstructured sub-matrices cannot leverage parallel tensor processing on modern GPUs, resulting in suboptimal memory access patterns and limited speedup.
* **Group-based Parameter Masking (Structured Sparsity):** Groups parameters into structured clusters (e.g., entire rows, columns, or attention heads). Eliminating or freezing whole structural blocks aligns cleanly with GPU hardware processing pipelines, optimizing compute efficiency during training.

### 2.2.4 Reparameterization Techniques
Reparameterization methods parameterize weight updates during training such that they can be mathematically transformed back into the original weight structure prior to deployment.

#### 2.2.4.1 Low-Rank Adaptation (LoRA): Matrix Decomposition and Zero Added Inference Latency
Low-Rank Adaptation (LoRA; Hu et al., 2021) is based on the intrinsic low-rank hypothesis, which posits that weight updates during task adaptation reside in a subspace of significantly lower rank than the full parameter space.

For a pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA decomposes the weight update matrix $\Delta W \in \mathbb{R}^{d \times k}$ into two low-rank factor matrices $\mathbf{A} \in \mathbb{R}^{d \times r}$ and $\mathbf{B} \in \mathbb{R}^{r \times k}$, where the rank $r \ll \min(d, k)$:

$$\Delta W = \mathbf{A} \mathbf{B}$$

The forward pass for an input vector $\overrightarrow{x} \in \mathbb{R}^{d}$ is computed as:

$$\overrightarrow{h} = W_0 \overrightarrow{x} + \Delta W \overrightarrow{x} = W_0 \overrightarrow{x} + \dfrac{\alpha}{r} \mathbf{A} \mathbf{B} \overrightarrow{x}$$

where $\dfrac{\alpha}{r}$ is a constant scaling hyperparameter ($\alpha$ is a constant scaling factor, $r$ is the rank).

To ensure that $\Delta W = \mathbf{0}$ at the start of training (preserving exact pre-trained model outputs at step 0), initialization is configured as follows:
* Matrix $\mathbf{A}$ is initialized using a random Gaussian distribution: $\mathbf{A} \sim \mathcal{N}\left(0, \sigma^2\right)$.
* Matrix $\mathbf{B}$ is initialized to exact zeros: $\mathbf{B} = \mathbf{0}$.

During fine-tuning, $W_0$ remains completely frozen, and only $\mathbf{A}$ and $\mathbf{B}$ receive gradient updates. 

Prior to inference deployment, the low-rank product can be added directly into the pre-trained weights offline:

$$W_{\text{deployment}} = W_0 + \dfrac{\alpha}{r} \mathbf{A} \mathbf{B}$$

Because $W_{\text{deployment}} \in \mathbb{R}^{d \times k}$ matches the exact structural shape of the original weight matrix, LoRA introduces **zero added inference latency** and no additional memory footprint during serving.

## 2.3 Hybrid PEFT Strategies and Comparative Trade-offs

Individual PEFT paradigms can be combined into hybrid strategies (e.g., combining LoRA reparameterization with soft prefix vectors or quantization techniques) to maximize parameter efficiency across constraints.

The table below summarizes the operational trade-offs across PEFT paradigms:

| Fine-Tuning Strategy | Trainable Parameters | Storage Footprint | Training Memory Overhead | Added Inference Latency | Context Window Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Fine-Tuning** | $100\%$ | High (Full model per task) | High ($4\times - 6\times$ base) | None | None |
| **Adapters** | $< 1\%$ | Low (Bottleneck matrices) | Low | Low to Moderate (Sequential layers) | None |
| **Soft Prompting** | $< 0.1\%$ | Very Low (Prefix vectors) | Low | Low (Extended key/value keys) | Consumes $P$ tokens |
| **Selective Masking** | $1\% - 5\%$ | Low (Sparse mask indices) | Low to Moderate | None (if structured) | None |
| **LoRA** | $< 0.5\%$ | Very Low (Low-rank factors) | Very Low | **Zero** (Via matrix merging) | None |
