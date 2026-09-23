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
