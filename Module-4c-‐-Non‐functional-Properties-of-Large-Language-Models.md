# 1. Hallucinations in Large Language Models

## 1.1 Definition and Taxonomy of Hallucinations

### 1.1.1 Core Definition: False or Misleading NLG Output Presented as Fact
In the context of Artificial Intelligence and Natural Language Generation (NLG), **hallucinations** are defined as AI-generated text that presents false, ungrounded, or misleading information as established facts. 

A classic illustrative example is a language model generating the sentence:
> *"Barack Obama lives in Paris."*

In this output, the entity *"Paris"* constitutes a hallucination because Barack Obama does not live in Paris. 

It is important to emphasize that hallucinations are not exclusive to modern Large Language Models (LLMs). The term and its study predate modern transformer-based LLMs and originated in earlier NLG tasks, including Machine Translation (MT), Automatic Summarization, Question Answering (QA), and Dialogue Generation.

### 1.1.2 Intrinsic vs. Extrinsic Hallucinations
When categorizing hallucinations, research distinguishes between two fundamental types based on whether the generated content contradicts a given source document or fabricates claims beyond the source and real-world reality:

#### 1.1.2.1 Intrinsic Hallucinations (Source Contradiction in MT and Summarization)
**Intrinsic hallucinations** refer to generated outputs that directly contradict the information provided in the source input.
* **Primary Application Context**: Most relevant for conditional text generation tasks that rely on explicit, user-provided source texts (e.g., Machine Translation, Document Summarization).
* **Concrete Example**: Consider an automatic summarization system tasked with summarizing a news article about COVID-19 vaccines. If the source article states that the vaccine was developed in 2020, but the model outputs:
  > *"The first COVID-19 vaccine was developed in 2015."*
  This is an intrinsic hallucination because it explicitly contradicts the source input.

#### 1.1.2.2 Extrinsic Hallucinations (Unverifiable / Non-factual Generation in LLMs)
**Extrinsic hallucinations** refer to generated statements that cannot be verified from or supported by the source input, and are additionally false in real-world reality.
* **Primary Application Context**: Extrinsic hallucination is the primary failure mode observed in open-ended LLMs where source inputs consist of prompt instructions rather than reference documents. Extrinsic hallucinations represent statements unsupported by the model's training data or general world knowledge.
* **Concrete Example**: Using the same COVID-19 summarization task, if the model generates:
  > *"By 2030, the virus causing COVID-19 will have disappeared."*
  This output represents an extrinsic hallucination. It cannot be verified or substantiated from the source text, nor does it reflect verifiable facts in real-world reality.

## 1.2 Primary Causes of Hallucinations

### 1.2.1 Data Quality and Noise in Training Sets

#### 1.2.1.1 Pseudo-Parallel Heuristics in Machine Translation and Summarization
Web-scale dataset collection frequently relies on automated heuristic alignment to extract target-source pairs (e.g., pairing sentences across web pages for Machine Translation or pairing full news articles with lead paragraphs for Summarization).
* **Source-Target Mismatch**: These pseudo-parallel datasets often contain target sentences with extra or unaligned information that is absent from the source text.
* **Algorithmic Learning Effect**: When trained on noisy pairs, models learn that generating target tokens containing ungrounded or extraneous information is acceptable. Consequently, the model encodes a systematic tendency to produce hallucinated tokens during inference.

#### 1.2.1.2 Conflict Between Creative Diversity and Factual Knowledge Alignment
Unlike rigid sequence-to-sequence tasks (e.g., exact translation), general-purpose LLMs and conversational dialogue systems are designed to balance two competing objectives:
1. **Factual Grounding**: Generating true, accurate statements aligned with real-world knowledge.
2. **Output Diversity & Creativity**: Generating novel, engaging, and non-repetitive conversational responses.

In open-ended dialogue, introducing novel context or creative elaboration is desirable. However, this inherent demand for diversity conflicts directly with strict factual constraints, creating a fundamental tension that causes models to fabricate content.

### 1.2.2 Algorithmic, Modeling, and Decoding Factors

#### 1.2.2.1 Imperfect Representation Learning and Decoder Encoding Errors
* **Input Encoding Deficits**: Suboptimal representation learning in the model's encoder or lower transformer layers leads to corrupted feature embeddings of the prompt or source text.
* **Decoder Attention Errors**: Cross-attention mechanisms in sequence-to-sequence architectures or self-attention layers in decoder-only LLMs may attend to incorrect input token positions, causing the model to misinterpret the prompt context and generate misplaced information.

#### 1.2.2.2 Randomness in Decoding and Exposure Bias from Teacher Forcing
* **Stochastic Decoding Strategies**: Non-deterministic decoding algorithms (e.g., top- $k$ sampling, top- $p$ nucleus sampling, elevated temperature scaling) introduce randomness into token selection. This stochasticity can lead the model to sample lower-probability tokens that violate factual consistency.
* **Exposure Bias**: During supervised training with **Teacher Forcing**, the model conditions on ground-truth target tokens $y^*\_{1:t-1}$ at step $t$:

  $$P(y_t \mid y^*_{1:t-1}, x)$$

  At inference time, however, the gold tokens are unavailable, forcing the model to condition on its own previously generated tokens $\hat{y}\_{1:t-1}$:

  $$P(y_t \mid \hat{y}_{1:t-1}, x)$$

  If the model generates an initial minor error or stylistic discrepancy during inference, the input distribution shifts away from the training distribution. This discrepancy compounds autoregressively across subsequent time steps, leading to severe downstream hallucinations.

#### 1.2.2.3 Parametric Knowledge Bias vs. User Source Input
Modern LLMs store massive world knowledge within their parameters (parametric memory). 
When a user prompt asks the model to perform a non-parametric task based on a provided document (e.g., summarizing an uploaded text or answering questions from a specific passage), the model's strong parametric memory often competes with the user's input $x$. If the parametric knowledge bias overrides the source context, the decoder outputs parametric fabrications rather than adhering to the user's provided input.

## 1.3 Detection Methods

### 1.3.1 Reference-Based Evaluation vs. Poor Correlation with Human Judgment
In benchmark evaluation settings, hallucination detection has traditionally relied on reference-based metrics that compute $n$-gram or string overlaps between generated outputs and gold-standard human references.
* **Practical Limitations**: Reference-based evaluation requires pre-annotated reference datasets, making it unfeasible for real-world, open-ended LLM deployment.
* **Poor Human Alignment**: Empirical studies demonstrate that automated reference-matching metrics exhibit poor correlation with human judgments regarding factual accuracy and hallucination severity.
* **Takeaway**: While reference-based metrics provide preliminary offline performance estimates during model development, they cannot guarantee factual reliability in high-stakes operational environments.

### 1.3.2 Model-Based Metrics (Information Extraction, QA Entailment, Language Modeling)
To enable reference-free detection, modern approaches utilize secondary verification models to evaluate the factual integrity of generated text:
* **Information Extraction (IE)**: Structured subject-predicate-object triples $\left( s, p, o \right)$ are extracted from both the source prompt and the generated text. A predicate-matching pipeline verifies whether the generated relational triples are logically supported by the source.
* **Question Answering (QA) & Natural Language Inference (NLI) Entailment**: 
  1. An automatic Question Generation (QG) system generates question-answer pairs based on the generated text.
  2. A separate QA system answers those questions using the source document or external knowledge base.
  3. An NLI entailment classifier checks whether the source text logically entails the generated answers.
* **Language Modeling Confidence**: Examining predictive probability distributions and token-level log-likelihood values to flag outputs where model uncertainty is high.

*Current Status*: Hallucination detection remains an active research frontier in NLP, as existing automated metrics cannot detect all fine-grained factual inaccuracies.

## 1.4 Mitigation and Avoidance Strategies

### 1.4.1 Data-Level Filtering and Noise Reduction
* **Curated Data Pipelines**: Employing rigorous human annotation workflows or high-precision automated noise filters during dataset construction.
* **Deduplication and Scrubbing**: Removing unaligned pseudo-parallel pairs and erroneous web-crawled content prior to pre-training and fine-tuning, preventing models from learning hallucination-inducing patterns.

### 1.4.2 Modeling and Inference Adjustments (Explicit Planning, Chain of Thought, Post-Processing)
* **Explicit Content Planning**: Decoupling text generation into a distinct two-stage process: first generating an explicit structural content plan, then conditioning the surface realization decoder on that plan to maintain strict structural control.
* **Chain of Thought (CoT) Prompting**: Structuring prompts to force the LLM to generate explicit intermediate step-by-step reasoning paths prior to producing the final answer, reducing logical leaps and factual errors.
* **Post-Processing Verification & Filtering**: Utilizing post-hoc critique models or automated rule-based filters to inspect initial model generations, flagging or rewriting hallucinatory segments before serving the final output to users.

### 1.4.3 Enhancing Verifiability via Citations
Rather than attempting to eliminate hallucinations entirely through algorithmic means alone, modern systems reduce the operational risks of hallucinations by enhancing output verifiability through explicit document references.

#### 1.4.3.1 Co-Generated References During Output Generation
The LLM is trained or prompted to generate inline reference citations directly alongside generated factual claims during decoding.
* **Mechanism**: As the model predicts tokens, it intersperses formal bibliographic citations (e.g., generating a factual statement followed directly by `[Miller et al., 2019]`).
* **Advantage**: Binds factual statements directly to explicit source references within a unified decoding pass.

#### 1.4.3.2 Post-Hoc Reference Retrieval for Human Verification
Text generation and reference grounding are divided into two modular phases:
1. **Unconstrained Generation**: The LLM generates the primary text response.
2. **Post-Hoc Retrieval & Matching**: A secondary retrieval system queries an external document index or database to find empirical sources supporting the generated statements and appends citation tags post-hoc.

*Primary Benefit of Citation Frameworks*: Providing verifiable references allows human domain experts (e.g., clinicians, legal researchers, educators) to quickly verify critical claims against primary sources, ensuring safety in mission-critical applications.
