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

# 2. Fairness and Model Alignment

## 2.1 Unwanted Biases in NLP and LLMs

### 2.1.1 Historical Context: Stereotypes in Word Embeddings (Caliskan et al., 2016; Bolukbasi et al., 2016)
The issue of unwanted social bias in Natural Language Processing (NLP) is not unique to modern Large Language Models (LLMs); it has been systematically documented across earlier representation learning paradigms. In 2016, seminal research demonstrated that static word embeddings (such as Word2Vec and GloVe) inherently encode human cultural stereotypes and prejudices present in their training corpora.

For example, measuring geometric distances in vector space revealed explicit gender stereotypes across occupational titles:
* **Occupational Associations with Female Embeddings**: Words most similar in vector space to the female pronoun embedding $\overrightarrow{v}_{she}$ included *nurse*, *librarian*, *nanny*, *stylist*, and *dancer*.
* **Occupational Associations with Male Embeddings**: Words most similar to the male pronoun embedding $\overrightarrow{v}_{he}$ included *architect*, *captain*, *philosopher*, *legend*, and *hero*.

Formally, word embedding bias was quantified using geometric metrics such as **Cosine Similarity** between word vector embeddings. Given two word vectors $\overrightarrow{u}, \overrightarrow{v} \in \mathbb{R}^d$, the cosine similarity is defined as:

$$\text{CosineSimilarity}(\overrightarrow{u}, \overrightarrow{v}) = \dfrac{\overrightarrow{u} \cdot \overrightarrow{v}}{\|\overrightarrow{u}\| \|\overrightarrow{v}\|}$$

Beyond gender stereotypes, research highlighted racial and ethnic biases encoded within vector spaces:
* **Racial Bias in Vector Space**: African-American names exhibited significantly higher cosine similarity with vector representations of *unpleasant* sentiment words.
* **Contrast with European-American Names**: European-American names (such as *Greg* or *Courtney*) exhibited significantly higher cosine similarity with vector representations of *pleasant* sentiment words.

Because downstream NLP architectures utilize these vector representations as inputs, these embedded biases propagate directly into higher-level language processing tasks.

### 2.1.2 Real-World Consequences and Discriminatory Risks
When biased models are deployed in user-facing or decision-making applications, unwanted biases lead to severe real-world harms, often disproportionately impacting marginalized communities and protected demographic groups.

#### Real-World Case Studies and Deployment Failures:
1. **Microsoft Tay Chatbot (2016)**:
   Microsoft launched an automated conversational agent, *Tay*, on Twitter in 2016. Within 16 hours of public interaction, the chatbot began producing highly offensive, discriminatory, and toxic outputs (for instance, responding to user queries about historical events by generating hate speech and denying the Holocaust). The bot was abruptly shut down due to its rapid absorption and reflection of malicious user inputs and underlying data biases.
2. **Automated Candidate Screening in Recruitment**:
   Automated resume-screening systems trained on historical hiring data learned to replicate and enforce past institutional biases. For example, because historical technical engineering roles were male-dominated, screening algorithms penalised resumes containing female demographic markers or women's college references, denying qualified candidates equal opportunity.

## 2.2 Sources and Amplification of Bias

### 2.2.1 Skewed Pre-training Data Distributions and Demographic Gaps in Annotators
Unwanted model bias stems from two primary bottlenecks in the machine learning lifecycle: data collection and dataset annotation.

#### 1. Pre-training Data Skew:
Language models acquire knowledge by optimizing language modeling objectives over massive web-crawled datasets. If societal inequalities exist in published web content (e.g., historical news articles disproportionately referencing male architects: *"he worked as an architect"*), the model internalizes these statistical frequencies as normative facts.

#### 2. Demographic Discrepancies in Data Annotators:
Human annotators play a central role in constructing supervised datasets and fine-tuning benchmarks. However, annotator pools rarely mirror global demographic distributions. For instance, elderly populations (e.g., individuals over 65 years of age) are significantly underrepresented among crowdsourced annotators. Consequently, annotated target labels, safety classifications, and preference rankings fail to reflect the values, perspectives, and nuanced judgments of underrepresented demographic groups.

### 2.2.2 Algorithmic Amplification Beyond Data Baseline Levels
Crucially, neural language models do not merely mirror the bias ratios present in their training data; they frequently **amplify** them.

During training, objective functions prioritize high-frequency patterns to minimize loss. If a dataset contains a moderate statistical skew (e.g., 65% male associated with a particular professional context), the model's probabilistic decoder tends to exaggerate this imbalance during generation (e.g., predicting male pronouns 90% of the time). As a result, the generated model outputs exhibit higher levels of bias than the original baseline training corpora.

## 2.3 Empirical Case Studies of LLM Bias

### 2.3.1 Stereotypical Bias vs. Language Modeling Ability (Nadir et al., 2021)
Nadir et al. (2021) conducted a comprehensive empirical study evaluating popular transformer-based language models—including BERT, GPT-2, RoBERTa, and XLNet. 

* **Methodology**: The authors contrasted language modeling capabilities (measured via perplexity and standard benchmarks) against stereotypical bias metrics across gender, race, religion, and profession.
* **Findings**: The study demonstrated that state-of-the-art language models consistently exhibit strong stereotypical biases despite achieving high language modeling performance. High task accuracy does not inherently mitigate social bias.

### 2.3.2 Patient Demographic Bias in Medical Contexts (Shai et al., 2023)
Shai et al. (2023) investigated the reliability and fairness of specialized LLMs deployed in clinical and healthcare settings.

* **Methodology**: The researchers presented medical clinical scenarios to LLMs, systematically altering only the patient's demographic attributes (e.g., changing patient sex between *male* and *female*, or altering racial identifiers) while keeping all clinical symptoms, lab results, and medical histories completely identical.
* **Findings**: The study uncovered frequent, unjustified answer changes in clinical recommendations and diagnostic outputs triggered solely by shifts in patient demographics. Because demographic attributes should not alter objective clinical logic when symptoms are identical, these demographic discrepancies raise severe fairness and safety concerns for medical AI deployments.

### 2.3.3 Political Bias and Polarization Risks in Downstream Applications (Bang et al., 2024)
Bang et al. (2024) systematically analyzed political slant and ideological bias within modern instruction-tuned LLMs.

* **Findings**: LLMs demonstrate noticeable political biases across socio-economic and policy topics. When deployed at scale in downstream applications (such as automated news summarization, opinion generation, or conversational search), politically biased models risk reinforcing user confirmation bias, amplifying social polarization, and swaying public discourse.
* **Author Recommendations**: The authors advocate for the development of fine-grained, transparent, and explainable measures of political bias to provide clear visibility to end users.

## 2.4 Mitigation Pitfalls and AI Alignment

### 2.4.1 Naive Hardcoded Blocklists and Substitution Failures (Urge et al., 2024)
To rapidly address public fairness scandals, AI organizations frequently deploy hardcoded blocklists, rule-based keyword filters, or heuristic template substitutions aimed at suppressing hateful or biased output.

Urge et al. (2024) examined the failure modes of such naive debiasing rules in fine-tuned models:
* **Template Substitution Errors**: Systems fine-tuned using automated heuristic templates (designed to swap gendered or protected terms) often trigger inappropriately.
* **Bizarre Output Realizations**: In one documented case, heuristic debiasing rules improperly applied gender substitutions to academic diversity texts, generating distorted sentences that advocated for *"increasing the representation of men in academia to diversify the field and bring role models to male students."*
* **Takeaway**: Blind, template-driven debiasing can produce embarrassing, counterproductive, or harmful model behaviors, underscoring the need for more principled alignment methodologies.

### 2.4.2 AI Alignment Principles: Helpful, Honest, and Harmless LLMs (e.g., RLHF)
Rather than relying on superficial post-hoc keyword filters, modern AI research focuses on **AI Alignment**—the process of training artificial intelligence systems to act in accordance with human goals, ethical principles, and safety guidelines.

In the context of LLMs, alignment aims to ensure models adhere to three core pillars:
1. **Helpfulness**: Successfully completing user instructions and providing useful information.
2. **Honesty / Truthfulness**: Generating factual, accurate statements and avoiding hallucinations.
3. **Harmlessness**: Refusing to generate hate speech, dangerous instructions, toxic content, or discriminatory outputs.

#### Reinforcement Learning from Human Feedback (RLHF):
A primary methodology for achieving alignment is **Reinforcement Learning from Human Feedback (RLHF)**:
1. **Preference Data Collection**: Human annotators rank multiple model-generated candidate responses to a given prompt based on alignment criteria.
2. **Reward Model Training**: A reward model is trained to predict human preference scores.
3. **Policy Optimization**: The base LLM (policy) is optimized using reinforcement learning algorithms (such as Proximal Policy Optimization, PPO) to maximize predicted human reward.

Enterprise organizations also leverage alignment techniques to enforce domain-specific business policies, compliance frameworks, and corporate safety standards.

### 2.4.3 Inherent Challenges in Alignment: Shifting Human Values, Context, and Subjectivity
Despite technological advancements in RLHF, aligning LLMs presents fundamental conceptual and operational challenges:

#### 1. Temporal Instability of Human Values:
Human societal norms, legal standards, and ethical consensus evolve continuously over time. Alignment policies calibrated to current standards may become obsolete or objectionable as cultural values shift.

#### 2. Subjectivity and Diversity of Values:
There is no universal human consensus on ethical values. Determining *whose* values a global LLM should adhere to remains a deeply subjective, socio-technical dilemma.

#### 3. Contextual Sensitivity and Refusal Dynamics:
The appropriateness of a model's response depends heavily on intent and contextual framing. Consider a prompt requesting instructions on how to synthesize a hazardous chemical compound:
* **Malicious Intent Context**: Providing step-by-step synthesis instructions violates safety protocols.
* **Educational / Academic Context**: Providing high-level theoretical chemistry principles is appropriate.

Determining whether an LLM should fulfill an instruction or issue a polite, safe refusal requires nuanced contextual reasoning that rigid alignment pipelines struggle to balance consistently.

# 3. Resource Efficiency and Knowledge Distillation

## 3.1 Computational and Environmental Challenges

### 3.1.1 Resource Demands for Training vs. Inference in Modern LLMs
In recent years, Natural Language Processing (NLP) has experienced a fundamental shift toward increasingly massive Transformer-based architectures. While scaling model parameters yields substantial performance gains across language understanding and generation benchmarks, it introduces severe resource constraints regarding computational infrastructure, financial budgets, time overheads, and energy consumption.

#### 1. Historical Context and Shift in NLP Research:
* **The PC Era (A Decade Ago)**: Roughly ten years ago, state-of-the-art NLP models (such as early recurrent or feedforward architectures) could be comfortably trained and evaluated on standard consumer-grade personal computers.
* **Modern LLM Infrastructure**: Today, training competitive Large Language Models requires specialized high-performance clusters (e.g., thousands of interconnected GPUs or TPUs) operating continuously for months. 
* **Accessibility Gap**: This exponential growth in compute requirements makes independent model pre-training virtually impossible for individual researchers, academic institutions, and small companies. Consequently, the field relies heavily on publicly released open-weights models or proprietary commercial APIs provided by a small number of resource-rich organizations.

#### 2. Training vs. Inference Demands:
* **Pre-training Overhead**: Pre-training an LLM requires massive parallel compute over trillions of tokens, taking months of continuous runtime and millions of dollars in electricity or cloud compute credits.
* **Inference Bottlenecks**: Although inference is computationally cheaper than pre-training on a per-token basis, deploying LLMs at real-world scale introduces major operational challenges. Models with tens or hundreds of billions of parameters exceed the memory capacity of standard single-server setups, requiring distributed multi-GPU serving infrastructure that incurs ongoing operational costs and latency delays.

### 3.1.2 Quantifying Costs and Carbon Footprint: Strubell et al. (2019) Benchmark
The environmental and financial impacts of training modern deep learning models for NLP were first systematically quantified in a landmark paper by **Strubell et al. (2019)**, titled *"Energy and Policy Considerations for Deep Learning in NLP"*. 

#### Key Findings of Strubell et al. (2019):
* **Financial Costs**: Model development demands substantial hardware investments, high electricity consumption, or heavy reliance on expensive commercial cloud compute services.
* **Environmental Impact**: Supplying power to high-density tensor processing hardware generates substantial carbon dioxide emissions ($CO_2$), contributing directly to environmental degradation.

To illustrate the scale of compute costs, Strubell et al. (2019) benchmarked the cloud compute costs for training several prominent transformer and pre-transformer architectures available at the time:

| Model Architecture | Parameter Count Range | Estimated Cloud Compute Training Cost (USD) |
| :--- | :--- | :--- |
| **ELMo** | $\sim 94	\text{M}$ parameters | \$433 - \$1,472 |
| **BERT** | $\sim 110	\text{M} - 340	\text{M}$ parameters | \$3,751 - \$12,571 |
| **GPT-2** | $\sim 1.5	\text{B}$ parameters | \$12,902 - \$43,820 |

*Historical Perspective*: The models benchmarked in 2019 (such as ELMo, BERT, and GPT-2) contained millions to a few billion parameters and are now considered modest in size. Modern frontier LLMs exceed these parameter counts by orders of magnitude (often reaching hundreds of billions or trillions of parameters), meaning that current training costs and environmental carbon footprints have escalated exponentially compared to the 2019 baseline.

### 3.1.3 Actionable Recommendations for Efficient NLP Research
To mitigate the growing equity gap and environmental impact of deep learning, Strubell et al. (2019) proposed key actionable recommendations for the NLP research community:

1. **Standardized Efficiency Reporting**: Researchers should explicitly report the total training time, hardware configurations, time-to-retrain, and model sensitivity to hyperparameter tuning alongside standard accuracy metrics.
2. **Prioritizing Algorithmic and Hardware Efficiency**: The community must prioritize developing computationally efficient model architectures, lightweight training methods, and energy-aware hardware accelerators, ensuring that NLP progress does not rely solely on brute-force parameter scaling.

## 3.2 Efficiency Strategies Beyond Distillation

To maintain model performance while reducing compute footprints during deployment, research has introduced several architectural and fine-tuning strategies.

### 3.2.1 Multitask Training for Inference Efficiency
Instead of training and maintaining separate, task-specific models for every downstream NLP application (e.g., individual models for translation, sentiment analysis, named entity recognition, and summarization), **multitask training** trains a single unified model to execute multiple tasks simultaneously.
* **Mechanism**: The model learns shared parameter representations across diverse objectives, conditioned on task-specific prompts or prefixes.
* **Inference Advantage**: Serving a single consolidated model significantly cuts overall parameter overhead, memory usage, and infrastructure cost compared to hosting multiple distinct pipelines.

### 3.2.2 Parameter-Efficient Fine-Tuning (PEFT)
When adapting pre-trained LLMs to specialized downstream domains, full fine-tuning requires updating and saving all model parameters, which is computationally prohibitive for large models. **Parameter-Efficient Fine-Tuning (PEFT)** addresses this challenge by freezing the vast majority of pre-trained parameters and updating only a tiny fraction of existing or newly added parameters.

* **Adapter-Based Methods**: Insert small, trainable bottleneck layers between existing transformer blocks.
* **Low-Rank Adaptation (LoRA)**: Decomposes weight updates into low-rank matrices.
* **Resource Advantage**: Reduces memory storage overhead by orders of magnitude, allowing developers to fine-tune and serve multiple domain-adapted tasks on a single GPU.

## 3.3 Knowledge Distillation Fundamentals

### 3.3.1 The Teacher-Student Learning Paradigm
**Knowledge Distillation** (KD) is a model compression paradigm designed to transfer the knowledge embedded within a large, computationally heavy model (the **Teacher Model**) into a significantly smaller, faster, and more lightweight model (the **Student Model**).

#### Core Concepts:
* **Teacher Model**: A high-capacity, highly accurate network (or ensemble of networks) with hundreds of millions or billions of parameters.
* **Student Model**: A compact network with a smaller hidden dimension, fewer layers, or reduced attention heads.
* **Goal**: Train the student model to mimic the outputs, predictions, or internal representations of the teacher model so that the student achieves performance close to the teacher while operating at a fraction of the computational cost and latency.

### 3.3.2 Compressing Large Proprietary Models (e.g., Distilling GPT-4)
In modern LLM workflows, knowledge distillation serves as a crucial bridge between proprietary closed-source API models and lightweight open-source models:
* **Proprietary Teacher Models**: Commercial state-of-the-art models (such as GPT-4) offer exceptional performance but are accessible only via external API calls, introducing high operational expenses, network latency, and privacy risks.
* **Distillation into Open-Source Students**: Organizations query the proprietary teacher model with diverse domain prompts, collect its generated outputs or reasoning traces, and use these responses to train a smaller, locally hostable open-weights student model (e.g., a 7B parameter LLaMA variant).
* **Practical Benefit**: Enables organizations with limited hardware budgets to deploy high-performing domain-specific LLMs locally on standard edge devices or single-GPU servers.

## 3.4 Knowledge Distillation Techniques

Knowledge distillation employs several distinct objective functions and alignment paradigms to transfer knowledge from the teacher to the student.

### 3.4.1 Supervised Fine-Tuning (SFT) on Teacher-Generated Targets
The simplest form of distillation uses the teacher model as an automated data annotator or synthetic text generator.
* **Workflow**:
  1. Unlabeled or synthetic prompts $x$ are fed into the teacher model.
  2. The teacher model generates target outputs, step-by-step rationales, or completions $\hat{y}_{	\text{teacher}}$.
  3. The student model is trained on the dataset $\{(x, \hat{y}_{	\text{teacher}})\}$ using standard cross-entropy loss:

     $$\mathcal{L}\_{	\text{SFT}} = - \sum\limits_{t} \log~P\_{	\text{student}}(y_t \mid y_{<t}, x)$$


### 3.4.2 Divergence Losses and Hidden-State Similarity Losses

When full output probability distributions or internal activations of the teacher model are accessible, distillation directly matches the teacher's soft probability outputs or intermediate representations. These two loss functions—Output Probability Divergence Loss (KL-Divergence) and Hidden-State Similarity Loss—are modular distillation techniques that can be used independently or combined into a single joint loss function depending on model architecture and training objectives.

#### 1. Output Probability Divergence Loss (Kullback-Leibler Divergence)
Unlike Supervised Fine-Tuning (SFT) which trains a model on "hard" target labels (where only the single correct word has a probability of $1.0$ and all other words in vocabulary $V$ are $0.0$), **KL-Divergence Loss** matches the student's output probability distribution to the full "soft" probability distribution predicted by the teacher over the entire vocabulary space $V$.

The **Kullback-Leibler (KL) Divergence** loss between the teacher's distribution $P\_{	\text{teacher}}$ and the student's distribution $P\_{	\text{student}}$ for a given prompt $x$ is defined as:

$$D\_{	\text{KL}}(P_{	\text{teacher}} \parallel P\_{	\text{student}}) = \sum\limits_{k=1}^{\mid V \mid} P\_{	\text{teacher}}(y_k \mid x) \log \left( \dfrac{P\_{	\text{teacher}}(y_k \mid x)}{P\_{	\text{student}}(y_k \mid x)} \right)$$


##### The "Dark Knowledge" Intuition:
Consider a prompt such as:
> *"The capital of France is ..."*

* **Standard SFT**: Assigns a hard probability of $1.0$ to the target token *"Paris"* and $0.0$ to every other word in the vocabulary $V$. It tells the model what answer to pick, but fails to distinguish between plausible and nonsensical alternatives.
* **KL-Divergence Distillation**: The teacher model outputs a soft probability distribution across all tokens in vocabulary $V$:
  * $P(\text{"Paris"}) = 0.85$ (Top target choice)
  * $P(\text{"Lyon"}) = 0.08$ (Second choice — French city context)
  * $P(\text{"London"}) = 0.04$ (Third choice — European capital)
  * $P(\text{"banana"}) = 0.00001$ (Irrelevant word)

This complete probability distribution conveys what Geoff Hinton termed **"Dark Knowledge"**—rich contextual relationships revealing how words relate to one another in the teacher's decision space.

##### Role of Temperature Scaling ($T > 1$):
In standard language modeling, the Softmax function creates sharp probability peaks, making non-target probabilities (like $0.08$ vs. $0.00001$) almost indistinguishable from zero. To bring out the dark knowledge, a **Temperature parameter** $T > 1$ is applied to soften or flatten the logit scores before Softmax. Elevating temperature reveals the relative ordering among non-target tokens, enabling KL-Divergence to penalize the student whenever its full vocabulary prediction distribution deviates from the teacher's soft distribution.

$$P(y_k \mid x) = \dfrac{\exp\left(\dfrac{z_k}{T} \right)}{\sum\limits_{j=1}^{\mid V \mid} \exp\left(\dfrac{z_j}{T}\right)}$$

#### 2. Hidden-State Similarity Loss
While output probability divergence trains the student solely at the final output layer, **Hidden-State Similarity Loss** aligns intermediate representations inside the network.

$$\mathcal{L}_{	\text{hidden}} = \left\Vert \overrightarrow{h}_{	\text{teacher}}^{(m)} - W_{	\text{proj}} \overrightarrow{h}_{	\text{student}}^{(l)} \right\Vert_2^2$$

where $W\_{	\text{proj}}$ is a trainable linear projection matrix used to map the student's smaller hidden dimension to match the teacher's larger dimension.


##### Intuitive Layer Mapping and Architectural Design:
Deep neural networks process information through sequential intermediate layers:
* A teacher model contains $M$ total layers (e.g., $M = 32$).
* A smaller student model contains $L$ total layers (e.g., $L = 16$).

Because the student contains fewer total layers ($L < M$), it cannot match every teacher layer one-to-one. Instead, the specific mapping between student layer $l$ (where $l \in \{1, \dots, L\}$) and corresponding teacher layer $m$ (where $m \in \{1, \dots, M\}$) is defined as a hyperparameter design choice during the initial architectural design of the student model. 

By forcing the student's hidden feature vector at layer $l$ to match the teacher's hidden feature vector at paired layer $m$, feature-matching loss guides the student to construct internal representations that mimic the step-by-step feature extraction of the teacher.

#### 3. Modular Integration (Independent vs. Combined Usage)
Divergence Losses and Hidden-State Similarity Losses function as flexible, modular components:
* **Standalone Output Divergence**: Used when only final prediction logits are needed or accessible.
* **Standalone Hidden-State Matching**: Used when aligning intermediate representation spaces without output logit matching.
* **Joint Hybrid Loss**: Combining both losses allows the student model to simultaneously learn *how the teacher processes features internally* at layer $l \leftrightarrow m$ and *how the teacher predicts soft probability distributions* over vocabulary $V$.

### 3.4.3 Reinforcement Learning with Teacher Reward Models
When direct distribution matching is unfeasible (e.g., open-ended generation tasks), knowledge transfer can be framed as a Reinforcement Learning (RL) objective:
1. **Teacher Reward Model**: The teacher model is used to evaluate student-generated text outputs and assign scalar quality scores, effectively serving as a automated reward function.
2. **Policy Optimization**: The student model acts as a policy $\pi_{	\theta}$ optimized via RL algorithms (e.g., Proximal Policy Optimization - PPO) to maximize the scalar reward signal provided by the teacher's reward model.

### 3.4.4 Rank Similarity Distillation
In complex generation tasks where exact probability matching is too restrictive, **Rank Similarity Distillation** aligns the relative preference orderings of candidate generations between teacher and student.
* **Mechanism**: For a given prompt $x$, multiple candidate completions $\{y_1, y_2, \dots, y_K\}$ are sampled and ranked by the teacher model based on log-likelihoods or preference scores.
* **Objective**: The student model is trained using pairwise or listwise ranking losses to preserve the exact same ranking order among candidate outputs as established by the teacher, ensuring that preferred response trajectories are prioritized.

# 4. Privacy Considerations in LLMs

## 4.1 Privacy Risks in LLM Applications

### 4.1.1 User Disclosures in Conversational Interfaces and Social Boundaries
Privacy has become a paramount non-functional requirement in Natural Language Processing (NLP), especially with the widespread public adoption of conversational Large Language Models (LLMs). As users interact with chatbots, they frequently disclose sensitive, personal, or private information under the assumption of a private interaction environment.

The nature of user disclosures introduces unique privacy concerns across different social boundaries:
* **Spoiling Personal Intention / Surprises**: A user querying a chatbot with *"Please show me a couple of well-liked Pandora bracelets"* does so to buy a birthday gift for their partner. If the chatbot leaks or forwards this conversational history to third parties or integrated user accounts, it spoils the intended surprise.
* **Confiding Secrets to Non-Human Agents**: Users often confide private personal thoughts to AI agents because they perceive the machine as non-human and non-judgmental. For example, a teenager stating *"I really like Jacob"* shares this secret under the expectation that no human will ever access or read the transcript.

### 4.1.2 Domain-Specific Privacy Requirements (Healthcare Symptoms, Educational Records)
When LLMs are integrated into domain-specific professional workflows, regulatory and ethical privacy obligations become even more stringent:
* **Medical Domain**: In clinical QA or patient-facing diagnostic assistants, users share confidential health information (e.g., *"I have the following symptoms..."* followed by a clinical history). Unauthorized disclosure or logging of these symptoms violates medical confidentiality laws and patient trust.
* **Educational Domain**: In academic environments, LLM assistants process student records, examination scores, and academic performance metrics. Access must be strictly restricted to authorized personnel to prevent unauthorized exposure of educational records.

### 4.1.3 Regulatory Frameworks (GDPR) and Personally Identifiable Information (PII) in Pre-training Data
Beyond user prompt disclosures, privacy risks originate at the pre-training stage of LLM development:
* **Regulatory Compliance**: Legal frameworks such as the European Union's General Data Protection Regulation (GDPR) mandate strict protections for individual data rights, including the "right to be forgotten."
* **Personally Identifiable Information (PII) in Web Datasets**: Pre-training corpora are constructed by crawling web-scale data (billions of tokens). These datasets frequently contain unvetted PII, including real personal names, physical home addresses, phone numbers, and private email addresses.
* **Auditing Bottlenecks**: Due to the massive scale of pre-training corpora, manually auditing, identifying, or scrubbing all instance occurrences of PII is practically impossible prior to model training.

## 4.2 Privacy Attack Vectors

### 4.2.1 Membership Inference Attacks (Shadow Models, Candidate Verification)
A **Membership Inference Attack** aims to determine whether a specific, candidate data point $x_{\text{cand}}$ was present in the target LLM's pre-training or fine-tuning dataset.

* **Adversarial Scenario & Prior Knowledge**: Unlike raw extraction, membership inference assumes the attacker already possesses candidate text instances $x_{\text{cand}}$ and seeks to verify whether the target system trained on them.
* **Privacy Consequences**: Determining membership can expose sensitive status. For example, if a patient's clinical record is confirmed to be part of a training set for a specialized oncology model, it strongly implies that the record owner has been diagnosed with cancer.
* **Attack Methodology**: Adversaries often train **Shadow Models**—surrogate networks trained on datasets with known membership distributions—to learn the target model's loss or confidence behavior on member versus non-member samples.

### 4.2.2 Training Data Extraction Attacks (Prefix Querying, Carlini et al. 2021 Address Extraction)
A **Training Data Extraction Attack** aims to reconstruct and output verbatim training sequences directly from the model parameters through targeted prompting, without requiring prior knowledge of specific candidate records.

* **Mechanism (Prefix Querying)**: Attackers query the LLM using carefully engineered start sequences (prefixes). Because autoregressive language models maximize the conditional token probability $P(y_t \mid y_{1:t-1})$, unique or under-deduplicated training sequences produce abnormally high predictive probability paths, causing the model to emit verbatim training text.
* **Empirical Evidence (Carlini et al., 2021)**: Carlini et al. (2021) demonstrated that by querying GPT-2 with automated prefix searching, they successfully extracted sensitive, real-world Personally Identifiable Information—including actual physical home addresses—that appeared in only a single document within the pre-training corpus.
* **Alignment Sensitivity**: The vulnerability to extraction attacks varies across training objectives; models aligned via Reinforcement Learning from Human Feedback (RLHF) exhibit different extraction behaviors compared to pure next-token prediction base models.

## 4.3 Safeguards and Privacy-Preserving Strategies

### 4.3.1 Data Anonymization and Entity Tagging via BIO Schemes
The most effective defense against information leakage is pre-training data scrubbing: **data that never enters the model cannot come out**.

* **Entity Identification**: Datasets are processed through Named Entity Recognition (NER) taggers to detect sensitive entities (e.g., personal names, hospital names, location markers).
* **BIO Tagging Scheme**: Token sequences are annotated using the standard BIO (Beginning, Inside, Outside) representation format:
  * `B-PER` / `I-PER`: Beginning / Inside of a Person Name entity.
  * `B-LOC` / `I-LOC`: Beginning / Inside of a Location / Hospital entity.
  * `O`: Tokens outside named entities.
* **Redaction**: Detected entity spans are replaced with generic placeholder tokens (e.g., `[NAME_REDACTED]`, `[HOSPITAL_LOCATION]`).

### 4.3.2 Maintaining Temporal and Structural Consistency During Anonymization
Naive or unconstrained entity substitution (e.g., randomly replacing dates or numbers with arbitrary values) destroys data utility and introduces severe structural errors:
* **Temporal Sequence Preservation**: In medical longitudinal records, relative time intervals between medical events must remain logically coherent. 
* **Consistency Constraints**: For instance, an anonymization pipeline must preserve the temporal constraint that a patient's first medical treatment date $t_{\text{treatment}}$ cannot precede their birth date $t_{\text{birth}}$:
  $$t_{\text{treatment}} > t_{\text{birth}}$$
* **Contextual Coherence**: Anonymization must maintain entity co-reference consistency across multi-page documents so that pronoun resolutions and relational triples remain structurally valid.

### 4.3.3 Utility vs. Privacy Trade-offs and Local Hosting / Transport Encryption
Complete data sanitization creates a fundamental trade-off between user privacy and system utility:

* **The Privacy-Utility Dilemma**:
  * Removing all personal context maximizes privacy but degrades personalized utility (e.g., a movie recommendation system requires user history; a clinical diagnostic assistant requires precise patient history).
  * System designers must strike a domain-specific balance between necessary contextual personalization and privacy guarantees.
* **Infrastructure Safeguards**:
  * **Local Hosting**: Sensitive applications (e.g., hospital networks, legal firms) should host LLMs locally on private, air-gapped infrastructure.
  * **Transport Encryption**: When using remote cloud API endpoints, robust Transport Layer Security (TLS/HTTPS encryption) is strictly mandatory to safeguard data in transit against eavesdropping and man-in-the-middle interception.


# 5. Interpretability and Model Understanding

## 5.1 The Opacity Problem in Deep Learning

### 5.1.1 Black-Box Nature of Learned Features
Unlike traditional feature-engineered Machine Learning (ML) pipelines where human domain experts explicitly hand-craft input features (e.g., part-of-speech tags, syntactic parse trees, or sentiment lexicons), deep learning models automatically learn representations directly from raw text data.

* **Primary Benefit of Deep Learning**: Eliminates the laborious requirement of manual feature engineering. Raw textual tokens are fed into the network, and lower-to-higher layers independently learn to extract task-relevant representations.
* **The Resulting Opacity Problem**: Because internal parameters and high-dimensional hidden embeddings are learned automatically across millions or billions of weights, neural networks operate as "black boxes." It is inherently difficult to determine precisely which parts of a training dataset or input context contributed to a specific model decision or generated output token.

### 5.1.2 The Need for Interpretability in Critical Settings
The opaque nature of Large Language Models creates significant operational challenges:
1. **Safety and Reliability in High-Stakes Deployments**: In mission-critical domains (such as clinical medical diagnostics, legal reasoning, or automated loan approvals), stakeholders cannot blindly trust a black-box model without knowing the underlying rationale behind its outputs.
2. **Principled Model Debugging**: When an LLM fails, hallucinates, or produces biased outputs, the lack of interpretability prevents engineers from debugging or patching the model in a systematic, principled manner.

These limitations have catalyzed the field of **Model Interpretability**, which aims to develop auditing frameworks to inspect, analyze, and explain the internal mechanics and decision boundaries of neural NLP systems.

## 5.2 Interpretability and Auditing Frameworks

### 5.2.1 Probing Classifiers and Layer-wise Feature Inspection
**Probing Classifiers** (or diagnostic classifiers) are auxiliary, lightweight classification models designed to inspect what linguistic or semantic information is encoded within specific internal layers or hidden representations of a pre-trained network.

#### The Probing Protocol:
1. **Primary Model Pre-training**: A base neural model (e.g., BERT or an autoregressive Transformer) is fully trained on its primary objective (such as Masked Language Modeling or Next-Token Prediction).
2. **Freezing Model Parameters**: All weights and biases of the primary model are completely frozen.
3. **Internal Representation Extraction**: Text passages annotated with specific linguistic properties of interest (e.g., part-of-speech tags, dependency syntax, or coreference resolution) are passed through the frozen model to extract intermediate hidden vectors $\overrightarrow{h}^{(l)}$ at layer $l$.
4. **Probing Classifier Training**: A simple, shallow classifier (e.g., a linear model or single-layer MLP) is trained to predict the target linguistic property solely from the frozen hidden vectors $\overrightarrow{h}^{(l)}$.

#### Key Empirical Finding (BERT as an NLP Pipeline):
Applying probing classifiers across Transformer layers revealed that model representations follow a structured hierarchy:
* **Lower Layers**: Capture low-level surface features and local syntax (e.g., word morphology and part-of-speech tags).
* **Middle Layers**: Capture complex syntactic structures (e.g., dependency parsing and phrase trees).
* **Higher Layers**: Capture high-level semantic relations and task-specific reasoning.

In effect, pre-trained language models independently re-discover the classical, pipeline-style NLP architecture across their layered representations.

### 5.2.2 Test Suites and Behavioral Challenge Sets
Standard NLP benchmarks are typically constructed by sampling naturally occurring text corpora. Consequently, benchmark test sets reflect the natural frequency distributions of human language.

#### The Problem with Corpus-Based Benchmarks:
* **Over-Representation of Common Patterns**: High-frequency linguistic patterns dominate accuracy scores.
* **Under-Representation of Rare Phenomena**: Edge cases, complex syntactic structures, and rare linguistic phenomena (e.g., long-distance agreement, complex negation scopes) occur infrequently, allowing models to achieve high overall benchmark scores while failing completely on rare edge cases.

#### The Role of Behavioral Challenge Sets:
**Challenge Sets** (or test suites) are synthetically engineered evaluation sets designed with four core structural properties:
1. **Systematicity**: Evaluating specific target linguistic rules or edge cases systematically.
2. **Controlled Data Environment**: Isolating variables so that failure can be unambiguously attributed to a specific linguistic weakness.
3. **Inclusion of Negative Examples**: Testing whether models correctly reject ungrammatical or logically invalid structures.
4. **Exhaustivity**: Covering full paradigms of targeted phenomena.

#### Empirical Examples:
* **Contrastive Translation Evaluation (Sennrich et al., 2016)**: Constructed a large-scale English-to-German contrastive translation test suite to evaluate machine translation systems on specific linguistic phenomena (e.g., agreement, verb subcategorization) by requiring models to score correct versus intentionally corrupted candidate translations.
* **Negation Benchmarks**: Evaluating whether language models correctly process logical negation operators (e.g., testing whether *"The patient does not have diabetes"* alters downstream diagnostic predictions compared to *"The patient has diabetes"*).

### 5.2.3 Psycholinguistic Evaluation of LLM Reasoning
Rather than auditing internal vector weights directly, **Psycholinguistic Evaluation** treats language models similarly to human subjects in psychology and cognitive science experiments, observing their behavioral outputs under controlled task conditions.

#### Cognitive Biases vs. Formal Logic (Isa et al., 2024):
In cognitive science, human reasoning frequently deviates from formal logic due to ingrained cognitive biases and heuristics. Isa et al. (2024) investigated whether LLMs replicate human cognitive biases present in their human-written training text or whether they adhere to strict logical deduction.

#### Empirical Findings:
* **Superiority over Human Baselines**: LLMs draw logically correct inferences significantly more frequently than human experimental participants.
* **Scale Effects**: Larger parameter models generally achieve higher logical accuracy than smaller models.
* **Performance Ceilings & Non-Linearity**: The top-performing LLMs reach an accuracy ceiling of approximately $75\%$, demonstrating that increasing model scale alone does not guarantee perfect logical reasoning or complete elimination of cognitive biases.

## 5.3 Explanations and Saliency

### 5.3.1 Post-Hoc and Co-Generated Explanations
To render model outputs verifiable for human decision-makers, researchers employ methods that produce natural language explanations alongside predictions.

1. **Co-Generated Explanations**: The model is trained or prompted to generate an explicit natural language rationale simultaneously with its final prediction (e.g., generating intermediate Chain of Thought reasoning prior to outputting an answer).
2. **Post-Hoc Explanations**: A secondary, external model inspects the primary model's prediction and generates a separate natural language explanation justifying the output.

#### Annotator Requirements:
Both co-generated and post-hoc explanation methods require high-quality human annotations during development. Human domain experts must construct gold-standard training datasets containing both correct target labels and human-written explanatory rationales.

### 5.3.2 Input Perturbation and Feature Importance
**Input Perturbation** methods evaluate feature importance by systematically modifying, masking, or erasing specific tokens in the input prompt $x$ and observing the resulting change in output probability distribution $\Delta P(y \mid x)$.

* **Mechanism**: If deleting a specific keyword causes a dramatic drop in model confidence for a target class, that keyword is assigned a high feature attribution score.
* **Limitation**: While perturbation analysis identifies which input tokens heavily influence the output prediction, it operates on input-output behavior externally and does not reveal the internal mechanical pathways or intermediate hidden-state computations within the network.

## 5.4 Attention Visualization and the Interpretability Debate

### 5.4.1 Visualizing Attention Weights in Neural Models
With the introduction of the Attention Mechanism in Sequence-to-Sequence models (Bahdanau et al., 2015) and Transformer architectures, attention weights were widely adopted as a natural visual tool for model interpretability.

In Sequence-to-Sequence Machine Translation (e.g., translating an English source sentence into a French target sentence), cross-attention matrices can be visualized as 2D heatmaps:
* **Matrix Structure**: Source tokens form the horizontal axis, target tokens form the vertical axis, and cell intensity represents the Softmax attention weight $\alpha_{ij}$.
* **Visual Intuition**: Brightly lit cells indicate that the decoder focused heavily on specific source tokens when generating a particular target word (e.g., attending to *"English word"* while outputting *"French translation"*).

### 5.4.2 The "Attention is Not Explanation" Controversy and Limitations
While attention heatmaps provide intuitive visual plots, significant debate exists regarding whether attention weights constitute true, faithful explanations of model decisions.

#### 1. The Controversy: "Attention is Not Explanation" (Jain & Wallace, 2019)
Jain & Wallace (2019) conducted empirical auditing across diverse NLP tasks to test whether attention weights provide faithful explanations:
* **Lack of Correlation with Gradient Importance**: Learned attention weights showed little to no correlation with gradient-based feature importance metrics.
* **Non-Uniqueness (Adversarial Distributions)**: The authors demonstrated that one can construct radically different, synthetic attention distributions that nonetheless produce identical final model predictions.
* **Conclusion**: Standard attention weights do not communicate faithful feature importance and should not be treated as authoritative explanations.

#### 2. The Counter-Perspective: "Attention is Not Not Explanation" (Wiegreffe & Pinter, 2019)
Wiegreffe & Pinter (2019) countered that Jain & Wallace's conclusions were overly broad:
* **Validity under Constraints**: Under realistic architectural settings and proper testing conditions, attention weights do provide meaningful, partial insights into model focus.
* **Contextual Utility**: While attention weights should not be taken as exact causal proofs of feature importance, they remain useful diagnostic signals when evaluated alongside other probing tools.

#### 3. Current Consensus on Interpretability:
* Attention visualizations offer useful visual cues, but they do not provide a complete or fully faithful picture of internal model reasoning.
* Currently, **no single interpretability method** can completely unmask the internal decision-making process of deep neural networks.
* Large Language Models remain, to a significant extent, highly capable yet opaque "black boxes."
