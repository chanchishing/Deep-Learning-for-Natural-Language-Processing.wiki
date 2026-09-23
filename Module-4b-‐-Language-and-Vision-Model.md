# 1. The Limits of Language-only Models

## 1.1 Motivation and the Necessity of Grounding

### 1.1.1 Non-Verbal Signals and Contextual Real-World Mapping
Natural language processing (NLP) models have achieved remarkable performance across diverse textual tasks, demonstrating high fluency and utility. However, language represents only a subset of human communication. Human interaction relies heavily on non-verbal cues and environmental contexts that are entirely absent in purely textual representations.

For instance, non-verbal signals—such as a speaker physically walking away from an interaction—communicate explicit intents (e.g., terminating a conversation) without uttering a single word. Furthermore, human language relies on contextual grounding to map linguistic tokens to real-world entities. When a speaker in a garden states, "The tree is beautiful," the listener immediately anchors the noun phrase "the tree" to a specific physical object within the immediate visual surroundings, rather than an arbitrary tree located elsewhere (e.g., in New York City). 

Effective communication fundamentally requires mapping word forms to their real-world counterparts—a process known as **grounding**.

### 1.1.2 Limitations of Text-Only Input in Complex Multimodal Scenarios
Certain analytical tasks cannot be solved accurately or completely using text alone. Consider the task of analyzing classroom dialogue: evaluating student interactions, engagement levels, and comprehension requires monitoring visual cues such as facial expressions, gaze direction, and body language alongside spoken utterances. 

A text-only transcript strips away these critical non-verbal channels, rendering full contextual understanding impossible. Consequently, pure NLP models encounter hard limits when deployed in environments where meaning is distributed across multiple sensory channels.

## 1.2 Philosophical Foundations of Language Understanding

### 1.2.1 Form vs. Meaning: The Bender and Koller (2020) Perspective
Beyond practical applications, the fundamental capacity of language-only models to "understand" text is a central topic of philosophical and theoretical debate. Bender and Koller (2020) analyze this boundary by formally distinguishing between two key terms:
* **Form:** The observable realization of language, such as strings of written text or acoustic sound waves.
* **Meaning:** The relationship between a linguistic form and something external to language itself (i.e., entities, relations, and states in the real world).

Bender and Koller argue that a system trained exclusively on **form** (e.g., a standard autoregressive Large Language Model optimizing next-token prediction over raw text) has no a priori mechanism to learn **meaning**. Because the physical world and real-world referents are absent from the training input, text-only LLMs operate solely by modeling statistical dependencies among linguistic forms.

### 1.2.2 Task Performance vs. Human-Level Understanding
In contemporary NLP, saying a model "understands" typically denotes functional competence—specifically, that the model can successfully solve a benchmark task as if it possessed comprehension. 

However, Bender and Koller criticize applying anthropomorphic terminology (such as "understanding" or "intelligence") to purely form-based models. They contend that equating statistical sequence prediction with true linguistic understanding creates unjustified hype and misrepresents model capabilities. While state-of-the-art language models exhibit powerful text generation capabilities, they lack human-level cognitive grounding unless connected to sensory perception of the physical world.

## 1.3 Multimodal Language Grounding Frameworks

### 1.3.1 Architectural Extension via Modality-Specific Encoders
To bridge the gap between form and meaning, natural language processing architectures can be extended to process non-textual sensory inputs. Grounding is operationalized by connecting linguistic features with representations of physical environment data.

Architecturally, this is achieved by pairing language models with modality-specific encoders. Beyond text, models can ingest and integrate:
* **Vision** (via Convolutional Neural Networks or Vision Transformers)
* **Audio** (via acoustic spectral encoders)
* **Olfactory and Sensorimotor Data** (via specialized signal processing networks)

Integrating non-textual modalities enables models to condition their language generation directly on real-world sensory context, transforming isolated text processing into multimodal understanding.

### 1.3.2 Visual Question Answering (VQA) as a Grounding Benchmark

#### 1.3.2.1 Dataset Definition and Core Mechanics (Antol et al., 2015)
Visual Question Answering (VQA), introduced by Antol et al. (2015), serves as a foundational benchmark at the intersection of computer vision and natural language processing. The VQA task requires a system to process a natural language question alongside an open-ended image and generate a correct natural language answer.

Formally, given an image input $I$ and a text question $Q$, the model must infer an answer $A$:

$$A^* = \underset{A}{\text{argmax}}~P(A \mid I, Q)$$

Because the question $Q$ is inherently under-specified without visual context, a text-only language model cannot reliably predict $A^*$. The image $I$ provides the ground-truth evidence necessary to resolve the query.

#### 1.3.2.2 Illustrative VQA Example Analysis
To illustrate why multimodal grounding is necessary, consider representative test instances from the Antol et al. (2015) VQA dataset:

1. **Facial Features and Object Attributes:**
   * *Image:* A woman with two banana peels placed under her eyes like a mustache.
   * *Question 1:* "What color are her eyes?" $\rightarrow$ Requires fine-grained visual attribute detection (e.g., brown).
   * *Question 2:* "What is the mustache made of?" $\rightarrow$ Requires semantic recognition of unusual object arrangements (bananas).
2. **Counting and Spatial Reasoning:**
   * *Image:* A sliced pizza placed on a table.
   * *Question 1:* "How many slices of pizza are there?" $\rightarrow$ Requires counting discrete visual instances.
   * *Question 2:* "Is this a vegetarian pizza?" $\rightarrow$ Requires visual identification and categorization of food toppings.
3. **Complex Scene Understanding and Commonsense Inferences:**
   * *Image:* A person sitting on a blanket in a park setup.
   * *Question 1:* "Is this person expecting company?" $\rightarrow$ Requires social scene interpretation based on visual layout (e.g., extra settings/plates).
   * *Question 2:* "What is just under the tree?" $\rightarrow$ Requires precise spatial localization and object identification.
4. **Environmental and Optical Assessment:**
   * *Image:* A person wearing glasses outdoors.
   * *Question 1:* "Does it appear to be rainy?" $\rightarrow$ Requires environmental lighting and weather cue classification.
   * *Question 2:* "Does this person have 20/20 vision?" $\rightarrow$ Requires visual commonsense reasoning linking eyeglasses to vision correction.

These examples demonstrate that resolving these queries with high confidence is impossible via text alone. Visual Question Answering conclusively proves the operational bounds of language-only models and underscores the necessity of multimodal integration.

# 2. Popular Pretrained Language and Vision Models

## 2.1 Overview of Vision-Language Integration

### 2.1.1 Scope and Taxonomy of Multimodal Input/Output Systems
As artificial intelligence advances beyond text-only models, multimodal systems that integrate visual and textual modalities have gained central importance. Vision-language models (VLMs) operate at the intersection of Natural Language Processing (NLP) and Computer Vision (CV). 

A standard vision-language architecture accepts inputs comprising both images and text. However, the output of many contemporary vision-language systems is restricted to text generation. While specialized generative frameworks exist that produce both images and text, the primary focus of vision-language modeling remains conditioning textual generation on visual observations.

Beyond two-modality vision-language integration, modern multimodal architectures extend input capabilities to higher-dimensional signals, including video, audio, and structured data tables.

### 2.1.2 Survey of Open-Source Vision-Language Models
The open-source AI community has developed several prominent vision-language models, each tailored to specific input modalities and architectural designs:
* **CLIP (Radford et al., 2021):** A foundational model accepting text and static images, designed primarily for joint representation learning and cross-modal retrieval.
* **LLaVA-OneVision (Li et al., 2024):** An open multimodal architecture supporting inputs across text, static images, and multi-frame video sequences.
* **Qwen-VL (Wang et al., 2024):** A versatile open-source vision-language model accepting text, images, and video inputs for dense visual understanding and conversation.
* **Molmo (Deitke et al., 2024):** A highly performant open-source vision-language model accepting text and static images, distinguished by its open dataset and training pipeline.

## 2.2 Deep Dive: Contrastive Language-Image Pre-training (CLIP)

### 2.2.1 Architecture: Transformer Text Encoder and CNN Vision Encoder
Contrastive Language-Image Pre-training (CLIP), introduced by Radford et al. (2021), is a dual-encoder architecture that projects text and visual inputs into a shared embedding space. 

The architecture comprises two separate components:
1. **Text Encoder:** A standard Transformer model that processes textual token sequences and generates a fixed-dimensional text embedding vector $\overrightarrow{T}$.
2. **Vision Encoder:** A Convolutional Neural Network (CNN, such as ResNet) or a Vision Transformer (ViT) that processes raw image pixels and produces a fixed-dimensional image embedding vector $\overrightarrow{I}$.

### 2.2.2 Pre-training Dataset: Scaling to 400M Web Image-Text Pairs
Prior to CLIP's introduction in 2021, existing vision-language datasets suffered from a severe trade-off: they were either high-quality but small in scale (e.g., human-annotated datasets with thousands of samples) or large in scale but contains narrow, low-quality labels (e.g., ImageNet with single-word class labels).

To overcome this bottleneck, Radford et al. collected a massive dataset of 400 million image-text pairs ($400\text{M}$) scraped directly from the internet. This uncurated, web-scale pre-training dataset enabled the model to learn broad visual concepts paired with natural language descriptions.

### 2.2.3 Contrastive Learning Objective and Embedding Alignment
CLIP is trained using a symmetric **contrastive learning objective**. Given a mini-batch of $N$ paired image-text training examples $\{(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)\}$, the model processes all $N$ images through the vision encoder to obtain image embeddings $\{\overrightarrow{I_1}, \overrightarrow{I_2}, \dots, \overrightarrow{I_N}\}$ and all $N$ texts through the text encoder to obtain text embeddings $\{\overrightarrow{T_1}, \overrightarrow{T_2}, \dots, \overrightarrow{T_N}\}$.

The goal is to maximize the cosine similarity of the $N$ correct matched pairs $(\overrightarrow{I_i}, \overrightarrow{T_i})$ while minimizing the cosine similarity of the $N^2 - N$ incorrect unmatched pairs $(\overrightarrow{I_i}, \overrightarrow{T_j})$ for $i \neq j$.

The cosine similarity between an image vector $\overrightarrow{I_i}$ and a text vector $\overrightarrow{T_j}$ is defined as:
$$\text{sim}(\overrightarrow{I_i}, \overrightarrow{T_j}) = \dfrac{\overrightarrow{I_i} \cdot \overrightarrow{T_j}}{\|\overrightarrow{I_i}\|_2 \|\overrightarrow{T_j}\|_2}$$

The loss function is formulated as a symmetric cross-entropy loss over the similarity matrix:

$$
\begin{alignat*}{4}
&& \mathcal{L}_{\text{img}\to\text{txt}} &= -\dfrac{1}{N} \sum\limits_{i=1}^{N} \log \dfrac{\exp\left(\dfrac{\text{sim}(\overrightarrow{I_i}, \overrightarrow{T_i})}{\tau}\right)}{\sum\limits_{j=1}^{N} \exp\left(\dfrac{\text{sim}(\overrightarrow{I_i}, \overrightarrow{T_j})}{\tau}\right)} && \text{Normalized loss for image-to-text prediction} \\
&& \mathcal{L}_{\text{txt}\to\text{img}} &= -\dfrac{1}{N} \sum\limits_{i=1}^{N} \log \dfrac{\exp\left(\dfrac{\text{sim}(\overrightarrow{I_i}, \overrightarrow{T_i})}{\tau}\right)}{\sum\limits_{j=1}^{N} \exp\left(\dfrac{\text{sim}(\overrightarrow{I_j}, \overrightarrow{T_i})}{\tau}\right)} && \text{Normalized loss for text-to-image prediction} \\
&& \mathcal{L}_{\text{CLIP}} &= \dfrac{\mathcal{L}_{\text{img}\to\text{txt}} + \mathcal{L}_{\text{txt}\to\text{img}}}{2} && \text{Symmetric mean contrastive loss}
\end{alignat*}
$$

where $\tau$ is a learnable temperature parameter scaling the logit magnitudes.

### 2.2.4 Application: Zero-Shot Image Classification
Because CLIP maps images and text into a shared representation space, it can perform **zero-shot image classification** without task-specific fine-tuning.

To classify an unseen image $I_{\text{query}}$ across $K$ target categories:
1. **Prompt Construction:** Convert each class label $k \in \{1, \dots, K\}$ into a textual prompt, such as $T_k = \text{"A photo of a } [\text{class}_k]\text{"}$.
2. **Text Embedding Extraction:** Pass all $K$ text prompts through the pre-trained text encoder to yield embeddings $\{\overrightarrow{T_1}, \overrightarrow{T_2}, \dots, \overrightarrow{T_K}\}$.
3. **Image Embedding Extraction:** Pass the query image $I_{\text{query}}$ through the pre-trained vision encoder to yield embedding $\overrightarrow{I_{\text{query}}}$.
4. **Similarity Comparison & Selection:** Compute the cosine similarity between $\overrightarrow{I_{\text{query}}}$ and each text embedding $\overrightarrow{T_k}$. The predicted category $k^*$ corresponds to the maximum similarity score:

$$k^* = \underset{k \in \{1, \dots, K\}}{\text{argmax}} \text{sim}(\overrightarrow{I_{\text{query}}}, \overrightarrow{T_k})$$

Despite being introduced in 2021, CLIP remains foundational in modern NLP and computer vision. Its visual encoder continues to serve as the default vision backbone in state-of-the-art 2024 multimodal models such as Molmo.

## 2.3 Deep Dive: Multimodal Open Language Model (Molmo)

### 2.3.1 Motivation: Openness and Synthetic Data Pitfalls
Molmo (short for **Multimodal Open Language Model**), introduced by Deitke et al. (2024), was created to address a major limitation in the multimodal AI landscape. 

Prior to Molmo, top-performing vision-language models were either completely proprietary (closed-source) or open-weights models trained on synthetic datasets generated by proprietary LLMs. Relying on model-generated synthetic captions introduces significant drawbacks, including error propagation, repetitive descriptions, and loss of fine-grained spatial and visual detail. 

Molmo prioritizes complete open-source transparency: both the model weights and the exact training dataset are fully released to the public.

### 2.3.2 Data Collection Strategy: Speech-Based Human Image Descriptions
To build a high-quality dataset without relying on synthetic text generation, the creators of Molmo designed a novel data collection paradigm centered on **speech-based human annotations**.

Human annotators were instructed to describe high-resolution images out loud using spoken voice instead of typing text. This strategy provided two distinct advantages:
* **Prevention of LLM Scraping:** Spoken input prevented annotators from using existing automated LLM tools to copy-paste generated image descriptions.
* **Increased Detail and Naturalness:** Humans speak significantly faster than they type. Voice recordings yielded far more detailed, comprehensive, and natural descriptions of complex visual scenes compared to typed text annotations.

### 2.3.3 Architectural Breakdown
Molmo integrates four sequential processing components to transform high-resolution images and text prompts into autoregressive text generation:

#### 2.3.3.1 Multiscale Image Pre-processor
Input images vary widely in aspect ratio and resolution. The multiscale pre-processor splits high-resolution input images into a collection of multiscale, multi-crop image patches. This preserves fine-grained visual details (such as small text or distant objects) that would otherwise be lost during low-resolution resizing.

#### 2.3.3.2 Vision Tokenizer (CLIP Backbone)
The cropped image patches are passed through a pre-trained visual encoder backbone (derived from CLIP). The vision encoder extracts visual feature representations for every image crop, producing a dense sequence of visual feature vectors.

#### 2.3.3.3 Linear Connector and Token Pooling
The raw visual feature vectors must be mapped into the language model's feature space:
1. **Linear Connector:** A linear projection matrix maps the feature dimension of the vision encoder outputs to match the hidden dimension $d_{\text{LM}}$ of the language decoder.
2. **Token Pooling:** Because multiscale cropping produces thousands of visual tokens per image, a spatial pooling layer aggregates adjacent visual tokens. This reduces the total sequence length, preserving computational efficiency during LLM attention mechanisms.

#### 2.3.3.4 Transformer Decoder Language Model
The projected and pooled visual tokens are concatenated with textual instruction tokens. This unified sequence is fed into a decoder-only Transformer language model, which generates natural language responses autoregressively.

### 2.3.4 Benchmark Performance and Human Evaluation Rankings
Despite being fully open-source, Molmo demonstrates state-of-the-art capabilities competitive with commercial models:
* **Academic Benchmarks:** On a standardized evaluation suite comprising 11 academic benchmarks (measuring VQA, spatial reasoning, and visual chart understanding), **Molmo 72B** achieves the highest average score, outperforming proprietary models including GPT-4o and Gemini 1.5 Pro.
* **Human Preference Ranking:** In blind pairwise preference evaluations where human raters ranked image-text response quality, Molmo 72B outperformed nearly all open and closed competitors, ranking second overall behind only GPT-4o.

## 2.4 Overview of Closed-Source Multimodal Architectures

### 2.4.1 Commercial Frontiers: GPT-4o, Gemini 1.5 Pro, and Claude 3.5
Parallel to open-source developments, major research labs have fielded highly capable proprietary multimodal models:
* **GPT-4o (OpenAI):** An omni-modal architecture accepting text, audio, and image inputs while producing text, audio, and image outputs. While GPT-4o does not ingest raw video files natively, video streams are processed by sampling static video frames as temporal image sequences.
* **Gemini 1.5 Pro (Google):** A natively multimodal model featuring an extended context window (up to 2 million tokens), capable of directly ingesting text, audio, static images, and long-form raw video files.
* **Claude 3.5 (Anthropic):** A proprietary architecture supporting inputs across text, static images, audio, video, and structured data tables, optimized for complex reasoning and coding tasks.

# 3. Multimodality Beyond Vision

## 3.1 Expanding the Modality Horizon

### 3.1.1 Motivation for Non-Visual Modalities in LLMs
Vision was historically among the first non-text modalities integrated into Large Language Models (LLMs) due to the abundance of image-text data and clear benchmarks such as Visual Question Answering (VQA). However, human intelligence operates across a much broader spectrum of sensory and informational channels. Real-world applications frequently require processing non-visual signals such as spoken dialogue, ambient audio, musical signals, and structured enterprise information.

Integrating diverse modalities enables language models to act as universal interfaces. Beyond vision, contemporary multimodal research incorporates:
* **Acoustic Signals:** Speech, non-speech environmental sounds, and music.
* **Structured Information:** Knowledge graphs, relational database tables, and semi-structured documents.
* **Sensory Cues:** Olfactory and sensorimotor signals.

### 3.1.2 Closed-Source Capabilities vs. Need for Open Architectures
Leading commercial multimodal models exhibit extensive input and output capabilities across multiple non-visual formats:
* **GPT-4o:** Accepts audio, text, and static image inputs, generating audio, text, and image outputs. (Note: Video processing is achieved frame-by-frame as image sequences).
* **Gemini 1.5 Pro:** Supports audio, text, image, and native video inputs, generating text, audio, image, and video outputs.
* **Claude 3.5:** Accepts text, image, audio, video, and structured data inputs.

Despite their impressive versatility, commercial closed-source systems keep their architectural details, weight distributions, and training data secret. To understand the mechanistic inner workings, parameter efficiency, and training pipelines of multimodal systems, open-source architectures are essential.

## 3.2 Large Audio Language Models (LALMs)

### 3.2.1 Qwen2-Audio: Architecture and Training Pipeline

#### 3.2.1.1 Model Components: Whisper v3 Encoder and Qwen 7B Backbone
Qwen2-Audio (Chu et al., 2024) is an open-source Large Audio Language Model (LALM) containing $8.2 \times 10^9$ parameters ($8.2\text{B}$). It is designed to ingest paired text and audio sequences and produce textual responses.

The model consists of two primary neural building blocks:
1. **Audio Encoder:** Initialized from the pre-trained **Whisper large-v3** architecture (Radford et al., 2023), which converts raw audio waveforms into continuous acoustic token representations.
2. **Language Model Backbone:** Initialized from the pre-trained **Qwen-7B** decoder-only Transformer (Bai et al., 2023), responsible for autoregressive text generation conditioned on the audio tokens.

#### 3.2.1.2 Dual Operational Modes: Audio Analysis vs. Voice Chat
Qwen2-Audio supports two distinct functional modes, operating seamlessly without requiring explicit mode-switching by the user:
* **Audio Analysis Mode:** Optimized for offline analysis of diverse audio recordings, including speech transcription, sound event detection, musical analysis, and instruction-following on complex mixed-audio inputs.
* **Voice Chat Mode:** Tailored for real-time, interactive, conversational voice interactions where low-latency responses and conversational fluidity are prioritized.

#### 3.2.1.3 Three-Stage Training: Pre-training, SFT, and DPO
To align raw acoustic representations with language model generation, Qwen2-Audio is trained through a three-stage training pipeline:
1. **Multitask Pre-training:** The audio encoder and language model are jointly trained on diverse, large-scale audio-text datasets across speech recognition, audio captioning, and sound classification tasks.
2. **Supervised Fine-Tuning (SFT):** The model is fine-tuned on high-quality instruction-following audio-text datasets. High data quality during SFT is critical for ensuring precise instruction adherence.
3. **Direct Preference Optimization (DPO):** The model undergoes alignment optimization based on human preference data. Given pair-wise model outputs rated as high-quality or low-quality by human annotators, DPO directly optimizes the model policy to maximize preferred response probabilities without requiring a separate reward model.

### 3.2.2 SALMONN: Dual-Encoder Audio Integration

#### 3.2.2.1 Architecture: Speech (Whisper) and Non-Speech (BEATs) Encoders
While standard audio models rely on a single speech encoder, real-world audio contains both linguistic speech signals and rich non-speech acoustic events (e.g., background noise, alarms, music). SALMONN (Tang et al., 2023) addresses this by incorporating a dual-encoder architecture:
1. **Speech Encoder:** Initialized with **Whisper** to capture fine-grained phonetic and linguistic content from spoken language.
2. **Non-Speech Audio Encoder:** Initialized with **BEATs** (Audio Spectrogram Transformer) to capture non-speech acoustic patterns, environmental sounds, and music events.

The output representations from both encoders are linearly projected into the input embedding space of the language model backbone.

#### 3.2.2.2 Parameter-Efficient Adaptation via Frozen LLM and LoRA
To integrate complex dual audio signals without incurring massive training overhead or destroying pre-trained language capabilities, SALMONN utilizes Parameter-Efficient Fine-Tuning (PEFT):
* **Frozen LLM Backbone:** The pre-trained Large Language Model backbone (e.g., Vicuna) remains completely frozen during multimodal training.
* **Low-Rank Adaptation (LoRA):** Task adaptation is achieved by injecting low-rank trainable weight matrices into the attention layers of the frozen LLM.

Given a weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA decomposes the weight update $\Delta W$ into two low-rank matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$, where the rank $r \ll \min(d, k)$:
$$W = W_0 + \Delta W = W_0 + \dfrac{\alpha}{r} B A$$

This parameter-efficient setup allows SALMONN to process complex auditory environments while preserving LLM reasoning ability.

## 3.3 Structured Data Multimodality

### 3.3.1 StructGPT: Reasoning Over Knowledge Graphs and Databases

#### 3.3.1.1 The Tripartite Framework: Invoke, Linearize, and Generate
Beyond unstructured sensory signals (vision and audio), language models frequently need to interface with structured data stores, such as Knowledge Graphs (KGs) and relational database tables. Standard LLMs struggle to process raw graph structures due to context length limits and token formatting mismatches.

StructGPT (Zhang et al., 2023) introduces a general-purpose framework that enables LLMs to reason over structured data through an iterative, tripartite interface:
1. **Invoke:** The LLM calls external domain-specific APIs or graph query functions to extract target subgraphs or table rows from the structured database.
2. **Linearize:** The retrieved graph triples or tabular structures are converted into standardized, serialized natural language representations that conform to the LLM's text input format.
3. **Generate:** The LLM reads the linearized context alongside prompt constraints, performs reasoning, and generates either the final answer or the next invocation query.

#### 3.3.1.2 Step-by-Step Execution: Knowledge Graph Question Answering
To understand how StructGPT operates in practice, consider the Knowledge Graph Question Answering (KGQA) task:
* **Initial Input Question:** *"Who is the wife of Jeff Probst?"*
* **Step 1 (Invoke):** The LLM identifies the primary entity (`Jeff Probst`) and executes an invocation query to extract neighbor relations: `extract_neighbor_relations("Jeff Probst")`.
* **Step 2 (Linearize):** The Knowledge Graph returns raw relation triples, which are linearized into text format: `Jeff Probst -> spouse -> Lisa Ann Russell`, `Jeff Probst -> occupation -> Television Host`, etc.
* **Step 3 (Select & Re-Invoke):** The LLM evaluates the candidate relations against the question intent, selects `spouse` as the target relation, and invokes the KG to retrieve the connected target node entity.
* **Step 4 (Final Generation):** The retrieved entity (`Lisa Ann Russell`) is linearized and fed back into the LLM, which generates the natural language output: *"Lisa Ann Russell"*.

Through this iterative invocation and linearization loop, StructGPT allows language models to accurately query massive Knowledge Graphs without requiring the entire graph to fit within the prompt context window.
