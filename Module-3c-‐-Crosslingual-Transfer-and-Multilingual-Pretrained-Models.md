# 1. What Is Crosslingual Transfer

## 1.1 Definition and Core Motivation

Crosslingual transfer is a specialized transfer learning strategy in Natural Language Processing (NLP) designed to address the data scarcity challenge in low-resource languages. In a standard NLP setup, building high-performing supervised models requires large volumes of task-specific labeled data. However, the vast majority of the world's languages lack such resources. 

Crosslingual transfer bridges this gap by leveraging annotated data, pretrained representations, or linguistic patterns from one or more resource-rich **source languages** ($L_{src}$) to improve task performance on a resource-scarce **target language** ($L_{tgt}$). Rather than training a model from scratch on target language data alone, crosslingual transfer enables the model to reuse knowledge acquired from the source language.

## 1.2 Mechanics of Crosslingual Transfer

The fundamental mechanism behind crosslingual transfer lies in identifying and sharing underlying linguistic features, invariant representations, or structural similarities between languages.

### 1.2.1 Learning Shared Features Across Languages (e.g., Morphological Inflection)

When two languages share lexical items, syntactic structures, or morphological paradigms, a machine learning model trained on the source language can directly transfer learned feature mappings to the target language. 

A canonical example is the task of **morphological inflection**, where the objective is to generate inflected word forms given a base lemma. Consider the verb lemma *lavad* (meaning "to wash") in Spanish and Portuguese:
* Many inflected forms across partial paradigms of *lavad* are identical or nearly identical between Spanish ($L_{src}$) and Portuguese ($L_{tgt}$).
* A neural model trained on Spanish morphological inflection data—or on a combined mixture of Spanish and Portuguese examples—automatically learns inflections that apply directly to Portuguese forms.
* Consequently, shared surface forms and paradigmatic regularity allow the model to execute predictions on the target language without requiring exhaustive target-specific annotations.

### 1.2.2 Mitigation of Overfitting via Multilingual Data

In low-resource settings, training a high-capacity model (such as a deep neural network) on a tiny target language dataset creates a severe risk of **overfitting**—where the model memorizes spurious patterns or noise in the limited training samples rather than learning generalizable linguistic rules.

Incorporating data from a second (source) language acts as an effective form of regularization:
* Exposure to diverse linguistic contexts prevents the model from fitting tightly to single-language artifacts.
* The model is incentivized to learn broader, language-agnostic representations that generalize better across both source and target inputs.

## 1.3 Target vs. Source Language Setup in Low-Resource Scenarios

In a crosslingual transfer framework, the experimental and operational setup is formally categorized into two language roles:

1. **Source Language ($L_{src}$):** The high-resource language possessing abundant task-specific annotated data (e.g., English or Spanish).
2. **Target Language ($L_{tgt}$):** The low-resource language of interest where task-specific data is minimal or entirely absent.

The fundamental objective of crosslingual transfer is to optimize model performance on $L_{tgt}$ by transferring knowledge from $L_{tgt}$'s relationship with $L_{src}$. Selecting an appropriate source language depends on various dimensions of language similarity (lexical, syntactic, genetic, and geographic) as well as practical resource availability.

# 2. Translation-Based Crosslingual Transfer Approaches

## 2.1 Translate-Test Approach

### 2.1.1 Architecture and Operational Workflow

The Translate-Test approach is a direct, inference-time strategy for crosslingual transfer that leverages existing Natural Language Processing (NLP) models trained on a high-resource source language ($L_{src}$). The core operational workflow is defined as follows:

1. **Pre-built Source Classifier:** A target task model (e.g., a sentiment classifier) is assumed to already exist and operate effectively for $L_{src}$ (such as English).
2. **Target Input Ingestion:** At test/inference time, unlabeled target language ($L_{tgt}$, e.g., Spanish) text is received.
3. **Machine Translation Step:** The $L_{tgt}$ text is passed through an existing Machine Translation (MT) system to produce an equivalent translated text in $L_{src}$.
4. **Source Model Prediction:** The pre-built $L_{src}$ task classifier processes the translated text and outputs the final prediction label.

For example, to perform sentiment analysis on a Spanish review ("Odio esta película"), the sentence is first translated into English ("I hate this movie"). The English sentiment analyzer then evaluates the translated string and outputs a negative sentiment label.

### 2.1.2 Key Strengths and Use Cases

* **Circumvents Target Model Training:** Translate-Test completely eliminates the need to train, fine-tune, or maintain a specialized task model in the target language.
* **Plug-and-Play Integration:** It allows immediate reuse of mature, state-of-the-art NLP infrastructure developed for high-resource source languages.
* **Primary Use Case:** It is particularly advantageous when target language annotations are entirely absent, yet high-quality off-the-shelf $L_{tgt} \rightarrow L_{src}$ translation services and high-performing $L_{src}$ models are readily available.

## 2.2 Translate-Train Approach

### 2.2.1 Synthetic Dataset Generation via Machine Translation

Unlike Translate-Test, the Translate-Train approach focuses on generating synthetic training data in the target language to train a native target language model. The operational steps are:

1. **Source Training Set Translation:** Given a labeled task dataset in the high-resource source language $L_{src}$ (e.g., English sentiment data), each sentence or text example is translated into the target language $L_{tgt}$ (e.g., Spanish) using an MT system.
2. **Label Projection:** The task labels associated with the original source sentences (e.g., positive/negative sentiment, classification categories) are directly mapped and preserved alongside their corresponding target translations.
3. **Synthetic Target Corpus:** This process creates a large, synthetically translated training corpus in $L_{tgt}$ with projected annotations.

### 2.2.2 Downstream Target Model Fine-tuning

1. **Model Training:** A native $L_{tgt}$ model (or a multilingual model) is trained or fine-tuned directly on the newly created synthetic $L_{tgt}$ training dataset.
2. **Native Target Inference:** Once trained, the resulting $L_{tgt}$ model is deployed to make direct predictions on native target language text at inference time without requiring any real-time machine translation pipeline.

Translate-Train is generally considered superior to Translate-Test in production settings because inference is faster and independent of online MT APIs.

## 2.3 Prerequisites and Critical Limitations

### 2.3.1 Prerequisite: Semantic (Meaning-Preserving) Tasks

A fundamental requirement for any translation-based crosslingual transfer approach is that the target task must be strictly **semantic** in nature.

* **Meaning Invariance:** The task must depend solely on underlying semantic content that remains invariant under translation (e.g., sentiment analysis, document classification, topic modeling, intent detection).
* **Cross-Lingual Equivalence:** Because the core meaning is preserved between the original Spanish sentence and its English translation, the classifier can operate on the translated text without loss of task relevance.

### 2.3.2 Prerequisite: Dependable Machine Translation (MT) Infrastructure

Translation-based transfer relies heavily on the availability and accuracy of Machine Translation systems between $L_{src}$ and $L_{tgt}$.

* **Translation Quality Bottleneck:** If the MT system produces noisy, ungrammatical, or inaccurate translations, error propagation occurs.
* **Resource Dependency:** For many ultra-low-resource or non-standardized languages, reliable MT systems simply do not exist, rendering both Translate-Test and Translate-Train unfeasible.

### 2.3.3 Non-Transferable Tasks (e.g., Morphological Inflection, Grammatical Error Correction)

Translation-based approaches fail when applied to tasks that depend on language-specific surface forms, syntax, or grammatical rules:

1. **Morphological Inflection:** Generating inflected word forms from a base lemma depends on target-language morphological paradigms. Translating a lemma into another language provides no direct information about the target surface inflection rules.
2. **Grammatical Error Correction (GEC):** If an ungrammatical target sentence (e.g., in Spanish) is translated into a source language (e.g., English), the MT system will either fix the error during translation or produce an ungrammatical English sentence. Applying an English GEC model will output corrected English text, which cannot be automatically mapped back to repair the original Spanish grammatical structure.

# 3. Zero-Shot, One-Shot, and Few-Shot Learning

## 3.1 The Low-Resource Task Setting

In real-world Natural Language Processing (NLP), practitioners frequently encounter scenarios where the primary target language ($L_{tgt}$) lacks sufficient annotated training data to construct a reliable task model from scratch. This scenario is formally designated as the **low-resource setting**.

In crosslingual transfer, this challenge is addressed by pairing the target language with a resource-rich source language ($L_{src}$) that possesses abundant task-specific annotations. The central objective is to evaluate whether and how task knowledge from $L_{src}$ can be transferred to optimize model predictions on $L_{tgt}$. 

The threshold for what constitutes a "low-resource" environment is inherently **fuzzy** in literature, ranging from complete absence of target annotations to small collections of labeled instances.

## 3.2 Definitions of Transfer Paradigms

While terms like zero-shot, one-shot, and few-shot learning have gained widespread popularity in the context of Large Language Models (LLMs), they apply broadly to general machine learning, domain adaptation, and crosslingual transfer settings. In crosslingual transfer, these terms categorize the availability of task-specific training instances in the **target language** ($L_{tgt}$).

### 3.2.1 Zero-Shot Crosslingual Learning

Zero-shot learning represents the extreme transfer setting where **zero** task-specific training examples exist in the target language ($L_{tgt}$).

* **Operational Definition:** The model is evaluated on $L_{tgt}$ without undergoing any task-specific supervised training or fine-tuning on $L_{tgt}$ data.
* **Source Resource Availability:** Zero-shot in the target language does **not** imply zero data overall; the model typically relies on extensive task-specific training data in $L_{src}$ (and/or multilingual pretraining).
* **Historical vs. Modern Definition:** Historically, "zero-shot" referred to recognizing unseen class labels or translating unseen vocabulary items. Modern NLP usage specifically denotes the absence of training instances for the target task and language.

### 3.2.2 One-Shot Learning

One-shot learning refers to a setup where the training corpus in the target language ($L_{tgt}$) consists of **exactly one** task-specific example.

* **Operational Definition:** The model leverages its existing knowledge (from $L_{src}$ or pretraining) and adapts its parameters or prompts using a single target example.
* **Practical Constraint:** With only one instance, the model must extract meaningful target language signal without overfitting to the unique attributes of that single instance.

### 3.2.3 Few-Shot Learning

Few-shot learning encompasses scenarios where a **small, limited set** of task-specific training examples is available in $L_{tgt}$ (e.g., 5, 10, or 50 target instances).

* **Operational Definition:** The model performs task adaptation or fine-tuning on this restricted target training set to align its crosslingual representations with target-specific nuances.
* **Fuzzy Boundary:** The exact upper bound of "few" is not strictly standardized across research literature, varying depending on task complexity and model capacity.
* **Risk of Overfitting:** Training or fine-tuning a high-capacity neural network on a tiny target dataset poses a severe risk of overfitting, where the model memorizes spurious noise rather than generalizable rules.

## 3.3 Methodological Traps: Development Sets vs. True Shot Counts

A critical methodological nuance highlighted in crosslingual research concerns the distinction between true target training shots and the reliance on **development (validation) sets**.

1. **Role of Development Sets:** In standard machine learning workflows, development sets are essential for hyperparameter tuning, prompt selection, and determining early stopping model checkpoints.
2. **The "Hidden Shot" Trap:** Many published papers report "zero-shot" or "few-shot" performance while secretly using sizable target-language development sets to select optimal checkpoints or tune hyperparameters.
3. **Real-World Unrealism:** In a true zero-shot real-world deployment, if zero target training data is available, zero target development data exists as well. Relying on target validation sets violates the strict assumptions of zero-shot transfer.
4. **Best Practice:** When reviewing or benchmarking crosslingual systems, practitioners must carefully audit whether target language validation data was utilized during training or checkpoint selection.

# 4. On Suitable Transfer Languages

## 4.1 Dimensions of Language Similarity (Lexical, Syntactic, Cultural, Geographic, Genetic)

Selecting a suitable source language ($L_{src}$) is a critical decision in crosslingual transfer. While transfer learning often relies on the intuition that similar languages yield better knowledge transfer, language similarity is multi-faceted and manifests across several distinct dimensions:

* **Lexical Similarity:** Measures the extent to which two languages share words, cognates, or vocabulary roots. High lexical overlap simplifies surface-level alignment.
* **Syntactic Similarity:** Reflects shared structural properties and word order patterns (e.g., Subject-Verb-Object vs. Subject-Object-Verb conventions).
* **Cultural Similarity:** Refers to shared pragmatic norms, idioms, and contextual interpretations, where similar utterances are perceived in equivalent ways across speech communities.
* **Historical and Geographic Factors:** Languages often exhibit cross-linguistic alignment due to a shared ancestor language (genetic similarity), geographic proximity, or historical contact such as trade and colonization.

## 4.2 Typological View vs. Pragmatic View

When determining which source language $L_{src}$ to select for a target language $L_{tgt}$, two primary methodologies exist: the **typological view** and the **pragmatic view**.

### 4.2.1 Typological View: Linguistic Distance Metrics and Databases (WALS, URIEL)

The typological view focuses on intrinsic linguistic properties to measure language similarity.

* **Language Family Heuristic:** A common baseline assumption is that languages from the same language family make effective transfer pairs. While generally a strong approximation, languages within the same family can still diverge significantly in specific features relevant to a downstream task.
* **Task-Specific Typology:** Specific typological features may be prioritized depending on the NLP task (e.g., word order similarity for dependency parsing).
* **Linguistic Databases:** Researchers leverage structured linguistic databases to compute quantitative distance metrics between languages:
  * **WALS (World Atlas of Language Structures):** A structural database detailing phonological, grammatical, and lexical properties of languages.
  * **URIEL Typological Database:** A structured collection of typological features and language universals, providing fine-grained distance metrics (e.g., syntactic, genetic, geographic, and inventory distances).

### 4.2.2 Pragmatic View: Data Availability and Resource Constraints

The pragmatic view evaluates source language suitability based on empirical resource availability rather than linguistic similarity alone.

* **Resource Asymmetry:** A linguistically distant language with a massive labeled dataset may serve as a significantly better source than a closely related language with minimal or low-quality data.
* **Dataset-Dependent Dynamics:** Practical crosslingual transfer must balance linguistic proximity against dataset scale, subword overlap, and vocabulary coverage.

## 4.3 Case Study: LangRank Framework (Lin et al., 2019)

To move beyond manual heuristics, Lin et al. (2019) introduced **LangRank**, an automated framework that formulates transfer language selection as a supervised ranking problem.

### 4.3.1 Predictive Model Architecture (Gradient Boosting Decision Trees)

LangRank trains a predictive model to rank candidate source languages for a given target language across various downstream NLP tasks (including Machine Translation, Entity Linking, Part-of-Speech Tagging, and Dependency Parsing).

* **Model:** Gradient Boosting Decision Trees (GBDT).
* **Training Data Generation:** The ranking model is trained on empirical performance scores collected by running crosslingual transfer experiments across numerous source-target language pairs. The GBDT learns to predict which $L_{src}$ maximizes the performance boost on $L_{tgt}$.

### 4.3.2 Feature Categorization: Dataset-Dependent vs. Dataset-Independent Features

LangRank combines typological and pragmatic perspectives by extracting two main categories of features:

1. **Dataset-Dependent Features (Pragmatic View):**
   * Difference in dataset sizes between source and target corpora.
   * Type-Token Ratio (TTR) discrepancies.
   * Word-level and subword-level overlap between languages.

2. **Dataset-Independent Features (Typological View):**
   * Geographic distance between language speech communities.
   * Genetic distance (phylogenetic tree relationships).
   * Inventory, syntactic, and phonological distance metrics.
   * Featural distance (a composite vector combining inventory, syntactic, phonological, genetic, and geographic distances).

### 4.3.3 Empirical Ranking Performance and Insights

* **Superiority Over Single-Feature Baselines:** LangRank consistently outperforms selection strategies based on single isolated heuristics (such as selecting solely by geographic distance or subword overlap).
* **Task-Specific Efficacy:** For Machine Translation (MT), LangRank rapidly identifies near-optimal transfer languages.
* **Limitations and Open Challenges:** For non-MT tasks (e.g., POS tagging, dependency parsing), LangRank does not reliably identify the absolute top-performing source language in all cases. This highlights that transfer language selection remains a complex, partially open research area in crosslingual NLP.

# 5. Popular Multilingual Pretrained Models


## 5.1 Taxonomy of Multilingual Architectures

Multilingual pretrained models can be broadly categorized into three primary architectural classes based on their structural design and target functional capabilities:

1. **Multilingual Causal Language Models (Decoder-Only):**
   * **Architecture:** Transformer decoder-only models.
   * **Primary Function:** Natural language generation, text completion, and general task solving via prompting or instruction following.
   * **Objective:** Autoregressive causal language modeling (predicting the next token given preceding left context).
   * **Input and Output Structure:** Input is a continuous prompt sequence (serving as both text and implicit context, feed-in the full prompt text into the model at once: $\text{"Translate Spanish to English: Odio esta película}$; output is auto-regressively generated target text produced token-by-token (e.g., answer completions, generated code, or translations).

2. **Multilingual Masked Language Models (Encoder-Only):**
   * **Architecture:** Transformer encoder-only models.
   * **Primary Function:** Natural language understanding (NLU), representation extraction, and classification tasks (e.g., Part-of-Speech tagging, Named Entity Recognition, sentiment analysis).
   * **Objective:** Masked Language Modeling (MLM), where randomly masked tokens are predicted using bidirectional context.
   * **Input and Output Structure:** Input is a text sequence processed with full bidirectional self-attention; output consists of contextual representations mapped directly to discrete classification labels or sequence tags.

3. **Multilingual Sequence-to-Sequence Models (Encoder-Decoder):**
   * **Architecture:** Full Transformer encoder-decoder models.
   * **Primary Function:** Sequence-to-sequence conversion, such as Machine Translation (MT), text summarization, and conditional generation.
   * **Objective:** Denoising and generative reconstruction tasks (e.g., span corruption, sentence order permutation).
   * **Input and Output Structure:** Input sequence is ingested by the Encoder to build an explicit context representation vector; the Decoder receives this context (via cross-attention) to generate a target output sequence token-by-token.




## 5.1 Taxonomy of Multilingual Architectures

Multilingual pretrained models can be broadly categorized into three primary architectural classes based on their structural design and target functional capabilities:

1. **Multilingual Causal Language Models (Decoder-Only):**
   * **Architecture:** Transformer decoder-only models.
   * **Primary Function:** Natural language generation, text completion, and general task solving via prompting or instruction following.
   * **Objective:** Autoregressive causal language modeling (predicting the next token given preceding left context).

2. **Multilingual Masked Language Models (Encoder-Only):**
   * **Architecture:** Transformer encoder-only models.
   * **Primary Function:** Natural language understanding (NLU), representation extraction, and classification tasks (e.g., Part-of-Speech tagging, Named Entity Recognition, sentiment analysis).
   * **Objective:** Masked Language Modeling (MLM), where randomly masked tokens are predicted using bidirectional context.

3. **Multilingual Sequence-to-Sequence Models (Encoder-Decoder):**
   * **Architecture:** Full Transformer encoder-decoder models.
   * **Primary Function:** Sequence-to-sequence conversion, such as Machine Translation (MT), text summarization, and conditional generation.
   * **Objective:** Denoising and generative reconstruction tasks (e.g., span corruption, sentence order permutation).

## 5.2 Causal Multilingual Language Models (Decoder-Only)

### 5.2.1 Intentionally Multilingual Models: BLOOM and Llama 3

Certain causal language models are deliberately engineered from inception to support robust multilingual capabilities across diverse language families:

* **BLOOM (Scao et al., 2022):** 
  * A 176-billion parameter decoder-only Transformer model.
  * Trained on the **ROOTS corpus**, a composite dataset spanning 46 natural languages and 13 programming languages.
  * Purpose-built to provide open-access, multi-lingual language generation capabilities.
* **Llama 3:** 
  * Unlike its predecessor (Llama 2), Llama 3 was explicitly built to be multilingual, supporting over 30 languages.
  * Trained on a massive multilingual web corpus and fine-tuned using a multi-stage instruction alignment pipeline: Supervised Fine-Tuning (SFT), Rejection Sampling, Proximal Policy Optimization (PPO), and Direct Preference Optimization (DPO).
  * Strict quality control on multilingual instruction data was implemented to prevent quality degradation in non-English responses.

### 5.2.2 "Accidentally Multilingual" Models: GPT-3 and GPT-4

Many popular large language models exhibit **accidental multilinguality**:

* **Mechanism:** Model developers primarily focus on English-centric objectives or large-scale web scraping. Because web-crawled datasets (e.g., Common Crawl) naturally contain non-English text, the model inadvertently ingests multilingual data during pretraining.
* **Examples:** Models such as **GPT-3** and **GPT-4**.
* **Operational Behavior:** Although not intentionally designed as multilingual systems, these models acquire functional crosslingual capabilities proportional to the volume and diversity of non-English text present in their raw pretraining corpora.

## 5.3 Masked Multilingual Language Models (Encoder-Only)

### 5.3.1 mBERT and XLM / XLM-R Architectures and Objectives

Encoder-only masked language models serve as high-performance feature extractors for crosslingual classification and sequence labeling tasks:

* **mBERT (Multilingual BERT; Devlin et al., 2018):**
  * One of the earliest widely adopted multilingual pretrained representations.
  * Built as a single BERT-base architecture trained jointly on the top 104 languages with the largest Wikipedia pages.
  * Utilizes standard Masked Language Modeling (MLM) and Next Sentence Prediction (NSP) objectives over a shared multilingual subword vocabulary.
* **XLM-R (XLM-RoBERTa; Conneau et al., 2020):**
  * An improved and scaled multilingual encoder model based on the RoBERTa architecture.
  * Trained on over 2 Terabytes of filtered Common Crawl data covering 100 languages.
  * Significantly outperforms mBERT on crosslingual classification benchmarks (e.g., XNLI) due to substantially increased dataset scale, higher model capacity, and the removal of the NSP objective.

## 5.4 Multilingual Sequence-to-Sequence Models (Encoder-Decoder)

### 5.4.1 mBART and mT5 Pretraining Objectives (Span Corruption, Order Permutation)

Sequence-to-sequence models adopt the complete Transformer encoder-decoder architecture (Vaswani et al., 2017) to map input sequences in one language to target sequences in another:

* **mT5 (Multilingual T5; Xue et al., 2021):**
  * A multilingual extension of the T5 model trained on the mC4 dataset spanning 101 languages.
  * **Span Corruption Objective:** Consecutive spans of input tokens are replaced with unique sentinel tokens. The decoder is trained to reconstruct the original corrupted spans sequentially.
* **mBART (Multilingual BART; Liu et al., 2020):**
  * A multilingual sequence-to-sequence model designed specifically with machine translation and conditional text generation in mind.
  * **Denoising Objectives:** Pretrained across 50+ languages using two distinct noise injection strategies:
    1. **Random Span Masking:** Replacing continuous text spans with mask tokens.
    2. **Order Permutation:** Shuffling the sentence order within a document, requiring the model to reconstruct the original coherent sentence sequence.

### 5.4.2 Transfer Challenges to Unseen Low-Resource Languages

* **In-Vocabulary Fine-Tuning:** Models like mBART and mT5 achieve state-of-the-art results when fine-tuned on sequence tasks for low-resource languages that were included in their pretraining datasets.
* **Unseen Low-Resource Bottleneck:** When applied to machine translation or text generation for low-resource languages **not seen** during pretraining, model performance degrades sharply.
* **Generalization Limitation:** Transferring learned sequence-to-sequence representations to entirely unseen languages remains a difficult research barrier, as subword tokenization vocabularies and embedding spaces fail to represent unseen scripts and lexical structures effectively.

