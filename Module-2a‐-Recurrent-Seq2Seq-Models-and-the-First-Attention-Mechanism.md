# 1: Sequence-to-Sequence Tasks in NLP

## 1.1. Core Concept of Sequence-to-Sequence (Seq2Seq)

### 1.1.1. Definition and Key Characteristics of Seq2Seq Problems
Sequence-to-Sequence (Seq2Seq) tasks represent a fundamental class of problems in Natural Language Processing (NLP) where both the input and the output of the model are ordered sequences of tokens. Formally, we can represent the input sequence as a vector of tokens:

$$\overrightarrow{X} = (x_1, x_2, \dots, x_{T_x})$$

where each token $x_t$ belongs to an input vocabulary $\mathcal{V}_{in}$ ($x_t \in \mathcal{V}_{in}$), and $T_x$ denotes the total number of steps or the length of the input sequence. 

Similarly, the output sequence can be represented as:

$$\overrightarrow{Y} = (y_1, y_2, \dots, y_{T_y})$$

where each token $y_{t'}$ belongs to an output vocabulary $\mathcal{V}\_{out}$ ($y_{t'} \in \mathcal{V}\_{out}$), and $T_y$ represents the length of the output sequence.

In NLP applications, a sequence most commonly corresponds to a natural language sentence (e.g., in machine translation or grammatical error correction). However, the concept is highly flexible, and sequences can represent:
*   Single words broken down into characters (e.g., for morphological spelling tasks)
*   Social media posts or tweets
*   Full dialogue utterances
*   Paragraphs or multi-sentence documents

### 1.1.2. Contrast with Sequence Labeling and Text Classification
To appreciate the unique nature of Seq2Seq tasks, it is helpful to contrast them with other classical NLP paradigms studied in previous modules, namely sequence classification and sequence labeling.

1.  **Sequence Classification:**
    *   **Data Mapping:** Maps an entire input sequence $\overrightarrow{X} = (x_1, x_2, \dots, x_{T_x})$ to a single, static categorical label $c \in \mathcal{C}$.
    *   **Examples:** Sentiment analysis (classifying a review sequence as positive or negative) or topic categorization.
    *   **Contrast:** The output is not a sequence, but rather a single discrete class.

2.  **Sequence Labeling:**
    *   **Data Mapping:** Maps each individual token of the input sequence to a corresponding label.
    *   **Sequence Lengths:** The input and output lengths are strictly coupled and identical ($T_x = T_y$).
    *   **Examples:** Part-of-Speech (POS) tagging or Named Entity Recognition (NER), where every word in a sentence is labeled with its respective grammatical category or entity type.
    *   **Contrast:** While sequence labeling can be viewed as a restricted sequence-to-sequence problem, it is fundamentally constrained because there is exactly one label per input token. The alignment is fixed and $1$-to- $1$.

3.  **Sequence-to-Sequence (Seq2Seq) Modeling:**
    *   **Data Mapping:** Maps an input sequence to an output sequence without any architectural constraint forcing a $1$ -to- $1$ alignment.
    *   **Sequence Lengths:** The input length $T_x$ and output length $T_y$ are independent and can differ freely ($T_x \neq T_y$ is the typical case).
    *   **Contrast:** The input and output tokens are generated independently, and the relationship between them is non-monotonic and complex.

| Feature | Text Classification | Sequence Labeling | Sequence-to-Sequence (Seq2Seq) |
| :--- | :--- | :--- | :--- |
| **Input Structure** | Sequence $\overrightarrow{X}$ of length $T_x$ | Sequence $\overrightarrow{X}$ of length $T_x$ | Sequence $\overrightarrow{X}$ of length $T_x$ |
| **Output Structure** | Single discrete class $c$ | Sequence $\overrightarrow{Y}$ of length $T_y$ | Sequence $\overrightarrow{Y}$ of length $T_y$ |
| **Length Relation** | N/A | Strictly equal ($T_x = T_y$) | Fully independent (typically $T_x \neq T_y$) |
| **Alignment** | N/A | Fixed $1$-to- $1$ mapping per token | Flexible, complex, non-monotonic mapping |

### 1.1.3. Vocabulary and Sequence Length Dynamics (Input vs. Output)
In Seq2Seq tasks, the relationship between the input vocabulary $\mathcal{V}\_{in}$ and the output vocabulary $\mathcal{V}\_{out}$ can fall into two categories depending on the task:

1.  **Identical Vocabularies ($\mathcal{V}\_{in} = \mathcal{V}\_{out}$):**
    *   The source text and target text are in the same language and use the same vocabulary units (words, subwords, or characters).
    *   **Example:** Text summarization, where the input is a long article in English and the output is a shorter summary in English.

2.  **Disjoint or Different Vocabularies ($\mathcal{V}\_{in} \neq \mathcal{V}\_{out}$):**
    *   The source text and target text use different vocabularies, alphabets, or token sets.
    *   **Example 1 (Cross-Lingual):** Machine translation from English to German or English to Spanish, where words from different languages populate $\mathcal{V}_{in}$ and $\mathcal{V}\_{out}$.
    *   **Example 2 (Cross-Alphabet):** Translating from a Latin alphabet to a Greek alphabet, where the character vocabularies share almost no common symbols.
    *   **Example 3 (Heterogeneous Tokens):** Grapheme-to-phoneme conversion, where the input contains standard orthographic characters and the output contains phonetic transcription symbols.

## 1.2. Taxonomy of Seq2Seq Tasks

Seq2Seq tasks can be organized based on the granularity of their tokenization, which typically occurs at either the word (or subword) level or the character level.

### 1.2.1. Word-Level Tasks

Word-level tasks process input and output as sequences of full words or subword units. Below are the key word-level Seq2Seq tasks presented in NLP:

1.  **Neural Machine Translation (NMT):**
    *   **Description:** The process of automatically translating text from a source language to a target language.
    *   **Dynamics:** This is historically the most prominent and popular word-level Seq2Seq task. It requires learning complex cross-lingual grammatical mappings and handling differences in word order.

2.  **Abstractive Text Summarization:**
    *   **Description:** Condensing a longer document into a short, coherent summary that captures the main ideas.
    *   **Dynamics:** Unlike extractive summarization (which merely copies sentences from the source), abstractive summarization generates new sentences, paraphrasing the input text using a shared language vocabulary.

3.  **Free-Form Question Answering (QA):**
    *   **Description:** Generating natural language answers to user questions, potentially using an accompanying context document (such as a Wikipedia article).
    *   **Dynamics:** The input consists of the question sequence (and optional context), and the model must synthesize a coherent, free-form text response rather than simply extracting a span from the document.

4.  **Dialogue Generation:**
    *   **Description:** The foundational engine for chatbots and conversational agents.
    *   **Dynamics:** The input sequence is either the single immediate user utterance or a concatenated sequence representing the conversation history. The output sequence is the chatbot’s generated conversational response.

5.  **Style Transfer:**
    *   **Description:** Re-writing a sentence to change its stylistic properties while preserving its core semantic meaning.
    *   **Dynamics:** Examples include converting informal language to formal prose, changing the sentiment polarity of a sentence, or adapting modern text into Shakespearean English.

6.  **Grammatical Error Correction (GEC):**
    *   **Description:** Detecting and fixing grammatical, spelling, and stylistic errors in a text.
    *   **Dynamics:** The input is a grammatically flawed sentence, and the output is the corrected equivalent. This can be formulated at either the word/subword level or the character level.

### 1.2.2. Character-Level Tasks

Character-level tasks break words down into their individual letters or typographic symbols. These tasks are ideal when vocabulary out-of-vocabulary (OOV) rates are high, or when the task is inherently fine-grained and sub-word-based.

1.  **Morphological Inflection:**
    *   **Description:** Generating an inflected form of a target word starting from its lemma (dictionary/base form) and a set of morphological target features.
    *   **Example:** Given the base form token `walk` and the morphological feature `PST` (indicating past tense), the model generates the inflected form `walked`.
    *   **Dynamics:** Internally, the characters of the base word and features are serialized as an input sequence (e.g., `[w, a, l, k, <PST>]`), and the output is generated character-by-character (`[w, a, l, k, e, d]`).

2.  **Grapheme-to-Phoneme Conversion (G2P):**
    *   **Description:** Mapping orthographic characters (the spelling of a word) to symbols representing its phonetic pronunciation.
    *   **Example:** Converting the character sequence `[p, h, o, n, e]` to its phonetic representation `[f, oʊ, n]`.
    *   **Dynamics:** This task is a critical component of Text-to-Speech (TTS) pipelines, allowing computers to convert written text into pronounceable sounds.

3.  **Historical Text Normalization:**
    *   **Description:** Aligning historical variant spellings from old texts to their contemporary spelling equivalents.
    *   **Example:** Normalizing old English spellings (e.g., `[s, h, o, w, e]`) to modern spelling (`[s, h, o, w]`).
    *   **Dynamics:** This normalization reduces spelling variations in archival texts, preventing them from degrading the performance of downstream NLP systems (like search engines or modern taggers).
