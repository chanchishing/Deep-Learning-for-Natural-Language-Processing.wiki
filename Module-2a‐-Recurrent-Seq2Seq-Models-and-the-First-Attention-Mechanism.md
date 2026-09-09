# 1. Sequence-to-Sequence Tasks in NLP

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

# 2. Early Recurrent Sequence-to-Sequence Models

In 2014, Sutskever et al. introduced a breakthrough architecture that laid the foundation for modern Neural Machine Translation (NMT) and sequence-to-sequence (Seq2Seq) modeling. Prior to this work, machine translation was dominated by complex statistical systems with multiple separate components. The encoder-decoder framework demonstrated that a single neural network could be trained end-to-end to map a variable-length input sequence to a variable-length output sequence, outperforming contemporary baseline systems.

## 2.1. The Encoder-Decoder Architecture (Sutskever et al., 2014)

The core architecture consists of two distinct Recurrent Neural Networks (RNNs): an **Encoder** and a **Decoder**. 

### 2.1.1. The Encoder RNN: Compressing Input into a Vector Representation

The primary role of the Encoder is to read and comprehend the variable-length input sequence and compress its information into a fixed-size vector representation.

Let the input sequence of length $T_x$ be represented as:

$$\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_{T_x}$$

where each $\overrightarrow{x}_t \in \mathbb{R}^{d}$ is a continuous vector representing the embedding of the $t$-th input token.

The encoder RNN processes this sequence sequentially. At each time step $t \in \{1, 2, \dots, T_x\}$, the encoder updates its hidden state $\overrightarrow{h}_t$ based on the current input embedding $\overrightarrow{x}_t$ and the previous hidden state $\overrightarrow{h}\_{t-1}$:

$$\overrightarrow{h}_t = f_{\text{enc}}(\overrightarrow{h}_{t-1}, \overrightarrow{x}_t)$$

where $f_{\text{enc}}$ is the non-linear recurrent transition function (such as a standard RNN cell, a GRU, or an LSTM). 

For the LSTM architecture utilized in the original Sutskever et al. paper, the recurrence updates both a hidden state vector $\overrightarrow{h}_t$ and a cell state vector $\overrightarrow{c}_t$:

$$(\overrightarrow{h}_t, \overrightarrow{c}_t) = \text{LSTM}_{\text{enc}}(\overrightarrow{h}_{t-1}, \overrightarrow{c}_{t-1}, \overrightarrow{x}_t)$$

By the time the encoder reaches the end of the input sequence, the final hidden state $\overrightarrow{h}\_{T_x}$ (and cell state $\overrightarrow{c}\_{T_x}$) has theoretically accumulated information from all the preceding input tokens.

### 2.1.2. The Context/Bottleneck Vector and Decoder Initialization

Once the entire input sequence is processed, the final state of the encoder is extracted to form a single, fixed-size **context vector** (or **bottleneck vector**), denoted as $\overrightarrow{v}$:

$$\overrightarrow{v} = \overrightarrow{h}_{T_x}$$

For an LSTM encoder, the context is often represented by the concatenation or pairing of both final states:

$$\overrightarrow{v} = (\overrightarrow{h}_{T_x}, \overrightarrow{c}_{T_x})$$

This context vector $\overrightarrow{v}$ serves as the complete semantic representation of the source sentence. It is used to initialize the hidden states of the Decoder RNN, establishing the initial state $\overrightarrow{s}_0$ from which decoding begins:

$$\overrightarrow{s}_0 = \overrightarrow{h}_{T_x}$$

$$(\text{and } \overrightarrow{d}_0 = \overrightarrow{c}_{T_x} \text{ for LSTM decoders})$$

where $\overrightarrow{s}_0$ represents the initial decoder hidden state, and $\overrightarrow{d}_0$ represents the initial decoder cell state.

This creates a structural "bottleneck" because a source sentence of any length (e.g., 5 words or 50 words) must be compressed entirely into this single, fixed-size vector $\overrightarrow{v}$ before generation can begin.

### 2.1.3. The Role of the Decoder RNN as a Conditional Language Model

The Decoder is a generative language model, but unlike a standard language model that predicts text unconditionally, the decoder is *conditioned* on the context vector $\overrightarrow{v}$. It generates the target sequence token-by-token in an autoregressive fashion, meaning its own output from the previous step is fed as the input to the next step.

Let the target sequence of length $T_y$ be:

$$\overrightarrow{y}_1, \overrightarrow{y}_2, \dots, \overrightarrow{y}_{T_y}$$

At each decoding step $t' \in \{1, 2, \dots, T_y\}$, the decoder updates its hidden state $\overrightarrow{s}_{t'}$ using its previous hidden state $\overrightarrow{s}\_{t'-1}$ and the previous target token's embedding $\overrightarrow{y}\_{t'-1}$:

$$\overrightarrow{s}_{t'} = f_{\text{dec}}(\overrightarrow{s}\_{t'-1}, \overrightarrow{y}\_{t'-1})$$

The probability distribution of the next token $y_{t'}$ over the target vocabulary $V_{\text{dec}}$ is computed by projecting the decoder's hidden state $\overrightarrow{s}_{t'}$ through a linear layer and applying a softmax activation:

$$P(y_{t'} \mid y_1, y_2, \dots, y_{t'-1}, \overrightarrow{v}) = \text{softmax}(W \overrightarrow{s}_{t'} + \overrightarrow{b})$$

where $W \in \mathbb{R}^{|V_{\text{dec}}| \times d_{\text{dec}}}$ is the output weight matrix, and $\overrightarrow{b} \in \mathbb{R}^{|V_{\text{dec}}|}$ is the bias vector.

## 2.2. Key Architectural Innovations in Early NMT

Sutskever et al. (2014) introduced several critical design choices to make this architecture trainable and performant.

### 2.2.1. Input Sequence Reversal and Its Learning Dynamics

One of the most surprising and impactful findings in early NMT was that reversing the order of the source sequence drastically improved performance.

If the source sentence is $A \to B \to C$ and the target translation is $X \to Y \to Z$, the encoder is fed the inputs in reversed order: $C \to B \to A$. The decoder continues to generate the target sequence in the standard forward direction: $X \to Y \to Z$.

*   **Linguistic Intuition:** In many language pairs (such as French and English, which are structurally similar), the first word of the source sentence corresponds closely to the first word of the target sentence. 
*   **Mathematical/Optimization Benefit:** Under normal forward processing, the distance between the first input token $A$ and the first output token $X$ is equal to $T_x$ recurrent steps. In contrast, by reversing the input, the distance between $A$ and $X$ is reduced to just a few steps (the bottleneck transition). This introduces a "short-term dependency" at the beginning of the sequence. Because backpropagation through time (BPTT) gradients degrade over long time spans, establishing this highly reliable, short gradient path at the beginning makes it much easier for the LSTM to learn to establish the translation bridge. Once the model learns to align the beginning of the sentence, it finds it easier to translate the rest of the sequence.
*   **Empirical Impact:** Reversing the input sequence yielded a major jump in translation quality, increasing the BLEU score from $26.17$ to $30.59$.

### 2.2.2. Special Tokens: End-of-Sequence (EOS) and Start-of-Sequence (SOS)

Because the input and output lengths are variable and independent, the model needs explicit signaling mechanisms to start and stop processing:

*   **Start-of-Sequence (SOS/BOS):** A special token (such as `<SOS>`) is fed as the initial input to the decoder at step $t'=1$ to trigger the generation of the first word $y_1$.
*   **End-of-Sequence (EOS):** A special token (such as `<EOS>`) is appended to the end of the source sentence during encoding, signaling to the encoder that the input is complete. Crucially, the decoder is trained to emit `<EOS>` as its final token. During inference, when the decoder predicts `<EOS>` as the most probable token, the generation loop terminates.

### 2.2.3. Model Ensembles for Translation Improvement

An ensemble is a combination of multiple individual models trained independently. Sutskever et al. achieved their best results by ensembling multiple deep LSTMs (using 4 layers). At each decoding time step, the ensemble averages the predicted output probability distributions across all constituent models to select the final word. This smooths out individual model errors and increases translation stability and accuracy.

## 2.3. Decoding Strategies and Performance Evaluation

Generating the target sequence requires deciding how to select tokens from the predicted probability distributions at each step.

### 2.3.1. Greedy Search Decoding vs. Beam Search Decoding

Once the decoder outputs the conditional probability distribution at step $t'$, we must decode the vector into concrete words. There are two primary strategies for this:

#### Greedy Search Decoding
The simplest decoding strategy is to select the single word with the highest probability at each time step $t'$:

$$y_{t'} = \underset{w \in V_{\text{dec}}}{\text{argmax}}~P(w \mid y_1, y_2, \dots, y_{t'-1}, \overrightarrow{v})$$

*   **Limitation (The Local Heuristic):** Greedy search is a "greedy" heuristic. It makes local, short-sighted decisions. If the model chooses a sub-optimal word early on due to a temporary high probability, it is locked into that path because it cannot backtrack. The cumulative probability of the entire sequence might be extremely low, but greedy decoding will miss better global paths because it never explores alternative starting tokens.

#### Beam Search Decoding
Beam search is an optimization algorithm that maintains a fixed number $B$ of the most probable partial hypotheses (called the **beam width**) at each step. 

Let's derive the objective function that Beam Search is trying to maximize. Using the chain rule of probability, the cumulative probability of a target sequence $Y = (y_1, y_2, \dots, y\_{T_y})$ conditioned on the context $\overrightarrow{v}$ is:

$$\begin{alignat*}{4}
&&\log P(Y \mid \overrightarrow{v}) &= \log \prod\limits_{t=1}^{T_y} P(y_t \mid y_1, \dots, y_{t-1}, \overrightarrow{v}) && \\
&& &= \sum\limits_{t=1}^{T_y} \log P(y_t \mid y_1, \dots, y_{t-1}, \overrightarrow{v}) && \text{Since } \log(ab) = \log(a) + \log(b) \\
\end{alignat*}$$

The decoding process proceeds as follows:
1.  **At step 1:** The decoder predicts probabilities for the first token given `<SOS>`. Instead of keeping only the single best word, it selects the top $B$ words with the highest individual probabilities.
2.  **At step 2:** For each of the $B$ selected words, the model runs a decoder forward pass to predict the probabilities of the second token. It computes the cumulative log-probability for all $|V_{\text{dec}}| \times B$ possible combinations. It then keeps only the top $B$ sequences with the highest cumulative log-probability.
3.  **Iteration:** This process repeats at each step, maintaining exactly $B$ hypotheses.
4.  **Termination:** Hypotheses that generate `<EOS>` are set aside. The search terminates when all active hypotheses have emitted `<EOS>` or the maximum sequence length is reached. The sequence with the highest average log-probability is selected as the final translation.

By exploring multiple paths, beam search approximates the global maximum probability sequence without the intractable $O(|V_{\text{dec}}|^{T_y})$ computational complexity of exhaustive search.

### 2.3.2. Automatic Evaluation via the BLEU Metric

To evaluate translation models automatically, the NLP community relies on the **BLEU (Bilingual Evaluation Understudy)** metric. Evaluating translation manually is slow and expensive. BLEU compares the machine-generated translation against one or more human reference translations using the following components:

*   **Modified $n$-gram Precision:** Measures the fraction of $n$-grams (sequences of 1 to 4 words) in the generated translation that appear in the reference translation, capping counts to prevent the model from gaming the metric by repeating a single correct word multiple times.
*   **Brevity Penalty (BP):** Precision-based metrics favor short translations. To prevent the model from generating very short but highly precise translations (e.g., translating a 20-word sentence into a single highly confident word), a brevity penalty penalizes the score if the generated translation is shorter than the reference translation.

The BLEU score is a scalar value between $0$ and $100$ (or $0.0$ and $1.0$), where a higher score indicates closer correspondence to human translations.

## 2.4. The Informational Bottleneck Limit

Despite their success, early recurrent sequence-to-sequence models face a fundamental, structural limitation known as the **informational bottleneck**.

Forcing an entire source sentence—which could contain 40, 50, or more words—into a single, fixed-size context vector $\overrightarrow{v}$ represents a massive compression challenge. As the input sentence length grows, the fixed capacity of $\overrightarrow{v}$ is overwhelmed. The encoder is forced to overwrite and dilute information from the beginning of the sentence to store information from the end of the sentence. 

This results in an "amorphous embedding" or "bag of words" effect, where individual word details are mixed up and lost. In translation, there is usually a direct, structured alignment between source and target words. Compressing this alignment away makes translation exceedingly difficult for long sentences, setting the stage for the introduction of the **Attention Mechanism** to resolve this bottleneck.

# 3. Alignment in Machine Translation

## 3.1. Linguistic and Mathematical Concept of Alignment

### 3.1.1. Word Correspondence and Word Order Divergences

In natural language translation, human language displays structural patterns where words or multi-word phrases in a source sentence directly correspond to specific words or phrases in a target sentence. The systematic mapping between corresponding tokens across source and target languages is known as **alignment**.

Early neural machine translation (NMT) architectures processed input sequences by reading source words sequentially and encoding the entire sequence into a single context vector. However, natural languages exhibit distinct linguistic variations in vocabulary, syntax, and word order. To understand why a single static vector is insufficient, we analyze word correspondences and structural divergences through two cross-lingual case studies.

#### 3.1.1.1. Case Study 1: Direct Monotonic Correspondence (English to German)

Consider the English source sentence and its German translation:
* **English Source ($X$):** "I love you"
* **German Target ($Y$):** "Ich liebe dich"

Analyzing token correspondences reveals a monotonic, one-to-one mapping:
* The English pronoun "I" corresponds directly to the German pronoun "Ich".
* The English verb "love" corresponds directly to the German verb "liebe".
* The English object pronoun "you" corresponds directly to the German object pronoun "dich".

Mathematically, if we index the source tokens as $x_1, x_2, x_3$ and target tokens as $y_1, y_2, y_3$, the alignment function $a(j) = i$ maps each source position $j$ directly to target position $i = j$:
$$a(1) = 1, \quad a(2) = 2, \quad a(3) = 3$$

In this trivial case, word order is perfectly preserved across languages, and no syntactic reordering is required.

#### 3.1.1.2. Case Study 2: Syntactic Divergence and Reordering (English to Spanish)

Languages frequently differ in phrase structure and constituent order. Consider the English source sentence and its Spanish translation:
* **English Source ($X$):** "I like black cats"
* **Spanish Target ($Y$):** "Me gustan los gatos negros"

Analyzing this pair highlights two major linguistic divergences:
1. **Word Order Inversion (Adjective-Noun vs. Noun-Adjective):** In English, the modifying adjective "black" precedes the noun "cats". In Spanish, the noun "gatos" precedes the adjective "negros". Consequently, the word order shifts during translation.
2. **Determinant Insertion / Structural Expansion:** The single English noun "cats" translates into the Spanish nominal phrase "los gatos". Spanish requires the explicit plural masculine article "los", mapping a single English word to two Spanish words.

Mapping the individual word pairs:
* "I" $\rightarrow$ "Me"
* "like" $\rightarrow$ "gustan"
* "black" $\rightarrow$ "negros"
* "cats" $\rightarrow$ "los gatos"

Because the structural positioning changes and token counts expand, translation cannot be achieved by simple element-wise substitution along a single sequence direction.

### 3.1.2. Mapping Alignments

Alignment relationships between a source sequence $\overrightarrow{x} = (x_1, x_2, \dots, x_{T_x})$ of length $T_x$ and a target sequence $\overrightarrow{y} = (y_1, y_2, \dots, y_{T_y})$ of length $T_y$ can be formally categorized into four structural mapping types:

1. **One-to-One Alignment:** Each source token maps to exactly one target token, and vice versa ($x_j \leftrightarrow y_i$).
   * *Example:* English "I" $\leftrightarrow$ German "Ich".
2. **One-to-Many Alignment:** A single source token expands into multiple target tokens ($x_j \leftrightarrow \{y_{i_1}, y_{i_2}, \dots\}$).
   * *Example:* English "cats" $\leftrightarrow$ Spanish "los gatos".
3. **Many-to-One Alignment:** Multiple source tokens condense into a single target token ($\{x_{j_1}, x_{j_2}, \dots\} \leftrightarrow y_i$).
   * *Example:* English "turn off" $\leftrightarrow$ German "ausschalten".
4. **Many-to-Many Alignment:** A multi-word source phrase maps to a multi-word target phrase, often accompanied by non-local reordering ($\{x_{j_1}, \dots, x_{j_m}\} \leftrightarrow \{y_{i_1}, \dots, y_{i_n}\}$).
   * *Example:* Idiomatic expressions or complex noun phrases across languages with divergent word ordering.

Formally, an alignment vector $\overrightarrow{a} = (a_1, a_2, \dots, a_{T_y})$ assigns to each target position $i \in \{1, \dots, T_y\}$ a source position index $a_i \in \{1, \dots, T_x\}$. When explicit alignments are known, translating target token $y_i$ relies heavily on the aligned source token $x_{a_i}$.

However, this vector-based formulation suffers from a key mathematical limitation: because each element $a_i$ is restricted to a single scalar integer index ($a_i \in \{1, \dots, T_x\}$), an alignment vector can only naturally represent **One-to-One** and **One-to-Many** alignment structures. For One-to-Many mappings (a single source word generating multiple target words), multiple target indices $i_1, i_2$ can simply store the same source index ($a_{i_1} = a_{i_2} = j$). Conversely, it **cannot** represent **Many-to-One** alignments (where a single target token depends on multiple source tokens simultaneously, such as $y_i \leftrightarrow \{x_{j_1}, x_{j_2}\}$) or **Many-to-Many** phrase-level mappings, because a single target entry $a_i$ cannot simultaneously hold a set of multiple source indices. Capturing Many-to-One and Many-to-Many alignments requires extending from a 1D discrete index vector to a 2D alignment matrix or continuous soft attention weights (Section 4).


## 3.2. Statistical Machine Translation (SMT) Legacy

### 3.2.1. SMT Multi-Component Pipelines

Prior to the rise of deep learning and Neural Machine Translation (NMT) in the mid-2010s, the state-of-the-art paradigm in machine translation was **Statistical Machine Translation (SMT)** (dominant from the early 1990s to the early 2010s).

Unlike modern neural approaches that optimize a single unified network end-to-end, SMT systems relied on a modular pipeline governed by the **Noisy Channel Model**. Formally, given a target language sentence $\overrightarrow{y}$ and a source language sentence $\overrightarrow{x}$, the goal of SMT is to find the target sentence $\overrightarrow{y}^*$ that maximizes the conditional probability $P(\overrightarrow{y} \mid \overrightarrow{x})$:

$$\begin{alignat*}{4}
&& \overrightarrow{y}^* &= \underset{\overrightarrow{y}}{\text{argmax }} P(\overrightarrow{y} \mid \overrightarrow{x}) && \text{Bayes' Rule objective} \\
&& &= \underset{\overrightarrow{y}}{\text{argmax }} \dfrac{P(\overrightarrow{x} \mid \overrightarrow{y}) \cdot P(\overrightarrow{y})}{P(\overrightarrow{x})} && \text{Apply Bayes' Theorem} \\
&& &=  \underset{\overrightarrow{y}}{\text{argmax }} P(\overrightarrow{x} \mid \overrightarrow{y}) \cdot P(\overrightarrow{y}) && \because P(\overrightarrow{x}) \text{ is constant wrt } \overrightarrow{y}
\end{alignat*}$$

This mathematical formulation splits the translation task into separate, specialized statistical models:
1. **The Language Model $P(\overrightarrow{y})$:** Trained purely on target language text to ensure fluency and grammatical correctness of $\overrightarrow{y}$.
2. **The Translation Model $P(\overrightarrow{x} \mid \overrightarrow{y})$:** Ensures translation fidelity, measuring how accurately $\overrightarrow{y}$ conveys the meaning of $\overrightarrow{x}$.

Crucially, computing the translation probability $P(\overrightarrow{x} \mid \overrightarrow{y})$ in SMT required marginalizing over all possible explicit word alignments $\overrightarrow{a}$:

$$P(\overrightarrow{x} \mid \overrightarrow{y}) = \sum\limits_{\overrightarrow{a}} P(\overrightarrow{x}, \overrightarrow{a} \mid \overrightarrow{y})$$

SMT utilized dedicated **Alignment Models** (such as the IBM Models 1 through 5) to explicitly learn word-level and phrase-level translation tables and alignment probabilities. Alignment matrices were calculated using statistical algorithms like Expectation-Maximization (EM).

### 3.2.2. The Core Deficiency of Early NMT: Missing Explicit Alignment and "Bag-of-Words" Compression

Early Recurrent Neural Network (RNN) sequence-to-sequence models (e.g., Sutskever et al., 2014) replaced the complex multi-component SMT pipeline with a single end-to-end neural model. While this eliminated handcrafted feature engineering, early NMT introduced a fundamental structural defect: **the complete absence of an explicit alignment mechanism**.

In early encoder-decoder models:
1. The encoder RNN processes the source sequence $(x_1, x_2, \dots, x_{T_x})$ token-by-token, producing hidden states $(\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}\_{T_x})$.
2. The final hidden state $\overrightarrow{h}_{T_x}$ serves as the sole sentence embedding (context vector $\overrightarrow{c}$) that initializes the decoder RNN.

Because the fixed-length vector $\overrightarrow{c}$ must store the entire semantic content of the source sentence, all source token information becomes compressed and blended together into an amorphous vector representation. In practice, this compressed vector behaves similarly to a continuous "bag of words"—individual word identities, positional ordering, and token correspondences are blurred into a single vector space.

When generating a target word $y_i$ at decoding step $i$, the decoder RNN has access *only* to the static vector $\overrightarrow{c}$ and its own previous hidden state $\overrightarrow{s}_{i-1}$. It possesses no explicit lookup path to determine which specific source token $x_j$ corresponds to the target word $y_i$ currently being generated.

Forcing the neural network to memorize and retrieve exact word correspondences from a single blended vector makes translation extremely difficult, particularly as sentence length $T_x$ increases or when translating between language pairs with significant syntactic reordering (such as English and Spanish). 

This critical limitation motivated the central question in mid-2010s NLP research: **How can explicit, dynamic word alignment be integrated into end-to-end trainable neural sequence-to-sequence models?** Answering this question led directly to the development of the **Attention Mechanism**.

# 4. Sequence-to-Sequence Models with Attention

## 4.1. Core Intuition of the Attention Mechanism

### 4.1.1. Resolving the Bottleneck: Providing Direct Paths to All Encoder Hidden States

The fundamental limitation of early recurrent sequence-to-sequence (Seq2Seq) models lies in the informational bottleneck created by compressing a variable-length source sentence into a single, static hidden vector $\overrightarrow{c} = \overrightarrow{h}_{T_x}$. As input sequence length $T_x$ grows, forcing an encoder Recurrent Neural Network (RNN) to summarize all semantic, syntactic, and structural information into a fixed-size vector space degrades translation performance significantly.

The **Attention Mechanism**, introduced in the landmark paper by Bahdanau et al. (2015), directly resolves this bottleneck by shifting from a **static single-vector representation** to a **dynamic memory access scheme**. 

To understand the core intuition, consider how sequence labeling models operate compared to early sequence classification models:
* In sequence classification, an RNN reads a text sequence and uses only the final hidden state $\overrightarrow{h}_{T_x}$ to predict a single label.
* In sequence labeling, the model processes the entire sequence of hidden states $(\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}\_{T_x})$ to output a corresponding prediction at every time step.

Attention applies this sequence labeling concept to generative sequence-to-sequence architectures. Instead of discarding intermediate encoder hidden states and relying exclusively on $\overrightarrow{h}\_{T_x}$, the attention mechanism preserves the full sequence of encoder hidden states:

$$\mathcal{H} = \left( \overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}_{T_x} \right)$$

When the decoder generates a target word $y_i$ at time step $i$, it is provided with direct, unconstrained access to all encoder hidden states in $\mathcal{H}$. Rather than treating all source words equally or forcing the decoder to memorize long-range dependencies across dozens of recurrence steps, attention creates a flexible shortcut path between every decoder time step and every encoder position.

### 4.1.2. Attention as an End-to-End Trainable Alignment Component

In traditional Statistical Machine Translation (SMT), alignment between source and target words was achieved using separate, handcrafted statistical models (such as IBM Models 1–5) optimized via offline algorithms like Expectation-Maximization (EM). These SMT alignment pipelines were discrete, non-differentiable, and disconnected from the language generation module.

The attention mechanism reintroduces the concept of word alignment into Neural Machine Translation (NMT), but transforms it into a fully continuous, differentiable, and end-to-end trainable neural network layer.

Instead of selecting a single discrete source word index $a_i \in \{1, \dots, T_x\}$ (hard alignment), the attention layer computes a probability distribution over all source positions $j \in \{1, \dots, T_x\}$ (soft alignment). This soft probability distribution represents how much "attention" or relative weight the decoder should place on source token $x_j$ when generating target token $y_i$.

Because every mathematical step in the attention computation—including neural network scoring, exponentiation, and weighted summation—is continuously differentiable, the entire architecture (encoder, attention component, and decoder) can be trained jointly using backpropagation and gradient descent. The neural model automatically learns language-specific alignments directly from parallel text pairs without requiring manual annotation or external alignment dictionaries.

## 4.2. Bahdanau (Additive) Attention Architecture (Bahdanau et al., 2015)

### 4.2.1. Bidirectional Encoder Representations

To capture both left-to-right and right-to-left contextual information for every word in the source sentence, Bahdanau et al. (2015) employ a **Bidirectional Recurrent Neural Network** (typically utilizing Gated Recurrent Units, or GRUs) as the encoder.

A standard unidirectional RNN reads the source sequence $\overrightarrow{x} = (x_1, x_2, \dots, x\_{T_x})$ only in forward order, meaning that hidden state $\overrightarrow{h}_j$ contains information exclusively from preceding tokens $(x_1, \dots, x_j)$. However, in natural language translation, understanding the precise meaning or alignment of word $x_j$ frequently depends on downstream tokens $(x\_{j+1}, \dots, x\_{T_x})$.

o address this, the bidirectional encoder consists of two independent recurrent layers:
1. **Forward Encoder GRU:** Processes tokens from index $1$ to $T_x$, producing a sequence of forward hidden states:

   $$\left( \overrightarrow{h}\_{1^{\text{fwd}}}, \overrightarrow{h}\_{2^{\text{fwd}}}, \dots, \overrightarrow{h}\_{{T_x}^{\text{fwd}}} \right)$$


2. **Backward Encoder GRU:** Processes tokens in reverse order from index $T_x$ down to $1$, producing a sequence of backward hidden states:

   $$\left( \overrightarrow{h}\_{1^{\text{bwd}}}, \overrightarrow{h}\_{2^{\text{bwd}}}, \dots, \overrightarrow{h}\_{{T_x}^{\text{bwd}}} \right)$$


For each source word position $j \in \{1, \dots, T_x\}$, the forward state $\overrightarrow{h}_j^{\text{fwd}}$ (focusing on preceding context) and backward state $\overrightarrow{h}_j^{\text{bwd}}$ (focusing on succeeding context) are concatenated vector-wise to form the complete **annotation vector** $\overrightarrow{h}_j$:

$$\overrightarrow{h}_j = \begin{bmatrix} \overrightarrow{h}_j^{\text{fwd}} \\ \overrightarrow{h}_j^{\text{bwd}} \end{bmatrix}$$

If the forward and backward GRUs each have hidden dimension $D_{\text{enc}}$, the concatenated encoder hidden state $\overrightarrow{h}_j$ has dimension $2 \cdot D\_{\text{enc}}$. This annotation vector contains a rich, double-sided contextual summary centered specifically around source token $x_j$.

### 4.2.2. The Four-Step Context Vector Computation Process

At decoder decoding step $i \in \{1, \dots, T_y\}$, the decoder needs to produce target token $y_i$. To determine which parts of the source sentence are relevant at step $i$, the model utilizes the previous decoder hidden state $\overrightarrow{s}\_{i-1}$ as a search query against all source annotation vectors $(\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}\_{T_x})$.

The computation of the step-specific context vector $\overrightarrow{c}_i$ follows a four-step algorithmic pipeline.

#### 4.2.2.1. Step 1: Energy (Alignment Score) Computation via a Two-Layer Feedforward Network

To measure the degree of alignment between target position $i$ and source position $j$, the model computes a scalar **alignment score** (also called **energy**) $e_{i, j}$. 

Bahdanau et al. parameterize this scoring function using a small two-layer feedforward neural network (an additive attention mechanism) with a Non-linear Activation Function (ReLU or $\tanh$).

Mathematically, the input to the alignment model consists of the previous decoder hidden state $\overrightarrow{s}\_{i-1}$ (dimension $D\_{\text{dec}}$) and the source annotation vector $\overrightarrow{h}_j$ (dimension $2 \cdot D\_{\text{enc}}$). The computation proceeds through two neural layers:

1. **First Layer (Linear Transformation and Non-Linearity):** The decoder state $\overrightarrow{s}_{i-1}$ and source state $\overrightarrow{h}_j$ are transformed via weight matrices $\mathbf{W}_1$ and combined before applying a ReLU non-linear activation:

$$\overrightarrow{v}\_{i, j} = \text{ReLU}\left( \mathbf{W}_1 \cdot \begin{bmatrix} \overrightarrow{s}\_{i-1} \\
                                                                                       \overrightarrow{h}_j \end{bmatrix} \right)
$$

&emsp;&emsp;Alternatively, using separate projection weight matrices $\mathbf{W}_s$ and $\mathbf{W}_h$:

$$\overrightarrow{v}\_{i, j} = \text{ReLU}\left( \mathbf{W}_s \overrightarrow{s}_{i-1} + \mathbf{W}_h \overrightarrow{h}_j \right)$$

2. **Second Layer (Linear Projection to Scalar Energy):** The intermediate representation vector $\overrightarrow{v}\_{i, j}$ is projected into a single scalar value using weight vector $\overrightarrow{w}_2$:

$$e_{i, j} = \overrightarrow{w}\_2^T \overrightarrow{v}\_{i, j}$$

**Intuition:** Think of $\overrightarrow{s}\_{i-1}$ as a query asking _"I am looking for the source word that should be translated next"_, and $\overrightarrow{h}\_j$ as a candidate key/value containing source word $x_j$'s information. The feedforward network outputs a single numerical score $e_{i, j}$ quantifying how well key $\overrightarrow{h}_j$ matches query $\overrightarrow{s}\_{i-1}$.

#### 4.2.2.2. Step 2: Extracting Energy for All Hidden States

The model repeats Step 1 independently across every source position $j \in \{1, 2, \dots, T_x\}$, comparing the fixed decoder state $\overrightarrow{s}\_{i-1}$ against each encoder hidden state $\overrightarrow{h}_j$ in turn.

Collecting all scalar alignment scores yields an raw energy vector $\overrightarrow{e}_i$ of length $T_x$:
$$\overrightarrow{e}_i = \left( e\_{i, 1}, e\_{i, 2}, \dots, e\_{i, T_x} \right)$$

#### 4.2.2.3. Step 3: Softmax Normalization to Compute Attention Weights

Raw energy values $e_{i, j}$ are unconstrained real numbers ($e_{i, j} \in \mathbb{R}$) and cannot be directly interpreted as relative percentages. To turn these scores into a valid probability distribution, the model passes the energy vector $\overrightarrow{e}_i$ through a **Softmax function** across the source sequence length dimension $T_x$.

For each source position $j \in \{1, \dots, T_x\}$, the attention weight $\alpha_{i, j}$ is calculated as:

$$\alpha\_{i, j} = \dfrac{\exp(e\_{i, j})}{\sum\limits_{k=1}^{T_x} \exp(e\_{i, k})}$$

The normalized attention weights form a probability vector $\overrightarrow{\alpha}_i = (\alpha\_{i, 1}, \alpha\_{i, 2}, \dots, \alpha\_{i, T_x})$ possessing two essential mathematical properties:
1. **Non-Negativity:** $\alpha_{i, j} \ge 0$ for all $j \in \{1, \dots, T_x\}$.
2. **Sum to Unity:** $\sum\limits_{j=1}^{T_x} \alpha_{i, j} = 1$.

The scalar $\alpha_{i, j}$ measures the relative proportion of focus that the decoder should assign to source token $x_j$ when generating output token $y_i$.

#### 4.2.2.4. Step 4: Dynamically Weighted Sum for Context Vector

Having computed the relative attention weights $\alpha_{i, j}$, the final step constructs a target-tailored **context vector** $\overrightarrow{c}_i$. 

Instead of taking a simple average or using only the final state, the model computes a **dynamically weighted linear combination** (weighted sum) of all encoder annotation vectors $\overrightarrow{h}_j$:

$$\overrightarrow{c}_i = \sum\limits_{j=1}^{T_x} \alpha_{i, j} \cdot \overrightarrow{h}_j$$

Because $\overrightarrow{c}_i$ is computed at every decoder step $i$, the context vector changes dynamically throughout decoding:
* When translating the first word, $\overrightarrow{c}_1$ puts high weight on early source tokens.
* When translating later words, $\overrightarrow{c}_i$ shifts its attention weight weights $\alpha\_{i, j}$ to emphasize later or reordered source tokens.

## 4.3. Full Mathematical Derivation of Attention-Guided Seq2Seq

### 4.3.1. Unified Recurrent System of Equations

To see how encoder, attention, and decoder operate as a single unified system, we present the full sequence of mathematical operations executed during time step $i$ of the decoder forward pass.

Let $\overrightarrow{x} = (x_1, \dots, x_{T_x})$ be the input sentence, $\mathcal{H} = (\overrightarrow{h}_1, \dots, \overrightarrow{h}\_{T_x})$ be the bidirectional encoder hidden states, $\overrightarrow{s}\_{i-1}$ be the previous decoder hidden state, and $\overrightarrow{y}\_{i-1}$ be the token generated at the previous decoder step (or start-of-sequence token $\text{SOS}$ at $i=1$).

The complete mathematical derivation for step $i$ proceeds as follows:

$$\begin{alignat*}{4}
&& e_{i, j} &= \overrightarrow{w}_2^T \cdot \text{ReLU}\left( \mathbf{W}_s \overrightarrow{s}_{i-1} + \mathbf{W}_h \overrightarrow{h}_j \right) && \text{1. Calculate alignment energy score for position } j \\
&& \alpha_{i, j} &= \dfrac{\exp(e_{i, j})}{\sum\limits_{k=1}^{T_x} \exp(e\_{i, k})} && \text{2. Apply Softmax over source length } T_x \\
&& \overrightarrow{c}_i &= \sum\limits_{j=1}^{T_x} \alpha_{i, j} \cdot \overrightarrow{h}_j && \text{3. Compute dynamic context vector as weighted sum} \\
&& \overrightarrow{s}_i &= f_{\text{decoder}}\left( \overrightarrow{s}_{i-1}, \begin{bmatrix} \overrightarrow{y}_{i-1} \\ \overrightarrow{c}_i \end{bmatrix} \right) && \text{4. Update decoder GRU state with input token and context} \\
&& P(y_i \mid y_{<i}, \overrightarrow{x}) &= \text{Softmax}\left( \mathbf{W}_o \cdot g\left( \overrightarrow{s}_i, \overrightarrow{y}_{i-1}, \overrightarrow{c}_i \right) \right) && \text{5. Predict target vocabulary probability distribution}
\end{alignat*}$$

Where:
* $f_{\text{decoder}}$ represents the non-linear recurrent state transition function (e.g., GRU cell update).
* $g$ represents an output projection layer combining current decoder state $\overrightarrow{s}_i$, previous output $\overrightarrow{y}\_{i-1}$, and current context $\overrightarrow{c}_i$.
* $\mathbf{W}_o$ projects the combined hidden representation into a logit vector of dimension $|V\_{\text{target}}|$, followed by a Softmax to produce word probabilities.

## 4.4. PyTorch Paradigm and Implementation Mechanics

### 4.4.1. Tensor Shape Tracking

In PyTorch, neural network operations are executed in parallel across mini-batches of data. To avoid dimensional mismatch errors, tracking tensor shapes across batch, sequence, and feature dimensions is critical when implementing attention layers.

Let:
* $B$: Batch size (number of parallel sentences).
* $T_x$: Source sequence length (padded to uniform length within batch).
* $T_y$: Target sequence length.
* $D_{\text{enc}}$: Hidden dimension of unidirectional encoder (so $2 \cdot D_{\text{enc}}$ for bidirectional).
* $D_{\text{dec}}$: Hidden dimension of decoder RNN.

The table below outlines the primary tensors and their corresponding dimensions in PyTorch:

| Tensor Name | Description | PyTorch Tensor Shape |
| :--- | :--- | :--- |
| `encoder_outputs` | All encoder hidden states $\mathcal{H}$ | `(B, T_x, 2 * D_enc)` |
| `decoder_hidden` | Decoder hidden state $\overrightarrow{s}_{i-1}$ | `(B, 1, D_dec)` |
| `energy` | Raw alignment scores $e_{i, j}$ | `(B, T_x, 1)` or `(B, T_x)` |
| `attn_weights` | Softmax normalized weights $\alpha_{i, j}$ | `(B, 1, T_x)` |
| `context` | Dynamic context vector $\overrightarrow{c}_i$ | `(B, 1, 2 * D_enc)` |
| `decoder_input` | Embedded previous token $y_{i-1}$ | `(B, 1, D_embed)` |

### 4.4.2. Conceptual Design of the Multi-Step Decoder Forward Pass with Attention

Building an attention-guided Seq2Seq model in PyTorch involves a two-part architecture: an `EncoderRNN` module and an `AttentionDecoderRNN` module.

#### 4.4.2.1. The Attention Layer Block

In PyTorch, the Bahdanau additive attention layer takes `decoder_hidden` ($B, 1, D_{\text{dec}}$) and `encoder_outputs` ($B, T_x, 2 \cdot D_{\text{enc}}$) as inputs:

```mermaid
graph TD
    subgraph Inputs
        A["Decoder Hidden State s_(i-1)<br/>(B, 1, D_dec)"]
        B["Encoder Outputs H<br/>(B, T_x, 2*D_enc)"]
    end

    subgraph Linear Projections
        C["Linear W_s"]
        D["Linear W_h"]
    end

    A --> C
    B --> D

    C -->|"query (B, 1, A)"| E["Broadcast Add (+) & ReLU"]
    D -->|"keys (B, T_x, A)"| E

    E -->|"energy_intermediate (B, T_x, A)"| F["Linear w_2"]
    F -->|"scalar energy (B, T_x, 1)"| G["Softmax (dim=1)"]

    G -->|"Attention Weights α_i<br/>(B, 1, T_x)"| H["Batch Matrix Mult (bmm)"]
    B -->|"Encoder Outputs H<br/>(B, T_x, 2*D_enc)"| H

    subgraph Outputs
        H --> I["Context Vector c_i<br/>(B, 1, 2*D_enc)"]
        G --> J["Attention Weights α_i<br/>(B, 1, T_x)"]
    end

    style A fill:#e1f5fe,stroke:#0288d1
    style B fill:#e1f5fe,stroke:#0288d1
    style I fill:#e8f5e9,stroke:#388e3c
    style J fill:#e8f5e9,stroke:#388e3c
```

```python
import torch
import torch.nn as nn

class BahdanauAttention(nn.Module):
    def __init__(self, dec_dim, enc_dim, attn_dim):
        super(BahdanauAttention, self).__init__()
        # Linear transformations for query (decoder hidden) and key (encoder states)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        # Vector w_2 projecting non-linear output to scalar energy
        self.w_2 = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden shape: (B, 1, dec_dim)
        # encoder_outputs shape: (B, T_x, enc_dim)
        
        # Step 1: Project decoder hidden state and broadcast across T_x sequence length
        query = self.W_s(decoder_hidden)          # Shape: (B, 1, attn_dim)
        keys = self.W_h(encoder_outputs)          # Shape: (B, T_x, attn_dim)
        
        # Additive combination with ReLU activation
        # PyTorch automatically broadcasts (B, 1, attn_dim) across T_x in (B, T_x, attn_dim)
        energy_intermediate = torch.relu(query + keys) # Shape: (B, T_x, attn_dim)
        
        # Step 2: Compute scalar energy scores
        energy = self.w_2(energy_intermediate)   # Shape: (B, T_x, 1)
        
        # Step 3: Apply Softmax across source sequence dimension (dim=1)
        # Squeeze last dimension to get shape (B, T_x)
        attn_weights = torch.softmax(energy.squeeze(-1), dim=1) # Shape: (B, T_x)
        
        # Reshape attn_weights to (B, 1, T_x) for batch matrix multiplication
        attn_weights_expanded = attn_weights.unsqueeze(1) # Shape: (B, 1, T_x)
        
        # Step 4: Batch Matrix Multiplication (bmm) to compute weighted context vector
        # (B, 1, T_x) x (B, T_x, enc_dim) -> (B, 1, enc_dim)
        context = torch.bmm(attn_weights_expanded, encoder_outputs) # Shape: (B, 1, enc_dim)
        
        return context, attn_weights
```

#### 4.4.2.2. The Autoregressive Decoder Loop

Because the context vector $\overrightarrow{c}_i$ depends on the previous decoder state $\overrightarrow{s}\_{i-1}$, decoding cannot be parallelized across the target sequence dimension $T_y$ during inference. Instead, PyTorch executes a `for` loop over time steps $i = 1, 2, \dots, T_y$:

```mermaid
graph TD
    subgraph Step Inputs
        Y["Input Token y_(i-1)<br/>(B, 1)"]
        S_prev["Prev Decoder State s_(i-1)<br/>(B, 1, D_dec)"]
        H_enc["Encoder Outputs H<br/>(B, T_x, 2*D_enc)"]
    end

    Y -->|"Embedding"| EMB["Embedded Token E(y_(i-1))<br/>(B, 1, D_emb)"]

    S_prev --> ATTN["BahdanauAttention Block"]
    H_enc --> ATTN

    ATTN -->|"Context Vector c_i (B, 1, 2*D_enc)"| CAT1["Concat [embedded, context]"]
    EMB --> CAT1

    CAT1 -->|"gru_input (B, 1, D_emb + 2*D_enc)"| GRU["Decoder GRU Cell"]
    S_prev --> GRU

    GRU -->|"Updated State s_i (B, 1, D_dec)"| CAT2["Concat [s_i, embedded, context]"]
    EMB --> CAT2
    ATTN --> CAT2

    CAT2 -->|"combined tensor"| OUT["Linear Output Layer W_out"]
    OUT --> LOGITS["Vocabulary Logits<br/>(B, 1, Vocab_Size)"]

    subgraph Step Outputs
        LOGITS
        GRU --> S_next["New Decoder State s_i<br/>(B, 1, D_dec)"]
        ATTN --> ALPHA["Attention Weights α_i<br/>(B, 1, T_x)"]
    end

    style Y fill:#e1f5fe,stroke:#0288d1
    style S_prev fill:#e1f5fe,stroke:#0288d1
    style H_enc fill:#e1f5fe,stroke:#0288d1
    style LOGITS fill:#e8f5e9,stroke:#388e3c
    style S_next fill:#e8f5e9,stroke:#388e3c
    style ALPHA fill:#e8f5e9,stroke:#388e3c
```



```python
class AttentionDecoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, dec_dim, enc_dim, attn_dim):
        super(AttentionDecoderRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(dec_dim, enc_dim, attn_dim)
        # GRU input consists of concatenated embedding and context vector
        self.gru = nn.GRU(embed_dim + enc_dim, dec_dim, batch_first=True)
        # Linear layer projecting concatenated (state, context) to vocabulary logits
        self.out = nn.Linear(dec_dim + embed_dim + enc_dim, vocab_size)

    def forward_step(self, input_token, decoder_hidden, encoder_outputs):
        # input_token shape: (B, 1)
        embedded = self.embedding(input_token) # Shape: (B, 1, embed_dim)
        
        # Compute dynamic context vector and attention weights for current step
        context, attn_weights = self.attention(decoder_hidden, encoder_outputs)
        
        # Concatenate embedded token and context vector as input to GRU cell
        gru_input = torch.cat((embedded, context), dim=2) # Shape: (B, 1, embed_dim + enc_dim)
        
        # Update decoder GRU hidden state
        output, decoder_hidden = self.gru(gru_input, decoder_hidden)
        
        # Combine decoder output, embedded input, and context vector for final projection
        combined = torch.cat((output, embedded, context), dim=2)
        logits = self.out(combined) # Shape: (B, 1, vocab_size)
        
        return logits, decoder_hidden, attn_weights
```

During training, this `forward_step` is called sequentially inside a loop over $T_y$ time steps, passing ground-truth previous tokens (Teacher Forcing) or predicted tokens to generate the full sequence of translation logits.
