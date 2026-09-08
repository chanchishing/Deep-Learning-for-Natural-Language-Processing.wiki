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
