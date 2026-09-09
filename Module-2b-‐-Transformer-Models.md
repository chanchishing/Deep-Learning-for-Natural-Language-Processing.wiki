# 1. The Transformer Architecture

## 1.1 Shortcomings of Recurrent Neural Networks (RNNs) & Motivation for Parallelization

Recurrent Neural Networks (RNNs) and their variants (such as LSTMs and GRUs) were long considered the dominant architectures for sequence-to-sequence tasks in Natural Language Processing (NLP). However, standard RNN architectures suffer from a fundamental architectural bottleneck: **sequential processing**.

In an RNN, when given an input sequence of vectors $(\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_T)$, the sequence of hidden states $(\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}_T)$ is computed step-by-step according to a recurrent transition function $f$:

$$\overrightarrow{h}_t = f(\overrightarrow{x}_t, \overrightarrow{h}_{t-1})$$

Examining this recurrence step-by-step reveals the sequential dependency structure:

$$\begin{alignat*}{4}
&& \overrightarrow{h}_1 &= f(\overrightarrow{x}_1, \overrightarrow{h}_0) && \text{Computed from initial state } \overrightarrow{h}_0 \text{ and input } \overrightarrow{x}_1 \\
&& \overrightarrow{h}_2 &= f(\overrightarrow{x}_2, \overrightarrow{h}_1) && \text{Requires completion of } \overrightarrow{h}_1 \\
&& \overrightarrow{h}_3 &= f(\overrightarrow{x}_3, \overrightarrow{h}_2) && \text{Requires completion of } \overrightarrow{h}_2 \\
&& \overrightarrow{h}_t &= f(\overrightarrow{x}_t, \overrightarrow{h}_{t-1}) && \text{Strict temporal dependency on } \overrightarrow{h}_{t-1}
\end{alignat*}$$

### The Core Bottleneck: Lack of Parallelization
Because the computation of state $\overrightarrow{h}_t$ explicitly requires the output vector of state $\overrightarrow{h}_{t-1}$, it is computationally impossible to calculate $\overrightarrow{h}_t$ in parallel before $\overrightarrow{h}_{t-1}$ finishes. This sequential constraint prevents modern hardware accelerators (such as GPUs and TPUs, which excel at massive matrix parallel operations) from being fully utilized across the sequence dimension during training.

### The Transformer Solution: Replacing Recurrence with Self-Attention
In 2017, Vaswani et al. introduced the **Transformer** architecture in the landmark paper *"Attention Is All You Need"*. The primary innovation of the Transformer is the complete elimination of recurrence and convolutions. Instead, the model relies entirely on **self-attention mechanisms** to model global dependencies between input tokens.

By dispensing with recurrence:
* Operations across all tokens in a sequence can be performed in parallel during training.
* Training time and computational throughput are significantly improved.
* Long-range dependencies can be captured in $O(1)$ operations rather than $O(T)$ sequential steps.

In benchmark evaluations on Machine Translation (WMT 2014 English-to-German and English-to-French), the Transformer achieved state-of-the-art results (28.4 BLEU on English-to-German, improving existing best ensemble results by over 2 BLEU) while requiring only 3.5 days of training on 8 GPUs—a small fraction of the training cost of contemporary RNN models.

## 1.2 High-Level Architecture & Overview Diagrams

The Transformer architecture is structured around an **Encoder-Decoder** framework. Below are the structural overview diagrams for both the Encoder and Decoder blocks.

### 1.2.1 Encoder Block Diagram
The Encoder takes the raw input sequence, adds positional information, and processes all tokens in parallel through Multi-Head Self-Attention and Feed-Forward networks.

```mermaid
graph TD
    subgraph Encoder Block
        E_In[Input Tokens X] --> E_PE[Positional Encoding]
        E_PE --> E_MHA[Encoder Multi-Head Self-Attention]
        E_MHA --> E_Add1[Add & Norm]
        E_Add1 --> E_FFN[Position-wise Feed-Forward Network]
        E_FFN --> E_Add2[Add & Norm]
        E_Add2 --> E_Out[Encoder Representation Z]
    end
```

### 1.2.2 Decoder Block Diagram
The Decoder generates output tokens autoregressively. It uses **Masked Multi-Head Attention** to prevent attending to future target tokens, and **Cross-Attention** to extract context from the Encoder's final representation $Z$.

```mermaid
graph TD
    subgraph Decoder Block
        D_In[Target Tokens Y] --> D_PE[Positional Encoding]
        D_PE --> D_MMHA[Masked Multi-Head Self-Attention]
        D_MMHA --> D_Add1[Add & Norm]
        
        E_Out[Encoder Output Z] -->|Keys K, Values V| D_Cross[Encoder-Decoder Cross-Attention]
        D_Add1 -->|Queries Q| D_Cross
        
        D_Cross --> D_Add2[Add & Norm]
        D_Add2 --> D_FFN[Position-wise Feed-Forward Network]
        D_FFN --> D_Add3[Add & Norm]
        D_Add3 --> D_Linear[Linear & Softmax Projection]
    end
```

## 1.3 Intuition of Attention & Multi-Head Mechanisms

Before diving into the matrix operations, it is helpful to establish physical and practical analogies for how Query-Key-Value (QKV) attention and Multi-Head Attention operate.

### 1.3.1 The Query-Key-Value (Q, K, V) Analogy: Digital Library Catalog

In traditional attention, scores were calculated directly between hidden states. In the Transformer, every token vector dynamically projects into three roles: a **Query** ($\overrightarrow{q}$), a **Key** ($\overrightarrow{k}$), and a **Value** ($\overrightarrow{v}$).

Consider searching for information in a digital library catalog:
1. **Query ($\overrightarrow{q}$)**: What you are looking for (e.g., typing `"books about space exploration"` into a search box).
2. **Key ($\overrightarrow{k}$)**: The catalog tags and metadata attached to every book in the library (e.g., `"NASA"`, `"astronomy"`, `"gardening"`).
3. **Value ($\overrightarrow{v}$)**: The actual full content inside each book.

**How Search Attention Operates:**
* The search engine compares your **Query** against every book's **Key**.
* Higher similarity yields higher relevance scores.
* The system normalizes these scores into probabilities (weights summing to $1.0$).
* Finally, it retrieves a weighted sum of the **Values** (contents of the books). Books with matching keys contribute heavily, while irrelevant books contribute near-zero content.

In neural language processing, this allows each word in a sentence to "ask" all other words for relevant contextual information.

### 1.3.2 Why Multi-Head Attention? The "Multiple Listeners" Analogy

Language features multiple overlapping relationships at the exact same time:
* **Syntactic Dependencies**: Matching subject to verb (e.g., `"car"` $\rightarrow$ `"crashed"`).
* **Descriptive Attributes**: Matching adjectives to nouns (e.g., `"red"` $\rightarrow$ `"car"`).
* **Coreference Resolution**: Linking pronouns back to antecedents (e.g., `"it"` $\rightarrow$ `"truck"`).

A single attention mechanism tends to average all these signals together or focus on only one dominant relationship.

**The "Multiple Listeners" Intuition:**
Instead of relying on one listener who tries to track everything, **Multi-Head Attention** assigns **$h$ distinct expert listeners** to hear the exact same sentence simultaneously:
* *Listener 1* focuses purely on grammar and subject-verb agreement.
* *Listener 2* focuses purely on descriptive adjectives and attributes.
* *Listener 3* focuses purely on temporal order and pronouns.

Each listener operates in a specialized lower-dimensional feature subspace. Afterwards, all $h$ insights are combined into a single unified representation.

## 1.4 Core Architectural Sub-Components

### 1.4.1 Positional Encodings
Since self-attention processes all tokens simultaneously without recurrent loops, the raw mechanism is permutation-invariant (it treats the input as an unordered bag of words). To preserve sentence word order, **positional encodings** $\overrightarrow{p}_i$ are added directly to token embeddings $\overrightarrow{x}_i$:

$$\overrightarrow{e}_i = \overrightarrow{x}_i + \overrightarrow{p}_i$$

This adds position-specific spatial coordinates to each token vector, enabling downstream attention layers to distinguish between "dog bites man" and "man bites dog".

### 1.4.2 Position-Wise Feed-Forward Networks (FFNs)
Each encoder and decoder block contains a fully connected position-wise feed-forward network applied to each token independently:

$$\text{FFN}(\overrightarrow{x}) = \max(0, \overrightarrow{x} W_1 + \overrightarrow{b}_1) W_2 + \overrightarrow{b}_2$$

### 1.4.3 Functional Attention Types Across the Architecture
1. **Encoder Self-Attention (Unconstrained)**: Every input token attends to all other input tokens across the full sentence length.
2. **Decoder Masked Self-Attention (Autoregressive)**: Applies a lower-triangular mask ($M_{i,j} = -\infty$ for $j > i$) so token $i$ cannot look ahead at future target tokens $j > i$.
3. **Encoder-Decoder Cross-Attention**: Decoder queries ($Q$) attend over Encoder keys ($K$) and values ($V$) to integrate source sentence context.



=====

# 1. The Transformer Architecture

## 1.1 Shortcomings of Recurrent Neural Networks (RNNs) & Motivation for Parallelization

Recurrent Neural Networks (RNNs) and their variants (such as LSTMs and GRUs) were long considered the dominant architectures for sequence-to-sequence tasks in Natural Language Processing (NLP). However, standard RNN architectures suffer from a fundamental architectural bottleneck: **sequential processing**.

In an RNN, when given an input sequence of vectors $(\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_T)$, the sequence of hidden states $(\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}_T)$ is computed step-by-step according to a recurrent transition function $f$:

$$\overrightarrow{h}_t = f(\overrightarrow{x}_t, \overrightarrow{h}_{t-1})$$

Examining this recurrence step-by-step reveals the sequential dependency structure:

$$\begin{alignat*}{4}
&& \overrightarrow{h}_1 &= f(\overrightarrow{x}_1, \overrightarrow{h}_0) && \text{Computed from initial state } \overrightarrow{h}_0 \text{ and input } \overrightarrow{x}_1 \\
&& \overrightarrow{h}_2 &= f(\overrightarrow{x}_2, \overrightarrow{h}_1) && \text{Requires completion of } \overrightarrow{h}_1 \\
&& \overrightarrow{h}_3 &= f(\overrightarrow{x}_3, \overrightarrow{h}_2) && \text{Requires completion of } \overrightarrow{h}_2 \\
&& \overrightarrow{h}_t &= f(\overrightarrow{x}_t, \overrightarrow{h}_{t-1}) && \text{Strict temporal dependency on } \overrightarrow{h}_{t-1}
\end{alignat*}$$

### The Core Bottleneck: Lack of Parallelization
Because the computation of state $\overrightarrow{h}\_t$ explicitly requires the output vector of state $\overrightarrow{h}_{t-1}$, it is computationally impossible to calculate $\overrightarrow{h}_t$ in parallel before $\overrightarrow{h}\_{t-1}$ finishes. This sequential constraint prevents modern hardware accelerators (such as GPUs and TPUs, which excel at massive matrix parallel operations) from being fully utilized across the sequence dimension during training.

### The Transformer Solution: Replacing Recurrence with Self-Attention
In 2017, Vaswani et al. introduced the **Transformer** architecture in the landmark paper *"Attention Is All You Need"*. The primary innovation of the Transformer is the complete elimination of recurrence and convolutions. Instead, the model relies entirely on **self-attention mechanisms** to model global dependencies between input tokens.

By dispensing with recurrence:
* Operations across all tokens in a sequence can be performed in parallel during training.
* Training time and computational throughput are significantly improved.
* Long-range dependencies can be captured efficiently across all input positions.

In benchmark evaluations on Machine Translation (WMT 2014 English-to-German and English-to-French), the Transformer achieved state-of-the-art results (28.4 BLEU on English-to-German, improving existing best ensemble results by over 2 BLEU) while requiring only 3.5 days of training on 8 GPUs—a small fraction of the training cost of contemporary models.

## 1.2 High-Level Architecture & Core Components

The Transformer architecture is structured around an **Encoder-Decoder** framework, augmented with key sub-components to handle positional ordering and non-linear representations.

### 1.2.1 Encoder-Decoder Framework

The Transformer maintains the traditional sequence-to-sequence Encoder-Decoder paradigm:

1. **Encoder (Left Stack)**:
   * Takes an input sequence of token embeddings $(\overrightarrow{x}_1, \dots, \overrightarrow{x}_N)$ and maps them into a continuous representation sequence $(\overrightarrow{z}_1, \dots, \overrightarrow{z}_N)$.
   * Consists of a stack of identical layers. Each layer contains two primary sub-layers:
     * A **Self-Attention** sub-layer (specifically Multi-Head Self-Attention).
     * A **Position-wise Feed-Forward Network (FFN)** sub-layer.

2. **Decoder (Right Stack)**:
   * Takes the continuous representation $(\overrightarrow{z}_1, \dots, \overrightarrow{z}_N)$ from the encoder and generates an output sequence of tokens $(\overrightarrow{y}_1, \dots, \overrightarrow{y}_M)$ autoregressively, one token at a time.
   * Consists of a stack of identical layers. Each layer contains three primary sub-layers:
     * A **Masked Self-Attention** sub-layer.
     * An **Encoder-Decoder Attention** (Cross-Attention) sub-layer, where queries come from the previous decoder layer, and keys and values come from the encoder output.
     * A **Position-wise Feed-Forward Network (FFN)** sub-layer.

### 1.2.2 Sub-components: Positional Encodings, Feed-Forward Networks, and Masked Attention

To operate without recurrent loops, the Transformer incorporates three essential structural sub-components:

#### 1. Positional Encodings
Because the self-attention mechanism processes all input tokens simultaneously, the architecture is inherently permutation-invariant. To preserve token order, **positional encodings** are injected into the model.

* A unique positional vector $\overrightarrow{p}_i$ is generated for each position index $i$ in the sequence.
* The positional encoding vector $\overrightarrow{p}_i$ has the same dimension $d_{\text{model}}$ as the token embedding $\overrightarrow{x}_i$.
* The model receives the combined input vector $\overrightarrow{e}_i$:

$$\overrightarrow{e}_i = \overrightarrow{x}_i + \overrightarrow{p}_i$$

* **Intuition**: Think of positional encodings as adding a timestamp or coordinate index directly into the feature vector of each word. This allows downstream attention layers to differentiate between identical words appearing at different positions in a sentence (e.g., "dog bites man" vs. "man bites dog").

#### 2. Position-wise Feed-Forward Networks (FFNs)
In addition to attention sub-layers, each block in the encoder and decoder contains a fully connected feed-forward network applied to each position separately and identically:

$$\overrightarrow{\text{FFN}}(\overrightarrow{x}) = \max\left(0, \overrightarrow{x} W_1 + \overrightarrow{b}_1\right) W_2 + \overrightarrow{b}_2$$

While the linear transformations are identical across different positions, they use separate parameters from layer to layer.

#### 3. Multi-Head Attention (Encoder)
In the encoder, **Multi-Head Self-Attention** allows every input token to simultaneously attend to every other token in the sequence without constraint. 

* Each position aggregates contextual information across the entire input sequence simultaneously.
* By using multiple attention "heads", the model projects input vectors into different representation sub-spaces, enabling it to focus on multiple relationships at once (e.g., grammatical dependencies in one head, semantic relationships in another).


#### 4. Masked Multi-Head Attention
In the decoder, self-attention must respect the autoregressive property during language generation (i.e., when predicting token $\overrightarrow{y}_t$, the model must not "look ahead" or attend to future tokens $\overrightarrow{y}\_{t+1}, \dots, \overrightarrow{y}_M$).

To enforce this constraint, **Masked Attention** applies an attention mask to set compatibility scores corresponding to illegal future positions to $-\infty$ prior to the softmax step:

$$\text{MaskedAttention}(\overrightarrow{q}, \overrightarrow{k}, \overrightarrow{v}) = \text{Softmax}\left(\dfrac{\overrightarrow{q} \cdot \overrightarrow{k}^T}{\sqrt{d_k}} + M\right) \overrightarrow{v}$$

where the mask score matrix element $M_{ij}$ is defined as:

$$M_{ij} = \begin{cases} 0 & \text{if } j \le i \\
                         \\
                         -\infty & \text{if } j > i \end{cases}$$

Since $\exp(-\infty) = 0$, masked future positions receive an attention weight of zero, ensuring that the prediction for position $i$ depends only on known outputs at positions less than or equal to $i$.



