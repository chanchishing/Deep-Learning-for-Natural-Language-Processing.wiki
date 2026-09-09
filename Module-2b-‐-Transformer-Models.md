# 1. The Transformer Architecture: Overview and Motivation

## 1.1 Shortcomings of Recurrent Neural Networks (RNNs)

### 1.1.1 Sequential Processing Bottleneck
In Recurrent Neural Networks (RNNs), LSTMs, and GRUs, sequence processing is inherently sequential. To compute the hidden state representation $\overrightarrow{h}_t$ at temporal step $t$, the network requires both the current input vector $\overrightarrow{x}_t$ and the preceding hidden state $\overrightarrow{h}_{t-1}$:

$$\overrightarrow{h}_t = f(\overrightarrow{x}_t, \overrightarrow{h}\_{t-1})$$

Because $\overrightarrow{h}_t$ depends directly on $\overrightarrow{h}\_{t-1}$, computation at time step $t$ cannot commence until time step $t-1$ has fully completed.

### 1.1.2 Impediment to Parallelization and Computational Efficiency
This strict sequential dependency creates a computational bottleneck during GPU hardware acceleration. Modern accelerators (such as GPUs) achieve efficiency by executing thousands of matrix operations concurrently. However, the step-by-step nature of recurrence forces execution across time steps to be strictly serialized across sequence length $T$. Consequently, training time scales linearly with sequence length $T$, severely limiting the feasibility of training on long text sequences or massive datasets.

## 1.2 The Transformer Framework ("Attention Is All You Need")

### 1.2.1 Core Philosophy: Dispensing with Recurrence in Favor of Self-Attention
Introduced by Vaswani et al. (2017) in the seminal paper *"Attention Is All You Need"*, the Transformer architecture eliminates recurrence and convolutions entirely. Instead, it relies exclusively on **self-attention mechanisms** to compute direct representations between all pairs of positions in a sequence regardless of their temporal distance. By replacing sequential recurrence with parallelizable matrix operations, the Transformer drastically accelerates training and inference while capturing long-range dependencies effectively.

### 1.2.2 High-Level Encoder-Decoder Architecture Pipeline
The Transformer follows an **Encoder-Decoder** structure:
* **Encoder Stack:** Processes the input sequence of representations into continuous contextual embeddings.
* **Decoder Stack:** Generates the target output sequence autoregressively, consuming both the target prefix and the encoder's contextual output representations.

Below is the top-to-bottom structural workflow of the Encoder-Decoder pipeline:

```mermaid
graph TD
    subgraph Encoder ["Encoder Stack"]
        Inp["Input Tokens"] --> InpEmb["Input Embeddings"]
        InpEmb --> PosEncEnc["Add Positional Encoding"]
        PosEncEnc --> EncSA["Multi-Head Self-Attention"]
        EncSA --> EncAdd1["Add & Norm"]
        EncAdd1 --> EncFFN["Position-wise Feed-Forward Network"]
        EncFFN --> EncAdd2["Add & Norm"]
    end

    subgraph Decoder ["Decoder Stack"]
        Outp["Target Tokens (Shifted Right)"] --> OutEmb["Output Embeddings"]
        OutEmb --> PosEncDec["Add Positional Encoding"]
        PosEncDec --> DecMSA["Masked Multi-Head Self-Attention"]
        DecMSA --> DecAdd1["Add & Norm"]
        DecAdd1 --> DecCA["Multi-Head Cross-Attention"]
        DecAdd2 --> DecFFN["Position-wise Feed-Forward Network"]
        DecFFN --> DecAdd3["Add & Norm"]
    end

    EncAdd2 -- "Keys (K) & Values (V)" --> DecCA
    DecCA --> DecAdd2
    DecAdd3 --> Linear["Linear Layer"]
    Linear --> Softmax["Softmax Layer"]
    Softmax --> OutProbs["Output Probabilities"]
```

## 1.3 Key Architectural Building Blocks

### 1.3.1 Positional Encodings
Because self-attention processes tokens simultaneously as a set without inherent positional awareness, positional encodings $\overrightarrow{PE}_{(pos)}$ are added directly to token embeddings to inject word order information:

$$\overrightarrow{PE}_{(pos, 2i)} = \sin\left(\dfrac{pos}{10000^{\dfrac{2i}{d_{model}}}}\right)$$

$$\overrightarrow{PE}_{(pos, 2i+1)} = \cos\left(\dfrac{pos}{10000^{\dfrac{2i}{d_{model}}}}\right)$$

where $pos$ is the position in the sequence, $i$ is the dimension index, and $d_{model}$ is the overall embedding dimension.

### 1.3.2 Position-wise Feed-Forward Networks (FFN)
Each encoder and decoder block includes a position-wise fully connected feed-forward network, applied to each token position identically and independently. It consists of two linear transformations with a ReLU activation function in between:

$$\text{FFN}(\overrightarrow{x}) = \max\left(0, \overrightarrow{x} W_1 + \overrightarrow{b}_1\right) W_2 + \overrightarrow{b}_2$$

### 1.3.3 Intuition of Attention Mechanics
To understand how self-attention operates before examining its formal mathematical derivations, it is helpful to conceptualize its core roles and structural necessity.

#### 1.3.3.1 Intuition of Queries ($Q$), Keys ($K$), and Values ($V$)
The attention mechanism models information retrieval using a database or library catalog search analogy:
* **Query Vector ($\overrightarrow{q}$ / Matrix $Q$):** Represents the specific topic, search constraint, or feature that a given token is currently looking for.
* **Key Vector ($\overrightarrow{k}$ / Matrix $K$):** Represents the catalog indexing label, tags, or description of what information a token holds.
* **Value Vector ($\overrightarrow{v}$ / Matrix $V$):** Represents the actual contextual information payload that a token delivers if its Key matches the Query.

The compatibility (similarity score) between Query $\overrightarrow{q}$ and Key $\overrightarrow{k}$ determines how much weight (attention) is assigned to the corresponding Value $\overrightarrow{v}$.

#### 1.3.3.2 Why Multi-Head Attention Is Needed
If a network relied on a single attention mechanism (a single head), it would produce only one set of attention weights per token. This forces the model to average out competing linguistic relationships into a single representation vector:
* A single word may have multiple simultaneous relationships: syntactic dependencies (subject-verb agreement), semantic coreference ("it" pointing to "the dog"), and local positional context.
* **Multi-Head Attention** projects Queries, Keys, and Values into $h$ distinct lower-dimensional linear subspaces ($h$ "heads").
* Each head calculates attention independently in parallel, allowing head $1$ to focus on syntactic structure, head $2$ on long-range coreference, head $3$ on modifier relations, etc.
* The individual head outputs are then concatenated and linearly transformed, capturing richer, multifaceted representations without increasing total computational cost.

### 1.3.4 Attention Mechanics Across the Pipeline
Multi-head attention functions in three distinct structural positions across the Transformer architecture:

#### 1.3.4.1 Encoder Self-Attention
In the encoder self-attention layer, queries ($Q$), keys ($K$), and values ($V$) all come from the output of the preceding encoder layer. Every token position in the encoder can attend to all other token positions in the input sequence.

#### 1.3.4.2 Decoder Masked Self-Attention
In the decoder self-attention layer, queries, keys, and values originate from the output of the preceding decoder layer. Masking is applied to prevent attending to future tokens (tokens to the right of the current position), ensuring autoregressive generation behavior during both training and inference.

#### 1.3.4.3 Encoder-Decoder Cross-Attention
In encoder-decoder cross-attention, queries ($Q$) come from the preceding decoder layer, while keys ($K$) and values ($V$) come from the final output of the encoder stack. This allows every target position in the decoder to attend across all input positions in the source sequence.
