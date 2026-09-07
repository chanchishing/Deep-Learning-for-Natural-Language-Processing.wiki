# Module 1b: Recurrent Neural Networks

## 1: Sentence Embeddings with Recurrent Neural Networks

### 1.1. Limitations of Word Embedding Summation
In early Natural Language Processing models (as discussed in Module 1a), a common baseline method for creating a sentence-level representation was to sum or average the individual word embeddings of all tokens in the sentence. While this approach is computationally cheap and often out-performs other simple baselines (like weighted sums), it has a critical structural flaw: it completely ignores **word order**. 

From an algebraic perspective, addition is commutative:

$$\begin{alignat*}{4}
&&\overrightarrow{v}_{\text{word A}} + \overrightarrow{v}_{\text{word B}} &= \overrightarrow{v}_{\text{word B}} + \overrightarrow{v}_{\text{word A}} && \text{Commutative Property}
\end{alignat*}$$

This commutativity leads directly to the **Word-Order Blindness Problem**. For example, consider the following two sentences:
1. *"The cat chases the mouse."*
2. *"The mouse chases the cat."*

These two sentences express completely opposite semantic relationships. However, because they consist of the exact same set of words, summing their word vectors results in **identical sentence embeddings**. The network is therefore unable to distinguish between the subject (the active agent) and the object (the recipient of the action). To capture the syntactic structure and meaning of language, we need a model that processes tokens sequentially.

### 1.2. Core Architecture of Vanilla RNNs
Recurrent Neural Networks (RNNs) solve the word-order blindness problem by processing sentences step-by-step (sequentially). Unlike standard Feedforward Neural Networks that accept all inputs simultaneously, an RNN processes one input element $\overrightarrow{x}_t$ at a time.

#### 1.2.1. The Recurrence Relation & Hidden States
At each time step $t$, the RNN maintains a hidden state vector $\overrightarrow{h}_t$. This hidden state acts as a **running memory** or history buffer, summarizing all the input tokens seen from the start of the sequence up to step $t$. 

The transition from the previous hidden state $\overrightarrow{h}_{t-1}$ to the new hidden state $\overrightarrow{h}_t$ is governed by a recurrence relation:
- **Input**: The word embedding at the current step, $\overrightarrow{x}_t$.
- **Previous State**: The summary of the historical sequence context, $\overrightarrow{h}_{t-1}$.
- **Output (New State)**: The updated history representation, $\overrightarrow{h}_t$.

#### 1.2.2. Parameter Sharing across Arbitrary Sequence Lengths
A powerful feature of the RNN architecture is **parameter sharing**. The weight matrices used to calculate the hidden state transition are *identical* at every single time step $t$. 
- **Intuition**: Think of this as a `for`-loop in programming, where the same update function is applied to each element of a list sequentially:
  ```python
  hidden_state = h0
  for x in sequence:
      hidden_state = update_function(x, hidden_state, weights)
  ```
Because the weight matrices are shared across time steps, **the number of trainable parameters in an RNN is independent of the input sequence length**. This allows the model to process arbitrarily long sentences without scaling the parameter size, resolving the fixed-input limitation of standard feedforward networks.

### 1.3. Mathematical Formulations
Let $\overrightarrow{x}_t \in \mathbb{R}^{d}$ represent the $d$-dimensional input word embedding at time step $t$, and let $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ represent the $d_h$-dimensional hidden state vector. 

The standard hidden state update formula is defined as:

$$\overrightarrow{h}_t = g(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t)$$

Where:
- $W_x \in \mathbb{R}^{d_h \times d}$ is the weight matrix transforming the input embedding $\overrightarrow{x}_t$.
- $W_h \in \mathbb{R}^{d_h \times d_h}$ is the recurrent weight matrix transforming the previous hidden state $\overrightarrow{h}_{t-1}$.
- $g$ is a non-linear activation function, typically $\text{ReLU}$ or $\tanh$.
- $\overrightarrow{h}_0 \in \mathbb{R}^{d_h}$ is the **initial hidden state**. Since there is no prior token at step $t=1$, this vector must be provided to bootstrap the recurrence. It can be initialized as a vector of zeros, randomly generated, or learned from auxiliary data sources.

**(Note: Bias terms $\overrightarrow{b}$ are omitted in these mathematical formulas for clarity, but in practice, bias vectors are added to the linear transformations).**

#### 1.3.1. Generating the Sentence Embedding
For a sentence of length $T$ (containing tokens $\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_T$), the final hidden state $\overrightarrow{h}_T$ acts as the summary representation of the entire sequence, representing our **sentence embedding**. 

This single vector $\overrightarrow{h}_T$ can then be passed to downstream classification layers (e.g., a Feedforward Neural Network followed by a Softmax layer) to perform tasks such as sentiment analysis:
$$\overrightarrow{y} = \text{Softmax}(W_y \overrightarrow{h}_T + \overrightarrow{b}_y)$$

### 1.4. Step-by-Step Manual Trace (Toy Example)
To understand the precise arithmetic running inside an RNN, we trace the calculations for a one-word sentence: `"hello"`. 
Following common NLP preprocessing, we wrap the sentence with start-of-sequence ($\langle s \rangle$) and end-of-sequence ($\langle /s \rangle$) tokens to mark sequence boundaries. This results in three sequential inputs:

$$\overrightarrow{x}_1 = \text{emb}(\langle s \rangle), \quad \overrightarrow{x}_2 = \text{emb}(\text{"hello"}), \quad \overrightarrow{x}_3 = \text{emb}(\langle /s \rangle)$$

#### 1.4.1. Network Parameters & Setup
We define a toy RNN with an input dimension $d = 3$ and a hidden dimension $d_h = 1$. There are no bias terms. The activation function $g$ is the Rectified Linear Unit ($\text{ReLU}$), defined as $\text{ReLU}(z) = \max(0, z)$.

The given parameters and embeddings are:
- **Input Embeddings**:

$$\text{emb}(\text{"hello"}) = \begin{bmatrix} 1 \\
                                               1 \\
                                               3
                               \end{bmatrix}, \quad \text{emb}(\langle s \rangle) = \begin{bmatrix} 3 \\
                                                                                                    2 \\
                                                                                                    1 
                                                                                    \end{bmatrix}, \quad \text{emb}(\langle /s \rangle) = \begin{bmatrix} 
2 \\
1 \\
1 \end{bmatrix}$$

- **Initial Hidden State**:

$$\overrightarrow{h}_0 = \begin{bmatrix} 1 \end{bmatrix}$$

- **Weight Matrices**:

$$W_x = \begin{bmatrix} 1 & 5 & 3 
        \end{bmatrix}, \quad W_h = \begin{bmatrix} 7 \end{bmatrix}$$

#### 1.4.2. Sequential Trace Calculations

##### Step 1: Processing the Start-of-Sequence Token ($\langle s \rangle$)
We compute the first hidden state $\overrightarrow{h}_1$ using the input $\overrightarrow{x}_1 = \text{emb}(\langle s \rangle)$ and the initial state $\overrightarrow{h}_0$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_1 &= \text{ReLU}\left(W_h \overrightarrow{h}_0 + W_x \text{emb}(\langle s \rangle)\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 1 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 3 \\
                2 \\
                1 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 1 \cdot 3 + 5 \cdot 2 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 3 + 10 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 16 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 23 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 23 \end{bmatrix} && \because 23 > 0 \implies \text{ReLU}(23) = 23
\end{alignat*}$$

##### Step 2: Processing the Word Token (`"hello"`)
Next, we feed the calculated hidden state $\overrightarrow{h}_1 =$ and the current token embedding $\overrightarrow{x}_2 = \text{emb}(\text{"hello"})$ into the recurrence formula to obtain $\overrightarrow{h}_2$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_2 &= \text{ReLU}\left(W_h \overrightarrow{h}_1 + W_x \text{emb}(\text{"hello"})\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 23 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 1 \\
                1 \\
                3 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 1 \cdot 1 + 5 \cdot 1 + 3 \cdot 3 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 1 + 5 + 9 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 15 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 176 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 176 \end{bmatrix} && \because 176 > 0 \implies \text{ReLU}(176) = 176
\end{alignat*}$$

##### Step 3: Processing the End-of-Sequence Token ($\langle /s \rangle$)
Finally, we compute the final hidden state $\overrightarrow{h}_3$ using the previous hidden state $\overrightarrow{h}_2 =$ and the end-of-sequence token embedding $\overrightarrow{x}_3 = \text{emb}(\langle /s \rangle)$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_3 &= \text{ReLU}\left(W_h \overrightarrow{h}_2 + W_x \text{emb}(\langle /s \rangle)\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 176 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                1 \\
                1 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 1 \cdot 2 + 5 \cdot 1 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 2 + 5 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 10 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1242 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 1242 \end{bmatrix} && \because 1242 > 0 \implies \text{ReLU}(1242) = 1242
\end{alignat*}$$

## 2: Sequence Labelling with Recurrent Neural Networks

### 2.1. Introduction to NLP Sequence Labelling
While some Natural Language Processing (NLP) tasks (like sentiment analysis or document classification) require compressing an entire sentence into a single summary vector, many other fundamental tasks require making predictions at the level of individual words. This is known as **sequence labelling**. 

#### 2.1.1. Definition and Representative Tasks
In a sequence labelling task, given an input sequence of tokens, the objective is to assign a specific category or class label to **every single token** in that sequence. The length of the output sequence of labels is exactly equal to the length of the input sequence of tokens.

A classic and representative example of sequence labelling is **Part-of-Speech (POS) Tagging**. The goal is to determine the grammatical category (noun, verb, adjective, etc.) of each word in a sentence based on both its definition and its context. For example, consider the following sentence:

$$\text{"the cat sat on the mat"}$$

Running POS tagging on this sentence maps each token to a corresponding grammatical category:
- **the** $\rightarrow$ Determiner ($\text{DET}$)
- **cat** $\rightarrow$ Noun ($\text{NOUN}$)
- **sat** $\rightarrow$ Verb ($\text{VERB}$)
- **on** $\rightarrow$ Preposition ($\text{ADP}$)
- **the** $\rightarrow$ Determiner ($\text{DET}$)
- **mat** $\rightarrow$ Noun ($\text{NOUN}$)

Other sequence labelling tasks in NLP include Named Entity Recognition (NER), where the system identifies proper names, locations, and organizations, and chunking (shallow parsing).

### 2.2. Structural Paradigm: Classification vs. Labelling
When adapting a Recurrent Neural Network (RNN) from a sequence classification paradigm to a sequence labelling paradigm, we shift from using only the final hidden state to utilizing the entire sequence of hidden states.

#### 2.2.1. Utilizing All Intermediate Hidden States
- **Sequence Classification**: We run the RNN over all input tokens, let the historical memory accumulate, and utilize *only* the final hidden state $\overrightarrow{h}_T$ (which represents the sentence embedding) to feed into a classifier.
- **Sequence Labelling**: We utilize **every intermediate hidden state** $\overrightarrow{h}_t$ (for $t = 1, 2, \dots, T$) generated during the recurrence. Each individual hidden state $\overrightarrow{h}_t$ serves as the contextual representation of the token at step $t$ and is fed directly into a token-level classification layer to produce a label prediction $\overrightarrow{y}_t$.

$$\begin{alignat*}{4}
&&\text{Input Token Sequence: } \quad && \overrightarrow{x}_1, \quad \overrightarrow{x}_2, \quad \dots, \quad \overrightarrow{x}_T && \\
&&\text{Recurrent Hidden States: } \quad && \overrightarrow{h}_1, \quad \overrightarrow{h}_2, \quad \dots, \quad \overrightarrow{h}_T && \\
&&\text{Token-Level Predictions: } \quad && \overrightarrow{y}_1, \quad \overrightarrow{y}_2, \quad \dots, \quad \overrightarrow{y}_T &&
\end{alignat*}$$

- **The Initial Hidden State Exception**: The initial hidden state $\overrightarrow{h}_0$ is a crucial exception. Because $\overrightarrow{h}_0$ is provided *before* the first token is processed to bootstrap the recurrence, it does not correspond to any actual input element. Therefore, **we do not classify $\overrightarrow{h}_0$ and do not generate a prediction for it**.

### 2.3. Mathematical Representation of Output Layers
To perform classification on each hidden state, we project the hidden state vector $\overrightarrow{h}_t$ to the label space and apply an activation function.

#### 2.3.1. Linear Projection & Activation Functions
At each time step $t$, the hidden state vector $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ is mapped to a prediction vector $\overrightarrow{y}_t$ using a shared weight matrix $W_y$ and bias vector $\overrightarrow{b}_y$.

For a **binary classification** task (where we want to predict a probability between 0 and 1 for each token), we use the **Sigmoid** activation function ($\sigma$):

$$\overrightarrow{y}_t = \sigma(W_y \overrightarrow{h}_t + \overrightarrow{b}_y) = \dfrac{1}{1 + e^{-(W_y \overrightarrow{h}_t + \overrightarrow{b}_y)}}$$

For a **multi-class classification** task (such as predicting one of many POS tags), we project the hidden state to a vector of size equal to the number of classes, representing raw logits, and normalize them using the **Softmax** activation function:

$$\overrightarrow{y}_t = \text{Softmax}(W_y \overrightarrow{h}_t + \overrightarrow{b}_y)$$

The $i$-th element of the output distribution is computed as:

$$\left(\overrightarrow{y}_t\right)_i = \dfrac{e^{\left(W_y \overrightarrow{h}_t + \overrightarrow{b}_y\right)_i}}{\sum\limits_{j=1}^{C} e^{\left(W_y \overrightarrow{h}_t + \overrightarrow{b}_y\right)_j}}$$

Where $C$ is the total number of target classes. Because $W_y$ and $\overrightarrow{b}_y$ are identical across all steps $t$, we share the output projection parameters across the entire sequence.

### 2.4. Step-by-Step Sequence Labelling Trace
We trace the exact computational steps of an RNN performing sequence labelling on a two-word sentence: `"good morning"`.

#### 2.4.1. Setup and Toy Parameters
- **Vocabulary and Input Embeddings**:

$$\text{emb}(\text{"good"}) = \begin{bmatrix} 2 \\
                                              5 \\
                                              1 \end{bmatrix}, \quad \text{emb}(\text{"morning"}) = \begin{bmatrix} 2 \\
                                                                                                                    1 \\
                                                                                                                    1 \end{bmatrix}$$

- **Sequence Preprocessing**: In this sequence labelling example, we do *not* append start-of-sequence or end-of-sequence tokens. Thus, the sequence contains exactly two inputs:

$$\overrightarrow{x}_1 = \text{emb}(\text{"good"}), \quad \overrightarrow{x}_2 = \text{emb}(\text{"morning"})$$

- **Initial Hidden State**:

$$\overrightarrow{h}_0 = \begin{bmatrix} 2 \end{bmatrix}$$

- **Network Weights (without bias terms)**:

$$W_x = \begin{bmatrix} 3 & 1 & 3 \end{bmatrix}, \quad W_h = \begin{bmatrix} 5 \end{bmatrix}, \quad W_y = \begin{bmatrix} 7 \end{bmatrix}$$

- **Activation Functions**: We use the Rectified Linear Unit ($\text{ReLU}$) for the hidden state recurrence and the $\text{Sigmoid}$ function ($\sigma$) for the output classification layer.

#### 2.4.2. Recurrence and Prediction Calculations

##### Step 1: Processing the word "good" ($t = 1$)
First, we compute the hidden state $\overrightarrow{h}_1$ using the input embedding $\overrightarrow{x}_1 = \text{emb}(\text{"good"})$ and the initial state $\overrightarrow{h}_0$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_1 &= \text{ReLU}\left(W_h \overrightarrow{h}_0 + W_x \overrightarrow{x}_1\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 5 \end{bmatrix} \begin{bmatrix} 2 \end{bmatrix} + \begin{bmatrix} 3 & 1 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                5 \\
                1 \end{bmatrix} \right) \quad && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 3 \cdot 2 + 1 \cdot 5 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 6 + 5 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 14 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 24 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 24 \end{bmatrix} && \because 24 > 0 \implies \text{ReLU}(24) = 24
\end{alignat*}$$

Now, we compute the output prediction $y_1$ by projecting the hidden state $\overrightarrow{h}_1$ using our classification weights $W_y$:

$$\begin{alignat*}{4}
&&\text{y}_1 &= \sigma\left(W_y \overrightarrow{h}_1\right) && \text{Sigmoid classification formula} \\
&&&= \sigma\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 24 \end{bmatrix} \right) && \text{Substitute parameters} \\
&&&= \sigma(168) && \text{Multiply scalar projections} \\
&&&= \dfrac{1}{1 + e^{-168}} && \text{Definition of Sigmoid} \\
&&&\approx 1.00 && \text{Calculate numerical value}
\end{alignat*}$$

Since the probability $y_1 \approx 1.00$ is greater than the decision threshold of $0.5$, we assign the class label **$1$** to the token `"good"`.

##### Step 2: Processing the word "morning" ($t = 2$)
Next, we feed the calculated hidden state $\overrightarrow{h}_1 =$ and the input embedding $\overrightarrow{x}_2 = \text{emb}(\text{"morning"})$ into the recurrence formula to obtain the second hidden state $\overrightarrow{h}_2$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_2 &= \text{ReLU}\left(W_h \overrightarrow{h}_1 + W_x \overrightarrow{x}_2\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 5 \end{bmatrix} \begin{bmatrix} 24 \end{bmatrix} + \begin{bmatrix} 3 & 1 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                1 \\
                1 \end{bmatrix} \right) \quad && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 3 \cdot 2 + 1 \cdot 1 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 6 + 1 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 10 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 130 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 130 \end{bmatrix} && \because 130 > 0 \implies \text{ReLU}(130) = 130
\end{alignat*}$$

Now, we compute the output prediction $y_2$ by projecting the hidden state $\overrightarrow{h}_2$ using our classification weights $W_y$:

$$\begin{alignat*}{4}
&&\text{y}_2 &= \sigma\left(W_y \overrightarrow{h}_2\right) && \text{Sigmoid classification formula} \\
&&&= \sigma\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 130 \end{bmatrix} \right) && \text{Substitute parameters} \\
&&&= \sigma(910) && \text{Multiply scalar projections} \\
&&&= \dfrac{1}{1 + e^{-910}} && \text{Definition of Sigmoid} \\
&&&\approx 1.00 && \text{Calculate numerical value}
\end{alignat*}$$

Since the probability $y_2 \approx 1.00$ is greater than the decision threshold of $0.5$, we assign the class label **$1$** to the token `"morning"`.

This completes the manual trace of our sequence labelling network. The final sequence of predicted labels is $[1, 1]$.

## Section 3: Mathematical Foundations & Hands-on Math Verification

### 3.1. Formal Vector-Matrix Recurrence Notation
To transition from the basic scalar-like formulations to a mathematically robust framework, we formalize the recurrent update of a Recurrent Neural Network (RNN) using rigorous vector-matrix notation. This formalization represents how neural network layers process arbitrary inputs and maintain temporal context over time steps.

Let:
- $\overrightarrow{x}_t \in \mathbb{R}^{d}$ be the $d$-dimensional input column vector at time step $t$.
- $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ be the $d_h$-dimensional hidden state column vector at time step $t$.
- $\overrightarrow{b}_h \in \mathbb{R}^{d_h}$ be the $d_h$-dimensional hidden state bias column vector.
- $W_x \in \mathbb{R}^{d_h \times d}$ be the weight matrix transforming the current input vector $\overrightarrow{x}_t$.
- $W_h \in \mathbb{R}^{d_h \times d_h}$ be the recurrent weight matrix transforming the previous hidden state vector $\overrightarrow{h}_{t-1}$.

The complete, formal vector-matrix recurrence relation is defined as:

$$\overrightarrow{h}_t = g\left(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t + \overrightarrow{b}_h\right)$$

Where $g: \mathbb{R}^{d_h} \to \mathbb{R}^{d_h}$ is a non-linear activation function (such as $\text{ReLU}$ or $\tanh$) applied element-wise to the pre-activation vector.

#### 3.1.1. Dimensional Compatibility Verification (The "Shape Check")
For the addition inside the non-linear activation function to be mathematically valid, every term must resolve to the identical dimension of $\mathbb{R}^{d_h \times 1}$. We verify this compatibility below:
- **Recurrent Transition Term ($W_h \overrightarrow{h}_{t-1}$)**:
  $$\text{Dimension of } W_h \overrightarrow{h}_{t-1} = (d_h \times d_h) \times (d_h \times 1) = (d_h \times 1)$$
- **Input Projection Term ($W_x \overrightarrow{x}_t$)**:
  $$\text{Dimension of } W_x \overrightarrow{x}_t = (d_h \times d) \times (d \times 1) = (d_h \times 1)$$
- **Bias Term ($\overrightarrow{b}_h$)**:
  $$\text{Dimension of } \overrightarrow{b}_h = (d_h \times 1)$$

Since all three terms have dimensions of $(d_h \times 1)$, we can sum them linearly. The element-wise activation function $g$ preserves these dimensions, producing a new hidden state $\overrightarrow{h}_t$ of size $(d_h \times 1)$.

#### 3.1.2. Underlying Mathematical Intuitions
As a computer scientist, you can think of the linear terms in this recurrence relation as performing two complementary operations:
1. **The Input Projection ($W_x \overrightarrow{x}_t$)**: This acts as an encoding step. It takes the raw, $d$-dimensional embedding of the current word and maps (projects) it into the $d_h$-dimensional hidden state space. It aligns the features of the new word with the features of the history.
2. **The Recurrent History Preservation ($W_h \overrightarrow{h}_{t-1}$)**: This acts as a transformation of memory. It takes the summary of everything the network has seen so far (stored in $\overrightarrow{h}_{t-1}$) and rotates/scales it in the hidden state space to prepare it for integration with the new token.

The vector addition $\left(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t\right)$ is a **linear superposition** of the past and the present. The non-linear activation function $g$ is crucial; without it, the network would collapse into a single giant linear transformation over time, destroying its ability to represent complex hierarchical structures like natural language syntax.