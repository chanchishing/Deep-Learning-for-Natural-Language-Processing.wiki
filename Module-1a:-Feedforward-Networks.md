# Module 1a: Feedforward Networks

## 1. The Perceptron

### 1.1 Biological Inspiration vs. Artificial Realities

#### 1.1.1 Biological Terminology
In discussions about artificial neural networks, analogies are frequently drawn to the **human brain**, which functions as the biological inspiration for these models. In biological systems, the nervous system contains on average **86 billion neurons**. To understand the origins of neural network terminology, several key biological components are defined:
* **Neurons**: Biological information messengers that transmit data using **electrical and chemical signals** between various regions of the brain, the spinal cord, and the rest of the body.
* **Synapses (Synaptic Connections)**: Specialized junctions through which neurons communicate. A single biological neuron can possess anywhere from a **few connections to hundreds of thousands of synaptic connections**.
* **Electrical Signals**: The action potentials sent out by neurons to propagate messages through the nervous system.
* **Axons**: Thin, specialized fibers that extend from a neuron and act as cables, connecting neurons together to make communication possible.

#### 1.1.2 The Artificial Departure
Despite using biological terminology, it is critical to emphasize that **artificial neural networks (ANNs)** do not look or function like their biological counterparts. Artificial neurons are **mathematical abstractions**. They lack the chemical complexity, metabolic constraints, and temporal-spiking dynamics of biological cells. They are simplified, deterministic computational units designed to learn mathematical mapping functions rather than replicate organic intelligence.

### 1.2 Introduction to Neural Networks in Deep Learning

#### 1.2.1 Core Tasks
In the context of modern machine learning and deep learning, neural networks are flexible frameworks applied to two fundamental categories of tasks:
* **Classification**: Predicting discrete, categorical class labels for multidimensional data points.
* **Regression**: Predicting continuous numerical values.

#### 1.2.2 The Feature Engineering Advantage
Traditional machine learning algorithms—such as **Naive Bayes** or **Logistic Regression**—rely heavily on human-designed representations. They require **manual feature engineering**, meaning practitioners must spend significant time and domain expertise determining which specific attributes, n-grams, or properties of the raw data are important for a task.

In contrast, **deep learning neural networks eliminate the need for manual feature engineering**. During the iterative process of **training**, the network automatically learns which parts and features of the raw input data are important for making accurate predictions. By extracting representation layers autonomously, neural networks save significant engineering time and often discover complex, highly predictive features that a human expert might overlook.

#### 1.2.3 Applications of Deep Learning in NLP
Neural networks play a vital and dominant role in almost all contemporary **Natural Language Processing (NLP)** pipelines. These applications can be organized into three structural tasks:

##### 1.2.3.1 Sequence-Level Tasks
These tasks require processing an entire text sequence to assign a single global label:
* **Sentiment Analysis**: Determining whether a text segment (e.g., a review or tweet) expresses a positive, negative, or neutral sentiment.
* **Natural Language Inference (NLI)**: Determining the logical relationship (entailment, contradiction, or neutral) between a premise sentence and a hypothesis sentence.

##### 1.2.3.2 Sequence Labeling Tasks
These tasks require assigning a classification label to every individual token within a sequence:
* **Part-of-Speech (POS) Tagging**: Labeling each word with its corresponding grammatical category (noun, verb, adjective, etc.).
* **Named Entity Recognition (NER)**: Identifying and classifying key entities (such as people, organizations, and locations) within text.

##### 1.2.3.3 Sequence Generation Tasks
These tasks involve generating a sequence of text based on an input:
* **Machine Translation**: Translating a sequence of text from a source language to a target language.
* **Language Modeling**: Predicting the next word in a sequence given its history. This has become the standard foundational **pre-training task** for modern large language models.

##### 1.2.3.4 Low-Resource NLP Exception
While deep learning models are incredibly powerful, there is a key exception where non-neural methods remain highly competitive: **low-resource languages**. In scenarios where there are very small amounts of training data, training deep neural networks can be highly unstable and prone to severe overfitting. For these low-resource languages, traditional statistical machine learning techniques remain valuable and robust alternatives.

### 1.3 The Perceptron Model and Mathematical Formulation

#### 1.3.1 Definition
The **perceptron** is the absolute fundamental building block of artificial neural networks, representing a **single artificial neuron**. Mathematically, it operates as a **linear classifier with a binary output**. Structurally, it is highly similar to a linear regression model but incorporates a step activation function to map inputs to binary categories.

#### 1.3.2 The Pre-Activation Equation
To compute the perceptron's output, we assume our input is an $n$-dimensional vector $\overrightarrow{x}$ consisting of $n$ individual real numbers:

$$\overrightarrow{x} = \begin{bmatrix} x_1 \\
                                       x_2 \\
                                       \dots \\
                                       x_n 
                        \end{bmatrix}$$

Each input dimension $x_i$ is connected to the neuron by an individual weight $w_i$, representing the strength of that connection. Collectively, these weights form a weight vector $\overrightarrow{w}$ of dimension $n$. The neuron also possesses a scalar **bias term** $b$, which shifts the decision boundary away from the origin. 

The **pre-activation value** $Z$ represents the weighted sum of the inputs plus the bias term. It is formulated mathematically as:

$$Z = b + \sum\limits_{i=1}^{n} w_i x_i$$

Using linear algebra, this can be written compactly as the dot product between the weight vector and the input vector, plus the bias:

$$Z = \overrightarrow{w} \cdot \overrightarrow{x} + b$$

* **Geometric Intuition**: Geometrically, the equation $Z = \overrightarrow{w} \cdot \overrightarrow{x} + b = 0$ defines an $(n-1)$-dimensional **hyperplane** (a flat decision boundary, such as a straight line in 2D or a plane in 3D) that splits the input space into two halves. The weight vector $\overrightarrow{w}$ is perpendicular to this hyperplane, determining its orientation, while the bias $b$ determines the perpendicular distance of the hyperplane from the origin.

#### 1.3.3 Step Activation Function
To produce a binary output, the real-valued pre-activation $Z$ is passed through a **step activation function** (threshold gating mechanism). The final binary prediction $Y \in \{0, 1\}$ is defined as:

$$
Y = \begin{cases} 1 & \text{if } Z > 0 \\
                  \\
                  0 & \text{if } Z \le 0 
\end{cases}
$$

The perceptron predicts class $1$ if the input vector lies on one side of the hyperplane ($Z > 0$) and class $0$ if it lies on the other side or directly on the boundary ($Z \le 0$).

### 1.4 Hands-on Pre-activation Calculation

#### 1.4.1 Step-by-Step Worked Numerical Example
Let us trace the computational flow of a 5-dimensional perceptron.

**Given Model Parameters**:

* Weight Vector: 

$$\overrightarrow{w} = \begin{bmatrix} 
                      0.1 \\
                      0.5 \\
                      1.4 \\
                      0.3 \\
                     -0.2 
                      \end{bmatrix}
$$ 

* Scalar Bias: $b = 1.0$

**Given Input Vector**:

* 

$$\overrightarrow{x} = \begin{bmatrix} 0.1 \\
                                       -0.1 \\
                                        0.2 \\
                                        1.5 \\
                                        1.0 
                        \end{bmatrix}
$$ 

To find the final binary output $Y$, we calculate the pre-activation $Z$ using the standard multi-line LaTeX alignment format:

$$\begin{alignat*}{4}
&& Z &= b + \sum\limits_{i=1}^{5} w_i x_i && \text{Definition of Perceptron pre-activation} \\
&& &= 1.0 + \left( w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + w_5 x_5 \right) && \text{Expand summation over 5 dimensions} \\
&& &= 1.0 + \left( 0.1 \cdot 0.1 + 0.5 \cdot (-0.1) + 1.4 \cdot 0.2 + 0.3 \cdot 1.5 + (-0.2) \cdot 1.0 \right) && \text{Substitute given parameter and input values} \\
&& &= 1.0 + \left( 0.01 - 0.05 + 0.28 + 0.45 - 0.20 \right) && \text{Compute scalar products for each dimension} \\
&& &= 1.0 + 0.49 && \text{Sum the computed product terms} \\
&& &= 1.49 && \text{Add bias term to obtain the pre-activation value}
\end{alignat*}$$

Now, we apply the threshold step activation function to determine the binary classification:

$$\begin{alignat*}{4}
&& Y &= \begin{cases} 1 & \text{if } Z > 0 \\
                      \\
                      0 & \text{if } Z \le 0 
        \end{cases} && \text{Apply step activation function gating} \\
&& &= 1 && \because Z = 1.49 > 0
\end{alignat*}$$

Since the pre-activation value $Z = 1.49$ is strictly greater than zero, the perceptron classifies this 5-dimensional input vector into **class 1**.

## 2. The XOR Problem and Linear Non-Separability

### 2.1 Boolean Logical Functions as Perceptrons

#### 2.1.1 The AND Operator

##### 2.1.1.1 Mathematical Formulation
To implement the boolean **AND** operator as a perceptron, we assume two binary inputs $x_1, x_2 \in \{0, 1\}$. The AND function outputs $Y = 1$ if and only if both inputs are $1$, and $Y = 0$ otherwise. Using the step activation function of the perceptron ($Y = 1$ if $Z > 0$ and $Y = 0$ if $Z \le 0$), we can formulate a system of four linear inequalities based on the truth table:
* For $(x_1=0, x_2=0)$: The desired output is $Y=0 \implies Z = w_1(0) + w_2(0) + b \le 0 \implies b \le 0$.
* For $(x_1=1, x_2=0)$: The desired output is $Y=0 \implies Z = w_1(1) + w_2(0) + b \le 0 \implies w_1 + b \le 0$.
* For $(x_1=0, x_2=1)$: The desired output is $Y=0 \implies Z = w_1(0) + w_2(1) + b \le 0 \implies w_2 + b \le 0$.
* For $(x_1=1, x_2=1)$: The desired output is $Y=1 \implies Z = w_1(1) + w_2(1) + b > 0 \implies w_1 + w_2 + b > 0$.

##### 2.1.1.2 Geometric Parameter Solution
The system of four inequalities has multiple possible parameter solutions. One valid combination of weights and bias is:
$$w_1 = 1, \quad w_2 = 1, \quad b = -1.0$$

We can verify this solution mathematically:
* For $(0,0)$: $Z = (1)(0) + (1)(0) - 1.0 = -1.0 \le 0 \implies Y = 0$ (Correct)
* For $(1,0)$: $Z = (1)(1) + (1)(0) - 1.0 = 0.0 \le 0 \implies Y = 0$ (Correct)
* For $(0,1)$: $Z = (1)(0) + (1)(1) - 1.0 = 0.0 \le 0 \implies Y = 0$ (Correct)
* For $(1,1)$: $Z = (1)(1) + (1)(1) - 1.0 = 1.0 > 0 \implies Y = 1$ (Correct)

Another valid solution is $w_1 = 1, w_2 = 1, b = -1.5$, which results in $Z = -1.5 \le 0$ for $(0,0)$, $Z = -0.5 \le 0$ for $(1,0)$ and $(0,1)$, and $Z = 0.5 > 0$ for $(1,1)$. Because there are infinite valid boundaries that can separate these classes, there are infinitely many perceptrons that implement the AND function.

#### 2.1.2 The OR Operator

##### 2.1.2.1 Mathematical Formulation
To implement the boolean **OR** operator, we use the same two binary inputs $x_1, x_2 \in \{0, 1\}$. The OR function outputs $Y = 1$ if at least one input is $1$, and $Y = 0$ only if both inputs are $0$. This results in the following system of linear inequalities:
* For $(x_1=0, x_2=0)$: The desired output is $Y=0 \implies Z = b \le 0$.
* For $(x_1=1, x_2=0)$: The desired output is $Y=1 \implies Z = w_1 + b > 0$.
* For $(x_1=0, x_2=1)$: The desired output is $Y=1 \implies Z = w_2 + b > 0$.
* For $(x_1=1, x_2=1)$: The desired output is $Y=1 \implies Z = w_1 + w_2 + b > 0$.

##### 2.1.2.2 Geometric Parameter Solution
A valid parameter solution for logical OR is:
$$w_1 = 1, \quad w_2 = 1, \quad b = 0$$

Verifying this solution:
* For $(0,0)$: $Z = (1)(0) + (1)(0) + 0 = 0 \le 0 \implies Y = 0$ (Correct)
* For $(1,0)$: $Z = (1)(1) + (1)(0) + 0 = 1 > 0 \implies Y = 1$ (Correct)
* For $(0,1)$: $Z = (1)(0) + (1)(1) + 0 = 1 > 0 \implies Y = 1$ (Correct)
* For $(1,1)$: $Z = (1)(1) + (1)(1) + 0 = 2 > 0 \implies Y = 1$ (Correct)

Just like the AND operator, there are infinitely many valid perceptron solutions for the OR operator.

### 2.2 The XOR (Exclusive OR) Problem

#### 2.2.1 XOR Truth Table
The **XOR (Exclusive OR)** logical operator is a binary boolean function with two inputs $x_1, x_2 \in \{0, 1\}$. Unlike AND and OR, the XOR function outputs $1$ if and only if exactly one of the inputs is $1$, and outputs $0$ if both inputs are identical (either both $0$ or both $1$). 

Its truth table is formulated as:
| Input $x_1$ | Input $x_2$ | XOR Output $Y$ |
| :---: | :---: | :---: |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 0 | 1 | 1 |
| 1 | 1 | 0 |

#### 2.2.2 The Concept of Linear Separability

##### 2.2.2.1 Geometric Visualization
To understand why a perceptron can easily solve AND and OR but fails on XOR, we visualize their inputs as coordinates on a 2D Cartesian plane. The inputs $(0,0), (1,0), (0,1), (1,1)$ form the four vertices of a unit square:
* **AND Boundary**: On this grid, only the point $(1,1)$ is a positive class. The other three points are negative classes. It is geometrically trivial to draw a straight line (a 1D hyperplane in 2D space) that isolates $(1,1)$ on one side and leaves $(0,0), (1,0), (0,1)$ on the other.
* **OR Boundary**: On this grid, $(0,0)$ is the only negative class while $(1,0), (0,1), (1,1)$ are positive classes. Again, we can easily draw a straight line that isolates $(0,0)$ from the other three points.
* **XOR Boundary**: For XOR, the diagonal vertices $(0,0)$ and $(1,1)$ belong to the negative class, while the opposite diagonal vertices $(1,0)$ and $(0,1)$ belong to the positive class. If you attempt to draw a single straight line to divide the positive and negative coordinates, you will find it is **physically impossible**. Any single straight line will group at least one mismatched pair together. This demonstrates that the XOR function is **not linearly separable**.

##### 2.2.2.2 Proof of Linear Non-Separability for XOR
To prove this mathematically, we set up the system of four inequalities for XOR and demonstrate that no real parameters can satisfy them simultaneously. 

Let us assume there exists some perceptron with weight vector 

$$\overrightarrow{w} = \begin{bmatrix} w_1 \\
                                       w_2 
                       \end{bmatrix}$$ 

and bias $b$ that correctly represents XOR:

1. For $(0,0) \rightarrow Y=0 \implies b \le 0$
2. For $(1,0) \rightarrow Y=1 \implies w_1 + b > 0$
3. For $(0,1) \rightarrow Y=1 \implies w_2 + b > 0$
4. For $(1,1) \rightarrow Y=0 \implies w_1 + w_2 + b \le 0$

Now, we prove this contradiction using a multi-line mathematical derivation:

$$\begin{alignat*}{4}
&& (w_1 + b) + (w_2 + b) &> 0 + 0 && \text{Sum the second and third inequalities (both are strictly positive)} \\
&& w_1 + w_2 + 2b &> 0 && \text{Simplify the left-hand side by grouping terms} \\
&& w_1 + w_2 + b + b &> 0 && \text{Decompose } 2b \text{ into } b + b \\
&& (w_1 + w_2 + b) + b &> 0 && \text{Regroup to isolate the left-hand side of inequality 4} \\
&& \text{However, we know that: } w_1 + w_2 + b &\le 0 && \text{By the fourth inequality (XOR output of 0 for input (1,1))} \\
&& \text{And we know that: } b &\le 0 && \text{By the first inequality (XOR output of 0 for input (0,0))} \\
&& (w_1 + w_2 + b) + b &\le 0 + 0 && \text{Sum the two non-positive inequalities} \\
&& (w_1 + w_2 + b) + b &\le 0 && \text{Simplify to yield a non-positive upper bound}
\end{alignat*}$$

The derivation yields a direct algebraic contradiction:
$$(w_1 + w_2 + b) + b > 0 \quad \text{and} \quad (w_1 + w_2 + b) + b \le 0$$

Since a quantity cannot be both strictly positive and non-positive at the same time, our assumption is false. Therefore, **no valid parameters exist**, and a single perceptron is mathematically incapable of representing the XOR function.

### 2.3 Practical Significance in NLP and Deep Learning

#### 2.3.1 The Structural Solution
The linear limitation of the single-layer perceptron was a historic roadblock that slowed down artificial intelligence research for years. The elegant structural solution is to **transition from a single neuron to multi-layered networks** (Feedforward Networks or Multilayer Perceptrons). By stacking layers and passing outputs through **non-linear activation functions**, we can warp and project the input space into higher dimensions where non-separable problems like XOR become linearly separable. 

#### 2.3.2 Debugging Insight
In modern NLP and deep learning development, understanding the XOR problem is not just of historical interest; it is a critical **debugging insight**. When designing and implementing custom neural network layers or sequence models, you may accidentally write sub-optimal architectures—such as stripping away activation functions or using a single linear projection without hidden dimensions. In doing so, you collapse your deep model back into a simple linear classifier, rendering it incapable of learning basic XOR-like logical sub-tasks embedded in human language (e.g., handling double negatives, contrasting concessive clauses, or combining conflicting sentiment cues). Recognizing this limitation ensures you design architectures with sufficient depth and non-linearity.
