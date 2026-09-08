## 1. Loss Functions in Deep Learning

### 1.1. Conceptual Role of Training and Loss Functions

#### 1.1.1. Parameter Acquisition and the Goal of Training
In our previous studies, we explored different neural network architectures. However, we did not deeply discuss where the final model parameters come from. A neural network obtains its parameters through an optimization process called **training**. 

The primary goal of model training is to discover optimal parameters—specifically, the weight vectors (denoted as $\overrightarrow{w}$) and the bias terms (denoted as $b$). To systematically learn these parameters, we need a mathematical metric to evaluate how well or how poorly our model is performing with its current set of parameters. We call this metric a **loss function**. 

The loss function maps the model's predictions against the ground-truth labels to produce a single scalar value. **The lower the loss, the better our model's current parameters are performing**. Conversely, a high loss indicates poor predictions. Therefore, training a model is mathematically formulated as an optimization problem where our goal is to **minimize the loss function**. We achieve this by starting with an initial set of parameters (often randomized or initialized via more advanced strategies) and iteratively updating them to slide down the "loss landscape" towards a minimum.

#### 1.1.2. Why Classification Accuracy is Insufficient as a Loss
A common question for beginners is: *If our ultimate goal is to get as many correct predictions as possible, why don't we just use classification accuracy as our loss function?*

**Classification accuracy** is defined simply as the ratio of correct predictions to total examples:
$$\text{Accuracy} = \dfrac{\text{Number of Correct Predictions}}{\text{Total Predictions}}$$

While accuracy is an excellent **evaluation metric** for humans to understand model performance, it is highly unsuitable as a **loss function** for training deep neural networks due to its mathematical properties:
1. **Discontinuity and Step-like Nature**: Accuracy is a step function. If you make a microscopic change to a weight parameter, the model's raw output (logits) might change slightly, but unless that change is large enough to push a prediction across the classification threshold (e.g., from $0.49$ to $0.51$), the overall accuracy remains exactly the same. 
2. **Zero Gradients**: Because accuracy is flat almost everywhere and jumps discontinuously only at decision boundaries, its derivative (gradient) with respect to the weights is **zero** almost everywhere:
$$\dfrac{\partial \text{Accuracy}}{\partial \overrightarrow{w}} = \overrightarrow{0}$$
Since gradient-based optimization algorithms (like gradient descent) rely on the gradient to tell us *which direction* and *how much* to nudge our parameters, a gradient of zero means the model cannot learn. It has no signal showing whether a parameter change made its predictions slightly better or worse.

To overcome this, we use a differentiable **distance or similarity measure** that quantifies how close the model's predicted probability is to the correct target. This provides a smooth, continuous loss landscape where every tiny adjustment to the parameters results in a corresponding change in the loss, yielding a non-zero gradient that guides optimization.

### 1.2. The Cross-Entropy (CE) Loss Function

#### 1.2.1. Probability of the Correct Class in Binary Classification
In Natural Language Processing and classification tasks, **Cross-Entropy Loss** is the standard loss function. Let's first build an intuition using the binary classification case, where the model must classify inputs into one of two categories (e.g., sentiment analysis: positive vs. negative).

Let the input vector be $\overrightarrow{x}$ and the true target label be $y \in \{0, 1\}$. The model produces a single predicted scalar value $\hat{y} \in (0, 1)$ (typically by passing a linear combination through a sigmoid activation function). This output $\hat{y}$ is interpreted as the model's predicted probability that the input belongs to the positive class (class 1).
$$\hat{y} = p(y = 1 | \overrightarrow{x})$$

The probability of the opposite class (class 0) is then naturally:
$$1 - \hat{y} = p(y = 0 | \overrightarrow{x})$$

To evaluate the model, we want to measure the **probability that the model assigns to the correct ground-truth class $y$**. We can express this conditional probability, denoted as $p(y | \overrightarrow{x})$, in a single elegant formula:
$$p(y | \overrightarrow{x}) = \hat{y}^{y} \cdot (1 - \hat{y})^{1 - y}$$

While this formula might look complex at first glance, it is conceptually very simple and acts as a mathematical switch:
* **Case 1: True label $y = 1$**
  Substituting $y = 1$ into the formula:
  $$p(y = 1 | \overrightarrow{x}) = \hat{y}^{1} \cdot (1 - \hat{y})^{1 - 1} = \hat{y}^{1} \cdot (1 - \hat{y})^{0} = \hat{y}$$
  Thus, the probability of the correct class is simply the model's prediction $\hat{y}$.
* **Case 2: True label $y = 0$**
  Substituting $y = 0$ into the formula:
  $$p(y = 0 | \overrightarrow{x}) = \hat{y}^{0} \cdot (1 - \hat{y})^{1 - 0} = 1 \cdot (1 - \hat{y})^{1} = 1 - \hat{y}$$
  Thus, the probability of the correct class is $1 - \hat{y}$.

**Concrete Numerical Examples**:
* **Example A**: Let the correct label be $y = 1$, and the model outputs $\hat{y} = 0.7$.
  $$p(y = 1 | \overrightarrow{x}) = 0.7^{1} \cdot (1 - 0.7)^{0} = 0.7$$
  The model correctly assigns a $70\%$ probability to the true class.
* **Example B**: Let the correct label be $y = 0$, and the model outputs $\hat{y} = 0.8$.
  $$p(y = 0 | \overrightarrow{x}) = 0.8^{0} \cdot (1 - 0.8)^{1} = 0.2$$
  Why is this $0.2$? Because the model assigned $80\%$ probability to class 1, meaning it only assigned a $1 - 0.8 = 0.2$ ($20\%$) probability to the correct class 0.

Our goal is to make the probability of the correct class as close to $1$ (maximum confidence in the true label) as possible.

#### 1.2.2. Derivation of the Negative Log-Likelihood Loss
Although we want to maximize the probability of the correct class $p(y | \overrightarrow{x})$, we cannot use it directly as our loss function because we want a loss function to have **high values for poor performance** and **low values for good performance**. 

We can achieve this by taking the **negative log-probability of the correct answer** as our loss. This is known as the **Negative Log-Likelihood (NLL)** loss, or more commonly in the binary case, the **Binary Cross-Entropy (BCE) Loss**.

Let's look at the behavior of the negative logarithm function $-\log(p)$ where $p \in (0, 1]$:
* If $p = 1$ (perfect prediction), $-\log(1) = 0$ (the loss is zero).
* As $p \to 0$ (extremely poor prediction), $-\log(p) \to \infty$ (the loss penalizes the model exponentially).

We can now derive the full mathematical formula for the Binary Cross-Entropy loss $L$ for a single training example by applying fundamental logarithm rules:
1. **Product Rule**: $\log(A \cdot B) = \log(A) + \log(B)$
2. **Power Rule**: $\log(A^{B}) = B \cdot \log(A)$

Using the standard LaTeX alignment environment, the step-by-step algebraic derivation is as follows:

$$\begin{alignat*}{4}
&& L &= -\log p(y | \overrightarrow{x}) && \text{Definition of Negative Log-Likelihood Loss} \\
&&   &= -\log \left( \hat{y}^{y} \cdot (1 - \hat{y})^{1 - y} \right) && \text{Substitute the probability formulation} \\
&&   &= -\left( \log(\hat{y}^{y}) + \log((1 - \hat{y})^{1 - y}) \right) && \text{Apply logarithmic product rule: } \log(A \cdot B) = \log(A) + \log(B) \\
&&   &= -\left( y \cdot \log(\hat{y}) + (1 - y) \cdot \log(1 - \hat{y}) \right) && \text{Apply logarithmic power rule: } \log(A^{B}) = B \cdot \log(A) \\
&&   &= -y \cdot \log(\hat{y}) - (1 - y) \cdot \log(1 - \hat{y}) && \text{Distribute the negative sign to yield final BCE Loss}
\end{alignat*}$$

This final expression is our **Binary Cross-Entropy Loss** formula for a single example. When training over an entire dataset of $M$ examples, we take the average loss:

$$L_{\text{dataset}} = -\dfrac{1}{M} \sum\limits_{i=1}^{M} \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

#### 1.2.3. Multi-Class Generalization and Alternative Loss Functions
While the formulation above applies to binary classification, the cross-entropy loss generalizes seamlessly to multi-class classification where the number of classes $C > 2$. In multi-class cross-entropy, the model predicts a probability distribution over all classes (usually via a Softmax activation), and the loss is the negative log-probability of the single true class:

$$L_{\text{multi-class}} = -\sum\limits_{c=1}^{C} y_{c} \log(\hat{y}_{c})$$

where $y_{c}$ is a one-hot encoded vector ($1$ for the correct class, $0$ otherwise) and $\hat{y}_{c}$ is the model's predicted probability for class $c$.

While Cross-Entropy is the standard for classification, other loss functions exist to suit different task paradigms:
* **Mean Squared Error (MSE)**: Primarily used for **regression** tasks (predicting continuous numerical values rather than discrete classes). It quantifies the average squared difference between predictions and targets:

$$\text{MSE} = \dfrac{1}{M} \sum\limits_{i=1}^{M} (y^{(i)} - \hat{y}^{(i)})^{2}$$

* **Kullback-Leibler (KL) Divergence**: Measures the statistical distance or divergence between two probability distributions. In deep learning, it is frequently used in tasks like **model distillation** (forcing a small "student" model to match the probability distribution of a large "teacher" model).

## 2. The Intuition and Mathematics of Gradient Descent

### 2.1. Parameter Optimization on the Loss Landscape

#### 2.1.1. The Mountain Analogy (The Boulder, Colorado Case)
Once we have defined a loss function to measure model error, our next challenge is optimization: finding the specific set of parameters that minimizes this loss over our entire training dataset. 

To develop a strong spatial intuition for this process, imagine yourself standing at the top of one of the beautiful, rugged mountains surrounding Boulder, Colorado. Your goal is simple: find the fastest way down to the safety and comfort of the city in the valley. 

Because the terrain is complex and you cannot see the entire path down, you must act iteratively:
1. Standing at your current position, look around to identify which direction has the steepest downward slope.
2. Take a step (or walk a short distance) in that direction.
3. Pause, re-evaluate your new position, and look around again to find the new direction of steepest descent.
4. Repeat this process until you reach the bottom.

In deep learning, the **loss function represents this mountain landscape**. The peaks represent high loss (poor model performance), and the valleys represent the minimum loss (optimal model performance). Gradient descent is the mathematical algorithm that behaves exactly like this hiker: it takes iterative steps down the loss landscape by calculating the steepest local slope at each step until it converges on a minimum.

#### 2.1.2. Parameter Initialization Strategies
To begin the journey down our "loss mountain," we must first establish a starting point on the landscape. This is done by initializing the model's parameters. 

The baseline strategy is to **initialize parameters randomly**. While there are more advanced initialization strategies in modern deep learning to ensure stable learning, starting with a random set of weights and biases is fully acceptable and represents the default starting point for training. From this random starting position, the optimization algorithm iteratively updates the parameters to walk downhill toward a minimum of the loss function.

### 2.2. The Calculus of Gradient Descent

#### 2.2.1. The Gradient Vector as Partial Derivatives
How do we mathematically determine the "direction of steepest descent"? We use calculus. 

For a single variable function, the derivative gives us the slope of the function at any point. For a model with many parameters, we use the **gradient vector** (denoted by the symbol nabla: $\overrightarrow{\nabla}$). The gradient is a vector containing the **partial derivatives** of the loss function with respect to each individual model parameter (weights and biases). 

A partial derivative represents the slope of the loss landscape along a single parameter's axis while treating all other parameters as constant. Mathematically, if our parameters are grouped into a vector $\overrightarrow{\theta}$, the gradient vector is written as:

$$\overrightarrow{\nabla}_{\overrightarrow{\theta}} L(\overrightarrow{\theta}) = \left[ \dfrac{\partial L}{\partial \theta_1}, \dfrac{\partial L}{\partial \theta_2}, \dots, \dfrac{\partial L}{\partial \theta_n} \right]^T$$

Each entry in this vector tells us how much the loss will change if we make a tiny nudge to that specific parameter. By calculating these slopes, the gradient tells us the direction of **steepest ascent** (the direction that increases the loss the fastest). Therefore, to *decrease* the loss, we must walk in the exact opposite direction—the direction of **steepest descent**.

#### 2.2.2. Calculus Reference Guide
To compute these gradients, we rely on standard derivative rules from calculus. Here is a review of the essential rules used to derive gradients in deep learning:

* **Power Rule**:
  $$\dfrac{d}{dx} \left( x^n \right) = n x^{n-1}$$
* **Constant Linear Rule**:
  $$\dfrac{d}{dx} \left( b + cx \right) = c$$
* **Trigonometric Rules**:
  $$\dfrac{d}{dx} \left( \cos x \right) = -\sin x$$
  $$\dfrac{d}{dx} \left( \sin x \right) = \cos x$$
* **Logarithmic Rule**:
  $$\dfrac{d}{dx} \left( \ln x \right) = \dfrac{1}{x}$$
* **Sum Rule**:
  $$\dfrac{d}{dx} \left( f(x) + g(x) \right) = \dfrac{d}{dx} f(x) + \dfrac{d}{dx} g(x)$$
* **Product Rule**:
  $$\dfrac{d}{dx} \left( f(x) \cdot g(x) \right) = g(x) \dfrac{d}{dx} f(x) + f(x) \dfrac{d}{dx} g(x)$$

* **Chain Rule**:
  $$\text{if}~g(x)=f(h(x))\text{,}~g'(x)=f'(h(x))\cdot h'(x)$$


#### 2.2.3. The Parameter Update Rule and Learning Rate
To execute a single step of gradient descent, we update our parameter vector $\overrightarrow{\theta}$ by subtracting the gradient scaled by a step-size parameter called the **learning rate** (denoted by $\mu$ or $\eta$). 

We can derive the formulation of a parameter update step by step. Let's write this derivation using the strict LaTeX alignment environment to show how the update rule is constructed from the current parameters, learning rate, and gradient vector:

$$\begin{alignat*}{4}
&&\overrightarrow{\theta}_t &= \overrightarrow{\theta}_{t-1} + \Delta \overrightarrow{\theta} && \quad \text{Update the previous parameters by a step } \Delta \overrightarrow{\theta} \\
&&\Delta \overrightarrow{\theta} &= -\mu \overrightarrow{g}_{t-1} && \quad \text{Define step as opposite to gradient direction, scaled by learning rate } \mu \\
&&\overrightarrow{g}_{t-1} &= \overrightarrow{\nabla}_{\overrightarrow{\theta}} L(\overrightarrow{\theta}_{t-1}) && \quad \text{Compute the gradient vector of the loss } L \text{ at the current parameters} \\
&&\overrightarrow{\theta}_t &= \overrightarrow{\theta}_{t-1} - \mu \overrightarrow{\nabla}_{\overrightarrow{\theta}} L(\overrightarrow{\theta}_{t-1}) && \quad \text{Substitute to yield the final gradient descent update equation}
\end{alignat*}$$

The **learning rate** $\mu$ is a crucial hyperparameter that dictates the size of the steps we take down the loss landscape:
* **Too Small ($\mu \approx 0$)**: The step size is tiny. The model will take an enormous number of iterations to find the valley, leading to extremely slow convergence.
* **Too Large ($\mu \gg 0$)**: The step size is too aggressive. The model can easily overshoot the minimum, bouncing back and forth across the walls of the valley and failing to converge, or even diverging entirely.

To find an optimal learning rate in practice:
1. **Validation Tuning**: Train the model with different learning rate candidates and evaluate their performance on a development (validation) set.
2. **Literature & Reports**: Refer to established deep learning literature or technical reports (like blog posts) to see what learning rates have worked successfully for similar architectures and NLP tasks.

### 2.3. Algorithmic Variants of Gradient Descent

#### 2.3.1. Batch Gradient Descent (BGD)
Batch Gradient Descent computes the gradient of the loss function over the **entire training dataset** before making a single parameter update. 

* **Mathematical Formulation**:
  If we have a dataset of size $M$, the batch gradient is the average of the gradients computed for all individual training examples:

  $$\overrightarrow{g}\_{\text{batch}} = \dfrac{1}{M} \sum\limits_{i=1}^{M} \overrightarrow{\nabla}\_{\overrightarrow{\theta}} L\_i(\overrightarrow{\theta}_{t-1})$$

  $$\overrightarrow{\theta}\_t = \overrightarrow{\theta}\_{t-1} - \mu \overrightarrow{g}\_{\text{batch}}$$

* **Characteristics**:
  * **Smooth Updates**: Since it averages gradients across the entire dataset, the update steps are highly stable and point directly toward the local minimum.
  * **High Computational Cost**: For large datasets, computing the gradients for millions of examples to make a single weight update is extremely slow and memory-intensive.

#### 2.3.2. Stochastic Gradient Descent (SGD)
Stochastic Gradient Descent is the opposite extreme: it updates the model parameters using **only a single random training example** at a time.

* **Mathematical Formulation**:
  For a single randomly selected training example $i$:

  $$\overrightarrow{g}\_{\text{stochastic}} = \overrightarrow{\nabla}\_{\overrightarrow{\theta}} L\_i(\overrightarrow{\theta}_{t-1})$$

  $$\overrightarrow{\theta}\_t = \overrightarrow{\theta}\_{t-1} - \mu \overrightarrow{g}\_{\text{stochastic}}$$

* **Characteristics**:
  * **Fast Updates**: Parameters are updated continuously, sample by sample, making the training process highly dynamic.
  * **Noisy Updates**: Because each step is guided by only one example, the path down the loss landscape is highly erratic and "noisy". While this noise can help the model escape shallow local minima, it makes stable convergence difficult.
  * **Hardware Bottleneck**: Pure SGD cannot take advantage of modern graphics processing units (GPUs). GPUs are designed to perform high-throughput parallel matrix operations; processing a single sample at a time leaves the GPU highly underutilized.

#### 2.3.3. Mini-Batch Gradient Descent
Mini-Batch Gradient Descent is the practical standard that balances the benefits of both BGD and pure SGD. It divides the training data into small, random subsets called **mini-batches** of size $B$ (typically $B \in \{16, 32, 64, 128, 256\}$).

* **Mathematical Formulation**:
  For a mini-batch of size $B$:

  $$\overrightarrow{g}\_{\text{mini}} = \dfrac{1}{B} \sum\limits_{i=1}^{B} \overrightarrow{\nabla}\_{\overrightarrow{\theta}} L_i(\overrightarrow{\theta}\_{t-1})$$

  $$\overrightarrow{\theta}\_t = \overrightarrow{\theta}_{t-1} - \mu \overrightarrow{g}\_{\text{mini}}$$

* **Characteristics**:
  * **High Hardware Efficiency**: Grouping multiple inputs into matrices allows us to process them simultaneously in parallel using GPU hardware acceleration, greatly speeding up training.
  * **Reduced Noise**: Averaging the gradient over $B$ samples filters out individual outlier noise, leading to smoother and more stable convergence compared to pure SGD.
  * **PyTorch Standard**: In PyTorch, the standard optimizer `torch.optim.SGD` is actually implemented as Mini-Batch Gradient Descent. If you want to run pure, single-sample Stochastic Gradient Descent in PyTorch, you simply set your data loader's batch size to exactly 1.

## 3. Mathematical Walkthrough of SGD Hand Calculations

This section provides complete, self-contained hand calculations of Stochastic Gradient Descent (SGD) for two foundational NLP tasks: a binary Logistic Regression classifier and a Skip-Gram model with Negative Sampling (SGNS). These examples show how raw input vectors are mathematically transformed, how errors are quantified, how partial derivatives are calculated, and how model parameters are updated.

### 3.1. Hand-Worked Example 1: Logistic Regression Binary Classifier

This example details a single SGD parameter update step for a logistic regression model. It demonstrates how a multi-variable input vector is processed to generate a prediction, how cross-entropy loss is computed, how the analytical gradient is calculated, and how the weights and bias are updated.

#### 3.1.1. Initial Parameters, Bias Vectorization, and Input Formulation

In practical neural network implementations, the bias term is computationally treated as an additional weight. This is achieved by appending the bias $b$ to the end of the weight vector $\overrightarrow{w}$ and appending a constant $1.0$ to the end of the input vector $\overrightarrow{x}$. This mathematical reformulation allows the affine transformation $z = \overrightarrow{w} \cdot \overrightarrow{x} + b$ to be expressed as a single vector dot product.

We define the model's initial parameters, weight vector $\overrightarrow{w}$ and bias $b$, as follows:

$$\overrightarrow{w} = \begin{bmatrix} 2.5 \\
                                       -5.0 \\
                                       -1.2 \\
                                       0.5 \\
                                       2.0 \\
                                       0.7 
                       \end{bmatrix}, \quad b = 0.1$$

For this single SGD update step, we process a single training example consisting of the feature vector $\overrightarrow{x}$ and its corresponding target binary gold label $y$:

$$\overrightarrow{x} = \begin{bmatrix} 3.0 \\
                                       2.0 \\
                                       1.0 \\
                                       3.0 \\
                                       0.0 \\
                                       4.15 \end{bmatrix}, \quad y = 1$$

To execute vectorization, we construct the augmented weight vector $\overrightarrow{w}'$ and augmented input vector $\overrightarrow{x}'$:

$$\overrightarrow{w}' = \begin{bmatrix} 2.5 \\
                                       -5.0 \\
                                       -1.2 \\
                                        0.5 \\
                                        2.0 \\
                                        0.7 \\
                                        0.1 \end{bmatrix}, \quad \overrightarrow{x}' = \begin{bmatrix} 3.0 \\
                                                                                                       2.0 \\
                                                                                                       1.0 \\
                                                                                                       3.0 \\
                                                                                                       0.0 \\
                                                                                                      4.15 \\
                                                                                                       1.0 \end{bmatrix}$$

#### 3.1.2. Forward Pass and Cross-Entropy Loss Computation

The forward pass translates raw features into a class probability. We compute the pre-activation value $z$ using the dot product of our augmented vectors:

$$\begin{alignat*}{4}
&& z &= \overrightarrow{w}' \cdot \overrightarrow{x}' && \\
&& &= w'_1 x'_1 + w'_2 x'_2 + w'_3 x'_3 + w'_4 x'_4 + w'_5 x'_5 + w'_6 x'_6 + b \cdot 1.0 && \text{Expand dot product} \\
&& &= (2.5)(3.0) + (-5.0)(2.0) + (-1.2)(1.0) + (0.5)(3.0) + (2.0)(0.0) + (0.7)(4.15) + (0.1)(1.0) && \text{Substitute numerical values} \\
&& &= 7.5 - 10.0 - 1.2 + 1.5 + 0.0 + 2.905 + 0.1 && \text{Compute individual terms} \\
&& &= 0.805 && \text{Sum components}
\end{alignat*}$$

We pass the scalar $z = 0.805$ through the sigmoid activation function $\sigma(z)$ to compute the predicted class probability $\hat{y}$:

$$\sigma(z) = \dfrac{1}{1 + e^{-z}}$$

$$\hat{y} = \sigma(0.805) = \dfrac{1}{1 + e^{-0.805}} = \dfrac{1}{1 + 0.447085} \approx 0.6910$$

In pen-and-paper hand calculations, we round this probability to two decimal places:

$$\hat{y} \approx 0.69$$

Since the gold label is $y = 1$, the cross-entropy loss $L$ is the negative log-probability of the correct class:

$$L = -\log \hat{y} = -\log(0.69) \approx 0.3711$$

#### 3.1.3. Vector Gradient Derivation and Computation

To calculate the gradient of the loss with respect to our augmented weight vector, we apply the calculus chain rule. Let $L$ be the cross-entropy loss, $\hat{y} = \sigma(z)$ be the model prediction, and $z = \overrightarrow{w}' \cdot \overrightarrow{x}'$ be the pre-activation dot product. For any individual weight parameter $w'_j$:

$$\dfrac{\partial L}{\partial w'_j} = \dfrac{\partial L}{\partial \hat{y}} \cdot \dfrac{\partial \hat{y}}{\partial z} \cdot \dfrac{\partial z}{\partial w'_j}$$

We derive each component of this derivative step-by-step:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial \hat{y}} &= \dfrac{\partial}{\partial \hat{y}} \left[ -y \log \hat{y} - (1-y) \log(1-\hat{y}) \right] && \\
&& &= -\dfrac{y}{\hat{y}} + \dfrac{1-y}{1-\hat{y}} && \text{Apply standard derivative of logarithms} \\
&& &= \dfrac{-y(1-\hat{y}) + (1-y)\hat{y}}{\hat{y}(1-\hat{y})} && \text{Find a common denominator} \\
&& &= \dfrac{-y + y\hat{y} + \hat{y} - y\hat{y}}{\hat{y}(1-\hat{y})} && \text{Expand terms in the numerator} \\
&& &= \dfrac{\hat{y} - y}{\hat{y}(1-\hat{y})} && \text{Simplify numerator}
\end{alignat*}$$

Now, we derive the derivative of the sigmoid activation function $\hat{y} = \sigma(z)$:

$$\begin{alignat*}{4}
&& \dfrac{\partial \hat{y}}{\partial z} &= \dfrac{\partial}{\partial z} \left[ (1 + e^{-z})^{-1} \right] && \\
&& &= -(1 + e^{-z})^{-2} \cdot (-e^{-z}) && \text{Apply power rule and chain rule} \\
&& &= \dfrac{e^{-z}}{(1+e^{-z})^2} && \text{Reorganize as a positive fraction} \\
&& &= \dfrac{1}{1+e^{-z}} \cdot \dfrac{e^{-z}}{1+e^{-z}} && \text{Split into product of two fractions} \\
&& &= \dfrac{1}{1+e^{-z}} \cdot \left( 1 - \dfrac{1}{1+e^{-z}} \right) && \text{Rewrite right term} \\
&& &= \hat{y}(1-\hat{y}) && \text{Substitute definition of } \hat{y}
\end{alignat*}$$

Finally, we compute the partial derivative of the pre-activation term $z$ with respect to a single weight parameter $w'_j$:

$$\dfrac{\partial z}{\partial w'_j} = \dfrac{\partial}{\partial w'_j} \left( \sum\limits_{i=1}^{7} {w'}_i {x'}_i \right) = x'_j$$

Now, we multiply these three partial derivatives together to get the full gradient of the loss with respect to $w'_j$:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial w'_j} &= \dfrac{\partial L}{\partial \hat{y}} \cdot \dfrac{\partial \hat{y}}{\partial z} \cdot \dfrac{\partial z}{\partial w'_j} && \\
&& &= \left( \dfrac{\hat{y} - y}{\hat{y}(1-\hat{y})} \right) \cdot \hat{y}(1-\hat{y}) \cdot x'_j \quad && \text{Substitute component derivatives} \\
&& &= (\hat{y} - y)x'_j && \text{Cancel the term } \hat{y}(1-\hat{y})
\end{alignat*}$$

In vector form, the entire gradient vector with respect to the augmented weights is:

$$\dfrac{\partial L}{\partial \overrightarrow{w}'} = (\hat{y} - y)\overrightarrow{x}'$$

Substituting our numerical values $\hat{y} \approx 0.69$ and $y = 1$:

$$\hat{y} - y = 0.69 - 1 = -0.31$$

$$\dfrac{\partial L}{\partial \overrightarrow{w}'} = -0.31 \cdot \overrightarrow{x}' = -0.31 \cdot \begin{bmatrix} 3.0 \\
                                                                                                                   2.0 \\
                                                                                                                   1.0 \\
                                                                                                                   3.0 \\
                                                                                                                   0.0 \\
                                                                                                                  4.15 \\
                                                                                                                   1.0 \end{bmatrix} = \begin{bmatrix} -0.93 \\
                -0.62 \\
                -0.31 \\
                -0.93 \\
                  0.0 \\
              -1.2865 \\
                -0.31 \end{bmatrix}$$

This gradient vector represents the direction of steepest ascent on the loss landscape.

#### 3.1.4. Parameter Update Execution

Using a simplified learning rate of $\eta = 1.0$, we update our augmented weight vector by taking a step in the direction opposite to the gradient (the direction of steepest descent):

$$\overrightarrow{w}'_{t} = \overrightarrow{w}'_{t-1} - \eta \dfrac{\partial L}{\partial \overrightarrow{w}'}$$

$$\overrightarrow{w}'_{t} = \begin{bmatrix} 2.5 \\
                                           -5.0 \\
                                           -1.2 \\
                                            0.5 \\
                                            2.0 \\
                                            0.7 \\
                                            0.1 \end{bmatrix} - 1.0 \cdot \begin{bmatrix} -0.93 \\
                                                                                          -0.62 \\
                                                                                          -0.31 \\
                                                                                          -0.93 \\
                                                                                            0.0 \\
                                                                                        -1.2865 \\
                                                                                          -0.31 \end{bmatrix} = \begin{bmatrix} 3.43 \\
                                                                                                                               -4.38 \\
                                                                                                                               -0.89 \\
                                                                                                                                1.43 \\
                                                                                                                                 2.0 \\
                                                                                                                              1.9865 \\
                                                                                                                                0.41 \end{bmatrix}$$

We de-vectorize this augmented vector back into our standard weights and bias terms:

$$\overrightarrow{w}_{t} = \begin{bmatrix} 3.43 \\
                                          -4.38 \\
                                          -0.89 \\
                                           1.43 \\
                                            2.0 \\
                                         1.9865 \end{bmatrix}, \quad b_{t} = 0.41$$

These updated parameters have shifted to reduce the loss. If we run a second forward pass with these updated values, the predicted probability will be closer to the target $y = 1$.

##3 3.2. Hand-Worked Example 2: Skip-Gram Word Embeddings with Negative Sampling (SGNS)

This example details how word representation vectors (word embeddings) are trained. We walk through corpus preprocessing, loss function formulation, gradient derivation, and vector updates for a target-context word pair using negative sampling.

#### 3.2.1. Corpus Tokenization and Target-Context Pair Generation

We consider a toy training corpus consisting of a single sentence:

$$\text{"The cat sat on the mat"}$$

First, we tokenize the corpus to obtain our vocabulary and map each word to its sequence position:

$$\text{Position } 0 \rightarrow \text{the}, \quad 1 \rightarrow \text{cat}, \quad 2 \rightarrow \text{sat}, \quad 3 \rightarrow \text{on}, \quad 4 \rightarrow \text{the}, \quad 5 \rightarrow \text{mat}$$

With a window size of $1$ (considering one word to the left and one word to the right of each target word), we extract the following target-context pairs $(T, C)$:

*   **Position 0 (the)**: Context is the next word (cat). Pair: $(T=\text{the}, C=\text{cat})$
*   **Position 1 (cat)**: Contexts are previous (the) and next (sat). Pairs: $(T=\text{cat}, C=\text{the})$, $(T=\text{cat}, C=\text{sat})$
*   **Position 2 (sat)**: Contexts are previous (cat) and next (on). Pairs: $(T=\text{sat}, C=\text{cat})$, $(T=\text{sat}, C=\text{on})$
*   **Position 3 (on)**: Contexts are previous (sat) and next (the). Pairs: $(T=\text{on}, C=\text{sat})$, $(T=\text{on}, C=\text{the})$
*   **Position 4 (the)**: Contexts are previous (on) and next (mat). Pairs: $(T=\text{the}, C=\text{on})$, $(T=\text{the}, C=\text{mat})$
*   **Position 5 (mat)**: Context is the previous word (the). Pair: $(T=\text{mat}, C=\text{the})$

The total set of training target-context pairs generated is:

$$\text{Pairs} = \{(\text{the}, \text{cat}), (\text{cat}, \text{the}), (\text{cat}, \text{sat}), (\text{sat}, \text{cat}), (\text{sat}, \text{on}), (\text{on}, \text{sat}), (\text{on}, \text{the}), (\text{the}, \text{on}), (\text{the}, \text{mat}), (\text{mat}, \text{the})\}$$

We construct $2$-dimensional embeddings for our vocabulary, initialized as:

$$\overrightarrow{v}_{\text{the}} = \begin{bmatrix} 0.1 \\
                                                   -0.2 \end{bmatrix}, \quad \overrightarrow{v}_{\text{cat}} = \begin{bmatrix} -0.3 \\
                                                                                                                                0.4 \end{bmatrix}, \quad \overrightarrow{v}_{\text{sat}} = \begin{bmatrix} 0.5 \\
                                                                       0.1 \end{bmatrix}, \quad \overrightarrow{v}_{\text{on}} = \begin{bmatrix} -0.1 \\
                 0.3 \end{bmatrix}, \quad \overrightarrow{v}_{\text{mat}} = \begin{bmatrix} 0.2 \\
                                                                                           -0.4 \end{bmatrix}$$

#### 3.2.2. SGNS Objective Function and Negative Sampling

For each positive target-context pair $(T, C)$, we select a negative sample $N$ representing a "wrong" context word. This transforms the classification task into binary classification (distinguishing the true context from random noise). 

For the positive pair $(T = \text{cat}, C = \text{the})$, we randomly select $N = \text{on}$ as our negative context. We now have a training triple consisting of our target vector, positive context vector, and negative context vector:

$$\overrightarrow{v}_{\text{target}} = \overrightarrow{v}_{\text{cat}}, \quad \overrightarrow{v}_{\text{context}} = \overrightarrow{v}_{\text{the}}, \quad \overrightarrow{v}_{\text{neg}} = \overrightarrow{v}_{\text{on}}$$

The loss function $L$ for a single triple $(\overrightarrow{v}\_{\text{target}}, \overrightarrow{v}\_{\text{context}}, \overrightarrow{v}\_{\text{neg}})$ is defined as:

$$L = -\log~\sigma(\overrightarrow{v}_{\text{target}} \cdot \overrightarrow{v}_{\text{context}}) - \log~\sigma(-\overrightarrow{v}_{\text{target}} \cdot \overrightarrow{v}_{\text{neg}})$$

This objective drives the dot product of the target and positive context words to be large (so that $\sigma(\overrightarrow{v}\_{\text{target}} \cdot \overrightarrow{v}\_{\text{context}}) \rightarrow 1$) and the dot product of the target and negative context words to be small (so that $\sigma(-\overrightarrow{v}\_{\text{target}} \cdot \overrightarrow{v}\_{\text{neg}}) \rightarrow 1$, meaning $\overrightarrow{v}\_{\text{target}} \cdot \overrightarrow{v}\_{\text{neg}} \rightarrow -\infty$).

#### 3.2.3. Gradient Formulations for Embedded Vectors

To derive the analytical gradients of the loss function with respect to our three active embedding vectors, let us simplify notation by defining:

$$u = \overrightarrow{v}\_{\text{target}} \cdot \overrightarrow{v}\_{\text{context}} \quad \text{and} \quad w = \overrightarrow{v}\_{\text{target}} \cdot \overrightarrow{v}\_{\text{neg}}$$

This allows us to write the loss function as:

$$L = -\log \sigma(u) - \log \sigma(-w)$$

We compute the gradient with respect to $\overrightarrow{v}\_{\text{target}}$:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial \overrightarrow{v}_{\text{target}}} &= \dfrac{\partial}{\partial \overrightarrow{v}_{\text{target}}} \left[ -\log \sigma(u) \right] + \dfrac{\partial}{\partial \overrightarrow{v}_{\text{target}}} \left[ -\log \sigma(-w) \right] && \\
&& &= -\dfrac{1}{\sigma(u)} \cdot \sigma(u)(1 - \sigma(u)) \cdot \dfrac{\partial u}{\partial \overrightarrow{v}_{\text{target}}} - \dfrac{1}{\sigma(-w)} \cdot \sigma(-w)(1 - \sigma(-w)) \cdot \dfrac{\partial (-w)}{\partial \overrightarrow{v}_{\text{target}}} \quad && \text{Apply Chain Rule and derivative of } \log \sigma(z) \\
&& &= -(1 - \sigma(u)) \cdot \overrightarrow{v}_{\text{context}} - (1 - \sigma(-w)) \cdot (-\overrightarrow{v}_{\text{neg}}) && \text{Compute partial vector derivatives} \\
&& &= (\sigma(u) - 1) \overrightarrow{v}_{\text{context}} + (1 - (1 - \sigma(w))) \overrightarrow{v}_{\text{neg}} && \text{Use identity } \sigma(-w) = 1 - \sigma(w) \\
&& &= (\sigma(u) - 1) \overrightarrow{v}_{\text{context}} + \sigma(w) \overrightarrow{v}_{\text{neg}} && \text{Combine and simplify terms}
\end{alignat*}$$

Next, we compute the gradient with respect to the positive context vector $\overrightarrow{v}_{\text{context}}$:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial \overrightarrow{v}_{\text{context}}} &= \dfrac{\partial}{\partial \overrightarrow{v}_{\text{context}}} \left[ -\log \sigma(u) \right] && \\
&& &= -\dfrac{1}{\sigma(u)} \cdot \sigma(u)(1 - \sigma(u)) \cdot \dfrac{\partial u}{\partial \overrightarrow{v}_{\text{context}}} \quad && \text{Apply Chain Rule and derivative of log-sigmoid} \\
&& &= (\sigma(u) - 1) \overrightarrow{v}_{\text{target}} && \text{Compute vector derivative and simplify}
\end{alignat*}$$

Finally, we compute the gradient with respect to the negative context vector $\overrightarrow{v}_{\text{neg}}$:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial \overrightarrow{v}_{\text{neg}}} &= \dfrac{\partial}{\partial \overrightarrow{v}_{\text{neg}}} \left[ -\log \sigma(-w) \right] && \\
&& &= -\dfrac{1}{\sigma(-w)} \cdot \sigma(-w)(1 - \sigma(-w)) \cdot \dfrac{\partial (-w)}{\partial \overrightarrow{v}_{\text{neg}}} \quad && \text{Apply Chain Rule and derivative of log-sigmoid} \\
&& &= -(1 - \sigma(-w)) \cdot (-\overrightarrow{v}_{\text{target}}) && \text{Compute vector derivative} \\
&& &= (1 - (1 - \sigma(w))) \overrightarrow{v}_{\text{target}} && \text{Apply identity } \sigma(-w) = 1 - \sigma(w) \\
&& &= \sigma(w) \overrightarrow{v}_{\text{target}} && \text{Simplify terms}
\end{alignat*}$$

#### 3.2.4. Step-by-Step Parameter Update

We now execute one step of SGD for the target vector $\overrightarrow{v}\_{\text{cat}}$ using our computed active vectors:

$$\overrightarrow{v}_{\text{cat}} = \begin{bmatrix} -0.3 \\
                                                     0.4 \end{bmatrix}, \quad \overrightarrow{v}_{\text{the}} = \begin{bmatrix} 0.1 \\
                                                                                                                               -0.2 \end{bmatrix}, \quad \overrightarrow{v}_{\text{on}} = \begin{bmatrix} -0.1 \\
                                                                       0.3 \end{bmatrix}$$

First, we compute the pre-activation scalars $u$ and $w$:

$$u = \overrightarrow{v}\_{\text{cat}} \cdot \overrightarrow{v}\_{\text{the}} = (-0.3)(0.1) + (0.4)(-0.2) = -0.03 - 0.08 = -0.11$$

$$w = \overrightarrow{v}\_{\text{cat}} \cdot \overrightarrow{v}\_{\text{on}} = (-0.3)(-0.1) + (0.4)(0.3) = 0.03 + 0.12 = 0.15$$

Second, we pass these dot products through our sigmoid activation function:

$$\sigma(u) = \dfrac{1}{1 + e^{-(-0.11)}} = \dfrac{1}{1 + e^{0.11}} \approx 0.47253$$

$$\sigma(w) = \dfrac{1}{1 + e^{-0.15}} \approx 0.53743$$

Third, we calculate the vector gradient with respect to the target word vector $\overrightarrow{v}_{\text{cat}}$:

$$\begin{alignat*}{4}
&& \dfrac{\partial L}{\partial \overrightarrow{v}_{\text{cat}}} &= (\sigma(u) - 1) \overrightarrow{v}_{\text{the}} + \sigma(w) \overrightarrow{v}_{\text{on}} && \\
&& &= (0.47253 - 1) \begin{bmatrix} 0.1 \\
                                   -0.2 \end{bmatrix} + (0.53743) \begin{bmatrix} -0.1 \\
                                                                                   0.3 \end{bmatrix} && \text{Substitute computed values} \\
&& &= -0.52747 \begin{bmatrix} 0.1 \\
                               -0.2 \end{bmatrix} + 0.53743 \begin{bmatrix} -0.1 \\
                                                                             0.3 \end{bmatrix} && \text{Simplify subtraction term} \\
&& &= \begin{bmatrix} -0.05275 \\
                       0.10549 \end{bmatrix} + \begin{bmatrix} -0.05374 \\
                                                                0.16123 \end{bmatrix} && \text{Distribute scalars into vectors} \\
&& &= \begin{bmatrix} -0.10649 \\
                       0.26672 \end{bmatrix} \approx \begin{bmatrix} -0.1065 \\
                                                                      0.2667 \end{bmatrix} && \text{Sum elements and round}
\end{alignat*}$$

Fourth, using a learning rate of $\eta = 0.1$, we perform our parameter update for $\overrightarrow{v}_{\text{cat}}$:

$$\begin{alignat*}{4}
&& \overrightarrow{v}_{\text{cat}, t} &= \overrightarrow{v}_{\text{cat}, t-1} - \eta \dfrac{\partial L}{\partial \overrightarrow{v}_{\text{cat}}} && \\
&& &= \begin{bmatrix} -0.3 \\
                       0.4 \end{bmatrix} - 0.1 \begin{bmatrix} -0.1065 \\
                                                                0.2667 \end{bmatrix} && \text{Substitute numerical values} \\
&& &= \begin{bmatrix} -0.3 \\
                       0.4 \end{bmatrix} - \begin{bmatrix} -0.01065 \\
                                                            0.02667 \end{bmatrix} && \text{Scale gradient by learning rate} \\
&& &= \begin{bmatrix} -0.3 - (-0.01065) \\
                       0.4 - 0.02667 \end{bmatrix} && \text{Formulate vector subtraction} \\
&& &= \begin{bmatrix} -0.28935 \\
                       0.37333 \end{bmatrix} && \text{Compute final updated vector}
\end{alignat*}$$

By running this SGD update step, the embedding vector for our target word "cat" has been adjusted. If we recompute the dot product with the positive context word "the", we find:

$$\overrightarrow{v}_{\text{cat}, t} \cdot \overrightarrow{v}_{\text{the}} = (-0.28935)(0.1) + (0.37333)(-0.2) = -0.028935 - 0.074666 = -0.103601$$

Comparing this to our initial dot product of $-0.11$, the dot product has increased. This means the target vector has physically shifted closer to its true context word vector on the 2-dimensional coordinate space.

Conversely, recomputing the dot product with our negative sample "on" reveals:

$$\overrightarrow{v}_{\text{cat}, t} \cdot \overrightarrow{v}_{\text{on}} = (-0.28935)(-0.1) + (0.37333)(0.3) = 0.028935 + 0.111999 = 0.140934$$

This is lower than our initial dot product of $0.15$, indicating that our target word has been successfully nudged away from the negative context vector.


## 4. Implementing Stochastic Gradient Descent in PyTorch

This section bridges the gap between theoretical mathematics and practical programming. We translate the manual calculations from our previous section into executable Python code using the PyTorch library. By comparing our hand-worked logistic regression example directly with PyTorch's automated output, we verify that deep learning frameworks execute the exact same mathematical operations under the hood.

### 4.1. The PyTorch Paradigm and Setup

Transitioning from standard NumPy or pure Python to deep learning frameworks requires adopting the "Build, Train, and Evaluate" paradigm. In PyTorch, model parameters, calculations, and optimization steps are encapsulated in structured objects, allowing automatic differentiation to handle backpropagation.

#### 4.1.1. Model Definition and Linear Layers

In PyTorch, the basic building block of a feedforward neural network is the linear layer, defined by `nn.Linear`. A linear layer computes the pre-activation term $z = \overrightarrow{w} \cdot \overrightarrow{x} + b$, which corresponds perfectly to our logistic regression classifier before the sigmoid function.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Define the model architecture
# nn.Linear(input_features, output_features)
percy = nn.Linear(6, 1)
```

To understand the model's structure, we count its trainable parameters. For a linear layer with $d$ input features and $c$ output classes:
* **Weights**: The model contains $d \times c$ weight parameters, representing the connections between inputs and outputs.
* **Biases**: The model contains $c$ bias parameters, one for each output unit.

For our model, `nn.Linear(6, 1)`, we can compute the parameter count mathematically:
$$\text{Total Parameters} = (\text{Input Units} \times \text{Output Units}) + \text{Bias Units}$$
$$\text{Total Parameters} = (6 \times 1) + 1 = 7$$

We can verify this in Python using a helper function that inspects the model's parameters:

```python
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Number of trainable parameters: {count_parameters(percy)}")
# Output: Number of trainable parameters: 7
```

We also define a helper function to inspect our parameters (weights and biases) along with their accumulated gradients:

```python
def print_model_parameters(model):
    for name, param in model.named_parameters():
        print(f"Parameter: {name}")
        print(f"  Value: {param.data.numpy().flatten()}")
        if param.grad is not None:
            print(f"  Gradient: {param.grad.data.numpy().flatten()}")
        else:
            print("  Gradient: None")
```

#### 4.1.2. Defining the SGD Optimizer

To perform optimization, we must register our model's parameters with a PyTorch optimizer. We use `optim.SGD`, which implements Mini-Batch Stochastic Gradient Descent.

```python
# Initialize the optimizer with a learning rate of 1.0
optimizer = optim.SGD(percy.parameters(), lr=1.0)
```

* **The Learning Rate Choice**: A learning rate of $\eta = 1.0$ is highly unconventional in practice, as it typically causes the optimization process to overshoot stable minima. However, we set $\eta = 1.0$ here to ensure perfect mathematical consistency with our hand-worked calculations in Section 3.1.
* **Overriding Initial Parameters**: By default, PyTorch randomly initializes the weights and biases of a linear layer. To align the model with our hand-calculated example, we manually overwrite these random weights and biases with our exact starting parameters:

```python
# Set custom weights and bias to match the hand-calculated example
with torch.no_grad():
    percy.weight.copy_(torch.tensor([[2.5, -5.0, -1.2, 0.5, 2.0, 0.7]]))
    percy.bias.copy_(torch.tensor([0.1]))
```

### 4.2. Executing the Four-Step PyTorch Training Step

Every training iteration in PyTorch follows an immutable, highly structured four-step loop. Whether training a simple logistic regression classifier or a multi-billion-parameter language model, this sequence remains identical.

#### 4.2.1. Step 1 - Forward Pass

We define our single training example input vector $\overrightarrow{x} = [3.0, 2.0, 1.0, 3.0, 0.0, 4.15]$ and feed it through our model to compute the pre-activation $z$ (logits) and post-activation output $\hat{y}$ (sigmoid probability).

```python
# Define input features and convert to PyTorch Tensor
x_input = torch.tensor([3.0, 2.0, 1.0, 3.0, 0.0, 4.15], dtype=torch.float32)

# Compute pre-activation output (raw output of linear layer)
y_raw = percy(x_input)
print(f"Raw Output (Pre-activation z): {y_raw.item():.4f}")
# Output: Raw Output (Pre-activation z): 0.8050

# Apply the Sigmoid Activation Function
y_hat = torch.sigmoid(y_raw)
print(f"Model Prediction (Post-activation y_hat): {y_hat.item():.4f}")
# Output: Model Prediction (Post-activation y_hat): 0.6910
```

* **Mathematical Alignment**: 
  * The raw output $z = 0.8050$ matches our pen-and-paper dot product:
    $$z = (2.5 \cdot 3) + (-5.0 \cdot 2) + (-1.2 \cdot 1) + (0.5 \cdot 3) + (2.0 \cdot 0) + (0.7 \cdot 4.15) + 0.1 = 0.805$$
  * Applying the sigmoid function gives:
    $$\hat{y} = \sigma(0.8050) = \dfrac{1}{1 + e^{-0.8050}} \approx 0.6910$$
  * In Section 3.1.2, we rounded this probability to $0.69$ by hand. PyTorch retains the higher-precision value of $0.6910$.

#### 4.2.2. Step 2 - Loss Evaluation

We define our ground truth target label $y = 1.0$ and use the Binary Cross-Entropy Loss function (`nn.BCELoss`) to calculate our training error.

```python
# Define ground truth target label (gold label)
y_target = torch.tensor([1.0], dtype=torch.float32)

# Instantiate the Binary Cross-Entropy Loss function
loss_fn = nn.BCELoss()

# Calculate loss
loss = loss_fn(y_hat, y_target)
print(f"Binary Cross-Entropy Loss: {loss.item():.4f}")
# Output: Binary Cross-Entropy Loss: 0.3696
```

* **Mathematical Alignment**:
  * The computed loss of $0.3696$ corresponds to the negative log-likelihood of our correct class:
    $$L = -y \log(\hat{y}) - (1 - y) \log(1 - \hat{y})$$
    $$L = -1 \cdot \log(0.6910) - 0 = -\log(0.6910) \approx 0.3696$$
  * This matches our mathematical representation in Section 3.1.2.

#### 4.2.3. Step 3 - Backward Pass and Autograd

To compute our gradients, we call the `.backward()` method on our calculated `loss` tensor. This triggers PyTorch's **Autograd** engine, which performs automatic differentiation.

```python
# Before computing gradients, clear any previously stored gradients
optimizer.zero_grad()

# Execute backpropagation to calculate gradients
loss.backward()

# Print weights, bias, and their newly calculated gradients
print_model_parameters(percy)
```

Autograd traverses the computational graph backward, applying the calculus chain rule to compute the partial derivative of the loss with respect to each model parameter:
$$\dfrac{\partial L}{\partial w'_j} = (\hat{y} - y) x'_j$$

Using PyTorch's values:
$$\hat{y} - y = 0.6910 - 1.0 = -0.3090$$

We can calculate each parameter's gradient manually using this high-precision multiplier and compare it directly to PyTorch's output:
* **Gradient for Weight $w_1$**: 
  $$\dfrac{\partial L}{\partial w_1} = -0.3090 \times 3.0 = -0.9270 \quad (\text{PyTorch prints: } -0.9270)$$
* **Gradient for Weight $w_2$**: 
  $$\dfrac{\partial L}{\partial w_2} = -0.3090 \times 2.0 = -0.6180 \quad (\text{PyTorch prints: } -0.6180)$$
* **Gradient for Weight $w_3$**: 
  $$\dfrac{\partial L}{\partial w_3} = -0.3090 \times 1.0 = -0.3090 \quad (\text{PyTorch prints: } -0.3090)$$
* **Gradient for Weight $w_4$**: 
  $$\dfrac{\partial L}{\partial w_4} = -0.3090 \times 3.0 = -0.9270 \quad (\text{PyTorch prints: } -0.9270)$$
* **Gradient for Weight $w_5$**: 
  $$\dfrac{\partial L}{\partial w_5} = -0.3090 \times 0.0 = 0.0000 \quad (\text{PyTorch prints: } 0.0000)$$
* **Gradient for Weight $w_6$**: 
  $$\dfrac{\partial L}{\partial w_6} = -0.3090 \times 4.15 \approx -1.2824 \quad (\text{PyTorch prints: } -1.2823)$$
* **Gradient for Bias $b$**: 
  $$\dfrac{\partial L}{\partial b} = -0.3090 \times 1.0 = -0.3090 \quad (\text{PyTorch prints: } -0.3090)$$

(**Note**: The lecture slides rounded the multiplier $\hat{y} - y \approx -0.31$, resulting in slightly rounded hand-worked gradients of $[-0.93, -0.62, -0.31, -0.93, 0.00, -1.2865, -0.31]$).

#### 4.2.4. Step 4 - Parameter Update

Once the gradients are populated, we call `optimizer.step()`. The optimizer loops through all registered parameters and updates their values according to the SGD formula:

$$\overrightarrow{\theta}_{new} = \overrightarrow{\theta}_{old} - \eta \cdot \nabla_{\overrightarrow{\theta}} L$$

```python
# Apply the computed gradients to update weights and bias
optimizer.step()

# Inspect updated model parameters
print_model_parameters(percy)
```

Because our learning rate is $\eta = 1.0$, the parameter update simplifies to subtracting the gradient vector directly from our original weight and bias vectors:
* **Updated Weight $w_1$**: 
  $$2.5 - (-0.9270) = 3.4270 \quad (\text{PyTorch: } 3.4270)$$
* **Updated Weight $w_2$**: 
  $$-5.0 - (-0.6180) = -4.3820 \quad (\text{PyTorch: } -4.3820)$$
* **Updated Weight $w_3$**: 
  $$-1.2 - (-0.3090) = -0.8910 \quad (\text{PyTorch: } -0.8910)$$
* **Updated Weight $w_4$**: 
  $$0.5 - (-0.9270) = 1.4270 \quad (\text{PyTorch: } 1.4270)$$
* **Updated Weight $w_5$**: 
  $$2.0 - 0.0000 = 2.0000 \quad (\text{PyTorch: } 2.0000)$$
* **Updated Weight $w_6$**: 
  $$0.7 - (-1.2823) = 1.9823 \quad (\text{PyTorch: } 1.9823)$$
* **Updated Bias $b$**: 
  $$0.1 - (-0.3090) = 0.4090 \quad (\text{PyTorch: } 0.4090)$$

These updated weights and biases align perfectly with our theoretical calculations.

### 4.3. Code-to-Math Alignment and Verification

#### 4.3.1. Numerical Comparison Table

To synthesize this section and verify our work, we look at a side-by-side comparison of the initial parameters, computed gradients, and updated parameters between our theoretical hand-worked derivations and the automated PyTorch execution:

| Parameter | Initial Value | Hand-Worked Gradient (Rounded $\hat{y}-y = -0.31$) | PyTorch Gradient (High Precision) | Hand-Worked Update ($\eta=1.0$, Rounded) | PyTorch Updated Value ($\eta=1.0$, High Precision) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weight $w_1$** | $2.5$ | $-0.93$ | $-0.9270$ | $3.43$ | $3.4270$ |
| **Weight $w_2$** | $-5.0$ | $-0.62$ | $-0.6180$ | $-4.38$ | $-4.3820$ |
| **Weight $w_3$** | $-1.2$ | $-0.31$ | $-0.3090$ | $-0.89$ | $-0.8910$ |
| **Weight $w_4$** | $0.5$ | $-0.93$ | $-0.9270$ | $1.43$ | $1.4270$ |
| **Weight $w_5$** | $2.0$ | $0.00$ | $0.0000$ | $2.00$ | $2.0000$ |
| **Weight $w_6$** | $0.7$ | $-1.2865$ | $-1.2823$ | $1.9865$ | $1.9823$ |
| **Bias $b$** | $0.1$ | $-0.31$ | $-0.3090$ | $0.41$ | $0.4090$ |

