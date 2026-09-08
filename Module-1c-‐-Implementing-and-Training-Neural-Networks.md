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
