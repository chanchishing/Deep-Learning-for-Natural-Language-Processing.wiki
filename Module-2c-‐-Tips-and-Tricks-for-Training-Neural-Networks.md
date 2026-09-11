# 1. Regularization Techniques for Neural Networks

Training deep neural networks for Natural Language Processing (NLP) involves optimizing millions—or billions—of parameters. In practice, standard optimization can easily lead to a state where the network memorizes the training data rather than learning underlying linguistic patterns. Regularization encompasses a set of techniques designed to prevent this behavior, ensuring that trained models generalize effectively to unseen evaluation and test data.

## 1.1 Overfitting: Definition, Diagnostics, and Root Causes

### 1.1.1 Definition and Generalization Gap
Overfitting is an undesirable learning behavior wherein a neural network achieves high predictive performance on the training dataset but performs poorly on new, unobserved data (such as the development or test sets). 

From a statistical perspective, the goal of machine learning is to minimize expected risk over the true underlying data distribution. Since the true distribution is inaccessible, we minimize empirical risk over a finite training set. The difference between empirical loss on the training set and expected loss on validation data is defined as the **generalization gap**:

$$\text{Generalization Gap} = \mathcal{L}_{\text{dev}}(\overrightarrow{\theta}) - \mathcal{L}_{\text{train}}(\overrightarrow{\theta})$$

where $\overrightarrow{\theta}$ represents the vectorized parameters of the network, $\mathcal{L}\_{\text{train}}(\overrightarrow{\theta})$ denotes the empirical training loss, and $\mathcal{L}\_{\text{dev}}(\overrightarrow{\theta})$ denotes the validation/development loss. A small generalization gap indicates robust generalization, whereas a rapidly expanding generalization gap signals severe overfitting.

### 1.1.2 Diagnostic Curves: Training Loss vs. Development Loss Behavior
Overfitting is diagnosed empirically by tracking loss curves over training epochs:

* **Initial Phase**: During early epochs, both training loss $\mathcal{L}\_{\text{train}}(\overrightarrow{\theta})$ and development loss $\mathcal{L}\_{\text{dev}}(\overrightarrow{\theta})$ decrease concurrently as the model captures general structural features of the data.
* **Inflection Point**: Beyond a specific training threshold (e.g., around epoch 30 in typical baseline runs), the trajectories diverge.
* **Overfitting Phase**: Training loss continues a monotonic decline toward zero as the network fits fine-grained noise and dataset-specific artifacts. Simultaneously, development loss begins to increase monotonically.

### 1.1.3 Primary Causes: Model Capacity vs. Dataset Size
Overfitting fundamentally stems from an imbalance between model expressive power and available supervision signal:

1. **Excessive Model Capacity**: A model with too little capacity (too few parameters or shallow architecture) suffers from underfitting and cannot capture complex linguistic relationships. Conversely, a model with excessive capacity has sufficient degrees of freedom to memorize noise and exact training instances.
2. **Insufficient Training Data Size**: When the dataset size $N$ is small relative to model parameter dimension $|\overrightarrow{\theta}|$, the empirical data sample does not adequately cover the true distribution, encouraging memorization over general feature extraction.

## 1.2 Overview of Mitigation Strategies

### 1.2.1 Model Capacity Reduction
The most direct approach to prevent memorization is constraining network expressive power by reducing the number of layers or hidden units per layer. By limiting $|\overrightarrow{\theta}|$, the network is structurally forced to learn compact, high-utility representations rather than memorizing individual training instances.

### 1.2.2 Dataset Expansion (Data Augmentation & Multitask Learning)
Increasing the volume and diversity of training signals expands empirical coverage of the data distribution:
* **Data Augmentation**: Generating synthetic training examples through domain-specific transformations (e.g., back-translation, token substitution, or noise injection).
* **Multitask Training**: Jointly training the network across multiple related NLP tasks simultaneously. Shared representations must satisfy requirements for diverse objectives, preventing the model from fitting task-specific noise.

### 1.2.3 Weight Penalties (L1/L2 Weight Regularization and Weight Constraints)
Weight penalties discourage large parameter magnitudes by incorporating an explicit penalty term into the objective function:

$$\mathcal{L}_{\text{regularized}}(\overrightarrow{\theta}) = \mathcal{L}_{\text{data}}(\overrightarrow{\theta}) + \lambda R(\overrightarrow{\theta})$$

where $\lambda > 0$ is a scalar regularization hyperparameter.

* **L2 Regularization (Ridge / Weight Decay)**: Penalizes the squared L2-norm of the parameters:
  
  $$R_{L2}(\overrightarrow{\theta}) = \dfrac{1}{2} \sum\limits_{i=1}^{K} w_i^2$$

* **L1 Regularization (Lasso)**: Penalizes the absolute values of parameters, inducing sparsity:

  $$R_{L1}(\overrightarrow{\theta}) = \sum\limits_{i=1}^{K} |w_i|$$

* **Weight Constraints**: Explicitly clip or project parameter vectors $\overrightarrow{w}$ onto a bounded sphere such that $\|\overrightarrow{w}\|_2 \le c$, preventing parameter growth.

## 1.3 Dropout Regularization

### 1.3.1 Core Mechanism: Random Unit and Connection Dropping
Introduced by Srivastava et al. (2014), dropout is a computationally efficient regularization technique that temporarily deactivates a randomly selected subset of hidden units (and their associated incoming and outgoing connections) during each forward training pass.

For a layer with activation vector $\overrightarrow{h}$, dropout applies a randomized element-wise binary mask vector $\overrightarrow{m}$:

$$\begin{alignat*}{4}
&& m_i &\sim \text{Bernoulli}(1 - p) && \text{for each unit } i \\
&& \widetilde{\overrightarrow{h}} &= \overrightarrow{m} \odot \overrightarrow{h} && \text{where } \odot \text{ denotes element-wise Hadamard product}
\end{alignat*}$$

where $p \in (0, 1)$ represents the dropout probability (the probability of dropping a unit). The selection of deactivated units is re-sampled independently for each training example or mini-batch.

### 1.3.2 Theoretical View: Ensemble Approximation of Thin Networks
Dropout prevents unit co-adaptation—a condition where specific neurons rely on the presence of other specific neurons to fix errors. 

Mathematically, applying dropout to a network with $N$ units effectively samples from an ensemble of $2^N$ distinct "thin" sub-networks with shared parameters. Training with dropout simulates training this exponential collection of sub-networks simultaneously. At inference time, rather than explicitly averaging predictions across $2^N$ models, the full unthinned network is executed with scaled weights (or scaled activations during training via *Inverted Dropout*), providing an efficient deterministic approximation of ensemble model averaging.

### 1.3.3 Dropout Probability ($p$) Hyperparameter Tuning
The dropout rate $p$ is a critical hyperparameter tuned on the validation set:
* Typical values range from $p = 0.1$ (light regularization for large datasets or shallow layers) up to $p = 0.5$ or $p = 0.7$ (strong regularization for dense, high-capacity layers).
* Setting $p$ too high induces underfitting by starving the network of information capacity, whereas setting $p$ too low renders regularization ineffective against overfitting.

### 1.3.4 PyTorch Paradigm: Training Mode (`model.train()`) vs. Evaluation Mode (`model.eval()`)
In PyTorch, dropout is implemented via the `nn.Dropout(p)` module. Because dropout alters network behavior between training and testing, explicit mode switching is required:

* **Training Mode (`model.train()`)**: Activates random mask sampling $\overrightarrow{m} \sim \text{Bernoulli}(1 - p)$ and scales active activations by $\dfrac{1}{1-p}$ (Inverted Dropout) to preserve expected activation magnitude.
* **Evaluation Mode (`model.eval()`)**: Deactivates stochastic masking entirely, allowing activations to pass deterministically without dropping units.

```python
import torch
import torch.nn as nn

# Define a simple module with Dropout
class TextClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout_rate=0.3):
        super(TextClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out = self.dropout(out)  # Behavior depends on model.train() vs model.eval()
        out = self.fc2(out)
        return out

# Execution Paradigm
model = TextClassifier(input_dim=100, hidden_dim=50, num_classes=2, dropout_rate=0.3)

# 1. Training Phase
model.train()  # Activates nn.Dropout
# Forward pass, loss computation, backward pass, optimizer step...

# 2. Evaluation Phase
model.eval()   # Deactivates nn.Dropout for deterministic inference
with torch.no_grad():
    # Forward pass on development/test set...
    pass
```

## 1.4 Early Stopping

### 1.4.1 Mechanics and the Patience Hyperparameter
Early stopping is an algorithmic regularization strategy that monitors model performance on a held-out validation/development dataset throughout training and halts the training process once evaluation metrics stop improving.

The core mechanism relies on a hyperparameter called **patience** ($\tau$):
1. Evaluate validation performance (e.g., validation loss or accuracy) at the end of each training epoch or checkpoint interval.
2. Track the historical best validation performance $\mathcal{L}\_{\text{best}}$ and preserve the corresponding model parameter weights $\overrightarrow{\theta}\_{\text{best}}$.
3. Maintain a step counter $k$ tracking consecutive evaluation steps without metric improvement.
4. If an evaluation step yields no improvement over $\mathcal{L}\_{\text{best}}$, increment $k \leftarrow k + 1$. If performance improves, reset $k \leftarrow 0$ and update $\overrightarrow{\theta}\_{\text{best}}$.
5. Terminate training when $k = \tau$ (patience limit reached), and restore parameter weights $\overrightarrow{\theta}\_{\text{best}}$ as the final model.

### 1.4.2 Dual Benefits: Preventing Overfitting and Saving Compute Time
Early stopping provides two distinct operational advantages:
1. **Regularization**: Halts parameter updates before the network enters the severe overfitting regime, preserving optimal generalization capacity.
2. **Compute Efficiency**: Significantly reduces GPU time and energy expenditure by eliminating redundant epochs after model convergence.

### 1.4.3 Comparison: Patience-Based Stopping vs. Fixed Max-Epoch Checkpointing
An alternative paradigm is training for a fixed total duration (e.g., maximum limit of $M = 500$ epochs) and selecting the checkpoint corresponding to the lowest development loss.

* **Patience-Based Early Stopping**: Dynamically terminates execution as soon as degradation is sustained for $\tau$ steps. Achieves regularization and saves computational runtime.
* **Fixed Max-Epoch Checkpointing**: Executes all $M$ epochs regardless of validation loss behavior, selecting $\overrightarrow{\theta}_{\text{best}}$ post-hoc. While it achieves equivalent model regularization, it forfeits computational efficiency by running unneeded epochs past convergence.


# 2. Optimization Algorithms

## 2.1 Limitations of Vanilla Stochastic Gradient Descent (SGD)

### 2.1.1 Standard SGD Update Mechanics
In standard training of neural networks, parameters are updated iteratively using Stochastic Gradient Descent (SGD). Given a vector of trainable weights $\overrightarrow{w} \in \mathbb{R}^d$ and an objective loss function $L(\overrightarrow{w})$, the gradient vector at step $t$ is computed as:

$$\overrightarrow{g}_t = \nabla_{\overrightarrow{w}} L(\overrightarrow{w}_t)$$

The vanilla SGD update rule modifies model parameters by taking a step in the direction opposite to the gradient vector:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \eta \overrightarrow{g}_t$$

where $\eta > 0$ denotes the global scalar learning rate.

### 2.1.2 Challenges: Fixed Learning Rate, Slow Convergence, and Oscillations
While straightforward to implement, vanilla SGD exhibits significant drawbacks during neural network optimization:

1. **Hyperparameter Sensitivity of Learning Rate ($\,\eta\,$)**: Setting $\eta$ too small leads to extremely slow convergence, making training computationally prohibitive. Conversely, setting $\eta$ too large causes the update steps to overshoot local minima, inducing training instability or divergence.
2. **Uniform Scaling Across Dimensions**: Vanilla SGD applies identical learning rate scaling $\eta$ to all parameter dimensions regardless of gradient magnitudes along individual coordinate axes.
3. **Pathology of Oscillations in Ravines**: In ill-conditioned loss landscapes (such as steep ravines where surface curvature is far steeper in one dimension than another), SGD tends to oscillate back and forth across steep walls while making negligible progress along the gentle slope toward the minimum.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Vanilla SGD in PyTorch
model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop step
optimizer.zero_grad()
outputs = model(torch.randn(5, 10))
loss = outputs.sum()
loss.backward()
optimizer.step()
```

## 2.2 SGD with Momentum

### 2.2.1 Exponentially Weighted Averages of Gradients
To mitigate oscillations and accelerate convergence along persistent directions, SGD with momentum incorporates historical gradient trajectory into current parameter updates. The algorithm maintains an exponentially weighted moving average of past gradient vectors, termed the velocity vector $\overrightarrow{v}_t$.

The update equations at iteration step $t$ are defined as:

$$\overrightarrow{v}_t = \gamma \overrightarrow{v}_{t-1} + \eta \overrightarrow{g}_t$$

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \overrightarrow{v}_t$$

where $\gamma \in [0, 1)$ represents the momentum decay factor (typically set to $0.9$).

### 2.2.2 Mathematical Intuition and Smoothing Gradient Trajectories
The mathematical intuition behind momentum mirrors a heavy ball rolling down a hilly loss surface:
* **Oscillation Suppression**: In directions where gradients frequently flip signs (e.g., across steep ravine walls), successive terms in $\overrightarrow{v}_t$ cancel each other out, dampening unwanted lateral oscillations.
* **Accumulated Acceleration**: In directions where gradients consistently point in the same direction, historical gradients accumulate, accelerating velocity along the ravine floor toward the minimum.

### 2.2.3 Momentum Hyperparameter ($\,\gamma\,$)
The hyperparameter $\gamma$ determines the effective memory horizon of past gradients. Expanding $\overrightarrow{v}_t$ unrolls the weighted contribution of historical steps:

$$\overrightarrow{v}_t = \eta \sum\limits_{k=0}^{t} \gamma^{t-k} \overrightarrow{g}_k$$

A larger $\gamma$ retains longer gradient history, providing smoother update paths in noisy stochastic settings. In PyTorch, momentum is integrated directly into `torch.optim.SGD`.

```python
# SGD with Momentum in PyTorch
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

## 2.3 Adaptive Learning Rate Optimizers

### 2.3.1 AdaDelta: Dynamic Parameter-Specific Learning Rates
Rather than relying on a single global learning rate for all parameters throughout training, adaptive optimizers adjust step sizes independently per parameter based on historical update magnitudes.

**AdaDelta** (Zeiler, 2012) dynamically adapts learning rates using parameter-specific gradient statistics:
* Learning rate scale decreases for parameters receiving large historical gradients to prevent instability.
* Learning rate scale increases for parameters receiving sparse or small historical gradients to sustain progress.
* AdaDelta eliminates the need to manually tune a global baseline learning rate, reducing sensitivity to initial hyperparameter settings.

### 2.3.2 Adam (Adaptive Moment Estimation): Strengths and Memory Efficiency
**Adam** (Kingma & Ba, 2014) combines the principles of Momentum (tracking 1st moment of gradients) and RMSprop/AdaDelta (tracking 2nd uncentered moment of gradients).

For gradient vector $\overrightarrow{g}_t$, Adam computes biased estimates of the first moment $\overrightarrow{m}_t$ and second moment $\overrightarrow{v}_t$:

$$\overrightarrow{m}_t = \beta_1 \overrightarrow{m}_{t-1} + (1 - \beta_1) \overrightarrow{g}_t$$

$$\overrightarrow{v}_t = \beta_2 \overrightarrow{v}_{t-1} + (1 - \beta_2) \overrightarrow{g}_t^2$$

To correct initial bias toward zero (since $\overrightarrow{m}_0 = \overrightarrow{0}$ and $\overrightarrow{v}_0 = \overrightarrow{0}$), bias-corrected estimates are computed:

$$\hat{\overrightarrow{m}}_t = \dfrac{\overrightarrow{m}_t}{1 - \beta_1^t}$$

$$\hat{\overrightarrow{v}}_t = \dfrac{\overrightarrow{v}_t}{1 - \beta_2^t}$$

The weight update rule is given by:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \dfrac{\eta}{\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon} \odot \hat{\overrightarrow{m}}_t$$

where $\epsilon > 0$ (typically $10^{-8}$) prevents division by zero, and $\odot$ represents element-wise multiplication.

**Key Advantages of Adam**:
* **Computational & Memory Efficiency**: Requires only first-order gradients and minimal memory footprint ($\mathcal{O}(d)$ auxiliary storage for $\overrightarrow{m}_t$ and $\overrightarrow{v}_t$).
* **Suitability for Large-Scale NLP**: Highly efficient for high-dimensional parameter spaces and large dataset sizes.

### 2.3.3 Performance Limitations of Adam relative to SGD with Momentum
Despite its popularity, standard Adam exhibits notable limitations:
* On certain datasets and tasks (such as computer vision benchmarks or specific sequence modeling tasks), standard Adam may converge faster initially but yield worse final generalization error compared to SGD with Momentum.
* One key root cause identified in optimization research lies in the interaction between adaptive learning rate mechanisms and traditional weight decay ($L_2$ regularization).

```python
# Standard Adam in PyTorch
optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
```

## 2.4 AdamW Optimizer

### 2.4.1 The Non-Equivalence of L2 Regularization and Weight Decay in Adaptive Methods
In standard SGD, adding an $L_2$ regularization penalty $\dfrac{\lambda}{2} \|\overrightarrow{w}\|^2$ to the loss function $L(\overrightarrow{w})$ is mathematically identical to applying explicit weight decay:

$$\begin{alignat*}{4}
&& \nabla_{\overrightarrow{w}} \left( L(\overrightarrow{w}) + \dfrac{\lambda}{2} \|\overrightarrow{w}\|^2 \right) &= \nabla_{\overrightarrow{w}} L(\overrightarrow{w}) + \lambda \overrightarrow{w} && \text{Compute gradient of regularized loss} \\
&& \overrightarrow{w}_{t+1} &= \overrightarrow{w}_t - \eta \left( \overrightarrow{g}_t + \lambda \overrightarrow{w}_t \right) && \text{Substitute into SGD update step} \\
&& &= (1 - \eta \lambda) \overrightarrow{w}_t - \eta \overrightarrow{g}_t && \text{Rearrange terms to isolate weight decay}
\end{alignat*}$$

However, **Loshchilov & Hutter (2017)** demonstrated that $L_2$ regularization and weight decay are **not equivalent** when applied to adaptive gradient algorithms like Adam!

When $L_2$ regularization is added to loss in standard Adam, the decay term $\lambda \overrightarrow{w}_t$ gets incorporated directly into the gradient $\overrightarrow{g}_t$, and subsequently into the moment estimates $\overrightarrow{m}_t$ and $\overrightarrow{v}_t$. Consequently, the effective weight decay rate gets divided by $\sqrt{\hat{\overrightarrow{v}}_t}$:
* Weights with large historical gradients experience **suppressed / weakened weight decay**.
* Weights with small historical gradients experience **excessive weight decay**.

### 2.4.2 Decoupled Weight Decay Implementation
To fix this flaw, **AdamW** decouples weight decay from the gradient update calculations. In AdamW, weight decay is applied directly to the parameters outside of the moment accumulation steps:

$$\overrightarrow{w}_{t+1} = (1 - \eta \lambda) \overrightarrow{w}_t - \dfrac{\eta}{\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon} \odot \hat{\overrightarrow{m}}_t$$

### 2.4.3 Generalization Advantages over Standard Adam
By restoring uniform weight decay across all parameters regardless of gradient scale, AdamW significantly improves model generalization and training stability. As a result, AdamW has become the default optimizer for modern transformer-based NLP architectures (e.g., BERT, GPT series).

```python
# AdamW in PyTorch (Recommended for Transformers & Deep NLP Models)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
```

## 2.5 Practical Optimizer Selection Criteria

Selecting the optimal optimization algorithm requires empirical evaluation on the validation dataset:

1. **No Single Universal Winner**: No single optimization algorithm guarantees superior performance across all neural network architectures and datasets.
2. **Empirical Benchmarking Protocol**:
   * Begin with **AdamW** as a robust default for Transformer models and deep NLP architectures due to fast convergence and proper weight decay behavior.
   * Evaluate **SGD with Momentum** with careful learning rate scheduling when seeking peak generalization performance on computer vision or standard feedforward/recurrent tasks.
   * Compare multiple optimizers on the development set (`val_loss` / validation metrics) to select the final training configuration.

PyTorch provides ready-to-use implementations of these algorithms in `torch.optim`:

```python
# Standard Optimizer Choices in PyTorch
sgd_optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adadelta_optimizer = optim.Adadelta(model.parameters(), lr=1.0)
adam_optimizer = optim.Adam(model.parameters(), lr=0.001)
adamw_optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
```
