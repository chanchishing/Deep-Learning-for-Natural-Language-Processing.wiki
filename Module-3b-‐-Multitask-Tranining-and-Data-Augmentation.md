## 1. Overview and Foundations of Multitask Training (MTL)

### 1.1 Definition and Core Motivation
Multitask Training (MTL) is a learning paradigm in Natural Language Processing (NLP) where a neural network is trained to optimize multiple objective functions simultaneously across two or more tasks. Emerging as a popular methodology around 2017 prior to the widespread dominance of single-task fine-tuning pipelines, MTL serves as a primary tool for enabling deep learning models to perform effectively in low-resource settings.

#### 1.1.1 Main Tasks vs. Auxiliary Tasks in Low-Resource Settings
In practical NLP scenarios, developers frequently encounter target applications characterized by a severe shortage of annotated data—referred to as the **main task** (or target task). Training a high-capacity deep neural network exclusively on a tiny dataset for the main task often leads to severe overfitting and poor generalization.

To mitigate data scarcity, MTL leverages one or more **auxiliary tasks** (or helping tasks) for which richer, higher-volume annotated datasets exist. By optimizing a joint loss function over both main and auxiliary objectives, the network transfers general linguistic knowledge and representations from the data-rich auxiliary tasks to boost performance on the main target task.

#### 1.1.2 Multitask Training (Simultaneous) vs. Pre-training & Fine-tuning (Sequential)
While both Multitask Training and Pre-training/Fine-tuning frameworks aim to improve low-resource target task performance using transfer learning, they differ fundamentally in their temporal execution:

* **Multitask Training (Simultaneous Transfer)**: The model sees and updates its parameters on the main task and all auxiliary tasks at the exact same time during a single training process. The total loss is computed as a weighted sum of individual task losses:

$$L_{\text{total}} = \sum\limits_{i=1}^{T} \alpha_i \cdot L_i$$

where $T$ denotes the total number of tasks, $L_i$ represents the task-specific loss, and $\alpha_i$ represents the scalar weight coefficient assigned to task $i$.

The total gradient with respect to the shared encoder parameters $\theta$ is derived as follows:

$$\begin{alignat*}{4}
&& \nabla_{\theta} L_{\text{total}} &= \nabla_{\theta} \left( \sum\limits_{i=1}^{T} \alpha_i \cdot L_i(\theta, \phi_i) \right) && \text{Definition of joint multitask loss} \\
&& &= \sum\limits_{i=1}^{T} \alpha_i \cdot \nabla_{\theta} L_i(\theta, \phi_i) && \text{Linearity of the gradient operator } \nabla_{\theta} \\
\end{alignat*}$$

* **Pre-training & Fine-tuning (Sequential Transfer)**: The model first observes a data-rich source task (e.g., Masked Language Modeling) during pre-training to learn general language representations, and subsequently adapts its parameters on the target task during a second, sequential fine-tuning phase.

| Trait | Multitask Training (MTL) | Pre-training & Fine-tuning |
| :--- | :--- | :--- |
| **Exposure Timing** | Main and auxiliary tasks are trained **simultaneously**. | Source task and target task are trained **sequentially**. |
| **Objective Function** | Single joint multi-objective loss function. | Separate loss functions for pre-training and fine-tuning stages. |
| **Primary Goal** | Joint feature learning, overfitting prevention, parameter sharing. | General linguistic representation learning followed by task adaptation. |

### 1.2 Data Characteristics and Model Setup

#### 1.2.1 Non-Overlapping Datasets and Disjoint Annotations
A common misconception regarding multitask training is that every input example must possess annotations for all target tasks (e.g., a single sentence labeled for both Part-of-Speech tagging and Sentiment Analysis).

In standard NLP multitask training, datasets across different tasks can be **completely disjoint**. An input instance belonging to dataset $D_A$ for Task A does not need any corresponding annotation for Task B, and vice versa:

$$D_{\text{total}} = D_1 \cup D_2 \cup \dots \cup D_T, \quad \text{where } D_i \cap D_j = \emptyset \text{ for } i \neq j$$

#### 1.2.2 Multi-Head Architecture Overview
To process disjoint datasets, standard MTL architectures utilize a **shared representation encoder** (backbone) combined with **task-specific output layers** (often termed output heads).

Given an input feature vector $\overrightarrow{x}$, the shared encoder $f_{\theta}$ projects the input into a shared latent representation vector $\overrightarrow{h}$:

$$\overrightarrow{h} = f_{\theta}(\overrightarrow{x})$$

The task-specific output layer $g_{\phi_k}$ corresponding to task $k$ then maps the shared representation vector $\overrightarrow{h}$ to the final prediction vector $\overrightarrow{y}_k$:

$$\overrightarrow{y}_k = g_{\phi_k}(\overrightarrow{h}) = g_{\phi_k}\left(f_{\theta}(\overrightarrow{x})\right)$$

During mini-batch gradient updates, the system tracks which task the current input batch belongs to, selecting the corresponding output head $g_{\phi_k}$ for computing loss and executing backpropagation.

### 1.3 Hypotheses on Why Multitask Training Works

#### 1.3.1 Implicit Data Augmentation and Feature Selection
Several theoretical hypotheses explain the empirical success of multitask training in NLP:

* **Implicit Data Augmentation**: If a main task contains only $N\_{\text{main}} = 100$ examples while an auxiliary task contains $N_{\text{aux}} = 1,000,000$ examples, the shared encoder parameters $\theta$ are updated over $1,000,100$ total instances. This effectively expands the sample space from which shared representations are extracted.
* **Focusing Attention / Feature Selection**: Training across multiple tasks forces the shared encoder to learn which features are universally informative (such as stop-word patterns or syntactic dependencies) and which features represent task-specific noise.

#### 1.3.2 Regularization and Overfitting Mitigation
When a high-capacity model is trained solely on a small main task dataset, it rapidly memorizes specific sample details, resulting in high variance and overfitting.

Multitask learning functions as an effective **implicit regularization technique**. Because the shared weights $\theta$ must simultaneously satisfy objectives $L_1, L_2, \dots, L_T$, the parameter space is constrained to regions that represent generalizable linguistic structures, reducing the likelihood of fitting task-specific noise.

### 1.4 Benefits and Practical Integration

#### 1.4.1 Sample Efficiency and Parameter Compression for Mobile/Edge Deployment
MTL provides two major operational advantages in deployment:

1. **High Sample Efficiency**: By utilizing auxiliary task data, the main task achieves target accuracy thresholds with significantly fewer labeled target training examples.
2. **Parameter Compression**: Rather than hosting $T$ distinct, individual models for $T$ downstream tasks—which scales total parameter memory footprint linearly as $O\left(T \cdot |\theta|\right)$—a multitask model retains a single shared backbone, scaling memory footprint as $O\left(|\theta| + \sum\limits_{i=1}^T |\phi_i|\right)$. This massive parameter compression is crucial for deploying NLP systems on resource-constrained mobile and edge devices.

#### 1.4.2 Combining Pre-training, Fine-tuning, and Multitask Workflows
Pre-training, fine-tuning, and multitask learning are highly complementary and can be combined seamlessly:

* **Multitask Pre-training**: Pre-training a backbone model on multiple self-supervised or supervised objectives simultaneously. For instance, BERT undergoes multitask pre-training using two objectives: Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).
* **Multitask Fine-tuning**: Fine-tuning a pre-trained backbone model on multiple target downstream tasks at the same time. This prevents the pre-trained weights from catastrophically forgetting general knowledge or overfitting when fine-tuning on a small single downstream task dataset.

## 2. Parameter Sharing Architectures for Multitask Training

When designing a Multitask Training (MTL) system in NLP, the primary architectural decision is determining how model parameters are shared across tasks. Shared parameters learn representations from all constituent tasks, whereas task-specific parameters learn strictly from their respective datasets. Selecting an appropriate parameter sharing strategy determines how effectively knowledge is transferred across tasks while mitigating task interference.

### 2.1 Hard Parameter Sharing
Hard parameter sharing is the most widely used approach in multitask deep learning. In this setup, a fixed set of hidden layers is shared directly across all tasks, while task-specific parameters are restricted to higher output layers or dedicated heads.

Hard parameter sharing acts as a strong regularizer: because the shared parameters must process training instances from multiple tasks, the effective volume and diversity of training data observed by these parameters increase, significantly reducing the risk of overfitting on any single task.

#### 2.1.1 Shared Backbones with Task-Specific Output Heads
The standard implementation of hard parameter sharing consists of a shared encoder backbone followed by independent task-specific output heads:

* **Shared Backbone Layers**: Lower and middle layers (such as Transformer encoder blocks or BiLSTM layers) process input features $\overrightarrow{x}$ to generate a unified shared representation vector $\overrightarrow{h}$:

$$\overrightarrow{h} = f_{\theta}(\overrightarrow{x})$$

where $\theta$ represents the set of shared backbone parameters trained on data from all tasks.

* **Task-Specific Heads**: Dedicated linear projection layers or shallow feedforward networks map the shared representation $\overrightarrow{h}$ to task-specific prediction vectors:

$$\overrightarrow{y}_A = g_{\phi_A}(\overrightarrow{h}), \quad \overrightarrow{y}_B = g_{\phi_B}(\overrightarrow{h}), \quad \overrightarrow{y}_C = g_{\phi_C}(\overrightarrow{h})$$

where $\phi_A, \phi_B, \phi_C$ denote parameter sets updated exclusively by gradients backpropagated from Task A, Task B, and Task C respectively.

#### 2.1.2 Fully Shared Parameter Models with Task Indicator Tokens
An alternative form of hard parameter sharing shares 100% of the model parameters across all tasks, eliminating distinct task-specific output heads altogether:

* **Architecture**: A single unified network processes inputs and generates outputs using identical parameter weights regardless of the task.
* **Task Indicator Tokens**: Because the model architecture lacks separate output heads to differentiate between tasks, a special task indicator token (such as `<Task_A>`, `<Task_B>`, or `<Translate_EN_DE>`) is prepended to the input sequence:

$$\overrightarrow{x}\_{\text{input}} = [\text{Task ID}, x_1, x_2, \dots, x_N]$$

The task indicator token conditions the self-attention mechanisms and hidden states, signaling to the network which task transformation or prediction format to execute for the given input sequence.

### 2.2 Soft Parameter Sharing
In soft parameter sharing, every task maintains its own distinct neural network with its own complete set of parameters. Rather than forcing hard parameter equality across tasks, parameters across task-specific models are encouraged to be close to one another via distance regularization constraints added to the joint loss function.

#### 2.2.1 Task-Specific Models with Distance Regularization
For a two-task system with model parameter vectors $\overrightarrow{\theta}_A$ and $\overrightarrow{\theta}_B$ for Task A and Task B respectively, soft parameter sharing minimizes task losses while simultaneously penalizing the distance between $\overrightarrow{\theta}_A$ and $\overrightarrow{\theta}_B$:

$$L_{\text{total}}(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B) = L_A(\overrightarrow{\theta}_A) + L_B(\overrightarrow{\theta}_B) + \lambda \cdot \Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B)$$

where $\Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B)$ represents a parameter distance penalty function, and $\lambda$ is a regularization hyperparameter.

Common choices for the distance penalty function $\Omega$ include:
* **$L_2$ Distance Penalty**:

$$\Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B) = \|\overrightarrow{\theta}_A - \overrightarrow{\theta}_B\|_2^2 = \sum\limits_{i} \left(\theta_{A,i} - \theta_{B,i}\right)^2$$

* **Trace Norm / Matrix Norm Penalties**: Penalizing differences in weight matrix representations to allow partial subspace alignment.

#### 2.2.2 Combining Hard and Soft Parameter Sharing
Hard and soft parameter sharing strategies are not mutually exclusive and can be combined within a hybrid architecture. For instance, lower encoder layers processing low-level syntactic structures can utilize hard parameter sharing, while upper semantic layers maintain separate task models joined by soft distance constraints.

### 2.3 Automated Parameter Sharing and Architecture Learning
Manually designing which layers to share and which layers to keep task-specific requires extensive trial-and-error. Automated parameter sharing approaches learn optimal task interactions and sharing topologies dynamically during training.

#### 2.3.1 Fully Adaptive Feature Sharing (Lu et al., 2016)
Fully Adaptive Feature Sharing (Lu et al., 2016) dynamically builds a branched multitask network topology starting from a narrow architecture:

* **Dynamic Branching**: At each layer, the algorithm evaluates task relationships and dynamically decides whether tasks should share feature representations or branch into separate task-specific channels.
* **Task Grouping & Complexity Control**: Unrelated tasks that exhibit negative transfer are assigned to independent branches to prevent mutual interference, while a complexity regularization term penalizes unnecessary model growth.


#### 2.3.2 Cross-Stitch Networks (Misra et al., 2016)
Cross-Stitch Networks (Misra et al., 2016) connect separate task networks using learnable linear combination units ("cross-stitch units") at each layer:

Given hidden representation vectors $\overrightarrow{h}_A^{(l)}$ and $\overrightarrow{h}_B^{(l)}$ from layer $l$ of Task A and Task B networks, the cross-stitch unit computes blended feature inputs $\overrightarrow{\tilde{h}}_A^{(l)}$ and $\overrightarrow{\tilde{h}}_B^{(l)}$ for layer $l+1$:

$$
\begin{alignat*}{4}
&& \overrightarrow{\tilde{h}}_A^{(l)} &= \alpha_{AA} \cdot \overrightarrow{h}_A^{(l)} + \alpha_{BA} \cdot \overrightarrow{h}_B^{(l)} && \text{Linear feature blending for Task A} \\
&& \overrightarrow{\tilde{h}}_B^{(l)} &= \alpha_{AB} \cdot \overrightarrow{h}_A^{(l)} + \alpha_{BB} \cdot \overrightarrow{h}_B^{(l)} && \text{Linear feature blending for Task B} \\
\end{alignat*}
$$

The combination weights $\alpha_{ij}$ are parameters learned end-to-end via backpropagation:
* **Task Decoupling**: If $\alpha_{BA} \to 0$ and $\alpha_{AB} \to 0$, cross-task information flow is severed and the model automatically decouples into two independent single-task networks.
* **Hard Parameter Sharing Equivalent**: If $\alpha_{BA} \approx \alpha_{AA}$ and $\alpha_{AB} \approx \alpha_{BB}$, both tasks receive identical combined feature representations ($\overrightarrow{\tilde{h}}_A^{(l)} = \overrightarrow{\tilde{h}}_B^{(l)}$), operating equivalent to a shared backbone with hard parameter sharing.

#### 2.3.3 Sluice Networks (Ruder et al., 2017)
Sluice Networks (Ruder et al., 2017) generalize cross-stitch networks by extending automated learning to multiple architectural dimensions:

* **Subspace and Layer Sharing**: The network learns which specific layers, feature subspaces, and representations should be shared across tasks.
* **Optimal Representation Depth**: Sluice networks explicitly identify at which network depth the best input sequence representations are learned for each downstream task, providing a flexible framework for multi-task architecture learning in NLP.

## 3. Loss Formulation and Loss Weighting Strategies

When training a neural network on multiple tasks simultaneously, a fundamental challenge lies in balancing the individual loss functions. If a data-rich auxiliary task dominates gradient updates, the network may optimize for the auxiliary task while ignoring the low-resource target task. Conversely, if loss scales are mismatched, training can become unstable. This section details loss formulation strategies, ranging from static heuristics to adaptive, dynamic optimization methods.

### 3.1 Mathematical Formulation of Joint Multitask Loss

In a Multitask Training framework with $T$ distinct tasks, the primary goal is to optimize shared parameters $\theta$ along with task-specific parameters $\phi_1, \phi_2, \dots, \phi_T$.

The joint multi-objective optimization problem is defined as:
$$\min\limits_{\theta, \phi_1, \dots, \phi_T} L_{\text{total}}(\theta, \phi_1, \dots, \phi_T)$$

#### 3.1.1 Unweighted Joint Loss and Imbalance Challenges
The simplest approach to multitask loss formulation is the unweighted sum of individual task losses:
$$L_{\text{total}}(\theta, \phi_1, \dots, \phi_T) = \sum\limits_{i=1}^{T} L_i(\theta, \phi_i)$$

In practice, feeding raw unweighted losses into SGD or Adam leads to significant optimization imbalances due to two primary phenomena:

1. **Data Volume Disparity**: If auxiliary task $A$ contains $N_A = 1,000,000$ training instances while target task $B$ contains $N_B = 1,000$ instances, an unweighted stochastic mini-batch sampling routine will present $1000\times$ more gradient updates from task $A$. The shared weights $\theta$ will overfit to task $A$ and fail to acquire effective representations for task $B$.
2. **Loss Scale and Metric Incommensurability**: Different tasks utilize different loss functions operating on distinct scale ranges (e.g., Cross-Entropy loss for classification vs. Mean Squared Error or Cosine Distance for regression/embedding tasks). A task with a naturally large loss magnitude produces larger raw gradient vectors $\nabla_{\theta} L_i$, swamping the gradient signal of tasks with smaller loss magnitudes.

### 3.2 Static Data and Loss Balancing Techniques

To prevent auxiliary tasks from overwhelming the target task without modifying model architecture, practitioners apply static data sampling or manual scalar weighting coefficients.

#### 3.2.1 Data-Level Adjustments: Upsampling and Downsampling
Instead of modifying the loss equations directly, data-level balancing alters the mini-batch sampling frequencies across tasks during each epoch:

* **Upsampling (Target Task Over-sampling)**: The small target task dataset $D_{\text{target}}$ is repeated multiple times within a single epoch of the auxiliary task dataset $D_{\text{aux}}$. If $|D_{\text{aux}}| = 100 \cdot |D_{\text{target}}|$, $D_{\text{target}}$ is sampled with replacement so that $1$ training epoch includes $100$ iterations over $D_{\text{target}}$.
* **Downsampling (Auxiliary Task Sub-sampling)**: Only a random subset of the large auxiliary dataset $D_{\text{aux}}$ is processed per epoch. For example, each training epoch accesses only $25\%$ of $D_{\text{aux}}$ alongside $100\%$ of $D_{\text{target}}$.
* **Temperature-Scaled Probability Sampling**: The probability $p_i$ of selecting a mini-batch from task $i$ with dataset size $N_i$ is smoothed using a temperature hyperparameter $\tau$:
$$p_i = \dfrac{N_i^{1/\tau}}{\sum\limits_{j=1}^{T} N_j^{1/\tau}}$$
Setting $\tau = 1$ corresponds to standard proportional sampling, while $\tau \to \infty$ yields equal uniform sampling across all tasks regardless of dataset size.

#### 3.2.2 Static Weight Coefficients ($\alpha, \beta$) and Empirical Tuning
Static loss weighting introduces explicit non-negative scalar coefficients $\alpha_1, \alpha_2, \dots, \alpha_T$ into the joint loss function:
$$L_{\text{total}}(\theta, \phi_1, \dots, \phi_T) = \sum\limits_{i=1}^{T} \alpha_i \cdot L_i(\theta, \phi_i)$$

For a standard two-task scenario with main target task loss $L_{\text{main}}$ and auxiliary task loss $L_{\text{aux}}$, the loss is expressed as:
$$L_{\text{total}} = \alpha \cdot L_{\text{main}} + \beta \cdot L_{\text{aux}}$$

Because optimal coefficients $\alpha$ and $\beta$ depend heavily on dataset size ratios and relative loss scales, they are typically determined through empirical grid search or hyperparameter optimization evaluated on the validation development set ($D_{\text{val}}$) of the target task.

### 3.3 Adaptive and Dynamic Loss Weighting Methods

Manual tuning of static loss weights becomes intractable as the number of tasks $T$ grows. Dynamic loss weighting algorithms continuously adjust weight parameters $\alpha_i(t)$ at training step $t$ based on statistical feedback from training dynamics.

#### 3.3.1 Uncertainty-Based Weighting
Homoscedastic uncertainty weighting (Kendall et al., 2018) treats task weights as learnable parameters derived from task-dependent observation noise.

For a task $i$ with task-specific observation variance $\sigma_i^2$, the uncertainty-weighted loss is formulated as:

$$L_i(\theta, \phi_i, \sigma_i) = \dfrac{1}{2\sigma_i^2} \cdot L_i(\theta, \phi_i) + \ln(\sigma_i)$$

The multi-task dynamic joint objective across $T$ tasks is derived as:

$$
\begin{alignat*}{4}
&& L_{\text{total}}(\theta, \phi_1, \dots, \phi_T, \sigma_1, \dots, \sigma_T) &= \sum\limits_{i=1}^{T} \left( \dfrac{1}{2\sigma_i^2} \cdot L_i(\theta, \phi_i) + \ln(\sigma_i) \right) && \text{Sum of uncertainty-adjusted task losses} \\
\end{alignat*}
$$

* **Intuition**: If a task has high intrinsic noise (large $\sigma_i$), its weighting factor $\dfrac{1}{2\sigma_i^2}$ automatically decreases, preventing noisy signals from corrupting shared weights $\theta$. The regularization term $\ln(\sigma_i)$ prevents $\sigma_i \to \infty$.

#### 3.3.2 Task Difficulty Prioritization
Task difficulty weighting dynamically scales loss weights based on training progress. Tasks that exhibit higher relative error or slower convergence rates are assigned larger weights:
$$\alpha_i(t) = \left( 1 - \text{Accuracy}_i(t) \right)^\gamma$$
where $\gamma \ge 0$ is a focusing hyperparameter (similar to Focal Loss), concentrating optimization effort on difficult or unmastered tasks.

#### 3.3.3 Gradient Normalization (GradNorm)
GradNorm (Chen et al., 2018) dynamically balances multitask training by directly adjusting loss weights $\alpha_i(t)$ at each step to align backpropagated gradient magnitudes across shared layers.

GradNorm optimizes two balancing criteria:
1. **Gradient Magnitude Equality**: The norm of the weighted gradient for task $i$ at shared layer $W$, denoted $G_i^{(W)}(t) = \|\alpha_i(t) \cdot \nabla_{W} L_i(t)\|_2$, should be similar across all tasks.
2. **Inverse Training Rate Balancing**: Tasks with a slower relative inverse training rate $r_i(t) = \dfrac{\mathcal{L}_i(t) / \mathcal{L}_i(0)}{\text{Mean}_j \left(\mathcal{L}_j(t) / \mathcal{L}_j(0)\right)}$ receive higher target gradient norms to encourage equal learning speeds.

By penalizing deviations between actual gradient norms $G_i^{(W)}(t)$ and target norms $G_{\text{target}, i}^{(W)}(t)$, GradNorm prevents any single task gradient from dominating shared parameters.

#### 3.3.4 Task Variance Regularization
Task variance regularization explicitly penalizes high dispersion among individual task losses to prevent fluctuating optimization paths. The regularized objective adds a variance penalty term:

$$L_{\text{total}} = \sum\limits_{i=1}^{T} L_i + \lambda \cdot \text{Var}\left( \{L_1, L_2, \dots, L_T\} \right)$$

$$\text{where } \text{Var}\left(\{L_i\}\right) = \dfrac{1}{T} \sum\limits_{i=1}^{T} \left( L_i - \bar{L} \right)^2 \text{ ;  And } \bar{L} = \dfrac{1}{T}\sum\limits_{j=1}^{T} L_j$$

### 3.4 Multi-Objective Optimization

#### 3.4.1 Pareto Optimal Solutions in Multitask Training
Rather than combining scalar losses into a single surrogate sum, Multi-Objective Optimization (MOO) models Multitask Learning as a vector optimization problem:

$$\min\limits_{\theta} \overrightarrow{L}(\theta) = \begin{bmatrix} L_1(\theta) \\
                                                                    L_2(\theta) \\
                                                                    \vdots \\
                                                                    L_T(\theta)
                                                    \end{bmatrix}$$

* **Pareto Dominance**: A parameter set $\theta_A$ dominates $\theta_B$ if $L_i(\theta_A) \le L_i(\theta_B)$ for all tasks $i \in \{1, \dots, T\}$ and $L_j(\theta_A) < L_j(\theta_B)$ for at least one task $j$.
* **Pareto Optimality**: A solution $\theta^*$ is Pareto optimal if no other parameter vector $\theta$ can decrease the loss of any task $i$ without strictly increasing the loss of at least one other task $k \neq i$.
* **Pareto Front**: The collection of all Pareto optimal solutions in objective space. Gradient-based multi-objective optimization algorithms (such as Multiple Gradient Descent Algorithm, MGDA) compute a shared gradient update vector within the convex hull of individual task gradients, guaranteeing convergence to a point on the Pareto Front without requiring manual loss weight tuning.

## 4. Task Selection, Combinations, and Empirical Findings

Selecting effective task combinations is a critical aspect of Multitask Training (MTL) in Natural Language Processing (NLP). Unlike standard single-task training, combining tasks introduces complex interactions between distinct loss surfaces and shared representations. This section details task selection principles, classic empirical case studies in NLP, and systematic heuristics for predicting positive transfer.

### 4.1 Task Selection Principles and Taxonomy

When designing a multitask architecture, practitioners must establish the relationship and relative priority among constituent tasks.

#### 4.1.1 Single Main Task vs. Multiple Main Tasks
Task selection is governed by two primary operational perspectives:

* **Single Main Task with Auxiliary Tasks (Target-Focused Transfer)**: The primary goal is maximizing generalization performance on a low-resource **main task** (target task). One or more **auxiliary tasks** (helping tasks) with abundant training data are introduced solely to improve the shared encoder representations. The performance on the auxiliary tasks themselves is irrelevant during deployment.
* **Multiple Main Tasks (Parameter & Architecture Consolidation)**: All tasks are considered equally important primary objectives. The model is trained to execute multiple distinct NLP applications simultaneously using a single unified backbone. This paradigm reduces deployment footprint by eliminating the need to serve separate models for every task.

#### 4.1.2 Positive Transfer vs. Negative Transfer (Task Interference)
Combining tasks within a shared architecture leads to one of two outcomes:

* **Positive Transfer**: Shared parameters learn generalized linguistic features (such as syntax, morphology, or semantic relations) that improve generalization across tasks, outperforming models trained on individual tasks separately.
* **Negative Transfer (Task Interference)**: Gradient updates from conflicting tasks compete against each other, causing shared parameters to oscillate or degenerate. Negative transfer occurs frequently when model parameter capacity is insufficient (the network is too small to represent multiple task spaces) or when task objectives require mutually incompatible hidden representations.

### 4.2 Classic Empirical Case Studies in NLP

During the expansion of deep learning for NLP around 2017, several benchmark studies established empirical evidence for multitask transfer across sequence labeling, text normalization, and sequence-to-sequence translation.

#### 4.2.1 Historical Text Normalization + Grapheme-to-Phoneme Conversion (Bollmann et al., 2017)
Bollmann et al. (2017) investigated multitask sequence-to-sequence learning for historical text normalization in low-resource settings:

* **Main Task**: Historical Text Normalization (e.g., mapping historical Early New High German spellings such as *"frow"* to modern German *"Frau"*).
* **Auxiliary Task**: Grapheme-to-Phoneme (G2P) conversion (mapping written orthographic letter sequences to phonetic pronunciations).
* **Architecture**: Recurrent sequence-to-sequence encoder-decoder network utilizing Long Short-Term Memory (LSTM) units.
* **Empirical Impact**: Incorporating G2P conversion as an auxiliary task provided a positive transfer boost, increasing normalization accuracy from $78.91\%$ to $80.64\%$ (a gain of $+1.73$ percentage points).

#### 4.2.2 Keyphrase Boundary Classification + Auxiliary Sequence Tasks (Augenstein & Søgaard, 2017)
Augenstein & Søgaard (2017) evaluated task combinations for keyphrase boundary classification:

* **Main Task**: Keyphrase Boundary Classification (identifying token boundaries of keyphrases within documents and assigning keyphrase category types).
* **Auxiliary Tasks Evaluated**:
  1. Syntactic Chunking
  2. Frame Target Annotation
  3. Hyperlink Prediction
  4. Identification of Multi-Word Expressions (MWEs)
  5. Semantic Super-sense Tagging
* **Architecture**: 3-layer Bidirectional LSTM (BiLSTM) sequence tagging network.
* **Empirical Impact**: The highest performance improvement was achieved when paired with **Identification of Multi-Word Expressions (MWEs)**, increasing the test F1 score from $38.01\%$ to $45.49\%$ (a performance gain of $+7.48$ F1 points).

#### 4.2.3 Multilingual Machine Translation as Multitask Learning (Johnson et al., 2017)
Johnson et al. (2017) formulated multilingual neural machine translation as a multitask sequence-to-sequence problem with multiple main tasks:

* **Main Tasks**: Simultaneous translation across language pairs:
  * German $\to$ English and French $\to$ English
  * Japanese $\to$ English and Korean $\to$ English
  * Spanish $\to$ English and Portuguese $\to$ English
* **Architecture & Task Conditioning**: A single Transformer / seq2seq encoder-decoder architecture with $100\%$ parameter sharing. Tasks were indicated by prepending a explicit target language token (e.g., `<2es>`, `<2de>`) to input sequences.
* **Empirical Impact**: The unified multitask translation model achieved performance improvements ranging between $+0.11$ and $+1.27$ BLEU score points over isolated single-pair translation models.

### 4.3 Empirical Rules of Thumb and Heuristics

Because exhaustive search over task combinations is computationally expensive, practitioners rely on empirical heuristics to select candidate auxiliary tasks.

#### 4.3.1 Dataset Size Ratio, Domain Relevance, and Intuition
Past research establishes several practical rules of thumb for selecting auxiliary tasks:

1. **Dataset Size Asymmetry**: The auxiliary task dataset should ideally be significantly larger than the target task dataset ($N_{\text{aux}} \gg N_{\text{main}}$). Data-rich auxiliary tasks prevent premature parameter memorization on small main datasets.
2. **Domain & Task Similarity**: Tasks sharing underlying syntactic structures or semantic domains exhibit higher probabilities of positive transfer.
3. **Intuitive Relevance**: In commercial and academic NLP pipelines, auxiliary task selection is frequently guided by domain intuition regarding underlying sub-tasks (e.g., pairing Sentiment Analysis with Aspect Extraction).

#### 4.3.2 Systematic Findings: Loss Plateaus and Vocabulary Overlap (Bingel & Søgaard, 2017)
Bingel & Søgaard (2017) conducted a systematic pairwise empirical study across dozens of NLP sequence labeling task combinations, deriving key predictive indicators for successful multitask transfer:

* **Target Loss Plateauing**: Multitask gains are maximized when the target task loss curve plateaus early in single-task training, whereas the selected auxiliary task loss continues to decrease steadily throughout training iterations.
* **Vocabulary Overlap**: Higher proportion of shared lexical vocabulary tokens between target and auxiliary datasets correlates strongly with positive transfer.
* **High-Benefit Auxiliary Targets**: Tasks such as **Hyperlink Prediction** and **Multi-Word Expression (MWE) Detection** consistently serve as effective auxiliary tasks across diverse target NLP problems.

## 5. Data Augmentation Techniques for Natural Language Processing

### 5.1 Core Concepts and Objectives

Data augmentation in Natural Language Processing (NLP) refers to strategies used to generate artificial, synthetic training instances to expand the size and diversity of a training dataset. While Multitask Training (MTL) and Pre-training rely on acquiring existing external datasets for auxiliary or source tasks, Data Augmentation creates new synthetic variations directly from the original target dataset.

#### 5.1.1 Synthetic Data Generation vs. Pre-training / MTL
Though Pre-training, Multitask Learning, and Data Augmentation all share the common objective of improving generalization in low-resource settings, they differ fundamentally in data provenance:

* **Pre-training & Multitask Learning**: Utilize existing, real-world external datasets belonging to distinct source or auxiliary tasks.
* **Data Augmentation**: Generates brand-new synthetic examples $D_{\text{syn}}$ derived directly from original target training examples $D_{\text{real}}$.

Because synthetic data is artificially generated, it is often noisier or of slightly lower linguistic quality than real human-annotated text. However, when used judiciously, synthetic instances introduce beneficial variance that prevents model overfitting.

#### 5.1.2 Primary Applications: Data Sparsity, Class Imbalance, and Bias Mitigation
Data augmentation serves three main operational purposes in deep learning pipelines:

1. **Low-Resource Data Sparsity**: Mitigating severe data shortages in low-resource languages, specialized technical domains, or niche NLP tasks where human annotation is prohibitively expensive.
2. **Class Imbalance Correction**: Overcoming skewed label distributions by specifically generating synthetic instances for minority or underrepresented classes.
3. **Bias Mitigation**: Generating counterfactual training instances to reduce gender, racial, or demographic biases present in training corpora.

### 5.2 Rule-Based Text Manipulation Methods (Easy Data Augmentation - EDA)

Rule-based text manipulation methods modify surface token sequences directly without requiring trained neural models. Easy Data Augmentation (EDA; Wei & Zou, 2019) defines four basic lexical operations for sentence classification.

Given an input sentence of length $N$ tokens:

1. **Synonym Replacement (SR)**: Randomly select $n$ non-stop words from the sentence and replace each with a randomly chosen synonym from a lexical database (such as WordNet).
2. **Random Insertion (RI)**: Select a random non-stop word in the sentence, locate one of its random synonyms, and insert that synonym into a randomly chosen position in the sentence. Repeat this procedure $n$ times.
3. **Random Swap (RS)**: Randomly choose two token positions in the sentence and swap their locations. Repeat this operation $n$ times.
4. **Random Deletion (RD)**: Iterate through each word in the sentence and randomly delete it with an independent probability $p$.

##### Empirical Case Study and Illustrative Examples (Wei & Zou, 2019)
Wei & Zou (2019) demonstrated that applying EDA operations allowed models trained on only $50\%$ of the original training data to match the performance of models trained on $100\%$ of full, unaugmented datasets.

| EDA Operation | Example Text | Modifications Made |
| :--- | :--- | :--- |
| **Original Sentence** | *"a sad superior human comedy played out on the back roads of life"* | Baseline sentence |
| **Synonym Replacement (SR)** | *"a **lamentable** superior human comedy played out on the **backward** road of life"* | *"sad"* $\to$ *"lamentable"*, *"back"* $\to$ *"backward"* |
| **Random Insertion (RI)** | *"a sad superior human comedy played out on **funniness**, the back roads of life"* | Synonym *"funniness"* inserted at random index |
| **Random Swap (RS)** | *"a sad superior human comedy played out on **roads** **back** the of life"* | Swapped positions of *"back"* and *"roads"* |
| **Random Deletion (RD)** | *"a sad superior human out on the roads of life"* | Deleted tokens *"comedy"*, *"played"*, *"back"* |

### 5.3 Model-Based Augmentation Approaches

Model-based augmentation approaches utilize neural networks to generate fluent, contextually plausible synthetic text paraphrases.

#### 5.3.1 Back-Translation for Sequence Paraphrasing
Back-translation utilizes Machine Translation (MT) models to rephrase text while preserving core semantics:

1. A target instance sequence $\overrightarrow{x}$ in language $L_1$ with class label $y$ is translated into an intermediate pivot language $L_2$ using a forward MT model:

$$\overrightarrow{x}_{L_2} = \text{MT}_{L_1 \to L_2}(\overrightarrow{x})$$

2. The intermediate sequence $\overrightarrow{x}_{L_2}$ is translated back into the original language $L_1$ using a backward MT model:

$$\overrightarrow{x}' = \text{MT}_{L_2 \to L_1}(\overrightarrow{x}_{L_2})$$

3. The augmented pair $(\overrightarrow{x}', y)$ is added to the synthetic dataset $D_{\text{syn}}$.

#### Application Suitability
* **Sequence Classification & Seq2Seq Tasks**: Well-suited because sentence-level semantic labels $y$ remain invariant under translation.
* **Token-Level Sequence Tagging (POS / NER)**: Less suitable because translating across languages alters token lengths, word order, and alignments, breaking token-level tag correspondences.

#### 5.3.2 Masked LMs and Generative LLMs for Synthetic Text Generation
* **Masked Language Models (MLMs)**: Tokens or continuous token spans in input text are masked out and filled using pre-trained MLMs (e.g., BERT or RoBERTa), producing contextually valid lexical replacements.
* **Generative Large Language Models (LLMs)**: Pre-trained generative models are prompted with specific target labels or attribute instructions (e.g., *"Generate a positive product review about wireless earbuds"*), utilizing acquired world knowledge to produce synthetic training sets.

### 5.4 Interpolation Techniques

Interpolation techniques synthesize new training instances by blending input representations and target labels from multiple real training examples.

#### 5.4.1 Embedding Space and Hidden Layer Mixup
Mixup constructs synthetic examples by computing convex combinations of pairs of training instances $(\overrightarrow{x}_i, \overrightarrow{y}_i)$ and $(\overrightarrow{x}_j, \overrightarrow{y}_j)$:

Given hidden representation vectors $\overrightarrow{h}_i$ and $\overrightarrow{h}_j$ at input embedding or intermediate layer $l$, and target label vectors $\overrightarrow{y}_i$ and $\overrightarrow{y}_j$, Mixup computes:

$$
\begin{alignat*}{4}
&& \overrightarrow{h}_{\text{mix}} &= \lambda \cdot \overrightarrow{h}_i + (1 - \lambda) \cdot \overrightarrow{h}_j && \text{Convex combination of feature hidden vectors} \\
&& \overrightarrow{y}_{\text{mix}} &= \lambda \cdot \overrightarrow{y}_i + (1 - \lambda) \cdot \overrightarrow{y}_j && \text{Convex combination of target label vectors} \\
\end{alignat*}
$$

where mixing ratio $\lambda \in [0, 1]$ is sampled randomly from a Beta distribution $\text{Beta}(\alpha, \alpha)$ controlled by hyperparameter $\alpha$.

Mixup forces the model to learn smooth linear interpolation boundaries between classes, regularizing representation space and improving robustness to adversarial perturbations.

#### 5.4.2 Text-Level Word and Phrase Interpolation (Lecture Method)
In addition to embedding space interpolation, text-level interpolation creates synthetic examples by directly swapping and combining words, phrases, or sub-sentence structures from two or more existing sentences.

##### Method Mechanics and Lecture Example
Given two real input sentences containing distinct subjects, verbs, objects, and locations, the method extracts corresponding phrases and recombines them into hybrid training sentences:

* **Original Sentence 1**: *"she picks the rug up in Fresno"*
* **Original Sentence 2**: *"he puts the cup down in Tempe"*

By interpolating phrases across these two inputs, the model generates multiple synthetic training variations:
* *"she **puts** the **rug** **down** in Fresno"*
* *"he **picks** the **cup** **up** in Tempe"*
* *"she picks the cup up in **Tempe**"*

##### Key Characteristics
* **Direct Surface-Level Operation**: Operates on raw text tokens without requiring latent embedding space calculations or model feature extractions.
* **Combinatorial Diversity**: Dramatically expands sentence pattern combinations, helping the network learn decoupled representations for actions, objects, and location entities in low-resource settings.
* **Lack of Syntactic and Semantic Constraints**: Because swapping operates purely on surface tokens without grammar rules or world knowledge, it can easily generate ungrammatical or semantically nonsensical sentences (e.g., subject-verb disagreement or implausible combinations like *"A cat bark at a tree"*), introducing noise that can degrade performance if not properly constrained or formatted as an auxiliary task.


### 5.5 Integration with Multitask Training and Debiasing

#### 5.5.1 Formulating Synthetic Data as an Auxiliary Task
When synthetic data contains low-quality or noisy labels, pooling it directly with clean real data can degrade model performance. 

To prevent model confusion, synthetic data can be integrated within a **Multitask Training framework**:
* **Real Data**: Designated as Main Task A.
* **Synthetic Data**: Designated as Auxiliary Task B.
* **Implementation**: Task indicator tokens (such as `<Real>` and `<Synthetic>`) or dedicated task output heads allow shared layers to extract general representations from synthetic instances while enabling the model to distinguish clean ground-truth targets from noisy synthetic targets.

#### 5.5.2 Counterfactual Debiasing and Morphological Handling
Data augmentation is a prominent strategy for mitigating social biases (e.g., gender stereotypes):
* **Counterfactual Augmentation**: Swapping demographic attributes (e.g., converting *"he is a doctor"* to *"she is a doctor"*) creates balanced training corpora.
* **Morphological Agreement in Non-English Languages**: In morphologically rich languages (e.g., Spanish, German, or Slavic languages), simple pronoun or noun swaps break grammatical case, gender, and number agreement across surrounding adjectives and verbs. Morphological-aware augmentation algorithms (e.g., Schmider et al., 2019) parse inflectional structures to ensure syntactically correct counterfactual sentences.

### 5.6 Practical Evaluation Rules and Pitfalls

#### 5.6.1 Validation Set Integrity, Combined Operations, and Noise Limits
When deploying data augmentation in NLP pipelines, several practical constraints must be enforced:

1. **Validation / Test Set Integrity**: Synthetic data must **never** be included in development or evaluation sets ($D_{\text{val}}, D_{\text{test}}$). Evaluation must strictly measure performance on clean, real-world data.
2. **Combining Augmentation Strategies**: Multiple augmentation methods (e.g., combining EDA with Back-Translation and Mixup) can be chained together.
3. **Noise Thresholds**: Generating excessive volumes of synthetic data introduces cumulative noise and semantic drift, which can degrade overall model performance.
4. **Interaction with Pre-training**: When fine-tuning large pre-trained models (e.g., BERT), the performance gains from data augmentation are often smaller compared to training models from scratch, as pre-trained weights already encode strong linguistic priors.

## 6. Popular Multitask Pre-trained Models in NLP

Multitask training has become a foundational paradigm in modern Natural Language Processing (NLP). Rather than applying multitask learning solely to small task-specific networks from scratch, modern deep learning architectures incorporate multitask training during both the initial **pre-training phase**—where models learn general linguistic representations across multiple self-supervised or supervised objectives—and the subsequent **fine-tuning phase** for downstream adaptation.

### 6.1 Multitask Pre-training in Encoder Architectures

Transformer encoder architectures utilize bidirectional self-attention mechanisms to build contextualized token representations. Incorporating multitask objectives during encoder pre-training enables models to capture both token-level semantic dependencies and sentence-level discourse relations simultaneously.

#### 6.1.1 BERT: Masked Language Modeling (MLM) + Next Sentence Prediction (NSP)
BERT (Bidirectional Encoder Representations from Transformers; Devlin et al., 2018) is a bidirectional Transformer encoder pre-trained in a multitask fashion using two distinct self-supervised objectives:

1. **Masked Language Modeling (MLM)**: A token-level cloze objective where $15\%$ of input tokens are randomly selected and masked (replaced with `[MASK]`, a random token, or kept unchanged). The model predicts the original token identities from bidirectional context.
2. **Next Sentence Prediction (NSP)**: A sentence-level binary classification objective where given two sentence spans $A$ and $B$, the model predicts whether sentence $B$ naturally follows sentence $A$ ($50\%$ positive pairs from continuous text, $50\%$ negative pairs from random document pairings).

During pre-training, BERT optimizes a combined multitask loss function that sums the cross-entropy losses of both objectives:
$$L_{\text{BERT}}(\theta, \phi_{\text{MLM}}, \phi_{\text{NSP}}) = L_{\text{MLM}}(\theta, \phi_{\text{MLM}}) + L_{\text{NSP}}(\theta, \phi_{\text{NSP}})$$

where $\theta$ represents shared Transformer encoder parameters, $\phi_{\text{MLM}}$ denotes the MLM prediction head, and $\phi_{\text{NSP}}$ denotes the binary NSP classification head.

#### 6.1.2 mBERT: Cross-Lingual Joint Pre-training Across 104 Languages
Multilingual BERT (mBERT) extends BERT's multitask pre-training framework across $104$ distinct languages simultaneously using a single unified Transformer encoder and a shared WordPiece subword vocabulary:

* **Task Structure**: For each language $k \in \{1, 2, \dots, 104\}$, mBERT optimizes both MLM and NSP objectives on Wikipedia text corpora in language $k$.
* **Equivalent Independent Tasks**: mBERT can be conceptualized as optimizing $2 \cdot 104 = 208$ individual pre-training tasks simultaneously ($104$ language-specific MLM tasks and $104$ language-specific NSP tasks).
* **Shared Parameter Representation**: By sharing $100\%$ of its encoder parameters across all $104$ languages without explicit cross-lingual translation pairs, mBERT aligns representations across languages, enabling zero-shot cross-lingual transfer.

### 6.2 Multitask Pre-training in Sequence-to-Sequence Architectures

Transformer sequence-to-sequence (encoder-decoder) architectures process input sequences in the encoder and generate target text sequences autoregressively in the decoder. Multitask pre-training in seq2seq models enables unified text generation across diverse downstream applications.

#### 6.2.1 T5: Text-to-Text Paradigm, Task Prefixes, and Span Denoising
T5 (Text-to-Text Transfer Transformer; Raffel et al., 2020) reframes every NLP task—including classification, translation, summarization, and question answering—into a unified text-to-text format where both inputs and target outputs are explicit text sequences:

* **Task Prefixes**: To condition the shared encoder-decoder model on specific task transformations, an explicit text prefix is prepended to every input sequence:
  * *Translation Example*: Input `"translate English to German: That is good"` $\to$ Target `"Das ist gut"`
  * *Classification Example (CoLA)*: Input `"cola sentence: The course is jumping well"` $\to$ Target `"not acceptable"`
* **Span Denoising (Unsupervised Pre-training Objective)**: Rather than masking individual tokens independently, T5 masks contiguous spans of tokens with unique sentinel tokens (`<extra_id_0>`, `<extra_id_1>`), training the decoder to autoregressively predict only the missing target spans.
* **Supervised Multitask Pre-training**: T5 combines its unsupervised span denoising objective with multiple supervised downstream task benchmarks (from GLUE, SuperGLUE, translation datasets, and summarization benchmarks) within a joint multitask pre-training stage.

#### 6.2.2 BART: Denoising Autoencoder with Sentence Permutation, Token Masking, and Infilling
BART (Bidirectional and Auto-Regressive Transformers; Lewis et al., 2019) is a sequence-to-sequence denoising autoencoder designed to map arbitrary corrupted document inputs back to original clean text:

* **Corrupted Document Pre-training Objectives**: BART applies multiple distinct noise transformations during multitask pre-training:
  1. *Token Masking*: Random tokens are replaced with `[MASK]`.
  2. *Token Deletion*: Random tokens are completely removed from the sequence.
  3. *Text Infilling*: Contiguous spans of tokens (including length zero) are replaced with a single `[MASK]` token.
  4. *Sentence Permutation*: Document sentences are divided by full stops and randomly shuffled.
  5. *Document Rotation*: A token is chosen at random as the new start token, rotating the document sequence.
* **Reconstruction Learning**: The encoder processes the corrupted text, while the autoregressive decoder reconstructs the original uncorrupted document. This multitask denoising combination significantly boosts downstream performance on conditional text generation tasks like summarization, dialogue generation, and question answering.

#### 6.2.3 mBART: Multilingual Denoising and Translation Pre-training
mBART extends BART to a multilingual sequence-to-sequence framework, enabling end-to-end machine translation and conditional generation across $25$ languages:

* **Multilingual Corpus Sampling**: Pre-trained on large-scale Common Crawl datasets (CC25) across $25$ languages, using temperature-scaled sampling to balance data volume differences between high-resource and low-resource languages.
* **Multitask Denoising Objectives**: mBART applies token masking and sentence permutation denoising objectives across all $25$ languages simultaneously.
* **Fine-Tuning for Machine Translation**: After joint multilingual denoising pre-training, mBART is fine-tuned on bilingual sentence pairs, serving as a powerful foundation for both supervised translation and low-resource cross-lingual transfer.
