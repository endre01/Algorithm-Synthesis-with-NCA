# Algorithm Synthesis with Neural Cellular Automata
In this project, we investigate the ability of Neural Cellular Automata (NCA) to discover algorithmic solutions when trained on input-output examples from an unknown computable function.

We plan to simplify the architecture of the Neural GPU and improve the generalization robustness. We work closely with the original trilogy of papers:
1. Neural GPUs Learn Algorithms: https://arxiv.org/pdf/1511.08228.
2. Extensions and Limitations of the Neural GPU: https://arxiv.org/pdf/1611.00736, https://github.com/openai/neural-gpu.
3. Improving the Neural GPU Architecture for Algorithm Learning: https://arxiv.org/pdf/1702.08727#page=7.17, https://github.com/LUMII-Syslab/DNGPU.


---

## Repository Structure

```
├── conf                       # Hydra configuration files
│   ├── config_eval.yaml       # Main configuration for evaluate
│   ├── config_main.yaml       # Main configuration for training
│   ├── data                   # Data configuraiton
│   ├── eval                   # Eval configuration
│   ├── model                  # Model configuration
│   ├── optim                  # Optimizer and Scheduler configuration
│   └── train                  # Training configuration
│
├── data                       # Data setup
│   ├── data_core.py           # Tasks, grids, embeddings   
│   ├── data_generation.py     # Sampling mechanisms
│   └── data_loading.py        # PyTorch loaders
│
├── model                      # Model, recurrent units and losses
│   ├── losses.py              # Loss definitions over the grid
│   ├── metrics.py             # Accuracy metrics
│   ├── recurrent_model.py     # General NCA as a recurrent model
│   └── recurrent_units.py     # Recurrent units: CGRU and MHA
│
├── optim                      # Optimizers and Schedulers
│   ├── optimizers.py          # Optimizer definitions
│   └── scheduler.py           # Scheduler definitions
│
├── utils                      # utilities
│    └── utils.py              # Digit conversion, arithmetic functions
│
├── train                      # Curriculum and evaluations
│   ├── curriculum.py          # Original curriculum 
│   ├── curriculum_custom.py   # Custom curriculum
│   └── eval_core.py           # Evaluation functions
│
├── data_test.ipynb            # Notebook for data inspection
├── eval_model.ipynb           # Notebook for model evaluation
└── train.py                   # Training script

```
---

## 1. Data Pipeline

This project uses **synthetic, task-driven data** organized into **groups**. Each group contains multiple elements (pairs), where each element consists of one or more **inputs** and a corresponding **output**.

The pipeline is designed to simulate **NCA-like computation**: inputs/outputs are written into a **2D grid**, grid cells are **embedded into vectors**, and the model performs an **input-size-dependent number of recurrent updates** before producing an output grid.

---

### Conceptual Data Structure

- **Element**: a single training example containing:
  - one or more inputs (task-dependent)
  - one output

- **Group**: a collection of elements that share the same *input size rule* (e.g. max input length, sum of input lengths).  
  This allows batching examples with compatible shapes/recursion counts.

---

### High-Level Generation Flow

At a high level, data generation follows this pattern:

```python
group_generator = GroupGenerator(task, base, grid, out_to_grid, h_pad_name, h_pad_args, w_pad_name, w_pad_args, embedding, embed_dim, out_to_embed)

groups = group_generator.generate_train_groups(num_pairs, min_digits, max_digits, merge)

train_loaders = data_load.create_loaders(groups, batch_size)

for loader in train_loaders: 
    for inputs, targets in loader:
        ...
```

---

### What Each Stage Does

### 1) `GroupGenerator(...)`

Builds a data generator configured by the experiment settings.

- **Task** (`cfg.data.task`)  
  Defines how many inputs exist per example, how targets are computed, and what “input size” means for grouping.

- **Base** (`cfg.data.base`)  
  Controls the symbol/value system used by the task (e.g. arithmetic base).

- **Grid** (`cfg.data.grid`)  
  Selects how inputs and outputs are mapped into a 2D layout (e.g. overlapping vs side-by-side, positional rules).

- **Padding** (`h_pad_*`, `w_pad_*`)  
  Defines how the grid is padded in height and width, specified by a padding type and its arguments.

- **Embedding** (`cfg.data.embedding`, `cfg.data.embed_dim`)  
  Converts each grid cell into a vector representation, producing tensor inputs for the model.

- **Output formatting** (`out_to_grid`, `out_to_embed`)  
  Controls whether outputs are represented as grids and/or embedded tensors.

---

### 2) `generate_train_groups(...)`

Generates the training data as a list of groups.

- **`num_pairs`**  
  Number of input–output examples per each group to generate.

- **`max_digits`**  
  Upper bound on input length.

- **`merge`**  
  Whether compatible groups are merged to reduce fragmentation.

- **`embed`**  
  Whether to return embedded tensors or raw grid/symbol representations.

Each group is constructed so that all elements share compatible input-size constraints, enabling efficient batching.

---

### 3) `data_load.create_loaders(...)`

Creates PyTorch `DataLoader` objects from the generated groups.

Because groups are formed around shared input-size rules, batches have consistent shapes and recursion depths, allowing efficient and stable training.

---


## 2. Model Architecture

The model operates on a **grid-based state** and applies a repeated, shared update rule, inspired by **Neural Cellular Automata (NCA)**.

---

### State Representation

- The input grid is treated as the **initial state** **s_0**.
- Each state **s** is a tensor produced by embedding a 2D grid.
- The model evolves this state by repeatedly applying the **same update function**.

The number of update steps is **input-size dependent**.

---

### Recurrent Update Rule

At each recurrent step, the model applies a transformation:

**s** -> **s'**

This transformation is shared across all steps and does not change over time.

Conceptually, a single update step consists of:

1. **Encoding** the current state **s** into a hidden representation **h**
2. **Processing** **h** through a stack of computation units
3. **Decoding** the result back into a new state **s'**

---

### Single-Step Computation

A single recurrent step is implemented as:

```python
def step(self, s):
    h = self.in_conv_act(s)

    for unit in self.units:
        h = unit(h)

    s = self.out_conv_act(h)
    return s

```

### Components

### Input Encoder (`in_conv_act`)

Maps the current state **s** into a hidden representation **h** using 1x1 convolutions.

This transformation typically increases the channel dimension from the embedding dimension *m* to a hidden dimension *m'*. When *m* = *m'*, the mapping reduces to an identity transformation.

---

### Computation Units (`units`)

A sequence of layers applied to the hidden representation **h**.

Each unit can be one of the following:
- a convolutional layer
- a CGRU layer
- a multi-head attention layer

These units define the core computation performed at each recurrent step.

---

### Output Decoder (`out_conv_act`)

Maps the processed hidden representation back to the state space, producing the updated state **s'**. When *m* = *m'*, the mapping reduces to an identity transformation.


---

### Recurrent Application

The update rule is applied repeatedly, with the number of steps determined by the input size:

```python
def forward(self, s0, inp_size):
    num_recurrent_steps = self.recurrent_steps_func(inp_size)
    s = s0
    for _ in range(num_recurrent_steps):
        s = self.step(s)

    out = self.readout_layer(s)
    return out

```


### Recurrent Depth and Computation Scaling

The same update function (`step`) is reused at every iteration.

The number of iterations t(n) is a function of the input size n.  
As a result, computation depth scales directly with input complexity, rather than being fixed across all examples.

This allows the model to allocate more computation to harder or larger inputs while keeping parameter count constant.

---

### Readout

After the final recurrent step, the last state is passed to a readout layer. if Cross Entropy Loss is used, which produces **logits**.

---
## 3. Training Procedure

Training follows a standard supervised learning setup, with loss computation applied to the final recurrent state after an input-size-dependent number of update steps.

At a high level, the training loop consists of:
- initializing the grid-based state from the input
- applying the recurrent update rule for a number of steps determined by input size
- computing a task-specific loss from the final state
- updating model parameters using gradient-based optimization

---

### Loss Functions

The training objective is defined by a configurable loss function that operates on the model’s final output grid.

The framework supports **four loss modes**, determined by the choice of loss type and output representation:

- **Cross-Entropy (CE), output stripe**  
  Cross-entropy loss applied to a 1D stripe extracted from the output grid.

- **Cross-Entropy (CE), output grid**  
  Cross-entropy loss applied over the full 2D output grid.

- **Mean Squared Error (MSE), output stripe**  
  Mean squared error applied to a stripe of embedded output values.

- **Mean Squared Error (MSE), output grid**  
  Mean squared error applied over the full embedded output grid.

The specific slicing behavior (stripe vs full grid) depends on the task configuration and grid layout.

```python
from model.losses import create_loss

criterion = create_loss(name, base, grid, num_central_rows, embedding_dict
```

Loss selection is controlled via configuration, and loss creation depends on:
- the task base (number of symbols/classes)
- grid type
- number of central rows used for output extraction
- embedding dictionary (for MSE-based losses)

---

### Optimization

Model parameters are optimized using standard gradient-based optimizers.

Supported optimizers include:
- Adam
- AdamW
- a custom Adamax variant

The optimizer type and its hyperparameters are fully configuration-driven.

```python
from optimizer import create_optimizer

optimizer = create_optimizer(model, optimizer, args)
```

---

### Learning Rate Scheduling

Learning rate scheduling is handled separately from optimizer selection and is also configuration-driven.

Supported schedulers include:
- cosine annealing
- cosine annealing with restarts
- one-cycle learning rate
- exponential decay
- warmup-based cosine schedules

Schedulers are instantiated based on the selected optimizer and applied throughout training.

```python
from scheduler import create_scheduler

scheduler = create_scheduler(optimizer, name, args)

```
### Curriculum Learning

Training can optionally use a **level-based curriculum**, where the model is trained progressively on increasing input lengths.

At **level `l`**:
- the model is trained on examples with input lengths in the range **1..l** (not only length `l`)
- the curriculum advances to the next level when **training accuracy at the current level exceeds a threshold**

This continues until the curriculum reaches its maximum level or the configured stopping condition.

```python
import train.curriculum as curriculum
from train.curriculum_custom import train_curriculum_custom


if cfg.train.curriculum_enabled:
        if cfg.train.curriculum_type == "original":
            model = curriculum.train_curriculum_original(...) 
        elif cfg.train.curriculum_type == "custom":
            model = train_curriculum_custom(...) 
        else:
            raise ValueError("No such curriculum defined!")
            
    else:
        model = curriculum.train_regular(....)

```

#### Curriculum Variants

Two curriculum implementations are supported:

- **`original`**: based on *Kaiser & Sutskever*  
- **`custom`**: our variant

Both share the same high-level dynamics (levels and threshold-based promotion), but differ internally.

In our one:
- the **learning rate scheduler is reset at each level**
- if the model fails to reach the threshold on a group, the group is **retried up to 3 additional times**

If curriculum learning is disabled, training proceeds with standard (non-curriculum) training over the full configured dataset distribution.

---

## 5. Evaluation and Usage

### Running Training

Training is launched by specifying the desired experiment configuration via Hydra `.yaml` files and running:

```bash
python train.py
```

All experiment settings (model, data, optimization, curriculum, etc.) are controlled through configuration files.

---

### Outputs and Checkpoints

Each training run automatically creates an output directory with the following structure:

```bash
outputs/yyyy-mm-dd/hh-mm-ss
```

This directory contains:
- the full resolved configuration
- training logs
- model checkpoints

Each run is uniquely identified by its timestamp (`yyyy-mm-dd/hh-mm-ss`).

---

### Evaluation

Evaluation is performed using the provided `eval.ipynb` notebook.

- In the **second cell** of the notebook, setting:

```python
run = "yyyy-mm-dd/hh-mm-ss"
```

selects a specific training run for evaluation.

- Subsequent cells load the corresponding configuration and checkpoint and run task-specific evaluation procedures.

Further evaluation details and visualizations are documented directly within the notebook.

---
## 6. Configuration

The project is fully **configuration-driven**. All experiment behavior is controlled via Hydra YAML files, and most experiments can be run without modifying any Python code.

Configuration is organized into a small number of **top-level groups**, each responsible for a distinct part of the system.

---

### Configuration Groups

#### `data/`
Controls data generation and representation.

This includes:
- task definition and numerical base
- input size limits and grouping behavior
- grid layout and padding strategy
- embedding type and embedding dimension

The default data configuration is defined in `data/default.yaml` and is used for both training and evaluation unless overridden.

---

#### `model/`
Defines the model architecture.

Each file under `model/` corresponds to a **specified model/unit variant** (Conv layers, CGRUs, Attention), including:
- hidden dimension and number of layers
- recurrent update rule and step scheduling
- internal computation units
- loss type and readout behavior

Model files do not use a separate default; instead, the selected model file fully specifies the architecture.

---

#### `optim/`
Controls optimization and learning rate scheduling.

- `optim/default.yaml` selects:
  - one optimizer
  - one learning rate scheduler
- Concrete optimizer and scheduler implementations are defined under:
  - `optim/optimizer/`
  - `optim/scheduler/`

---

#### `train/`
Defines training behavior and runtime settings.

This includes:
- logging and checkpointing options
- device and batch size
- gradient clipping and scheduler usage
- curriculum learning settings

Different training modes (e.g. curriculum-based training) are defined as separate configuration files under `train/`.

---

#### `eval/`
Controls evaluation-time behavior.

Evaluation settings include:
- evaluation data generation limits
- output formatting and error reporting
- evaluation-time printing and diagnostics

The evaluation configuration is used by the training script right after training is complete.

---

### Reproducibility

Every training run stores:
- the full resolved configuration
- logs
- model checkpoints

under a timestamped directory:

```bash
outputs/yyyy-mm-dd/hh-mm-ss
```

This makes all experiments fully reproducible from configuration alone.


## Requirements

- Python 3.8+
- PyTorch 2.1+
- hydra-core
- omegaconf
- wandb
- matplotlib
- numpy










