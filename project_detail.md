# Deepfake Detection Project — Complete Technical Reference

> **Purpose**: Interview preparation + deep understanding of every model, design choice,
> data shape, learning rate, and potential improvement in this project.

---

## Table of Contents

1. [Project Overview & Pipeline](#1-project-overview--pipeline)
2. [End-to-End Data Flow](#2-end-to-end-data-flow)
3. [InsightFace — Face Detection](#3-insightface--face-detection)
4. [EfficientNet-B4 — Feature Extraction Backbone](#4-efficientnet-b4--feature-extraction-backbone)
5. [Transformer Encoder — Temporal Reasoning](#5-transformer-encoder--temporal-reasoning)
6. [Temporal Attention — Frame Importance Weighting](#6-temporal-attention--frame-importance-weighting)
7. [Classifier — Final Decision Head](#7-classifier--final-decision-head)
8. [Loss Function, Optimizer, Scheduler](#8-loss-function-optimizer-scheduler)
9. [Mixed Precision Training (AMP)](#9-mixed-precision-training-amp)
10. [Data Augmentation](#10-data-augmentation)
11. [Complete Shape Journey — Batch Through the Full Model](#11-complete-shape-journey)
12. [Learning Rates — Why Each Value Was Chosen](#12-learning-rates)
13. [What Can Be Changed to Improve Accuracy / Speed / Structure](#13-improvements)
14. [Interview Q&A — Key Questions & Answers](#14-interview-qa)

---

## 1. Project Overview & Pipeline

This project detects whether a video is a **deepfake** or **original** by analysing the faces
across video frames. It is a **Binary Classification task**: `deepfake (label=1)` vs `original (label=0)`.

The pipeline has **8 sequential stages**, each producing an artifact that the next stage consumes:

```
Raw Videos (deepfake / original)
        |
[Stage 1] Data Ingestion          -> validate data presence
        |
[Stage 2] Video Validation        -> check FPS, frame count, resolution, corruption
        |
[Stage 3] Frame Extraction        -> sample 32 frames uniformly from each video (JPEG)
        |
[Stage 4] Face Detection          -> InsightFace "buffalo_l" -> crop 380x380 face images
        |
[Stage 5] Dataset Creation        -> 70 / 15 / 15 split into train / val / test
        |
[Stage 6] Model Preparation       -> load EfficientNet-B4 weights, freeze strategy, dataloaders
        |
[Stage 7] Model Training          -> 30 epochs, AdamW, CosineAnnealing, AMP, checkpoints
        |
[Stage 8] Model Evaluation        -> accuracy, F1, confusion matrix, ROC curve
```

---

## 2. End-to-End Data Flow

Below is the complete journey of one video through the entire system, with shapes at every step.

```
Input  : 1 video file  (e.g., 5-10 seconds, 25 fps)
          |  Frame Extraction (uniform sampling)
32 JPEG frames  (original resolution, e.g. 1080x1920)
          |  InsightFace Face Detection
32 cropped & resized face images  ->  shape: (380, 380, 3)  [H, W, C]  BGR uint8
          |  Dataset __getitem__  ->  transforms applied
32 float tensors                  ->  shape: (3, 380, 380)  [C, H, W]  float32
          |  torch.stack -> video tensor
video_tensor                      ->  shape: (32, 3, 380, 380)  [Seq, C, H, W]
          |  DataLoader (batch_size=8)
batch_videos                      ->  shape: (8, 32, 3, 380, 380)  [B, Seq, C, H, W]
batch_labels                      ->  shape: (8,)  torch.long  {0, 1}
```

### Inside DeepfakeModel.forward(x)

```
x                                 ->  (8, 32, 3, 380, 380)

Step A: extract_frame_features(x)
  x.view(8*32, 3, 380, 380)      ->  (256, 3, 380, 380)  flatten batch & frames
  EfficientNet-B4(x)              ->  (256, 1792)         global average pool output
  x.view(8, 32, 1792)            ->  (8, 32, 1792)       restore batch & sequence dims

Step B: DeepfakeTransformer(x)
  Linear(1792->512)               ->  (8, 32, 512)
  + PositionalEncoding            ->  (8, 32, 512)
  x 6 EncoderBlocks               ->  (8, 32, 512)

Step C: aggregate_temporal_features(x)
  Weights via TemporalAttention   ->  (8, 32, 1)
  weighted_sum                    ->  (8, 512)

Step D: classifier(x)
  Linear(512->512)+BN+ReLU+Drop  ->  (8, 512)
  Linear(512->128)+BN+ReLU+Drop  ->  (8, 128)
  Linear(128->64)+BN+ReLU+Drop   ->  (8, 64)
  Linear(64->2)                   ->  (8, 2)  raw logits

Output -> (8, 2) logits -> CrossEntropyLoss with labels (8,) torch.long
```

---

## 3. InsightFace — Face Detection

### What is InsightFace?

InsightFace is a state-of-the-art open-source face analysis library. In this project,
the **buffalo_l** model pack is used, which includes **RetinaFace** — a one-stage
anchor-based face detector built on a ResNet-50 backbone. It detects faces AND
simultaneously predicts 5 facial landmarks (eyes, nose, mouth corners).

Detection input size used here: **(640, 640)** pixels.

### Why InsightFace / buffalo_l instead of alternatives?

| Alternative | Problem |
|---|---|
| OpenCV Haar Cascade | Very low accuracy, misses small/angled faces |
| MTCNN | Slower 3-stage pipeline, often misses faces in complex backgrounds |
| Dlib HOG detector | Poor on low-resolution or rotated faces |
| InsightFace buffalo_l | Best accuracy, GPU-accelerated, single-pass, production-grade |

### Key Config Values

```yaml
confidence_threshold: 0.80    # Detection confidence filter
minimum_face_confidence: 0.60 # Per-face score filter
face_output_size: 380         # Cropped face resized to 380x380 px
select_largest_face: true     # In group photos, keep only the main subject
```

### How It Works in Code

```python
self.app = FaceAnalysis(name="buffalo_l", root=model_dir)
self.app.prepare(ctx_id=0, det_size=(640, 640))   # ctx_id=0 is GPU

detections = self.app.get(bgr_image)
for face in detections:
    if face.det_score < min_confidence:
        continue
    x1, y1, x2, y2 = face.bbox
    face_crop = bgr_image[y1:y2, x1:x2]
    resized = cv2.resize(face_crop, (380, 380), interpolation=cv2.INTER_LANCZOS4)
```

**INTER_LANCZOS4** is used for resizing because it is the highest quality interpolation
algorithm. It uses an 8x8 pixel neighborhood and produces sharper results than bilinear
or bicubic, which matters when the face crop is small.

### Output Shape

```
Input  : BGR frame   ->  (H, W, 3)   e.g. (720, 1280, 3)
Output : face crop   ->  (380, 380, 3)   BGR uint8
```

### Alternatives You Could Use

- **YOLOv8-face**: Faster inference, comparable accuracy, great modern alternative.
- **MediaPipe Face Detection**: Very fast on CPU, good for real-time, but less accurate on challenging angles.
- **RetinaFace (standalone)**: Same model as inside InsightFace but more control.

---

## 4. EfficientNet-B4 — Feature Extraction Backbone

### What is EfficientNet?

EfficientNet is a family of CNNs introduced by Google Brain in 2019. The key insight is
**compound scaling**: instead of arbitrarily scaling depth, width, or resolution separately,
EfficientNet scales all three together using a fixed compound coefficient found by Neural
Architecture Search (NAS). The formula is:

- depth = alpha^phi
- width = beta^phi
- resolution = gamma^phi

where alpha, beta, gamma are constants found by NAS and phi controls the overall scale.

**EfficientNet-B4** is the 5th variant (B0 to B7):
- **Parameters**: approximately 19 million
- **Input size**: 380x380 (its native resolution)
- **Output** (with num_classes=0, i.e., feature extraction mode): **1792-dimensional** feature vector after global average pooling

### Why EfficientNet-B4 Specifically?

**Reason 1 — Pre-trained on ImageNet.**
The model was trained on 1.28 million images across 1000 classes. It already knows how
to detect edges, textures, gradients, and high-level visual patterns. Deepfake artifacts
(blending boundaries, unnatural skin texture, compression artifacts around the face)
sit exactly in the domain of what these pre-trained features detect.

**Reason 2 — 380x380 native resolution.**
EfficientNet-B0 uses 224x224 pixels. B4 uses 380x380 — 2.9x more pixels. This matters
enormously for deepfake detection because GAN-generated faces often have subtle artifacts
(pixel-level blending seams, noise patterns) that are invisible at low resolution. The
larger input means the model can actually see these artifacts.

**Reason 3 — 1792-d feature output.**
The rich 1792-dimensional representation gives the downstream Transformer a very large
feature space to work with. More signal = better temporal reasoning.

**Reason 4 — Efficiency.**
EfficientNet achieves better accuracy per FLOP than ResNet, VGG, or Inception architectures.
B4 is a sweet spot — much more accurate than B0/B1 while still being trainable on a
single GPU.

### Fine-Tuning Strategy Used in This Project

```python
# Step 1: Freeze ALL backbone layers first
model.freeze_backbone()  # sets requires_grad=False for all backbone params

# Step 2: Unfreeze the top 25% of backbone parameters
# Uses parameter COUNT (not layer count) for more precise control
frozen, unfrozen = model.unfreeze_last_percent(percent=25.0)

# Result:
# - Bottom 75% of params: FROZEN (early layers = universal feature detectors)
# - Top 25% of params: TRAINABLE at LR=5e-6 (late layers = high-level semantics)
```

**Why freeze most of the backbone?**
This prevents **catastrophic forgetting**. The early layers of EfficientNet learn
universal features (edges, textures, shapes) that are just as useful for face analysis
as for general image classification. If we train these with a high LR, we erase
the valuable pre-trained knowledge. Only the last 25% (the layers that learned
ImageNet-specific semantics) need to be adapted to the deepfake domain.

**Why parameter-count instead of layer-count for the 25% freeze boundary?**
EfficientNet-B4's layers are not uniform in size. The last few layers have many more
parameters than the early ones. Using "last 25% of layers" would actually unfreeze
a much larger fraction of total parameters than intended. Using "last 25% of parameter
tensors" gives a precise and fair split.

### Shape

```
Input  : (B x Seq, 3, 380, 380)   e.g. (256, 3, 380, 380)   [batch x frames flattened]
Output : (B x Seq, 1792)          e.g. (256, 1792)           [after global avg pool]
         reshaped to (B, Seq, 1792) -> (8, 32, 1792)
```

### Alternatives

| Alternative | Pros | Cons |
|---|---|---|
| ResNet-50 | Simple, well-understood, widely available | Lower accuracy, no compound scaling |
| ViT (Vision Transformer) | State-of-the-art accuracy | Needs huge data (>1M images), very slow |
| EfficientNet-B7 | ~2% higher accuracy | 3x larger, 5x slower than B4 |
| Xception | Originally designed for deepfake detection | 2016 architecture, clearly outperformed by EfficientNets |
| ConvNeXt-Base | Modern pure-CNN, competitive with ViT | Less pre-trained weight availability, newer |
| CLIP-ViT | Excellent zero-shot visual features | Hard to fine-tune, massive model |

---

## 5. Transformer Encoder — Temporal Reasoning

### Why a Transformer for Video?

Deepfake detection is fundamentally different from regular image classification. A skilled
deepfake might look completely realistic in any individual frame. The tell-tale signs are often
**temporal**: unnatural blink frequency, lip-sync errors that appear over multiple frames,
facial boundary flickering, or inconsistent head pose tracking.

A Transformer Encoder is the ideal architecture here because:
1. **Global receptive field**: every frame attends to every other frame simultaneously.
   Frame 1 and Frame 32 can directly influence each other, unlike RNNs where information
   must flow step-by-step through all intermediate frames.
2. **Parallel computation**: all 32 frames are processed in one matrix operation, not
   sequentially like LSTM/GRU.
3. **Multi-head attention**: different attention heads can independently learn different
   temporal patterns (one head for blink detection, one for lip movement, one for texture
   consistency, etc.).

### Full Architecture

```
InputEmbedding: Linear(1792 -> 512)       [Projects EfficientNet features to Transformer dim]
        |
PositionalEncoding                         [Adds sinusoidal frame position information]
        |
x 6 TransformerEncoderBlocks:
    |-- MultiHeadSelfAttention (8 heads)
    |-- Add + LayerNorm (residual connection)
    |-- FeedForwardNetwork (512 -> 2048 -> 512)
    |-- Add + LayerNorm (residual connection)
```

### Multi-Head Self-Attention — Deep Dive

The core equation of attention is:

```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
```

In code (attention.py):

```python
# Linear projections: (B, Seq, 512) -> (B, Seq, 512) each
Q = self.query(x)
K = self.key(x)
V = self.value(x)

# Split into 8 heads: (B, Seq, 512) -> (B, 8, Seq, 64)
Q = Q.view(B, Seq, 8, 64).transpose(1, 2)
K = K.view(B, Seq, 8, 64).transpose(1, 2)
V = V.view(B, Seq, 8, 64).transpose(1, 2)

# Scaled dot-product attention
attention_score = torch.matmul(Q, K.transpose(-1, -2))  # (B, 8, Seq, Seq)
attention_score = attention_score / (64 ** 0.5)          # scale by sqrt(head_dim)
attention_weights = F.softmax(attention_score, dim=-1)   # (B, 8, Seq, Seq)
output = torch.matmul(attention_weights, V)              # (B, 8, Seq, 64)

# Merge heads back: (B, 8, Seq, 64) -> (B, Seq, 512)
output = output.transpose(1, 2).contiguous().view(B, Seq, 512)
output = self.fc_out(output)  # Final linear projection
```

**Why divide by sqrt(head_dim=64)?**
The dot product Q*K^T has magnitude proportional to the dimension of each head.
With head_dim=64, unsacled dot products become large (variance ~64), which pushes
the softmax into saturation regions where the gradient is nearly zero — vanishing
gradient problem. Dividing by sqrt(64)=8 normalises the variance to ~1, keeping
gradients healthy.

**Why 8 heads?**
- 8 heads with 64-dim each = 512 total (same as embed_dim, so no information loss).
- Multiple heads allow the model to attend to different aspects of the temporal signal
  simultaneously. One head might specialise in detecting blink inconsistencies while
  another tracks lip movement sync with audio, etc.

### Positional Encoding — Why It Exists

Self-attention treats its input as a **set**, not a **sequence**. If you shuffle
the 32 frames randomly, the attention computation gives the same result (permutation-invariant).
But for video, order matters: frame 1, 2, 3... must be understood as a temporal sequence.

Positional Encoding adds position-specific signals to the frame embeddings:

```python
# Sinusoidal formula (positional_encoder.py)
pe[pos, 2i]   = sin(pos / 10000^(2i/d_model))
pe[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
x = x + pe[:, :seq_len]  # directly added (not concatenated) to preserve dimensionality
```

**Why sinusoidal instead of learned embeddings?**
- Zero parameters — no additional learning needed.
- The sinusoidal structure encodes **relative positions**: for any fixed offset k,
  PE[pos+k] can be expressed as a linear function of PE[pos], which means the model
  can easily generalise to relative temporal distances.
- Works at any sequence length, even if longer than seen during training.

### Feed-Forward Network

```python
# feed_forward.py
Linear(512, 2048)   # expand by expansion_factor=4
GELU()              # activation (smoother than ReLU)
Dropout(0.1)
Linear(2048, 512)   # compress back
```

**Why GELU over ReLU?**
ReLU is max(0, x) — a hard gate that gives zero gradient for all negative inputs.
GELU (Gaussian Error Linear Unit) is x * Phi(x) where Phi is the cumulative
distribution of a standard Gaussian. It provides a smooth, probabilistic gating
that avoids the "dead ReLU" problem and has been empirically shown to work better
in Transformer architectures (BERT, GPT-2, GPT-3, ViT all use GELU).

**Why expansion_factor=4?**
The hidden layer of the FFN is 4x the embed_dim (2048 vs 512). This is the standard
ratio from the original "Attention is All You Need" paper. The bottleneck design
(project up, apply non-linearity, project back down) gives the FFN enough capacity
to learn complex feature transformations without making the overall model too large.

### Residual Connections and LayerNorm

```
x = x + Dropout(Attention(x))   # Residual connection
x = LayerNorm(x)                 # Normalize
x = x + Dropout(FFN(x))         # Residual connection
x = LayerNorm(x)                 # Normalize
```

**Why residual connections?**
Without them, a 6-layer deep Transformer would suffer from vanishing gradients.
Residual connections create a "highway" for gradients to flow back directly to
early layers without passing through all attention and FFN operations.

**Why LayerNorm instead of BatchNorm?**
LayerNorm normalises across the feature dimension of each individual sample,
independent of batch size. BatchNorm normalises across the batch dimension, which
behaves differently for different batch sizes and fails at batch_size=1 (common
at inference). LayerNorm is the universal standard for Transformers.

### Shape Through Transformer

```
Input     : (8, 32, 1792)   batch=8, 32 frames, 1792-d EfficientNet features
Linear    : (8, 32, 512)    projected to Transformer dim
+PosEnc   : (8, 32, 512)    same shape, position info added in-place
x6 Blocks : (8, 32, 512)    each block preserves shape due to residual connections
Output    : (8, 32, 512)    rich temporally-aware representation for each frame
```

### Alternatives

| Alternative | Pros | Cons |
|---|---|---|
| LSTM / BiLSTM | Simple, less data needed, good for short sequences | Sequential — cannot parallelise. No global attention. BiLSTM doubles params. |
| GRU | Lighter than LSTM | Same sequential limitation |
| TimeSformer | Purpose-built divided space-time attention for video | Massive model, very slow, needs large datasets |
| 1D CNN over frames | Very fast, easy to implement | Only captures local temporal patterns (limited receptive field) |
| S4 / Mamba | Efficient O(n) long-sequence models | Complex, less established, hard to debug |
| nn.TransformerEncoder (PyTorch built-in) | Optimized with Flash Attention, simpler code | Slightly less flexibility but recommended for production |

---

## 6. Temporal Attention — Frame Importance Weighting

### The Problem It Solves

After the Transformer, we have shape (8, 32, 512) — a rich representation for every
frame. But the Classifier expects a single vector per video (8, 512). We need to
**aggregate** across the 32 frames.

Options:
- **Mean pooling**: Average all 32 vectors. Problem: treats a blurry frame the same as
  a frame showing a clear deepfake artifact.
- **Max pooling**: Take max across frame dimension. Problem: loses most information.
- **Temporal Attention**: Learn a weight for each frame. Frames with deepfake artifacts
  get high weights; blurry or uninformative frames get low weights.

### Architecture

```python
self.temporal_attention = nn.Sequential(
    nn.Linear(512, 64),     # compress: reduces dimensionality
    nn.ReLU(),              # non-linearity
    nn.Linear(64, 1),       # one scalar score per frame
    nn.Softmax(dim=1)       # normalise scores across the 32 frames
)
```

### Forward Pass in Detail

```python
# transformer_features: (8, 32, 512)
temporal_weights = self.temporal_attention(transformer_features)
# (8, 32, 512) -> Linear(512,64) -> (8, 32, 64)
# -> ReLU -> (8, 32, 64)
# -> Linear(64,1) -> (8, 32, 1)
# -> Softmax(dim=1) -> (8, 32, 1)  [32 scores that sum to 1 per video]

aggregated = torch.sum(transformer_features * temporal_weights, dim=1)
# (8, 32, 512) * (8, 32, 1) -> (8, 32, 512) -> sum(dim=1) -> (8, 512)
```

**Why Softmax on dim=1 (frame dimension)?**
We want the 32 frame-weights per video to sum to 1.0 — forming a probability
distribution over frames. This is what Softmax on the sequence dimension gives us.
If Softmax were applied on dim=2 (feature dimension), it would normalise across
features within a frame — completely wrong semantics.

### Shape

```
Input   : (8, 32, 512)   Transformer output
Weights : (8, 32, 1)     learned importance scores (sum to 1 per video)
Output  : (8, 512)       attention-weighted video representation
```

### Could You Use Something Else?

**CLS Token (Best Alternative)**
This is the approach used in BERT, ViT, and most modern Transformers. Add a
learnable [CLS] token at position 0 of the input sequence:

```python
# In model __init__:
self.cls_token = nn.Parameter(torch.zeros(1, 1, 512))

# In forward:
cls = self.cls_token.expand(B, -1, -1)          # (B, 1, 512)
x = torch.cat([cls, frame_features], dim=1)      # (B, 33, 512)
x = self.transformer(x)                          # (B, 33, 512)
video_repr = x[:, 0, :]                          # (B, 512)  — CLS token output
```

The CLS token attends to all 32 frame tokens through the Transformer's self-attention,
aggregating global video context more elegantly than a post-hoc attention module.

---

## 7. Classifier — Final Decision Head

### Architecture

```python
self.classifier = nn.Sequential(
    nn.Linear(512, 512),              # Layer 1: keep same dim for feature mixing
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.1),                  # dropout = transformer_dropout = 0.1

    nn.Linear(512, 128),              # Layer 2: first compression
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.1),

    nn.Linear(128, 64),               # Layer 3: further compression
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(0.05),                 # lower dropout in penultimate layer

    nn.Linear(64, 2)                  # Output: 2 logits [original, deepfake]
)
```

### Why BatchNorm1d in the Classifier?

BatchNorm1d normalises activations within each mini-batch:
- **Input**: (B, features) — the batch dimension provides multiple samples for statistics.
- **Effect**: shifts and scales activations to zero mean, unit variance within the batch.
- **Benefit 1**: Prevents internal covariate shift — the distribution of inputs to each
  layer stays stable across training iterations, allowing higher learning rates.
- **Benefit 2**: Acts as a regulariser — the normalisation introduces slight stochasticity
  (because statistics are computed per-batch, not the full dataset), reducing overfitting.
- **Important**: BatchNorm uses **running statistics** at inference time (not batch
  statistics), so it must be in `model.eval()` mode during validation/testing.

**Why BatchNorm here but LayerNorm in the Transformer?**
In the Classifier, inputs are (B, 512) — 2D tensors where batch normalization is natural.
In the Transformer, inputs are (B, Seq, 512) — 3D tensors processed sequence-by-sequence.
LayerNorm normalises the last dimension (features) per sample, making it batch-size independent.

### Output and Loss Compatibility

```python
# Classifier output: (B, 2)  — no activation! Raw logits.
# Labels: (B,) torch.long {0, 1}

# CrossEntropyLoss internally does:
# loss = -log( exp(logit[label]) / sum(exp(all_logits)) )
# This is equivalent to LogSoftmax + NLLLoss.

# COMMON MISTAKE: do NOT apply softmax before CrossEntropyLoss
# Wrong: loss = criterion(softmax(logits), labels)
# Correct: loss = criterion(logits, labels)
```

### Shape

```
Input  : (8, 512)  — aggregated video representation from Temporal Attention
         -> Layer 1: (8, 512) -> BN -> ReLU -> Dropout -> (8, 512)
         -> Layer 2: (8, 128) -> BN -> ReLU -> Dropout -> (8, 128)
         -> Layer 3: (8, 64)  -> BN -> ReLU -> Dropout -> (8, 64)
         -> Output:  (8, 2)   raw logits
```

---

## 8. Loss Function, Optimizer, Scheduler

### Loss Function — nn.CrossEntropyLoss

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(prediction, label_batch)
# prediction : (B, 2)  float logits
# label_batch: (B,)    torch.long  {0, 1}
```

CrossEntropyLoss combines LogSoftmax + NLLLoss in a single numerically stable operation.
The mathematical formula is:

```
CE(y_hat, y) = -log( exp(y_hat[y]) / sum(exp(y_hat)) )
             = -y_hat[y] + log( sum(exp(y_hat)) )
```

This is the negative log probability of the correct class under the softmax distribution.

**Class imbalance fix**: If the dataset has unequal class counts:

```python
n_fake = len(deepfake_samples)
n_real = len(original_samples)
weight = torch.tensor([1.0/n_real, 1.0/n_fake])  # inverse frequency
weight = weight / weight.sum()                     # normalise
criterion = nn.CrossEntropyLoss(weight=weight.to(device))
```

**Alternative**: BCEWithLogitsLoss with a single output neuron:
```python
# Change classifier last layer: Linear(64, 1)
# Labels: float tensor {0.0, 1.0}
criterion = nn.BCEWithLogitsLoss()
```

### Optimizer — AdamW

AdamW combines the adaptive learning rates of Adam with correct L2 weight decay:

```python
optimizer = AdamW(param_groups)
# Two param groups with different learning rates:
# Group 1 — backbone_finetune: lr=5e-6, wd=1e-5
# Group 2 — scratch_components: lr=1e-3, wd=1e-5
```

**Why AdamW and not plain Adam?**
Adam's weight decay implementation has a bug: the decay is scaled by the adaptive
learning rate factor, so parameters with small gradients (like those in saturated
layers) receive negligible weight decay even if you set a large weight_decay value.
AdamW decouples weight decay from the gradient update — it subtracts `lr * wd * param`
directly after the gradient step. This gives proper regularization and typically
better generalization.

**Why AdamW and not SGD?**
SGD with momentum is theoretically superior on large, well-tuned training regimes
(it generalises better asymptotically). However, it requires very careful LR scheduling
and is sensitive to the scale of gradients across different layers. For a complex
multi-component model (backbone + transformer + classifier) with differential learning
rates, AdamW is far more robust and requires less hyperparameter tuning.

### Scheduler — CosineAnnealingLR

```python
scheduler = CosineAnnealingLR(
    optimizer=optimizer,
    T_max=30,        # total number of epochs
    eta_min=1e-6     # minimum learning rate (floor)
)
# LR at epoch t = eta_min + (lr_max - eta_min) * (1 + cos(pi * t / T_max)) / 2
```

The LR starts at lr_max (1e-3 for scratch, 5e-6 for backbone), decreases following
a cosine curve, and bottoms out at eta_min=1e-6 after 30 epochs.

**Why cosine annealing?**
- High LR in early epochs → fast exploration of the loss landscape.
- Low LR in later epochs → fine-grained convergence to a sharp minimum.
- The smooth cosine transition avoids the sudden LR drops of step decay that can
  destabilise training.

**Recommended Improvement — Linear Warmup:**

```python
from torch.optim.lr_scheduler import LinearLR, SequentialLR

warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=5)
cosine = CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-6)
scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])
```

The 5-epoch warmup ramps LR from 1% of max to 100% of max. This prevents the freshly
initialized Transformer from making destructively large gradient steps in epoch 1,
which is the most likely cause of the stuck-at-50% accuracy problem.

---

## 9. Mixed Precision Training (AMP)

```python
from torch.cuda.amp import GradScaler, autocast

scaler = GradScaler()  # manages dynamic loss scaling

with autocast():
    # Runs safe ops in FP16 (matrix multiplies, convolutions)
    # Keeps sensitive ops in FP32 (layer norm, softmax)
    prediction = model(video_batch)
    loss = criterion(prediction, labels)

scaler.scale(loss).backward()     # loss * scale -> backward -> grad / scale
scaler.unscale_(optimizer)        # remove scaling before gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)            # if gradients are finite, updates params
scaler.update()                   # adjusts scale factor for next iteration
```

**Why use AMP?**
- FP16 tensors use 2 bytes instead of 4 (FP32) — you can fit 2x more data in GPU memory.
- NVIDIA Tensor Cores (Turing / Ampere GPUs) perform FP16 matrix multiplication
  2-8x faster than FP32.
- Result: ~1.5-2x speedup per epoch with similar accuracy.

**The GradScaler solves the FP16 underflow problem:**
In FP16, the smallest representable non-zero number is ~6e-8. Gradients in deep networks
can be smaller than this and would round to zero (underflow), causing no learning.
The GradScaler multiplies the loss by a large scale factor (e.g. 65536) before backprop,
which scales all gradients up by the same factor. After backprop, it divides the gradients
back before the optimizer step. If any gradient overflows to inf/NaN, the step is skipped
and the scale is reduced.

**Important Diagnostic:**
If accuracy is stuck at 50%, log the scaler's scale factor:
```python
logging.info(f"GradScaler loss scale: {self.scaler.get_scale()}")
```
If scale is 1 or dropping every epoch, you have gradient underflow. Fix: set
`use_mixed_precision: false` temporarily.

---

## 10. Data Augmentation

```python
# Training transforms applied per frame (dataset.py)
transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((380, 380)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Validation/Test transforms (no augmentation, only resize + normalize)
transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

**Why ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])?**
EfficientNet-B4 was pre-trained with these exact statistics computed over ImageNet's
1.28M training images. The pre-trained convolutional filters "expect" inputs in this
normalized range. If you normalize differently, the first activation maps will be
in completely the wrong range, and the pre-trained knowledge becomes unreliable.

**Why RandomHorizontalFlip(p=0.5)?**
Deepfake artifacts (face boundary blending, unnatural textures) can appear on either
side of the face depending on the GAN and the original video. Flipping ensures the model
does not learn "artifacts always appear on the left side" — a spurious correlation that
would fail on new videos where artifacts are on the right.

**Why ColorJitter?**
Real-world videos are captured under diverse lighting conditions (outdoor, indoor, different
cameras). ColorJitter simulates these variations during training, making the model more
robust to lighting differences at inference time.

**Recommended Additional Augmentations:**
```python
transforms.RandomRotation(degrees=10),       # slight rotation robustness
transforms.RandomGrayscale(p=0.1),           # some deepfake detectors degrade on grey
transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # camera blur simulation
transforms.RandomErasing(p=0.1),             # occlusion robustness
```

---

## 11. Complete Shape Journey

```
Stage           Operation                              Input Shape         Output Shape
----------------------------------------------------------------------------------------------
DataLoader      Batch of videos + labels               -                   (8,32,3,380,380)
                                                                           (8,) torch.long
----------------------------------------------------------------------------------------------
Backbone        Flatten (B,Seq) to 1 batch dim         (8,32,3,380,380)   (256,3,380,380)
                EfficientNet-B4 forward                (256,3,380,380)    (256,1792)
                Restore (B,Seq) dims                   (256,1792)         (8,32,1792)
----------------------------------------------------------------------------------------------
InputEmbedding  Linear(1792->512)                      (8,32,1792)        (8,32,512)
PositionalEnc   +pe (no shape change)                  (8,32,512)         (8,32,512)
----------------------------------------------------------------------------------------------
EncoderBlock x6 Q,K,V projections                      (8,32,512)         (8,8,32,64) x3
                Attention scores                        (8,8,32,64)        (8,8,32,32)
                Softmax + weighted sum                  (8,8,32,32)        (8,8,32,64)
                Merge heads                             (8,8,32,64)        (8,32,512)
                LayerNorm + Residual                    (8,32,512)         (8,32,512)
                FFN (512->2048->512)                    (8,32,512)         (8,32,512)
                LayerNorm + Residual                    (8,32,512)         (8,32,512)
----------------------------------------------------------------------------------------------
TemporalAttn    Linear(512->64)+ReLU+Linear(64->1)     (8,32,512)         (8,32,1)
                Softmax(dim=1)                          (8,32,1)           (8,32,1)
                Weighted sum (dim=1)                    (8,32,512)         (8,512)
----------------------------------------------------------------------------------------------
Classifier      Linear(512->512)+BN+ReLU+Drop          (8,512)            (8,512)
                Linear(512->128)+BN+ReLU+Drop          (8,512)            (8,128)
                Linear(128->64)+BN+ReLU+Drop           (8,128)            (8,64)
                Linear(64->2)                          (8,64)             (8,2)
----------------------------------------------------------------------------------------------
Loss            CrossEntropyLoss                       (8,2) + (8,)       scalar
----------------------------------------------------------------------------------------------
```

---

## 12. Learning Rates

| Component | Learning Rate | Why This Value |
|---|---|---|
| Backbone tail (top 25% of EfficientNet params) | 5e-6 (0.000005) | Pre-trained on ImageNet. Large LR destroys learned features. Very small nudges are sufficient to adapt to deepfake domain. |
| Transformer (InputEmbedding + 6 EncoderBlocks) | 1e-3 (0.001) | Randomly initialized. Needs to learn from scratch. Higher LR enables faster learning. |
| Temporal Attention | 1e-3 | Same optimizer group as Transformer — random init. |
| Classifier MLP | 1e-3 | Same optimizer group — random init. |
| Scheduler minimum (eta_min) | 1e-6 | CosineAnnealing floor. Prevents LR reaching exactly 0, which would permanently stop learning. |

**Important Recommendation**: The current main LR of 1e-3 may be too high for a 6-layer
Transformer without warmup. Reduce to 1e-4 and add warmup for stable training.

**Discriminative Fine-Tuning** (the technique used here):
- Coined by Jeremy Howard for ULMFiT (2018).
- Different layer groups get different learning rates based on how much relearning they need.
- Lower LR for pre-trained layers (backbone), higher LR for new layers (Transformer + Classifier).
- Prevents the problem of a single LR either destroying pre-trained features (if too high)
  or preventing new layers from learning (if too low).

---

## 13. Improvements

### To Improve Accuracy

**Priority 1 — Fix Learning Rate**
```yaml
# schema.yaml
model_training:
  learning_rate: 0.0001    # reduce from 0.001 by 10x
```
With a freshly initialized 6-layer Transformer, LR=0.001 without warmup causes
divergence in early epochs, locking accuracy at 50%.

**Priority 2 — Add Warmup**
```python
warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=5)
cosine = CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-6)
scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[5])
```

**Priority 3 — Label Distribution Check**
Add diagnostic logging at training start:
```python
label_counts = {0: 0, 1: 0}
for _, labels in self.train_dataloader:
    for l in labels.tolist():
        label_counts[l] += 1
    break
logging.info(f"First batch label distribution: {label_counts}")
```

**Priority 4 — Monitor GradScaler**
```python
logging.info(f"GradScaler scale: {self.scaler.get_scale()}")
```

**Priority 5 — CLS Token (Better Aggregation)**
Replace Temporal Attention with a [CLS] token approach:
```python
self.cls_token = nn.Parameter(torch.zeros(1, 1, 512))

# In forward:
cls = self.cls_token.expand(B, -1, -1)
x = torch.cat([cls, frame_features], dim=1)  # (B, 33, 512)
x = self.transformer(x)
video_repr = x[:, 0, :]  # CLS output
```

**Priority 6 — Reduce Model Size for Small Datasets**
```yaml
model_preparation:
  transformer_number_of_layers: 2
  transformer_number_of_heads: 4
  transformer_embedding_dimension: 256
```

**Priority 7 — Class Imbalance Handling**
```python
n_fake, n_real = count_samples_per_class(train_dataset)
weight = torch.tensor([1.0/n_real, 1.0/n_fake])
criterion = nn.CrossEntropyLoss(weight=weight.to(device))
```

**Priority 8 — More Augmentation**
```python
transforms.RandomRotation(10),
transforms.GaussianBlur(kernel_size=3),
transforms.RandomGrayscale(p=0.1),
```

---

### To Improve Speed

**Use PyTorch built-in TransformerEncoder (Flash Attention support)**
```python
encoder_layer = nn.TransformerEncoderLayer(
    d_model=512, nhead=8, dim_feedforward=2048,
    dropout=0.1, activation='gelu', batch_first=True
)
transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
```

**Reduce Sequence Length**
```yaml
frames_per_video: 16   # was 32 — halves attention cost (O(n^2))
```

**Use a Smaller Backbone**
```yaml
efficientnet_model_name: efficientnet_b2   # 260x260 input, 7.7M params, 3x faster
image_size: 260
feature_dimension: 1408                    # B2 output dim
```

**Cache Backbone Features**
Since 75% of the backbone is frozen, features don't change. Pre-compute and save:
```python
# Preprocessing step (run once)
model.eval()
for batch in all_videos:
    with torch.no_grad():
        features = model.extract_frame_features(batch)
    save(features, cache_path)
```

**Increase DataLoader Workers**
```yaml
number_of_workers: 4   # was 2, increase to match CPU core count
```

---

### To Improve Structure / Code Quality

**1. Add TensorBoard / WandB Logging**
```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("runs/experiment_01")
writer.add_scalar("Loss/train", train_loss, epoch)
writer.add_scalar("Accuracy/val", val_acc, epoch)
writer.add_scalar("LR/main", optimizer.param_groups[1]['lr'], epoch)
writer.add_scalar("GradScaler/scale", scaler.get_scale(), epoch)
```

**2. Gradient Norm Monitoring**
```python
total_norm = 0
for p in model.parameters():
    if p.grad is not None:
        total_norm += p.grad.data.norm(2).item() ** 2
total_norm = total_norm ** 0.5
logging.info(f"Gradient norm before clipping: {total_norm:.4f}")
```

**3. Fix DataIngestionConfig Duplication**
The `DataIngestionConfig` class is defined twice in config_entity.py (lines 6-11 and 14-20).
Remove the first definition:
```python
# config_entity.py — remove lines 5-11 (the first DataIngestionConfig)
```

**4. Use ReduceLROnPlateau as Fallback**
```yaml
scheduler: ReduceLROnPlateau   # switches to validation-loss-based LR reduction
```

---

## 14. Interview Q&A

**Q: Why EfficientNet-B4 and not a simpler CNN like ResNet-50?**

EfficientNet-B4 uses compound scaling — it jointly scales depth (more layers), width (more
channels), and resolution (larger input) using a fixed ratio found by Neural Architecture Search.
This gives better accuracy per parameter than manually designed CNNs. It was pre-trained on
1.28M ImageNet images, so it already knows how to detect edges, textures, and complex visual
patterns that are directly useful for spotting deepfake artifacts. B4 specifically was chosen
for its 380x380 native input — this larger resolution lets the model see fine-grained skin
texture artifacts that GAN generators introduce, which a 224x224 ResNet might miss entirely.

---

**Q: Why a Transformer instead of just classifying each frame independently with a CNN?**

A frame-by-frame CNN would miss temporal inconsistencies — the most reliable deepfake
signals. GAN-based deepfakes generate each frame nearly independently, so temporal
artifacts emerge: unnatural blink frequency, lip movement that doesn't sync across frames,
facial boundary flickering that appears and disappears. The Transformer's self-attention
gives every frame a global view of all other frames simultaneously, allowing it to learn
"frame 7 and frame 20 have inconsistent eye positions" — something a per-frame classifier
can never capture. RNNs could also capture this, but Transformers are faster (fully parallel),
have better gradient flow (no vanishing gradient through time), and outperform RNNs on most
sequence tasks in practice.

---

**Q: Explain the difference between your Transformer and the original from 'Attention is All You Need'.**

The original Transformer (Vaswani et al., 2017) has both an Encoder and a Decoder, designed
for seq2seq tasks like machine translation. The Decoder uses masked self-attention (cannot
attend to future positions) and cross-attention (attends to Encoder output). This project
uses only the Encoder, because the task is classification (sequence-in, label-out) — there
is no output sequence to decode. The Encoder uses unmasked self-attention, allowing every
frame to attend to every other frame bidirectionally, which is exactly what we need to detect
temporal inconsistencies across the full video.

---

**Q: What is the purpose of Positional Encoding?**

Self-attention is permutation-invariant — if you randomly shuffle the 32 input frames, the
attention computation gives the same output (it treats the input as a set, not a sequence).
But for video, temporal order is fundamental: the model needs to know "this is frame 5, that is
frame 30." Positional Encoding adds position-specific sinusoidal signals to each frame embedding
before it enters the Transformer. The sinusoidal formula ensures that relative position can be
encoded: for any fixed offset k, the positional encoding of position pos+k can be expressed as
a linear function of pos's encoding, letting the model reason about temporal distances.

---

**Q: Why BatchNorm in the Classifier but LayerNorm in the Transformer?**

BatchNorm (used in Classifier) normalises across the batch dimension for each feature. It
computes statistics (mean, variance) over the current batch of N samples. This works well
for the Classifier because inputs are independent 1D feature vectors (B, 512). However,
BatchNorm fails at inference when batch_size=1 (statistics are undefined for a single sample)
and it doesn't work properly on variable-length sequences.

LayerNorm (used in Transformer) normalises across the feature dimension of each individual
sample, independently of batch size. This makes it batch-size invariant — it works equally
well whether you have batch_size=8 in training or batch_size=1 at inference. For Transformer
sequences, LayerNorm is the universal standard because sequence lengths and batch sizes can
vary across inputs.

---

**Q: What is catastrophic forgetting and how does this project prevent it?**

Catastrophic forgetting is the phenomenon where a neural network, when fine-tuned on a new
task, loses the knowledge it learned during pre-training. Here, EfficientNet-B4 learned rich
visual representations from 1.28M ImageNet images. If we fine-tune all its parameters with
a high learning rate on our deepfake dataset, the gradients from deepfake classification would
overwrite the ImageNet weights, destroying the texture and edge detectors that are useful for
identifying GAN artifacts. This project prevents it through two mechanisms: (1) 75% of backbone
parameters are frozen — their weights never change during training. (2) The unfrozen top 25%
use a tiny learning rate of 5e-6, making only microscopic adjustments that adapt the high-level
semantics without destroying the low-level feature detectors.

---

**Q: What is Temporal Attention and how is it different from regular self-attention?**

Regular self-attention (in the Transformer) learns how each frame should attend to all other
frames to build a rich, context-aware representation for each frame. It operates in the full
embed_dim space and produces a representation for every frame.

Temporal Attention (after the Transformer) is a different, simpler mechanism. It takes the
Transformer's output (8, 32, 512) and learns a single importance scalar for each frame, then
computes a weighted sum to collapse the 32-frame sequence into one vector per video. It's not
attention in the Transformer sense — it's learned weighted aggregation. Think of it as the
model learning "for classification purposes, these 5 frames are critical and these 27 frames
are background noise."

---

**Q: Why do you use torch.long for labels and not torch.float?**

nn.CrossEntropyLoss is designed for multi-class classification and expects integer class
indices (torch.long). It uses the label as an index to select the log-probability of the
correct class: loss = -log(softmax(logits)[label]). torch.float is required for BCELoss
or MSELoss which treat the target as a continuous value. Mixing dtypes (float labels with
CrossEntropyLoss) raises a RuntimeError. Using long is also more memory-efficient (4 bytes
vs 4 bytes for float, but long is exact — no floating point rounding on class indices).

---

**Q: What is gradient clipping and why is it specifically important for Transformers?**

Gradient clipping rescales the gradient tensor during backpropagation so that its L2 norm
does not exceed a specified maximum value (max_norm=1.0 here):
```
if norm(gradients) > max_norm:
    gradients = gradients * (max_norm / norm(gradients))
```

Transformers with many layers (6 here) are prone to gradient explosion in early training:
the product of Jacobians across 6 layers can produce exponentially large gradient values.
Without clipping, a single large gradient update can "explode" the model's parameters,
causing NaN losses and making recovery impossible. Clipping keeps updates bounded and
training stable.

---

**Q: What is the actual cause of the 50% accuracy problem?**

Loss = 0.693 = ln(2) is exactly the cross-entropy of a uniform distribution over 2 classes.
This means the model outputs near-equal probabilities for both classes on every sample — it
has learned nothing and is essentially making random predictions.

The most likely root cause in this project is the main learning rate being too high (0.001)
for a 6-layer randomly initialized Transformer without a warmup phase. In epoch 1, the
random Transformer weights produce large, random gradients. Combined with a high LR, the
very first parameter update moves the model to a flat saddle point in the loss landscape.
The CosineAnnealing scheduler then reduces the LR from this bad starting point, and the
model never escapes because the LR is already too small to jump over the saddle point.

The fix is: reduce LR to 1e-4 and add a 5-epoch linear warmup. This ramps the LR from
~1e-6 to 1e-4 gradually, letting the model build initial structure before full-speed training.

---

*Document last updated: 2026-07-30*
*Project: Deepfake Detection — EfficientNet-B4 + Custom Transformer*
