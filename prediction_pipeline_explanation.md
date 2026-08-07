# Deepfake Detection — Complete Prediction Pipeline Explained

## 1. What Model Is Used?

Your model is called **`DeepfakeModel`** and it is a **4-stage hybrid architecture** that combines a CNN backbone with a Transformer. Each stage has a specific job:

```
INPUT VIDEO
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1: EfficientNet-B4 (Spatial Feature Extraction)          │
│           "What is in each frame?"                              │
├─────────────────────────────────────────────────────────────────┤
│  Stage 2: Transformer Encoder (Temporal Relationship Learning)  │
│           "How do the frames relate to each other over time?"   │
├─────────────────────────────────────────────────────────────────┤
│  Stage 3: Temporal Attention (Frame Importance Weighting)       │
│           "Which frames matter the most?"                       │
├─────────────────────────────────────────────────────────────────┤
│  Stage 4: MLP Classifier (Final Binary Decision)                │
│           "Deepfake or Original?"                               │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 1 — EfficientNet-B4 (Backbone)
- Pre-trained on ImageNet, fine-tuned on your data.
- Top 25% of backbone layers are unfrozen (fine-tuned); the bottom 75% stay frozen.
- Input: one face image `[C=3, H=380, W=380]`
- Output: a **1792-dimensional feature vector** per frame.
- This captures spatial forgery artifacts like unnatural skin textures, blending edges, and lighting inconsistencies in each face.

### Stage 2 — Transformer Encoder (`DeepfakeTransformer`)
- A custom Transformer with **6 encoder layers**, **8 attention heads**, `embed_dim=512`.
- First projects 1792 → 512 via a Linear layer.
- Then adds **sinusoidal positional encoding** so the model knows the frame order.
- Processes all 32 frames **simultaneously** using multi-head self-attention.
- Input: `[Batch, 32 frames, 1792 features]`
- Output: `[Batch, 32 frames, 512 features]`
- This captures **temporal patterns** — e.g., deepfakes often have subtle flickering or inconsistent blending that changes across frames.

### Stage 3 — Temporal Attention
- A small neural network: `Linear(512→64) → ReLU → Linear(64→1) → Softmax`
- Assigns an **importance weight** to each of the 32 frames.
- Output: weighted sum of all 32 frame representations → single `[512]` vector.
- This focuses on the most "suspicious" frames rather than averaging all equally.

### Stage 4 — MLP Classifier
- Fully connected layers: `512 → 512 → 128 → 64 → 1`
- Each hidden layer has **BatchNorm + ReLU + Dropout (0.1)**.
- Output: a single **raw logit** (not a probability).
- At prediction time: `sigmoid(logit) ≥ 0.5` → **Deepfake**, else → **Original**.

> [!NOTE]
> The model was trained with **`BCEWithLogitsLoss`** (Binary Cross Entropy + Sigmoid combined), so the model outputs a **raw logit**, NOT a softmax probability. The final prediction applies `torch.sigmoid()` to convert it to a probability.

---

## 2. Complete Prediction Pipeline — Step by Step

```
predict_pipeline.py
    │
    ├── ConfigurationManager          ← Load schema.yaml
    ├── ModelPreparation              ← Build model architecture
    └── Prediction.initiate_prediction(video_path)
            │
            ├── Step 1: create_artifact_directories()
            ├── Step 2: load_trained_model()
            ├── Step 3: extract_frames()
            ├── Step 4: detect_faces()
            ├── Step 5: create_input_tensor()
            ├── Step 6: predict()
            └── Step 7: save_prediction()
```

---

### Step 1 — Create Artifact Directories
Creates output folders:
```
artifacts/prediction/
    ├── extracted_frames/    ← raw frames from video
    ├── detected_faces/      ← cropped face images
    └── prediction_result.json
```

---

### Step 2 — Load Trained Model
```python
model.load_state_dict(torch.load("artifacts/model_training/trained_model/best_model.pth"))
model.eval()
```
- Loads the best weights saved during training (lowest validation loss).
- Sets `model.eval()` — disables dropout and makes BatchNorm use running stats.

---

### Step 3 — Extract Frames from Video
```
Input video (e.g., 300 total frames)
    │
    └── Uniform sampling → 32 frames
             Frame indices: [0, 9, 18, 27, ..., 291]
             Saves: frame_0001.jpg, frame_0002.jpg ... frame_0032.jpg
             Location: artifacts/prediction/extracted_frames/
```

**Why uniform sampling?** The model expects exactly **32 frames** (from `sequence_length: 32` in schema). This matches training — during training, each video also provides 32 uniformly sampled frames.

If video has fewer than 32 frames → all frames are used.

---

### Step 4 — Detect & Crop Faces (InsightFace `buffalo_l`)
This is a **critical step** — the model was trained on **face crops only**, not full frames.

```
For each of the 32 frames:
    │
    ├── Read frame (BGR, OpenCV)
    ├── Run InsightFace buffalo_l detector
    │       ├── Filter faces: confidence ≥ 0.60
    │       └── Select the LARGEST face (if multiple people)
    ├── Crop the face bounding box
    ├── Resize to 380×380 px (INTER_LANCZOS4)
    └── Save to artifacts/prediction/detected_faces/frame_XXXX.jpg
```

> [!IMPORTANT]
> **InsightFace is used** (same as during training in `face_detection.py`). The original code used MTCNN which was **wrong** — different detector produces different crops → bad predictions.
> 
> Faces are resized to exactly **380×380 px** matching `face_output_size: 380` in schema — same as training data.

If no face is found in a frame → that frame is **skipped** (not used for prediction).

---

### Step 5 — Create Input Tensor (Transform + Pad)

**For each detected face:**
```
face_XXXX.jpg (380×380 BGR)
    │
    ├── cv2.imread() → BGR numpy array
    ├── cvtColor BGR → RGB numpy array
    ├── Image.fromarray() → PIL Image
    │
    └── Transform (matching training dataset.py):
            ├── Resize(380, 380)   ← already 380 but ensures consistency
            ├── ToTensor()         ← [0,255] → [0.0, 1.0] float, shape [3, 380, 380]
            └── Normalize(
                    mean=[0.485, 0.456, 0.406],   ← ImageNet stats
                    std= [0.229, 0.224, 0.225]
                )
```

**Then stack into video tensor:**
```
If detected_faces < 32:
    → Repeat last face until you have 32  (padding, matches dataset.py)
If detected_faces > 32:
    → Take first 32

Final tensor shape: [1, 32, 3, 380, 380]
                     │   │   │   │    └── Width
                     │   │   │   └── Height
                     │   │   └── Channels (RGB)
                     │   └── Sequence (32 frames)
                     └── Batch size = 1
```

---

### Step 6 — Forward Pass Through Model

```
Input: [1, 32, 3, 380, 380]
│
│ ── EfficientNet-B4 (applied to each frame independently) ──
│    Reshape: [1×32, 3, 380, 380] = [32, 3, 380, 380]
│    EfficientNet output: [32, 1792]
│    Reshape back: [1, 32, 1792]
│
│ ── Linear Projection ──
│    1792 → 512
│    Shape: [1, 32, 512]
│
│ ── Sinusoidal Positional Encoding ──
│    Adds frame position info
│    Shape: [1, 32, 512]  (unchanged)
│
│ ── 6× Transformer Encoder Layers ──
│    Multi-Head Self-Attention (8 heads) + FFN + LayerNorm
│    Shape: [1, 32, 512]  (unchanged)
│
│ ── Temporal Attention ──
│    Assigns weight to each frame: [1, 32, 1]
│    Weighted sum → [1, 512]
│
│ ── MLP Classifier ──
│    512 → 512 → 128 → 64 → 1
│    Output: [1, 1]  ← raw logit
│
└── sigmoid(logit) → probability ∈ [0.0, 1.0]
         ≥ 0.5  →  "Deepfake"   (class 1)
         < 0.5  →  "Original"   (class 0)
```

---

### Step 7 — Save Result

```json
{
    "prediction": "Deepfake",
    "probability": 0.9231
}
```

Saved to: `artifacts/prediction/prediction_result.json`

The **probability shown is the confidence** for the predicted label:
- If predicted = "Deepfake" → probability = `sigmoid(logit)` (e.g., 0.92 means 92% sure it's fake)
- If predicted = "Original" → probability = `1 - sigmoid(logit)` (e.g., 0.85 means 85% sure it's real)

---

## 3. Key Numbers from `schema.yaml`

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sequence_length` | 32 | Frames extracted per video |
| `face_output_size` | 380 | Face crop size in pixels |
| `image_size` | 380 | Model input image size |
| `feature_dimension` | 1792 | EfficientNet-B4 output features |
| `transformer_embedding_dimension` | 512 | Transformer internal dimension |
| `transformer_number_of_heads` | 8 | Multi-head attention heads |
| `transformer_number_of_layers` | 6 | Transformer encoder depth |
| `minimum_face_confidence` | 0.60 | InsightFace minimum detection score |

---

## 4. Full Data Flow Diagram

```
MP4 Video
    │
    ▼
[Frame Extraction]
    32 uniformly-sampled frames (JPEG)
    │
    ▼
[Face Detection — InsightFace buffalo_l]
    Detect → Filter (conf≥0.60) → Largest face → Crop → Resize 380×380
    (frames without faces are skipped)
    │
    ▼
[Transform — Matching Training]
    BGR → RGB → PIL → Resize(380) → ToTensor → Normalize(ImageNet)
    Pad/trim to exactly 32 faces
    │
    ▼
[Stack → Tensor]
    Shape: [1, 32, 3, 380, 380]
    │
    ▼
[EfficientNet-B4]
    Per-frame spatial features
    Shape: [1, 32, 1792]
    │
    ▼
[Linear Projection + Positional Encoding]
    Shape: [1, 32, 512]
    │
    ▼
[6× Transformer Encoder]
    Cross-frame temporal relationships
    Shape: [1, 32, 512]
    │
    ▼
[Temporal Attention]
    Weighted aggregation of frames
    Shape: [1, 512]
    │
    ▼
[MLP Classifier]
    512 → 512 → 128 → 64 → 1
    │
    ▼
[sigmoid(logit)]
    ≥ 0.5 → "Deepfake" | < 0.5 → "Original"
    │
    ▼
prediction_result.json
```
