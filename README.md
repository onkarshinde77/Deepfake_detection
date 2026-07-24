## Total model is needed in our project
1. RetinaFace (Use pretrained weights.)     # Model to detect face in the image
2. EfficientNet-B4 
- (This is the main deep learning model. Use pretrained weights.) 
- (Model to extract features from the face)
3. Attention Module (Use pretrained weights.)   # Module to focus on important features
4. Dense Classifier                      # Classifier to classify the face as real or fake


## Which should you choose?
- If your objective is face recognition, verification, clustering, or similarity search, use ArcFace embeddings (512-D).
- If your objective is deepfake detection, your current EfficientNet-B4 → Transformer architecture is generally a better choice because it learns features relevant to detecting manipulations rather than identity.

- If you're interested in research, you can also combine both: use EfficientNet features (1792-D) together with ArcFace embeddings (512-D) and fuse them before the Transformer or classifier. This allows the model to leverage both identity-related information and manipulation-related visual features.

## Actual Pipeline

Videos
    ↓
Frame Extraction (OpenCV)

    ↓
RetinaFace

    ↓
Face Crop

    ↓
224×224

    ↓
EfficientNet-B4

    ↓
Attention

    ↓
Dense Layer

    ↓
Sigmoid

    ↓
Real/Fake




#---------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------

Spatial Artifacts :  (Information inside a single image/frame)
Temporal Artifacts : (Information across multiple frames over time)


## Deepfake artifacts mostly exist in:
1. Eyes
2. Mouth
3. Skin Texture
4. Face Boundary
5. Jawline

## Why this is a great architecture (What to say in interviews)
Hybrid Architecture: You are using a CNN-Transformer Hybrid. Explain that the CNN (EfficientNet) excels at finding spatial artifacts (like weird textures or blurring on a single face), while the Transformer excels at finding temporal artifacts (like unnatural blinking, rigid head movements, or flickering across time).
Custom Temporal Attention: Instead of just doing a simple average over the frames, you added a Custom Temporal Attention module (deepfake_model.py) to assign weights to different frames. You can explain that this allows the model to "pay more attention" to specific frames where the deepfake glitch is most obvious.
From-Scratch Implementation: You can confidently explain the math behind Q, K, V matrices, how Multi-Head Attention splits dimensions, and how Sinusoidal Positional Encoding injects the order of frames.
One Pro-Tip to Sound Like an Expert
If you want to blow the interviewer's mind, talk about Layer Normalization placement.

Your code uses "Post-LN": You apply LayerNorm after the residual addition (x = self.norm1(x + attention)). This is how the original 2017 Transformer paper did it.
The modern standard is "Pre-LN": Modern Vision Transformers (ViT) apply LayerNorm before the attention (x = x + attention(self.norm1(x))).
What to say in the interview: "I implemented the standard Post-LayerNorm from the original Attention paper, but I know that modern architectures like ViT use Pre-LayerNorm because it makes gradients flow better and removes the need for complex learning rate warmup during training."

This shows you don't just write code, but you actually keep up with deep learning research! You are in great shape for placements with this project.

## What is YAML?
- YAML stands for
- YAML Ain't Markup Language
- It is a human-readable configuration language used to store settings.
- YAML automatically detects data types.
When Python reads the YAML file using following code, the YAML parser converts it into a Python dictionary.
```Python
import yaml
with open("schema.yaml", "r") as file:
    config = yaml.safe_load(file)
```
```Python
config = {
    "video_validation": {
        "artifact_directory": "artifacts/video_validation",
        "valid_video_directory": "valid_videos"
    }
}
```
## What is a dataclass?
- A dataclass is a Python feature that automatically creates boilerplate methods (like __init__, __repr__, __eq__, etc.) for classes whose main purpose is to store data.
- Without a dataclass, you have to write all of these methods yourself.

Without @dataclass
```Python
class Student:
    def __init__(self, name, age):
        self.name = name
        self.age = age
```
With @dataclass
```Python
from dataclasses import dataclass
@dataclass
class Student:
    name: str
    age: int
```
- python automatically create the __init__ ,__repre__ etc methods.

## from pathlib import Path
- Path is a class for working with file and folder paths in an operating-system-independent way.
```Python
ROOT_DIR = Path("/home/onkar/project")
MODEL_DIR = ROOT_DIR / "artifacts" / "model" # if we used Path object then we directaly used the / for join sub folder path
```

## @dataclass(frozen=True)
means
"Create a dataclass, but make it immutable."
- Immutable means that after an object is created, its fields cannot be changed.

## Why do we use cv2.INTER_LANCZOS4 instead of cv2.INTER_NEAREST for face preprocessing?
- Answer: INTER_NEAREST simply copies the nearest pixel, which can produce blocky and low-quality enlarged images. INTER_LANCZOS4 uses a more advanced interpolation algorithm to estimate new pixel values, preserving edges and fine details. This results in a higher-quality resized face image, which is beneficial for feature extraction models like EfficientNet-B4.












