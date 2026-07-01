## Total model is needed in our project
1. RetinaFace (Use pretrained weights.)     # Model to detect face in the image
2. EfficientNet-B4 
- (This is the main deep learning model. Use pretrained weights.) 
- (Model to extract features from the face)
3. Attention Module (Use pretrained weights.)   # Module to focus on important features
4. Dense Classifier                      # Classifier to classify the face as real or fake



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


<!-- change this before actual training start -->
data_dir name in yaml file
epochs 5 -> 30 
batch_size = 7 -> 8 or more