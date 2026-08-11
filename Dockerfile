# Use the official PyTorch image with CUDA support so the GPU works out-of-the-box
FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime

# Set environment variables to prevent python from writing pyc files and to buffer stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# The PyTorch image is based on Ubuntu. 
# We need to install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt /app/

# Install the Python dependencies
# Note: torch and torchvision are already installed in this base image, 
# but pip will just verify they match requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Also install insightface and onnxruntime if they are missing from requirements.txt
# Using onnxruntime-gpu ensures insightface can use the GPU as well
RUN pip install --no-cache-dir insightface onnxruntime-gpu

# Copy the entire project directory into the container
COPY . /app/

# For now, default command can run the prediction pipeline
CMD ["python", "src/pipeline/predict_pipeline.py"]
