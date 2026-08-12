python -m venv .venv
.venv/Scripts/activate
python -m pip install -r requirements.txt

# activate gpu virtual enviroment
wsl -d Ubuntu -u meow
# activate virtual environment
conda activate tfgpu         # if rename this tfgpu -> pygpu then execute this command --> conda create --name pygpu --clone tfgpu
# test the GPU availability
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not Available'); print('CUDA Version:', torch.version.cuda)"


# check GPU info in PC
nvidia-smi
# Continuously monitor VRAM (refresh every second)
nvidia-smi -l 2

# Backend run (first activate virtual environment )
cd /mnt/f/Projects/Deepfake_detection
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Frontend
conda deactivate
cd /mnt/f/Projects/Deepfake_detection/frontend
npm run dev