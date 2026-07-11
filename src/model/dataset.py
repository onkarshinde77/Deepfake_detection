import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class DeepfakeDataset(Dataset):
    # Initialize dataset.
    def __init__(
        self,
        dataset_directory: Path,
        image_size: int,
        sequence_length: int,
        deepfake_class_name: str,
        training: bool
    ):
        self.dataset_directory = dataset_directory
        self.image_size = image_size
        self.sequence_length = sequence_length
        self.deepfake_class_name = deepfake_class_name
        self.training = training
        self.video_directory_list = self.load_video_directories()
        self.transform = self.create_transform()

    # Create image transformation pipeline.
    def create_transform(self):
        if self.training:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(
                    (self.image_size, self.image_size)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(
                (self.image_size, self.image_size)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    # Load every video directory.
    def load_video_directories(self):
        video_directory_list = []
        for class_directory in sorted(self.dataset_directory.iterdir()):
            if not class_directory.is_dir():
                continue
            label = (1 if class_directory.name == self.deepfake_class_name else 0)

            for video_directory in sorted(class_directory.iterdir()):
                if not video_directory.is_dir():
                    continue

                video_directory_list.append((video_directory,label))
        random.shuffle(video_directory_list)
        
        return video_directory_list
    
    # Return dataset size.
    def __len__(self):
        return len(self.video_directory_list)
    
        # Read all frames from a video directory.
    def read_video_frames(self, video_directory: Path):
        frame_list = []
        frame_path_list = sorted(video_directory.iterdir())
        for frame_path in frame_path_list:
            if not frame_path.is_file():
                continue

            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            frame = self.transform(frame)
            frame_list.append(frame)
            
        return frame_list

    # Return a fixed number of frames.
    def pad_or_sample_frames(self, frame_list):
        if len(frame_list) == 0:
            raise ValueError("No valid frames found.")

        if len(frame_list) > self.sequence_length:
            interval = len(frame_list) / self.sequence_length
            sampled_frames = []

            for frame_index in range(self.sequence_length):
                sampled_frames.append(frame_list[int(frame_index * interval)])
            return sampled_frames
        
        while len(frame_list) < self.sequence_length:
            frame_list.append(frame_list[-1])

        return frame_list

    # Return one training sample.
    def __getitem__(self, index):
        video_directory, label = self.video_directory_list[index]
        print(f"Loading Index: {index} | {video_directory}")
        frame_list = self.read_video_frames(video_directory)

        frame_list = self.pad_or_sample_frames(frame_list)
        video_tensor = torch.stack(frame_list,dim=0)
        label_tensor = torch.tensor(label,dtype=torch.long)

        return (video_tensor,label_tensor)
