import random
from pathlib import Path
from typing import List
import cv2
import time
import torch
from PIL import Image
import torchvision.transforms as T
from torchvision import transforms
from torch.utils.data import Dataset

from src.logger.logger import logging

class DeepfakeDataset(Dataset):

    def __init__(self,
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
        self.training = training      # it is used to decide data argumentation at training time not in Validation/Testing time
        self._sample_saved = False
        self.transform = self.create_transform()
        self.video_directory_list = self.load_video_directories()

    def create_transform(self):
        # if self.training:
        #     logging.info("I am in create_transform function dataset.py file to tranform image for training")
        #     return transforms.Compose([
        #         transforms.ToPILImage(), # converts this NumPy array into a PIL (Python Imaging Library) Image object.
        #         transforms.Resize((self.image_size, self.image_size)),
        #         transforms.RandomHorizontalFlip(p=0.5),
        #         transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        #         transforms.ToTensor(),
        #         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        #     ])
        logging.info("I am in create_transform function dataset.py file to tranform image for validation/testing")
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_video_directories(self):
        video_directory_list = []
        skipped = 0
        for class_directory in sorted(self.dataset_directory.iterdir()):
            # class_directory : deepfake or original only
            if not class_directory.is_dir():
                continue
            label = 1 if class_directory.name == self.deepfake_class_name else 0
            for video_directory in sorted(class_directory.iterdir()):
                # video_directory = folder name of video ex:001_532 (its contains 32 frames)
                if not video_directory.is_dir():
                    continue
                if not self.has_valid_frames(video_directory):
                    skipped += 1
                    continue
                # logging.info(f"load video for create dataset in video_directory_list : {video_directory} : lable : {label}") # remove this after
                video_directory_list.append((video_directory, label))
        if skipped > 0:
            logging.info(f"[DeepfakeDataset] WARNING: Skipped {skipped} empty video directories.")
            print(f"[DeepfakeDataset] WARNING: Skipped {skipped} empty video directories.")
        random.shuffle(video_directory_list)
        return video_directory_list

    def has_valid_frames(self, video_directory: Path) -> bool:
        count=0
        for item in video_directory.iterdir():
            if item.is_file(): count+=1
            else: return False
        return count==32
                
    # remove this after complete the project
    def save_augmentation_sample(self, original_rgb, transformed_tensor):
        if getattr(self, '_sample_saved', False):
            return
        self._sample_saved = True
        
        try:
            save_dir = Path("artifacts/sample_data_argumentation")
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Save original image (resized to target image size for comparison)
            orig_img = Image.fromarray(original_rgb)
            orig_img = orig_img.resize((self.image_size, self.image_size))
            orig_img.save(save_dir / "1_original_sample.jpg")
            
            # Save augmented image (un-normalize it first)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            unnormalized = transformed_tensor * std + mean
            unnormalized = torch.clamp(unnormalized, 0, 1)
            
            aug_img = T.ToPILImage()(unnormalized)
            aug_img.save(save_dir / "2_augmented_sample.jpg")
            
        except Exception as e:
            print(f"Failed to save augmentation sample: {e}")

    def read_video_frames(self, video_directory: Path):
        read_start = time.perf_counter() # temporaty code remove it after
        frame_list = []
        frame_path_list = sorted(video_directory.iterdir())
        for frame_path in frame_path_list:
            if not frame_path.is_file():
                continue
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            transformed_frame = self.transform(frame)
            
            # if self.training and not getattr(self, '_sample_saved', False):
            #     self.save_augmentation_sample(frame, transformed_frame)
                
            del frame
            frame_list.append(transformed_frame)
        logging.info(
            f"Read {len(frame_list)} frames from "
            f"{video_directory.name} in "
            f"{time.perf_counter()-read_start:.3f} sec"
        ) # temporaty code remove it after
        return frame_list

    def pad_or_sample_frames(self, frame_list)->List:
        if len(frame_list) == 0:
            raise ValueError("No valid frames found after reading video directory.")
        if len(frame_list) > self.sequence_length:
            interval = len(frame_list) / self.sequence_length
            return [frame_list[int(i * interval)] for i in range(self.sequence_length)]
        # this loop is adding the last frame repeated until list size becomes 32
        while len(frame_list) < self.sequence_length:
            frame_list.append(frame_list[-1])
        return frame_list

    def __len__(self):
        return len(self.video_directory_list)

    def __getitem__(self, index):
        sample_start = time.perf_counter() # temporaty code remove it after
        video_directory, label = self.video_directory_list[index]
        frame_list = self.read_video_frames(video_directory)
        frame_list = self.pad_or_sample_frames(frame_list)
        video_tensor = torch.stack(frame_list, dim=0)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        logging.info(
            f"Dataset item {index} loaded in "
            f"{time.perf_counter()-sample_start:.3f} sec"
        ) # temporaty code remove it after
        return video_tensor, label_tensor

