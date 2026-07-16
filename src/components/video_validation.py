from pandas.core.indexers import objects
import json
import shutil
import sys
from pathlib import Path
import cv2

from src.logger.logger import logging
from src.exception.exception import CustomException
from src.constants import SUPPORTED_VIDEO_EXTENSIONS
from src.entity.config_entity import VideoValidationConfig
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    VideoValidationArtifact
)

class VideoValidation:
    def __init__(self,
        video_validation_config: VideoValidationConfig,
        data_ingestion_artifact: DataIngestionArtifact
    ):
        self.video_validation_config = video_validation_config
        self.data_ingestion_artifact = data_ingestion_artifact

    # Check whether validation artifact already exists.
    def is_artifact_present(self) -> bool:
        return self.video_validation_config.validation_report_file_path.exists()

    # Load validation report from existing artifact.
    def load_validation_report(self) -> dict:
        # json.dump(obj, file)	Write Python object → JSON file
        # json.load(file)	Read JSON file → Python object
        file_name = self.video_validation_config.validation_report_file_path
        with open(file_name,"r", encoding="utf-8") as json_file:
            return json.load(json_file)

    # Build artifact object from an existing validation report.
    def build_video_validation_artifact(self, validation_report: dict) -> VideoValidationArtifact:
        deepfake_summary = validation_report.get("deepfake", {}).get("summary", {})
        original_summary = validation_report.get("original", {}).get("summary", {})

        valid_deepfake_videos = deepfake_summary.get("valid_videos", 0)
        valid_original_videos = original_summary.get("valid_videos", 0)
        invalid_deepfake_videos = deepfake_summary.get("invalid_videos", 0)
        invalid_original_videos = original_summary.get("invalid_videos", 0)

        return VideoValidationArtifact(
            artifact_directory=self.video_validation_config.artifact_directory,
            validated_dataset_directory=self.video_validation_config.validated_dataset_directory,
            validated_deepfake_directory=self.video_validation_config.validated_deepfake_directory,
            validated_original_directory=self.video_validation_config.validated_original_directory,
            validation_report_file_path=self.video_validation_config.validation_report_file_path,
            valid_deepfake_videos=valid_deepfake_videos,
            valid_original_videos=valid_original_videos,
            invalid_deepfake_videos=invalid_deepfake_videos,
            invalid_original_videos=invalid_original_videos,
            total_valid_videos=valid_deepfake_videos + valid_original_videos,
            total_invalid_videos=invalid_deepfake_videos + invalid_original_videos
        )

    # Create required artifact directories.
    def create_artifact_directories(self):
        self.video_validation_config.artifact_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_dataset_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_deepfake_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.video_validation_config.validated_original_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Validate all videos inside a directory.
    def validate_video_directory(self,source_directory: Path,destination_directory: Path):
        valid_video_count = 0
        invalid_video_count = 0
        validation_report = {}
        video_path_list = self.get_video_paths(source_directory)

        sizes_mb = []
        frame_counts = []
        quality_scores = []
        formats = {}

        bitrates = []
        durations = []
        aspect_ratios = []
        average_bytes_per_frame = []

        for video_path in video_path_list:
            is_valid, validation_message, metadata = self.is_video_valid(video_path)
            validation_report[video_path.name] = {
                "is_valid": is_valid,
                "message": validation_message,
                **metadata
            }

            sizes_mb.append(metadata["file_size_mb"])
            frame_counts.append(metadata["frame_count"])
            quality_scores.append(metadata["quality_score"])
            formats[metadata["format"]] = formats.get(metadata["format"], 0) + 1
            bitrates.append(metadata["bitrate"])
            durations.append(metadata["duration_seconds"])
            aspect_ratios.append(metadata["aspect_ratio"] or 0)
            average_bytes_per_frame.append(metadata["average_bytes_per_frame"])

            if is_valid:
                self.copy_valid_video(
                    source_video_path=video_path,
                    destination_directory=destination_directory
                )
                valid_video_count += 1
                logging.info(
                    f"Valid Video : {video_path.name} | Resolution: {metadata['resolution']}"
                )
            else:
                invalid_video_count += 1
                logging.warning(
                    f"Invalid Video : {video_path.name} -> {validation_message}"
                )

        summary = {
            "total_videos": len(video_path_list),
            "valid_videos": valid_video_count,
            "invalid_videos": invalid_video_count,
            "max_size_mb": round(max(sizes_mb), 3) if sizes_mb else 0,
            "min_size_mb": round(min(sizes_mb), 3) if sizes_mb else 0,
            "avg_size_mb": round(sum(sizes_mb) / len(sizes_mb), 3) if sizes_mb else 0,
            "max_frame_count": max(frame_counts) if frame_counts else 0,
            "min_frame_count": min(frame_counts) if frame_counts else 0,
            "avg_frame_count": round(sum(frame_counts) / len(frame_counts), 3) if frame_counts else 0,
            "max_quality_score": round(max(quality_scores), 3) if quality_scores else 0,
            "min_quality_score": round(min(quality_scores), 3) if quality_scores else 0,
            "avg_quality_score": round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0,
            "max_duration_seconds": round(max(durations), 3) if durations else 0,
            "min_duration_seconds": round(min(durations), 3) if durations else 0,
            "avg_duration_seconds": round(sum(durations) / len(durations), 3) if durations else 0,
            "max_bitrate": max(bitrates) if bitrates else 0,
            "min_bitrate": min(bitrates) if bitrates else 0,
            "avg_bitrate": round(sum(bitrates) / len(bitrates), 3) if bitrates else 0,
            "max_aspect_ratio": round(max(aspect_ratios), 3) if aspect_ratios else 0,
            "min_aspect_ratio": round(min(aspect_ratios), 3) if aspect_ratios else 0,
            "avg_aspect_ratio": round(sum(aspect_ratios) / len(aspect_ratios), 3) if aspect_ratios else 0,
            "max_bytes_per_frame": round(max(average_bytes_per_frame), 3) if average_bytes_per_frame else 0,
            "min_bytes_per_frame": round(min(average_bytes_per_frame), 3) if average_bytes_per_frame else 0,
            "avg_bytes_per_frame": round(sum(average_bytes_per_frame) / len(average_bytes_per_frame), 3) if average_bytes_per_frame else 0,
            "video_formats": formats
        }

        return (
            valid_video_count,
            invalid_video_count,
            validation_report,
            summary
        )

    # Return all supported videos from a directory.
    def get_video_paths(self, video_directory: Path) -> list[Path]:
        video_path_list = []
        for video_path in sorted(video_directory.iterdir()):
            if not video_path.is_file():
                continue
            if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                continue
            video_path_list.append(video_path)
        return video_path_list

    # Extract metadata from a video file.
    def get_video_metadata(self, video_path: Path) -> dict:
        file_size_bytes = video_path.stat().st_size
        file_size_mb = round(file_size_bytes / (1024 * 1024), 3)
        video_capture = cv2.VideoCapture(str(video_path))
        if not video_capture.isOpened():
            video_capture.release()
            return {
                "file_size_bytes": file_size_bytes,
                "file_size_mb": file_size_mb,
                "frame_count": 0,
                "fps": 0.0,
                "width": 0,
                "height": 0,
                "resolution": None,
                "aspect_ratio": None,
                "duration_seconds": 0.0,
                "codec": None,
                "format": video_path.suffix.lower().lstrip('.'),
                "bitrate": 0,
                "quality_score": 0,
                "average_bytes_per_frame": 0
            }

        frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(video_capture.get(cv2.CAP_PROP_FPS))
        width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        bitrate = 0
        if hasattr(cv2, "CAP_PROP_BITRATE"):
            bitrate = int(video_capture.get(cv2.CAP_PROP_BITRATE) or 0)
        fourcc_int = int(video_capture.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = ".".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]) if fourcc_int else None
        video_capture.release()

        duration_seconds = round(frame_count / fps, 3) if fps else 0.0
        resolution = f"{width}x{height}" if width and height else None
        aspect_ratio = round(width / height, 3) if width and height else None
        quality_score = round(width * height * fps, 3) if width and height and fps else 0
        average_bytes_per_frame = round(file_size_bytes / frame_count, 3) if frame_count else 0

        return {
            "file_size_bytes": file_size_bytes,
            "file_size_mb": file_size_mb,
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "duration_seconds": duration_seconds,
            "codec": fourcc,
            "format": video_path.suffix.lower().lstrip('.'),
            "bitrate": bitrate,
            "quality_score": quality_score,
            "average_bytes_per_frame": average_bytes_per_frame
        }

    # Validate a single video.
    def is_video_valid(self, video_path: Path) -> tuple[bool, str, dict]:
        metadata = self.get_video_metadata(video_path)
        if metadata["frame_count"] < self.video_validation_config.minimum_frame_count:
            return False, "Insufficient frame count.", metadata
        if metadata["fps"] < self.video_validation_config.minimum_fps:
            return False, "Invalid FPS.", metadata
        if metadata["width"] <= 0 or metadata["height"] <= 0:
            return False, "Invalid frame resolution.", metadata
        if metadata["width"] < self.video_validation_config.minimum_width or metadata["height"] < self.video_validation_config.minimum_height:
            return False, (
                f"Invalid video size: {metadata['width']}x{metadata['height']} "
                f"(minimum {self.video_validation_config.minimum_width}x{self.video_validation_config.minimum_height})."
            ), metadata

        return True, "Valid video.", metadata
    
    # Copy a validated video to the destination directory.
    def copy_valid_video(self, source_video_path: Path, destination_directory: Path):
        destination_video_path = destination_directory / source_video_path.name
        shutil.copy2(source_video_path,destination_video_path)

    # Save validation report as JSON.
    def save_validation_report(self, validation_report: dict):

        with open(
            self.video_validation_config.validation_report_file_path,
            "w",
            encoding="utf-8"
        ) as json_file:
            json.dump(validation_report,json_file,indent=4)

    # Execute complete Video Validation pipeline.
    def initiate_video_validation(self) -> VideoValidationArtifact:
        try:
            logging.info("Video Validation started.")

            if self.is_artifact_present():
                logging.info("Video validation artifact already exists. Skipping validation step.")
                validation_report = self.load_validation_report()
                logging.info(f"Validation report loaded: {str(validation_report)}")
                artifact_obj = self.build_video_validation_artifact(validation_report)
                return artifact_obj

            self.create_artifact_directories()

            # for deepfake video
            (   valid_deepfake_videos,
                invalid_deepfake_videos,
                deepfake_validation_report,
                deepfake_summary
            ) = self.validate_video_directory(
                source_directory=self.data_ingestion_artifact.deepfake_directory,
                destination_directory=self.video_validation_config.validated_deepfake_directory
            )

            (
                valid_original_videos,
                invalid_original_videos,
                original_validation_report,
                original_summary
            ) = self.validate_video_directory(
                source_directory=self.data_ingestion_artifact.original_directory,
                destination_directory=self.video_validation_config.validated_original_directory
            )

            formats = deepfake_summary["video_formats"].copy()
            for fmt, count in original_summary["video_formats"].items():
                formats[fmt] = formats.get(fmt, 0) + count

            total_videos = deepfake_summary["total_videos"] + original_summary["total_videos"]
            total_valid_videos = valid_deepfake_videos + valid_original_videos
            total_invalid_videos = invalid_deepfake_videos + invalid_original_videos

            overall_summary = {
                "total_videos": total_videos,
                "valid_videos": total_valid_videos,
                "invalid_videos": total_invalid_videos,
                "max_size_mb": max(deepfake_summary["max_size_mb"], original_summary["max_size_mb"]),
                "min_size_mb": min(deepfake_summary["min_size_mb"], original_summary["min_size_mb"]),
                "avg_size_mb": round(
                    (deepfake_summary["avg_size_mb"] * deepfake_summary["total_videos"] + original_summary["avg_size_mb"] * original_summary["total_videos"]) / total_videos,
                    3
                ) if total_videos else 0,
                "max_frame_count": max(deepfake_summary["max_frame_count"], original_summary["max_frame_count"]),
                "min_frame_count": min(deepfake_summary["min_frame_count"], original_summary["min_frame_count"]),
                "avg_frame_count": round(
                    (deepfake_summary["avg_frame_count"] * deepfake_summary["total_videos"] + original_summary["avg_frame_count"] * original_summary["total_videos"]) / total_videos,
                    3
                ) if total_videos else 0,
                "max_quality_score": max(deepfake_summary["max_quality_score"], original_summary["max_quality_score"]),
                "min_quality_score": min(deepfake_summary["min_quality_score"], original_summary["min_quality_score"]),
                "avg_quality_score": round(
                    (deepfake_summary["avg_quality_score"] * deepfake_summary["total_videos"] + original_summary["avg_quality_score"] * original_summary["total_videos"]) / total_videos,
                    3
                ) if total_videos else 0,
                "video_formats": formats,
                "max_bitrate": max(deepfake_summary["max_bitrate"], original_summary["max_bitrate"]),
                "min_bitrate": min(deepfake_summary["min_bitrate"], original_summary["min_bitrate"]),
                "avg_bitrate": round(
                    (deepfake_summary["avg_bitrate"] * deepfake_summary["total_videos"] + original_summary["avg_bitrate"] * original_summary["total_videos"]) / total_videos,
                    3
                ) if total_videos else 0
            }

            validation_report = {
                "deepfake": {
                    "videos": deepfake_validation_report,
                    "summary": deepfake_summary
                },
                "original": {
                    "videos": original_validation_report,
                    "summary": original_summary
                },
                "overall_summary": overall_summary
            }

            self.save_validation_report(validation_report)

            total_valid_videos = (
                valid_deepfake_videos +
                valid_original_videos
            )

            total_invalid_videos = (
                invalid_deepfake_videos +
                invalid_original_videos
            )

            logging.info(f"Valid Deepfake Videos : {valid_deepfake_videos}")
            logging.info(f"Valid Original Videos : {valid_original_videos}")
            logging.info(f"Invalid Deepfake Videos : {invalid_deepfake_videos}")
            logging.info(f"Invalid Original Videos : {invalid_original_videos}")
            logging.info(f"Total Valid Videos : {total_valid_videos}")
            logging.info(f"Total Invalid Videos : {total_invalid_videos}")
            logging.info("Video Validation completed.")

            return VideoValidationArtifact(
                artifact_directory=self.video_validation_config.artifact_directory,
                validated_dataset_directory=self.video_validation_config.validated_dataset_directory,
                validated_deepfake_directory=self.video_validation_config.validated_deepfake_directory,
                validated_original_directory=self.video_validation_config.validated_original_directory,
                validation_report_file_path=self.video_validation_config.validation_report_file_path,
                valid_deepfake_videos=valid_deepfake_videos,
                valid_original_videos=valid_original_videos,
                invalid_deepfake_videos=invalid_deepfake_videos,
                invalid_original_videos=invalid_original_videos,
                total_valid_videos=total_valid_videos,
                total_invalid_videos=total_invalid_videos
            )

        except Exception as error:
            raise CustomException(error, sys)