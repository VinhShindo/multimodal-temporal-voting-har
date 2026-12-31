"""
MMAct RGB dataset — load video + sample T frames.
"""
import random
import subprocess
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
import pandas as pd
import yaml

from src.common.manifest_paths import resolve_train_val_manifests

try:
    import decord
    from decord import VideoReader, cpu
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

if not HAS_DECORD and not HAS_CV2:
    print("[RGB] decord/opencv không có — dùng ffmpeg fallback")

MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD  = np.array([0.225, 0.225, 0.225], dtype=np.float32)


def sample_frame_indices(total: int, num: int, train: bool,
                         random_values: np.ndarray | None = None) -> np.ndarray:
    if total <= 0:
        return np.zeros(num, dtype=np.int64)
    if total < num:
        idx = np.arange(total)
        pad = np.full(num - total, total - 1)
        return np.concatenate([idx, pad])
    if train:
        seg = total / num
        if random_values is None:
            random_values = np.random.random(num)
        idx = (np.arange(num) * seg + random_values * seg).astype(int)
        return np.clip(idx, 0, total - 1)
    return np.linspace(0, total - 1, num).astype(int)


def _read_nvdec_unique_batch(decoder, indices: np.ndarray) -> torch.Tensor:
    decoded = decoder.get_batch_frames_by_index(indices.astype(int).tolist())
    if len(decoded) != len(indices):
        raise RuntimeError(
            f"NVDEC returned {len(decoded)} frames for {len(indices)} indices"
        )
    return torch.stack(
        [torch.from_dlpack(frame) for frame in decoded]
    )


def _read_nvdec_batch(decoder, indices: np.ndarray) -> torch.Tensor:
    unique_indices, inverse = np.unique(indices, return_inverse=True)
    unique_frames = _read_nvdec_unique_batch(decoder, unique_indices)
    inverse_tensor = torch.as_tensor(inverse, device=unique_frames.device)
    return unique_frames.index_select(0, inverse_tensor)


def _transform_nvdec_frames(frames: torch.Tensor, size: int,
                            crop_pct: float) -> torch.Tensor:
    frames = frames.permute(0, 3, 1, 2).float()
    scale = size / crop_pct
    _, _, height, width = frames.shape
    if height < width:
        new_h = int(scale)
        new_w = int(width * scale / height)
    else:
        new_w = int(scale)
        new_h = int(height * scale / width)
    frames = torch.nn.functional.interpolate(
        frames, size=(new_h, new_w), mode="bilinear",
        align_corners=False,
    )
    y0 = (new_h - size) // 2
    x0 = (new_w - size) // 2
    frames = frames[:, :, y0:y0 + size, x0:x0 + size].div_(255.0)
    mean = torch.as_tensor(MEAN, device=frames.device).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=frames.device).view(1, 3, 1, 1)
    return (frames - mean).div_(std)


def resize_center_crop(frame: np.ndarray, size: int = 224,
                       crop_pct: float = 0.875) -> np.ndarray:
    H, W = frame.shape[:2]
    scale = size / crop_pct
    if H < W:
        new_h = int(scale); new_w = int(W * scale / H)
    else:
        new_w = int(scale); new_h = int(H * scale / W)
    if HAS_CV2:
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        from PIL import Image
        frame = np.asarray(Image.fromarray(frame).resize(
            (new_w, new_h), Image.Resampling.BILINEAR))
    y0 = (new_h - size) // 2
    x0 = (new_w - size) // 2
    return frame[y0:y0 + size, x0:x0 + size]


def _frame_range(total: int, fps: float, start_sec: float | None,
                 end_sec: float | None) -> tuple[int, int]:
    if start_sec is None or end_sec is None:
        return 0, total
    if fps <= 0 or end_sec <= start_sec:
        raise ValueError(f"Invalid video window [{start_sec}, {end_sec}] at {fps} fps")
    start = max(0, min(int(np.floor(start_sec * fps)), total - 1))
    end = max(start + 1, min(int(np.ceil(end_sec * fps)), total))
    return start, end


def read_video_decord(path: str, num_frames: int, train: bool,
                      start_sec: float | None = None,
                      end_sec: float | None = None) -> np.ndarray:
    vr = VideoReader(path, ctx=cpu(0), num_threads=1)
    total = len(vr)
    start, end = _frame_range(
        total, float(vr.get_avg_fps()), start_sec, end_sec
    )
    idx = sample_frame_indices(end - start, num_frames, train) + start
    return vr.get_batch(idx).asnumpy()


def read_video_cv2(path: str, num_frames: int, train: bool,
                   start_sec: float | None = None,
                   end_sec: float | None = None) -> np.ndarray:
    if not HAS_CV2:
        raise RuntimeError("opencv is not installed")
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    start, end = _frame_range(total, fps, start_sec, end_sec)
    idx = sample_frame_indices(end - start, num_frames, train) + start
    try:
        return _read_cv2_sampled_frames(cap, idx, path)
    finally:
        cap.release()


def _read_cv2_sampled_frames(cap, indices: np.ndarray, path: str) -> np.ndarray:
    unique_indices, inverse = np.unique(indices, return_inverse=True)
    if unique_indices.size == 0:
        raise ValueError("At least one frame index is required")

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(unique_indices[0]))
    frames = []
    target_position = 0
    frame_index = int(unique_indices[0])
    while target_position < len(unique_indices):
        ok, frame = cap.read()
        if not ok:
            target_index = int(unique_indices[target_position])
            raise RuntimeError(
                f"Video decode failed at frame {target_index} in {path}"
            )
        if frame_index == unique_indices[target_position]:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            target_position += 1
        frame_index += 1

    return np.stack([frames[index] for index in inverse], axis=0)


def read_video_ffmpeg(path: str, num_frames: int, train: bool,
                      start_sec: float | None = None,
                      end_sec: float | None = None) -> np.ndarray:
    """Read sampled RGB frames without Python video bindings."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames",
         "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
         "-of", "default=noprint_wrappers=1", path],
        check=True, capture_output=True, text=True,
    )
    values = {}
    for line in probe.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    total = int(values.get("nb_read_frames", 0))
    width = int(values.get("width", 0))
    height = int(values.get("height", 0))
    rate = values.get("r_frame_rate", "0/1").split("/")
    fps = float(rate[0]) / float(rate[1]) if len(rate) == 2 else 0.0
    if total <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid ffprobe metadata for {path}")
    start, end = _frame_range(total, fps, start_sec, end_sec)
    indices = sample_frame_indices(end - start, num_frames, train) + start
    expression = "+".join(f"eq(n\\,{int(index)})" for index in indices)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-vf", f"select={expression}", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True,
    ).stdout
    frame_bytes = width * height * 3
    frames = np.frombuffer(decoded, dtype=np.uint8)
    if frames.size % frame_bytes:
        raise RuntimeError(f"Invalid ffmpeg frame output for {path}")
    frames = frames.reshape(-1, height, width, 3)
    if len(frames) == 0:
        raise RuntimeError(f"ffmpeg returned no frames for {path}")
    if len(frames) < num_frames:
        pad = np.repeat(frames[-1:], num_frames - len(frames), axis=0)
        frames = np.concatenate([frames, pad], axis=0)
    return frames[:num_frames]


class RGBDataset(Dataset):
    def __init__(self, manifest_path: str,
                 cfg_path: str = "configs/data/rgb_mmact.yaml",
                 augment: bool = False,
                 max_samples: int = None,
                 cache_in_memory: bool = False,
                 cache_max_clips: int = 4,
                 use_nvdec: bool = False):
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        df = pd.read_csv(manifest_path)
        df = df[df["rgb_path"].notna() & (df["rgb_path"] != "")].copy()
        df["class_id"] = df["class_id"].astype(int)

        # ★ Giới hạn samples để verify nhanh
        if max_samples is not None and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
            print(f"[RGB] Giới hạn {max_samples} samples (verify mode)")

        self.df = df.reset_index(drop=True)
        self.paths = []
        self.session_cache_paths = []
        for _, row in self.df.iterrows():
            cache_path = row.get("rgb_cache_path", "")
            cache_path = "" if pd.isna(cache_path) else str(cache_path)
            video_path = str(row["rgb_path"])
            self.paths.append(cache_path if cache_path and Path(cache_path).is_file()
                              else video_path)
            session_cache_path = row.get("rgb_session_cache_path", "")
            session_cache_path = (
                "" if pd.isna(session_cache_path) else str(session_cache_path)
            )
            if session_cache_path and not Path(session_cache_path).is_file():
                raise FileNotFoundError(
                    f"RGB session cache does not exist: {session_cache_path}"
                )
            self.session_cache_paths.append(session_cache_path)
        self.num_frames = self.cfg["sampling"]["num_frames"]
        self.size = self.cfg["transform"]["resize"]
        self.augment = augment
        self.use_nvdec = use_nvdec
        self.windowed = "window_sec" in self.df.columns
        if any(self.session_cache_paths) and not self.windowed:
            raise ValueError("RGB session caches require a windowed manifest")
        self._window_reader_path = None
        self._window_reader = None
        self._window_reader_fps = 0.0
        self._window_reader_total = 0
        self._window_reader_backend = None
        self._cache = None
        self._frame_index_plan = None
        if (self.windowed and self.augment
                and (self.use_nvdec or any(self.session_cache_paths))):
            self._frame_index_plan = torch.zeros(
                (len(self.df), self.num_frames), dtype=torch.int32
            ).share_memory_()
        # Disk-backed NPY caches are opened with mmap and kept in a small
        # per-worker LRU. This avoids preloading all clips into RAM while
        # avoiding repeated open/close overhead for frequently sampled clips.
        self.cache_max_clips = max(0, int(cache_max_clips))
        if any(self.session_cache_paths):
            self.cache_max_clips = max(
                self.cache_max_clips, len(set(self.session_cache_paths) - {""})
            )
        self._mmap_cache = OrderedDict()
        self._shared_seed = torch.full(
            (), -1, dtype=torch.int64
        ).share_memory_()
        self._worker_seed = None
        if cache_in_memory:
            non_cache = [path for path in self.paths
                         if Path(path).suffix.lower() != ".npy"]
            if non_cache:
                raise RuntimeError(
                    f"RGB frame cache missing for {len(non_cache)} clips. "
                    "Run scripts/02_process_data.py --modality rgb "
                    "--rgb-mode extract --rgb-frames 16 --rgb-size 224 first."
                )
            self._cache = [np.load(path) for path in self.paths]
            cache_gib = sum(frames.nbytes for frames in self._cache) / 1024**3
            print(f"[RGB] Preloaded {len(self._cache)} clips into RAM "
                  f"({cache_gib:.1f} GiB)")
        elif self.cache_max_clips > 0:
            mmap_count = sum(Path(path).suffix.lower() == ".npy"
                             for path in self.paths)
            print(f"[RGB] Disk-backed cache: {mmap_count} clips, "
                  f"max {self.cache_max_clips} mmap handles per worker")

    def __len__(self):
        return len(self.df)

    def set_worker_seed(self, seed: int) -> None:
        self._shared_seed.fill_(int(seed))

    def prepare_frame_plan(self, seed: int, epoch: int) -> None:
        if self._frame_index_plan is None:
            return

        self.set_worker_seed(seed + epoch)
        fps = self.df["fps"].to_numpy(dtype=np.float64)
        duration = self.df["duration_sec"].to_numpy(dtype=np.float64)
        starts = self.df["start_sec"].to_numpy(dtype=np.float64)
        ends = self.df["end_sec"].to_numpy(dtype=np.float64)
        if np.any(fps <= 0) or np.any(ends <= starts):
            raise ValueError("Invalid fps or window bounds in RGB manifest")

        total = np.rint(duration * fps).astype(np.int64)
        if np.any(total <= 0):
            raise ValueError("Invalid video duration in RGB manifest")
        frame_starts = np.floor(starts * fps).astype(np.int64)
        frame_starts = np.maximum(0, np.minimum(frame_starts, total - 1))
        frame_ends = np.ceil(ends * fps).astype(np.int64)
        frame_ends = np.maximum(
            frame_starts + 1, np.minimum(frame_ends, total)
        )
        lengths = frame_ends - frame_starts

        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        random_values = rng.random(
            (len(self.df), self.num_frames), dtype=np.float32
        )
        segment = lengths[:, None] / self.num_frames
        offsets = (
            np.arange(self.num_frames)[None, :] * segment
            + random_values * segment
        ).astype(np.int64)
        short_windows = lengths < self.num_frames
        if np.any(short_windows):
            offsets[short_windows] = np.minimum(
                np.arange(self.num_frames)[None, :],
                lengths[short_windows, None] - 1,
            )
        frame_plan = frame_starts[:, None] + offsets
        self._frame_index_plan.copy_(
            torch.from_numpy(frame_plan.astype(np.int32, copy=False))
        )

    def _reseed_worker_if_needed(self) -> None:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return
        seed = int(self._shared_seed.item())
        if seed < 0 or self._worker_seed == seed:
            return
        worker_seed = (seed + worker_info.id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        self._worker_seed = seed

    def _get_cached_frames(self, idx: int, path: str):
        if self._cache is not None:
            return self._cache[idx]

        if Path(path).suffix.lower() != ".npy":
            return None

        if self.cache_max_clips <= 0:
            return np.load(path, mmap_mode="r")

        cached = self._mmap_cache.get(path)
        if cached is None:
            cached = np.load(path, mmap_mode="r")
            self._mmap_cache[path] = cached
            if len(self._mmap_cache) > self.cache_max_clips:
                self._mmap_cache.popitem(last=False)
        else:
            self._mmap_cache.move_to_end(path)
        return cached

    def _get_session_cached_frames(self, path: str):
        cached = self._mmap_cache.get(path)
        if cached is None:
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
            if (cached.ndim != 4 or cached.shape[1:] !=
                    (self.size, self.size, 3) or cached.dtype != np.uint8):
                raise ValueError(
                    f"Invalid RGB session cache {path}: expected uint8 "
                    f"(T, {self.size}, {self.size}, 3), got "
                    f"{cached.dtype} {cached.shape}"
                )
            self._mmap_cache[path] = cached
        else:
            self._mmap_cache.move_to_end(path)
        return cached

    def _close_window_reader(self):
        if self._window_reader is not None and self._window_reader_backend == "cv2":
            self._window_reader.release()
        self._window_reader = None
        self._window_reader_path = None
        self._window_reader_backend = None

    def _read_window_video(self, path: str, start_sec: float,
                           end_sec: float) -> np.ndarray:
        if self.use_nvdec:
            return self._read_window_nvdec(path, start_sec, end_sec)

        if self._window_reader_path != path:
            self._close_window_reader()
            if HAS_DECORD:
                self._window_reader = VideoReader(path, ctx=cpu(0), num_threads=1)
                self._window_reader_total = len(self._window_reader)
                self._window_reader_fps = float(self._window_reader.get_avg_fps())
                self._window_reader_backend = "decord"
            elif HAS_CV2:
                self._window_reader = cv2.VideoCapture(path)
                self._window_reader_backend = "cv2"
                if not self._window_reader.isOpened():
                    self._close_window_reader()
                    raise RuntimeError(f"Could not open video: {path}")
                self._window_reader_total = int(
                    self._window_reader.get(cv2.CAP_PROP_FRAME_COUNT)
                )
                self._window_reader_fps = float(
                    self._window_reader.get(cv2.CAP_PROP_FPS)
                )
            else:
                return read_video_ffmpeg(
                    path, self.num_frames, self.augment, start_sec, end_sec
                )
            self._window_reader_path = path

        start, end = _frame_range(
            self._window_reader_total, self._window_reader_fps,
            start_sec, end_sec,
        )
        indices = sample_frame_indices(end - start, self.num_frames, self.augment) + start
        if self._window_reader_backend == "decord":
            return self._window_reader.get_batch(indices).asnumpy()
        return _read_cv2_sampled_frames(
            self._window_reader, indices, path)

    def _ensure_nvdec_reader(self, path: str) -> None:
        try:
            import PyNvVideoCodec as nvc
        except ImportError as error:
            raise RuntimeError(
                "NVDEC requested but PyNvVideoCodec is not installed"
            ) from error

        if self._window_reader_path != path:
            if self._window_reader is None:
                self._window_reader = nvc.SimpleDecoder(
                    path,
                    gpu_id=torch.cuda.current_device(),
                    use_device_memory=True,
                    output_color_type=nvc.OutputColorType.RGB,
                )
            else:
                self._window_reader.reconfigure_decoder(path)

            if not HAS_CV2:
                raise RuntimeError(
                    "OpenCV is required to read RGB video metadata for NVDEC"
                )
            metadata_reader = cv2.VideoCapture(path)
            if not metadata_reader.isOpened():
                metadata_reader.release()
                raise RuntimeError(f"Could not open video metadata: {path}")
            self._window_reader_total = int(
                metadata_reader.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            self._window_reader_fps = float(
                metadata_reader.get(cv2.CAP_PROP_FPS)
            )
            metadata_reader.release()
            self._window_reader_backend = "nvdec"
            self._window_reader_path = path

    def _read_window_nvdec(self, path: str, start_sec: float,
                           end_sec: float,
                           frame_indices: np.ndarray | None = None) -> torch.Tensor:
        self._ensure_nvdec_reader(path)
        start, end = _frame_range(
            self._window_reader_total, self._window_reader_fps,
            start_sec, end_sec,
        )
        if frame_indices is None:
            indices = sample_frame_indices(
                end - start, self.num_frames, self.augment
            ) + start
        else:
            indices = np.clip(frame_indices, start, end - 1)
        frames = _read_nvdec_batch(
            self._window_reader, indices
        )
        frames = _transform_nvdec_frames(
            frames, self.size,
            float(self.cfg["transform"].get("crop_pct", 0.875)),
        )
        if self.augment and random.random() < 0.5:
            frames = frames.flip(-1)
        return frames.cpu().clone()

    def _read_nvdec_windows(self, path: str,
                            entries: list[tuple[int, int]]) -> list:
        self._ensure_nvdec_reader(path)
        frame_indices = []
        for _, idx in entries:
            row = self.df.iloc[idx]
            start_sec = float(row["start_sec"])
            end_sec = float(row["end_sec"])
            start, end = _frame_range(
                self._window_reader_total, self._window_reader_fps,
                start_sec, end_sec,
            )
            if self._frame_index_plan is None:
                indices = sample_frame_indices(
                    end - start, self.num_frames, self.augment
                ) + start
            else:
                indices = self._frame_index_plan[idx].numpy().astype(
                    np.int64, copy=False
                )
                indices = np.clip(indices, start, end - 1)
            frame_indices.append(indices)

        all_indices = np.concatenate(frame_indices)
        unique_indices, inverse = np.unique(
            all_indices, return_inverse=True
        )
        transformed_chunks = []
        chunk_size = 32
        for chunk_start in range(0, len(unique_indices), chunk_size):
            decoded = _read_nvdec_unique_batch(
                self._window_reader,
                unique_indices[chunk_start:chunk_start + chunk_size],
            )
            transformed_chunks.append(_transform_nvdec_frames(
                decoded, self.size,
                float(self.cfg["transform"].get("crop_pct", 0.875)),
            ))
        transformed = torch.cat(transformed_chunks)

        windows = []
        labels = []
        offset = 0
        for _, idx in entries:
            positions = torch.as_tensor(
                inverse[offset:offset + self.num_frames],
                device=transformed.device,
            )
            window = transformed.index_select(0, positions)
            if self.augment and random.random() < 0.5:
                window = window.flip(-1)
            row = self.df.iloc[idx]
            windows.append(window)
            labels.append(int(row["class_id"]))
            offset += self.num_frames

        # Transfer one contiguous group instead of synchronizing once per window.
        cpu_windows = torch.stack(windows).cpu()
        return list(zip(cpu_windows, labels))

    def __getitems__(self, indices: list[int]) -> list:
        self._reseed_worker_if_needed()
        if not (self.use_nvdec and self.windowed):
            return [self[idx] for idx in indices]

        outputs = [None] * len(indices)
        grouped = defaultdict(list)
        for position, idx in enumerate(indices):
            path = self.paths[idx]
            if self.session_cache_paths[idx] or Path(path).suffix.lower() == ".npy":
                outputs[position] = self[idx]
            else:
                grouped[path].append((position, idx))

        for path, entries in grouped.items():
            try:
                windows = self._read_nvdec_windows(
                    path, [(position, idx) for position, idx in entries]
                )
            except Exception as error:
                clips = [str(self.df.iloc[idx]["clip_id"])
                         for _, idx in entries]
                raise RuntimeError(
                    f"Could not batch-decode RGB windows {clips} from {path}"
                ) from error
            for (position, _), window in zip(entries, windows):
                outputs[position] = window
        return outputs

    def __getitem__(self, idx):
        self._reseed_worker_if_needed()
        row = self.df.iloc[idx]
        path = self.paths[idx]
        start_sec = float(row["start_sec"]) if self.windowed else None
        end_sec = float(row["end_sec"]) if self.windowed else None

        try:
            session_cache_path = self.session_cache_paths[idx]
            if session_cache_path:
                cached = self._get_session_cached_frames(session_cache_path)
                start, end = _frame_range(
                    len(cached),
                    float(row["fps"]),
                    start_sec,
                    end_sec,
                )
                if self._frame_index_plan is not None and self.augment:
                    indices = self._frame_index_plan[idx].numpy().astype(
                        np.int64, copy=False
                    )
                    indices = np.clip(indices, start, end - 1)
                else:
                    indices = sample_frame_indices(
                        end - start, self.num_frames, self.augment
                    ) + start
                frames = np.asarray(cached[indices])
            elif Path(path).suffix.lower() == ".npy":
                cached = self._get_cached_frames(idx, path)
                indices = sample_frame_indices(
                    len(cached), self.num_frames, self.augment)
                frames = np.asarray(cached[indices])
            elif self.windowed and self.use_nvdec:
                frame_indices = (
                    self._frame_index_plan[idx].numpy().astype(
                        np.int64, copy=False
                    )
                    if self._frame_index_plan is not None else None
                )
                frames = self._read_window_nvdec(
                    path, start_sec, end_sec, frame_indices
                )
                return frames, int(row["class_id"])
            elif self.windowed:
                frames = self._read_window_video(path, start_sec, end_sec)
            elif HAS_DECORD:
                frames = read_video_decord(
                    path, self.num_frames, self.augment, start_sec, end_sec
                )
            elif HAS_CV2:
                frames = read_video_cv2(
                    path, self.num_frames, self.augment, start_sec, end_sec
                )
            else:
                frames = read_video_ffmpeg(
                    path, self.num_frames, self.augment, start_sec, end_sec
                )
        except Exception as error:
            if self.windowed:
                raise RuntimeError(
                    f"Could not decode continuous window {row['clip_id']} "
                    f"from {path} [{start_sec}, {end_sec}]"
                ) from error
            frames = np.zeros((self.num_frames, self.size, self.size, 3),
                              dtype=np.uint8)

        if self.augment and random.random() < 0.5:
            frames = frames[:, :, ::-1, :]

        processed = [f if f.shape[:2] == (self.size, self.size)
                 else resize_center_crop(f, size=self.size) for f in frames]
        arr = np.stack(processed, axis=0).astype(np.float32) / 255.0
        arr = (arr - MEAN) / STD

        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        return tensor, int(row["class_id"])


class RecordingLocalBatchSampler(Sampler):
    def __init__(self, sampler, dataset: RGBDataset, batch_size: int):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.sampler = sampler
        self.dataset = dataset
        self.batch_size = batch_size

    def __iter__(self):
        grouped_indices = defaultdict(list)
        for index in self.sampler:
            grouped_indices[self.dataset.paths[index]].append(index)

        recording_paths = list(grouped_indices)
        random.shuffle(recording_paths)
        starts = (
            self.dataset.df["start_sec"].to_numpy()
            if "start_sec" in self.dataset.df.columns else None
        )

        batch = []
        for path in recording_paths:
            indices = grouped_indices[path]
            if starts is not None:
                indices.sort(key=lambda index: (starts[index], index))
            for index in indices:
                batch.append(index)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []

        if batch:
            yield batch

    def __len__(self):
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size


def build_loaders(manifest_dir: str | None, cfg_path: str,
                  batch_size: int, num_workers: int = 4,
                  max_samples: int = None,
                  cache_in_memory: bool = False,
                  cache_max_clips: int = 4,
                  prefetch_factor: int = 1,
                  persistent_workers: bool = True,
                  protocol: str | None = None,
                  locality_sampler: bool = False,
                  use_nvdec: bool = False,
                  val_batch_size: int | None = None,
                  val_num_workers: int | None = None):
    from torch.utils.data import DataLoader, WeightedRandomSampler

    train_manifest, val_manifest = resolve_train_val_manifests(
        cfg_path, manifest_dir, protocol)
    train_ds = RGBDataset(str(train_manifest),
                          cfg_path, augment=True, max_samples=max_samples,
                          cache_in_memory=cache_in_memory,
                          cache_max_clips=cache_max_clips,
                          use_nvdec=use_nvdec)
    val_ds   = RGBDataset(str(val_manifest),
                          cfg_path, augment=False, max_samples=max_samples,
                          cache_in_memory=cache_in_memory,
                          cache_max_clips=cache_max_clips,
                          use_nvdec=use_nvdec)

    # Sampler — nếu dataset quá nhỏ, skip WeightedSampler
    labels = train_ds.df["class_id"].values
    num_classes = int(labels.max()) + 1
    if len(labels) >= 20:  # đủ data để sample theo class
        counts = np.bincount(labels, minlength=num_classes)
        weight_per_class = 1.0 / np.clip(counts, 1, None)
        weights = weight_per_class[labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds),
                                        replacement=True)
    else:
        sampler = None  # shuffle thường

    loader_options = {
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_options["persistent_workers"] = bool(persistent_workers)
        loader_options["prefetch_factor"] = max(1, int(prefetch_factor))
        if use_nvdec:
            loader_options["multiprocessing_context"] = "spawn"
            loader_options["persistent_workers"] = False

    if locality_sampler:
        if sampler is None:
            from torch.utils.data import RandomSampler

            sampler = RandomSampler(train_ds)
        batch_sampler = RecordingLocalBatchSampler(
            sampler, train_ds, batch_size)
        train_loader = DataLoader(
            train_ds, batch_sampler=batch_sampler, **loader_options)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size,
            sampler=sampler, shuffle=(sampler is None),
            **loader_options)
    val_loader_options = dict(loader_options)
    val_loader_options["num_workers"] = (
        int(val_num_workers) if val_num_workers is not None
        else min(num_workers, 2)
    )
    if use_nvdec:
        if num_workers > 0:
            val_loader_options["persistent_workers"] = False
    if val_loader_options["num_workers"] > 0:
        val_loader_options["persistent_workers"] = False
    else:
        val_loader_options.pop("persistent_workers", None)
        val_loader_options.pop("prefetch_factor", None)
        val_loader_options.pop("multiprocessing_context", None)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(val_batch_size or batch_size),
        shuffle=False,
        **val_loader_options)

    print(f"[RGB] train={len(train_ds)} val={len(val_ds)} "
          f"| frames={train_ds.num_frames} | size={train_ds.size}")
    return train_loader, val_loader
