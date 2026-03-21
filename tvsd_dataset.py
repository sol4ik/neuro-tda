"""
TVSD Dataset: THINGS Ventral Stream Dataset for PyTorch.

Provides a Dataset class that pairs images from the THINGS database
with normalized MUA (multi-unit activity) neural recordings.
"""
from pathlib import Path
from typing import Callable, Dict, Literal, Optional, Tuple

import h5py
import numpy as np
import scipy.io
import torch
from PIL import Image
from torch.utils.data import Dataset

# Region assignments in the pre-mapping channel order (1-indexed in MATLAB → 0-indexed here).
# Derived from norm_MUA.m:
#   monkeyN: ch 1–512 = V1, 513–768 = V4, 769–1024 = IT
#   monkeyF: ch 1–512 = V1, 513–832 = IT, 833–1024 = V4
_REGION_LABELS = {
    "monkeyN": {1: "V1", 2: "V4", 3: "IT"},
    "monkeyF": {1: "V1", 2: "IT", 3: "V4"},
}

def _build_rois_premapping(monkey: str) -> np.ndarray:
    """Return a 1024-element int array (1=V1, 2=V4, 3=IT) in pre-mapping channel order."""
    rois = np.ones(1024, dtype=int)  # all V1 by default
    if monkey == "monkeyN":
        rois[512:768] = 2  # V4
        rois[768:]    = 3  # IT
    elif monkey == "monkeyF":
        rois[512:832] = 3  # IT
        rois[832:]    = 2  # V4
    else:
        raise ValueError(f"Unknown monkey '{monkey}'. Expected 'monkeyF' or 'monkeyN'.")
    return rois


class TVSDDataset(Dataset):
    """
    Dataset of (image, neural_recording) tuples from TVSD.

    Loads normalized MUA recordings and corresponding THINGS images
    from .mat files (MATLAB v7.3 / HDF5 format).

    Channel ordering in the saved .mat files follows the electrode mapping applied
    in norm_MUA.m. Region labels (V1/V4/IT) are reconstructed from the known
    pre-mapping region boundaries combined with the 1024-channel mapping array.

    Args:
        mua_path: Path to normalized MUA .mat file (e.g., 'THINGS_normMUA.mat')
        metadata_path: Path to stimulus metadata .mat file (e.g., 'things_imgs.mat')
        images_root: Root directory containing THINGS images (e.g., 'data/object_images')
        monkey: Which monkey's data this is — 'monkeyF' or 'monkeyN'. Required when
            ``region`` is not 'ALL'.
        mapping_path: Path to the 1024-channel electrode mapping .mat file
            (e.g., '1024chns_mapping_20220105.mat'). Required when ``region`` is not 'ALL'.
        region: Brain region to include: 'V1', 'V4', 'IT', or 'ALL' (default).
        split: Which split to use ('train' or 'test')
        transform: Optional transform to apply to images
        target_transform: Optional transform to apply to neural recordings
    """

    def __init__(
        self,
        mua_path: str,
        metadata_path: str,
        images_root: str,
        monkey: Optional[Literal["monkeyF", "monkeyN"]] = None,
        mapping_path: Optional[str] = None,
        region: Literal["V1", "V4", "IT", "ALL"] = "ALL",
        split: Literal["train", "test"] = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        self.mua_path = Path(mua_path)
        self.metadata_path = Path(metadata_path)
        self.images_root = Path(images_root)

        self.monkey = monkey
        self.region = region

        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        # Build region mask over the 1024 saved channels
        if region != "ALL":
            if monkey is None or mapping_path is None:
                raise ValueError(
                    "Both 'monkey' and 'mapping_path' are required when region != 'ALL'."
                )
            self.region_mask = self._build_region_mask(monkey, mapping_path, region)
        else:
            self.region_mask = None  # all channels

        # Load MUA data and channel-level metadata, apply region mask
        with h5py.File(self.mua_path, "r") as f:
            mua_key = f"{split}_MUA"
            if mua_key not in f:
                raise KeyError(f"Key '{mua_key}' not found in {mua_path}. "
                               f"Available keys: {list(f.keys())}")
            mua_all = f[mua_key][:]  # (n_samples, n_channels)

            raw_meta: Dict[str, np.ndarray] = {
                "SNR":     f["SNR"][:].T,               # (n_channels, n_days)
                "lats":    f["lats"][:].T,              # (n_channels, n_days)
                "reliab":  f["reliab"][:].T,            # (n_channels, n_pairs)
                "oracle":  f["oracle"][:].squeeze(),    # (n_channels,)
                "SNR_max": f["SNR_max"][:].squeeze(),   # (n_channels,)
            }

        mask = self.region_mask  # boolean (n_channels,) or None
        self.mua_data = mua_all[:, mask] if mask is not None else mua_all

        # Apply mask along channel dim (always axis 0 after transposing above)
        self.channel_metadata: Dict[str, torch.Tensor] = {
            k: torch.from_numpy((v[mask] if mask is not None else v).astype(np.float32))
            for k, v in raw_meta.items()
        }

        # Load image paths from metadata
        self.image_paths = self._load_image_paths()

        if len(self.image_paths) != len(self.mua_data):
            raise ValueError(
                f"Mismatch between number of images ({len(self.image_paths)}) "
                f"and MUA samples ({len(self.mua_data)})"
            )

    @staticmethod
    def _build_region_mask(monkey: str, mapping_path: str, region: str) -> np.ndarray:
        """
        Return a boolean mask of length 1024 selecting channels that belong to ``region``.

        The mask is in the *post-mapping* channel order used in the saved .mat files,
        matching the logic in norm_MUA.m:
            rois = rois_pre_mapping(mapping)   % MATLAB 1-indexed
        """
        # Load mapping (1-indexed MATLAB array).
        # The mapping file is saved in MATLAB v5 format, so use scipy.io.loadmat.
        mat = scipy.io.loadmat(mapping_path)
        mapping_key = [k for k in mat.keys() if not k.startswith("_") and "mapping" in k.lower()]
        if not mapping_key:
            raise KeyError(f"No 'mapping' key found in {mapping_path}. "
                           f"Available keys: {[k for k in mat.keys() if not k.startswith('_')]}")
        mapping = mat[mapping_key[0]].flatten().astype(int)  # 1-indexed

        rois_pre = _build_rois_premapping(monkey)
        # Apply the same permutation norm_MUA.m uses: rois = rois(mapping)
        rois_post = rois_pre[mapping - 1]  # convert to 0-indexed

        label_to_code = {v: k for k, v in _REGION_LABELS[monkey].items()}
        if region not in label_to_code:
            valid = list(label_to_code.keys())
            raise ValueError(f"Unknown region '{region}' for {monkey}. Valid: {valid}")

        return rois_post == label_to_code[region]

    def _load_image_paths(self) -> list[str]:
        """Load and decode image paths from the metadata .mat file."""
        paths = []
        with h5py.File(self.metadata_path, "r") as f:
            grp_key = f"{self.split}_imgs"
            if grp_key not in f:
                raise KeyError(f"Key '{grp_key}' not found in {self.metadata_path}. "
                               f"Available keys: {list(f.keys())}")

            grp = f[grp_key]
            if "things_path" not in grp:
                raise KeyError(f"'things_path' not found in {grp_key}. "
                               f"Available keys: {list(grp.keys())}")

            things_paths = grp["things_path"]
            for i in range(things_paths.shape[0]):
                ref = things_paths[i, 0] # dereference HDF5 object reference and decode string
                obj = f[ref]
                path_str = "".join(chr(c[0]) for c in np.array(obj))
                
                path_str = path_str.replace("\\", "/") # convert backslashes to forward slashes
                paths.append(path_str)

        return paths

    def __len__(self) -> int:
        return len(self.mua_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Return (image, mua, channel_metadata).

        ``channel_metadata`` is a dict of per-channel tensors — same for every sample:

        =========  ======================  ================================================
        Key        Shape                   Description
        =========  ======================  ================================================
        SNR        (n_channels, n_days)    Signal-to-noise ratio per channel per session day
        lats       (n_channels, n_days)    Response latency (ms) per channel per session day
        reliab     (n_channels, n_pairs)   Pairwise test-repeat correlations per channel
        oracle     (n_channels,)           Leave-one-out oracle correlation per channel
        SNR_max    (n_channels,)           Peak SNR across all images per channel
        =========  ======================  ================================================
        """
        img_path = self.images_root / self.image_paths[idx]
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        mua = self.mua_data[idx]

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        if self.target_transform is not None:
            mua = self.target_transform(mua)
        else:
            mua = torch.from_numpy(mua).float()

        return image, mua, self.channel_metadata

    def get_class_labels(self) -> list[str]:
        """Return class labels for all samples."""
        labels = []
        with h5py.File(self.metadata_path, "r") as f:
            grp = f[f"{self.split}_imgs"]
            class_refs = grp["class"]
            for i in range(class_refs.shape[0]):
                ref = class_refs[i, 0]
                obj = f[ref]
                label = "".join(chr(c[0]) for c in np.array(obj))
                labels.append(label)
        return labels

    @property
    def n_channels(self) -> int:
        """Number of neural recording channels (after region filtering)."""
        return self.mua_data.shape[1]

    @property
    def n_samples(self) -> int:
        """Number of samples in the dataset."""
        return len(self.mua_data)

    @property
    def available_regions(self) -> list[str]:
        """Regions defined for this monkey. Empty list when monkey is not set."""
        if self.monkey is None:
            return []
        return list(_REGION_LABELS[self.monkey].values())

    @property
    def metadata_keys(self) -> list[str]:
        """Names of the per-channel metadata tensors returned by __getitem__."""
        return list(self.channel_metadata.keys())


class LabeledTVSD(Dataset):
    """Wraps TVSDDataset to add an integer class label to each sample."""

    def __init__(self, tvsd: TVSDDataset):
        self.tvsd = tvsd
        str_labels = tvsd.get_class_labels()
        self.classes = sorted(set(str_labels))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = torch.tensor(
            [self.class_to_idx[l] for l in str_labels], dtype=torch.long
        )

    def __len__(self):
        return len(self.tvsd)

    def __getitem__(self, idx):
        """
        Returns:
            (image, mua, channel_metadata, label_idx)
        """
        image, mua, meta = self.tvsd[idx]
        return image, mua, meta, self.labels[idx]

    @property
    def n_classes(self):
        return len(self.classes)
