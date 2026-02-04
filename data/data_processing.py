
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


try:
	from PIL import Image
except Exception as e:  # pragma: no cover
	raise RuntimeError(
		"PIL is required to load PH2 images. Install with `pip install pillow`."
	) from e


try:
	import torchvision.transforms as T
except Exception as e:  # pragma: no cover
	raise RuntimeError(
		"torchvision is required for the default image transforms. Install with `pip install torchvision`."
	) from e


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PH2DataConfig:
	"""Configuration for PH2 split_data pipeline."""

	root_dir: str
	image_size: int = 224
	batch_size: int = 16
	val_split: float = 0.2
	seed: int = 42

	# Windows-friendly default
	num_workers: int = 0
	pin_memory: bool = True

	# Attribute supervision: PH2 split_data does not ship attribute labels by default.
	# If you don’t have attribute labels, train melanoma only by setting lambda_attr=0.
	use_dummy_attribute_labels: bool = True
	num_attributes: int = 9

	# Data augmentation
	train_aug: bool = True


@dataclass(frozen=True)
class DermMelDataConfig:
	"""Configuration for DermMel pipeline.

	Expected structure:
		root_dir/
			train/Benign, train/Melanoma
			valid/Benign, valid/Melanoma
			test/Benign,  test/Melanoma
	"""

	root_dir: str
	image_size: int = 224
	batch_size: int = 16

	# Windows-friendly default
	num_workers: int = 0
	pin_memory: bool = True

	# Attribute supervision: typically not provided.
	use_dummy_attribute_labels: bool = True
	num_attributes: int = 9

	# Data augmentation
	train_aug: bool = True


def _is_image_file(p: Path) -> bool:
	return p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def scan_ph2_split_data(root_dir: str) -> List[Tuple[Path, int]]:
	"""Scan PH2 split_data folder structured as:

	root_dir/
		benign/*.bmp
		melanoma/*.bmp

	Returns a list of (image_path, melanoma_label) where melanoma_label is 0/1.
	"""
	root = Path(root_dir)
	if not root.exists():
		raise FileNotFoundError(f"PH2 root_dir not found: {root}")

	benign_dir = root / "benign"
	mel_dir = root / "melanoma"
	if not benign_dir.exists() or not mel_dir.exists():
		raise FileNotFoundError(
			"Expected folders 'benign' and 'melanoma' under root_dir. "
			f"Got: {benign_dir} exists={benign_dir.exists()}, {mel_dir} exists={mel_dir.exists()}"
		)

	samples: List[Tuple[Path, int]] = []
	for p in sorted(benign_dir.iterdir()):
		if p.is_file() and _is_image_file(p):
			samples.append((p, 0))
	for p in sorted(mel_dir.iterdir()):
		if p.is_file() and _is_image_file(p):
			samples.append((p, 1))

	if len(samples) == 0:
		raise RuntimeError(f"No images found under: {root}")
	return samples


def stratified_train_val_split(
	samples: Sequence[Tuple[Path, int]],
	*,
	val_split: float,
	seed: int,
) -> Tuple[List[int], List[int]]:
	"""Create a stratified train/val split over binary labels."""
	if not (0.0 < float(val_split) < 1.0):
		raise ValueError("val_split must be in (0, 1)")

	idx0 = [i for i, (_, y) in enumerate(samples) if int(y) == 0]
	idx1 = [i for i, (_, y) in enumerate(samples) if int(y) == 1]
	if len(idx0) == 0 or len(idx1) == 0:
		raise RuntimeError("Both classes must have at least 1 sample for stratified split")

	g = torch.Generator().manual_seed(int(seed))
	perm0 = torch.randperm(len(idx0), generator=g).tolist()
	perm1 = torch.randperm(len(idx1), generator=g).tolist()
	idx0 = [idx0[i] for i in perm0]
	idx1 = [idx1[i] for i in perm1]

	n_val0 = max(1, int(round(len(idx0) * float(val_split))))
	n_val1 = max(1, int(round(len(idx1) * float(val_split))))

	val_idx = idx0[:n_val0] + idx1[:n_val1]
	train_idx = idx0[n_val0:] + idx1[n_val1:]

	# Shuffle combined indices for mixing
	val_idx = torch.tensor(val_idx)[torch.randperm(len(val_idx), generator=g)].tolist()
	train_idx = torch.tensor(train_idx)[torch.randperm(len(train_idx), generator=g)].tolist()

	return train_idx, val_idx


def build_transforms(*, image_size: int, train: bool, aug: bool) -> T.Compose:
	"""Default transforms for DINO ViT input."""
	if train and aug:
		return T.Compose(
			[
				T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
				T.RandomHorizontalFlip(p=0.5),
				T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
				T.ToTensor(),
				T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
			]
		)

	# Validation / no-aug
	return T.Compose(
		[
			T.Resize(int(image_size * 1.15)),
			T.CenterCrop(image_size),
			T.ToTensor(),
			T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
		]
	)


def scan_dermmel_split(split_dir: str) -> List[Tuple[Path, int]]:
	"""Scan a DermMel split directory that contains 'Benign' and 'Melanoma' subfolders."""
	root = Path(split_dir)
	if not root.exists():
		raise FileNotFoundError(f"Split dir not found: {root}")

	benign_dir = root / "Benign"
	mel_dir = root / "Melanoma"
	if not benign_dir.exists() or not mel_dir.exists():
		raise FileNotFoundError(
			"Expected 'Benign' and 'Melanoma' folders under split. "
			f"Got: {benign_dir} exists={benign_dir.exists()}, {mel_dir} exists={mel_dir.exists()}"
		)

	samples: List[Tuple[Path, int]] = []
	for p in sorted(benign_dir.iterdir()):
		if p.is_file() and _is_image_file(p):
			samples.append((p, 0))
	for p in sorted(mel_dir.iterdir()):
		if p.is_file() and _is_image_file(p):
			samples.append((p, 1))

	if len(samples) == 0:
		raise RuntimeError(f"No images found under: {root}")
	return samples


class ImageBinaryDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
	"""Generic binary image dataset.

	Returns per item:
		(image, attribute_labels, melanoma_label)
	"""

	def __init__(
		self,
		samples: Sequence[Tuple[Path, int]],
		*,
		transform: T.Compose,
		num_attributes: int = 9,
		attribute_labels: Dict[str, torch.Tensor] | None = None,
		use_dummy_attribute_labels: bool = True,
	) -> None:
		super().__init__()
		self.samples = list(samples)
		self.transform = transform
		self.num_attributes = int(num_attributes)
		self.attribute_labels = attribute_labels
		self.use_dummy_attribute_labels = bool(use_dummy_attribute_labels)

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		path, mel = self.samples[int(i)]
		img = Image.open(path).convert("RGB")
		x = self.transform(img)

		stem = path.stem
		if self.attribute_labels is not None and stem in self.attribute_labels:
			attr = self.attribute_labels[stem].to(dtype=torch.float32)
			if attr.numel() != self.num_attributes:
				raise ValueError(
					f"Attribute label for {stem} must have {self.num_attributes} elements"
				)
			attr = attr.view(self.num_attributes)
		elif self.use_dummy_attribute_labels:
			attr = torch.zeros(self.num_attributes, dtype=torch.float32)
		else:
			raise KeyError(
				f"No attribute labels for {stem}. Provide attribute_labels or enable use_dummy_attribute_labels."
			)

		mel_y = torch.tensor([float(mel)], dtype=torch.float32)
		return x, attr, mel_y


def create_dermmel_dataloaders(
	*,
	cfg: DermMelDataConfig,
	include_test: bool = False,
) -> tuple[DataLoader, DataLoader] | tuple[DataLoader, DataLoader, DataLoader]:
	"""Create DataLoaders for DermMel (train + valid, optionally test)."""
	root = Path(cfg.root_dir)
	train_dir = root / "train"
	valid_dir = root / "valid"
	test_dir = root / "test"
	if not train_dir.exists() or not valid_dir.exists():
		raise FileNotFoundError(
			f"Expected {train_dir} and {valid_dir} to exist under DermMel root: {root}"
		)

	train_samples = scan_dermmel_split(str(train_dir))
	val_samples = scan_dermmel_split(str(valid_dir))
	if include_test:
		if not test_dir.exists():
			raise FileNotFoundError(f"Expected test dir at: {test_dir}")
		test_samples = scan_dermmel_split(str(test_dir))

	train_tf = build_transforms(image_size=cfg.image_size, train=True, aug=cfg.train_aug)
	val_tf = build_transforms(image_size=cfg.image_size, train=False, aug=False)

	train_ds = ImageBinaryDataset(
		train_samples,
		transform=train_tf,
		num_attributes=cfg.num_attributes,
		attribute_labels=None,
		use_dummy_attribute_labels=cfg.use_dummy_attribute_labels,
	)
	val_ds = ImageBinaryDataset(
		val_samples,
		transform=val_tf,
		num_attributes=cfg.num_attributes,
		attribute_labels=None,
		use_dummy_attribute_labels=cfg.use_dummy_attribute_labels,
	)

	train_loader = DataLoader(
		train_ds,
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=int(cfg.num_workers),
		pin_memory=bool(cfg.pin_memory),
		drop_last=False,
	)
	val_loader = DataLoader(
		val_ds,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=int(cfg.num_workers),
		pin_memory=bool(cfg.pin_memory),
		drop_last=False,
	)

	if not include_test:
		return train_loader, val_loader

	test_ds = ImageBinaryDataset(
		test_samples,
		transform=val_tf,
		num_attributes=cfg.num_attributes,
		attribute_labels=None,
		use_dummy_attribute_labels=cfg.use_dummy_attribute_labels,
	)
	test_loader = DataLoader(
		test_ds,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=int(cfg.num_workers),
		pin_memory=bool(cfg.pin_memory),
		drop_last=False,
	)
	return train_loader, val_loader, test_loader


class PH2SplitDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
	"""Dataset for PH2 split_data.

	Returns per item:
		(image, attribute_labels, melanoma_label)
		- image: (3, H, W) float
		- attribute_labels: (9,) float (dummy zeros if not provided)
		- melanoma_label: (1,) float
	"""

	def __init__(
		self,
		samples: Sequence[Tuple[Path, int]],
		indices: Sequence[int],
		*,
		transform: T.Compose,
		num_attributes: int = 9,
		attribute_labels: Dict[str, torch.Tensor] | None = None,
		use_dummy_attribute_labels: bool = True,
	) -> None:
		super().__init__()
		self.samples = list(samples)
		self.indices = list(indices)
		self.transform = transform
		self.num_attributes = int(num_attributes)
		self.attribute_labels = attribute_labels
		self.use_dummy_attribute_labels = bool(use_dummy_attribute_labels)

	def __len__(self) -> int:
		return len(self.indices)

	def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		idx = int(self.indices[i])
		path, mel = self.samples[idx]

		img = Image.open(path).convert("RGB")
		x = self.transform(img)

		# Attribute labels
		stem = path.stem
		if self.attribute_labels is not None and stem in self.attribute_labels:
			attr = self.attribute_labels[stem].to(dtype=torch.float32)
			if attr.numel() != self.num_attributes:
				raise ValueError(
					f"Attribute label for {stem} must have {self.num_attributes} elements"
				)
			attr = attr.view(self.num_attributes)
		elif self.use_dummy_attribute_labels:
			attr = torch.zeros(self.num_attributes, dtype=torch.float32)
		else:
			raise KeyError(
				f"No attribute labels for {stem}. Provide attribute_labels or enable use_dummy_attribute_labels."
			)

		mel_y = torch.tensor([float(mel)], dtype=torch.float32)
		return x, attr, mel_y


def create_ph2_dataloaders(
	*,
	cfg: PH2DataConfig,
) -> Tuple[DataLoader, DataLoader]:
	"""Create train/val loaders for PH2 split_data."""
	samples = scan_ph2_split_data(cfg.root_dir)
	train_idx, val_idx = stratified_train_val_split(samples, val_split=cfg.val_split, seed=cfg.seed)

	train_tf = build_transforms(image_size=cfg.image_size, train=True, aug=cfg.train_aug)
	val_tf = build_transforms(image_size=cfg.image_size, train=False, aug=False)

	train_ds = PH2SplitDataset(
		samples,
		train_idx,
		transform=train_tf,
		num_attributes=cfg.num_attributes,
		attribute_labels=None,
		use_dummy_attribute_labels=cfg.use_dummy_attribute_labels,
	)
	val_ds = PH2SplitDataset(
		samples,
		val_idx,
		transform=val_tf,
		num_attributes=cfg.num_attributes,
		attribute_labels=None,
		use_dummy_attribute_labels=cfg.use_dummy_attribute_labels,
	)

	train_loader = DataLoader(
		train_ds,
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=int(cfg.num_workers),
		pin_memory=bool(cfg.pin_memory),
		drop_last=False,
	)
	val_loader = DataLoader(
		val_ds,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=int(cfg.num_workers),
		pin_memory=bool(cfg.pin_memory),
		drop_last=False,
	)

	return train_loader, val_loader


@torch.no_grad()
def pick_fixed_monitor_image(val_loader: DataLoader) -> torch.Tensor:
	"""Pick a fixed image tensor (C,H,W) from the validation loader for monitoring."""
	batch = next(iter(val_loader))
	if not isinstance(batch, (tuple, list)) or len(batch) < 1:
		raise RuntimeError("Validation loader batch must be a tuple/list starting with image tensor")
	img = batch[0]
	if img.dim() != 4:
		raise RuntimeError(f"Expected image batch of shape (B,C,H,W), got {tuple(img.shape)}")
	return img[0].detach().cpu()


if __name__ == "__main__":
	# Quick sanity check (adjust root_dir as needed).
	root = r"E:\datasets\Melanoma\PH2_dataset\split_data"
	cfg = PH2DataConfig(root_dir=root, batch_size=8, num_workers=0)
	train_loader, val_loader = create_ph2_dataloaders(cfg=cfg)

	print("train batches:", len(train_loader), "val batches:", len(val_loader))
	x, a, y = next(iter(train_loader))
	print("batch image:", tuple(x.shape), "attr:", tuple(a.shape), "mel:", tuple(y.shape))
