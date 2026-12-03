"""Small deterministic PyTorch DNN and CNN competitors."""

from __future__ import annotations

import copy

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.validation import check_is_fitted

from ._classifier_utils import encode_binary_target
from .representation import _as_image_batch


def _torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised without optional extra
        raise ImportError(
            "PyTorch is required for neural competitors; install ibsdcode[neural]"
        ) from error
    return torch


class TorchImageClassifier(ClassifierMixin, BaseEstimator):
    """Training-only early-stopped DNN or LeNet-style CNN binary classifier."""

    def __init__(
        self,
        *,
        architecture: str = "dnn",
        hidden_units: tuple[int, int] = (64, 32),
        cnn_channels: tuple[int, int] = (8, 16),
        cnn_dense_units: int = 32,
        dropout: float = 0.10,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-3,
        max_epochs: int = 60,
        patience: int = 8,
        validation_fraction: float = 0.2,
        random_state: int = 0,
        n_threads: int = 1,
    ) -> None:
        self.architecture = architecture
        self.hidden_units = hidden_units
        self.cnn_channels = cnn_channels
        self.cnn_dense_units = cnn_dense_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.n_threads = n_threads

    def _validate_parameters(self) -> None:
        if self.architecture not in {"dnn", "cnn"}:
            raise ValueError("architecture must be 'dnn' or 'cnn'")
        if len(self.hidden_units) != 2 or min(self.hidden_units) < 1:
            raise ValueError("hidden_units must contain two positive widths")
        if len(self.cnn_channels) != 2 or min(self.cnn_channels) < 1:
            raise ValueError("cnn_channels must contain two positive widths")
        if self.cnn_dense_units < 1:
            raise ValueError("cnn_dense_units must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        for name in ("learning_rate", "validation_fraction"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.validation_fraction >= 0.5:
            raise ValueError("validation_fraction must be below 0.5")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        for name in ("max_epochs", "patience", "n_threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def _make_model(self, torch, image_shape):
        nn = torch.nn
        if self.architecture == "dnn":
            n_pixels = int(np.prod(image_shape))
            return nn.Sequential(
                nn.Flatten(),
                nn.Linear(n_pixels, self.hidden_units[0]),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_units[0], self.hidden_units[1]),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_units[1], 1),
            )
        return nn.Sequential(
            nn.Conv2d(1, self.cnn_channels[0], kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(self.cnn_channels[0], self.cnn_channels[1], kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(self.cnn_channels[1] * 4 * 4, self.cnn_dense_units),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.cnn_dense_units, 1),
        )

    @staticmethod
    def _tensor_images(torch, images: np.ndarray):
        return torch.as_tensor(images[:, None, :, :], dtype=torch.float32)

    def _train_epochs(self, torch, images, target, epochs, seed):
        torch.manual_seed(seed)
        model = self._make_model(torch, self.image_shape_)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        criterion = torch.nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images).reshape(-1), target)
            loss.backward()
            optimizer.step()
        return model

    def fit(self, X: ArrayLike, y: ArrayLike) -> "TorchImageClassifier":
        self._validate_parameters()
        torch = _torch()
        torch.set_num_threads(int(self.n_threads))
        torch.use_deterministic_algorithms(True)
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, encoded = encode_binary_target(y, images.shape[0])
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=self.validation_fraction,
            random_state=self.random_state,
        )
        train_index, validation_index = next(splitter.split(images, encoded))
        early_mean = float(np.mean(images[train_index]))
        early_scale = float(np.std(images[train_index]))
        if early_scale <= np.finfo(float).eps:
            early_scale = 1.0
        normalized = (images - early_mean) / early_scale
        train_images = self._tensor_images(torch, normalized[train_index])
        validation_images = self._tensor_images(torch, normalized[validation_index])
        train_target = torch.as_tensor(encoded[train_index], dtype=torch.float32)
        validation_target = torch.as_tensor(encoded[validation_index], dtype=torch.float32)

        torch.manual_seed(self.random_state)
        early_model = self._make_model(torch, self.image_shape_)
        optimizer = torch.optim.Adam(
            early_model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        criterion = torch.nn.BCEWithLogitsLoss()
        best_loss = np.inf
        best_epoch = 1
        best_state = None
        stale = 0
        for epoch in range(1, self.max_epochs + 1):
            early_model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(early_model(train_images).reshape(-1), train_target)
            loss.backward()
            optimizer.step()
            early_model.eval()
            with torch.no_grad():
                validation_loss = float(
                    criterion(early_model(validation_images).reshape(-1), validation_target)
                )
            if validation_loss < best_loss - 1e-7:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(early_model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        del best_state  # epoch count, rather than validation weights, defines the full-data refit

        self.input_mean_ = float(np.mean(images))
        self.input_scale_ = float(np.std(images))
        if self.input_scale_ <= np.finfo(float).eps:
            self.input_scale_ = 1.0
        full_images = self._tensor_images(torch, (images - self.input_mean_) / self.input_scale_)
        full_target = torch.as_tensor(encoded, dtype=torch.float32)
        self.model_ = self._train_epochs(
            torch, full_images, full_target, best_epoch, self.random_state + 1
        )
        self.model_.eval()
        self.best_epoch_ = int(best_epoch)
        self.validation_loss_ = float(best_loss)
        self.n_features_in_ = int(np.prod(self.image_shape_))
        self.converged_ = bool(best_epoch < self.max_epochs)
        return self

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["model_", "classes_", "input_mean_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        torch = _torch()
        tensor = self._tensor_images(
            torch, (images - self.input_mean_) / self.input_scale_
        )
        self.model_.eval()
        with torch.no_grad():
            return self.model_(tensor).reshape(-1).cpu().numpy().astype(np.float64)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        score = self.decision_function(X)
        positive = 1.0 / (1.0 + np.exp(-np.clip(score, -700.0, 700.0)))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[(self.decision_function(X) > 0.0).astype(np.int64)]
