"""Networks of the transfer study: the composite of Befund 94 with two switches.

Design: ``docs/NN_dyssol_sprgran_transfer.md``, section 6. The pipeline of Befund 94 has no loss
on sparse targets and no way to train a composite further. Both are added here, next to the
existing classes (nothing in ``models/`` is changed):

* :class:`SparseLossModel` -- a :class:`~twinlink_ml.models.transfer.TransferSequenceModel`
  whose loss counts only the steps of the horizon given as ``loss_steps`` (the steps that carry
  a size sample). With ``loss_steps=None`` the weights are those of the base class.
* :class:`TransferComposite` -- one :class:`SparseLossModel` per target, as
  :class:`~twinlink_ml.models.composite.CompositeSequenceModel` (same views, same seeds per
  target), plus ``fine_tune`` and ``copy``. A test pins it: with ``loss_steps=None`` its
  predictions after ``fit`` are bit-identical to those of ``CompositeSequenceModel``.

The long horizon of the sizes (288 steps) needs no switch: it is the horizon of the window.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from twinlink_ml.data.windows import SequenceDataset, Standardizer
from twinlink_ml.models.composite import (
    CompositeSequenceModel,
    _SingleTargetView,
    _submodel_seed,
)
from twinlink_ml.models.torch_sequence import TorchSequenceConfig, TorchSequenceModel
from twinlink_ml.models.transfer import FreezeSpec, TransferSequenceModel

__all__ = ["SparseLossModel", "TransferComposite"]


class SparseLossModel(TransferSequenceModel):
    """A sequence model whose loss is taken at chosen steps of the horizon only."""

    def __init__(
        self, config: TorchSequenceConfig | None = None, loss_steps: Sequence[int] | None = None
    ) -> None:
        super().__init__(config)
        if loss_steps is not None:
            steps = tuple(int(step) for step in loss_steps)
            if not steps or min(steps) < 1 or len(set(steps)) != len(steps):
                raise ValueError("loss_steps: distinct steps of the horizon, counted from 1")
            loss_steps = steps
        self.loss_steps: tuple[int, ...] | None = loss_steps

    def _horizon_weights(self, horizon: int, device: Any) -> Any:
        if self.loss_steps is None:
            return super()._horizon_weights(horizon, device)
        if max(self.loss_steps) > horizon:
            raise ValueError(f"loss step {max(self.loss_steps)} lies beyond the horizon {horizon}")
        weights = np.power(self._config.horizon_weight_decay, np.arange(horizon, dtype=np.float64))
        mask = np.zeros(horizon)
        mask[np.asarray(self.loss_steps) - 1] = 1.0
        weights = weights * mask
        # mean 1 over the whole horizon, as in the base class: the loss is then the weighted
        # mean of the squared errors over the chosen steps
        weights = weights / weights.mean()
        return self._torch.tensor(weights, dtype=self._torch.float32, device=device)


class _ScaledTargetView(_SingleTargetView):
    """The single-target view with the pair of scalers ``fine_tune`` checks."""

    @property
    def scalers(self) -> tuple[Any, Any]:
        return self.input_scaler, self.target_scaler


class TransferComposite(CompositeSequenceModel):
    """One network per target that can be trained further on other runs."""

    def __init__(
        self, config: TorchSequenceConfig | None = None, loss_steps: Sequence[int] | None = None
    ) -> None:
        super().__init__(config)
        self._loss_steps = None if loss_steps is None else tuple(int(s) for s in loss_steps)

    @property
    def loss_steps(self) -> tuple[int, ...] | None:
        return self._loss_steps

    def fit(
        self,
        train: SequenceDataset,
        *,
        seed: int,
        validation: SequenceDataset | None = None,
        verbose: bool = False,
    ) -> None:
        """As ``CompositeSequenceModel.fit``, with :class:`SparseLossModel` as the submodel.

        Every submodel remembers the scalers of its training data; :meth:`fine_tune` refuses a
        data set standardised with others.
        """
        self._target_names = train.target_names
        self._n_exogenous = len(train.exogenous_names)
        submodels: dict[str, TorchSequenceModel] = {}
        for index, target in enumerate(self._target_names):
            sub_train = _SingleTargetView(train, index)
            sub_validation = None if validation is None else _SingleTargetView(validation, index)
            submodel = SparseLossModel(self._config, self._loss_steps)
            submodel.fit(
                sub_train,
                seed=_submodel_seed(seed, target),
                validation=sub_validation,
                verbose=verbose,
            )
            submodel.pretrained_scalers = (sub_train.input_scaler, sub_train.target_scaler)
            submodels[target] = submodel
        self._submodels = submodels

    def fine_tune(
        self,
        train: SequenceDataset,
        *,
        seed: int,
        learning_rate: float,
        max_epochs: int,
        freeze: FreezeSpec = FreezeSpec(),  # noqa: B008 - frozen dataclass, immutable
        verbose: bool = False,
    ) -> None:
        """Train every submodel further on ``train``: fixed epochs, no validation set."""
        if not self._submodels:
            raise RuntimeError("no networks: fit() first")
        if tuple(train.target_names) != tuple(self._target_names):
            raise ValueError("the targets of the data set are not those of the networks")
        for index, target in enumerate(self._target_names):
            submodel = self._submodels[target]
            assert isinstance(submodel, SparseLossModel)
            submodel.fine_tune(
                _ScaledTargetView(train, index),
                seed=_submodel_seed(seed, target),
                learning_rate=learning_rate,
                max_epochs=max_epochs,
                freeze=freeze,
                verbose=verbose,
            )

    def copy(self) -> TransferComposite:
        """An independent copy (weights included), e.g. to fine-tune one pretraining many times."""
        if not self._submodels:
            raise RuntimeError("no networks: fit() first")
        twin = TransferComposite(self._config, self._loss_steps)
        twin._target_names = self._target_names
        twin._n_exogenous = self._n_exogenous
        for target, submodel in self._submodels.items():
            assert isinstance(submodel, SparseLossModel)
            new = SparseLossModel(self._config, self._loss_steps)
            new.load_checkpoint(
                state_dict=submodel.state_dict(),
                target_names=(target,),
                n_exogenous=self._n_exogenous,
            )
            new.pretrained_scalers = submodel.pretrained_scalers
            twin._submodels[target] = new
        return twin

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "loss_steps": self._loss_steps}

    def save(self, path: Path) -> None:
        """Weights, configuration and the scalers of the training data in one file."""
        import torch

        if not self._submodels:
            raise RuntimeError("no networks: fit() first")
        scalers = {}
        for target, submodel in self._submodels.items():
            assert isinstance(submodel, SparseLossModel) and submodel.pretrained_scalers
            scalers[target] = [
                (scaler.mean.copy(), scaler.scale.copy()) for scaler in submodel.pretrained_scalers
            ]
        torch.save(
            {
                "config": dataclasses.asdict(self._config),
                "loss_steps": self._loss_steps,
                "target_names": self._target_names,
                "n_exogenous": self._n_exogenous,
                "states": self.state_dict(),
                "scalers": scalers,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> TransferComposite:
        """The composite :meth:`save` wrote."""
        import torch

        payload = torch.load(path, weights_only=False)
        model = cls(TorchSequenceConfig(**payload["config"]), payload["loss_steps"])
        model._target_names = tuple(payload["target_names"])
        model._n_exogenous = int(payload["n_exogenous"])
        for target in model._target_names:
            submodel = SparseLossModel(model._config, model._loss_steps)
            submodel.load_checkpoint(
                state_dict=payload["states"][target],
                target_names=(target,),
                n_exogenous=model._n_exogenous,
            )
            (in_mean, in_scale), (out_mean, out_scale) = payload["scalers"][target]
            submodel.pretrained_scalers = (
                Standardizer(in_mean, in_scale),
                Standardizer(out_mean, out_scale),
            )
            model._submodels[target] = submodel
        return model
