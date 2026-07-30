from __future__ import annotations

import torch
from torch import nn

import lewm.jepa as reference_jepa
import lewm.module as reference_modules

from lewm.jepa import JEPA as PackagedJEPA
from lewm.module import (
    ARPredictor as PackagedARPredictor,
)

NUM_FRAMES = 2
ENCODER_DIMENSION = 32
MLP_DIMENSION = 32
HIDDEN_DIMENSION = 2
INPUT_DIMENSION = 10
ACTION_DIMENSION = 2
ACTION_EMBEDDING_DIMENSION = 8
PREDICTOR_DEPTH = 2
PREDICTOR_HEADS = 4

class EncoderOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class TinyEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
    ) -> None:
        super().__init__()

        self.projection = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=8,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(
                output_size=(1, 1)
            ),
            nn.Flatten(),
            nn.Linear(
                in_features=8,
                out_features=embedding_dim,
            ),
        )

    def forward(
        self,
        pixels: torch.Tensor,
        interpolate_pos_encoding: bool = True,
    ) -> EncoderOutput:
        del interpolate_pos_encoding

        class_token = self.projection(
            pixels
        ).unsqueeze(dim=1)

        return EncoderOutput(
            last_hidden_state=class_token
        )


class TinyActionEncoder(nn.Module):
    def __init__(
        self,
        action_dimension: int,
        embedding_dimension: int,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(
            action_dimension,
            embedding_dimension,
        )

    def forward(
        self,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        return self.projection(actions)


def build_reference_model() -> nn.Module:
    encoder = TinyEncoder(
        embedding_dim=ENCODER_DIMENSION
    )

    action_encoder = TinyActionEncoder(
        action_dimension=ACTION_DIMENSION,
        embedding_dimension=(
            ACTION_EMBEDDING_DIMENSION
        ),
    )

    predictor = reference_modules.ARPredictor(
        num_frames=NUM_FRAMES,
        depth=PREDICTOR_DEPTH,
        heads=PREDICTOR_HEADS,
        mlp_dim=MLP_DIMENSION,
        input_dim=INPUT_DIMENSION,
        hidden_dim=HIDDEN_DIMENSION,
    )

    return reference_jepa.JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=nn.Identity(),
        pred_proj=nn.Identity(),
    )


def build_packaged_model() -> nn.Module:
    encoder = TinyEncoder(
        embedding_dim=ENCODER_DIMENSION
    )

    action_encoder = TinyActionEncoder(
        action_dimension=ACTION_DIMENSION,
        embedding_dimension=(
            ACTION_EMBEDDING_DIMENSION
        ),
    )

    predictor = PackagedARPredictor(
        num_frames=NUM_FRAMES,
        depth=PREDICTOR_DEPTH,
        heads=PREDICTOR_HEADS,
        mlp_dim=MLP_DIMENSION,
        input_dim=INPUT_DIMENSION,
        hidden_dim=HIDDEN_DIMENSION,
    )

    return PackagedJEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=nn.Identity(),
        pred_proj=nn.Identity(),
    )