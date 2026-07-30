import torch

from tests.model_factories import (
    ACTION_DIMENSION,
    build_packaged_model,
    build_reference_model,
)

def test_packaged_jepa_matches_reference():
    torch.manual_seed(42)

    reference = build_reference_model()
    packaged = build_packaged_model()

    packaged.load_state_dict(
        reference.state_dict()
    )

    pixels = torch.randn(
        2,
        4,
        3,
        128,
        128,
    )

    reference_output = reference.encode(
        {"pixels": pixels.clone()}
    )["emb"]

    packaged_output = packaged.encode(
        {"pixels": pixels.clone()}
    )["emb"]

    torch.testing.assert_close(
        packaged_output,
        reference_output,
    )
