import pytest
import torch

from curated_transformers.models.output import PyTorchTransformerOutput


def test_pytorch_transformer_output():
    embeddings = torch.zeros(1, 2, 4)
    hidden = [torch.full((1, 2, 4), float(i)) for i in range(1, 4)]
    output = PyTorchTransformerOutput(
        embedding_output=embeddings, layer_hidden_states=hidden
    )

    assert torch.equal(output.embedding_layer, embeddings)
    assert torch.equal(output.hidden_layer_states(0), hidden[0])
    assert torch.equal(output.last_hidden_layer_states, hidden[-1])
    assert len(output.all_hidden_layer_states) == 3

    with pytest.raises(ValueError):
        output.hidden_layer_states(3)
