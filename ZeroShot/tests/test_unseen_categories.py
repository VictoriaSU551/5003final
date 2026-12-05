"""Unknown held-out categories must not change source-trained dimensions or IDs."""
import copy

import pytest
import torch

from models.dataset.plan_graph_batching.postgres_plan_batching import encode
from models.zero_shot_models.utils.embeddings import EmbeddingInitializer


def test_unseen_category_uses_sentinel_without_mutating_statistics():
    stats = {'data_type': {'type': 'categorical', 'value_dict': {'integer': 0, 'text': 1}, 'no_vals': 2}}
    original = copy.deepcopy(stats)
    assert encode('data_type', {'data_type': 'integer'}, stats) == 0
    assert encode('data_type', {'data_type': 'bigint'}, stats) == -1
    assert stats == original


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('one_hot', [False, True])
@pytest.mark.parametrize('drop_whole', [False, True])
def test_known_embedding_outputs_gradients_and_rng_are_identical(device, one_hot, drop_whole):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(53)
    layer = EmbeddingInitializer(9, 32, .2, one_hot=one_hot, drop_whole_embeddings=drop_whole).to(device)
    original = copy.deepcopy(layer)
    indices = torch.tensor([0, 8, 3, 2, 4, 4], device=device)
    def old_forward():
        values = indices
        if original.drop_whole_embeddings and original.training:
            values = values * torch.zeros_like(values).bernoulli_(1-original.p_dropout)
        out = original.embed(values)
        return out if original.drop_whole_embeddings else original.do(out)
    def reset():
        torch.manual_seed(81)
        if device == 'cuda':
            torch.cuda.manual_seed_all(81)
    reset()
    expected = old_forward()
    expected_rng = torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()
    reset()
    actual = layer(indices)
    actual_rng = torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual_rng, expected_rng)
    if not one_hot:
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(layer.embed.weight.grad, original.embed.weight.grad, rtol=0, atol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('drop_whole', [False, True])
def test_unknown_embedding_is_zero_and_has_no_weight_gradient(device, drop_whole):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    layer = EmbeddingInitializer(9, 32, .5, drop_whole_embeddings=drop_whole).to(device)
    output = layer(torch.tensor([-1, -1], device=device))
    assert torch.count_nonzero(output).item() == 0
    output.sum().backward()
    assert torch.count_nonzero(layer.embed.weight.grad).item() == 0
    assert layer.embed.weight.shape == (9, 9)
