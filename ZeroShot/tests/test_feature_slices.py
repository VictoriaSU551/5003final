"""Column views must preserve the original advanced-index encoder and gradients."""
import copy

import numpy as np
import pytest
import torch

from models.zero_shot_models.utils.node_type_encoder import NodeTypeEncoder


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_encoder_slices_preserve_values_and_gradients(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA environment required')
    torch.manual_seed(7)
    model = NodeTypeEncoder(
        ['n1', 'category', 'n2'],
        {'n1': {'type': 'numeric'}, 'category': {'type': 'categorical', 'no_vals': 3},
         'n2': {'type': 'numeric'}},
        output_dim=4, n_layers=1, width_factor=1, residual=False,
        activation_class_name='LeakyReLU', activation_class_kwargs={},
        norm_class_name='Identity', norm_class_kwargs={}, activation=True,
        dropout=False, p_dropout=0, one_hot_embeddings=False).to(device)
    assert all(isinstance(index, slice) for index in model.feature_idxs)
    reference = copy.deepcopy(model)
    reference.feature_idxs = [np.arange(i, i + 1) for i in range(3)]
    x = torch.tensor([[1., 0., 3.], [-2., 1., 4.], [5., 2., -6.]],
                     device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    actual, expected = model(x), reference(y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
