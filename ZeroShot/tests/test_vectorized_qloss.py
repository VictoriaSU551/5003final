import pytest
import torch

from models.zero_shot_models.utils.losses import QLoss


def reference(prediction, target):
    values = []
    for p, t in zip(prediction.reshape(-1), target.reshape(-1)):
        if (p < 1e-5).item():
            values.append((1 - p) * 1e5)
        elif (p > t).item():
            values.append(torch.log(p) - torch.log(t))
        else:
            values.append(torch.log(t) - torch.log(p))
    return torch.stack(values).mean()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_vectorized_loss_preserves_values_and_branch_gradients(dtype):
    values = [-2, 0, 1e-6, 1e-5, 1e-4, .2, .5, 1, 8]
    p = torch.tensor(values, dtype=dtype).reshape(-1, 1).requires_grad_()
    target = torch.tensor([.01, .1, .2, .2, .1, .2, .2, 2, 1], dtype=dtype, requires_grad=True)
    expected = reference(p, target)
    expected_grads = torch.autograd.grad(expected, (p, target))
    actual = QLoss(None)(p, target)
    actual_grads = torch.autograd.grad(actual, (p, target))
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    for got, wanted in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, wanted, rtol=1e-6, atol=1e-8)


def test_loss_does_not_transfer_each_sample_to_cpu(monkeypatch):
    prediction = torch.tensor([[.1], [.5], [1.]], requires_grad=True)
    target = torch.tensor([.2, .5, .7])
    def reject_cpu(*args, **kwargs):
        raise AssertionError('QLoss must not synchronize each sample with the CPU')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu', reject_cpu)
        QLoss(None)(prediction, target).backward()
    assert torch.isfinite(prediction.grad).all()
