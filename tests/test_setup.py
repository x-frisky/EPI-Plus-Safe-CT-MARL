"""P0 sanity checks: the package imports and the core dependencies are available."""

import importlib


def test_package_imports():
    pkg = importlib.import_module("epiplus")
    assert pkg.__version__ == "0.1.0"
    for sub in ["envs", "models", "algo", "safety", "eval", "export"]:
        importlib.import_module(f"epiplus.{sub}")


def test_torch_double_backward_works_on_cpu():
    # EPI's residual loss needs grad of (grad V . f) -> second-order autograd.
    import torch

    x = torch.randn(8, 4, requires_grad=True)
    v = (x ** 3).sum()
    (g,) = torch.autograd.grad(v, x, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), x)
    assert torch.allclose(h, 6 * x.detach())
