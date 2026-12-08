import pytest
import torch

import jammy_flows


@pytest.mark.parametrize("per_factor", [False, True])
def test_factor_transforms_match_full_autoregressive_law(per_factor):
    torch.manual_seed(17)
    flow = jammy_flows.pdf("e1+e1+s1", "ggt+gt+oo", conditional_input_dim=[4, 4, 4] if per_factor else 4).double()
    flow.init_params()
    base = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    context = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    conditional = [context + i * 0.2 for i in range(3)] if per_factor else context
    expected, forward_dets = flow.all_layer_forward_individual_subdims(base, conditional, sub_manifolds=[0, 1, 2])
    parts = []
    actual_dets = []
    for i in range(3):
        prefix = torch.cat(parts, dim=1) if parts else base[:, :0]
        part, det = flow.transform_factor(base[:, i:i+1], prefix, conditional, i)
        parts.append(part)
        actual_dets.append(det)
        torch.testing.assert_close(det, forward_dets[i])
    actual = torch.cat(parts, dim=1)
    torch.testing.assert_close(actual, expected)
    _, inverse_dets = flow.all_layer_inverse_individual_subdims(expected, conditional, sub_manifolds=[0, 1, 2])
    for i in range(3):
        recovered, det = flow.transform_factor(expected[:, i:i+1], expected[:, :i], conditional, i, inverse=True)
        torch.testing.assert_close(recovered, base[:, i:i+1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(det, inverse_dets[i])
    inputs = (base, context, *flow.parameters())
    a = torch.autograd.grad(actual.square().sum() + sum(d.sum() for d in actual_dets), inputs, allow_unused=True)
    b = torch.autograd.grad(expected.square().sum() + sum(forward_dets[i].sum() for i in range(3)), inputs, allow_unused=True)
    for left, right in zip(a, b):
        if left is None or right is None:
            assert left is right
        else:
            torch.testing.assert_close(left, right, atol=1e-8, rtol=1e-6)
