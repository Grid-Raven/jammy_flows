import numpy as np
import pytest
import torch

import jammy_flows


@pytest.mark.parametrize("manifolds, layers", [("e1+e1+s1", "ggt+gt+oo"), ("s1+e1+e1", "oo+ggt+gt")])
@pytest.mark.parametrize("conditioning", ["shared", "per_factor", "none"])
def test_factor_transforms_match_full_autoregressive_law(manifolds, layers, conditioning):
    torch.manual_seed(17)
    np.random.seed(17)
    dims = {"shared": 4, "per_factor": [4, 4, 4], "none": None}
    flow = jammy_flows.pdf(manifolds, layers, conditional_input_dim=dims[conditioning]).double()
    flow.init_params()
    base = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    context = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    conditional = (
        [context + i * 0.2 for i in range(3)] if conditioning == "per_factor"
        else context if conditioning == "shared" else None
    )
    expected, forward_dets = flow.all_layer_forward_individual_subdims(base, conditional, sub_manifolds=[0, 1, 2])
    parts, actual_dets = [], []
    for i in range(3):
        prefix = torch.cat(parts, dim=1) if parts else base[:, :0]
        part, det = flow.transform_factor(base[:, i:i+1], prefix, conditional, i)
        parts.append(part)
        actual_dets.append(det)
        torch.testing.assert_close(det, forward_dets[i])
    actual = torch.cat(parts, dim=1)
    torch.testing.assert_close(actual, expected)

    # Inverse gradients must treat the preceding targets as independent observations.
    observed = expected.detach().requires_grad_()
    inverse, inverse_dets = flow.all_layer_inverse_individual_subdims(
        observed, conditional, sub_manifolds=[0, 1, 2]
    )
    recovered, actual_inverse_dets = [], []
    for i in range(3):
        part, det = flow.transform_factor(observed[:, i:i+1], observed[:, :i], conditional, i, inverse=True)
        recovered.append(part)
        actual_inverse_dets.append(det)
        torch.testing.assert_close(part, base[:, i:i+1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(det, inverse_dets[i])
    recovered = torch.cat(recovered, dim=1)
    torch.testing.assert_close(recovered, inverse)

    common = (context, *flow.parameters()) if conditional is not None else tuple(flow.parameters())
    for actual_value, actual_det, ref_value, ref_det, inputs in (
        (actual, actual_dets, expected, forward_dets, (base, *common)),
        (recovered, actual_inverse_dets, inverse, inverse_dets, (observed, *common)),
    ):
        a = torch.autograd.grad(
            actual_value.square().sum() + sum(d.sum() for d in actual_det), inputs,
            allow_unused=True, retain_graph=True,
        )
        b = torch.autograd.grad(
            ref_value.square().sum() + sum(ref_det[i].sum() for i in range(3)), inputs,
            allow_unused=True, retain_graph=True,
        )
        for left, right in zip(a, b, strict=True):
            if left is None or right is None:
                assert left is right
            else:
                torch.testing.assert_close(left, right, atol=1e-8, rtol=1e-6)
