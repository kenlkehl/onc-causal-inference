from types import SimpleNamespace

import numpy as np
import torch

from oci.note_learning.pretrained import batches, prepare, verify
from oci.note_learning.records import Histories
from scripts.estimator_lab.note_language_inputs import unique


def test_dedup_respects_patient_order_content_and_dates():
    a = Histories(
        np.array([2, 3, 4, 2, 3], dtype=np.uint16),
        np.array([0, 2, 3, 5]),
        np.array([-7.0, -4.0, -2.0]),
        np.array([0, 1, 3]),
    )
    b = Histories(
        np.array([2, 3, 4, 2, 2], dtype=np.uint16),
        np.array([0, 2, 3, 5]),
        np.array([-7.0, -4.0, -2.0]),
        np.array([0, 1, 3]),
    )
    a.validate()
    b.validate()
    cache, index = unique([a, b])
    assert len(cache) == 3
    np.testing.assert_array_equal(index[0], [0, 1, 0])
    np.testing.assert_array_equal(index[1], [0, 1, 2])


class ToyCausal(torch.nn.Module):
    def forward(self, input_ids, use_cache=False):
        values = input_ids.float()
        return SimpleNamespace(
            last_hidden_state=torch.stack(
                [values, values.cumsum(1), torch.ones_like(values)], dim=2
            )
        )


def test_all_tokens_in_last_and_mean_pooling():
    rng = np.random.default_rng(5689)
    sizes = rng.integers(1, 46, 135)
    offsets = np.r_[0, sizes.cumsum()]
    inputs = torch.as_tensor(rng.integers(0, 64, offsets[-1]), dtype=torch.int32)
    net = ToyCausal().eval()
    order = []
    for members in batches(sizes, 40, max_rows=8):
        ids, mask, length = prepare(inputs, offsets, members, torch.device("cpu"))
        out = verify(net, ids, mask, length)
        assert len(members) == 1 or ids.numel() <= 40
        for i, j in enumerate(members):
            order.append(j)
            values = inputs[offsets[j] : offsets[j + 1]]
            output = net(input_ids=values[None]).last_hidden_state[0]
            expected = torch.nn.functional.normalize(torch.stack([output[-1], output.mean(0)]))
            torch.testing.assert_close(out[i], expected)
    assert sorted(order) == list(range(len(sizes)))
