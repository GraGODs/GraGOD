import torch

from models.gcn.model import GCN
from models.gdn.model import GDN, GDN_PLModule

BATCH_SIZE = 2
WINDOW_SIZE = 3
N_NODES = 4


def _make_batch():
    """
    Build a batch shaped like the SlidingWindowDataset output, where every value
    encodes its (batch, time step, node) position.
    """
    b = torch.arange(BATCH_SIZE).view(-1, 1, 1)
    t = torch.arange(WINDOW_SIZE).view(1, -1, 1)
    n = torch.arange(N_NODES).view(1, 1, -1)
    x = (100 * b + 10 * n + t).float()
    y = torch.zeros(BATCH_SIZE, 1, N_NODES)
    labels = torch.zeros(BATCH_SIZE, 1, N_NODES)
    return x, y, labels


def _fully_connected_edge_index():
    nodes = torch.arange(N_NODES)
    src, dst = torch.meshgrid(nodes, nodes, indexing="ij")
    mask = src != dst
    return torch.stack([src[mask], dst[mask]])


def _expected_node_inputs(x: torch.Tensor) -> torch.Tensor:
    """Each node must receive its own sensor window, one row per (batch, node)."""
    return torch.stack([x[i, :, j] for i in range(BATCH_SIZE) for j in range(N_NODES)])


def test_gcn_node_inputs():
    """
    Test that each GCN node receives the window of its own sensor.
    """
    x, _, _ = _make_batch()
    edge_index = _fully_connected_edge_index().repeat(BATCH_SIZE, 1, 1)
    model = GCN(window_size=WINDOW_SIZE, n_layers=1, hidden_dim=8)

    captured = {}
    model.conv_layers[0].register_forward_hook(
        lambda module, inputs, output: captured.update(h=inputs[0])
    )
    model(x, edge_index)

    assert torch.equal(captured["h"], _expected_node_inputs(x))


def test_gdn_node_inputs():
    """
    Test that each GDN node receives the window of its own sensor, both in
    training and prediction steps.
    """
    x, y, labels = _make_batch()
    edge_index = _fully_connected_edge_index()
    model = GDN(
        edge_index=[edge_index],
        n_features=N_NODES,
        embed_dim=8,
        out_layer_inter_dim=8,
        window_size=WINDOW_SIZE,
        topk=N_NODES - 1,
    )
    module = GDN_PLModule(model=model, model_params={}, checkpoint_cb=None)
    module.eval()

    captured = []
    model.gnn_layers[0].register_forward_hook(
        lambda layer, inputs, output: captured.append(inputs[0])
    )
    batch = (x, y, labels, edge_index.repeat(BATCH_SIZE, 1, 1))
    module.shared_step(batch, 0)
    module.predict_step(batch, 0)

    expected = _expected_node_inputs(x)
    assert len(captured) == 2
    for node_inputs in captured:
        assert torch.equal(node_inputs, expected)
