import torch

from twolane.model import TwoTowerModel, sampled_softmax_loss


def test_two_tower_forward_shapes_and_unit_norm() -> None:
    model = TwoTowerModel(n_users=6, n_items=8, n_genres=4, embed_dim=8, hidden_dim=16)
    user_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    item_ids = torch.tensor([3, 4, 5], dtype=torch.long)
    user_genres = torch.eye(4)[:3]
    item_genres = torch.eye(4)[:3]
    user_vec, item_vec = model(user_ids, user_genres, item_ids, item_genres)
    assert user_vec.shape == (3, 8)
    assert item_vec.shape == (3, 8)
    assert torch.allclose(user_vec.norm(dim=-1), torch.ones(3), atol=1e-5)
    loss = sampled_softmax_loss(user_vec, item_vec)
    assert torch.isfinite(loss)
