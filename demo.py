import torch

from extensions.local_attention import LocalConfig, LocalGaussianAttention, NeighborCache


def main():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    xyz = torch.randn(64, 3)
    temporal = torch.randn(2, 64, 36)
    config = LocalConfig(query_chunk=13)
    cache = NeighborCache(config)
    ids = cache.get(xyz, 0)
    assert ids.shape == (64, 16)
    assert not torch.any(ids == torch.arange(64)[:, None])
    assert torch.equal(ids, torch.cdist(xyz, xyz).argsort(dim=1)[:, 1:17])

    block = LocalGaussianAttention(width=36, config=config)
    block.set_scene_scale(xyz.norm(dim=1).max().item())
    initial = temporal + block(temporal, xyz, ids)
    torch.testing.assert_close(initial, temporal, rtol=0, atol=0)
    print(f"Temporal features {tuple(temporal.shape)} | neighbors {tuple(ids.shape)}")
    print("The initial residual is exactly zero.")

    # This toy objective exercises the gradient path without a renderer.
    target = temporal[:, ids].mean(dim=2)
    opt = torch.optim.Adam(block.parameters(), lr=0.001)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        residual = block(temporal, xyz, cache.get(xyz, step))
        loss = (residual - target).square().mean()
        loss.backward()
        grad = block.output.weight.grad if step == 0 else block.query.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
        opt.step()
        print(f"Toy update {step + 1} | loss {loss.item():.6f} | gradient norm {grad.norm().item():.6f}")

    with torch.no_grad():
        after = block(temporal, xyz, ids)
        assert torch.isfinite(after).all() and after.abs().mean() > 0
        perturbed = temporal.clone()
        perturbed[1] += torch.randn_like(perturbed[1])
        torch.testing.assert_close(block(perturbed, xyz, ids)[0], after[0])
    cache.invalidate()
    cache.get(xyz, 2)
    assert cache.build_count == 2
    print("PASS | Local attention learns, keeps timestamps separate and refreshes neighbors.")


if __name__ == "__main__":
    main()
