import sys
from common import EXTERNAL, check_external

check_external()
sys.path.insert(0, str(EXTERNAL))
import torch
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

assert torch.cuda.is_available(), "Select a Colab GPU runtime."
print("Torch:", torch.__version__, "CUDA wheel:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name())
points = torch.tensor(
    [[0.0, 0.0, 2.0], [0.1, 0.0, 2.0], [0.0, 0.1, 2.0], [0.1, 0.1, 2.0]], device="cuda"
)
assert torch.isfinite(distCUDA2(points)).all()
settings = GaussianRasterizationSettings(
    image_height=32,
    image_width=32,
    tanfovx=1.0,
    tanfovy=1.0,
    bg=torch.zeros(3, device="cuda"),
    scale_modifier=1.0,
    viewmatrix=torch.eye(4, device="cuda"),
    projmatrix=torch.eye(4, device="cuda"),
    sh_degree=0,
    campos=torch.zeros(3, device="cuda"),
    prefiltered=False,
    debug=False,
)
xyz = points.clone().requires_grad_()
screen = torch.zeros_like(xyz, requires_grad=True)
densify = torch.zeros_like(xyz, requires_grad=True)
color = torch.ones_like(xyz, requires_grad=True)
rgb, radii, depth = GaussianRasterizer(settings)(
    means3D=xyz,
    means2D=screen,
    means2D_densify=densify,
    colors_precomp=color,
    opacities=torch.full((4, 1), 0.5, device="cuda"),
    scales=torch.full((4, 3), 0.1, device="cuda"),
    rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(4, 1),
)
rgb.sum().backward()
torch.cuda.synchronize()
assert color.grad is not None and color.grad.abs().sum() > 0
assert torch.isfinite(rgb).all() and xyz.grad is not None
assert torch.isfinite(xyz.grad).all() and (radii > 0).any()
print("CUDA KNN and rasterizer forward/backward passed.")
