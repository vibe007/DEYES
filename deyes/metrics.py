"""Image metrics: L1 on linear HDR; PSNR / SSIM / LPIPS(VGG) on ACES-filmic + gamma 2.2
display images in [0, 1] (no exposure scaling)."""
import torch

_ACES_IN = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]]
_ACES_OUT = [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]]


def aces(x, gamma=2.2):
    """[B,3,H,W] linear -> ACES filmic (fitted RRT+ODT) + gamma, in [0, 1]."""
    x = x.permute(0, 2, 3, 1)
    x = torch.matmul(x, torch.tensor(_ACES_IN, dtype=x.dtype, device=x.device).T)
    a = x * (x + 0.0245786) - 0.000090537
    b = x * (0.983729 * x + 0.4329510) + 0.238081
    x = torch.matmul(a / b, torch.tensor(_ACES_OUT, dtype=x.dtype, device=x.device).T).clamp(0.0, 1.0)
    return x.pow(1.0 / gamma).permute(0, 3, 1, 2)


class Metrics:
    """m = Metrics(device); m(pred, gt) -> {'L1','PSNR','SSIM','LPIPS'} for one [1,3,H,W] pair of linear images."""

    def __init__(self, device='cuda', lpips=True):
        self.device = device
        self.lpips = None
        if lpips:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
            self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg', normalize=True).to(device)
            self.lpips.net.to(device)

    @torch.no_grad()
    def __call__(self, pred, gt):
        from piq import psnr, ssim
        pred, gt = pred.float().to(self.device), gt.float().to(self.device)
        out = {'L1': torch.nn.functional.l1_loss(pred, gt).item()}
        lp, lg = aces(pred), aces(gt)
        out['PSNR'] = psnr(lp, lg, data_range=1.0, reduction='mean').item()
        out['SSIM'] = ssim(lp, lg, data_range=1.0, reduction='mean').item()
        if self.lpips is not None:
            out['LPIPS'] = self.lpips(lp, lg).item()
        return out
