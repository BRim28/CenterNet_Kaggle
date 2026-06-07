
import torch.nn.functional as F
import torch

def _flatten_to_bchw(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor.unsqueeze(1)
    if tensor.dim() == 4:
        return tensor
    if tensor.dim() >= 5:
        b = tensor.shape[0]
        h, w = tensor.shape[-2:]
        return tensor.view(b, -1, h, w)
    raise ValueError(f"Expected tensor with 3+ dims, got {tuple(tensor.shape)}")


def _prepare_pairwise_inputs(Y: torch.Tensor, Y_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    Y = _flatten_to_bchw(Y).float()
    Y_hat = _flatten_to_bchw(Y_hat).float()

    if Y.shape[-2:] != Y_hat.shape[-2:]:
        Y = F.interpolate(Y, size=Y_hat.shape[-2:], mode="nearest")

    if Y.shape[1] == 1 and Y_hat.shape[1] > 1:
        Y = Y.expand(-1, Y_hat.shape[1], -1, -1)
    elif Y_hat.shape[1] == 1 and Y.shape[1] > 1:
        Y_hat = Y_hat.expand(-1, Y.shape[1], -1, -1)
    elif Y.shape[1] != Y_hat.shape[1]:
        raise ValueError(
            f"Channel mismatch for pairwise loss: gt={Y.shape[1]} pred={Y_hat.shape[1]}"
        )

    return Y, Y_hat


def _activate_and_threshold(Y_hat: torch.Tensor, activation: str = "relu", quantile=None) -> torch.Tensor:
    if activation == "relu":
        Y_hat = torch.relu(Y_hat)
    elif activation == "sigmoid":
        Y_hat = torch.sigmoid(Y_hat)
    else:
        raise ValueError(f"Unsupported activation '{activation}'")

    if quantile is not None:
        b, c, h, w = Y_hat.shape
        flat = Y_hat.view(b, c, -1)
        thresh = torch.quantile(flat, quantile, dim=2, keepdim=True).view(b, c, 1, 1)
        Y_hat = Y_hat * (Y_hat >= thresh).float()

    return Y_hat


def containment_loss(Y, Y_hat, target_size=(256, 256), f_percent=1.0, activation="relu", quantile=None):
    """
    Pairwise containment over (B, C, H, W):
    For each sample/channel pair, measure how much activated prediction lies in GT.
    Final loss is averaged over channels then batch.
    """
    del target_size, f_percent
    Y, Y_hat = _prepare_pairwise_inputs(Y, Y_hat)
    Y_hat = _activate_and_threshold(Y_hat, activation=activation, quantile=quantile)

    numerator = (Y * Y_hat).sum(dim=(-1, -2))
    denominator = Y_hat.sum(dim=(-1, -2)).clamp(min=1e-10)
    ratio = numerator / denominator
    return 1.0 - ratio.mean()



def spread_loss(Y, Y_hat, target_size=(256, 256), activation="relu", quantile=None):
    """
    Pairwise spread over (B, C, H, W):
    For each sample/channel pair, measure how much GT is covered by activated prediction.
    Final loss is averaged over channels then batch.
    """
    del target_size
    Y, Y_hat = _prepare_pairwise_inputs(Y, Y_hat)
    Y_hat = _activate_and_threshold(Y_hat, activation=activation, quantile=quantile)

    numerator = (Y * Y_hat).sum(dim=(-1, -2))
    denominator = Y.sum(dim=(-1, -2)).clamp(min=1e-10)
    ratio = numerator / denominator
    return 1.0 - ratio.mean()