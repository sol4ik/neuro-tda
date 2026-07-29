from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision


def _get_module(model: nn.Module, dotted_path: str) -> nn.Module:
    """Navigate a dotted path such as 'classifier.6' or 'heads.head'."""
    node = model
    for part in dotted_path.split("."):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node


def _set_module(model: nn.Module, dotted_path: str, new_module: nn.Module) -> None:
    """Set a module at a dotted path."""
    parts = dotted_path.split(".")
    parent_path = ".".join(parts[:-1])
    parent = _get_module(model, parent_path) if parent_path else model
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


class VisionModel(nn.Module):
    """Wraps any torchvision model to expose (logits, embedding) from forward().

    The embedding is captured via a forward hook on ``embedding_layer``.
    The classification head at ``head_layer`` is replaced with a new
    Linear(in_features, n_classes) layer.

    Args:
        model_name: torchvision.models function name (e.g. 'alexnet', 'resnet50').
        n_classes: Number of output classes.
        embedding_layer: Dotted path to the layer whose output is used as
            the embedding for the topological loss (e.g. 'classifier.5').
        head_layer: Dotted path to the final classification layer to replace
            (e.g. 'classifier.6', 'fc', 'heads.head').
        pretrained: Whether to load ImageNet-1k weights.
    """

    def __init__(
        self,
        model_name: str,
        n_classes: int,
        embedding_layer: str,
        head_layer: str,
        pretrained: bool = True,
    ):
        super().__init__()

        weights_enum = torchvision.models.get_model_weights(model_name)
        weights = weights_enum.DEFAULT if pretrained else None
        backbone = torchvision.models.get_model(model_name, weights=weights)

        head = _get_module(backbone, head_layer)
        if not hasattr(head, "in_features"):
            raise ValueError(
                f"head_layer '{head_layer}' is a {type(head).__name__}, "
                f"which has no in_features. Only Linear heads are supported."
            )
        in_features = head.in_features

        _set_module(backbone, head_layer, nn.Linear(in_features, n_classes))

        self.backbone = backbone
        self._embedding: Optional[torch.Tensor] = None

        emb_module = _get_module(self.backbone, embedding_layer)
        emb_module.register_forward_hook(self._embedding_hook)

    def _embedding_hook(self, module, input, output):
        self._embedding = output.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embedding). embedding is captured by the hook."""
        logits = self.backbone(x)
        return logits, self._embedding
