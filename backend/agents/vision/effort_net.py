"""
Effort model — CLIP Vision Transformer (ViT-L/14) with domain-specific
residual adapters based on Orthogonal Subspace Decomposition.

Faithful PyTorch port of the DeepfakeBench `effort_detector.py`
(https://github.com/SCLBD/DeepfakeBench), which replaces the four self-attention
projections (q/k/v/out) of every ViT-L/14 layer with `SVDResidualLinear` modules.

The backbone is built from a CLIPVisionConfig (no pretrained weights download);
all weights come from the Effort fine-tuned checkpoint.
"""

import math

import torch
import torch.nn as nn


class SVDResidualLinear(nn.Module):
    """Linear layer whose weight is the sum of a fixed main weight and a
    low-rank residual reconstructed from its SVD components."""

    def __init__(self, in_features, out_features, r, bias=True, init_weight=None):
        super(SVDResidualLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r

        self.weight_main = nn.Parameter(
            torch.Tensor(out_features, in_features), requires_grad=False
        )
        if init_weight is not None:
            self.weight_main.data.copy_(init_weight)
        else:
            nn.init.kaiming_uniform_(self.weight_main, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter('bias', None)

    def compute_current_weight(self):
        if getattr(self, 'S_residual', None) is not None:
            return self.weight_main + self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
        return self.weight_main

    def forward(self, x):
        if hasattr(self, 'U_residual') and hasattr(self, 'V_residual') and getattr(self, 'S_residual', None) is not None:
            residual_weight = self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
            weight = self.weight_main + residual_weight
        else:
            weight = self.weight_main
        return nn.functional.linear(x, weight, self.bias)

    def compute_orthogonal_loss(self):
        UUT = self.U_residual @ self.U_residual.t()
        VVT = self.V_residual @ self.V_residual.t()
        loss = 0.5 * torch.norm(UUT - torch.eye(UUT.size(0), device=UUT.device), p='fro') + \
            0.5 * torch.norm(VVT - torch.eye(VVT.size(0), device=VVT.device), p='fro')
        return loss


def replace_with_svd_residual(module, r):
    """Replace an nn.Linear with an SVDResidualLinear using its top-r SVD."""
    if isinstance(module, nn.Linear):
        in_features = module.in_features
        out_features = module.out_features
        bias = module.bias is not None

        new_module = SVDResidualLinear(
            in_features, out_features, r, bias=bias,
            init_weight=module.weight.data.clone(),
        )
        if bias and module.bias is not None:
            new_module.bias.data.copy_(module.bias.data)

        U, S, Vh = torch.linalg.svd(module.weight.data, full_matrices=False)
        r = min(r, len(S))

        U_r, S_r, Vh_r = U[:, :r], S[:r], Vh[:r, :]
        new_module.weight_main.data.copy_(U_r @ torch.diag(S_r) @ Vh_r)

        U_residual, S_residual = U[:, r:], S[r:]
        Vh_residual = Vh[r:, :]

        if len(S_residual) > 0:
            new_module.S_residual = nn.Parameter(S_residual.clone())
            new_module.U_residual = nn.Parameter(U_residual.clone())
            new_module.V_residual = nn.Parameter(Vh_residual.clone())
        else:
            new_module.S_residual = None
            new_module.U_residual = None
            new_module.V_residual = None
        return new_module
    return module


def apply_svd_residual_to_self_attn(model, r):
    """Replace every nn.Linear inside self-attention modules with SVDResidualLinear."""
    for name, module in model.named_children():
        if 'self_attn' in name:
            for sub_name, sub_module in module.named_modules():
                if isinstance(sub_module, nn.Linear):
                    parent_module = module
                    sub_module_names = sub_name.split('.')
                    for module_name in sub_module_names[:-1]:
                        parent_module = getattr(parent_module, module_name)
                    setattr(
                        parent_module, sub_module_names[-1],
                        replace_with_svd_residual(sub_module, r),
                    )
        else:
            apply_svd_residual_to_self_attn(module, r)

    for param_name, param in model.named_parameters():
        if any(x in param_name for x in ['S_residual', 'U_residual', 'V_residual']):
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model


def build_effort_backbone(r=None, device=None):
    """
    Build the Effort CLIP vision backbone (ViT-L/14, 224x224) with SVD
    residual adapters applied to all self-attention layers.

    The backbone is created from a CLIPVisionConfig only — no pretrained
    CLIP weights are downloaded. Weights are loaded from the checkpoint.

    Args:
        r: Number of top singular values to exclude (default: 1024 - 1).
        device: torch.device to place the model on.

    Returns:
        CLIPVisionModel ready for checkpoint loading.
    """
    from transformers import CLIPVisionConfig, CLIPVisionModel

    if r is None:
        r = 1024 - 1

    config = CLIPVisionConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=24,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )

    model = CLIPVisionModel(config)
    model = apply_svd_residual_to_self_attn(model, r)
    if device is not None:
        model = model.to(device)
    return model


class EffortModel(nn.Module):
    """
    Full Effort detector: CLIP vision backbone + Classification head.

    Mirrors DeepfakeBench EffortDetector state-dict layout:
    - self.backbone.*  (vision_model after SVD adapters)
    - self.head.weight / self.head.bias (nn.Linear(1024, 2))
    """

    def __init__(self, r=None, device=None):
        super(EffortModel, self).__init__()
        self.backbone = build_effort_backbone(r=r, device=device)
        self.head = nn.Linear(1024, 2)
        if device is not None:
            self.head.to(device)

    def forward(self, x):
        features = self.backbone(x)['pooler_output']
        return self.head(features)