import torch
import torch.nn as nn
import timm


class DINOViT(nn.Module):
    """
    Vision Transformer (ViT) backbone pretrained with DINO.
    
    This model loads a ViT pretrained using self-supervised DINO approach.
    The classification head is removed, and only patch tokens are returned.
    
    Args:
        model_name (str): Name of the ViT model. Options:
            - 'vit_small_patch16_224.dino' for ViT-Small
            - 'vit_base_patch16_224.dino' for ViT-Base
        freeze_backbone (bool): If True, freezes all backbone parameters. Default: True
        pretrained (bool): If True, loads pretrained DINO weights. Default: True
    """
    
    def __init__(
        self, 
        model_name='vit_small_patch16_224.dino',
        freeze_backbone=True,
        pretrained=True
    ):
        super(DINOViT, self).__init__()
        
        # Load pretrained ViT with DINO weights from timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Extract model configuration
        self.embed_dim = self.backbone.embed_dim  # Feature dimension (D)
        self.num_patches = self.backbone.patch_embed.num_patches  # Number of patches (N)
        self.patch_size = self.backbone.patch_embed.patch_size[0]  # Patch size
        
        # Freeze backbone parameters if specified
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Freeze all parameters in the backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print(f"Frozen all backbone parameters.")
    
    def unfreeze_backbone(self):
        """Unfreeze all parameters in the backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print(f"Unfrozen all backbone parameters.")
    
    def forward(self, x):
        """
        Forward pass that returns only patch tokens (excludes CLS token).
        
        Args:
            x (torch.Tensor): Input images of shape (B, C, H, W)
                B: batch size
                C: number of channels (typically 3 for RGB)
                H: image height (typically 224)
                W: image width (typically 224)
        
        Returns:
            torch.Tensor: Patch tokens of shape (B, N, D)
                B: batch size
                N: number of patches (e.g., 196 for 224x224 image with 16x16 patches)
                D: embedding dimension (384 for ViT-Small, 768 for ViT-Base)
        """
        # Extract features using backbone
        # The forward_features method returns all tokens including CLS
        features = self.backbone.forward_features(x)  # Shape: (B, N+1, D)
        
        # Remove CLS token (first token) and return only patch tokens
        patch_tokens = features[:, 1:, :]  # Shape: (B, N, D)
        
        return patch_tokens
    
    def get_patch_tokens_with_cls(self, x):
        """
        Alternative forward pass that returns both CLS token and patch tokens.
        
        Args:
            x (torch.Tensor): Input images of shape (B, C, H, W)
        
        Returns:
            tuple: (cls_token, patch_tokens)
                cls_token: Shape (B, D) - CLS token for each image in batch
                patch_tokens: Shape (B, N, D) - Patch tokens
        """
        # Extract all features
        features = self.backbone.forward_features(x)  # Shape: (B, N+1, D)
        
        # Split into CLS token and patch tokens
        cls_token = features[:, 0, :]  # Shape: (B, D)
        patch_tokens = features[:, 1:, :]  # Shape: (B, N, D)
        
        return cls_token, patch_tokens


def build_dino_vit_small(freeze_backbone=True, pretrained=True):
    """
    Build ViT-Small model pretrained with DINO.
    
    Configuration:
        - Patch size: 16x16
        - Input size: 224x224
        - Embedding dimension: 384
        - Number of patches: 196 (for 224x224 input)
    
    Args:
        freeze_backbone (bool): If True, freezes all backbone parameters
        pretrained (bool): If True, loads pretrained DINO weights
    
    Returns:
        DINOViT: ViT-Small model with DINO pretraining
    """
    return DINOViT(
        model_name='vit_small_patch16_224.dino',
        freeze_backbone=freeze_backbone,
        pretrained=pretrained
    )


def build_dino_vit_base(freeze_backbone=True, pretrained=True):
    """
    Build ViT-Base model pretrained with DINO.
    
    Configuration:
        - Patch size: 16x16
        - Input size: 224x224
        - Embedding dimension: 768
        - Number of patches: 196 (for 224x224 input)
    
    Args:
        freeze_backbone (bool): If True, freezes all backbone parameters
        pretrained (bool): If True, loads pretrained DINO weights
    
    Returns:
        DINOViT: ViT-Base model with DINO pretraining
    """
    return DINOViT(
        model_name='vit_base_patch16_224.dino',
        freeze_backbone=freeze_backbone,
        pretrained=pretrained
    )


# Example usage
if __name__ == '__main__':
    # Create a ViT-Small model with frozen backbone
    model = build_dino_vit_small(freeze_backbone=True, pretrained=True)
    print(f"Model embedding dimension: {model.embed_dim}")
    print(f"Number of patches: {model.num_patches}")
    print(f"Patch size: {model.patch_size}")
    
    # Test with dummy input
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)  # (B, C, H, W)
    
    # Forward pass - returns only patch tokens
    patch_tokens = model(dummy_input)  # Shape: (B, N, D)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output patch tokens shape: {patch_tokens.shape}")  # Expected: (4, 196, 384)
    
    # Optional: Get both CLS token and patch tokens
    cls_token, patch_tokens_alt = model.get_patch_tokens_with_cls(dummy_input)
    print(f"\nCLS token shape: {cls_token.shape}")  # Expected: (4, 384)
    print(f"Patch tokens shape: {patch_tokens_alt.shape}")  # Expected: (4, 196, 384)
