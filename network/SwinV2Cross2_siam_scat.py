import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from torch.utils.checkpoint import checkpoint
from torch.nn.init import trunc_normal_

def to_2tuple(x):
    """Convert input to a 2-tuple."""
    if isinstance(x, (list, tuple)):
        return x
    return (x, x)

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in residual blocks)."""
    def __init__(self, drop_prob: float = 0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)

def drop_path(x: torch.Tensor, drop_prob: float = 0., training: bool = False) -> torch.Tensor:
    """Drop paths (stochastic depth) per sample. Adapted from timm."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition input tensor into non-overlapping windows.
    Args:
        x (torch.Tensor): Input tensor of shape (B, H, W, C).
        window_size (int): Window size.
    Returns:
        torch.Tensor: Tensor of shape (num_windows * B, window_size, window_size, C).
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reverse window partitioning.
    Args:
        windows (torch.Tensor): Tensor of shape (num_windows * B, window_size, window_size, C).
        window_size (int): Window size.
        H (int): Height of the original feature map.
        W (int): Width of the original feature map.
    Returns:
        torch.Tensor: Reconstructed tensor of shape (B, H, W, C).
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

def compute_attention_mask(input_resolution: Tuple[int, int], window_size: int, shift_size: int, device: torch.device) -> torch.Tensor:
    """
    Compute attention mask for shifted windows.
    Args:
        input_resolution (Tuple[int, int]): Resolution (H, W).
        window_size (int): Window size.
        shift_size (int): Shift size.
        device (torch.device): Device on which to create the mask.
    Returns:
        torch.Tensor: Attention mask tensor.
    """
    H, W = input_resolution
    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    w_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
    return attn_mask

class Mlp(nn.Module):
    """
    Multilayer perceptron.
    """
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None,
                 act_layer=nn.GELU, drop: float = 0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class PatchEmbed(nn.Module):
    """
    Image-to-Patch Embedding.
    """
    def __init__(self, img_size: int = 224, patch_size: int = 4, in_chans: int = 3,
                 embed_dim: int = 96, norm_layer: Optional[nn.Module] = None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if H != self.img_size[0] or W != self.img_size[1]:
            raise ValueError(f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]}).")
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        if self.norm is not None:
            x = self.norm(x)
        return x

class WindowAttention(nn.Module):
    """
    Window-based multi-head self-attention with relative position bias.
    """
    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.,
                 pretrained_window_size: List[int] = [0, 0]):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False)
        )
        # Create relative coordinate table
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h, relative_coords_w], indexing="ij")
        ).permute(1, 2, 0).contiguous().unsqueeze(0)
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to [-8, 8]
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(torch.abs(relative_coords_table) + 1.0) / np.log2(8)
        self.register_buffer("relative_coords_table", relative_coords_table)
        # Compute pair-wise relative position index for each token inside the window.
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))  # (2, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)  # (2, Wh*Ww)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, Wh*Ww, Wh*Ww)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (Wh*Ww, Wh*Ww, 2)
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # (Wh*Ww, Wh*Ww)
        self.register_buffer("relative_position_index", relative_position_index)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input features of shape (B_, N, C)
            mask: Optional mask of shape (num_windows, window_size*window_size, window_size*window_size)
        Returns:
            Tensor of shape (B_, N, C)
        """
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Cosine attention computation
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale.to(x.device),
                                    max=torch.log(torch.tensor(1. / 0.01, device=x.device))).exp()
        attn = attn * logit_scale
        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        #print('attn',x.shape)
        return x

class CrossWindowAttention(nn.Module):
    """
    Cross-window attention module.
    """
    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.,
                 pretrained_window_size: List[int] = [0, 0]):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False)
        )
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h, relative_coords_w], indexing="ij")
        ).permute(1, 2, 0).contiguous().unsqueeze(0)
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(torch.abs(relative_coords_table) + 1.0) / torch.log2(torch.tensor(8.0))
        self.register_buffer("relative_coords_table", relative_coords_table)
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.qkv1 = nn.Linear(dim, dim, bias=qkv_bias)
        self.qkv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Query tensor of shape (B, N, C)
            y: Key and value tensor of shape (B, N, C)
            mask: Optional attention mask.
        Returns:
            Tensor of shape (B, N, C)
        """
        B_q, N, C = x.shape
        B_k, N_y, C_y = y.shape
        # Adjust batch sizes if necessary.
        if B_q > B_k:
            if B_k == 1:
                y = y.expand_as(x)
            else:
                y = y.repeat(B_q // B_k, 1, 1)
            B_k = B_q
        elif B_q < B_k:
            if B_q == 1:
                x = x.expand_as(y)
            else:
                x = x.repeat(B_k // B_q, 1, 1)
            B_q = B_k
        q = self.qkv1(x).reshape(B_q, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.qkv2(y).reshape(B_q, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale.to(x.device),
                                    max=torch.log(torch.tensor(1. / 0.01, device=x.device))).exp()
        attn = attn * logit_scale
        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x_out = (attn @ v).transpose(1, 2).reshape(B_q, N, C)
        x_out = self.proj(x_out)
        x_out = self.proj_drop(x_out)
        return x_out

class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer block with SCAT (Shift-Channel Attention) innovation.
    Optimized for Pre-Norm stability and cross-head communication.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int], num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0.,
                 attn_drop: float = 0., drop_path: float = 0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 pretrained_window_size: int = 0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
            
        if not (0 <= self.shift_size < self.window_size):
            raise ValueError("shift_size must be in 0-window_size")
            
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size)
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
        if self.shift_size > 0:
            attn_mask = compute_attention_mask(self.input_resolution, self.window_size, self.shift_size,device=None)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)
    
    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = x.view(B, H, W, C)

        # --- SCAT INNOVATION ---
        # We roll the channels HERE. Since we haven't hit the WindowAttention yet, 
        # these 'mixed' channels will be what the heads actually process.
        # This adds zero parameters, just like the experts would prefer.
        shift_channels = int(C // 4)
        x = torch.roll(x, shifts=(shift_channels,), dims=(-1,))
        # -----------------------

        # 1. Cyclic spatial shift (Official)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # 2. Partition windows (Official)
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # 3. W-MSA/SW-MSA (Official)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # 4. Merge windows (Official)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # 5. Reverse cyclic spatial shift (Official)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        
        x = x.view(B, H * W, C)
        
        # --- THE EXPERT NORM PLACEMENT ---
        # As you pointed out, this is exactly where the Microsoft team placed it.
        # It normalizes the attention output before adding it back to the identity.
        x = shortcut + self.drop_path(self.norm1(x))

        # 6. FFN / MLP (Official)
        # Following the expert pattern: result = shortcut + Norm(MLP(x))
        x = x + self.drop_path(self.norm2(self.mlp(x)))

        return x

class CrossBlock(nn.Module):
    """
    Cross block for cross-window attention with SCAT (Shift-Channel Attention).
    Facilitates inter-temporal feature interaction for change detection.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int], num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0.,
                 attn_drop: float = 0., drop_path: float = 0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 pretrained_window_size: int = 0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
            
        if not (0 <= self.shift_size < self.window_size):
            raise ValueError("shift_size must be in 0-window_size")
            
        self.norm1 = norm_layer(dim)
        self.attn = CrossWindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size)
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
        if self.shift_size > 0:
            attn_mask = compute_attention_mask(self.input_resolution, self.window_size, self.shift_size, device=None)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Unidirectional processing: Updates x (Query) using y (Key/Value).
        Aligned with official Microsoft Swin expert logic (Post-Norm).
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        
        shortcut = x
        
        # 1. SCAT INNOVATION
        # We roll both x and y. Since no Norm has happened yet, we are 
        # mixing the raw features. This ensures Query and Key stay aligned.
        shift_channels = int(C // 4)
        x = torch.roll(x.view(B, H, W, C), shifts=(shift_channels,), dims=(-1,))
        y = torch.roll(y.view(B, H, W, C), shifts=(shift_channels,), dims=(-1,))

        # 2. Spatial Cyclic Shift (Standard Swin)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            shifted_y = torch.roll(y, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            shifted_y = y

        # 3. Window Partitioning
        x_windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size**2, C)
        y_windows = window_partition(shifted_y, self.window_size).view(-1, self.window_size**2, C)

        # 4. Cross-Window Attention
        # x (Time 1) attends to y (Time 2)
        attn_windows = self.attn(x_windows, y_windows, mask=self.attn_mask)
        
        # 5. Window Reversing and Reverse Spatial Shift
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)

        # --- OFFICIAL EXPERT NORM PLACEMENT ---
        # x = shortcut + DropPath(Norm(Attention_Result))
        x = shortcut + self.drop_path(self.norm1(x))

        # 6. FFN / MLP Path
        # x = x + DropPath(Norm(MLP(x)))
        x = x + self.drop_path(self.norm2(self.mlp(x)))

        return x

class PatchMerging(nn.Module):
    """
    Patch merging layer for downsampling.
    """
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, H*W, C)
        Returns:
            Tensor of shape (B, (H/2)*(W/2), 2*C)
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        if L != H * W:
            raise ValueError("input feature has wrong size")
        if L != H * W:
            raise ValueError("input feature has wrong size")
        
        # Pad if H or W is odd
        if (H % 2 == 1) or (W % 2 == 1):
            x = x.view(B, H, W, C)
            x = x.permute(0, 3, 1, 2)
            padding = (0, W % 2, 0, H % 2)
            x = F.pad(x, padding, "constant", 0)
            x = x.permute(0, 2, 3, 1)
            H, W = x.shape[1], x.shape[2] # Update dimensions
            L = H * W
            x = x.view(B, L, C)

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)
        x = self.reduction(x)
        x = self.norm(x)
        #print('ptchmrgn',x.shape)
        return x

class BasicLayer(nn.Module):
    """
    A basic Swin Transformer layer (one stage).
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int], depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0., attn_drop: float = 0.,
                 drop_path: List[float] = 0., norm_layer=nn.LayerNorm, downsample: Optional[nn.Module] = None,
                 use_checkpoint: bool = False, pretrained_window_size: int = 0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 pretrained_window_size=pretrained_window_size)
            for i in range(depth)
        ])
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample is not None else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y=x
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            y = self.downsample(x)
        else:
            y = x
        return x, y

class CrossLayer(nn.Module):
    """
    A cross layer for cross-window attention.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int], depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0., attn_drop: float = 0.,
                 drop_path: List[float] = 0., norm_layer=nn.LayerNorm, downsample: Optional[nn.Module] = None,
                 use_checkpoint: bool = False, pretrained_window_size: int = 0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            CrossBlock(dim=dim, input_resolution=input_resolution,
                       num_heads=num_heads, window_size=window_size,
                       shift_size=0 if (i % 2 == 0) else window_size // 2,
                       mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                       drop=drop, attn_drop=attn_drop,
                       drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                       norm_layer=norm_layer,
                       pretrained_window_size=pretrained_window_size)
            for i in range(depth)
        ])
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample is not None else None
    
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Process blocks with MUTUAL updates
        for blk in self.blocks:
            if self.use_checkpoint:
                # Requires custom checkpointing for dual updates
                x, y = checkpoint( blk, x, y)
            else:
                # Bidirectional update
                x_new = blk(x, y)
                y_new = blk(y, x)
                x, y = x_new, y_new
        # Handle downsampling
        # Handle downsampling
        if self.downsample is not None:
            x = self.downsample(x)
            y = self.downsample(y)
        return x, y  # Always return both updated tensors

class SwinTransformerV2Cross(nn.Module):
    """
    Swin Transformer V2 with cross-attention between two image inputs.
    This architecture builds two branches (layers1 and layers2) and fuses them in the final layer
    using cross-attention.
    """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        # Norm layers for residuals
        self.norm_res1 = nn.ModuleList()  # Shared norm layers for both branches
        # Split image into non-overlapping patches.
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None
        )
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        # Absolute position embedding.
        if self.ape:
            self.absolute_pos_embed1 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed1, std=.02)
            self.absolute_pos_embed2 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed2, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)
        # Stochastic depth decay rule.
        total_depth = 2 * sum(depths)  # Double the depth for two branches
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]
        # Build shared encoder layers (Siamese - same weights for both branches)
        self.layers1 = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # Determine Layer Type
            is_cross_layer = (i_layer == self.num_layers - 1)
            LayerType = CrossLayer if is_cross_layer else BasicLayer
            # Common arguments
            layer_args = dict(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                  patches_resolution[1] // (2 ** i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                pretrained_window_size=pretrained_window_sizes[i_layer]
            )
            self.layers1.append(LayerType(**layer_args))
            # Add norm layer for this stage's output
            self.norm_res1.append(norm_layer(int(embed_dim * 2 ** i_layer)))
        # Final normalization and pooling layers.
        self.norm = norm_layer(self.num_features)
        #self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.avgpool = nn.AdaptiveMaxPool1d(1)
        self.apply(self._init_weights)
        # Initialize residual post-norm (if the layer provides this method).
        for layer in self.layers1:
            if hasattr(layer, "_init_respostnorm"):
                layer._init_respostnorm()
    
    def _init_weights(self, m):
        """Initialize weights for Linear and LayerNorm modules."""
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}
    
    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"cpb_mlp", "logit_scale", "relative_position_bias_table"}
    
    def forward(self, x, y):
        # 
        x, y = self.patch_embed(x), self.patch_embed(y)
        
        if self.ape:
            x, y = x + self.absolute_pos_embed1, y + self.absolute_pos_embed2
        
        x, y = self.pos_drop(x), self.pos_drop(y)

        # Process stages and store residuals for your change detection decoder
        residuals_x, residuals_y = [], []
        
        # Execute BasicLayers (Stage 1 to N-1)
        for i, layer in enumerate(self.layers1[:-1]):
            # x_feat is the high-res residual, x is the downsampled input for next stage
            x_feat, x = layer(x)
            y_feat, y = layer(y)
            residuals_x.append(self.norm_res1[i](x_feat))
            residuals_y.append(self.norm_res1[i](y_feat))

        # Execute final CrossLayer (Stage N)
        # MLA helps handle the massive cross-correlation here efficiently
        x, y = self.layers1[-1](x, y)
        
        x, y = self.norm(x), self.norm(y)
        return x, y, residuals_x, residuals_y
