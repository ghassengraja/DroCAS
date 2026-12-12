import torch
import torch.nn as nn
import math

from .SwinV2Cross2_siam_scat import SwinTransformerV2Cross
from .Decoder import DecoderTransformer

# ChangeFormerV6 type class
class SwinModel(nn.Module):

    def __init__(self, input_nc=3, output_nc=1, decoder_softmax=False, embed_dim=96):
        super(SwinModel, self).__init__()
        #Transformer Encoder
        self.embedding_dim = embed_dim
        self.embed_dims = [embed_dim * (2**i) for i in range(4)]
        self.depths     = [2, 2, 6, 2] 
        self.drop_rate = 0.1
        self.attn_drop = 0.1
        self.drop_path_rate = 0.1 

        self.Tenc_x2    = SwinTransformerV2Cross(
            img_size=256, patch_size=4, embed_dim=embed_dim,
            depths=self.depths, num_heads=[3,6,12,24],
            window_size=16
        )
        
        #Transformer Decoder
        self.TDec_x2   = DecoderTransformer(in_channels=self.embed_dims, embedding_dim=self.embedding_dim, output_nc=output_nc, feature_strides=[4, 8, 16, 32])

    def forward(self, x1, x2):
        # Encoder returns x, y (stage 3), residuals_x (stage 0-2), residuals_y (stage 0-2)
        x_out, y_out, residuals_x, residuals_y = self.Tenc_x2(x1, x2)
        
        # Combine to get full feature lists
        flattened_fx1 = residuals_x + [x_out]
        flattened_fx2 = residuals_y + [y_out]
        
        fx1 = []
        fx2 = []
        
        # Reshape from (B, L, C) to (B, C, H, W)
        for x in flattened_fx1:
            B, L, C = x.shape
            S = int(math.sqrt(L))
            fx1.append(x.transpose(1, 2).view(B, C, S, S))
            
        for y in flattened_fx2:
            B, L, C = y.shape
            S = int(math.sqrt(L))
            fx2.append(y.transpose(1, 2).view(B, C, S, S))

        cp = self.TDec_x2(fx1, fx2)

        return cp
