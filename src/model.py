
import torch
import torch.nn as nn
import math



def img_to_patch(img, patch_size=16):
    # img: (B, C, H, W)  e.g. (B=16, 3, 128, 128)
    B, C, H, W = img.shape
    h = H // patch_size    
    w = W // patch_size   

    # split H into (h, patch_size) and W into (w, patch_size)
    x = img.reshape(B, C, h, patch_size, w, patch_size)    # (B, C, h, p, w, p)

    # bring the patch grid first, then the pixels inside the patch, then channels
    x = x.permute(0, 2, 4, 3, 5, 1)                        # (B, h, w, p, p, C)

    # flatten: grid -> sequence of patches, pixels -> one vector per patch
    x = x.reshape(B, h * w, patch_size * patch_size * C)   # (B, 64, 768)
    return x
    




class PatchEmbedding(nn.Module):
    
    def __init__(self, img_size=128, patch_size=16, in_channels=3, dim=192):
        super().__init__()

        # 1. store patch_size 
        self.patch_size = patch_size

        # 2. number of patches: (128 // 16)^2 = 64
        self.n_patches = (img_size // patch_size) ** 2

        # 3. size of one flattened patch: 3 * 16 * 16 = 768
        patch_dim = in_channels * patch_size * patch_size

        # 4. linear projection: 768 -> dim (192)
        self.linear = nn.Linear(patch_dim, dim)

    def forward(self, x):
        # x: (B, 3, 128, 128)

        # 5. cut into flattened patches
        x = img_to_patch(x, self.patch_size)   # (B, 64, 768)

        # 6. project every patch to a dim-sized token
        x = self.linear(x)                                            # (B, 64, 192)

        return x





def scaled_dot_product(q, k, v):
    # q, k, v: (B, heads, N, head_dim)
    head_dim = q.shape[-1]

    scores = q @ k.transpose(-2, -1)          # (B, heads, N, N)  similarity between all tokens
    scores = scores / math.sqrt(head_dim)     # scaling to keep values stable
    attn = torch.softmax(scores, dim=-1)      # (B, heads, N, N)  each row sums to 1

    out = attn @ v                            # (B, heads, N, head_dim)  weighted mix of values
    return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, dim=192, n_heads=3):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads        # 192 / 3 = 64

        self.q_linear = nn.Linear(dim, dim)
        self.k_linear = nn.Linear(dim, dim)
        self.v_linear = nn.Linear(dim, dim)
        self.out_linear = nn.Linear(dim, dim)

        self.last_attn = None                 # kept to visualize attention maps later

    def forward(self, x):
        # x: (B, N, dim)   N = number of tokens
        B, N, D = x.shape

        # 1. compute Q, K, V
        q = self.q_linear(x)                  # (B, N, dim)
        k = self.k_linear(x)
        v = self.v_linear(x)

        # 2. split into heads: (B, N, dim) -> (B, N, heads, head_dim) -> (B, heads, N, head_dim)
        q = q.reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. attention for each head
        out, attn = scaled_dot_product(q, k, v)   # out: (B, heads, N, head_dim)
        self.last_attn = attn.detach()

        # 4. merge heads back: (B, heads, N, head_dim) -> (B, N, heads, head_dim) -> (B, N, dim)
        out = out.transpose(1, 2).reshape(B, N, D)

        # 5. final projection
        out = self.out_linear(out)            # (B, N, dim)
        return out

class FeedForward(nn.Module):
    def __init__(self, dim=192, hidden_dim=768, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(dim, hidden_dim)    # 192 -> 768 (expand)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(hidden_dim, dim)    # 768 -> 192 (back to dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, dim)
        x = self.linear1(x)       # (B, N, 768)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)       # (B, N, 192)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim=192, n_heads=3, hidden_dim=768, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, hidden_dim, dropout)

    def forward(self, x):
        # x: (B, N, dim)

        # 1. attention part: norm -> attention -> add the input back (residual)
        x = x + self.attn(self.norm1(x))      # (B, N, dim)

        # 2. feed-forward part: norm -> MLP -> add the input back (residual)
        x = x + self.ff(self.norm2(x))        # (B, N, dim)

        return x
class ViT(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_channels=3, n_classes=4,
                 dim=192, depth=6, n_heads=3, hidden_dim=768, dropout=0.0):
        super().__init__()

        # 1. patches -> tokens
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, dim)
        n_patches = self.patch_embed.n_patches                        # 64

        # 2. CLS token: one learned vector, added at the start of every sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))         # (1, 1, 192)

        # 3. position embedding: one learned vector per position (64 patches + 1 CLS)
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_patches + 1, dim))   # (1, 65, 192)

        # small random init (std 0.02, like in the paper)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # 4. stack of transformer blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(TransformerBlock(dim, n_heads, hidden_dim, dropout))

        # 5. final norm + classification head
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)                         # 192 -> 4

    def forward(self, x):
        # x: (B, 3, 128, 128)
        B = x.shape[0]

        # 1. patches -> tokens
        x = self.patch_embed(x)                          # (B, 64, 192)

        # 2. add the CLS token at the start
        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, 192)  same token for every image
        x = torch.cat([cls, x], dim=1)                   # (B, 65, 192)

        # 3. add position information
        x = x + self.pos_embedding                       # (B, 65, 192)

        # 4. transformer blocks
        for block in self.blocks:
            x = block(x)                                 # (B, 65, 192)

        # 5. take the CLS token (index 0) and classify
        x = self.norm(x)
        cls_out = x[:, 0]                                # (B, 192)
        logits = self.head(cls_out)                      # (B, 4)
        return logits
