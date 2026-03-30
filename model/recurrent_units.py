import torch
import torch.nn.functional as F
from torch import nn



class DCGRULayer2D(nn.Module):
    """
    DCGRU Layer for 2D grid
    Each cell attends to its 3x3 neighborhood and outputs an updated embedding.
    
    Optional:
    - Diagonal Gates
    - Hard Nonlinearities
    """
    def __init__(self, 
                 hidden_channels=64, 
                 gate_kernel_size=3, 
                 dropout_enabled=False,
                 dropout_prob=0.0,
                 diagonal_gates=False, 
                 sigmoid_cond=None,
                 tanh_cond=None):
                
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gate_kernel_size = gate_kernel_size
        
        self.diagonal_gates = diagonal_gates

        self.sigmoid_cond = sigmoid_cond
        self.tanh_cond = tanh_cond
        self.dropout_enabled = dropout_enabled

        # Three conv gates (reset, candidate, gate)
        padding = gate_kernel_size // 2
        self.gru_r = nn.Conv2d(hidden_channels, hidden_channels, gate_kernel_size, padding=padding, bias=True)
        self.gru_c = nn.Conv2d(hidden_channels, hidden_channels, gate_kernel_size, padding=padding, bias=True)
        self.gru_g = nn.Conv2d(hidden_channels, hidden_channels, gate_kernel_size, padding=padding, bias=True)

        # Configure dropout, diagonal gates, hard activations
        if self.dropout_enabled:
            self.dropout = nn.Dropout(dropout_prob)
        else:
            self.dropout = nn.Identity()
        
        if self.diagonal_gates:
            self.shift_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=hidden_channels, bias=False)
            with torch.no_grad():
                self.shift_conv.weight.copy_(self.build_shift_kernel_2d(hidden_channels))
            self.shift_conv.weight.requires_grad = False
        else:
            self.shift_conv= nn.Identity()


        if self.sigmoid_cond == "hard":
            self.sigmoid = self.hard_sigmoid
        elif self.sigmoid_cond == "clipped":
            self.sigmoid = self.clipped_sigmoid
        else:
            self.sigmoid = torch.sigmoid

        if self.tanh_cond == "hard":
            self.tanh = self.hard_tanh
        elif self.tanh_cond == "clipped":
            self.tanh = self.clipped_tanh
        else:
            self.tanh = torch.tanh
        
        
    def build_shift_kernel_2d(self, hidden_channels):
        """
        Create a [C_out, 1, 3, 3] tensor for depthwise Conv2d,
        assigning groups of channels to 8 directions + stay.
        
        """
        
        directions = [
            [[1,0,0],[0,0,0],[0,0,0]],  # up-left
            [[0,1,0],[0,0,0],[0,0,0]],  # up
            [[0,0,1],[0,0,0],[0,0,0]],  # up-right
            [[0,0,0],[1,0,0],[0,0,0]],  # left
            [[0,0,0],[0,1,0],[0,0,0]],  # center (stay)
            [[0,0,0],[0,0,1],[0,0,0]],  # right
            [[0,0,0],[0,0,0],[1,0,0]],  # down-left
            [[0,0,0],[0,0,0],[0,1,0]],  # down
            [[0,0,0],[0,0,0],[0,0,1]],  # down-right
        ]

        n_dir = len(directions)
        per_dir = hidden_channels // n_dir
        remainder = hidden_channels - per_dir * n_dir

        base = []
        for i, k in enumerate(directions):
            count = per_dir + (1 if i < remainder else 0)
            base += [k] * count

        base = torch.tensor(base, dtype=torch.float32)  # [C, 3, 3]
        return base.unsqueeze(1)  # [C, 1, 3, 3]

    @staticmethod
    def hard_sigmoid(x):
        return torch.clamp(((x + 1.)/2.), 0., 1.)

    @staticmethod
    def hard_tanh(x):
        return torch.clamp(x, -1., 1.)

    @staticmethod
    def clipped_sigmoid(x):
        s = torch.sigmoid(x)
        return torch.clamp(1.2 * s - 0.1, 0., 1.)

    @staticmethod
    def clipped_tanh(x):
        s = torch.tanh(x)
        return torch.clamp(1.2 * s, -1., 1.)

    def conv_linear(self, x, conv_layer, bias_start=0.0):
        """Apply conv and add a constant bias start like TF GRU initialization."""
        out = conv_layer(x)
        if bias_start != 0.0:
            out = out + bias_start
        return out


    def forward(self, x):
        """
        x: (B, C, H, W)
        returns next_mem with same shape
        """
        
        x_shifted = self.shift_conv(x)


        # reset gate
        r_pre = self.conv_linear(x, self.gru_r, bias_start=0.5)
        r = self.sigmoid(r_pre)

        # candidate
        c_pre = self.conv_linear(r * x, self.gru_c, bias_start=0.0)
        cand = self.tanh(c_pre)
        cand = self.dropout(cand)

        # gate
        g_pre = self.conv_linear(x, self.gru_g, bias_start=0.7)
        g = self.sigmoid(g_pre)

        # combine shifted and candidate
        x_next = g * x_shifted + (1.0 - g) * cand
        return x_next


class PatchMHA2D(nn.Module):
    """
    Multi-head attention operating on 3x3 patches.
    Each cell attends to its 3x3 neighborhood and outputs an updated embedding.
    
    Uses:
    - Factorized approach: operates on dense embeddings (not one-hot)
    - Relative position bias: learnable bias for each of 9 positions in 3x3 patch
    - Center-only queries: only the center cell queries its neighbors
    """
    
    def __init__(self, 
                 hidden_channels=64, 
                 num_heads=4,
                 dropout_enabled=False,
                 dropout_prob=0.0,
                 use_position_bias=True,
                 use_residual=True):
        super().__init__()
        
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.use_position_bias = use_position_bias
        self.use_residual = use_residual
        
        assert hidden_channels % num_heads == 0, \
            f"hidden_channels ({hidden_channels}) must be divisible by num_heads ({num_heads})"
        
        # Q, K, V projections
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        
        # Relative position bias for 9 positions in 3x3 patch
        # Position indices (flattened):
        #   0 1 2
        #   3 4 5
        #   6 7 8
        if use_position_bias:
            self.rel_pos_bias = nn.Parameter(torch.zeros(num_heads, 9))
        else:
            self.register_buffer('rel_pos_bias', torch.zeros(num_heads, 9))
        
        # Output projection
        self.out_proj = nn.Linear(hidden_channels, hidden_channels)
        
        # Dropout
        if dropout_enabled:
            self.dropout = nn.Dropout(dropout_prob)
            self.attn_dropout = nn.Dropout(dropout_prob)
        else:
            self.dropout = nn.Identity()
            self.attn_dropout = nn.Identity()
    
    def extract_patches(self, x):
        """
        Extract 3x3 patches around each position.
        
        Args:
            x: [B, C, H, W]
        
        Returns:
            patches: [B, H, W, 9, C] - for each position, its 3x3 neighborhood (flattened)
        """
        B, C, H, W = x.shape
        
        # Pad the input to handle boundaries
        x_padded = F.pad(x, (1, 1, 1, 1), mode='constant', value=0)  # [B, C, H+2, W+2]
        
        # Extract patches using unfold
        # unfold(dimension, size, step)
        patches = x_padded.unfold(2, 3, 1).unfold(3, 3, 1)  # [B, C, H, W, 3, 3]
        
        # Reshape to [B, H, W, 9, C]
        patches = patches.permute(0, 2, 3, 4, 5, 1)  # [B, H, W, 3, 3, C]
        patches = patches.reshape(B, H, W, 9, C)
        
        return patches
    
    def forward(self, x):
        """
        Apply attention over 3x3 patches.
        
        Args:
            x: [B, C, H, W] - input grid of embeddings
        
        Returns:
            x_next: [B, C, H, W] - updated grid of embeddings
        """
        B, C, H, W = x.shape
        
        # Extract 3x3 patches for each position
        patches = self.extract_patches(x)  # [B, H, W, 9, C]
        
        # Reshape for batch processing: treat each spatial position as a separate batch item
        patches_flat = patches.reshape(B * H * W, 9, C)  # [B*H*W, 9, C]
        
        # Project to Q, K, V
        q = self.q_proj(patches_flat)  # [B*H*W, 9, C]
        k = self.k_proj(patches_flat)  # [B*H*W, 9, C]
        v = self.v_proj(patches_flat)  # [B*H*W, 9, C]
        
        # Reshape for multi-head attention
        # [B*H*W, 9, C] -> [B*H*W, 9, num_heads, head_dim] -> [B*H*W, num_heads, 9, head_dim]
        q = q.view(B * H * W, 9, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * H * W, 9, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * H * W, 9, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Extract center query only (position 4 in flattened 3x3 patch)
        q_center = q[:, :, 4:5, :]  # [B*H*W, num_heads, 1, head_dim]
        
        # Compute attention scores
        attn_scores = (q_center @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # [B*H*W, num_heads, 1, 9]
        
        # Add relative position bias
        if self.use_position_bias:
            # rel_pos_bias: [num_heads, 9]
            # Reshape to broadcast: [1, num_heads, 1, 9]
            attn_scores = attn_scores + self.rel_pos_bias.unsqueeze(0).unsqueeze(2)
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B*H*W, num_heads, 1, 9]
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        out = (attn_weights @ v).squeeze(2)  # [B*H*W, num_heads, head_dim]
        
        # Concatenate heads
        out = out.reshape(B * H * W, C)  # [B*H*W, C]
        
        # Output projection
        out = self.out_proj(out)
        out = self.dropout(out)
        
        # Reshape back to spatial grid
        out = out.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]

        if self.use_residual:
            out = out + x
        
        return out
