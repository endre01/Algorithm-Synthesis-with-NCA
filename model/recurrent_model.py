import itertools
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from utils.utils import create_function
from model.recurrent_units import DCGRULayer2D, PatchMHA2D


class NCA2D(nn.Module):
    """
    Defines the recurrent model

    -adds dropout layer if used
    -adds enc and dec layers (1x1 convs) if embedding dim (m) is not equal to hidden dim (m')
    -creates the recurrent unit with desired number of layers
    -adds a linear readout layer if CE loss is used


    Mechanism:
    -Grid is the state s of size H x W x m
    -s is mapped by enc to hidden state h of size H x W x m'
    -model applied D layers of updates (not changing any size or depth) to h, resulting hidden state is h' of size H x W x m' 
    -h' is mapped by dec to state s' of size H x W x m
    -same s -> s' update applied t(n) times where n is input size
    -if CE is used, then the last state is mapped to logits using a readout layer

    """




    def __init__(self, 
        recurrent_state_channels, 
        hidden_channels, 
        hidden_layers,
        hidden_layer_type, 
        hidden_layer_args,
        task_base,
        readout = True,
        kernel_size=3, 
        bias=True,
        in_out_kernel_size = 1,
        in_activation="relu",
        out_activation=None,
        dropout_enabled=False,
        dropout_prob=0.0,
        recurrent_steps_func="linear",
        recurrent_steps_args=None,
        normalize_recurrent_state=True):

        super().__init__()

        self.recurrent_state_channels = recurrent_state_channels

        self.hidden_channels = hidden_channels
        self.hidden_layers = hidden_layers
        self.hidden_layer_type = hidden_layer_type
        self.hidden_layer_args = hidden_layer_args

        self.readout = readout 
        self.task_base = task_base

        self.kernel_size = kernel_size
        self.bias = bias

        self.io_kernel_size = in_out_kernel_size
        self.in_activation = in_activation
        self.out_activation = out_activation

        # to decide number recurrent steps based on input/output len
        if recurrent_steps_args is None:
            self.recurrent_steps_func = create_function(recurrent_steps_func)
        else: 
            self.recurrent_steps_func = create_function(recurrent_steps_func, **recurrent_steps_args)

        # normalizing the embedding vectors to 1
        self.normalize_recurrent_state = normalize_recurrent_state

        self.dropout_enabled = dropout_enabled
        self.dropout_prob = dropout_prob

        if self.dropout_enabled:
            self.dropout = nn.Dropout(dropout_prob)
        else:
            self.dropout = nn.Identity()
        
        # if m' != m (hidden layer dimension different than embedding dimension) add converter layers 
        if self.recurrent_state_channels == self.hidden_channels:
            self.in_conv_act = nn.Identity()
            self.out_conv_act = nn.Identity()
        else: 
            in_conv = nn.Conv2d(in_channels=self.recurrent_state_channels, 
                                out_channels=self.hidden_channels, 
                                kernel_size=self.io_kernel_size, 
                                padding=self.io_kernel_size//2, 
                                bias=self.bias)
            in_act = self.create_layer(self.in_activation)
            self.in_conv_act = nn.Sequential(in_conv, in_act, self.dropout)

            out_conv = nn.Conv2d(in_channels=self.hidden_channels, 
                                 out_channels=self.recurrent_state_channels, 
                                 kernel_size=self.io_kernel_size, 
                                 padding=self.io_kernel_size//2, 
                                 bias=self.bias)
            out_act = self.create_layer(self.out_activation)
            self.out_conv_act = nn.Sequential(out_conv, out_act, self.dropout)


        # recurrent units
        units = []
        for unit in range(self.hidden_layers):
            layer = self.create_layer(self.hidden_layer_type, self.hidden_layer_args)
            
            #if unit == self.hidden_layers - 1 and self.hidden_layer_type == "convact": #remove the last activation and dropout
            #    layer = layer[0]
            
            units.append(layer)
            
        self.units = nn.ModuleList(units)


        # readout layer for Cross Entropy loss, number of classes are assumed to be base+1
        if self.readout:
            self.readout_layer = nn.Conv2d(in_channels = self.recurrent_state_channels, out_channels = self.task_base + 1, kernel_size = 1)
        else: 
            self.readout_layer = nn.Identity()


    def step(self, s):
        """
        A single recurrent step
        """
        h = self.in_conv_act(s)

        for unit in self.units:
            h = unit(h)

        s = self.out_conv_act(h)

        if self.normalize_recurrent_state:
            s = F.normalize(s, p=2, dim=1)

        return s


    def forward(self, s0, inp_size):

        num_recurrent_steps = self.recurrent_steps_func(inp_size)
        s = s0
        for _ in range(num_recurrent_steps):
            s = self.step(s)

            # during inference
            if not self.training:
                s = s.detach()

        out = self.readout_layer(s)
        return out

    
    def create_layer(self, layer_type, layer_args=None):
        """
        Factory for creating layers by layer_type.
        Example:
            layer = create_layer("cgru")
            layer = create_layer("conv", in_channels=32, out_channels=64, kernel_size=3)
        """
        if layer_type is None:
            return nn.Identity()

        layer_type = layer_type.lower()
        if layer_type == "cgru":
            return DCGRULayer2D(hidden_channels=self.hidden_channels,
                                gate_kernel_size=self.kernel_size,
                                dropout_enabled=self.dropout_enabled,
                                dropout_prob=self.dropout_prob, 
                                diagonal_gates=layer_args["diagonal_gates"], 
                                sigmoid_cond=layer_args["sigmoid_cond"],
                                tanh_cond=layer_args["tanh_cond"])
            
        elif layer_type == "convact":
            conv = nn.Conv2d(in_channels=self.hidden_channels, 
                             out_channels=self.hidden_channels, 
                             kernel_size=self.kernel_size, 
                             padding=self.kernel_size//2, 
                             bias=self.bias)
            act = self.create_layer(layer_args["activation"])
            return nn.Sequential(conv, act, self.dropout)

        elif layer_type == "patchmha":
            return PatchMHA2D(
                hidden_channels=self.hidden_channels,
                num_heads=layer_args["num_heads"],
                dropout_enabled=self.dropout_enabled,
                dropout_prob=self.dropout_prob,
                use_position_bias=layer_args["use_position_bias"],
                use_residual=layer_args["use_residual"] 
            )

        elif layer_type == "relu":
            return nn.ReLU(inplace=True)

        elif layer_type == "silu":
            return nn.SiLU(inplace=True)
        
        else:
            return nn.Identity()




class EmbeddedNCA2D(nn.Module):
    """
    Wrapper around NCA2D that converts symbol IDs to learned dense embeddings.
    if use_learned_embedding = False (which was set to false by default when cgru or conv layers are used) it just contains the NCA2D model
        use_learned_embedding = True for MHA layer 
    
    Flow:
        -Symbol IDs [B, H, W]   
        -Embedding layer: [B, H, W] → [B, H, W, embed_dim]
        -Reshape: [B, embed_dim, H, W]
        -NCA2D (with attention/conv/cgru)
        -Output logits [B, num_symbols, H, W]
    """
    
    def __init__(self, 
                 num_symbols,
                 nca_model,
                 use_learned_embedding=True):
        """
        Args:
            num_symbols: Number of symbols (e.g., 3 for binary addition)
            nca_model: Your NCA2D instance (already initialized)
            use_learned_embedding: If True, learn dense embeddings. 
                                   If False, use one-hot encoding.
        """
        super().__init__()
        
        self.num_symbols = num_symbols
        self.nca = nca_model
        self.use_learned_embedding = use_learned_embedding
        
        if use_learned_embedding:
            # Learned dense embedding
            self.symbol_embed = nn.Embedding(
                num_embeddings=num_symbols,
                embedding_dim=self.nca.recurrent_state_channels
            )
        
            
    
    def symbols_to_embeddings(self, symbol_ids):
        """
        Convert symbol IDs to embeddings.
        
        Args:
            symbol_ids: [B, H, W] - integer symbol IDs (0, 1, 2, ...)
        
        Returns:
            embeddings: [B, recurrent_state_channels, H, W]
        """
        B, H, W = symbol_ids.shape
        
        
        # Embed symbols
        embeddings = self.symbol_embed(symbol_ids)  # [B, H, W, recurrent_state_channels]
        embeddings = embeddings.permute(0, 3, 1, 2)  # [B, recurrent_state_channels, H, W]
    
        
        return embeddings
    
    def forward(self, input, inp_size):
        """
        Args:
            symbol_ids: [B, H, W] - integer symbol IDs or [B, C, H, W] 
            inp_size: input length for recurrent steps
        
        Returns:
            logits: [B, num_symbols, H, W] - output logits
        """
        # Convert symbols to embeddings
        if self.use_learned_embedding:
            s0 = self.symbols_to_embeddings(input)  # [B, recurrent_state_channels, H, W]
        else:
            s0 = input
        
        # Run NCA
        out = self.nca(s0, inp_size)  # [B, num_symbols, H, W]
        
        return out