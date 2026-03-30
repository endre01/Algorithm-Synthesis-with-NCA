import torch
import torch.nn as nn
import torch.nn.functional as F


def create_loss(name :str, base: int, grid: str="2d", num_central_rows: int=1, embedding_dict: dict=None):
    """
    Function for creating a loss
    
    """

    name = name.lower()

    if name == "cross_entropy":
        return CELoss2D(base, grid, num_central_rows)

    elif name == "mse":
        return MSELoss2D(base, grid, num_central_rows, embedding_dict)

    else: 
        raise ValueError(f"Unknown loss: {name}")




class CELoss2D(nn.Module):
    """
    Loss for sequence prediction from 2D grid model outputs.

    """

    def __init__(self, base, grid="2d", num_central_rows=1):
        """
        Args:
            base (int): number of digit classes (the base)
        """
        super().__init__()
        self.name = "cross_entropy"
        self.num_classes = base + 1 # equals to C
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        self.base = base
        self.grid = grid
        self.num_central_rows = num_central_rows
        self.embedding_dict = None
        

        if self.grid == "2dHristo":
            self.buffer = self.num_central_rows - 1
        else:
            self.buffer = 0

    

    def forward(self, outputs, targets, inp_size):
        """
        Args:
            outputs : [B, C, H, W] model output (either embeddings or logits)
            targets : [B, n] or [B, H, W] integer labels (0..base)
            inp_size: int

            in CE, there is a readout layer at the end of the network that results C = num_classes = base + 1 
        """
        


        # --- Case 1: target is sequence-shaped [B, n]
        if targets.ndim == 2:
            B, C, H, W = outputs.shape
            w = (W-inp_size)//2

            h = (H - self.num_central_rows)//2

            target_row = h + self.buffer

            target_size = targets.shape[1]
        
            # Extract the central strip
            center = outputs[:, :, target_row, w+inp_size-target_size:w+inp_size]  # [B, C, n]
            logits = center.permute(0, 2, 1)  # [B, n, C]
        

        # --- Case 2: target is full 2D map [B, H, W]
        else: 
            logits = outputs.permute(0, 2, 3, 1) # [B, H, W, C]


        target_flat = targets.reshape(-1)  # [B*n] or [B*H*W]


        logits = logits.reshape(-1, self.num_classes)  # [B*n, C] or [B*H*W, C]

        # Ensure shapes match before loss
        if logits.shape[0] != target_flat.shape[0]:
            raise ValueError(
                f"Shape mismatch: outputs {outputs.shape} vs targets {targets.shape}"
            )

        # Compute per-digit loss
        loss_vec = self.criterion(logits, target_flat)
        loss = loss_vec.mean()

        return loss




class MSELoss2D(nn.Module):

    def __init__(self, base, grid="2d", num_central_rows=1, embedding_dict=None):
        """
        Args:
            base (int): number of digit classes (the base)            
        """
        super().__init__()
        self.name = "mse"
        self.base = base
        self.grid = grid
        self.num_central_rows = num_central_rows
        self.embedding_dict = embedding_dict # for storage

        self.criterion = nn.MSELoss(reduction='none')

        if self.grid == "2dHristo":
            self.buffer = self.num_central_rows - 1
        else:
            self.buffer = 0


    def forward(self, outputs, targets, inp_size):
        """
        Args:
            outputs : [B, C, H, W] model output (float)
            targets : [B, C, n] or [B, C, H, W]
            inp_size: int
        """
        

        # --- Case 1: target is sequence-shaped [B, C, n]
        if targets.ndim == 3:
            B, C, H, W = outputs.shape
            w = (W-inp_size)//2

            h = (H - self.num_central_rows)//2

            target_row = h + self.buffer


            target_size = targets.shape[2]
            
            # Extract patch from outputs → [B, C, n]
            outputs = outputs[:, :, target_row, w+inp_size-target_size:w+inp_size]

        # --- Case 2: target is full 2D map [B, C, H, W]
        # (no slicing needed)

        # Ensure shapes match before loss
        if outputs.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch: outputs {outputs.shape} vs targets {targets.shape}"
            )

        # Compute MSE (elementwise)
        loss_map = self.criterion(outputs, targets)

        # Mean over all dimensions
        loss = loss_map.mean()

        return loss






