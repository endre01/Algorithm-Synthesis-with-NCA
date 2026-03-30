import torch
                                                                                        
def batch_accuracy(outputs, 
                   targets, 
                   loss_type, 
                   inp_size, 
                   num_central_rows=1, 
                   embedding_dict=None, 
                   return_predictions=False, 
                   return_symbol_errors=False):
    """ 
    outputs:
        MSE mode: [B, C, H, W]
        CE mode:  [B, C, H, W] where C = number of classes 
        
    targets:
        MSE mode: [B, C, n] or [B, C, H, W]
        CE mode:  [B, n] or [B, H ,W] (class IDs)  where n = output size 
              
    embedding_dict:
        Required in MSE mode.
        
    """

    B, C, H, W = outputs.shape

    w = (W - inp_size)//2
    h = (H - num_central_rows)//2

    target_row = h + num_central_rows - 1   # buffer = num_central_rows - 1 for 2dHristo Grid; 0 ow

    target_size = H*W   # initial value, changes to n if targets are strips rather than grids

    # ------------------- CASE 1: CE MODE ------------------- #
    if loss_type == "cross_entropy":
        
        # compare the output strip
        if targets.ndim == 2: # [B, n]
            target_size = targets.shape[1] # n of [B, n]
            outputs = outputs[:, :, target_row, w - target_size + inp_size : w + inp_size]  # [B, C, n]

        # if not -> compare whole grid
        output_symbols = outputs.argmax(dim=1)  # [B, n] or [B, H, W]
        target_symbols = targets                # [B, n] or [B, H, W]

    
    # ------------------- CASE 2: MSE MODE ------------------- #
    elif loss_type == "mse":

        if embedding_dict is None:
            raise ValueError("embedding_dict is required for MSE accuracy")

        # Convert embedding dict → matrix
        symbols = sorted(embedding_dict.keys()) # canonical order
        sym = torch.tensor(symbols, device=outputs.device)
        E = torch.stack([embedding_dict[s] for s in symbols], dim=0)
        E = E.to(outputs.device) # [num_symbols, C]
        
        # compare the output strip
        if targets.ndim == 3: # [B, C, n]
            target_size = targets.shape[2] # n of [B, C, n]
            outputs = outputs[:, :, target_row, w - target_size + inp_size : w + inp_size] # [B, C, n]

            # Move channel to last dim -> [B, n, C]
            pred_flat = outputs.permute(0, 2, 1).reshape(-1, C)    # [B*n, C]
            target_flat = targets.permute(0, 2, 1).reshape(-1, C)  # [B*n, C]

            # Compute distances to all embeddings
            dists = torch.cdist(pred_flat, E)     # [B*n, num_symbols]
            idx = dists.argmin(dim=1)             # [B*n] 

            # True symbol IDs:
            tdists = torch.cdist(target_flat, E)   # [B*n, num_symbols]
            idx_t = tdists.argmin(dim=1)           # [B*n] 

            # Convert to symbols
            output_symbols = sym[idx].reshape(B, target_size)
            target_symbols = sym[idx_t].reshape(B, target_size)



        # compare the whole grid
        else: 
            # Move channel to last dim -> [B, H, W, C]
            pred_flat = outputs.permute(0, 2, 3, 1).reshape(-1, C)    # [B*H*W, C]
            target_flat = targets.permute(0, 2, 3, 1).reshape(-1, C)

            # Compute distances to all embeddings
            dists = torch.cdist(pred_flat, E)     # [B*H*W, num_symbols]
            idx = dists.argmin(dim=1)             # [B*H*W]

            # True symbol IDs:
            tdists = torch.cdist(target_flat, E)  # [B*H*W, num_symbols]
            idx_t = tdists.argmin(dim=1)          # [B*H*W]

            # Conver to symbols
            output_symbols = sym[idx].reshape(B, H, W)
            target_symbols = sym[idx_t].reshape(B, H, W)

    else:
        raise ValueError("No such metric is defined!")


    # ------------------- METRICS ------------------- #
    # Symbol-level accuracy
    digit_matches = (output_symbols == target_symbols)   # [B, n] or [B, H, W]
    correct_symbols = digit_matches.sum().item()
    num_symbols = B * target_size

    # Sample-level accuracy: all inp_size matches
    sample_matches = digit_matches.view(digit_matches.shape[0], -1).all(dim=1)             # [B]
    correct_samples = sample_matches.sum().item()
    num_samples = B

    if digit_matches.ndim == 2 and return_symbol_errors:
        symbol_errors = (~digit_matches).sum(dim=0) # [n] each element is the number of errors for the corresponding digit
    else:
        symbol_errors = None

    if return_predictions:
        predictions = output_symbols # [B, n] or [B, H, W]
    else:
        predictions = None

    results = {
        "correct_symbols": correct_symbols,
        "num_symbols": num_symbols,
        "correct_samples": correct_samples,
        "num_samples": num_samples,
        "predictions": predictions,
        "symbol_errors": symbol_errors 
    }

    return results



    