import torch

from model.metrics import batch_accuracy
from data.data_generation import decide_inp_size




def group_accuracy(model, loader, criterion, inp_size, return_predictions=False, return_symbol_errors=False):
    
    """
    criterion:
        -defined in models.losses
        -contains: name, grid (name), num_central_rows, embedding_dict, buffer
    """

    model.eval()
    device = next(model.parameters()).device 

    total_correct_symbols = 0
    total_symbols = 0
    total_correct_samples = 0
    total_samples = 0

    
    loss_type = criterion.name
    num_central_rows = criterion.num_central_rows
    embedding_dict = criterion.embedding_dict

    if return_symbol_errors:
        total_symbol_errors = torch.zeros(inp_size, dtype=torch.int64)
    else:
        total_symbol_errors = None
    
    total_predictions = []

    for inputs ,targets in loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            outputs = model(inputs, inp_size)

        targets = targets.cpu()
        outputs = outputs.cpu()

        batch_accuracy_results = batch_accuracy(outputs, targets, loss_type, inp_size, num_central_rows, embedding_dict, return_predictions, return_symbol_errors)
        correct_symbols = batch_accuracy_results["correct_symbols"] 
        num_symbols = batch_accuracy_results["num_symbols"]
        correct_samples = batch_accuracy_results["correct_samples"] 
        num_samples = batch_accuracy_results["num_samples"] 
        predictions = batch_accuracy_results["predictions"] 
        symbol_errors = batch_accuracy_results["symbol_errors"] # Only when targets are 1D


        total_correct_symbols += correct_symbols
        total_symbols += num_symbols
        total_correct_samples += correct_samples
        total_samples += num_samples

        if return_symbol_errors:
            total_symbol_errors += symbol_errors

        if return_predictions:
            total_predictions.append(predictions)

        del inputs, targets, outputs
    
    
    if return_predictions:
        total_predictions = torch.cat(total_predictions, dim=0)

    results = {
        "sample_accuracy": total_correct_samples / total_samples,
        "symbol_accuracy": total_correct_symbols / total_symbols,
        "predictions": total_predictions,
        "symbol_errors": total_symbol_errors
    }

    return results




def eval_model(model, loaders, task, criterion, return_symbol_errors=False, print_results=True):


    sample_ratios, symbol_ratios = {}, {}

    if return_symbol_errors:
        all_symbol_errors = torch.zeros(0, dtype=torch.int64)
    else:
        all_symbol_errors = None
    
    for key, loader in loaders.items():

        inp_size = decide_inp_size(key, task, criterion.grid)

        group_accuracy_results= group_accuracy(model, loader, criterion, inp_size, return_symbol_errors=return_symbol_errors) 
        

        sample_ratios[key] = group_accuracy_results["sample_accuracy"]
        symbol_ratios[key] = group_accuracy_results["symbol_accuracy"]
        
        if return_symbol_errors:
            symbol_errors = group_accuracy_results["symbol_errors"]
            
            A = len(all_symbol_errors)
            L = len(symbol_errors)

            if A < L:
                all_symbol_errors = torch.cat([all_symbol_errors, torch.zeros(L - A, dtype=torch.int64)], dim=0)

            all_symbol_errors += symbol_errors

        if print_results:
            print(f"Output Numbers with length: {key} -> Sample Accuracy: {sample_ratios[key]*100:.2f}% | Symbol Accuracy: {symbol_ratios[key]*100:.2f}%")

    torch.cuda.empty_cache()

    return sample_ratios, symbol_ratios, all_symbol_errors
