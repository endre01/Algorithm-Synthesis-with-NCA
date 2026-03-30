import random
import hydra
from omegaconf import DictConfig, OmegaConf

import time
import os
from pydantic.functional_validators import ModelAfterValidatorWithoutInfo
import torch
from torch import nn, optim
import numpy as np

import wandb
import logging
import copy


from optim.scheduler import create_scheduler
from optim.optimizers import create_optimizer
from train.eval_core import group_accuracy
import data.data_generation as data_gen
import data.data_loading as data_load


# ------------------------------------
# Custom curriculum
# ------------------------------------

def train_curriculum_custom(
    model, 
    optimizer, 
    scheduler,
    criterion,
    device, 
    group_generator,
    embed,
    ckpt_path,
    cfg):


    """
    Custom curriculum design. 
    For each level l, it samples a training data with maximum input size l
    Specifically:
        -for each 1 <= i, j <= l, it samples num_pairs (N) amount of data with input lengths i, j
        -creates a dataset of groups by merging them based on the grid and task (desribed in data_generation)
        -trains the model for this group certain amount of iteration
        -checks  if the model achieves traininig accuracy for that level over a threshold
        -if accuracy > threshold achieved, the model moves to next level l+1
        -if not, it retries this level starting from the initial model condition (unsuccesful attempt discarded) 
        -if it wont be able to succeed in 3 more trials, it moves to next level l+1 with best model seen during this level l
        -after finalizing the last level (M), model continues to train over newly generated samples from that level untill reaching the max iteration limit

    Details:
        -at each level, model trains over the whole group, the accuracy checked at each eval_epoch_interval
        -each level, there is a max iteration limit, if reached without accuracy > threshold, model retries the current level
        -at each level, lr and scheduler are resetted, optimizer continues from the previous level
        -for level retry, the first retry uses the same lr before, after that each retry halves the learning rate

    """



    log = logging.getLogger(__name__)

    task = cfg.data.task
    max_level = cfg.data.max_digits #M
    grid = cfg.data.grid

    eval_epoch_interval = cfg.train.curriculum.eval_epoch_interval
    threshold = cfg.train.curriculum.threshold
    max_level_iters = cfg.train.curriculum.max_level_iters
    max_iters = cfg.train.curriculum.max_iters
    min_level = cfg.train.curriculum.min_level
    
    epochs = cfg.train.epochs
    clip_grads = cfg.train.clip_grads
    
    iters = 0
    time_start = time.time()
    max_level_reached = False

    

    #save initial model for future use
    torch.save({"model_state": model.state_dict(), 
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "iters": iters}, ckpt_path)


    for level in range(min_level, max_level+1): # level

        level_complete = False
        level_inp_size = data_gen.decide_inp_size((level, level), task, grid) # (level, level) is the largest input size
        level_iters = 0

        level_start = time.time()

        retry_count = 0

        level_groups = group_generator.generate_train_groups(num_pairs=cfg.data.num_pairs, max_digits=level, merge=True, embed=embed)
        level_loaders = data_load.create_loaders(level_groups, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)

        num_samples, num_batches = data_load.data_size(level_loaders)

        #reset scheduler and learning rate for the next level
        for g in optimizer.param_groups:
            g["lr"] = cfg.optim.optimizer_args.lr

        # reset scheduler 
        if cfg.train.scheduler_enabled:
            scheduler = create_scheduler(optimizer, name=cfg.optim.scheduler, args=cfg.optim.scheduler_args)
        else:
            scheduler = None

        log.info(f"level: {level} | lr: {optimizer.param_groups[0]['lr']:.4f} | generated samples: {num_samples} | batches: {num_batches} | total time: {time.time() - time_start:.2f}s \n")

        level_best_accuracy = 0

        while not level_complete:
    
            for _ in range(eval_epoch_interval):
                model.train()
                #total_loss = 0.0
                #total_batches = 0

                time_start = time.time()

                for key, loader in level_loaders.items():   # each group

                    inp_size = data_gen.decide_inp_size(key, task, grid)

                    for inputs, targets in loader:       # batches 
                        #inputs, targets = inputs.to(device), targets.to(device)
                        inputs= inputs.to(device)
                        targets = targets.to(device)
                        optimizer.zero_grad(set_to_none=True)

                        outputs = model(inputs, inp_size)
                        loss = criterion(outputs, targets, inp_size)
                        loss.backward()

                        # Optional clipping
                        if clip_grads:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                        optimizer.step()
                
                        if scheduler is not None:
                            scheduler.step()

                        del inputs, targets, outputs, loss

                        iters += 1
                        level_iters += 1

                

            # calculate accuracy
            with torch.no_grad(): 
                group_accuracy_results = group_accuracy(model, level_loaders[level_inp_size], criterion, level_inp_size)
                accuracy = group_accuracy_results["sample_accuracy"]

            # complete training if iteration limit exceeded
            if iters >= max_iters:

                log.info(f"level: {level} | accuracy: {accuracy*100:.2f}% | lr: {optimizer.param_groups[0]['lr']:.4f} | time to completion: {time.time() - time_start:.2f}s | iteration : {iters}/{max_iters}")
                log.info(f"Iteration limit reached, total time : {time.time() - time_start:.2f}s")  
                
                if accuracy >= threshold:    
                    torch.save({"model_state": model.state_dict(), 
                                "optimizer_state": optimizer.state_dict(),
                                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                                "iters": iters}, ckpt_path)
                    
                else:
                    state = torch.load(ckpt_path)
                    model.load_state_dict(state["model_state"])
                    model = model.to(device)
                    
                return model

            # move to next level 
            if accuracy >= threshold:
                
                torch.save({"model_state": model.state_dict(), 
                            "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                            "iters": iters}, ckpt_path)
                log.info(f"level: {level} | accuracy: {accuracy*100:.2f}% | lr: {optimizer.param_groups[0]['lr']:.4f} | time to completion: {time.time() - level_start:.2f}s | iteration : {iters}/{max_iters}")
                log.info(f"-------")

                level_best_accuracy = 0 #for the next level
                
                if level < max_level:
                    level_complete = True
                         
                else:
                    if not max_level_reached:
                        max_level_reached = True
                        log.info(f"All levels are completed, continue training until iteration limit reached")
                    #log.info(f"level: {level} | accuracy: {accuracy*100:.2f}% | time: {time.time() - level_start:.2f}s | iteration : {iters}/{max_iters}")
                    log.info(f"Generating new data for last level...")
                    level_groups = group_generator.generate_train_groups(num_pairs=cfg.data.num_pairs, max_digits=level, merge=True, embed=embed)
                    level_loaders = data_load.create_loaders(level_groups, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)
                    level_iters=0
                    

                    #reset scheduler and learning rate 
                    for g in optimizer.param_groups:
                        g["lr"] = cfg.optim.optimizer_args.lr * 0.1 # change the parameters for continuing over the same level (finetuning)
                    
                    # reset scheduler 
                    if cfg.train.scheduler_enabled:
                        
                        # change the parameters for continuing over the same level (finetuning)
                        scheduler_args = OmegaConf.to_container(cfg.optim.scheduler_args, resolve=True)
                        scheduler_args["eta_min"] *= 0.5

                        scheduler = create_scheduler(
                            optimizer,
                            name=cfg.optim.scheduler,
                            args=scheduler_args,
                        )

                    else:
                        scheduler = None

            # retry current level
            else:
                if accuracy > level_best_accuracy:
                    current_level_best_state = {
                    'model_state': copy.deepcopy(model.state_dict()),
                    'optimizer_state': copy.deepcopy(optimizer.state_dict()),
                    'accuracy': accuracy,
                    'level': level}
                    level_best_accuracy = accuracy

                log.info(f"level: {level} | accuracy: {accuracy*100:.2f}% | lr: {optimizer.param_groups[0]['lr']:.4f} | time: {time.time() - level_start:.2f}s")

                # retry level
                if level_iters >= min(max_level_iters, num_batches*eval_epoch_interval*10):
                    if retry_count < 3: # restart level
                        log.info("Couldn't reached the threshold, restarting the level")

                        retry_count += 1
                        iters -= level_iters
                        level_iters = 0

                        # reset model to the previous checkpoint
                        state = torch.load(ckpt_path)
                        model.load_state_dict(state["model_state"])
                        model = model.to(device)

                        # reset optimizer to the previous checkpoint
                        optimizer.load_state_dict(state["optimizer_state"])
                        for g in optimizer.param_groups:
                            g["lr"] = cfg.optim.optimizer_args.lr * (0.5**(retry_count-1)) # halve the (initial) learning rate after the 1st retry
  
                        # reset scheduler 
                        if cfg.train.scheduler_enabled:
                            scheduler = create_scheduler(optimizer, name=cfg.optim.scheduler, args=cfg.optim.scheduler_args)
                        else:
                            scheduler = None
                        

                        
                    else:
                        log.info("Couldn't reached the threshold, moving to next level")
                        log.info(f"-------")

                        

                        if level < max_level: #move to the next level
                            level_complete = True

                            if level_best_accuracy >= 0.9: 
                                # choose the best model of this level even if it failed to reach the threshold
                                model.load_state_dict(current_level_best_state["model_state"]).to(device)
                                optimizer.load_state_dict(current_level_best_state["optimizer_state"])
                                

                                torch.save({"model_state": model.state_dict(), 
                                    "optimizer_state": optimizer.state_dict(),
                                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                                    "iters": iters}, ckpt_path)
                            else:
                                # choose the model at the end of the previous level
                                state = torch.load(ckpt_path)
                                model.load_state_dict(state["model_state"]).to(device)
                                optimizer.load_state_dict(state["optimizer_state"])
                
                        else: #level=max_level: continue training untill max iteration limit reached
                            # reset model to the previous checkpoint
                            state = torch.load(ckpt_path)
                            model.load_state_dict(state["model_state"]).to(device)
                            optimizer.load_state_dict(state["optimizer_state"])

                            # reduce lr for finetuning
                            for g in optimizer.param_groups:
                                g["lr"] = cfg.optim.optimizer_args.lr * 0.1
    
                            # reset scheduler for finetuning  
                            if cfg.train.scheduler_enabled:  
                                # change the parameters for continuing over the same level (finetuning)
                                scheduler_args = OmegaConf.to_container(cfg.optim.scheduler_args, resolve=True)
                                scheduler_args["eta_min"] *= 0.5

                                scheduler = create_scheduler(optimizer, name=cfg.optim.scheduler, args=scheduler_args)
                            else: 
                                scheduler = None

                        level_best_accuracy = 0 #for next level
                                

    
    
    
    log.info(f"Training completed, total time : {time.time() - time_start:.2f}s")  

    return model 




