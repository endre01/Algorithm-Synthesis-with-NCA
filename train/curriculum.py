import random
import hydra
from omegaconf import DictConfig, OmegaConf

import time
import os
import torch
from torch import nn, optim
import numpy as np

import wandb
import logging


from optim.scheduler import create_scheduler
from optim.optimizers import create_optimizer
from train.eval_core import group_accuracy
import data.data_generation as data_gen
import data.data_loading as data_load


# ------------------------------------
# Train without curriculum
# ------------------------------------

def train_regular(
    model, 
    optimizer, 
    criterion, 
    device,
    loaders,
    task,
    epochs,
    clip_grads,
    grid,
    scheduler= None,
    log_time=True,
    log_time_interval=100,
    log_wandb= True):

    log = logging.getLogger(__name__)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_batches = 0

        time_start = time.time()

        for key, loader in loaders.items():   # each group

            inp_size = data_gen.decide_inp_size(key, task, grid)

            for inputs, targets in loader:       # batches 
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)

                outputs = model(inputs, inp_size)
                loss = criterion(outputs, targets, inp_size)
                loss.backward()

                # Optional clipping
                if clip_grads:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)


                optimizer.step()

                total_loss += loss.item()
                total_batches += 1

        
                if scheduler is not None:
                    scheduler.step()

                del inputs, targets, outputs, loss

        

        avg_loss = total_loss / total_batches
        current_lr = optimizer.param_groups[0]['lr']

        if log_time and (epoch+1) % log_time_interval == 0:
                log.info(f"Epoch: {epoch+1} | Time: {time.time() - time_start:.2f}s | Train Loss: {avg_loss:.2f}")

        if log_wandb:
            # Log to wandb
            wandb.log({
                "epoch": epoch,
                "train_loss": avg_loss,
                "lr": current_lr
            })

    if log_wandb:
        wandb.run.summary["final_loss"] = avg_loss
        wandb.finish()

    return model


# ------------------------------------
# Curriculum described in the original paper
# ------------------------------------

class Curriculum:
    def __init__(self, group_loaders, threshold=0.9, random_sample_prob=0.2):
        """
        Curriculum class for feeding training data described in the original NeuralGPU paper (Kaiser and Sutskever, 2016)
        
        -group_loaders: data loader for each group
        -threshold: model's performance threshold to move on to next group
        -metric_fn: metric of model's performance over specific group
        -random_sample_prob: at a given training iter, take a random batch from the current one with prob random_sample_prob
        -seq_accuracy: if True evaluate by accurately generated sequences, if not evaluate by accurately generated symbols

        Only used for this specific curriculum, see curriculum_custom.py for other curriculum designs 
                
        """

        self.group_loaders = group_loaders
        self.threshold = threshold
        self.random_sample_prob = random_sample_prob
        self.current_idx = 0
        self.loader_completed = False
        self.completed = False

        # Sort the loaders based on their keys 
        first_key = next(iter(group_loaders.keys()))
        if isinstance(first_key, tuple):
            self.groups = sorted(group_loaders.keys(), key=lambda g: max(g)) #keys are (i, j) tuples
        elif isinstance(first_key, int):
            self.groups = sorted(group_loaders.keys()) #keys are integers 
        else:
            raise ValueError(f"Unexpected key type: {type(first_key)}")

        # maintain iterators for all loaders so you can draw batches quickly
        self.iters = {g: iter(loader) for g, loader in group_loaders.items()}


    def current_group_key(self):
        return self.groups[self.current_idx]


    def current_loader(self):
        return self.group_loaders[self.current_group_key()]


    def initialize_loader(self):
        group = self.current_group_key()
        loader = self.current_loader()
        self.loader_completed = False
        self.iters[group] = iter(loader)


    def _next_batch(self, group, reset):
        """Get next batch from a group's loader, resetting iterator if exhausted."""
        try:
            return next(self.iters[group])
        except StopIteration:
            if reset:
                self.iters[group] = iter(self.group_loaders[group])
                return next(self.iters[group])
            else: 
                self.loader_completed = True
                return (None, None)


    def sample_random_idx(self):
        if len(self.groups) == 1:
            return 0

        if self.current_idx == 0:
            return 0
        
        random_idx = random.randint(0, self.current_idx - 1)
        #if random_idx == self.current_idx:
        #    random_idx = self.sample_random_idx()
        return random_idx
        

    def sample_batch(self):
        if random.random() < self.random_sample_prob:
            random_idx = self.sample_random_idx()
            random_group = self.groups[random_idx] 
            inp, out = self._next_batch(random_group, reset=True)
            return inp, out, random_group
        else:
            current_group = self.current_group_key()
            inp, out = self._next_batch(current_group, reset=False)
            return inp, out, current_group
            
            

    def maybe_advance(self, metric_value):
        if metric_value >= self.threshold:
            self.advance()
            return True

        return False

    def advance(self):
        self.current_idx += 1
            
        if self.current_idx >= len(self.groups):
            self.completed = True


def train_curriculum_original(
    model, 
    optimizer, 
    scheduler,
    criterion,
    device, 
    group_loaders,
    ckpt_path, 
    cfg):

    log = logging.getLogger(__name__)

    task = cfg.data.task #task name
    epochs_per_group = cfg.train.epochs 
    eval_epochs_interval = cfg.train.curriculum.eval_epochs_interval
    threshold = cfg.train.curriculum.threshold
    random_sample_prob = cfg.train.curriculum.random_sample_prob
    
    grid = cfg.data.grid
    clip_grads = cfg.train.clip_grads
    
    log_time = cfg.train.log_time
    log_time_interval = cfg.train.log_time_interval
    log_wandb = cfg.train.log_wandb

    curriculum = Curriculum(group_loaders, threshold, random_sample_prob)

    torch.save({"model_state": model.state_dict()}, ckpt_path) # saving the initial model for curriculum

    
    time_start = time.time()
    retry_count = 0

    while not curriculum.completed:
        log.info(f"Training on group {curriculum.groups[curriculum.current_idx]}")
        group_start = time.time()
        

        group_inp_size = data_gen.decide_inp_size(curriculum.current_group_key(), task, grid)
        



        for epoch in range(epochs_per_group):

            model.train()
            curriculum.initialize_loader()

            while not curriculum.loader_completed:
                inputs, targets, group_key = curriculum.sample_batch() # p prob current group, 1-p prob randomly sampled
                
                if inputs is None:
                    break

                inp_size = data_gen.decide_inp_size(group_key, task, grid) # changes if the batch is randomly sampled
                inputs, targets = inputs.to(device), targets.to(device)
                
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
                

            
            if (epoch+1) % eval_epochs_interval == 0:
                with torch.no_grad(): 
                    group_accuracy_results = group_accuracy(model, curriculum.current_loader(), criterion, group_inp_size)
                    metric = group_accuracy_results["sample_accuracy"]

                if curriculum.maybe_advance(metric):
                    log.info(f"epoch: {epoch+1} | accuracy: {metric*100:.2f}% | time to completion: {time.time() - group_start:.2f}")
                    log.info(f"-------")

                    torch.save({"model_state": model.state_dict()}, ckpt_path)
                    break

                if log_time and (epoch+1) % log_time_interval == 0:
                    log.info(f"epoch: {epoch+1} | accuracy: {metric*100:.2f}% | time: {time.time() - group_start:.2f}s ")

            
        if epoch == epochs_per_group -1:
            if retry_count < 3:
                retry_count += 1
                log.info("Couldn't reached the threshold, restarting the group")

                state = torch.load(ckpt_path)
                model.load_state_dict(state["model_state"])
                model = model.to(device)

                # reset optimizer with half of the previous learning rate
                optimizer = create_optimizer(model, optimizer = cfg.optim.optimizer, args = cfg.optim.optimizer_args)

                for g in optimizer.param_groups:
                    g["lr"] *= 0.5

                # reset scheduler
                if cfg.train.scheduler_enabled:
                    scheduler = create_scheduler(optimizer, name=cfg.optim.scheduler, args=cfg.optim.scheduler_args)
                else:
                    scheduler = None

            else:
                retry_count = 0
                curriculum.advance()
                log.info("Couldn't reached the threshold, moving to next group")
                log.info(f"-------")

                torch.save({"model_state": model.state_dict()}, ckpt_path)
            

    log.info(f"Training complete, time : {time.time() - time_start:.2f}s")  

    return model 





