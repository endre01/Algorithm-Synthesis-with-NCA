import hydra
from omegaconf import DictConfig, OmegaConf
import os
import wandb
import logging
import torch


from model.recurrent_model import NCA2D, EmbeddedNCA2D
from model.losses import create_loss
from optim.scheduler import create_scheduler
from optim.optimizers import create_optimizer
from train.eval_core import group_accuracy, eval_model
from data.data_core import create_task, create_grid, create_embedding
from data.data_generation import GroupGenerator
import data.data_generation as data_gen
import data.data_loading as data_load
import train.curriculum as curriculum
from train.curriculum_custom import train_curriculum_custom



log = logging.getLogger(__name__)

@hydra.main(config_path="conf", config_name="config_main", version_base=None)
def main(cfg: DictConfig):

    print(OmegaConf.to_yaml(cfg))

    if cfg.train.log_wandb:
        wandb.init(                      
            project="Learning Algorithmic Tasks",
            name=f"run-{cfg.experiment_name}" if "experiment_name" in cfg else None,
            config=OmegaConf.to_container(cfg, resolve=True)
        )                              
                              
    os.makedirs(cfg.paths.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.paths.checkpoint_dir, "model.ckpt")

    # -------------------
    #  Setup device
    # -------------------
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")


    # -------------------
    #  Loss
    # -------------------
    if cfg.model.loss == "cross_entropy":
        out_to_embed = False
    elif cfg.model.loss == "mse":
        out_to_embed = True
    else:                  
        raise ValueError("No such loss defined!")

    if cfg.model.hidden_layer_type == "mha":
        embed = False
    else:
        embed = True

    # -------------------
    #  Data
    # -------------------
    group_generator = GroupGenerator(
                     task = cfg.data.task, 
                     base = cfg.data.base, 
                     grid = cfg.data.grid,
                     out_to_grid = cfg.data.out_to_grid,
                     h_pad_name = cfg.data.h_pad_name,
                     h_pad_args = cfg.data.h_pad_args, 
                     w_pad_name = cfg.data.w_pad_name,
                     w_pad_args = cfg.data.w_pad_args,
                     embedding = cfg.data.embedding,
                     embed_dim = cfg.data.embed_dim,
                     out_to_embed = out_to_embed)


    groups = group_generator.generate_train_groups(num_pairs=cfg.data.num_pairs, max_digits=cfg.data.max_digits, merge=cfg.data.merge_groups, embed=embed)

    train_loaders = data_load.create_loaders(groups, batch_size = cfg.train.batch_size, num_workers = cfg.train.num_workers)

    
    # -------------------
    #  Model
    # -------------------
    model = NCA2D(
            recurrent_state_channels=cfg.data.embed_dim, 
            hidden_channels=cfg.model.hidden_channels, 
            hidden_layers=cfg.model.hidden_layers,
            hidden_layer_type=cfg.model.hidden_layer_type, 
            hidden_layer_args=cfg.model.hidden_layer_args,
            task_base=cfg.data.base,
            readout=cfg.model.readout,
            kernel_size=cfg.model.kernel_size, 
            bias=cfg.model.bias,
            in_out_kernel_size=cfg.model.in_out_kernel_size,
            in_activation=cfg.model.in_activation,
            out_activation=cfg.model.out_activation,
            dropout_enabled=cfg.model.dropout_enabled,
            dropout_prob=cfg.model.dropout_prob,
            recurrent_steps_func=cfg.model.recurrent_steps_func,
            recurrent_steps_args=cfg.model.recurrent_steps_args,
            normalize_recurrent_state=cfg.model.normalize_recurrent_state).to(device)

    
    # wrapper for MHA option
    model = EmbeddedNCA2D(
            num_symbols=cfg.data.base+1, 
            nca_model=model,
            use_learned_embedding=not embed).to(device)




    # -------------------
    #  Optimizer & Loss
    # -------------------
    optimizer = create_optimizer(model, optimizer = cfg.optim.optimizer, args = cfg.optim.optimizer_args)

    # Create scheduler
    if cfg.train.scheduler_enabled:
        scheduler = create_scheduler(optimizer, name=cfg.optim.scheduler, args=cfg.optim.scheduler_args)
    else:
        scheduler = None

    # Define loss
    criterion = create_loss(cfg.model.loss, cfg.data.base, cfg.data.grid, cfg.data.num_central_rows, group_generator.custom_embed.embed_dict())



    # -------------------
    #  Train
    # -------------------
    if cfg.train.curriculum_enabled:
        if cfg.train.curriculum_type == "original":
            model = curriculum.train_curriculum_original(
                    model, 
                    optimizer, 
                    scheduler,
                    criterion, 
                    device,
                    train_loaders, 
                    ckpt_path, 
                    cfg) 
        elif cfg.train.curriculum_type == "custom":
            model = train_curriculum_custom(
                    model, 
                    optimizer, 
                    scheduler,
                    criterion, 
                    device,
                    group_generator,
                    embed, 
                    ckpt_path, 
                    cfg) 
        else:
            raise ValueError("No such curriculum defined!")
            
    else:
        model = curriculum.train_regular(
                model,
                optimizer,
                criterion,
                device,
                train_loaders,
                task = cfg.data.task,
                epochs = cfg.train.epochs,
                clip_grads = cfg.train.clip_grads,
                grid = cfg.data.grid,
                scheduler = scheduler,
                log_time = cfg.train.log_time,
                log_time_interval = cfg.train.log_time_interval,
                log_wandb = cfg.train.log_wandb)

    torch.cuda.empty_cache()


    if cfg.eval.eval_model:
        log.info("Evaluation Starts")

        eval_groups = group_generator.generate_eval_groups(num_pairs = cfg.eval.num_pairs, max_digits = cfg.eval.max_digits, min_digits = cfg.eval.min_digits, embed=embed)
        eval_loaders = data_load.create_loaders(eval_groups, batch_size = cfg.train.batch_size, num_workers = cfg.train.num_workers)

        with torch.no_grad(): 
            sample_ratios, symbol_ratios, _ = eval_model(model, eval_loaders, cfg.data.task, criterion, print_results=False)

        if cfg.eval.print:
            for key in sample_ratios.keys():
                log.info(f"Output Numbers with length: {key} -> Sample Accuracy: {sample_ratios[key]*100:.2f}% | Symbol Accuracy: {symbol_ratios[key]*100:.2f}%")





if __name__ == "__main__":
    main()