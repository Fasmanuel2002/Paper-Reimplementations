import os
import random
import numpy as np
import torch

from tokenizer.hugging_face_tokenizer_wrapper import HFTokenizerWrapper
from dataset.dataset import C4SpanCorruptionDataset
from model.T5 import T5_Transformer
from utils.train_val_test_fn import train_function, validation_function, make_scheduler
from utils.early_stopping import EarlyStopping
import yaml
from dataset.dataloaders import create_dataloaders
from torch.utils.tensorboard import SummaryWriter


def main():
    with open("config/globalconfig.yaml", "r") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    #Initialize the tokenizer wrapper
    tokenizer_wrapper = HFTokenizerWrapper(path="tokenizer/tokenizer.json")  

    #Initialize the datasets
    seq_len = config["model"]["sequence_length"]
    train_dataset = C4SpanCorruptionDataset("data/train.bin", tokenizer_wrapper.sentinel_ids, tokenizer_wrapper.eos_id, seq_len=seq_len, eval_mode=False)
    val_dataset = C4SpanCorruptionDataset("data/val.bin", tokenizer_wrapper.sentinel_ids, tokenizer_wrapper.eos_id, seq_len=seq_len, eval_mode=True)
    test_dataset = C4SpanCorruptionDataset("data/test.bin", tokenizer_wrapper.sentinel_ids, tokenizer_wrapper.eos_id, seq_len=seq_len, eval_mode=True)

    #Create dataloaders
    train_loader, val_loader, _ = create_dataloaders(train_dataset, val_dataset, test_dataset, tokenizer_wrapper.pad_id, num_workers=config["training"]["num_workers"], batch_size=config["training"]["batch_size"])


    learning_rate = config["training"]["learning_rate"]

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("GPU is available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Model of GPU:", torch.cuda.get_device_name(0))
        # Activate TensorFloat-32 for A100 accelerate matrix multiplications
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
    #Initialize the model
    t5_moe_model = T5_Transformer(
        vocab_size=tokenizer_wrapper.vocab_size,
        num_embeddings=config["model"]["num_embeddings"],
        sequence_length=seq_len,
        num_heads=config["model"]["n_heads"],
        n_layers=config["model"]["n_layers"],
        dimensionality_ff=config["model"]["dimensionality_ff"],
        dropout=config["model"]["dropout"],
        init_scale=config["model"]["init_scale"],
        n_experts=config["model"]["num_experts"],
        capacity_factor_train=config["model"]["capacity_factor"],
        capacity_factor_val=config["model"]["evaluation_capacity_factor"],
        alpha=config["model"]["auxiliary_loss_alpha"],
        is_MOE=True).to(device=device)
    
    optimizer = torch.optim.AdamW(t5_moe_model.parameters(), lr=learning_rate, weight_decay=config["training"]["weight_decay"])
    
    os.makedirs("checkpoints", exist_ok=True)
    early_stopping = EarlyStopping(patience=config["training"]["patience"],path="checkpoints/t5_moe_4e.pt", mode="min",verbose=True)

    
    #All the steps
    max_steps = config["training"]["max_steps"]
    warm_up_steps = config["training"]["warmup_steps"]
    eval_steps = config["training"]["eval_every"]

    
    lr_scheduler = make_scheduler(optimizer=optimizer, warmup_steps=warm_up_steps, max_steps=max_steps)
    tensor_board_writer = SummaryWriter(log_dir=f"runs/t5_moe")
    
    for round_idx in range(max_steps // eval_steps):
        train_loss, train_perplexity, aux_loss =  train_function(t5_moe_model, train_loader, optimizer, lr_scheduler, eval_steps, device)

        val_loss, val_perplexity = validation_function(t5_moe_model, val_loader, device)

        step = (round_idx + 1) * eval_steps
        print(f"step {step} | train loss {train_loss:.4f} | aux loss {aux_loss:.4f}  | train ppl {train_perplexity:.2f} "
              f"| val loss {val_loss:.4f} | val ppl {val_perplexity:.2f} | neg log ppl {-val_loss:.4f}")

        early_stopping(val_loss, t5_moe_model)
        tensor_board_writer.add_scalars("Loss", {
                    "Train": train_loss,
                    "Val": val_loss
                    }, step)

        tensor_board_writer.add_scalar("Aux_loss", aux_loss, step)

        tensor_board_writer.add_scalars("perplexity", {
                            "Train": train_perplexity,
                            "Val": val_perplexity
                            }, step)
                
        if early_stopping.early_stop:
            print("Finished because of the early Stopping")
            break
    tensor_board_writer.close()
if __name__ == "__main__":
    main()