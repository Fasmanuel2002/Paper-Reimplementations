import torch.nn as nn
import torch
import torch.nn.functional as F
from model.layers import MLP
import math
from typing import Optional

class SwitchFNN(nn.Module):
    def __init__(self, n_experts : int,
                capacity_factor_train : float ,
                capacity_factor_val : float,
                alpha : float,
                n_embeddings: int,
                dimensionality_ff : int,
                expert_dropout : float):
        super(SwitchFNN, self).__init__()
        self.n_experts = n_experts
        self.capacity_factor_train = capacity_factor_train
        self.capacity_factor_val = capacity_factor_val
        self.alpha = alpha
        self.router_expert = nn.Linear(n_embeddings, n_experts, bias=False)
        self.mlp_experts = nn.ModuleList([MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=expert_dropout) for _ in range(n_experts)])
        
    def forward(self, x: torch.Tensor):
        x_dytpe = x.dtype
        B, seq_len, d_model = x.shape
        
        tokens_per_batch = B * seq_len  
        x = x.reshape(tokens_per_batch, d_model) #From (B, S, D) -> (S, D)
        
        if self.training:
            #Expert capacity for trainining
            expert_capacity = (tokens_per_batch / self.n_experts) * self.capacity_factor_train # Formula paper 2.2
        else:
            #Exper capacity for val and test
            expert_capacity = (tokens_per_batch / self.n_experts) * self.capacity_factor_val # Formula paper 2.2
        
        expert_capacity = math.ceil(expert_capacity) #Round it
        
        x = x.reshape(tokens_per_batch, d_model) #From (B, S, D) -> (S, D)
         
        probs, expert_id, expert_gate = self.router(x)
        
        aux_loss = self.load_balanced_loss(probs, expert_id)

        out = torch.zeros_like(x) #Making a matrix of zeros so its the output of every expert
        
        for index, expert in enumerate(self.mlp_experts):
            #The router experts in the frame
            mask_i = (expert_id == index)
            idx_i = torch.nonzero(mask_i, as_tuple=True)[0]
            idx_i = idx_i[:expert_capacity]
            if not idx_i.numel():
                continue 
            h_i = expert(x[idx_i]) #For only the tokens that the expert can see
            h_i = expert_gate[idx_i].unsqueeze(-1) * h_i
            out[idx_i] = h_i

        out = out.reshape(B, seq_len, d_model)
        out = out.to(x_dytpe)
        return out, aux_loss


            


    def router(self, x : torch.Tensor):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.router_expert(x.float()) #float 32
            probs = logits.softmax(dim=-1) #Softmax of the probabilities of the experts
            gate, expert_id = probs.max(dim=-1) # the highest probability of the expert and the expert_id
            return probs, expert_id, gate
            

    
    def load_balanced_loss(self, probs : torch.Tensor, experts_id : torch.Tensor):
        f = F.one_hot(experts_id, num_classes=self.n_experts).float().mean(dim=0) # f (where the tokens actually went)
        
        p = probs.mean(dim=0) # (average probability per expert)
        
        balance_loss = self.alpha * self.n_experts * torch.sum(f * p)
        
        return balance_loss
        
        
        
    