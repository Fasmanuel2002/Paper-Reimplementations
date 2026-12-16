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
                dropout : float,
                is_training : bool):
        super(SwitchFNN, self).__init__()
        self.n_experts = n_experts
        self.capacity_factor_train = capacity_factor_train
        self.capacity_factor_val = capacity_factor_val
        self.alpha = alpha
        self.is_training = is_training
        self.router_expert = nn.Linear(n_embeddings, n_experts, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.mlp_experts = nn.ModuleList([MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=dropout) for _ in range(n_experts)])
        
    def forward(self, x: torch.Tensor):
        B, seq_len, d_model = x.shape
        
        tokens_per_batch = B * seq_len  
        x = x.view(tokens_per_batch, d_model) #From (B, S, D) -> (S, D)
        
        if self.is_training:
            #Expert capacity for trainining
            expert_capacity = (tokens_per_batch / self.n_experts) * self.capacity_factor_train # Formula paper 2.2
        else:
            #Exper capacity for val and test
            expert_capacity = (tokens_per_batch / self.n_experts) * self.capacity_factor_val # Formula paper 2.2
        
        expert_capacity = math.ceil(expert_capacity) #Round it
        
        x = x.reshape(tokens_per_batch, d_model) #From (B, S, D) -> (S, D)
         
        probs, expert_id, expert_gate = self.router(x)
        
        aux_loss = self.load_balanced_loss(probs, expert_id)

        out = torch.zeros(x.shape) #Making a matrix of zeros so its the output of every expert
        
        for index, expert in enumerate(self.mlp_experts() - 1):
            #The router experts in the frame
            mask_i = (expert_id == index)
            idx_i = mask_i[index]


            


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
        
        
        
    