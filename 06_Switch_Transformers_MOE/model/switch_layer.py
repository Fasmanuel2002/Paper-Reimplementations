import torch.nn as nn
import torch
import torch.nn.functional as F
from model.layers import MLP
import math

class SwitchFNN(nn.Module):
    def __init__(self, n_experts : int, capacity_factor : float,
                 alpha : float, n_embeddings: int, dimensionality_ff : int, dropout : float):
        super(SwitchFNN, self).__init__()
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor
        self.alpha = alpha
        self.router_expert = nn.Linear(n_embeddings, n_experts, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.mlp_experts = nn.ModuleList([MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=dropout) for _ in range(n_experts)])
    
    def forward(self, x: torch.Tensor):
        B, seq_len, d_model = x.shape
        
        tokens_per_batch = B * seq_len  
        
        expert_capacity = (tokens_per_batch / self.n_experts) * self.capacity_factor # Formula paper 2.2
        
        expert_capacity = math.ceil(expert_capacity) #Round it
        
        x = x.reshape(B * seq_len, d_model)
        
        probs, expert_id, gate = self.router(x)
        
        balanced_loss = self.load_balanced_loss(probs, expert_id)
        
        for e in self.mlp_experts:
            bolean_mask_expert = (e == expert_id)
            ...
        
        return x, balanced_loss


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
        
        
        
    