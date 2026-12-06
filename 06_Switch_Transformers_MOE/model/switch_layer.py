import torch.nn as nn
import torch
import torch.nn.functional as F
from model.layers import MLP

class SwitchFNN(nn.Module):
    def __init__(self, n_experts : int, capacity_factor : float,
                 alpha : float, n_embeddings: int, dimensionality_ff : int, dropout : float, device : str):
        super(SwitchFNN, self).__init__()
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor
        self.alpha = alpha
        self.router_expert = nn.Linear(n_embeddings, n_experts, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.device = device
        self.mlp_experts = nn.ModuleList([MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=dropout) for _ in range(n_experts)])
    
    def forward(self, x):

        return x


    def router(self, x : torch.Tensor):
        with torch.autocast(device_type=self.device, enabled=False):
            logits = self.router_expert(x.float()) #float 32
            probs = logits.softmax(dim=-1) #Softmax of the probabilities of the experts
            gate, expert_id = probs.max(dim=-1) # the highest probability of the expert and the expert_id
            return probs, expert_id, gate
            

    
    def load_balanced_loss(self, probs : torch.Tensor, experts_id : torch.Tensor):
        f = F.one_hot(experts_id, num_classes=self.n_experts).float().mean(dim=0) # f (where the tokens actually went)
        
        p = probs.mean(dim=0) # (average probability per expert)
        
        balance_loss = self.alpha * self.n_experts * torch.sum(f * p)
        
        return balance_loss
        
        
        
    