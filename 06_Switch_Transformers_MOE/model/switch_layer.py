import torch.nn as nn
import torch
import torch.nn.functional as F

class SwitchFNN(nn.Module):
    def __init__(self, n_embeddings: int, dimensionality_ff : int, dropout : float):
        super(SwitchFNN, self).__init__()
    

    def forward(self, x):

        return x


    def router(self, x, capacity_factor : float = 0.1):
        ...
    
    def load_balanced_loss(self, router_logits : torch.Tensor, n_experts : int, capacity_factor : float):
        probs = router_logits.float().softmax(dim=-1)
        
        experts_ids = probs.argmax(dim=-1)
        
        f = F.one_hot(experts_ids, num_classes=n_experts).float().mean(dim=0) # f (where the tokens actually went)
        
        p = probs.mean(dim=0) # (average probability per expert)
        
        balance_loss = capacity_factor * n_experts * torch.sum(f * p)
        
        return balance_loss
        
        
        
    