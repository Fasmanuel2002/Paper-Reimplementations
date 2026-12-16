


from typing import Optional

from torch import nn
import torch
import torch.nn.functional as F
from model.layers import MultiHeadAttention, MLP
from model.switch_layer import SwitchFNN

class Encoder(nn.Module):
    """
    Encoder transformer from attention is all you need
    """
    def __init__(self, num_embeddings : int,
                sequence_length : int,
                num_heads : int,
                n_layers : int,
                dimensionality_ff : int,
                token_embedding_table : nn.Embedding,
                dropout : float,
                n_experts : int = 4,
                capacity_factor_train : float = 1.25,
                capacity_factor_val : float = 2.0,
                alpha : float = 0.01,
                is_MOE : bool = False) -> None:
        
        super().__init__()
        self.token_embedding_table = token_embedding_table
        self.positional_encoding = nn.Embedding(num_embeddings=sequence_length, embedding_dim=num_embeddings) #The positional Encoding
        
        self.encoder_blocks = nn.ModuleList([EncoderBlock(n_embeddings=num_embeddings,
                                                        num_heads=num_heads,
                                                        dimensionality_ff=dimensionality_ff,
                                                        dropout=dropout,
                                                        n_experts=n_experts,
                                                        capacity_factor_train=capacity_factor_train,
                                                        capacity_factor_val=capacity_factor_val,
                                                        alpha=alpha,
                                                        is_MOE_layers=(is_MOE and index % 2 != 0))for index in range(n_layers)])
        self.final_norm = nn.RMSNorm(num_embeddings)
        
    def forward(self, idx : torch.Tensor, attention_mask : torch.Tensor, return_attention : bool = False):
        B, T = idx.shape #idx and targes are both (B,T) tensor of integers
        tokens_embeddings = self.token_embedding_table(idx)
        positional_embeddings = self.positional_encoding(torch.arange(T, device=idx.device))
        x = tokens_embeddings + positional_embeddings
        all_attention_weights = []
        total_aux_loss = 0.0 
        
        if return_attention:
        
            for encoder_block in self.encoder_blocks:
                x, aux_loss, attention_weights = encoder_block(x, attention_mask)
                total_aux_loss = total_aux_loss + aux_loss      
                all_attention_weights.append(attention_weights)

            attention_stack = torch.stack(all_attention_weights, dim=1)
            x = self.final_norm(x)
            return x, total_aux_loss, attention_stack

        else:
            for encoder_block in self.encoder_blocks:
                x, aux_loss, attention_weights = encoder_block(x, attention_mask) 
                total_aux_loss = total_aux_loss + aux_loss
            
            x = self.final_norm(x)
            return x, total_aux_loss
        
       

class EncoderBlock(nn.Module):
    def __init__(self, 
                n_embeddings : int,
                num_heads : int,
                dimensionality_ff : int,
                dropout : float,
                n_experts : int = 4,
                capacity_factor_train : float = 1.25,
                capacity_factor_val : float = 2.0,
                alpha : float = 0.01,
                is_MOE_layers : bool = False) -> None:
        super().__init__()
        head_size = n_embeddings // num_heads
        assert n_embeddings % num_heads == 0, f"The dimensionality of the model: {n_embeddings}, must be divisionable for the number of heads {num_heads}"
        self.is_MOE_layers = is_MOE_layers
        self.multi_head_attention = MultiHeadAttention(
            num_heads=num_heads,
            head_size=head_size,
            n_embeddings=n_embeddings,
            dropout=dropout)
        
        if is_MOE_layers:
            self.fnn = SwitchFNN(n_experts=n_experts, capacity_factor_train=capacity_factor_train, capacity_factor_val=capacity_factor_val, alpha=alpha if alpha is not None else 0.01, n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, expert_dropout=dropout)
        else:
            self.fnn = MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=dropout)
        
        self.ln1 = nn.RMSNorm(n_embeddings)
        self.ln2 = nn.RMSNorm(n_embeddings)

    def forward(self, x : torch.Tensor, attention_mask : torch.Tensor):
        aux_loss = 0.0

        head = self.ln1(x)
        mha, attention_weights = self.multi_head_attention(head,head, attention_mask)
        x = x + mha #Residual COnnection + MHA
        if self.is_MOE_layers:
            output, aux_loss = self.fnn(self.ln2(x))
            x += x + output
        else:
            x = x + self.fnn(self.ln2(x))
        return x, aux_loss, attention_weights
        
