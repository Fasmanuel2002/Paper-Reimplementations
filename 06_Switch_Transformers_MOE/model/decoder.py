
from torch import nn
import torch
import torch.nn.functional as F
from model.layers import MultiHeadAttention, MLP
from model.switch_layer import SwitchFNN

class Decoder(nn.Module):
    """
    Decoder transformer from attention is all you need
    """
    def __init__(self, 
                num_embeddings : int,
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
        self.positional_encoding = nn.Embedding(num_embeddings=sequence_length, embedding_dim=num_embeddings)
        self.decoder_blocks = nn.ModuleList([DecoderBlock(n_embeddings=num_embeddings,
                                                        number_heads=num_heads,
                                                        dimensionality_ff=dimensionality_ff,
                                                        dropout=dropout,
                                                        n_experts=n_experts,
                                                        capacity_factor_train=capacity_factor_train,
                                                        capacity_factor_val=capacity_factor_val,
                                                        alpha=alpha,
                                                        is_MOE_layers=(is_MOE and index % 2 != 0)) for index in range(n_layers)])
        
        self.final_norm = nn.RMSNorm(num_embeddings)

    def forward(self, idx : torch.Tensor, encoder_mask : torch.Tensor, causal_mask : torch.Tensor, enc_hidden_states : torch.Tensor):
        B, T = idx.shape
        tokens_embeddings = self.token_embedding_table(idx)
        total_aux_loss = 0.0 

        positional_embeddings = self.positional_encoding(torch.arange(T, device=idx.device))
        x = tokens_embeddings + positional_embeddings

        attention_weights = None
        for decoder_block in self.decoder_blocks:
            x, aux_loss, attention_weights = decoder_block(x, encoder_mask, causal_mask, enc_hidden_states)
            total_aux_loss = total_aux_loss + aux_loss     

        x = self.final_norm(x)
        return x, total_aux_loss, attention_weights


class DecoderBlock(nn.Module):
    """
        DecoderBlock transformer from attention is all you need
    """
    def __init__(self, n_embeddings : int,
                number_heads : int,
                dimensionality_ff : int,
                dropout : float,
                n_experts : int = 4,
                capacity_factor_train : float = 1.25,
                capacity_factor_val : float = 2.0,
                alpha : float = 0.01,
                is_MOE_layers : bool = False) -> None:
        super().__init__()
        head_size = n_embeddings // number_heads
        assert n_embeddings % number_heads == 0, f"The number of embeddings: {n_embeddings}, must be divisionable for the number of heads {number_heads}"
        self.is_MOE_layers = is_MOE_layers
        
        #First Block Masked Multi-Head Attention of the Decoder
        self.self_attention = MultiHeadAttention(num_heads=number_heads, head_size=head_size, n_embeddings=n_embeddings, dropout=dropout)
        self.ln1 = nn.RMSNorm(n_embeddings)
        
        #Second Block Cross Multi-Head Attention of the Decoder
        self.cross_attention = MultiHeadAttention(num_heads=number_heads, head_size=head_size, n_embeddings=n_embeddings, dropout=dropout)
        self.ln2 = nn.RMSNorm(n_embeddings)

        #Third Block MLP
        if is_MOE_layers:
            self.fnn = SwitchFNN(n_experts=n_experts, capacity_factor_train=capacity_factor_train, capacity_factor_val=capacity_factor_val, alpha=alpha if alpha is not None else 0.01, n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, expert_dropout=dropout)
        else:
            self.fnn = MLP(n_embeddings=n_embeddings, dimensionality_ff=dimensionality_ff, dropout=dropout)
                
        self.ln3 = nn.RMSNorm(n_embeddings)


        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x : torch.Tensor, encoder_mask : torch.Tensor, causal_mask : torch.Tensor, enc_hidden_states : torch.Tensor):
        aux_loss = 0.0
        #First Block Masked Multi-Head Attention of the Decoder
        head = self.ln1(x)
        self_attention, _ = self.self_attention(head, head, causal_mask)
        x = x + self_attention
        
        #Second Block Cross Multi-Head Attention of the Decoder
        head2 = self.ln2(x)
        casual_self_attention, attention_weights = self.cross_attention(head2, enc_hidden_states, encoder_mask)
        x = x + casual_self_attention

        #Third Block MLP
        head3 = self.ln3(x)
        if self.is_MOE_layers:
            output, aux_loss = self.fnn(head3)
            x = x + output
        else:
            x = x + self.fnn(head3)

        return x,aux_loss, attention_weights