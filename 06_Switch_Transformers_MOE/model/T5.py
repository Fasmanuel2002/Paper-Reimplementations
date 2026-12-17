from torch import nn
import torch
import torch.nn.functional as F
from model.encoder import Encoder
from model.decoder import Decoder
import math


class T5_Transformer(nn.Module):
    """
    Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)
    """
    def __init__(self,vocab_size : int,
                num_embeddings : int,
                sequence_length : int,
                num_heads : int,
                n_layers : int,
                dimensionality_ff : int,
                dropout : float,
                init_scale : float = 0.1,
                n_experts : int = 4,
                capacity_factor_train : float = 1.25,
                capacity_factor_val : float = 2.0,
                alpha : float = 0.01,
                is_MOE : bool = False) -> None:
        
        super().__init__()
        self.sequence_length = sequence_length
        self.init_scale = init_scale
        self.token_embedding_table = nn.Embedding(num_embeddings=vocab_size, embedding_dim=num_embeddings) #The embedding table
        self.encoder = Encoder(num_embeddings=num_embeddings,
                            sequence_length=sequence_length,
                            num_heads=num_heads,
                            n_layers=n_layers,
                            dimensionality_ff=dimensionality_ff,
                            token_embedding_table=self.token_embedding_table,
                            dropout=dropout,
                            n_experts=n_experts,
                            capacity_factor_train=capacity_factor_train,
                            capacity_factor_val=capacity_factor_val,
                            alpha=alpha,
                            is_MOE=is_MOE)
        
        self.decoder = Decoder(num_embeddings=num_embeddings,
                            sequence_length=sequence_length,
                            num_heads=num_heads,
                            n_layers=n_layers,
                            dimensionality_ff=dimensionality_ff,
                            token_embedding_table=self.token_embedding_table,
                            dropout=dropout,
                            n_experts=n_experts,
                            capacity_factor_train=capacity_factor_train,
                            capacity_factor_val=capacity_factor_val,
                            alpha=alpha,
                            is_MOE=is_MOE)
        
        self.lm_head = nn.Linear(num_embeddings, vocab_size, bias=False)
        self.tril: torch.Tensor
        self.register_buffer('tril', torch.tril(torch.ones(sequence_length, sequence_length)))

        self.apply(self._init_weights)

        self.lm_head.weight = self.token_embedding_table.weight #Weight tying between the embedding table and the lm_head the same tensor object
        assert self.lm_head.weight is self.token_embedding_table.weight, "The lm_head and the token_embedding_table must be the same tensor object"
    
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            self.switch_init_(module, s=self.init_scale)
        
        elif isinstance(module, nn.Embedding):
             nn.init.normal_(module.weight, mean=0.0, std=0.02) #Gaussian initialization of the weights
        
    def switch_init_(self, linear : nn.Linear, s : float = 0.1 ):
        fan_in = linear.weight.shape[1] #The fan in (out_features, in_features)
        std = math.sqrt(s / fan_in)
        nn.init.trunc_normal_(linear.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
        if linear.bias is not None:
            nn.init.zeros_(linear.bias)
        
        
    def forward(self, input_ids : torch.Tensor, attention_mask : torch.Tensor , decoder_input_ids : torch.Tensor, labels=None):
        B, T_dec  = decoder_input_ids.shape
        enc_mask = attention_mask.unsqueeze(1)
        
        x, encoder_aux_loss = self.encoder(input_ids, enc_mask)
        causal_mask = self.tril[:T_dec, :T_dec]
        x, decoder_aux_loss ,attention_weights = self.decoder(decoder_input_ids, enc_mask, causal_mask, x)
        
        logits = self.lm_head(x)

        if labels is None:
            cross_entropy_loss = None
            total_loss = None
            aux_loss = None
        else:
            B,T,C = logits.shape
            cross_entropy_loss = F.cross_entropy(logits.view(B*T,C), target=labels.view(B*T), ignore_index=-100)
            total_loss = cross_entropy_loss + encoder_aux_loss + decoder_aux_loss #The general loss, with the loss of the routers so the can have gradients and update them, so the experts are more equilibrated
            aux_loss = encoder_aux_loss + decoder_aux_loss
        
        return {
            "logits": logits,
            "cross_entropy_loss":cross_entropy_loss,
            "aux_loss" : aux_loss,
            "total_loss":total_loss,
            "attention_weights": attention_weights}

