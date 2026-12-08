import torch
import torch.nn as nn
from weird_ai.transformer import TransformerBlock
from weird_ai.layer_norm import LayerNorm

class WeirdAIModel(nn.Module):
    def __init__(self, vocab_size, num_layers=4, context_length=128, emb_dim=128, num_heads=4):
        super().__init__()

        # context_length sets how many positions the model can see.
        # Defaults match the original 128-character checkpoints so they still load.
        self.context_length = context_length

        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.drop = nn.Dropout(0.1)

        self.blocks = nn.Sequential(*[
            TransformerBlock(emb_dim, context_length, num_heads, 0.1)
            for _ in range(num_layers)
        ])

        self.final_norm = LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)



    def forward(self, x):
        # TODO:
        # Implement forward pass

        batch_size, seq_len = x.shape

        tok = self.tok_emb(x)
        pos = self.pos_emb(torch.arange(seq_len, device=x.device))
        x = self.drop(tok + pos)

        x = self.blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)
        
