import torch.nn as nn

from ASAG_Project.processing import ScaledEmbedding, PositionalEncoding, EncoderLayer

class TransformerEncoder(nn.Module):
    # embedding position encoders maxpooling linear (d,1) sigmoid
    def __init__(self, vocab_size, N=4, d_model=256, d_ff=512, h=4, dropout=0.1):
        super().__init__()
        self.token_embedding = ScaledEmbedding(vocab_size, d_model)
        self.segment_embedding = nn.Embedding(2, d_model)
        self.position = PositionalEncoding(d_model, dropout)
        self.encoders = nn.ModuleList([EncoderLayer(d_model, d_ff, h, dropout) for _ in range(N)])
        self.linear = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids, token_type_ids, attention_mask):
        x_embed = self.token_embedding(input_ids) + self.segment_embedding(token_type_ids)
        x_embed = self.position(x_embed)
        for encoder in self.encoders:
            x_embed = encoder(x_embed, attention_mask.unsqueeze(1))
        pooled = (x_embed * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.unsqueeze(-1).sum(dim=1)
        y_hat = self.linear(pooled)
        y_hat = self.sigmoid(y_hat)
        return y_hat

