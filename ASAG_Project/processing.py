import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = 1 / (10000 ** (torch.arange(0., d_model, 2) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + Variable(self.pe[:, :x.size(1)],
                         requires_grad=False)
        return self.dropout(x)

class ScaledEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.embedding.embedding_dim)

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model):
        super().__init__()
        embedding_dim = d_model // h
        self.q_head = nn.ModuleList([nn.Linear(d_model, embedding_dim) for _ in range(h)])
        self.k_head = nn.ModuleList([nn.Linear(d_model, embedding_dim) for _ in range(h)])
        self.v_head = nn.ModuleList([nn.Linear(d_model, embedding_dim) for _ in range(h)])

    def forward(self, q_seq_embedding, kv_seq_embedding, mask):
        concat_list = []
        for q_head, k_head, v_head in zip(self.q_head, self.k_head, self.v_head):
            query = q_head(q_seq_embedding)
            key, value = k_head(kv_seq_embedding), v_head(kv_seq_embedding)
            res = F.scaled_dot_product_attention(query, key, value, mask)
            concat_list.append(res)
        return torch.cat(concat_list, dim=-1)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, h, dropout=0.1):
        super().__init__()
        self.multi_headed_attention = MultiHeadedAttention(h, d_model)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(p=dropout)
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        attn_output = self.multi_headed_attention(x, x, mask)
        attn_output = self.dropout1(attn_output)
        x = x + attn_output
        x = self.layer_norm1(x)
        ff = self.feed_forward(x)
        ff = self.dropout2(ff)
        x = x + ff
        x = self.layer_norm2(x)
        return x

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

class SimpleEncoder(nn.Module):
    def __init__(self, N, d_model, d_ff, h, dropout):
        super().__init__()
        self.encoders = nn.ModuleList([EncoderLayer(d_model, d_ff, h, dropout) for _ in range(N)])
        self.linear = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, embedded, mask):
        for encoder in self.encoders:
            embedded = encoder(embedded, mask.unsqueeze(1))
        pooled = (embedded * mask.unsqueeze(-1)).sum(dim=1) / mask.unsqueeze(-1).sum(dim=1)
        y_hat = self.linear(pooled)
        y_hat = self.sigmoid(y_hat)
        return y_hat