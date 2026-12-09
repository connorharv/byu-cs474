import torch
import torch.nn as nn

from display import display_losses, gather_and_display_metrics
from dataset import train_dataloader
from dataset import vocab_size
from processing import TransformerEncoder, SimpleEncoder
from training import train
from transformers import BertModel
import transformers

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
Base Encoder Model
"""

def base_model():
    base_model = TransformerEncoder(vocab_size, N=4, d_model=128, d_ff=512, h=4, dropout=0.1).to(device)
    base_optimizer = torch.optim.Adam(base_model.parameters(), lr=5e-4)
    base_loss_fn = nn.BCELoss()

    base_losses = train(base_model, base_optimizer, base_loss_fn, train_dataloader, epochs=8, eval_interval=None)

    display_losses(base_losses)
    gather_and_display_metrics(base_model)

"""
Bert + Encoder Model
"""

class BertAndEncoder(nn.Module):
    def __init__(self, N=4, d_model=256, d_ff=512, h=8, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased", add_pooling_layer=False)
        self.bert_output_size = 768

        self.pre_linear = nn.Linear(self.bert_output_size, d_model)

        self.simple_encoder = SimpleEncoder(N, d_model, d_ff, h, dropout)

        # Freeze BERT
        for param in self.bert.parameters():
            param.requires_grad = False

    def forward(self, input_ids, token_type_ids, attention_mask):
        bert_output = self.bert(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask).last_hidden_state
        scaled = self.pre_linear(bert_output)

        encoded = self.simple_encoder(scaled, attention_mask)
        return encoded

def bert_and_encoder():
    base_bert_model = BertAndEncoder(N=4, d_model=256, d_ff=512, h=8, dropout=0.1).to(device)
    base_bert_optimizer = torch.optim.Adam(base_bert_model.parameters(), lr=5e-4)
    base_bert_loss_fn = nn.BCELoss()

    base_bert_losses = train(base_bert_model, base_bert_optimizer, base_bert_loss_fn, train_dataloader, epochs=8,
                             eval_interval=None)

    display_losses(base_bert_losses, "Base Bert Losses")
    gather_and_display_metrics(base_bert_model, "Bert + Encoder Model")


"""
Unfrozen BERT + Encoder Model
"""

class BertUnfrozenAndEncoder(nn.Module):
    def __init__(self, N=4, d_model=256, d_ff=512, h=8, dropout=0.1, unfrozen_layers=2):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased", add_pooling_layer=False)
        self.bert_output_size = 768

        self.pre_linear = nn.Linear(self.bert_output_size, d_model)

        self.simple_encoder = SimpleEncoder(N, d_model, d_ff, h, dropout)

        # Freeze BERT
        for param in self.bert.parameters():
            param.requires_grad = False
        # Unfreeze some layers
        self.unfrozen_layers = unfrozen_layers
        self.trainable_layers = [m for m in self.bert.modules() if len(list(m.children())) == 0 and len(list(m.parameters())) > 0]

        for layer in self.trainable_layers[-self.unfrozen_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def unfreeze(self, layers):
        self.unfrozen_layers += layers
        for layer in self.trainable_layers[-self.unfrozen_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, input_ids, token_type_ids, attention_mask):
        bert_output = self.bert(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask).last_hidden_state
        scaled = self.pre_linear(bert_output)

        encoded = self.simple_encoder(scaled, attention_mask)
        return encoded

def bert_and_unfrozen():
    unfrozen_bert_model = BertUnfrozenAndEncoder(N=4, d_model=256, d_ff=512, h=8, dropout=0.1, unfrozen_layers=5).to(
        device)
    unfrozen_bert_optimizer = torch.optim.Adam(unfrozen_bert_model.parameters(), lr=2e-5)
    unfrozen_bert_loss_fn = nn.BCELoss()

    unfrozen_bert_losses = train(unfrozen_bert_model, unfrozen_bert_optimizer, unfrozen_bert_loss_fn, train_dataloader,
                                 epochs=8, eval_interval=None, unfreeze_amount=None)

    display_losses(unfrozen_bert_losses, "Unfrozen Bert Losses")
    gather_and_display_metrics(unfrozen_bert_model, "Partially unfrozen BERT + Encoder Model")

"""
BERT + Bi-LSTM + Encoder Model
"""

class BertLSTMEncoder(nn.Module):
    def __init__(self, N=4, d_model=256, d_ff=512, d_lstm=512, h=8, dropout=0.1, unfrozen_layers=0):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased", add_pooling_layer=False)
        self.bert_output_size = 768

        # Bi-LSTM + layernorm

        self.lstm = nn.LSTM(self.bert_output_size, d_lstm, bidirectional=True, batch_first=True)
        self.norm = nn.LayerNorm(d_lstm * 2)

        self.pre_linear = nn.Linear(d_lstm * 2, d_model)

        self.simple_encoder = SimpleEncoder(N, d_model, d_ff, h, dropout)

        # Freeze BERT
        for param in self.bert.parameters():
            param.requires_grad = False
        # Unfreeze some layers
        self.unfrozen_layers = unfrozen_layers
        self.trainable_layers = [m for m in self.bert.modules() if len(list(m.children())) == 0 and len(list(m.parameters())) > 0]

        for layer in self.trainable_layers[-self.unfrozen_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def unfreeze(self, layers):
        self.unfrozen_layers += layers
        for layer in self.trainable_layers[-self.unfrozen_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, input_ids, token_type_ids, attention_mask):
        bert_output = self.bert(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask).last_hidden_state

        lstm_output, (h_n, c_n) = self.lstm(bert_output)
        lstm_output = self.norm(lstm_output)

        scaled = self.pre_linear(lstm_output)

        encoded = self.simple_encoder(scaled, attention_mask)
        return encoded

def bert_lstm():
    lstm_bert_model = BertLSTMEncoder(N=4, d_model=256, d_ff=512, d_lstm=512, h=8, dropout=0.1, unfrozen_layers=1).to(
        device)
    lstm_bert_optimizer = torch.optim.Adam(lstm_bert_model.parameters(), lr=2e-5)
    lstm_bert_loss_fn = nn.BCELoss()

    lstm_bert_losses = train(lstm_bert_model, lstm_bert_optimizer, lstm_bert_loss_fn, train_dataloader, epochs=15,
                             eval_interval=None, unfreeze_amount=None)

    display_losses(lstm_bert_losses, "LSTM BERT Losses")
    gather_and_display_metrics(lstm_bert_model, "BERT + Bi-LSTM + Encoder Model")

bert_lstm()