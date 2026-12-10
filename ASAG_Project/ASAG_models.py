import torch
import torch.nn as nn

from other import display_model_statistics

from display import (
    display_losses,
    gather_and_display_metrics_per_source,
    out_of_domain_metrics,
)
from dataset import train_dataloader
from dataset import vocab_size
from training import train
import transformers

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS_TO_TRAIN=30

from models.bert import BertAndEncoder
from models.base import TransformerEncoder
from models.unbert import BertUnfrozenAndEncoder
from models.BiLSTMBert import BertLSTMEncoder

"""
Base Encoder Model
"""

def base_model():
    encoder_model = TransformerEncoder(vocab_size, N=4, d_model=128, d_ff=512, h=4, dropout=0.1).to(device)

    try:
        encoder_model = torch.load("models/encoder_model.pth", weights_only=False).to(device)
        encoder_model.eval()
    except FileNotFoundError:
        print("===== Encoder Model =====")
        base_optimizer = torch.optim.Adam(encoder_model.parameters(), lr=5e-4)
        base_loss_fn = nn.BCELoss()

        base_losses = train(encoder_model, base_optimizer, base_loss_fn, train_dataloader, epochs=EPOCHS_TO_TRAIN, eval_interval=None)

        torch.save(encoder_model, "models/encoder_model.pth")

        display_losses(base_losses)
    gather_and_display_metrics_per_source(encoder_model)
    out_of_domain_metrics(encoder_model, "Base Encoder")

    print("\nEncoder Model")
    print(display_model_statistics(encoder_model))

"""
Bert + Encoder Model
"""

def bert_and_encoder():
    base_bert_model = BertAndEncoder(N=4, d_model=256, d_ff=512, h=8, dropout=0.1).to(device)

    try:
        base_bert_model = torch.load("models/base_bert_model.pth", weights_only=False).to(device)
        base_bert_model.eval()
    except FileNotFoundError:
        print("===== Bert + Encoder Model =====")
        base_bert_optimizer = torch.optim.Adam(base_bert_model.parameters(), lr=5e-4)
        base_bert_loss_fn = nn.BCELoss()

        base_bert_losses = train(base_bert_model, base_bert_optimizer, base_bert_loss_fn, train_dataloader, epochs=EPOCHS_TO_TRAIN,
                                 eval_interval=None)

        torch.save(base_bert_model, "models/base_bert_model.pth")

        display_losses(base_bert_losses, "Base Bert Losses")
    gather_and_display_metrics_per_source(base_bert_model, "Bert + Encoder Model")
    out_of_domain_metrics(base_bert_model, "BERT")

    print("Bert + Encoder Model")
    print(display_model_statistics(base_bert_model))


"""
Unfrozen BERT + Encoder Model
"""

def bert_and_unfrozen():
    unfrozen_bert_model = BertUnfrozenAndEncoder(N=4, d_model=256, d_ff=512, h=8, dropout=0.1, unfrozen_layers=5).to(
        device)

    try:
        unfrozen_bert_model = torch.load("models/unfrozen_bert_model.pth", weights_only=False).to(device)
        unfrozen_bert_model.eval()
    except FileNotFoundError:
        print("===== Unfrozen Bert + Encoder Model =====")
        unfrozen_bert_optimizer = torch.optim.Adam(unfrozen_bert_model.parameters(), lr=2e-5)
        unfrozen_bert_loss_fn = nn.BCELoss()

        unfrozen_bert_losses = train(unfrozen_bert_model, unfrozen_bert_optimizer, unfrozen_bert_loss_fn, train_dataloader,
                                     epochs=EPOCHS_TO_TRAIN, eval_interval=None, unfreeze_amount=None)

        torch.save(unfrozen_bert_model, "models/unfrozen_bert_model.pth")

        display_losses(unfrozen_bert_losses, "Unfrozen Bert Losses")
    gather_and_display_metrics_per_source(unfrozen_bert_model, "Partially unfrozen BERT + Encoder Model")
    out_of_domain_metrics(unfrozen_bert_model, "Unfrozen BERT")

    print("5 Layer Unfrozen BERT + Encoder Model")
    print(display_model_statistics(unfrozen_bert_model))

"""
BERT + Bi-LSTM + Encoder Model
"""

def bert_lstm():
    lstm_bert_model = BertLSTMEncoder(N=4, d_model=256, d_ff=512, d_lstm=512, h=8, dropout=0.1, unfrozen_layers=1).to(
        device)
    try:
        lstm_bert_model = torch.load("models/lstm_bert_model.pth", weights_only=False).to(device)
        lstm_bert_model.eval()
    except FileNotFoundError:
        print("===== Bert + Bi-LSTM + Encoder Model =====")
        lstm_bert_optimizer = torch.optim.Adam(lstm_bert_model.parameters(), lr=2e-5)
        lstm_bert_loss_fn = nn.BCELoss()

        lstm_bert_losses = train(lstm_bert_model, lstm_bert_optimizer, lstm_bert_loss_fn, train_dataloader, epochs=EPOCHS_TO_TRAIN,
                                 eval_interval=None, unfreeze_amount=None)

        torch.save(lstm_bert_model, "models/lstm_bert_model.pth")

        display_losses(lstm_bert_losses, "LSTM BERT Losses")
    gather_and_display_metrics_per_source(lstm_bert_model, "BERT + Bi-LSTM + Encoder Model")
    out_of_domain_metrics(lstm_bert_model, "BERT + Bi-LSTM")

    print("1 Layer Unfrozen BERT + Bi-LSTM + Encoder Model")
    print(display_model_statistics(lstm_bert_model))

base_model()
bert_and_encoder()
bert_and_unfrozen()
bert_lstm()