import torch.nn as nn

from ASAG_Project.processing import SimpleEncoder

from transformers import BertModel
import transformers

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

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