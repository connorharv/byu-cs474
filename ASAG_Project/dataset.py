import torch
from datasets import load_dataset, concatenate_datasets
from torch.utils.data import Dataset, DataLoader, random_split

from transformers import AutoTokenizer
import transformers

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

ds = load_dataset(
    "Meyerger/ASAG2024",
    data_files={
        "train": "train.parquet",
        "validation": "validation.parquet",
        "test": "test.parquet",
    },
)

cols = ["question", "provided_answer", "reference_answer", "data_source", "normalized_grade"]
ds = ds.select_columns(cols)
ds = ds.filter(lambda x: x["question"] is not None and x["provided_answer"] is not None)
ds = concatenate_datasets(list(ds.values()))

vocab_size = len(AutoTokenizer.from_pretrained("bert-base-uncased"))

class ASAGDataset(Dataset):
    def __init__(self, questions, ref_answers, answers, grades):
        self.questions = questions
        self.ref_answers = ref_answers
        self.answers = answers
        self.grades = grades

        model_name = "bert-base-uncased"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        full_tokenized = tokenizer(answers, ref_answers, padding=True, truncation=True, max_length=256, return_tensors="pt")
        self.input_ids = full_tokenized["input_ids"]
        self.token_type_ids = full_tokenized["token_type_ids"]
        self.attention_mask = full_tokenized["attention_mask"]

    def __getitem__(self, index):
        return self.input_ids[index], self.token_type_ids[index], self.attention_mask[index], self.grades[index]

    def __len__(self):
        return len(self.grades)

dataset = ASAGDataset(list(ds["question"]), list(ds["reference_answer"]), list(ds["provided_answer"]), list(ds["normalized_grade"]))

generator = torch.Generator().manual_seed(42) # For reproducible results
train_dataset, test_dataset = random_split(dataset, [0.8, 0.2], generator=generator)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True)