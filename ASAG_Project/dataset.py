import torch
from datasets import load_dataset, concatenate_datasets
from torch.utils.data import Dataset, DataLoader, random_split, Subset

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

"""
Out of domain testing
"""

def normalize_grade_gras(row):
    row["labels"] /= 2
    return row

gras_ds = load_dataset("saurluca/GRAS")
gras_ds = concatenate_datasets(list(gras_ds.values()))
gras_cols = ["question", "student_answer", "reference_answer", "labels"]
gras_ds = gras_ds.select_columns(gras_cols)
gras_ds = gras_ds.filter(lambda x: x["student_answer"] is not None and x["reference_answer"] is not None)
gras_ds = gras_ds.map(normalize_grade_gras)

def normalize_grade_engsaf(row):
    row["score"] /= 2
    return row

engsaf_ds = load_dataset("IsmaelMousa/engsaf")
engsaf_ds = concatenate_datasets(list(engsaf_ds.values()))
engsaf_cols = ["question", "reference_answer", "student_answer", "score"]
engsaf_ds = engsaf_ds.select_columns(engsaf_cols)
engsaf_ds = engsaf_ds.filter(lambda x: x["student_answer"] is not None and x["reference_answer"] is not None)
engsaf_ds = engsaf_ds.map(normalize_grade_engsaf)

vocab_size = len(AutoTokenizer.from_pretrained("bert-base-uncased"))

class ASAGDataset(Dataset):
    def __init__(self, questions, ref_answers, answers, grades, data_source):
        self.questions = questions
        self.ref_answers = ref_answers
        self.answers = answers
        self.grades = grades
        self.data_source = data_source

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

    def get_source_dataset(self, source, indices):
        source_indicies = set([i for i, val in enumerate(self.data_source) if i in indices and val == source])
        questions = [val for i, val in enumerate(self.questions) if i in source_indicies]
        ref_answers = [val for i, val in enumerate(self.ref_answers) if i in source_indicies]
        answers = [val for i, val in enumerate(self.answers) if i in source_indicies]
        grades = [val for i, val in enumerate(self.grades) if i in source_indicies]
        sources = [source for _ in range(len(source_indicies))]

        return ASAGDataset(questions, ref_answers, answers, grades, sources)

dataset = ASAGDataset(list(ds["question"]), list(ds["reference_answer"]), list(ds["provided_answer"]), list(ds["normalized_grade"]), list(ds["data_source"]))

generator = torch.Generator().manual_seed(42) # For reproducible results
train_dataset, test_dataset = random_split(dataset, [0.8, 0.2], generator=generator)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True)

"""
Beetle
"""

beetle_train_dataset = train_dataset.dataset.get_source_dataset('Beetle', train_dataset.indices)
beetle_test_dataset = test_dataset.dataset.get_source_dataset('Beetle', test_dataset.indices)

beetle_train_dataloader = DataLoader(beetle_train_dataset, batch_size=32, shuffle=True)
beetle_test_dataloader = DataLoader(beetle_test_dataset, batch_size=32, shuffle=True)

"""
Mohler
"""

mohler_train_dataset = train_dataset.dataset.get_source_dataset('Mohler', train_dataset.indices)
mohler_test_dataset = test_dataset.dataset.get_source_dataset('Mohler', test_dataset.indices)

mohler_train_dataloader = DataLoader(mohler_train_dataset, batch_size=32, shuffle=True)
mohler_test_dataloader = DataLoader(mohler_test_dataset, batch_size=32, shuffle=True)

"""
SAF
"""

saf_train_dataset = train_dataset.dataset.get_source_dataset('SAF', train_dataset.indices)
saf_test_dataset = test_dataset.dataset.get_source_dataset('SAF', test_dataset.indices)

saf_train_dataloader = DataLoader(saf_train_dataset, batch_size=32, shuffle=True)
saf_test_dataloader = DataLoader(saf_test_dataset, batch_size=32, shuffle=True)

"""
sciEntsBank
"""

scientsbank_train_dataset = train_dataset.dataset.get_source_dataset('SciEntsBank', train_dataset.indices)
scientsbank_test_dataset = test_dataset.dataset.get_source_dataset('SciEntsBank', test_dataset.indices)

scientsbank_train_dataloader = DataLoader(scientsbank_train_dataset, batch_size=32, shuffle=True)
scientsbank_test_dataloader = DataLoader(scientsbank_test_dataset, batch_size=32, shuffle=True)

"""
Out of domain testing
"""

gras_dataset = ASAGDataset(list(gras_ds["question"]), list(gras_ds["reference_answer"]), list(gras_ds["student_answer"]), list(gras_ds["labels"]), [])
engsaf_dataset = ASAGDataset(list(engsaf_ds["question"]), list(engsaf_ds["reference_answer"]), list(engsaf_ds["student_answer"]), list(engsaf_ds["score"]), [])

gras_dataloader = DataLoader(gras_dataset, batch_size=32, shuffle=True)
engsaf_dataloader = DataLoader(engsaf_dataset, batch_size=32, shuffle=True)