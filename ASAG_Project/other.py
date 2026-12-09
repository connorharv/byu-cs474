from collections import defaultdict

def display_model_statistics(model):
    counts = defaultdict(lambda: [0, 0])
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        counts[top][0 if p.requires_grad else 1] += p.numel()
    for k, (t, f) in counts.items():
        print(f"{k:20s} trainable={t:>12,} frozen={f:>12,}")
