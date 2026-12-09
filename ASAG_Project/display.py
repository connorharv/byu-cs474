import matplotlib.pyplot as plt

from training import evaluate
from dataset import test_dataloader

def display_losses(losses, title="Encoder Transformer Prediction Training"):
    plt.plot(losses)
    plt.title(title)
    plt.ylabel("Binary Cross Entropy Loss")
    plt.xlabel("Training steps")
    plt.show()

def gather_and_display_metrics(model, title="Metrics for Base Model"):
    model_metrics = evaluate(model, test_dataloader)

    metrics = list(model_metrics.keys())
    values = list(model_metrics.values())
    colors = plt.cm.tab10.colors[:len(metrics)]
    plt.bar(metrics, values, color=colors)
    plt.title(title)
    plt.show()