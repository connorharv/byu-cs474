import matplotlib.pyplot as plt
import numpy as np

from training import evaluate
from dataset import (
    beetle_test_dataloader,
    mohler_test_dataloader,
    saf_test_dataloader,
    scientsbank_test_dataloader,
    gras_dataloader, engsaf_dataloader,
)


def display_losses(losses, title="Encoder Transformer Prediction Training"):
    plt.plot(losses)
    plt.title(title)
    plt.ylabel("Binary Cross Entropy Loss")
    plt.xlabel("Training steps")
    plt.show()


def gather_and_display_metrics_per_source(model, title="Metrics for Base Model"):
    dataset_names = ["Beetle (n=802)", "Mohler (n=118)", "SAF (n=516)", "SciEntsBank (n=2131)"]
    datasets = [beetle_test_dataloader, mohler_test_dataloader, saf_test_dataloader, scientsbank_test_dataloader]

    metric_names = []
    metric_values = []

    for dataset in datasets:
        dataset_metrics = evaluate(model, dataset)
        if not metric_names:
            metric_names = list(dataset_metrics.keys())
        metric_values.append(list(dataset_metrics.values()))

    w, x = 0.2, np.arange(len(metric_names))

    plt.bar(x - 1.5*w, metric_values[0], w, label=dataset_names[0])
    plt.bar(x - 0.5*w, metric_values[1], w, label=dataset_names[1])
    plt.bar(x + 0.5*w, metric_values[2], w, label=dataset_names[2])
    plt.bar(x + 1.5*w, metric_values[3], w, label=dataset_names[3])

    plt.xticks(x, metric_names)
    plt.legend()

    plt.title(title)
    plt.show()

def out_of_domain_metrics(model, model_name=""):
    title = f"Out of Domain Metrics | {model_name}"
    dataset_names = ["GRAS", "EngSAF"]
    datasets = [gras_dataloader, engsaf_dataloader]

    metric_names = []
    metric_values = []

    for dataset in datasets:
        dataset_metrics = evaluate(model, dataset)
        if not metric_names:
            metric_names = list(dataset_metrics.keys())
        metric_values.append(list(dataset_metrics.values()))

    w, x = 0.4, np.arange(len(metric_names))

    plt.bar(x - 0.5 * w, metric_values[0], w, label=dataset_names[0])
    plt.bar(x + 0.5 * w, metric_values[1], w, label=dataset_names[1])

    plt.xticks(x, metric_names)
    plt.legend()

    plt.title(title)
    plt.show()