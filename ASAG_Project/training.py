import torch
import scipy

def train_step(model, optimizer, input_ids, token_type_ids, attention_mask, grade, loss_fn, device):
    input_ids = input_ids.to(device)
    token_type_ids = token_type_ids.to(device)
    attention_mask = attention_mask.to(torch.float32).to(device)

    y_hat = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
    y_hat = torch.squeeze(y_hat)

    L = loss_fn(y_hat, grade)
    L.backward()

    optimizer.step()
    optimizer.zero_grad()

    return y_hat, L.item()

def train(model, optimizer, loss_fn, dataloader, epochs, eval_interval, unfreeze_amount=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    losses = []

    for epoch in range(epochs):
        for i, batch in enumerate(dataloader):
            input_ids, token_type_ids, attention_mask, grade = batch
            grade = grade.to(torch.float32).to(device)
            y_hat, loss = train_step(model, optimizer, input_ids, token_type_ids, attention_mask, grade, loss_fn, device)
            losses.append(loss)

            if eval_interval is not None and i % eval_interval == 0:
                print(f"At batch {i} / {len(dataloader)} on epoch {epoch+1} / {epochs} | Current Loss: {loss}")

        if unfreeze_amount is not None:
            model.unfreeze(unfreeze_amount)

        print(f"Finished {epoch+1} / {epochs} epochs")

    return losses

@torch.no_grad()
def evaluate(model, dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds, grades = [], []
    model.eval()
    for input_ids, token_type_ids, attention_mask, grade in dataloader:
        input_ids = input_ids.to(device)
        token_type_ids = token_type_ids.to(device)
        attention_mask = attention_mask.to(torch.float32).to(device)
        grade = grade.to(torch.float32).to(device)

        pred = model(input_ids, token_type_ids, attention_mask)
        pred = torch.squeeze(pred)

        preds.append(pred)
        grades.append(grade)
    p = torch.cat(preds).cpu().numpy()
    y = torch.cat(grades).cpu().numpy()

    return {
        "rmse": float(((p - y) ** 2).mean() ** 0.5),
        "mae": float(abs(p - y).mean()),
        "mse": float(((p - y) ** 2).mean()),
        "pearsons": scipy.stats.pearsonr(p, y)[0],
        "spearman": scipy.stats.spearmanr(p, y)[0]
    }