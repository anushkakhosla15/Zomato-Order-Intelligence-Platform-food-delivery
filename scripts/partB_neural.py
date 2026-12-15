import json

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.modeling import cost_at, cost_sweep, load_split
from src.reporting import report, table

class CancelMLP(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(features, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1))
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        return self.layers(inputs).squeeze(-1)

def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train, test = load_split()
    fit, val = train_test_split(np.arange(len(train)), test_size=.2, stratify=train.cancelled, random_state=42)
    pipeline = joblib.load("models/cancel_pipeline.joblib")
    x = torch.tensor(pipeline[:2].transform(train), dtype=torch.float32)
    xt = torch.tensor(pipeline[:2].transform(test), dtype=torch.float32)
    y = torch.tensor(train.cancelled.to_numpy(), dtype=torch.float32)
    model = CancelMLP(x.shape[1])
    calculated = (x.shape[1]+1)*64 + 2*64 + 65*32 + 2*32 + 33
    assert calculated == sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1-y[fit]).sum()/y[fit].sum())
    loader = DataLoader(TensorDataset(x[fit], y[fit]), batch_size=256, shuffle=True)
    best, stale, epochs = -1, 0, []
    checkpoint = "models/cancel_mlp.pt"
    for epoch in range(1, 61):
        losses = []
        model.train()
        for features, labels in loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            logits = model(x[val])
            score = average_precision_score(y[val], logits.sigmoid())
        scheduler.step(score)
        epochs.append((epoch, np.mean(losses), score, optimizer.param_groups[0]["lr"]))
        if score > best:
            best, stale = score, 0
            best_logits = logits.clone()
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale == 8:
                break
    restored = CancelMLP(x.shape[1])
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(best_logits, restored(x[val]), rtol=0, atol=1e-6)
        _, threshold = cost_sweep(y[val].numpy(), best_logits.sigmoid().numpy())
        mlp_probabilities = restored(xt).sigmoid().numpy()
    baseline_threshold = json.load(open("models/cancel_threshold.json", encoding="utf-8"))["threshold"]
    rows = []
    for name, p, t in [("Stage 2", pipeline.predict_proba(test)[:, 1], baseline_threshold), ("MLP", mlp_probabilities, threshold)]:
        costs, _, fp, fn, tp = cost_at(test.cancelled, p, t)
        rows.append((name, t, average_precision_score(test.cancelled, p), tp/max(tp+fn, 1), tp/max(tp+fp, 1), costs))
    preferred = min(rows, key=lambda row: row[-1])[0]
    report("reports/partB_neural_challenger.md", "Neural cancellation challenger", [
        ("Architecture and checks", f"Input width {x.shape[1]}, two hidden layers with batch normalisation, ReLU and Kaiming initialisation. Both parameter counts equal {calculated}. Best checkpoint logits reproduced within 1e-6. Early-stop patience 8; run ended at epoch {len(epochs)} with {stale} stale epochs."),
        ("Training", table(["Epoch", "Mean loss", "Validation PR-AUC", "Learning rate"], epochs)),
        ("Test comparison", table(["Model", "Threshold", "PR-AUC", "Recall", "Precision", "INR per 1,000"], rows) + f"\n\nServe {preferred} based on the lower observed operating cost at its frozen threshold. Test PR-AUC was {rows[0][2]:.3f} for Stage 2 and {rows[1][2]:.3f} for the MLP. Stage 2 is easier to explain operationally. Interpret the cost gap in light of the smaller validation sample used to choose the neural threshold."),
    ])
    print(f"Neural: {calculated} parameters; checkpoint reload passed; {len(epochs)} epochs")

if __name__ == "__main__":
    main()
