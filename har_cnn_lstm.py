import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

CONFIG = {
    "n_timesteps":  128,
    "n_features":   9,
    "n_classes":    6,
    "cnn_filters":  [64, 128, 256],
    "cnn_kernel":   3,
    "lstm_hidden":  128,
    "lstm_layers":  2,
    "dropout":      0.4,
    "batch_size":   64,
    "epochs":       30,
    "lr":           1e-3,
    "weight_decay": 1e-4,
    "seed":         42,
}

ACTIVITIES = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_synthetic_har(n_samples=2000):
    T = CONFIG["n_timesteps"]
    F = CONFIG["n_features"]
    t = np.linspace(0, 1, T)

    profiles = {
        0: (2.0,  0.3),
        1: (2.5,  0.25),
        2: (1.8,  0.35),
        3: (0.1,  0.05),
        4: (0.15, 0.08),
        5: (0.05, 0.03),
    }

    X = np.zeros((n_samples, T, F), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        label = i % CONFIG["n_classes"]
        freq, amp = profiles[label]
        for ch in range(F):
            phase    = np.random.uniform(0, 2 * np.pi)
            harmonic = np.random.uniform(0.5, 1.5)
            signal   = (amp * np.sin(2 * np.pi * freq * t + phase) +
                        amp * 0.5 * np.sin(2 * np.pi * freq * harmonic * t + phase) +
                        np.random.normal(0, 0.05, T))
            if ch < 3:
                signal += np.random.uniform(-1, 1)
            X[i, :, ch] = signal
        y[i] = label

    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]


class HARDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CNNLSTM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n_feat  = cfg["n_features"]
        filters = cfg["cnn_filters"]
        k       = cfg["cnn_kernel"]
        lstm_h  = cfg["lstm_hidden"]
        lstm_l  = cfg["lstm_layers"]
        drop    = cfg["dropout"]
        n_cls   = cfg["n_classes"]

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.cnn = nn.Sequential(
            conv_block(n_feat,     filters[0]),
            conv_block(filters[0], filters[1]),
            nn.MaxPool1d(kernel_size=2),
            conv_block(filters[1], filters[2]),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(drop),
        )

        self.lstm = nn.LSTM(
            input_size=filters[2],
            hidden_size=lstm_h,
            num_layers=lstm_l,
            batch_first=True,
            dropout=drop if lstm_l > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_h, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(64, n_cls),
        )

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(feat)
        return self.classifier(h_n[-1])


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(1) == y_batch).sum().item()
        total      += len(y_batch)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def plot_training_curves(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('#0f1117')
    for ax in axes:
        ax.set_facecolor('#1a1d27')
        for spine in ax.spines.values():
            spine.set_color('#2e3347')
        ax.tick_params(colors='#8892b0')
        ax.xaxis.label.set_color('#8892b0')
        ax.yaxis.label.set_color('#8892b0')
        ax.title.set_color('#ccd6f6')

    axes[0].plot(history['train_loss'], color='#64ffda', label='Train loss', linewidth=2)
    axes[0].plot(history['val_loss'],   color='#ff6b6b', label='Val loss',   linewidth=2, linestyle='--')
    axes[0].set_title('Loss', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].legend(facecolor='#1a1d27', labelcolor='#ccd6f6', framealpha=0.7)
    axes[0].grid(True, color='#2e3347', alpha=0.5)

    axes[1].plot(history['train_acc'], color='#64ffda', label='Train acc', linewidth=2)
    axes[1].plot(history['val_acc'],   color='#ff6b6b', label='Val acc',   linewidth=2, linestyle='--')
    axes[1].set_title('Accuracy', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylim(0, 1)
    axes[1].legend(facecolor='#1a1d27', labelcolor='#ccd6f6', framealpha=0.7)
    axes[1].grid(True, color='#2e3347', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')

    sns.heatmap(
        cm_norm, annot=True, fmt='.2f', cmap='YlOrRd',
        xticklabels=[a.split()[0] for a in ACTIVITIES],
        yticklabels=[a.split()[0] for a in ACTIVITIES],
        ax=ax, linewidths=0.5, linecolor='#1a1d27',
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title('Normalised Confusion Matrix', color='#ccd6f6', fontsize=13, pad=12)
    ax.set_xlabel('Predicted', color='#8892b0')
    ax.set_ylabel('True', color='#8892b0')
    ax.tick_params(colors='#8892b0')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()


def main():
    print("=" * 60)
    print("  CNN-LSTM Human Activity Recognition")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    print("\n[1/4] Generating dataset ...")
    X, y  = generate_synthetic_har(n_samples=3000)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    train_dl = DataLoader(HARDataset(X_train, y_train), batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
    val_dl   = DataLoader(HARDataset(X_val,   y_val),   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    print(f"  Train: {len(X_train)} samples | Val: {len(X_val)} samples")

    print("\n[2/4] Building CNN-LSTM model ...")
    model        = CNNLSTM(CONFIG).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

    print(f"\n[3/4] Training for {CONFIG['epochs']} epochs ...")
    history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_state   = None

    for epoch in range(1, CONFIG["epochs"] + 1):
        tr_loss, tr_acc       = train_one_epoch(model, train_dl, optimizer, criterion)
        va_loss, va_acc, _, _ = evaluate(model, val_dl, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{CONFIG['epochs']} | "
                f"Train Loss={tr_loss:.4f} Acc={tr_acc:.3f} | "
                f"Val Loss={va_loss:.4f} Acc={va_acc:.3f} | "
                f"LR={scheduler.get_last_lr()[0]:.6f}"
            )

    print("\n[4/4] Evaluating best model ...")
    model.load_state_dict(best_state)
    _, final_acc, y_pred, y_true = evaluate(model, val_dl, criterion)

    print(f"\n  Best Val Accuracy : {best_val_acc:.4f}")
    print(f"  Final Val Accuracy: {final_acc:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=ACTIVITIES, digits=4))

    out_dir = "/mnt/user-data/outputs"
    os.makedirs(out_dir, exist_ok=True)

    torch.save({"model_state": best_state, "config": CONFIG, "activities": ACTIVITIES},
               os.path.join(out_dir, "har_cnn_lstm.pt"))

    plot_training_curves(history, os.path.join(out_dir, "har_training_curves.png"))
    plot_confusion_matrix(y_true, y_pred, os.path.join(out_dir, "har_confusion_matrix.png"))

    print("\n  Done!")
    return history, y_true, y_pred, best_val_acc


if __name__ == "__main__":
    main()
