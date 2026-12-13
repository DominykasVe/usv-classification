import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import time
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, accuracy_score, confusion_matrix, classification_report
)


def macro_f1(loader, model):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            preds.append(model(x).argmax(1).cpu())
            targets.append(y)
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    return f1_score(targets, preds, average="macro", zero_division=0)


def train_model(model, model_name, stop_patience=30, reduce_lr_patience=15, max_epoch=500, baseline=False):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=reduce_lr_patience)
    best_f1 = macro_f1(val_dl, model) if baseline else 0.0
    epochs_without_improvement = 0
    train_losses, val_f1s = [], []
    start_time = time.time()

    for epoch in range(max_epoch):
        model.train()
        running_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running_loss += loss.item() * len(y)

        epoch_loss = running_loss / len(train_dl.dataset)
        val_f1 = macro_f1(val_dl, model)
        scheduler.step(val_f1)
        train_losses.append(epoch_loss)
        val_f1s.append(val_f1)
        print(f"epoch {epoch + 1:02d}  loss {epoch_loss:.3f}  val weighted F1 {val_f1:.3f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= stop_patience:
                print(f"Early stopping at epoch {epoch + 1} (best val F1 {best_f1:.3f})")
                break

    train_time = time.time() - start_time

    # Restore the best weights after training
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    torch.save(model.state_dict(), f"C:/Users/minyk/Code/my-training-project/models/{model_name}.pt")

    # ---- Plot ----
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses)
    ax1.set_title("Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    ax2.plot(epochs, val_f1s, color="tab:orange")
    ax2.axvline(val_f1s.index(best_f1) + 1, linestyle="--", color="gray")
    ax2.set_title("Validation macro F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("F1")

    minutes, seconds = divmod(train_time, 60)
    fig.suptitle(f"Training time: {int(minutes)}m {seconds:.1f}s  |  Best val F1: {best_f1:.3f}")

    plt.tight_layout()
    plt.savefig(f"C:/Users/minyk/Code/my-training-project/models/{model_name}.png", dpi=150)
    plt.show()

    return best_f1


def evaluate(model, test_ds, classes, batch_size=256, plot=True, save_path=None):
    """Score a model on a test dataset.

    test_ds: a Dataset yielding (x, y), or an existing DataLoader
    classes: list of class names, ordered by label index
    """
    loader = test_ds if isinstance(test_ds, DataLoader) else DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(DEVICE)).argmax(1).cpu())
            targets.append(y)
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()

    labels = list(range(len(classes)))
    cm = confusion_matrix(targets, preds, labels=labels)

    results = {
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, preds, average="weighted", zero_division=0),
        "confusion_matrix": cm,
    }

    print(f"Accuracy:    {results['accuracy']:.4f}")
    print(f"Macro F1:    {results['macro_f1']:.4f}")
    print(f"Weighted F1: {results['weighted_f1']:.4f}\n")
    print(classification_report(
        targets, preds, labels=labels, target_names=classes,
        digits=3, zero_division=0
    ))

    if plot:
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)  # row-normalized (recall)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, data, title, fmt in [
            (axes[0], cm, "Confusion matrix (counts)", "d"),
            (axes[1], cm_norm, "Confusion matrix (row-normalized)", ".2f"),
        ]:
            im = ax.imshow(data, cmap="Blues")
            ax.set_xticks(labels)
            ax.set_xticklabels(classes, rotation=45, ha="right")
            ax.set_yticks(labels)
            ax.set_yticklabels(classes)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(title)
            thresh = data.max() / 2
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                            color="white" if data[i, j] > thresh else "black")
            fig.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    return results


def usv_spectrogram(y):
    D = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann", center=False))
    S = librosa.amplitude_to_db(D, ref=1.0, amin=1e-10)
    S = np.clip(S, DB_MIN, DB_MAX)
    return ((S - DB_MIN) / (DB_MAX - DB_MIN)).astype(np.float32)


def build_cache(df, prefix):
    paths = df[PATH_COL].tolist()
    labels = df[LABEL_COL].map(class_to_idx).to_numpy(dtype=np.int64)
    n_frames = (25000 - N_FFT) // HOP + 1
    X = np.lib.format.open_memmap(
        f"{prefix}_X.npy", mode="w+", dtype=np.float16,
        shape=(len(paths), N_FFT // 2 + 1, n_frames))

    for i, p in enumerate(paths):
        y, _ = librosa.load(p, sr=SR, mono=True)
        X[i] = usv_spectrogram(y).astype(np.float16)
        if i % 10000 == 0:
            print(i, "/", len(paths))
    X.flush()

    np.save(f"{prefix}_y.npy", labels)
    print('Saved')


class CachedSpecDataset(Dataset):
    def __init__(self, prefix):
        self.X = np.load(f"{prefix}_X.npy", mmap_mode="r") # not loaded into RAM
        self.y = np.load(f"{prefix}_y.npy")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.X[i])).float().div_(255).unsqueeze(0)  # (1, F, T)
        return x, int(self.y[i])



class WavDataset(Dataset):
    def __init__(self, df):
        self.paths = df[PATH_COL].tolist()
        self.labels = df[LABEL_COL].map(class_to_idx).tolist()
        self.X = [self.load(p) for p in self.paths]
 
    @staticmethod
    def load(path):
        y, _ = librosa.load(path, sr=SR, mono=True) # resamples to SR
        return torch.from_numpy(y).float().unsqueeze(0) # (1, N)
 
    def __len__(self):
        return len(self.paths)
 
    def __getitem__(self, i):
        return self.X[i], self.labels[i]


class CNN1D(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=9, padding=4),
                nn.ReLU(),
                nn.MaxPool1d(4)
                )
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(64, n_classes))
 
    def forward(self, x): # (batch, 1, N)
        return self.head(self.features(x))


class CNN1D_large(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(cin, cout, k=9, stride=1, pool=4):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=k, stride=stride, padding=k // 2),
                nn.ReLU(),
                nn.MaxPool1d(pool)
                )
        self.features = nn.Sequential(
            block(1, 16, k=128, stride=8, pool=4),
            block(16, 32),
            block(32, 64),
            block(64, 128)
            )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
            )
 
    def forward(self, x): # (batch, 1, N)
        return self.head(self.features(x))


class CNN2D(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(cin, cout, k=3, pool=(2, 2)):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=k, padding=k // 2),
                nn.BatchNorm2d(cout, momentum=0.01),
                nn.ReLU(),
                nn.MaxPool2d(pool)
            )
        self.features = nn.Sequential(
            block(1, 16),
            block(16, 32),
            block(32, 64),
            block(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x): # (batch, 1, F, T)
        return self.head(self.features(x))



def recalibrate_bn(model, loader, n_batches=50):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None # exact cumulative average
    model.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            model(x.to(DEVICE))
    for m in bns:
        m.momentum = 0.1


def train_model_2d(model, model_name, stop_patience=30, reduce_lr_patience=15, max_epoch=500, baseline=False):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=reduce_lr_patience)
    best_f1 = macro_f1(val_dl, model) if baseline else 0.0
    epochs_without_improvement = 0
    train_losses, val_f1s = [], []
    start_time = time.time()

    for epoch in range(max_epoch):
        model.train()
        running_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running_loss += loss.item() * len(y)

        epoch_loss = running_loss / len(train_dl.dataset)
        recalibrate_bn(model, train_dl)
        val_f1 = macro_f1(val_dl, model)
        scheduler.step(val_f1)
        train_losses.append(epoch_loss)
        val_f1s.append(val_f1)
        print(f"epoch {epoch + 1:02d}  loss {epoch_loss:.3f}  val weighted F1 {val_f1:.3f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= stop_patience:
                print(f"Early stopping at epoch {epoch + 1} (best val F1 {best_f1:.3f})")
                break

    train_time = time.time() - start_time

    # restore the best weights after training
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    torch.save(model.state_dict(), f"C:/Users/minyk/Code/my-training-project/models/{model_name}.pt")

    # plot
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses)
    ax1.set_title("Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    ax2.plot(epochs, val_f1s, color="tab:orange")
    ax2.axvline(val_f1s.index(best_f1) + 1, linestyle="--", color="gray")
    ax2.set_title("Validation macro F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("F1")

    minutes, seconds = divmod(train_time, 60)
    fig.suptitle(f"Training time: {int(minutes)}m {seconds:.1f}s  |  Best val F1: {best_f1:.3f}")

    plt.tight_layout()
    plt.savefig(f"C:/Users/minyk/Code/my-training-project/models/{model_name}.png", dpi=150)
    plt.show()

    return best_f1
