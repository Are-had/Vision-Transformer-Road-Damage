import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.model import ViT
from src.DataLoader import create_dataloader


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    epoch_losses = []
    n_correct = 0
    n_total = 0
    n_batches = len(train_loader)

    for i, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_losses.append(loss.item())
        n_correct += (logits.argmax(dim=1) == labels).sum().item()
        n_total += labels.shape[0]

        if i % 100 == 0 or i == n_batches:
            print(f"train batch {i}/{n_batches} : loss={loss.item():.4f}", flush=True)

    train_acc = n_correct / n_total
    return epoch_losses, train_acc


def calculate_val(model, val_loader, criterion, device, n_classes):
    model.eval()
    val_losses = []
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)   # rows = true class, cols = predicted class

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)
            val_losses.append(loss.item())

            preds = logits.argmax(dim=1).cpu().numpy()
            trues = labels.cpu().numpy()
            for t, p in zip(trues, preds):
                confusion[t, p] += 1

    val_acc = np.trace(confusion) / confusion.sum()

    # macro F1 = mean of the F1 score of each class
    f1_per_class = []
    for c in range(n_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        if tp == 0:
            f1_per_class.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1_per_class.append(2 * precision * recall / (precision + recall))
    val_f1 = float(np.mean(f1_per_class))

    return val_losses, val_acc, val_f1, confusion


def plot_losses(train_loss_per_epoch, valid_loss_per_epoch,
                train_acc_per_epoch, valid_acc_per_epoch, valid_f1_per_epoch, output_dir):
    epochs = range(1, len(train_loss_per_epoch) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- left: loss
    axes[0].plot(epochs, train_loss_per_epoch, label="Train loss")
    axes[0].plot(epochs, valid_loss_per_epoch, label="Valid loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()

    # ---- right: accuracy and macro F1
    axes[1].plot(epochs, train_acc_per_epoch, label="Train accuracy")
    axes[1].plot(epochs, valid_acc_per_epoch, label="Valid accuracy")
    axes[1].plot(epochs, valid_f1_per_epoch, "--", label="Valid macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy and F1")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "train_vs_valid.png"))
    plt.close()


def init_log_file(path):
    with open(path, "w") as f:
        f.write("epoch,train_loss,valid_loss,train_acc,valid_acc,valid_f1,lr,time_s\n")


def append_log(path, epoch, train_loss, valid_loss, train_acc, valid_acc, valid_f1, lr, time_s):
    with open(path, "a") as f:
        f.write(f"{epoch},{train_loss:.6f},{valid_loss:.6f},{train_acc:.4f},{valid_acc:.4f},"
                f"{valid_f1:.4f},{lr:.2e},{time_s:.1f}\n")


def save_checkpoint(path, model, optimizer, epoch, best_valid_loss):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_valid_loss": best_valid_loss,
    }, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Training of the ViT for road damage classification")
    parser.add_argument("--train_path", type=str, default="/kaggle/input/datasets/arezkihd/are-rdd2022-crops-128/crops/train")
    parser.add_argument("--val_path", type=str, default="/kaggle/input/datasets/arezkihd/are-rdd2022-crops-128/crops/val")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=3)
    parser.add_argument("--hidden_dim", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--patience_stop", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/outputs")
    return parser.parse_args(args=[])


def main(args):
   
    os.makedirs(args.output_dir, exist_ok=True)

    best_path = os.path.join(args.output_dir, "vit_best.pth")
    last_path = os.path.join(args.output_dir, "vit_last.pth")
    log_path = os.path.join(args.output_dir, "log.csv")
    init_log_file(log_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    train_loader = create_dataloader(args.train_path, batch_size=args.batch_size,
                                     shuffle=True, num_workers=args.num_workers , augment=True)
    valid_loader = create_dataloader(args.val_path, batch_size=args.batch_size,
                                     shuffle=False, num_workers=args.num_workers, augment=False)
    class_names = train_loader.dataset.class_names
    n_classes = len(class_names)
    print("classes:", class_names, flush=True)
    print("train:", len(train_loader.dataset), " valid:", len(valid_loader.dataset), flush=True)

    model = ViT(img_size=args.img_size, patch_size=args.patch_size, in_channels=3, n_classes=n_classes,
                dim=args.dim, depth=args.depth, n_heads=args.n_heads,
                hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    train_loss_per_epoch = []
    valid_loss_per_epoch = []
    train_acc_per_epoch = []
    valid_acc_per_epoch = []
    valid_f1_per_epoch = []

    best_valid_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, args.n_epochs + 1):
        start = time.time()

        epoch_losses, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        avg_train_loss = sum(epoch_losses) / len(epoch_losses)

        val_losses, valid_acc, valid_f1, confusion = calculate_val(model, valid_loader, criterion, device, n_classes)
        avg_valid_loss = sum(val_losses) / len(val_losses)

        scheduler.step(avg_valid_loss)
        lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - start

        train_loss_per_epoch.append(avg_train_loss)
        valid_loss_per_epoch.append(avg_valid_loss)
        train_acc_per_epoch.append(train_acc)
        valid_acc_per_epoch.append(valid_acc)
        valid_f1_per_epoch.append(valid_f1)

        print(f"epoch {epoch}/{args.n_epochs} : train_loss={avg_train_loss:.4f}, valid_loss={avg_valid_loss:.4f}, "
              f"train_acc={train_acc:.3f}, valid_acc={valid_acc:.3f}, valid_f1={valid_f1:.3f}, "
              f"lr={lr:.1e}, time={epoch_time:.0f}s", flush=True)
        append_log(log_path, epoch, avg_train_loss, avg_valid_loss, train_acc, valid_acc, valid_f1, lr, epoch_time)

        # save the last model every epoch
        save_checkpoint(last_path, model, optimizer, epoch, best_valid_loss)

        # save the best model when the validation loss improves
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            epochs_no_improve = 0
            save_checkpoint(best_path, model, optimizer, epoch, best_valid_loss)
            np.save(os.path.join(args.output_dir, "confusion_best.npy"), confusion)
            print(f"  -> new best model (valid_loss={avg_valid_loss:.4f})", flush=True)
        else:
            epochs_no_improve += 1
            print(f"  -> no improvement for {epochs_no_improve} epoch(s)", flush=True)

        plot_losses(train_loss_per_epoch, valid_loss_per_epoch,
                    train_acc_per_epoch, valid_acc_per_epoch, valid_f1_per_epoch, args.output_dir)

        if epochs_no_improve >= args.patience_stop:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    print(f"Training finished. Best valid_loss: {best_valid_loss:.4f}", flush=True)




args = parse_args()
args.n_epochs = 50
args.num_workers = 4
args.patch_size = 8
args.output_dir = "/kaggle/working/outputs_run4_patch8"
main(args)