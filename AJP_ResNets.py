# --- Imports ---
import os, time, numpy as np, pandas as pd
import torch, torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torchvision.models as models
import cv2 as cv
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import models.resnet as rn

# --- Fast OpenCV threading hygiene (Windows) ---
cv.setNumThreads(0)  # avoid CPU thread thrash

# --- ImageNet stats for ResNet ---
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# --- Dataset (TOP-LEVEL for Windows pickling) ---
class AJPDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.dir = img_dir
        self.tf = transform

        df = pd.read_csv(csv_file)

        # If image names are in col 1 (0-based), keep them
        self.img_names = df.iloc[:, 1].astype(str).values

        # Coerce all label columns (from col 2 onward) to numeric
        lab = df.iloc[:, 2:].apply(pd.to_numeric, errors='coerce')  # non-numeric -> NaN
        lab = lab.fillna(0.0).astype(np.float32)                    # choose fill strategy if needed
        self.labels = lab.values                                    # (N, num_labels) float32

        # Optional sanity checks
        # print("labels dtype:", self.labels.dtype, "shape:", self.labels.shape)
        # print("unique values first col:", np.unique(self.labels[:,0]))

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, i):
        path = os.path.join(self.dir, f"{self.img_names[i]}.jpg")
        img = cv.imread(path, cv.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        if self.tf:
            img = self.tf(image=img)["image"]          # CHW float32
        y = torch.from_numpy(self.labels[i])           # 1D float32 tensor
        return img, y


def make_loaders(csv_file, img_dir, batch_size, img_sz, train_ratio=0.8, valid_ratio=0.1, num_workers=4):
    train_tf = A.Compose([
        A.LongestMaxSize(max_size=img_sz),   # 2592 is max dim in AJPDataset
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.PadIfNeeded(img_sz, img_sz),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    eval_tf = A.Compose([
        A.LongestMaxSize(img_sz),
        A.PadIfNeeded(img_sz, img_sz),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    full_ds = AJPDataset(csv_file, img_dir, transform=train_tf)   # for length & train view
    N = len(full_ds)
    indices = np.arange(N)
    np.random.seed(42); np.random.shuffle(indices)

    n_train = int(np.floor(train_ratio * N))
    n_valid = int(np.floor((train_ratio + valid_ratio) * N))
    train_idx = indices[:n_train]
    valid_idx = indices[n_train:n_valid]
    test_idx  = indices[n_valid:]

    # Build three datasets that share the same CSV/dir but with different transforms
    train_ds = full_ds                                     # train uses train_tf
    valid_ds = AJPDataset(csv_file, img_dir, transform=eval_tf)
    test_ds  = AJPDataset(csv_file, img_dir, transform=eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=SubsetRandomSampler(train_idx),
        num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, sampler=SubsetRandomSampler(valid_idx),
        num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, sampler=SubsetRandomSampler(test_idx),
        num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    return train_loader, valid_loader, test_loader

def multilabel_f1(logits: torch.Tensor,
                              targets: torch.Tensor,
                              thresholds=None,
                              eps: float = 1e-9):
    """
    logits:   (N, C) raw model outputs
    targets:  (N, C) float {0,1}
    thresholds: None -> use 0.5 for all classes
                or list/1D tensor of length C with per-class thresholds in [0,1]
    returns: (per_class_f1: Tensor[C], macro_f1: float, micro_f1: float)
    """
    probs = torch.sigmoid(logits)
    C = probs.shape[1]

    if thresholds is None:
        thr = torch.full((C,), 0.5, device=probs.device, dtype=probs.dtype)
    else:
        thr = torch.as_tensor(thresholds, device=probs.device, dtype=probs.dtype)
        if thr.numel() != C:
            raise ValueError(f"thresholds must have length {C}")

    preds = (probs >= thr).float()

    # Per-class counts
    tp = (preds * targets).sum(dim=0)
    fp = (preds * (1.0 - targets)).sum(dim=0)
    fn = ((1.0 - preds) * targets).sum(dim=0)

    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1_per_class = 2.0 * precision * recall / (precision + recall + eps)

    # Macro-F1: mean of per-class F1
    macro_f1 = f1_per_class.mean().item()

    # Micro-F1: pool counts across classes, then compute a single F1
    tp_all = tp.sum()
    fp_all = fp.sum()
    fn_all = fn.sum()
    precision_micro = tp_all / (tp_all + fp_all + eps)
    recall_micro    = tp_all / (tp_all + fn_all + eps)
    micro_f1 = (2.0 * precision_micro * recall_micro /
                (precision_micro + recall_micro + eps)).item()

    return f1_per_class.cpu(), macro_f1, micro_f1

def train_model(model, num_epochs, train_loader, valid_loader,
                criterion, optimizer, scheduler, weight_decay, 
                learning_rate, momentum, device, scaler=None):
    
    epochs, train_accuracies, train_losses, valid_losses = [], [], [], []

    # --- AMP scaler ---
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    # --- Loss/optim/scheduler ---
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                weight_decay=weight_decay, momentum=momentum)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=8)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        # re-apply BN modes
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        for m in model.layer3.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
        for m in model.layer4.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()

        for images, labels in train_loader:
            # to device
            if device.type == "cuda":
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
            else:
                images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct_train += (preds == labels).sum().item()
            total_train += labels.numel()

        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct_train / total_train if total_train else 0.0

# ----- Validate ---------#
        model.eval()
        val_loss = 0.0
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for images, labels in valid_loader:
                if device.type == "cuda":
                    images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                    labels = labels.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda"):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images); loss = criterion(outputs, labels)

                val_loss += loss.item()
                all_logits.append(outputs.cpu())
                all_labels.append(labels.cpu())

        val_loss /= len(valid_loader)
        logits_full = torch.cat(all_logits, dim=0)
        labels_full = torch.cat(all_labels, dim=0)

        scheduler.step(val_loss)

        per_class_f1, macro_f1, micro_f1 = multilabel_f1(logits_full, labels_full)


        print(f"Epoch [{epoch+1}/{num_epochs}]  "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss:.4f}  LR: {optimizer.param_groups[0]['lr']:.2e}"
              f"  Macro-F1: {macro_f1:.4f}  Micro-F1: {micro_f1:.4f}")

        epochs.append(epoch)
        train_losses.append(train_loss)
        valid_losses.append(val_loss)
        train_accuracies.append(train_acc)

    return train_accuracies, train_losses, valid_losses, epochs

def test_model(model, test_loader, device):
    model.eval()
    
    # Initialization
    correct = total = 0
    all_logits = []
    all_labels = []

    # Testing loop
    with torch.no_grad():
        for images, labels in test_loader:
            if device.type == "cuda":
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
            else:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
            # Calculate accuracy for this batch
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.numel()

            all_logits.append(outputs.cpu())
            all_labels.append(labels.cpu())

    # Compute F1 scores
    logits_full = torch.cat(all_logits, dim=0)
    labels_full = torch.cat(all_labels, dim=0)
    per_class_f1, macro_f1, micro_f1 = multilabel_f1(logits_full, labels_full)

    print(f"Test Accuracy: {100.0 * correct / total:.2f}%")
    print(f"Test Macro-F1: {macro_f1:.4f}  Micro-F1: {micro_f1:.4f}")

    return per_class_f1, macro_f1, micro_f1

def main():
    # --- Device ---
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Hyperparameters ---
    features = 1
    img_dir = "image_sets/Images2"
    csv_file = "datasets/Images_Smoothness.csv"
    num_epochs = 10
    batch_size = 32
    learning_rate = 1e-3
    weight_decay = 0.05
    momentum = 0.9
    img_sz = 512
    num_workers = 8

    # --- Loaders ---
    train_loader, valid_loader, test_loader = make_loaders(
        csv_file, img_dir, batch_size, img_sz, train_ratio=0.8, valid_ratio=0.1, num_workers=num_workers
    )

    # --- Data-only timing probe (no model) ---
    print("Running DataLoader speed test...")
    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    for _i, (x, y) in enumerate(train_loader):
        pass
    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.perf_counter() - t0
    print(f"Data-only epoch: {elapsed:.2f} s for {len(train_loader)} steps "
          f"(~{elapsed/len(train_loader):.3f} s/batch)")

###### --- Model ---------------------------------------------------------------------------------------------------------------------
    model = rn.resnet34(num_classes=features).to(device, memory_format=torch.channels_last)

    # Load ImageNet weights, ignoring head mismatch
    tv_model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

    # filter out the fc layer (classifier head) from the state_dict
    tv_sd = tv_model.state_dict()
    compatible = {k: v for k, v in tv_sd.items() if not k.startswith("fc.")}

###### -------------------------------------------------------------------------------------------------------------------------------
    # load only matching weights
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print("Missing:", missing)        # should be ['fc.weight', 'fc.bias']
    print("Unexpected:", unexpected)  # usually []
    
    # torch.backends.cudnn.benchmark = True
    # initial_weights = models.ResNet50_Weights.DEFAULT
    # model = models.resnet50(weights=initial_weights)
    # model.fc = nn.Linear(2048, features)
    # model = model.to(device, memory_format=torch.channels_last)

    # 1) Freeze / unfreeze params
    for p in model.parameters():
        p.requires_grad = False

    for p in model.layer3.parameters():
        p.requires_grad = True
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True

    # 2) Put the model in training mode for fine-tuning
    model.train()

    # 3) BN mode control:
    #    - Freeze BN in frozen parts so running stats don't drift
    #    - Enable BN updates only in the unfrozen stages
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()  # default: freeze all BN

    for m in model.layer3.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()  # let layer3 BN update

    for m in model.layer4.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()  # let layer4 BN update

    #---Train ---    
    train_accuracies, train_losses, valid_losses, epochs = train_model(model, num_epochs, train_loader, valid_loader,
                                                               criterion=None, optimizer=None, scheduler=None,
                                                               weight_decay=weight_decay, learning_rate=learning_rate,
                                                               momentum=momentum, device=device, scaler=None)
    
    # --- Save model weights ---
    torch.save(model.state_dict(), "results/model_weights.pth")

    # --- Test ---
    test_model(model, test_loader, device)
    
    # --- Plots ---
    plt.subplot(2,1,1); plt.title("Accuracy & Loss"); plt.plot(epochs, train_accuracies)
    plt.xlabel("Epoch"); plt.ylabel("Train Acc (%)")
    plt.subplot(2,1,2); plt.plot(epochs, train_losses, label="Train")
    plt.plot(epochs, valid_losses, label="Val"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
    plt.savefig("results/Trial_0.png", dpi=300, bbox_inches="tight"); plt.show(); plt.clf()

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # Windows-safe
    main()
