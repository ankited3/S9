import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

# ---------------- Configuration ----------------
EBS_PATH = '/mnt/imagenet-1k'  # Mount point of EBS volume
MODEL_SAVE_PATH = '/home/ubuntu/resnet50_imagenet_best.pth'

BATCH_SIZE = 128           # Adjust based on GPU memory
NUM_EPOCHS = 100
NUM_CLASSES = 1000         # ImageNet-1K
MAX_LR = 0.019             # Using FindngLR method
BASE_LR = MAX_LR / 10
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9

# ---------------- Cutout Transform ----------------
class Cutout(object):
    def __init__(self, n_holes: int, length: int):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        h, w = img.size(1), img.size(2)
        mask = torch.ones(h, w, dtype=torch.bool)
        for _ in range(self.n_holes):
            y = random.randint(0, h - 1)
            x = random.randint(0, w - 1)
            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)
            mask[y1:y2, x1:x2] = False
        mask = mask.expand_as(img)
        return img * mask.float()

# ---------------- Data Loaders ----------------
def get_data_loaders(root_dir: str, batch_size: int):
    CUTOUT_LENGTH = 32
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.ToTensor(),
        Cutout(n_holes=1, length=CUTOUT_LENGTH),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_dir = os.path.join(root_dir, 'train')
    val_dir = os.path.join(root_dir, 'val')
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        raise FileNotFoundError(f"Ensure '{root_dir}' contains 'train' and 'val' folders.")

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)

    num_workers = min(os.cpu_count(), 16)  # Use more workers on EC2

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    
    print(f"Loaded {len(train_dataset)} train images, {len(val_dataset)} val images.")
    return train_loader, val_loader

# ---------------- Training/Validation ----------------
def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, epoch):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    for i, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        current_lr = scheduler.get_last_lr()[0]
        pbar.set_postfix({'Loss': f"{running_loss/(i+1):.4f}",
                          'Acc': f"{100*correct/total:.2f}%",
                          'LR': f"{current_lr:.6f}"})
    return running_loss/len(dataloader), 100*correct/total

@torch.no_grad()
def validate_epoch(model, dataloader, criterion, device, epoch):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Valid]", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_postfix({'Loss': f"{running_loss/(len(pbar)):.4f}", 'Acc': f"{100*correct/total:.2f}%"})
    return running_loss/len(dataloader), 100*correct/total

# ---------------- Main Execution ----------------
def main():
    # --- Device Detection ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.isdir(EBS_PATH):
        print(f"Data path does not exist: {EBS_PATH}")
        return

    try:
        train_loader, val_loader = get_data_loaders(EBS_PATH, BATCH_SIZE)
    except FileNotFoundError as e:
        print(e)
        return

    # Initialize ResNet50
    model = models.resnet50(weights=None, num_classes=NUM_CLASSES)

    if os.path.exists(MODEL_SAVE_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
            print("Loaded checkpoint, resuming training.")
        except:
            print("Failed to load checkpoint. Starting fresh.")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=BASE_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = OneCycleLR(optimizer, max_lr=MAX_LR, total_steps=total_steps,
                           pct_start=0.3, anneal_strategy='cos', cycle_momentum=True)

    best_val_acc = 0.0
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scheduler, device, epoch)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device, epoch)
        print(f"\nEpoch {epoch}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Saved best model at {MODEL_SAVE_PATH} with Val Acc {best_val_acc:.2f}%")
        print("-"*50)

if __name__ == '__main__':
    main()