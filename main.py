import argparse
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

os.environ['PYTHONHASHSEED'] = '42'
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class GestureDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {'paper': 0, 'rock': 1, 'scissors': 2}
        for class_name in ['paper', 'rock', 'scissors']:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.endswith('.png'):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.class_to_idx[class_name])
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

class GestureCNN(nn.Module):
    def __init__(self, num_classes=3, conv_dropout=False):
        super(GestureCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.conv_dropout = nn.Dropout(0.2) if conv_dropout else None
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train(model, train_loader, criterion, optimizer, device, epochs, val_loader=None, scheduler=None, early_stop_patience=None, test_loader=None, eval_interval=None):
    model.train()
    best_val_acc = 0.0
    patience_counter = 0
    test_results = []
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
        train_acc = 100*correct/total
        print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%', end='')
        should_stop = False
        if val_loader:
            val_acc = evaluate(model, val_loader, device, verbose=False)
            print(f', Val Acc: {val_acc:.2f}%')
            if scheduler:
                scheduler.step(val_acc)
            if early_stop_patience:
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        print(f'Early stopping at epoch {epoch+1}')
                        should_stop = True
        else:
            print()
        if scheduler and not val_loader:
            scheduler.step()
        if test_loader and eval_interval is not None:
            if eval_interval == 0:
                if epoch == epochs - 1 or should_stop:
                    test_acc = evaluate(model, test_loader, device, verbose=False)
                    test_results.append((epoch + 1, test_acc))
                    print(f', Test Acc: {test_acc:.2f}%')
            elif (epoch + 1) % eval_interval == 0:
                test_acc = evaluate(model, test_loader, device, verbose=False)
                test_results.append((epoch + 1, test_acc))
                print(f', Test Acc: {test_acc:.2f}%')
        if should_stop:
            break
    return test_results

def evaluate(model, test_loader, device, verbose=True):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in (tqdm(test_loader, desc='Evaluating') if verbose else test_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    if verbose:
        print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

def plot_test_results(test_results, base_name):
    if not test_results:
        return
    png_path = f'{base_name}.png'
    json_path = f'{base_name}.json'
    epochs, accs = zip(*test_results)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, accs, marker='o', linestyle='-', linewidth=2, markersize=8)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Test Accuracy vs Epoch', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 100])
    for epoch, acc in test_results:
        plt.annotate(f'{acc:.2f}%', (epoch, acc), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Plot saved to {png_path}')
    with open(json_path, 'w') as f:
        json.dump(test_results, f, indent=2)
    print(f'Results saved to {json_path}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load', type=str, help='Load checkpoint path')
    parser.add_argument('--save', type=str, help='Save checkpoint path')
    parser.add_argument('--train', type=int, help='Number of training epochs')
    parser.add_argument('--eval', type=int, default=None, help='Evaluate on test set: 0=final only, >0=every N epochs')
    parser.add_argument('--plot', type=str, help='Base name for saving plot (xxx.png) and results (xxx.json)')
    parser.add_argument('--augment', action='store_true', help='Enable data augmentation')
    parser.add_argument('--conv-dropout', action='store_true', help='Add dropout after conv layers')
    parser.add_argument('--weight-decay', type=float, help='Weight decay for optimizer')
    parser.add_argument('--scheduler', action='store_true', help='Use learning rate scheduler')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--val-earlystop', type=int, help='Use validation set with early stopping (patience)')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if args.augment:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    model = GestureCNN(num_classes=3, conv_dropout=args.conv_dropout).to(device)
    if args.load:
        model.load_state_dict(torch.load(args.load, map_location=device))
        print(f'Loaded checkpoint from {args.load}')
    test_loader = None
    eval_interval = args.eval
    if args.plot and args.eval is None:
        eval_interval = 0
    if eval_interval is not None or args.plot:
        test_dataset = GestureDataset('rps-test-set', transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    if args.train:
        full_dataset = GestureDataset('rps', transform=train_transform)
        if args.val_earlystop:
            train_size = int(0.8 * len(full_dataset))
            val_size = len(full_dataset) - train_size
            indices = torch.randperm(len(full_dataset)).tolist()
            train_indices = indices[:train_size]
            val_indices = indices[train_size:]
            train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
            val_dataset_full = GestureDataset('rps', transform=test_transform)
            val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
        else:
            train_dataset = full_dataset
            val_loader = None
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
        criterion = nn.CrossEntropyLoss()
        optimizer_params = {'lr': args.lr}
        if args.weight_decay:
            optimizer_params['weight_decay'] = args.weight_decay
        optimizer = optim.Adam(model.parameters(), **optimizer_params)
        scheduler = None
        if args.scheduler:
            if args.val_earlystop:
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
            else:
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        test_results = train(model, train_loader, criterion, optimizer, device, args.train, val_loader, scheduler, args.val_earlystop, test_loader, eval_interval)
        if args.save:
            torch.save(model.state_dict(), args.save)
            print(f'Saved checkpoint to {args.save}')
        if args.plot and test_results:
            plot_test_results(test_results, args.plot)
    elif eval_interval is not None:
        evaluate(model, test_loader, device)

if __name__ == '__main__':
    main()
