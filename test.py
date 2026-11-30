import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import copy

# ==========================================
# 1. 定义模型类
# ==========================================
class FNN(nn.Module):
    def __init__(self):
        super(FNN, self).__init__()
        self.fc1 = nn.Linear(in_features=64, out_features=64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(in_features=64, out_features=10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(in_features=16 * 2 * 2, out_features=10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ==========================================
# 2. 数据加载与处理
# ==========================================
digits = load_digits()
X_raw = digits.data
y_raw = digits.target

X_scaled = X_raw.astype(np.float32) / 16.0
y_labels = y_raw.astype(np.int64)
indices = np.arange(len(y_labels))

# 切分数据集
X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
    X_scaled, y_labels, indices, test_size=0.20, random_state=42, stratify=y_labels
)
X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
    X_temp, y_temp, idx_temp, test_size=0.25, random_state=42, stratify=y_temp
)

# 转 Tensor
X_train_fnn = torch.tensor(X_train, dtype=torch.float32)
X_val_fnn   = torch.tensor(X_val, dtype=torch.float32)
X_test_fnn  = torch.tensor(X_test, dtype=torch.float32)

y_train_t = torch.tensor(y_train, dtype=torch.long)
y_val_t   = torch.tensor(y_val, dtype=torch.long)
y_test_t  = torch.tensor(y_test, dtype=torch.long)

X_train_cnn = X_train_fnn.view(-1, 1, 8, 8)
X_val_cnn   = X_val_fnn.view(-1, 1, 8, 8)
X_test_cnn  = X_test_fnn.view(-1, 1, 8, 8)

# DataLoader
train_loader_fnn = DataLoader(TensorDataset(X_train_fnn, y_train_t), batch_size=64, shuffle=True)
val_loader_fnn   = DataLoader(TensorDataset(X_val_fnn, y_val_t), batch_size=64, shuffle=False)

train_loader_cnn = DataLoader(TensorDataset(X_train_cnn, y_train_t), batch_size=64, shuffle=True)
val_loader_cnn   = DataLoader(TensorDataset(X_val_cnn, y_val_t), batch_size=64, shuffle=False)

# ==========================================
# 3. 前向传播测试（验证代码）
# ==========================================
print("--- 模型前向传播测试 ---")
model_fnn = FNN()
model_cnn = CNN()

dummy_fnn = torch.randn(64, 64)
dummy_cnn = torch.randn(64, 1, 8, 8)

out_fnn = model_fnn(dummy_fnn)
out_cnn = model_cnn(dummy_cnn)

print(f"FNN 输出形状: {out_fnn.shape}") # 期望 torch.Size([64, 10])
print(f"CNN 输出形状: {out_cnn.shape}") # 期望 torch.Size([64, 10])

# ==========================================
# 4. 训练与验证函数 (任务 4,5,6)
# ==========================================
def train_and_evaluate(model, train_loader, val_loader, epochs=20, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    best_epoch = -1
    best_weights = None

    for epoch in range(epochs):
        # 训练
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
        train_loss = running_loss / total
        train_acc = correct / total
        
        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
                
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
            
        print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
    print(f"训练完成，最佳验证准确率: {best_val_acc:.4f} (Epoch {best_epoch})")
    return history, best_weights, best_epoch

# ==========================================
# 5. 开始训练
# ==========================================
print("\n--- 开始训练 FNN ---")
history_fnn, best_w_fnn, best_e_fnn = train_and_evaluate(FNN(), train_loader_fnn, val_loader_fnn)

print("\n--- 开始训练 CNN ---")
history_cnn, best_w_cnn, best_e_cnn = train_and_evaluate(CNN(), train_loader_cnn, val_loader_cnn)