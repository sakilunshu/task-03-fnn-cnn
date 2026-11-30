import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

#1.定义模型
class FNN(nn.Module):
    def __init__(self):
        super(FNN,self).__init__()
        self.fc1 = nn.Linear(64,64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64,10)

    def forward(self,x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class CNN(nn.Module):
    def __init__(self):
        super(CNN,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1,out_channels=8,kernel_size=3,stride=1,padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.conv2 = nn.Conv2d(in_channels=8,out_channels=16,kernel_size=3,stride=1,padding=1)
        self.fc=nn.Linear(in_features=16*2*2,out_features=10)
        self.relu = nn.ReLU()

    def forword(self,x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0),-1)

        x = self.fc(x)
        return x

#2.载入数据
digits = load_digits()
X_raw = digits.data
y_raw = digits.target

X_scaled = X_raw.astype(np.float32)/16.0#归一化，加快训练速度并收敛
y_labels = y_raw.astype(np.int64)

indices = np.arange(len(y_labels))

X_temp,X_test,y_temp,y_test,idx_temp,idx_test = train_test_split(
    X_scaled,y_labels,indices,
    test_size=0.20,random_state=42,stratify=y_labels
)#大块的在前，小块的在后

X_train,X_val,y_train,y_val,idx_train,idx_val = train_test_split(
    X_temp,y_temp,idx_temp,
    test_size=0.25,random_state=42,stratify=y_temp
)

# print(f"训练集大小：{X_train.shape[0]}(期望约60%)")
# print(f"验证集大小:{X_val.shape[0]}(期望约20%)")
# print(f"测试集大小:{X_test.shape[0]}(期望约20%)")

# np.save('train_idx.npy',idx_train)
# np.save('val_idx.npy',idx_val)
# np.save('test_idx.npy',idx_test)

X_train_fnn = torch.tensor(X_train,dtype=torch.float32)
X_val_fnn = torch.tensor(X_val,dtype=torch.float32)
X_test_fnn = torch.tensor(X_test,dtype=torch.float32)

y_train_t = torch.tensor(y_train,dtype=torch.long)
y_val_t = torch.tensor(y_val,dtype=torch.long)
y_test_t = torch.tensor(y_test,dtype=torch.long)

X_train_cnn = X_train_fnn.view(-1,1,8,8)
X_val_cnn = X_val_fnn.view(-1,1,8,8)
X_test_cnn = X_test_fnn.view(-1,1,8,8)

# print("\n---形状验证---")
# print(f"FNN训练集形状:{X_train_fnn.shape}")
# print(f"CNN训练集形状:{X_train_cnn.shape}")
# print(f"标签形状：{y_train_t.dtype}")

# print("\n---数据加载器核对(预览任务2)---")
train_dataset_fnn = TensorDataset(X_train_fnn,y_train_t)
train_loader_fnn = DataLoader(train_dataset_fnn,batch_size=64,shuffle=True)

# for i,(batch_x,batch_y) in enumerate(train_loader_fnn):
#     if i == 0:
#         print(f"第0个批次 输入形状：{batch_x.shape},数据类型：{batch_x.dtype},数值范围：[{batch_x.min().item():.2f},{batch_x.max().item():.2f}]")
#         print(f"第0个批次 标签形状：{batch_y.shape},数据类型：{batch_y.dtype},设备：{batch_y.device}")

# last_batch_len = len(train_dataset_fnn)%64
# if last_batch_len == 0:
#     last_batch_len =64
# print(f"最后一个批次预计样本数：{last_batch_len}")

# for batch_x,batch_y in train_loader_fnn:
#     pass
# print(f"实际最后一个批次的样本数：{len(batch_y)}")

train_dataset_cnn = TensorDataset(X_train_cnn,y_train_t)
train_loader_cnn = DataLoader(train_dataset_cnn,batch_size=64,shuffle=True)

val_dataset_fnn = TensorDataset(X_val_fnn,y_val_t)
val_loader_fnn = DataLoader(val_dataset_fnn,batch_size=64,shuffle=False)

test_dataset_fnn = TensorDataset(X_val_fnn,y_test_t)
test_loader_fnn =DataLoader(test_dataset_fnn,batch_size=64,shuffle=False)

test_dataset_cnn = TensorDataset(X_test_cnn,y_test_t)
test_loader_cnn = DataLoader(test_dataset_cnn,batch_size=64,shuffle=False)

print("--- 模型前向传播测试 ---")
model_fnn = FNN()
model_cnn = CNN()

dummy_fnn = torch.randn(64, 64)
dummy_cnn = torch.randn(64, 1, 8, 8)

out_fnn = model_fnn(dummy_fnn) 
out_cnn = model_cnn(dummy_cnn)

print(f"FNN输出形状: {out_fnn.shape}")
print(f"CNN输出形状: {out_cnn.shape}")