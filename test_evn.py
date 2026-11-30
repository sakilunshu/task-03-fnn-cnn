import torch
import torch.nn as nn

class FNN(nn.Module):
    def __init__(self):
        super(FNN, self).__init__()
        self.fc1 = nn.Linear(64, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

print("--- 测试开始 ---")
model = FNN()
x = torch.randn(64, 64)
y = model(x)
print("--- 测试成功，输出形状:", y.shape, "---")