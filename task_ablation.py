import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset,DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import copy

#宽版FNN
class FNN_Wide(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(64,128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128,10)

    def forward(self,x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

#数据加载
digit = load_digits()
X = digit.data.astype(np.float32)/16.0
y = digit.target.astype(np.int32)

X_tmp,X_test,y_tmp,y_test=train_test_split(
X,y,
test_size=0.2,
random_state=42,
stratify=y
)

X_train,X_val,y_train,y_val = train_test_split(
X_tmp,y_tmp,
test_size=0.25,
random_state=42,
stratify=y_tmp
)

train_loader = DataLoader(TensorDataset(torch.tensor(X_train),torch .tensor(y_train)),batch_size=64,shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val),torch.tensor(y_val)),batch_size=64,shuffle=False)
test_loader = DataLoader(TensorDataset(torch.tensor(X_test),torch.tensor(y_test)),batch_size=64,shuffle=False)

#训练与验证函数
def train_model(model,train_loader,val_loader,epochs=20,lr=0.001):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=lr)

    best_val_acc = 0.0
    best_weights = None
    history = {'train_loss':[],'val_loss':[],'train_acc':[],'val_acc':[]}

    for epoch in range(epochs):
        model.train()
        train_loss_sum,train_correct,train_total = 0,0,0
        for bx,by in train_loader:
            bx,by = bx.to(device),by.to(device,dtype=torch.long)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out,by)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * bx.size(0)
            train_correct += (out.argmax(1) == by).sum().item()
            train_total += by.size(0) 

        train_loss =train_loss_sum/train_total
        train_acc = train_correct/train_total

        model.eval()
        val_loss_sum,val_correct,val_total = 0,0,0 
        with torch.no_grad():
            for bx,by in val_loader:
                bx,by = bx.to(device),by.to(device,dtype=torch.long)
                out = model(bx)
                loss = criterion(out,by)
                val_loss_sum += loss.item()*bx.size(0)
                val_correct += (out.argmax(1) == by).sum().item()
                val_total += by.size(0)

        val_loss = val_loss_sum/val_total
        val_acc = val_correct / val_total

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f'Epoch{epoch+1:02d}/{epochs} | Train Loss:{train_loss:.4f} | Val Loss:{val_loss:.4f} | Val Acc:{val_acc:.4f}')

    print(f"训练完成,最佳验证准确率：{best_val_acc:.4f}")
    return history,best_weights

#测试集评估
def evaluate_on_test(model,weights,test_loader):
    model.load_state_dict(weights)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_preds,all_labels = [],[]
    with torch.no_grad():
        for bx,by in test_loader:
            bx = bx.to(device)
            out = model(bx)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(by.numpy())

    acc = accuracy_score(all_labels,all_preds)
    print(f"\nFNN_Wide(隐藏层128)测试集准确率：{acc:.4f}")
    return acc

if __name__ == '__main__':
    print("---开始单因素实验:FNN隐藏层128---")
    model_wide = FNN_Wide()

    hist_wide,weights_wide = train_model(model_wide,train_loader,val_loader,epochs=20)

    final_acc = evaluate_on_test(model_wide,weights_wide,test_loader)