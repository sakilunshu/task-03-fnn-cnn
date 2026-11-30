import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset,DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np
import copy

#定义模型
class FNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64,64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64,10)
    def forward(self,x):
        return self.fc2(self.relu(self.fc1(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,8,3,1,1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(8,16,3,1,1)
        self.fc = nn.Linear(16 * 2 * 2, 10)
        self.relu = nn.ReLU()
    def forward(self,x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))  
        x = x.view(x.size(0),-1)
        return self.fc(x)

#数据准备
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

train_loader_fnn = DataLoader(TensorDataset(torch.tensor(X_train),torch.tensor(y_train)),batch_size=64,shuffle=True)
val_loader_fnn = DataLoader(TensorDataset(torch.tensor(X_val),torch.tensor(y_val)),batch_size=64,shuffle=False)

X_train_cnn = torch.tensor(X_train).view(-1,1,8,8)
X_val_cnn = torch.tensor(X_val).view(-1,1,8,8)

train_loader_cnn = DataLoader(TensorDataset(X_train_cnn,torch.Tensor(y_train)),batch_size=64,shuffle=True)
val_loader_cnn = DataLoader(TensorDataset(X_val_cnn,torch.tensor(y_val)),batch_size=64,shuffle=False)

#训练模型
def train_model(model,train_loader,val_loader,epochs=20,lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available()else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=lr)

    history = {'train_loss':[],'val_loss':[],'train_acc':[],'val_acc':[]}
    best_acc = 0.0
    best_w = None

    for epoch in range(epochs):
        model.train()
        loss_sum,correct,total=0,0,0
        for bx,by in train_loader:
            bx,by = bx.to(device),by.to(device,dtype=torch.long)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out,by)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()*bx.size(0)
            correct += (out.argmax(1) == by).sum().item()
            total += by.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total

        model.eval()
        v_loss_sum,v_correct,v_total = 0,0,0
        with torch.no_grad():
            for bx,by in val_loader:
                bx,by = bx.to(device),by.to(device,dtype=torch.long)
                out = model(bx)
                v_loss_sum += criterion(out,by).item()*bx.size(0)
                v_correct += (out.argmax(1) == by).sum().item()
                v_total += by.size(0)

        val_loss = v_loss_sum / v_total
        val_acc = v_correct / v_total

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_w = copy.deepcopy(model.state_dict())

        print(f'Epoch{epoch+1:02d}/20 | Trloss:{train_loss:.4f}')
    return history,best_w

print("\n--- 开始训练 FNN ---")
hist_fnn, w_fnn = train_model(FNN(), train_loader_fnn, val_loader_fnn, epochs=20)

print("\n--- 开始训练 CNN ---")
hist_cnn, w_cnn = train_model(CNN(), train_loader_cnn, val_loader_cnn, epochs=20)

#画曲线
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix,accuracy_score

plt.figure(figsize=(12,5))

#loss
plt.subplot(1,2,1)
plt.plot(hist_fnn['train_loss'],label='FNN Train Loss')
plt.plot(hist_fnn['val_acc'],label='FNN Val Loss',linestyle='--')
plt.plot(hist_cnn['train_loss'],label='CNN Train Loss')
plt.plot(hist_cnn['val_loss'],label='CNN Val loss',linestyle='--')
plt.title('loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

#accuracy
plt.subplot(1,2,2)
plt.plot(hist_fnn['train_acc'],label='FNN Train Acc')
plt.plot(hist_fnn['val_acc'],label='FNN Val Acc')
plt.plot(hist_cnn['train_acc'],label='CNN Train Acc')
plt.plot(hist_cnn['val_acc'],label='CNN Val Acc',linestyle='--')
plt.title('Accuravy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

#测试集评估，混淆矩阵以及错分样本
def evaluate_on_test(model,weights,test_loader,name):
    model.load_state_dict(weights)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    all_preds,all_labels = [],[]
    with torch.no_grad():
        for bx,by in test_loader:
            bx = bx.to(device)
            out = model(bx)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(by.numpy())

    acc = accuracy_score(all_labels,all_preds)
    print(f'\n{name}测试机准确率：{acc:.4f}')

    cm=confusion_matrix(all_labels,all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
    plt.title(f'{name}Confusion Matrix')
    plt.xlabel('predicted')
    plt.ylabel('True')
    plt.show()

    return np.array(all_labels),np.array(all_preds)

X_test_fnn = torch.tensor(X_test,dtype=torch.float32)
y_test_t = torch.tensor(y_test,dtype=torch.long)

X_test_cnn = X_test_fnn.view(-1,1,8,8)

test_loader_fnn = DataLoader(TensorDataset(X_test_fnn,y_test_t),batch_size=64,shuffle=False)
test_loader_cnn = DataLoader(TensorDataset(X_test_cnn,y_test_t),batch_size=64,shuffle=False)

label_fnn,preds_fnn = evaluate_on_test(FNN(),w_fnn,test_loader_fnn,"FNN")
label_cnn,preds_cnn = evaluate_on_test(CNN(),w_cnn,test_loader_cnn,"CNN")

def show_errors(labels,preds,X_data,name):
    error_idx = np.where(labels != preds)[0]
    if len(error_idx) > 0:
        fig,axes = plt.subplots(1,6,figsize=(15,3))
        for i,idx in enumerate(error_idx[:6]):
            axes[i].imshow(X_test[idx].reshape(8,8),cmap='gray')
            axes[i].set_title(f"True:{labels[idx]}Pred:{preds[idx]}")
            axes[i].axis('off')
        plt.suptitle(f'{name}Error Samples')
        plt.show()
    else:
        print(f'{name}没有错分样本！')

show_errors(label_fnn,preds_fnn,X_test,'FNN')
show_errors(label_cnn,preds_cnn,X_test,'CNN')