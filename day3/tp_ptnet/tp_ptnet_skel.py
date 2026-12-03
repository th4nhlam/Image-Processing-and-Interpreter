# pyrefly: ignore[missing-import]
import numpy as np
import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
#from torch.autograd import Variable
# pyrefly: ignore[missing-import]
from torch.utils.data import DataLoader
from torch.utils import data
from PIL import Image 
import torchvision.transforms as transforms 
# pyrefly: ignore[missing-import]
from matplotlib import pyplot as plt
from os import listdir
from os import makedirs
from os.path import join
from os.path import exists
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


if torch.cuda.is_available():
    device = torch.device('cuda')
elif hasattr(torch, 'xpu') and torch.xpu.is_available():
    device = torch.device('xpu')
else:
    device = torch.device('cpu')

def visualize(x):
    # Creating figure
    fig = plt.figure(figsize = (10, 7))
    ax = plt.axes(projection ="3d")
     
    # Creating plot
    ax.scatter3D(x[:,0], x[:,1], x[:,2], color = "blue")
    plt.title("Point Set")
     
    # show plot
    plt.show()


class DatasetFromFolder(data.Dataset):
    def __init__(self, datadir):
        super(DatasetFromFolder, self).__init__()

        datadir1 = join(datadir,'00')
        filenames1 = [join(datadir1, x) for x in listdir(datadir1)]
        
        datadir2 = join(datadir,'01')
        filenames2 = [join(datadir2, x) for x in listdir(datadir2)]

        datadir3 = join(datadir,'02')
        filenames3 = [join(datadir3, x) for x in listdir(datadir3)]

        self.filenames = filenames1 + filenames2 + filenames3

    def __getitem__(self,index):
        name = self.filenames[index]
        input = torch.from_numpy(np.loadtxt(name).transpose(1,0)).type(torch.FloatTensor)

        target = torch.zeros([1], dtype=torch.long)
        if name.find("/00/") >= 0:
            target[0] = 0 #cylinder
        elif name.find("/01/") >=0:
            target[0] = 1 #rectangle
        elif name.find("/02/") >=0:
            target[0] = 2 #torus
        else :
            print("bug")
        
        return input, target

    def __len__(self):
        return len(self.filenames)


#transform
class MyTNet(nn.Module):
    def __init__(self, dim=3):
        super(MyTNet, self).__init__()
        self.dim = dim

        # Shared MLP on each point using 1D convolutions
        self.conv1 = nn.Conv1d(dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        # Fully connected layers after global max pooling
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, dim * dim)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)

        # 1. Shared MLP
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # 2. Global max pooling across points (dim 2)
        x = torch.max(x, 2, keepdim=False)[0]

        # 3. Fully connected layers
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # Adding to the identity matrix to initialize/bias towards identity transformation
        myidentity = torch.from_numpy(np.eye(self.dim, dtype=np.float32)).view(1, self.dim * self.dim).repeat(batch_size, 1)
        myidentity = myidentity.to(x.device)
        x = x + myidentity
        x = x.view(-1, self.dim, self.dim)

        return x


#PointNet
class MyPointNet(nn.Module):
    def __init__(self, dim=3, dimfeat=64, num_class=3):
        super(MyPointNet, self).__init__()
        self.dim = dim
        self.dimfeat = dimfeat

        # Spatial transformation for raw input points
        self.tnet_input = MyTNet(dim=dim)

        # First shared MLP
        self.conv1 = nn.Conv1d(dim, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, dimfeat, 1)
        self.bn2 = nn.BatchNorm1d(dimfeat)

        # Feature transformation to align intermediate features
        self.tnet_feat = MyTNet(dim=dimfeat)

        # Second shared MLP
        self.conv3 = nn.Conv1d(dimfeat, 128, 1)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, 1024, 1)
        self.bn4 = nn.BatchNorm1d(1024)

        # Classification MLP head
        self.fc1 = nn.Linear(1024, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.3)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, x):
        # x is of shape (B, 3, N)
        # 1. Input alignment
        trans_input = self.tnet_input(x)       # (B, 3, 3)
        x = torch.bmm(trans_input, x)          # (B, 3, N)

        # 2. First shared MLP
        x = F.relu(self.bn1(self.conv1(x)))    # (B, 64, N)
        x = F.relu(self.bn2(self.conv2(x)))    # (B, dimfeat, N)

        # 3. Feature alignment
        trans_feat = self.tnet_feat(x)         # (B, dimfeat, dimfeat)
        x = torch.bmm(trans_feat, x)           # (B, dimfeat, N)

        # 4. Second shared MLP
        x = F.relu(self.bn3(self.conv3(x)))    # (B, 128, N)
        x = F.relu(self.bn4(self.conv4(x)))    # (B, 1024, N)

        # 5. Global feature pooling (symmetric function: max pool over N points)
        x = torch.max(x, 2, keepdim=False)[0]  # (B, 1024)

        # 6. Classification MLP head
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = F.relu(self.bn_fc2(self.dropout(self.fc2(x))))
        x = self.fc3(x)                        # (B, num_class)

        return x

    

def main():
    myptnet = MyPointNet()
    print(device)
    if not exists('mypointnet.pt'):
        myptnet.to(device)
        
        num_epochs = 20
        num_w = 4  
        batch_s = 32
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(myptnet.parameters(), lr=0.001, momentum=0.9)
        
        # Loading data
        trainset = DatasetFromFolder("data/train")
        trainloader = DataLoader(trainset, num_workers=num_w, batch_size=batch_s, shuffle=True)
        losslog = []
        
        # Train
        for epoch in range(0, num_epochs):
            myptnet.train()
            running_loss = 0.0
            for i, data in enumerate(trainloader, 0):
                inputs, targets = data
                inputs = inputs.to(device)
                targets = targets.squeeze(1).to(device)

                optimizer.zero_grad()
                outputs = myptnet(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
            
            losslog.append(running_loss / len(trainloader))
            print(f"{epoch} Epoch - training loss:{losslog[-1]:.4f}")
        
        # Display the training loss curve
        plt.figure(figsize=(6,4))
        plt.yscale('log')
        plt.plot(losslog, label='loss ({:.4f})'.format(losslog[-1]))
        plt.xlabel("Epochs")
        plt.legend()
        plt.show()
        plt.close()
        
        torch.save(myptnet.state_dict(), 'mypointnet.pt')

    else:
        # Read the saved model
        myptnet.load_state_dict(torch.load('mypointnet.pt', map_location=device))
        myptnet.to(device)
        myptnet.eval()

    testset = DatasetFromFolder("data/test")
    testloader = DataLoader(testset, num_workers=4, batch_size=1, shuffle=False)

    gtlabels = []
    predlabels = []

    myptnet.eval()
    with torch.no_grad():
        for i, data in enumerate(testloader, 0):
            inputs, targets = data
            inputs = inputs.to(device)
            targets = targets.squeeze(1).to(device)

            outputs = myptnet(inputs)
            preds = outputs.argmax(dim=1)

            gtlabels.extend(targets.cpu().numpy())
            predlabels.extend(preds.cpu().numpy())

    cm = confusion_matrix(gtlabels, predlabels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['cylinder', 'rectangle', 'torus'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("PointNet Confusion Matrix")
    plt.show()


if __name__ == '__main__':
    main()

