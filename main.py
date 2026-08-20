import torch
import numpy as np
import matplotlib as mlb
import pandas as pd
import argparse
from torch.utils.data import TensorDataset, DataLoader 

data_Train = pd.read_csv("MNIST Dataset/mnist_train.csv")
data_Test = pd.read_csv("MNIST Dataset/mnist_test.csv")

x_train = data_Train.drop("label", axis = 1 ).values
y_train = data_Train["label"].values
x_test = data_Test.drop("label", axis = 1).values 
y_test = data_Test["label"].values 

x_train = torch.tensor(x_train, dtype = torch.float32)/255
y_train = torch.tensor(y_train, dtype = torch.long) 
x_test = torch.tensor(x_test, dtype = torch.float32)/255
y_test = torch.tensor(y_test, dtype = torch.long)

train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)


def dataloader (dataset, batch_size): 
    loader = DataLoader(
        dataset, 
        batch_size
    ) 
    return loader

class NeuralNetwork(torch.nn.Module): 
    def __init__(self): 
        super().__init__()
        self.layer1 = torch.nn.Linear(784,256)
        self.layer2 = torch.nn.Linear(256,128)
        self.layer3 = torch.nn.Linear(128,64)
        self.layer4 = torch.nn.Linear(64,10)

    def forward(self, x): 
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.relu(self.layer3(x))
        x = self.layer4(x)
        return x
model = NeuralNetwork()
def getaccuracy(x,y):
    predictions = torch.argmax(x, axis=1)
    accuracy = torch.mean((predictions==y).float())
    return accuracy
def training(loader, num_epochs, lr, batch_size): 
    loss_fn = torch.nn.CrossEntropyLoss()
    dataset = loader(train_dataset, batch_size)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr
    )   
    for epochs in range(num_epochs): 
        for x_train, y_train in dataset: 
            z = model(x_train)
            accuracy = getaccuracy(z,y_train)
            loss = loss_fn(z,y_train)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Current Epoch: {epochs + 1} with Accuracy: {accuracy}")
            

def testing(loader, batch_size): 
    model.eval()
    dataset = loader(test_dataset, batch_size)
    total_accuracy = 0
    for x_test, y_test in dataset: 
        z = model(x_test)
        batch_accuracy = getaccuracy(z, y_test)
        total_accuracy += batch_accuracy
    final_accuracy = total_accuracy/len(dataset)
    print(f"Overall Testing Accuracy: {final_accuracy}")



parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default = 5)
parser.add_argument("--lr", type=float, default = 0.01)
parser.add_argument("--batch_size", type=int, default = 100)
args = parser.parse_args()

training(dataloader, args.epochs, args.lr, args.batch_size)
testing(dataloader, args.batch_size)
