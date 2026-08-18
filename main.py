import torch
import numpy as np
import matplotlib as mlb
import pandas as pd
from torch.utils.data import Dataset, Dataloader 

data_Train = pd.read_csv("C:\Users\LENOVO\Documents\vscode\torch-mnist\MNIST Dataset\mnist_train.csv")
data_Test = pd.read_csv("C:\Users\LENOVO\Documents\vscode\torch-mnist\MNIST Dataset\mnist_test.csv")

x_train = data_Train.drop("label", axis = 1 ).values
y_train = data_Train("label").values
x_test = data_Train.drop("label", axis = 1).values 
y_test = data_Train("label").values 

x_train = torch.tensor(x_train, dtype = float, requires_grad=True)
y_train = torch.tensor(y_train, dtype = int, requires_grad = True)
x_test = torch.tensor(x_test, dtype = float, requires_grad = True) 
y_test = torch.tensor(y_test, dtype = int, requires_grad = True)

train_dataset = torch.utils.Dataset(x_train, y_train)
test_dataset = torch.utils.Dataset(x_test, y_test)

def dataloader (dataset, batch_size): 
    loader = Dataloader(
        dataset, 
        batch_size
    ) 
    return loader