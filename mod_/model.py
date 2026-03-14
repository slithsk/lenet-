import torch
from torch import nn
class lenet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=nn.Conv2d(in_channels=1,out_channels=6,kernel_size=5,padding=2)
        self.sig=nn.Sigmoid()
        self.s2=nn.AvgPool2d(kernel_size=2,stride=2)
        self.c3=nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5)
        self.s4=nn.AvgPool2d(kernel_size=2,stride=2)
        self.flatten=nn.Flatten()
        self.f5=nn.Linear(400,120)
        self.f6=nn.Linear(120,84)
        self.f7=nn.Linear(84,10)
    def forward(self,x):
        x=self.s2(self.sig(self.c1(x)))
        x=self.s4(self.sig(self.c3(x)))
        x=self.flatten(x)
        x=self.sig(self.f5(x))
        x=self.sig(self.f6(x))
        x=self.f7(x)
        return x
if __name__=="__main__":
    device='cpu'
    model=lenet().to(device)
