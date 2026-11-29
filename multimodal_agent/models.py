"""Small CPU multimodal encoders and feature decoders."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

class DualEncoder(nn.Module):
    def __init__(self, dims, classes=0, latent=24):
        super().__init__()
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,latent)) for d in dims])
        self.decoders = nn.ModuleList([nn.Linear(latent,d) for d in dims])
        self.classifier = nn.Linear(latent,classes) if classes else None
    def forward(self, xs): return [F.normalize(m(x),dim=1) for m,x in zip(self.encoders,xs)]


class ImageCNN(nn.Module):
    def __init__(self,hidden,latent):
        super().__init__()
        self.network=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),
            nn.Linear(32*4*4,hidden),nn.ReLU(),nn.Linear(hidden,latent))
    def forward(self,x):return self.network(x.reshape(-1,1,32,32))


class PlannedDualEncoder(nn.Module):
    def __init__(self,dims,config,classes=0):
        super().__init__()
        self.config=deepcopy(config);latent=config['latent_dim']
        encoders=[]
        for dim,spec in zip(dims,config['encoders']):
            architecture=spec['architecture'];hidden=spec['hidden_dim']
            if architecture=='linear':encoder=nn.Linear(dim,latent)
            elif architecture=='mlp':encoder=nn.Sequential(nn.Linear(dim,hidden),nn.ReLU(),nn.Linear(hidden,latent))
            elif architecture=='cnn':
                if dim!=1024:raise ValueError('CNN requires 32x32 image pixels')
                encoder=ImageCNN(hidden,latent)
            else:raise ValueError('Unknown encoder')
            encoders.append(encoder)
        self.encoders=nn.ModuleList(encoders)
        self.decoders=nn.ModuleList([nn.Linear(latent,dim) for dim in dims])
        joint_dim=latent*(2 if config['fusion']['method']=='concat' else 1)
        self.classifier=nn.Linear(joint_dim,classes) if classes else None
    def fuse(self,z):
        joint=torch.cat(z,dim=1) if self.config['fusion']['method']=='concat' else (z[0]+z[1])/2
        return F.normalize(joint,dim=1)
    def forward(self,xs):return [F.normalize(model(x),dim=1) for model,x in zip(self.encoders,xs)]


def from_checkpoint(checkpoint):
    if 'configuration' in checkpoint:
        model=PlannedDualEncoder(checkpoint['input_dims'],checkpoint['configuration'],checkpoint['classes'])
    else:model=DualEncoder(checkpoint['input_dims'],checkpoint['classes'],checkpoint.get('latent_dim',24))
    model.load_state_dict(checkpoint['state_dict'])
    return model
