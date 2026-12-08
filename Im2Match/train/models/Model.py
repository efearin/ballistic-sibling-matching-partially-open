from torch import nn,concatenate,manual_seed
from .seblock import SEBlock2D
from copy import deepcopy
from Im2Match.train.models.prestructuredmodels import *

class Model(nn.Module):
    #TODO: self attention block integration is missing
    def __init__(self,conf):
        super(Model, self).__init__()

        manual_seed(conf.rand)
        
        self.conf = deepcopy(conf)
        self.convmodel = getconvmodel(conf)
        self.linmodel = getlinearmodel(conf)
        if "usehalfprecision" in vars(conf) and conf.usehalfprecision: self.half()


    def forward(self,im,meta=None):
        """

        Args:
            im: batch,channel,height,width
            meta: batch,self.conf.metalen

        Returns:

        """

        out = self.convmodel(im)
        if self.conf.withmeta:
            out=concatenate([out,meta],dim=1)
        out = self.linmodel(out)
        if "useoutlayernormalization" in vars(self.conf) and self.conf.useoutlayernormalization:
            return nn.functional.normalize(out,p=2,dim=1) #bu normalizasyonu burdan çıkarma dataset içindeki hardmining de bunu kullanıyor
        return out



def getconvmodel(conf):
    if conf.useprestructuredconvmodel:
        if conf.useprestructuredconvmodel=="densenet": return getdensenetconvmodel()

    else:
        """cnn model dims (batch channel hight width)"""
        modules = []  # list olarak sequenceyi oluştur
        for param in conf.convlayersparams.values():
            modules += getconvlayer(param.inpshape, param.midshape, param.outshape, param.convparam,
                                    param.norm, param.activation,param.maxpoolparam,
                                    param.sereduction, param.dropoutp )

        if conf.endofconvisadaptivepool: # channel,y,x alıp channel,1,1 çıkartıyor
            #modules+=[nn.AdaptiveAvgPool2d((1, 1))] average pooldansa maxpool daha iyi alttakini yaptık
            modules += [nn.AdaptiveMaxPool2d((1, 1))]

        modules += [nn.Flatten(start_dim=1)]
        return nn.Sequential(*modules)


def getconvlayer(inshape,midshape, outshape,convparam, norm, activation, maxpoolparam, sereduction, dropoutp):
    conv = [nn.Conv2d(inshape[0], outshape[0],
                              kernel_size=convparam.kernel,
                              stride=convparam.stride,
                              padding=convparam.padding,
                              dilation=convparam.dilation)]
    if norm is not None:
        conv += [nn.BatchNorm2d(outshape[0]) if norm=="batch" else nn.LayerNorm(midshape)]
    conv += [getactivation(activation), nn.MaxPool2d(kernel_size=maxpoolparam.kernel,
                                                             stride=maxpoolparam.stride,
                                                             padding=maxpoolparam.padding,
                                                             dilation=maxpoolparam.dilation)]
    if sereduction is not None:
        conv += [SEBlock2D(outshape[0], sereduction)]
    if dropoutp is not None:
        conv += [nn.Dropout(p=dropoutp)]

    return conv

def getactivation(activationname): #used by Node only TODO: bu inplace kalmış yukarıdaki gibi yapabilirsin bunu da daha sonra
    if activationname == "relu":
        return nn.ReLU()
    elif activationname == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.2)
    elif activationname == "sigmoid":
        return nn.Sigmoid()

def getlinearmodel(conf):
    """
    first dim batch ona göre unflatten edip yollaman gerekebilir
    triangle olarak azaltıyor otomatik olarak sonuda output belli bir uzunluktaki shape e düşene kadar
    :param imgsize:
    :param config:
    :return:
    """

    modules = []  # list olarak sequenceyi oluştur
    for param in conf.fclayersparams.values():
        modules += [nn.Linear(param.inplen,param.outlen)]
        if param.norm is not None:
            modules += [nn.BatchNorm1d(param.outlen) if param.norm=="batch" else nn.LayerNorm(param.outlen)]
        if param.activation is not None:
            modules += [getactivation(param.activation)]
        if param.dropoutp is not None:
            modules += [nn.Dropout(p=param.dropoutp)]



    return nn.Sequential(*modules)


