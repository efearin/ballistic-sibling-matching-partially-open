from math import floor

def convdimchange(dim,ker,stride=1,pad=0,dil=1):
    return floor( (dim+2*pad-dil*(ker-1)-1)/stride +1)

def pooldimchange(dim,ker,stride=1,pad=0,dil=1): #maxpool
    return floor( (dim+2*pad-dil*(ker-1)-1)/stride +1)

def layerdimchange(dim,convparamslist:list,poolparamslist:list):
    outdim = dim
    for convparams, poolparams in zip(convparamslist,poolparamslist) :
        outdim = pooldimchange(convdimchange(outdim,convparams.kernel,convparams.stride,convparams.padding,convparams.dilation), poolparams.kernel,poolparams.stride,poolparams.padding,poolparams.dilation )
    return outdim