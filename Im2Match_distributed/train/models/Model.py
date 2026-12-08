from torch import nn
from Im2Match.train.models.Model import Model

"""
backward yapmadan önce birden fazla kere forward yaptırırsan nn.Module elementi dışında yani procedure içinde örneğin
modeldeki 
"""

class ModelDistributed(nn.Module):
    def __init__(self,conf,lossfunc):

        super(ModelDistributed, self).__init__()

        self.model=Model(conf)
        self.lossfunc=lossfunc

    def forward(self,d):

        anchorembedding = self.model(d["anchorim"], d["anchormeta"])
        posembedding = self.model(d["posim"], d["posmeta"])
        negembedding = self.model(d["negim"], d["negmeta"])
        return self.lossfunc(anchorembedding,posembedding,negembedding)