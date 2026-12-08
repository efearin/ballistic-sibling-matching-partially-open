import torch
from anaconda_navigator.api.external_apps.validation import iterable_items
from math import ceil,floor

from Im2Match.train.dataset_new import gettraintestiters
from Im2Match.train.dataset_new import DataSet

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from Im2Loc.train.dataset import DataSet as I2LDataset


class DataSetDistributed:
    def __init__(self,dataset:"DataSet | I2LDataset",rank,worldsize,droplast=False,nodelogger=None):
        """
        wrap ederken makinalar bazında droplast yapıyor!! aynı sayıda makinanın eğitime dahil edilmesi kıyaslama ne kadar hızlı öğreniyor şeklinde yapılacaksa önemkli
        Args:
            dataset:
            rank:
            worldsize:
        """
        self.nodelogger = nodelogger
        self.dataset = dataset
        self.rank = rank
        self.worldsize = worldsize
        self.dflen = len(self.dataset)
        self.length = floor(len(self.dataset) / worldsize)  if droplast \
                else ceil(len(self.dataset) / worldsize) #sona gelince baştan devam etsin diyoruz fill
        if self.nodelogger is not None: self.nodelogger(f"dataset length: {self.length}, dataset dflen: {self.dflen}, dataset.dataset dflen: {self.dataset.dflen}","df")

    def __len__(self):
        return self.length

    def __iter__(self):
        self.idx = 0
        return self

    def __getitem__(self, item):

        if type(item)==int:

            if item>=self.length:
                raise IndexError

            dfidx = (item*self.worldsize+self.rank)%self.dflen
            if self.nodelogger is not None: self.nodelogger(f"dfidx {dfidx}","df")
            return self.dataset[ dfidx ]

        else:

            if item.start>=self.length or item.stop>=self.length:
                raise IndexError

            for xidx,x in range(item.start,item.stop):
                dfidx = (x * self.worldsize + self.rank) % self.dflen
                if xidx == 0: d = self.dataset[dfidx]
                else: d = {k: torch.cat([d[k], v], dim=0) for k, v in self.dataset[dfidx].items() if v is not None}
            return d



    def preparefornextepoch(self):
        self.dataset.preparefornextepoch()

    def __next__(self):

        if self.idx<self.length:
            self.idx+=1
            return self[self.idx-1]

        else:
            self.preparefornextepoch()
            raise StopIteration

def gettraintestitersdistributed(conf,rank,worldsize,nodelogger=None):

    return ( DataSetDistributed(x,rank, worldsize, nodelogger=nodelogger) if x is not None else None for x in  gettraintestiters(conf)  )




