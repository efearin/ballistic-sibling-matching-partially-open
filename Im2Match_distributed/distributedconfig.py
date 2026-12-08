import socket
from Im2Match.train.utils.saveobj import saveobj,loadobj
import netifaces
import getpass
"""
distributed olanlara özel config bu configler eş değilde distributed augmentation ile distributed train arasında 
işlem yapılamaz
"""

class DistributedConfig:
    def __init__(self,noderank,allnodeaddrs,ispreprocessunified=True,path=None):
        if path is None:
            self.worldsize = len(allnodeaddrs)
            self.noderank = noderank
            self.nodeaddr = getpass.getuser()+"@"+netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
            self.allnodeaddrs = allnodeaddrs #order önemli aynı orderda olmalı
            self.ispreprocessunified=ispreprocessunified #False kullanma çalışmaz True olabilir şu an sadece mimari çok değişçek yoksa dataset içindeki
        else:
            self.load(path)

    def __eq__(self, other):
        return self.__dict__ == other.__dict__

    def save(self,path):
        saveobj(self.__dict__,path)

    def load(self,path):
        self.__dict__ = loadobj(path)
