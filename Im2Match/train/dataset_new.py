import os
import random
from types import SimpleNamespace

import torch
import numpy as np
import pandas as pd
from math import ceil,floor,gcd
from itertools import permutations, chain
import cv2
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
#import swifter
import itertools
import operator
from Im2Match.train.datasetcore_new import DatasetCore,shuffledf
from torch.utils.data import DataLoader


from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from models.Model import Model
    from .loss import Loss


#TODO: use cudf to pass all data to gpu but it needs 16gb or higher gpu memo not four your comp.


# noinspection PyPackageRequirements
class DataSet():

    def __init__(self,conf,sisters,isvalortest=False):
        """
        validation veya test ise hep orjinal görselleri dönüyor sadece hep de orjinaller momeryde tutuluyor
        train ise ve skiporiginal ise (config oluşturulurken karar veriliyor) o zaman da sadece augmentationları kullanıyor
        fill şeklinde hep son batch size düşükse baştan devam ediyor batchsize tamamlanana kadar

        Args:
            conf:
            sisters:
            isvalortest:
        """
        self.conf=deepcopy(conf)


        ##mining ise düzenlenecek model verildiğinde bunlar
        self.model=None #model objesi
        self.lossfunc=None #loss objesi
        #self.availablesistersformining=None #bunu kullanma
        #end

        self.datasetcore = DatasetCore(conf,sisters,isvalortest)

        # PyTorch'un paralel veri getiricisini buraya kuruyoruz!
        # num_workers'ı bilgisayarının çekirdek sayısına göre ayarlayabilirsin (örn: 4)
        self.dataloader = DataLoader(
            self.datasetcore,
            batch_size=self.conf.batch,
            shuffle=False,  # Shuffle'ı datasetcore kendi içinde yapıyor zaten
            num_workers=len(os.sched_getaffinity(0)) if not (conf.holdallimgsinmemory or isvalortest) else 0,
            pin_memory=True,
            drop_last=False  # Son batch eksikse at
        )
        self.dataloader_iter = None

    def getsistersdfasmodelinput(self):
        """validatin ve testte her epochta direkt bunu alıp metrikleri elde et data loader olarak iterate etme!!!"""
        return self.datasetcore.getsistersdfasmodelinput()

    def createmodelreferenceformining(self,model:"Model",lossfunc:"Loss"):
        """sadece hard mining yapılacaksa ve train setiyse bunu ver diğerlerinde asla verme
         distance fonksiyon direkt loss classı içindekini ver direkt iki input alıp aralarındaki uzaklığı hesaplıyor bu fonksiyon"""

        self.model=model
        self.modeldevice = next(model.parameters()).device
        self.lossfunc=lossfunc
        if type(self.conf.usemining) ==tuple : self.datasetcore.negativeperanchor = min(self.conf.usemining[1],len(self.datasetcore.sisters)-1)
        #bu aşağıdaki distributed augmentation unified olmadan yapılıyorsa her makina kendi data parçasına sahipse diye lazım
        #self.availablesistersformining = self.sisters[self.sisters.isin(pd.read_pickle(self.conf.imgdf).caseid.str.split("_").str[0].unique()).any(axis=1)]




    def __getitem__(self, item):
        """
        self.imgcouples üzerinden
        Args:
            item:

        Returns:

        """

        returndict =self.datasetcore.__getitem__(item)

        if self.model is not None:

            """hard mining"""
            """sadece train sette olacağı için önce evale al sonra geri traine al modeli"""
            prev_mode = self.model.training
            self.model.eval()

            with torch.no_grad():

                anchorembed = self.model(returndict["anchorim"].to(self.modeldevice, non_blocking=True), None if returndict["anchormeta"] is None else returndict["anchormeta"].to(self.modeldevice, non_blocking=True)).to("cpu")

                #negembed hesabını chunkise yap aşağıdaki gibiydi normalde
                #negembed = self.model(returndict["negim"].to(self.modeldevice, non_blocking=True), None if returndict["negmeta"] is None else returndict["negmeta"].to(self.modeldevice, non_blocking=True)).to("cpu")
                neg_im_gpu = returndict["negim"].to(self.modeldevice, non_blocking=True)
                neg_meta_gpu = returndict["negmeta"].to(self.modeldevice, non_blocking=True) if returndict["negmeta"] is not None else None
                chunk_size = self.conf.batch*2  # GPU VRAM'ine göre 16, 32 veya 64 yapılabilir
                negembed_list = []
                for i in range(0, neg_im_gpu.size(0), chunk_size):
                    im_chunk = neg_im_gpu[i:i + chunk_size]
                    meta_chunk = neg_meta_gpu[i:i + chunk_size] if neg_meta_gpu is not None else None
                    chunk_embed = self.model(im_chunk, meta_chunk).to("cpu")
                    negembed_list.append(chunk_embed)
                negembed = torch.cat(negembed_list, dim=0)


                _, negdists = self.lossfunc.getalldistances(anchorembed, None, negembed)

                if self.conf.usemining[0] == "hard":
                    hard_neg_indices = torch.argmin(negdists, dim=1)  # En yakın negatif
                    returndict["negim"] = returndict["negim"][hard_neg_indices].clone() #clone önemli yoksa tamamını tutmaya devam ediyor clone al küçülsün sonra arkada silinsin diğeri
                    if self.conf.withmeta: returndict["negmeta"] = returndict["negmeta"][hard_neg_indices]

                else: #semihard
                    posembed = self.model(returndict["posim"].to(self.modeldevice, non_blocking=True),None if returndict["posmeta"] is None else returndict["posmeta"].to(self.modeldevice, non_blocking=True)).to("cpu")
                    posdists,_ = self.lossfunc.getpairdistance(anchorembed,posembed,None)

                    #TODO:BURADASIN

                    # Create a mask to identify valid semi-hard negatives
                    valid_neg_mask = (negdists > posdists.unsqueeze(1)) & (negdists < (posdists + self.lossfunc.conf.margin).unsqueeze(1))

                    # Replace invalid indices with a large value to exclude them from selection
                    neg_dists_masked = negdists.clone()
                    neg_dists_masked[~valid_neg_mask] = float('inf')

                    # Select the closest valid semi-hard negative if any exist, otherwise select the hardest negative
                    semi_hard_neg_indices = torch.argmin(neg_dists_masked, dim=1)

                    # Check if no valid semi-hard negatives exist for some anchors
                    no_valid_semi_hard = (neg_dists_masked == float('inf')).all(dim=1)
                    if no_valid_semi_hard.any():
                        # Replace infs with the closest negative for those anchors
                        hardest_neg_indices = torch.argmin(negdists, dim=1)
                        semi_hard_neg_indices[no_valid_semi_hard] = hardest_neg_indices[no_valid_semi_hard]

                    # Update the negative samples to use semi-hard negatives
                    returndict["negim"] = returndict["negim"][semi_hard_neg_indices].clone() #clone önemli yoksa tamamını tutmaya devam ediyor clone al küçülsün sonra arkada silinsin diğeri
                    if self.conf.withmeta:
                        returndict["negmeta"] = returndict["negmeta"][semi_hard_neg_indices].clone() #clone önemli yoksa tamamını tutmaya devam ediyor clone al küçülsün sonra arkada silinsin diğeri


            if prev_mode: self.model.train()


        return returndict

    def __len__(self):
        return len(self.dataloader)

    def __iter__(self):
        self.datasetcore.idx = 0
        self.dataloader_iter = iter(self.dataloader)
        return self

    def __next__(self):
        try:
            # Arka planda paralel çalışan DataLoader'dan hazır batch'i çekiyoruz
            returndict = next(self.dataloader_iter)
        except StopIteration:
            # Epoch bitti, iç dataset'i sonraki epoch için hazırla ve durdur
            self.datasetcore.preparefornextepoch()
            raise StopIteration

            # ------ MINING MANTIĞI BURADA BAŞLIYOR ------
        if self.model is not None:
            prev_mode = self.model.training
            self.model.eval()

            with torch.no_grad():
                # returndict["anchorim"] vb. artık [Batch_Size, C, H, W] boyutunda geldi
                anchor_im_gpu = returndict["anchorim"].to(self.modeldevice, non_blocking=True)
                anchor_meta_gpu = returndict["anchormeta"].to(self.modeldevice, non_blocking=True) if returndict[
                                                                                                          "anchormeta"] is not None else None

                anchorembed = self.model(anchor_im_gpu, anchor_meta_gpu).to("cpu")

                # DİKKAT: negim [Batch_Size, Negative_Count, C, H, W] şeklinde gelir.
                # Modele sokmak için önce Batch ile Negative_Count'u birleştiriyoruz:
                B, K, C, H, W = returndict["negim"].shape
                flat_neg_im = returndict["negim"].view(B * K, C, H, W).to(self.modeldevice, non_blocking=True)

                if self.conf.withmeta:
                    _, _, meta_dim = returndict["negmeta"].shape
                    flat_neg_meta = returndict["negmeta"].view(B * K, meta_dim).to(self.modeldevice, non_blocking=True)
                else:
                    flat_neg_meta = None

                # Chunking mantığı (Aynı kalıyor, GPU belleğini korumak için)
                chunk_size = self.conf.batch * 2
                negembed_list = []
                for i in range(0, flat_neg_im.size(0), chunk_size):
                    im_chunk = flat_neg_im[i:i + chunk_size]
                    meta_chunk = flat_neg_meta[i:i + chunk_size] if flat_neg_meta is not None else None
                    chunk_embed = self.model(im_chunk, meta_chunk).to("cpu")
                    negembed_list.append(chunk_embed)

                # Çıktıyı tekrar [Batch_Size, Negative_Count, Embed_Dim] formatına geri getiriyoruz
                negembed = torch.cat(negembed_list, dim=0)
                negembed = negembed.view(B, K, -1)

                # Distances
                _, negdists = self.lossfunc.getalldistances(anchorembed, None, negembed)

                if self.conf.usemining[0] == "hard":
                    # Her satır (batch) için en zor negatifi seç (dim=1)
                    hard_neg_indices = torch.argmin(negdists, dim=1)

                    # Seçilen indeksleri batch'ten ayıkla
                    batch_indices = torch.arange(B)
                    returndict["negim"] = returndict["negim"][batch_indices, hard_neg_indices].clone()
                    if self.conf.withmeta:
                        returndict["negmeta"] = returndict["negmeta"][batch_indices, hard_neg_indices].clone()

                else:  # semihard mantığın (Senin orijinal kodunla çok benzer)
                    pos_im_gpu = returndict["posim"].to(self.modeldevice, non_blocking=True)
                    pos_meta_gpu = returndict["posmeta"].to(self.modeldevice, non_blocking=True) if returndict[
                                                                                                        "posmeta"] is not None else None

                    posembed = self.model(pos_im_gpu, pos_meta_gpu).to("cpu")
                    posdists, _ = self.lossfunc.getpairdistance(anchorembed, posembed, None)

                    valid_neg_mask = (negdists > posdists.unsqueeze(1)) & (
                                negdists < (posdists + self.lossfunc.conf.margin).unsqueeze(1))
                    neg_dists_masked = negdists.clone()
                    neg_dists_masked[~valid_neg_mask] = float('inf')

                    semi_hard_neg_indices = torch.argmin(neg_dists_masked, dim=1)
                    no_valid_semi_hard = (neg_dists_masked == float('inf')).all(dim=1)

                    if no_valid_semi_hard.any():
                        hardest_neg_indices = torch.argmin(negdists, dim=1)
                        semi_hard_neg_indices[no_valid_semi_hard] = hardest_neg_indices[no_valid_semi_hard]

                    batch_indices = torch.arange(B)
                    returndict["negim"] = returndict["negim"][batch_indices, semi_hard_neg_indices].clone()
                    if self.conf.withmeta:
                        returndict["negmeta"] = returndict["negmeta"][batch_indices, semi_hard_neg_indices].clone()

            if prev_mode: self.model.train()

        else:
            # Mining yoksa, ilk negatifleri al geç (Batch formatını bozmadan)
            returndict["negim"] = returndict["negim"][:, 0, :, :, :]
            if self.conf.withmeta:
                returndict["negmeta"] = returndict["negmeta"][:, 0, :]

        return returndict

    def save(self,path):
        self.datasetcore.save(path)


def sortdf(df:pd.DataFrame) ->pd.DataFrame:
    """
    verilen df de önce her satırı kendi içinde sort ediyor sonra ilk sütuna göre df'yi sort ediyor
    özellikle distributed yapılanlarda tüm makinalarda aynı df olduğuna emin olmak için öenmli bu
    genelde sisterlar için flan kullanılıyor buna metayı flan verme metayı direkt caseid'ye göre sırala geç
    çok sütunlu her sütununda caseid olan dataframeler için
    Args:
        df:

    Returns:

    """

    # 1. Satır bazında sıralama
    def sort_row(row):
        non_nulls = sorted([x for x in row if pd.notnull(x)])  # None olmayanları sırala
        nulls = [np.nan] * (len(row) - len(non_nulls))  # Kalan kısmı NaN ile doldur
        return non_nulls + nulls

    colnames = df.columns

    # Satır bazında sıralama yap
    df = df.apply(sort_row, axis=1, result_type='expand')

    # 2. İlk sütuna göre tüm DataFrame'i sıralama
    df = df.sort_values(by=0, ignore_index=True)

    df.columns = colnames

    return df

def gettraintestsisters(conf):
    """distributed için gettraintestiters içinden ayrıldı geri sokma"""

    sisters = pd.read_pickle(conf.sistersdf)

    if conf.usesubset:
        sisterstobeused = pd.read_pickle(f'../dataset_offline/preparedsubsets/{conf.usesubset}/all.pkl')
        sistersmsk = sisters.isin(sisterstobeused.values)
        sisters = sisters[sistersmsk.any(axis=1)]

    sisters = sisters.dropna(how='all', axis=1) #tamamı NaN olan column oluştuysa o columnu at

    sisters =sortdf(sisters)
    sisters = shuffledf(sisters,conf.rand)

    stricttesttype = type(conf.usestricttestset)
    if stricttesttype==str or stricttesttype==pd.Series :

        if stricttesttype==str and conf.usestricttestset.endswith('.txt'):
            stricttestset = pd.Series(open(conf.usestricttestset, 'r', encoding='utf-8').read().splitlines()).sort_values()
        elif stricttesttype==str and conf.usestricttestset.endswith('.pkl'):
            stricttestset = pd.read_pickle(conf.usestricttestset)
        elif stricttesttype==pd.Series:
            stricttestset =  conf.usestricttestset

        testmsk = sisters.isin(stricttestset.tolist()).any(axis=1)
        testsisters = sisters[testmsk]
        trainvalsisters = sisters[~testmsk]
        trainvalsisters=trainvalsisters.reset_index(drop=True)
        trainend=ceil(conf.trainpercent*len(sisters))
        trainsisters = trainvalsisters.iloc[:trainend]
        valsisters = trainvalsisters.iloc[trainend:]
        trainsisters.reset_index(drop=True, inplace=True)
        valsisters.reset_index(drop=True, inplace=True)

    else:
        if conf.numofdata is not None:
            sisters = sisters.head(n=conf.numofdata)

        trainend=ceil(conf.trainpercent*len(sisters))

        if conf.validationpercent!=0:
            valend = trainend+ceil(conf.validationpercent*(len(sisters)-trainend))

        trainsisters = sisters[:trainend].reset_index(drop=True)
        if conf.validationpercent != 0:
            valsisters = sisters[trainend:valend].reset_index(drop=True)
            testsisters=sisters[valend:].reset_index(drop=True)
        else:
            testsisters=sisters[trainend:].reset_index(drop=True)

    return trainsisters,valsisters if conf.validationpercent != 0 else None,testsisters

def gettraintestiters(conf):

    trainsisters,valsisters,testsisters = gettraintestsisters(conf)

    return (DataSet(conf,trainsisters),
        DataSet(conf,valsisters,True) if valsisters is not None else None,
        DataSet(conf,testsisters,True))

