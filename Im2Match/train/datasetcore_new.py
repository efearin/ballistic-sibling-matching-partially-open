import torch
from torch.utils.data import Dataset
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


class DatasetCore(Dataset):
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

        self.conf = deepcopy(conf)
        self.sisters = sisters
        self.isvalortest = isvalortest

        self.samplerandstate = np.random.RandomState(self.conf.rand)

        self.caseids = sisters.stack().reset_index(drop=True) #all caseids in this df

        self.sistercouples=pd.read_pickle(conf.sistercouples)
        self.sistercouples = self.sistercouples[self.sistercouples.isin(list(self.caseids)).any(axis=1)] #TODO: bunlar SistersGpaph objesine çevrilebilir aslında preprocess altındaki
        self.sistercouples.reset_index(drop=True, inplace=True)

        self.metadf = pd.read_pickle(conf.metadf)
        self.metadf = self.metadf[self.metadf.caseid.isin(self.caseids)]
        self.metadf = self.metadf[["caseid"]+conf.metaorder]
        #df içinden çekmesi yavaş ondan dict halini oluşturup onu kullandık _preparefromsistercouplesmap içinde
        metadf_dict_tmp=self.metadf.set_index('caseid').T.to_dict('list')
        self.metadf_dict = {k: np.array(v)for k, v in metadf_dict_tmp.items()}

        if not conf.onlineaugmenter:
            self.augsuffixiterator = self.getaugsuffixcoupleiterator()
            self.currentaugsuffixpair= next(self.augsuffixiterator)
        else:
            self.augsuffixiterator = None
            self.currentaugsuffixpair=None


        self.tensordtype=torch.float16 if self.conf.usehalfprecision else torch.float32

        #self.numcpus = multiprocessing.cpu_count()
        self.numcpus = len(os.sched_getaffinity(0))


        if self.conf.holdallimgsinmemory or isvalortest:
            processes = []
            for i in range(conf.numofimforsinglecase):

                if self.conf.skiporiginals and i==0 and not self.isvalortest: continue #train ise _0 ları boşa tutma
                if i!=0 and self.isvalortest: continue #test veya val ise de augları geç tutma boşa sadece _0 olanları tut

                temp_caseids = self.caseids.copy() + "_" + str(i)
                for c in temp_caseids:
                    processes.append((self.conf.inputpath,c,self.conf.inpshape,self.conf.channelslicestobeused))

            with ProcessPoolExecutor(max_workers=self.numcpus) as executor:
                results = list(executor.map(constructorholdinmemory_parallelization, processes, chunksize=10))

            # None olanları (hatalı okumaları) filtrele
            valid_results = [r for r in results if r[1] is not None]
            if len(valid_results) < len(results):
                print(f"Uyarı: {len(results) - len(valid_results)} görsel okunamadı.")

            #df'ye çevir
            self.caseimgs = pd.DataFrame(valid_results, columns=["caseid", "img"])
            self.caseimgs.reset_index(drop=True, inplace=True)
            #dict olarak tut asıl bundan çağır lookup olarak df'den çağırmak görseli aşırı yavaş
            self.caseimgs_dict = dict(zip(self.caseimgs.caseid, self.caseimgs.img))

            #holdinmemory olmasa da ya da augmenter online olsa da validation ve test setleri orjinal görselleri dönüyor sürekli o yüzden val ve test set memoryde durabilir
            #test ya da validationsa sisters df'si şeklinde modele verilecek olanı dön sürekli tek sefer bu anlttakini hesaplayıp
            #test ve validation will use getsistersdfasmodelinput function
            if isvalortest:
                def _sistersmapper(caseid):
                    returnlist=[]

                    #aşağıdakiler yerine dict olanlarını kullandık hızlı olsun diye bir de pinledik memorye
                    #returnlist.append(torch.as_tensor( np.expand_dims(self.caseimgs[self.caseimgs.caseid == caseid+"_0"].img.item(),axis=0), dtype=self.tensordtype) ) #non augmented olanları kullanıyoruz sadece
                    #if self.conf.withmeta: returnlist.append(torch.as_tensor( np.expand_dims(self.metadf[self.metadf.caseid.isin([caseid])].drop("caseid", axis=1).values.squeeze(),axis=0).astype(np.float16 if self.conf.usehalfprecision else np.float32) ))

                    returnlist.append(torch.as_tensor(
                        np.expand_dims(self.caseimgs_dict[caseid+"_0"]/255, axis=0), #burada normalize et görseller depolanan normalize olmayan halleri
                        dtype=self.tensordtype).pin_memory())  # non augmented olanları kullanıyoruz sadece
                    if self.conf.withmeta: returnlist.append(torch.as_tensor(np.expand_dims(
                        self.metadf_dict[caseid],
                        axis=0).astype(np.float16 if self.conf.usehalfprecision else np.float32)).pin_memory())

                    return returnlist
                self.sistersdfasmodelinput = sisters.map(lambda x: _sistersmapper(x) if pd.notna(x) else np.nan)


        # isolated random seed için
        self.randstate = np.random.RandomState(conf.rand)
        self.shuffle()

        self.batch = conf.batch
        self.dflen=len(self.sistercouples)
        # self.length = floor(self.dflen/self.batch) if conf.lastpiece=="drop" else ceil(self.dflen/self.batch)
        self.length = ceil(self.dflen / self.batch)

        self.negativeperanchor = 1 #createmodelreferenceformining manipüle ediyor

    def getsistersdfasmodelinput(self):
        """validatin ve testte her epochta direkt bunu alıp metrikleri elde et data loader olarak iterate etme!!!"""
        return self.sistersdfasmodelinput

    def __len__(self):
        return self.dflen

    def __getitem__(self, idx):
        row = self.sistercouples.iloc[idx].copy()

        if self.conf.holdallimgsinmemory or self.isvalortest:
            row = self._preparefromsistercouplesmap_imsinmemory(row)
        else:
            argsofself = SimpleNamespace(**{
                "sisters": self.sisters,
                "negativeperanchor": self.negativeperanchor,
                "samplerandstate": self.samplerandstate,
                "possibleaugsuffixes": self.possibleaugsuffixes,
                "withmeta": self.conf.withmeta,
                "augsuffixiterator_isexist": self.augsuffixiterator is not None,
                "currentaugsuffixpair": self.currentaugsuffixpair,
                "inpshape": self.conf.inpshape,
                "metadf_dict": self.metadf_dict,
                "inputpath": self.conf.inputpath,
                "channelslicestobeused": self.conf.channelslicestobeused
            })
            row = self._preparefromsistercouplesmap_notimsinmemory(row, argsofself)

        # Tensörleri oluşturup dönüyoruz (Pin memory yapma, dışarıda yapılacak)
        returndict = {
            "anchorim": torch.as_tensor(row.im1 / 255, dtype=self.tensordtype),
            "anchormeta": None if not self.conf.withmeta else torch.as_tensor(row.meta1.astype(float),
                                                                              dtype=self.tensordtype),
            "posim": torch.as_tensor(row.im2 / 255, dtype=self.tensordtype),
            "posmeta": None if not self.conf.withmeta else torch.as_tensor(row.meta2.astype(float),
                                                                           dtype=self.tensordtype),
            "negim": torch.as_tensor(row.imnegative / 255, dtype=self.tensordtype),
            "negmeta": None if not self.conf.withmeta else torch.as_tensor(row.metanegative.astype(float),
                                                                           dtype=self.tensordtype)
        }
        return returndict

    def getaugsuffixcoupleiterator(self):
        #validation ya da test ise sürekli değişmemeli sabit gelmeli
        #TODO: train ya da val olduğunda eskisi gibi aslında tüm kombinasyonlar bir arada olabilir
        if self.isvalortest:
            self.possibleaugsuffixes=[0]
            while True:
                yield [0,0]

        #train ise sürekli değişmeli
        else:
            self.possibleaugsuffixes = list(range(self.conf.numofimforsinglecase))
            if self.conf.skiporiginals: self.possibleaugsuffixes.remove(0)
            allaugsuffixpairs=list(permutations(self.possibleaugsuffixes, 2))+[(x,x) for x in self.possibleaugsuffixes]
            augsuffixpairidx = 0
            while True:
                yield allaugsuffixpairs[augsuffixpairidx%len(allaugsuffixpairs)]
                augsuffixpairidx +=1

    def save(self,path):
        self.sisters.to_pickle(path+"sisters.pkl")
        self.sisters.to_csv(path + "sisters.csv",index=False)

    def preparefornextepoch(self):
        self.shuffle()
        if self.augsuffixiterator: self.currentaugsuffixpair = next(self.augsuffixiterator)

    def shuffle(self):
        self.sistercouples= shuffledf(self.sistercouples,self.randstate)




    def _preparefromsistercouplesmap_imsinmemory(self,row):

        negativesample = self.sisters[~self.sisters.isin([row.sister1, row.sister2]).any(axis=1)].sample(self.negativeperanchor,random_state=self.samplerandstate)
        #negativesample = self.availablesistersformining[~self.availablesistersformining.isin([row.sister1, row.sister2]).any(axis=1)].sample(self.negativeperanchor, random_state=self.samplerandstate)

        ### neg raw caseidler negaug _3 gibi suffixli augmented caseidler
        negs = [] #raw caseidler
        negaugs = [] #_3 gibi suffixli augmented caseidler
        for _, r in negativesample.iterrows():
            neg = r.dropna().sample(n=1, random_state=self.samplerandstate).values[0]
            negs.append(neg)
            negaugs.append(neg + "_" + str(random.choice(self.possibleaugsuffixes)))
        ##end

        if self.conf.withmeta:

            #df üzerinden search yavaş oluyor ondan başta dict yaptık
            #row["metanegative"] = self.metadf[self.metadf.caseid.isin(negs)].drop("caseid", axis=1).values.squeeze()
            #row["meta1"] = self.metadf[self.metadf.caseid == row.sister1].drop("caseid", axis=1).values.squeeze()
            #row["meta2"] = self.metadf[self.metadf.caseid == row.sister2].drop("caseid", axis=1).values.squeeze()

            row["metanegative"] = np.stack([self.metadf_dict[x] for x in negs])
            row["meta1"] = self.metadf_dict[row.sister1]
            row["meta2"] = self.metadf_dict[row.sister2]

        if self.augsuffixiterator: #online augmenter yok
            row["sister1"] = row["sister1"] + "_" + str(self.currentaugsuffixpair[0])
            row["sister2"] = row["sister2"] + "_" + str(self.currentaugsuffixpair[1])
            row["sisternegative"] = negaugs

            #ims already in memory
            # Bu df'den çekme kısmı yavaştı ondan dict olarak tuttuğumuz caseimgs_dict üzerinden tarama ile çekicez
            # row["im1"] = self.caseimgs[self.caseimgs.caseid == row.sister1]["img"].values[0]
            # row["im2"] = self.caseimgs[self.caseimgs.caseid == row.sister2]["img"].values[0]
            # row["imnegative"] = np.stack(self.caseimgs[self.caseimgs.caseid.isin(negaugs)]["img"])
            #dict üzerinden çekme
            row["im1"] = self.caseimgs_dict[row.sister1]
            row["im2"] = self.caseimgs_dict[row.sister2]
            row["imnegative"] = np.stack([self.caseimgs_dict[x] for x in row.sisternegative])

        else:#online augmenter var
            row["im1"] = self.resizenp(self.conf.onlineaugmenter(row["sister1"])[0], self.conf.inpshape[1:])
            row["im2"] = self.resizenp(self.conf.onlineaugmenter(row["sister2"])[0], self.conf.inpshape[1:])
            row["sisternegative"] =negs
            row["imnegative"] = np.stack(list(map(lambda x:self.resizenp(self.conf.onlineaugmenter(x)[0], self.conf.inpshape[1:]) , negs)))

        return row

    @staticmethod
    def _preparefromsistercouplesmap_notimsinmemory(row,argsofself):
        """

        Args:
            row:
            self: simple namespace ya da Dataset formatında ama sadece statik veri tutar şekilde yani

        Returns:

        """


        negativesample = argsofself.sisters[~argsofself.sisters.isin([row.sister1, row.sister2]).any(axis=1)].sample(argsofself.negativeperanchor,random_state=argsofself.samplerandstate)
        #negativesample = self.availablesistersformining[~self.availablesistersformining.isin([row.sister1, row.sister2]).any(axis=1)].sample(self.negativeperanchor, random_state=self.samplerandstate)

        ### neg raw caseidler negaug _3 gibi suffixli augmented caseidler
        negs = [] #raw caseidler
        negaugs = [] #_3 gibi suffixli augmented caseidler
        for _, r in negativesample.iterrows():
            neg = r.dropna().sample(n=1, random_state=argsofself.samplerandstate).values[0]
            negs.append(neg)
            negaugs.append(neg + "_" + str(random.choice(argsofself.possibleaugsuffixes)))
        ##end

        if argsofself.withmeta:

            #df üzerinden search yavaş oluyor ondan başta dict yaptık
            #row["metanegative"] = self.metadf[self.metadf.caseid.isin(negs)].drop("caseid", axis=1).values.squeeze()
            #row["meta1"] = self.metadf[self.metadf.caseid == row.sister1].drop("caseid", axis=1).values.squeeze()
            #row["meta2"] = self.metadf[self.metadf.caseid == row.sister2].drop("caseid", axis=1).values.squeeze()

            row["metanegative"] = np.stack([argsofself.metadf_dict[x] for x in negs])
            row["meta1"] = argsofself.metadf_dict[row.sister1]
            row["meta2"] = argsofself.metadf_dict[row.sister2]

        if argsofself.augsuffixiterator_isexist: #online augmenter yok
            row["sister1"] = row["sister1"] + "_" + str(argsofself.currentaugsuffixpair[0])
            row["sister2"] = row["sister2"] + "_" + str(argsofself.currentaugsuffixpair[1])
            row["sisternegative"] = negaugs

            #ims not in memory read all (! constructor içindeki holdinmemory veya train test ise hold in memory için olan okuma ile aynı olmak zorunda bu)

            row["im1"]  = readinpim(argsofself.inputpath,row.sister1,argsofself.inpshape,argsofself.channelslicestobeused)
            row["im2"] = readinpim(argsofself.inputpath,row.sister2,argsofself.inpshape,argsofself.channelslicestobeused)
            row["imnegative"] = np.stack(list(map(lambda x: readinpim(argsofself.inputpath,x,argsofself.inpshape,argsofself.channelslicestobeused), negaugs)))

            # row["im1"] = self.readim(row.sister1)
            # row["im2"] = self.readim(row.sister2)
            # row["imnegative"] = np.stack(list(map(lambda x: self.readim(x), negaugs)))

        else:#online augmenter var
            row["im1"] = self.resizenp(self.conf.onlineaugmenter(row["sister1"])[0], self.conf.inpshape[1:])
            row["im2"] = self.resizenp(self.conf.onlineaugmenter(row["sister2"])[0], self.conf.inpshape[1:])
            row["sisternegative"] =negs
            row["imnegative"] = np.stack(list(map(lambda x:self.resizenp(self.conf.onlineaugmenter(x)[0], self.conf.inpshape[1:]) , negs)))

        return row

def shuffledf(df,rand):
    return df.sample(frac=1, random_state=rand).reset_index(drop=True)

def resizenp(im:np.ndarray,outshape:list[int]):
    """

    Args:
        im: channelxheightxwidth
        outshape: [height,width] fonksiyonun outshapei bu

    Returns:

    """

    im= np.transpose(im, (1, 2, 0)) #okuyup heightxw,dthxchannel'a çevir
    im= cv2.resize(im, outshape,interpolation = cv2.INTER_NEAREST)
    if len(im.shape) == 2:
        return np.expand_dims(im, axis=0)
    else:
        return np.array(im).transpose(2, 0, 1)
    #return np.array(im).transpose(2, 0, 1)

def readinpim(path,caseid,inpshape,channelslicestobeused,applynormalization=False):
    """

    Args:
        path:
        caseid:
        inpshape:
        channelslicestobeused:
        applynormalization: memoryde tutarken normalize etme modele vermeden hemen önce normalize et batchi sadece yoksa 8 bit olan görsel 64 bit floating point olarak saklanmaya başlıyor

    Returns:

    """
    i=np.load(path + caseid + ".npy")
    i = np.concatenate([i[s] for s in channelslicestobeused], axis=0)
    i = resizenp(i,inpshape[1:])
    if applynormalization: i=i/255
    return i

def constructorholdinmemory_parallelization(args):
    """
    modelin inputlarını memoryde tutacaksak paralel okuyoruz bu onun için
    contructor içinden çağırılıyor sadece
    readinpim yapıyor aslında ama caseid başına eklenmiş olarak dönüyor sonrasında index tutsun diye sadece

    applynormalization=False olarak istiyoruz yoksa 8 bit görsel pikselleri 64 bit floating point olarak tutulmaya başlanıp memoryi patlatıyor
    batchi hazırladıktan sonra output etmeden hemen önce normalize edip böl 255'e

    Args: inppath, caseid, suffix, inpshape sırasında olmalı
        args:

    Returns:

    """
    inppath, caseid, inpshape, channelslicestobeused = args
    return (caseid, readinpim(inppath,caseid,inpshape,channelslicestobeused,applynormalization=False))
    pass

