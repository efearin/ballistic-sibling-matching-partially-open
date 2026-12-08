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

        self.conf = deepcopy(conf)
        self.sisters = sisters
        self.isvalortest = isvalortest

        ##mining ise düzenlenecek model verildiğinde bunlar
        self.model=None #model objesi
        self.lossfunc=None #loss objesi
        self.samplerandstate = np.random.RandomState(self.conf.rand)
        self.miningchunksizebatchmultip = 16 # mining yapılıyorsa negative embedding oluştururken parça parça alıyoruz self.conf.batch*self.miningchunksizemultip değerinden başlıyor yetmezse gpu 2ye böle böle devam ediyor sığan chunkı bulana kadar sonra onu kullanıyor
        #self.availablesistersformining=None #bunu kullanma
        #end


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

    def readim(self,caseid):
        i=np.load(self.conf.inputpath + caseid + ".npy")[:self.conf.inpshape[0], :, :] # ejector olmayacaksa ama augmentationda varsa kanalların yarını al
        return self.resizenp(i,self.conf.inpshape[1:])/255

    @staticmethod
    def resizenp(im:np.ndarray,outshape:list[int]):
        """

        Args:
            im: channelxheightxwidth
            outshape: [height,width]

        Returns:

        """

        im= np.transpose(im, (1, 2, 0)) #okuyup heightxw,dthxchannel'a çevir
        im= cv2.resize(im, outshape,interpolation = cv2.INTER_NEAREST)
        if len(im.shape) == 2:
            return np.expand_dims(im, axis=0)
        else:
            return np.array(im).transpose(2, 0, 1)
        #return np.array(im).transpose(2, 0, 1)

    def getsistersdfasmodelinput(self):
        """validatin ve testte her epochta direkt bunu alıp metrikleri elde et data loader olarak iterate etme!!!"""
        return self.sistersdfasmodelinput

    def createmodelreferenceformining(self,model:"Model",lossfunc:"Loss"):
        """sadece hard mining yapılacaksa ve train setiyse bunu ver diğerlerinde asla verme
         distance fonksiyon direkt loss classı içindekini ver direkt iki input alıp aralarındaki uzaklığı hesaplıyor bu fonksiyon"""

        self.model=model
        self.modeldevice = next(model.parameters()).device
        self.lossfunc=lossfunc
        if type(self.conf.usemining) ==tuple : self.negativeperanchor = min(self.conf.usemining[1],len(self.sisters)-1)
        #bu aşağıdaki distributed augmentation unified olmadan yapılıyorsa her makina kendi data parçasına sahipse diye lazım
        #self.availablesistersformining = self.sisters[self.sisters.isin(pd.read_pickle(self.conf.imgdf).caseid.str.split("_").str[0].unique()).any(axis=1)]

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

    def __getitem__(self, item):
        """
        self.imgcouples üzerinden
        Args:
            item:

        Returns:

        """

        #orjinal df deki indexleri ayarla batchsizea göre
        if type(item)==int:
            if item>=self.length:
                raise IndexError
            strtidx = (self.batch*item)%self.dflen
            endidx = (strtidx+self.batch)%self.dflen

        else:
            if item.start>=self.length or item.stop>=self.length:
                raise IndexError
            strtidx = (self.batch*item.start)%self.dflen
            endidx = (self.batch*(item.stop+1))%self.dflen

        slices=[]
        if self.batch>=self.dflen:
            slices.append(slice(0,self.dflen))
        else:
            if endidx < strtidx:
                slices.append(slice(strtidx,self.dflen))
                if endidx: slices.append(slice(0,endidx))
            else:
                slices.append(slice(strtidx,endidx))
        #end

        #memoryde değilse parametreleri topla paralelleştirme için
        if not (self.conf.holdallimgsinmemory or self.isvalortest):
            #memoryde değil paralelleştirirken statik selfte gerekli parametreleri al
            #bunun burda durması lazım değişiklikler yapıldıysa sonradan onları da görmesi için son anda bunu oluşturmalısın
            argsofself = SimpleNamespace(**{  "sisters":self.sisters,
                                            "negativeperanchor":self.negativeperanchor,
                                            "samplerandstate":self.samplerandstate,
                                            "possibleaugsuffixes":self.possibleaugsuffixes,
                                            "withmeta": self.conf.withmeta,
                                            "augsuffixiterator_isexist":self.augsuffixiterator is not None,
                                            "currentaugsuffixpair": self.currentaugsuffixpair,
                                            "inpshape": self.conf.inpshape,
                                            "metadf_dict":self.metadf_dict,
                                            "inputpath":self.conf.inputpath,
                                            "channelslicestobeused":self.conf.channelslicestobeused
                                        })
        #end

        #outputları çek bu indexlere göre ve dön

        anchorims,anchormetas=None, None
        posims,posmetas =None,None
        negims,negmetas=None, None

        for s in slices:

            partial = self.sistercouples[s].copy()
            if self.conf.holdallimgsinmemory or self.isvalortest: #memorydeyse imgler paralelleştirme direkt single core devam
                partial = partial.apply(self._preparefromsistercouplesmap_imsinmemory, axis=1)
            else: #memoryde değilse imgler okumak için paralelleştir görselleri toplamayı çekirdeklere dağıt
                rowsofpartial = map(operator.itemgetter(1), partial.iterrows())
                with ProcessPoolExecutor(max_workers=self.numcpus) as executor:
                    results = list( executor.map(self._preparefromsistercouplesmap_notimsinmemory, rowsofpartial, itertools.repeat(argsofself), chunksize=max(1,self.conf.batch//self.numcpus) ) )
                partial = pd.DataFrame(results)
                #partial = partial.swifter.apply(self._preparefromsistercouplesmap_imsinmemory(), axis=1)

            anchorims = np.stack(partial.im1)  if anchorims is None else np.concatenate( [anchorims,np.stack(partial.im1)] ,axis=0)
            posims = np.stack(partial.im2)  if posims is None else np.concatenate( [posims,np.stack(partial.im2)] ,axis=0)
            negims = np.vstack(partial.imnegative) if negims is None else np.concatenate( [negims,np.vstack(partial.imnegative)] ,axis=0)


            if self.conf.withmeta:
                anchormetas = np.stack(partial.meta1) if anchormetas is None else np.concatenate( [anchormetas,np.stack(partial.meta1)] ,axis=0)
                posmetas = np.stack(partial.meta2) if posmetas is None else np.concatenate( [posmetas,np.stack(partial.meta2)] ,axis=0)
                negmetas = np.vstack(partial.metanegative) if negmetas is None else np.concatenate( [negmetas,np.vstack(partial.metanegative)] ,axis=0)

        if anchorims.shape[0]!=self.batch: print(f"batch is {self.batch}, dataset output batch is {anchorims.shape[0]}")

        #NORMALİZE BURDA ET yoksa memory şişiyor 8 bit uint yerine 64 bit floating point depoluyorsun yoksa
        returndict = {  "anchorim":torch.as_tensor(anchorims/255, dtype=self.tensordtype).pin_memory(),
                        "anchormeta": None if not self.conf.withmeta else torch.as_tensor(anchormetas.astype(float), dtype=self.tensordtype).pin_memory(),
                        "posim":torch.as_tensor(posims/255, dtype=self.tensordtype).pin_memory(),
                        "posmeta":None if not self.conf.withmeta else torch.as_tensor(posmetas.astype(float), dtype=self.tensordtype).pin_memory(),
                        "negim":torch.as_tensor(negims/255, dtype=self.tensordtype).pin_memory(),
                        "negmeta":None if not self.conf.withmeta else torch.as_tensor(negmetas.astype(float), dtype=self.tensordtype).pin_memory()}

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

                success =False
                while not success:
                    try:
                        chunk_size = self.conf.batch*self.miningchunksizebatchmultip  # GPU VRAM'ine göre 16, 32 veya 64 yapılabilir
                        negembed_list = []
                        for i in range(0, neg_im_gpu.size(0), chunk_size):
                            im_chunk = neg_im_gpu[i:i + chunk_size]
                            meta_chunk = neg_meta_gpu[i:i + chunk_size] if neg_meta_gpu is not None else None
                            chunk_embed = self.model(im_chunk, meta_chunk).to("cpu")
                            negembed_list.append(chunk_embed)
                        negembed = torch.cat(negembed_list, dim=0)
                        success = True
                    except:
                        self.miningchunksizebatchmultip=self.miningchunksizebatchmultip//2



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
        return self.length

    def __iter__(self):
        self.idx=0
        return self

    def __next__(self):
        if self.idx<self.length:
            self.idx+=1
            return self[self.idx-1]
        else:
            self.preparefornextepoch()
            raise StopIteration

    def preparefornextepoch(self):
        self.shuffle()
        if self.augsuffixiterator: self.currentaugsuffixpair = next(self.augsuffixiterator)

    def shuffle(self):
        self.sistercouples= self.shuffledf(self.sistercouples,self.randstate)

    def save(self,path):
        self.sisters.to_pickle(path+"sisters.pkl")
        self.sisters.to_csv(path + "sisters.csv",index=False)

    @staticmethod
    def shuffledf(df,rand):
        return df.sample(frac=1, random_state=rand).reset_index(drop=True)


def readinpim(path,caseid,inpshape,channelslicestobeused,applynormalization=False):
    """

    Args:
        path: str ya da path path olarak gelirse strye çeviriyor içeride path'in sonu / ile bitmeli
        caseid:
        inpshape:
        channelslicestobeused:
        applynormalization: memoryde tutarken normalize etme modele vermeden hemen önce normalize et batchi sadece yoksa 8 bit olan görsel 64 bit floating point olarak saklanmaya başlıyor

    Returns:

    """

    if type(path) != str: path = str(path)+"/"

    i=np.load(path + caseid + ".npy")
    i = np.concatenate([i[s] for s in channelslicestobeused], axis=0)
    i = resizenp(i,inpshape[1:])
    if applynormalization: i=i/255
    return i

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
    sisters = DataSet.shuffledf(sisters,conf.rand)

    stricttesttype = type(conf.usestricttestset)
    if stricttesttype==str or stricttesttype==pd.Series :

        ####stirct testi al
        if stricttesttype == str and conf.usestricttestset.endswith('.txt'):
            stricttestset = pd.Series(
                open(conf.usestricttestset, 'r', encoding='utf-8').read().splitlines()).sort_values()
        elif stricttesttype == str and conf.usestricttestset.endswith('.pkl'):
            stricttestset = pd.read_pickle(conf.usestricttestset)
        elif stricttesttype == pd.Series:
            stricttestset = conf.usestricttestset

        testmsk = sisters.isin(stricttestset.tolist()).any(axis=1)
        testsisters = sisters[testmsk]
        ####

        ####stirct vali al strict varsa
        strictvaltype = type(conf.usestrictvalset)
        if strictvaltype == str or strictvaltype == pd.Series:#strict val de var test de var

            if strictvaltype == str and conf.usestricttestset.endswith('.txt'):
                strictvalset = pd.Series(
                    open(conf.usestrictvalset, 'r', encoding='utf-8').read().splitlines()).sort_values()
            elif strictvaltype == str and conf.usestrictvalset.endswith('.pkl'):
                strictvalset = pd.read_pickle(conf.usestrictvalset)
            elif strictvaltype == pd.Series:
                strictvalset = conf.usestrictvalset

            valmsk = sisters.isin(strictvalset.tolist()).any(axis=1)
            valsisters = sisters[valmsk]
            valsisters.reset_index(drop=True, inplace=True)
        ####

        if not "valsisters" in locals(): #sadece strict test var

            trainvalsisters = sisters[~testmsk]
            trainvalsisters=trainvalsisters.reset_index(drop=True)
            trainend=ceil(conf.trainpercent*len(sisters))
            trainsisters = trainvalsisters.iloc[:trainend]
            valsisters = trainvalsisters.iloc[trainend:]
            trainsisters.reset_index(drop=True, inplace=True)
            valsisters.reset_index(drop=True, inplace=True)

        else:
            trainsisters = sisters[~(testmsk | valmsk)]
            trainsisters.reset_index(drop=True, inplace=True)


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

