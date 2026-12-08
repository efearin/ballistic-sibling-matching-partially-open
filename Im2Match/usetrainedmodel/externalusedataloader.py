from Im2Match.preprocess.utils import xmlpath2dict,markparser,readxml,readimg,maskcircle,maskpolygon,cropnparound,resizenp,displaynps,readrawimg,fixreadimnpdims
from Im2Match.preprocess.augmenter import Augmenter
from Im2Match.preprocess.normalizer import Normalizer
from Im2Match.train.config import Config
import pickle
import os
import pandas as pd
from pathlib import Path
import numpy as np
import multiprocessing
from types import SimpleNamespace
import cv2
from copy import deepcopy
from datetime import datetime
from Im2Match.analysis.rawpathfinder import RawPathFinder

class DataLoader():

    def __init__(self, **kwargs):

        self.sep = os.sep
        herepath = self.sep.join(os.path.realpath(__file__).split(self.sep)[:-1])

        if "trainconf" in kwargs: trainconf = kwargs["trainconf"]
        elif "trainid" in kwargs:
            runbase = os.path.join(herepath, "..", "..", "results", str(kwargs["trainid"])) + self.sep
            isfold = kwargs.get("isfold",None)
            if isfold is not None: runbase += str(isfold)+ self.sep
            trainconf = Config(runbase + "conf.conf")

        self.rawpath = os.path.join(herepath, "..", "..", "dataset_offline", "raw") + self.sep
        self.trainconf=deepcopy(trainconf)

        self.rawpathfinder = RawPathFinder()

        try:
            self.augconf=self.trainconf.augmentationbaseconfig
        except:
            augpath = os.path.join(herepath,"..","..", "dataset_offline", "prepared", str(trainconf.augmentationbaseconfig.augid) )
            with open( os.path.join(augpath,"config.dict") , 'rb') as file:
                self.augconf = SimpleNamespace(**pickle.load(file)) #TODO: Bu aslında trainconf içinde var

        self.normalizer = Normalizer()
        self.normalizer(self.augconf.normalizerconf)

        self.max_cores = max(1, multiprocessing.cpu_count() - 1)

    def __call__(self, caseids: list, mp_threshold: int = 4):
        if not caseids:
            return pd.DataFrame(), None

        if len(caseids) < mp_threshold or self.max_cores == 1:
            results = [self.getcaseidimmeta(cid) for cid in caseids]
        else:
            num_workers = min(len(caseids), self.max_cores)
            with multiprocessing.Pool(processes=num_workers) as pool:
                results = pool.map(self.getcaseidimmeta, caseids)

        ims, metas = zip(*results)
        ims = pd.concat(ims)
        metas = pd.concat(metas) if metas[0] is not None else None

        # None olan caseidleri düşür ikisinden birinde None ise ikisinde de düşmeli
        # sadece ims varsa kendi takılıyor zaten ortak diye bir şey yok
        ims = ims.dropna()
        if metas is not None:
            metas = metas.dropna()
            caseidstohold = set(metas['caseid']).intersection(set(ims['caseid']))
            metas = metas[metas['caseid'].isin(caseidstohold)]
            ims = ims[ims['caseid'].isin(caseidstohold)]
        # end

        ims.reset_index(drop=True, inplace=True)
        if metas is not None:
            metas.reset_index(drop=True, inplace=True)

        return ims, metas

    #TODO: call by id yerine image verildiğinde hazırlayan hale getir bunu call'dan ayır
    def __call__old(self, caseids:list):

        numofcpucoretobeused = multiprocessing.cpu_count() - 1

        pool = multiprocessing.Pool(processes=numofcpucoretobeused)
        results = pool.map(self.getcaseidimmeta, caseids)
        pool.close()
        pool.join()

        ims, metas = zip(*results)
        ims, metas = pd.concat(ims), pd.concat(metas) if metas[0] is not None else None

        #None olan caseidleri düşür ikisinden birinde None ise ikisinde de düşmeli
        #sadece ims varsa kendi takılıyor zaten ortak diye bir şey yok
        ims = ims.dropna()
        if metas is not  None:
            metas = metas.dropna()
            caseidstohold = set(metas['caseid']).intersection(set(ims['caseid']))
            metas = metas[metas['caseid'].isin(caseidstohold)]
            ims = ims[ims['caseid'].isin(caseidstohold)]
        #end

        ims.reset_index(drop=True, inplace=True)
        if metas is not  None: metas.reset_index(drop=True, inplace=True)

        return ims, metas

        #return np.stack(ims).astype(float), np.stack(metas).astype(float)

    def getcaseidimmeta(self,caseid):
        try:
            imdictorg,metadictorg, markdictorg= self.getcaseidorgimmeta(caseid)
            im, meta = self.prepareexistingsingleformodel(imdictorg, metadictorg, markdictorg)

            im = pd.DataFrame({"caseid":caseid,"im":[im]})
            if meta is not None: meta = pd.DataFrame({"caseid":caseid,"meta":[meta]})

            return im, meta
        except:
            print(f"{caseid} not found anywhere in dataset_offline/raw")
            return None, None

    def getcaseidorgimmeta(self,caseid):
        """
        augmentationın hazırladığı gibi ham görselleri çekiyor sadece sonra augmentationın ve trainin yaptığı gibi prepare edilecek burda sadece ham görseller ve ham meta
        Args:
            caseid:

        Returns:

        """
        sep = os.sep
        #casefolder = str(DataLoader.findmatchingfolders(self.rawpath, caseid)[0]) + sep
        casefolder = self.rawpathfinder(caseid)+sep

        # metayı çek
        metadictorg = {}
        for k, v in xmlpath2dict(casefolder + "/000/metadata.xml").items():
            k_, v_ = k, v
            if k == "id": k_ = "caseid"
            if k in ['ejectorAngle', 'maxDepthInMicrons', 'minDepthInMicrons', 'widthInMicrons',
                     'heightInMicrons']: v_ = float(v_)
            if k == "date": v_ = datetime.strptime(v_, '%a %b %d %H:%M:%S %Y')
            metadictorg[k_] = v_
        # end

        # markları çek
        casemarks = markparser(readxml(casefolder + "/000/marks.xml"))
        centercircleparams = casemarks[self.augconf.centercroptype]
        centercenter = centercircleparams["center"]
        centerradius = centercircleparams["radius"]
        ejectorparams,ejectorcenter, ejectorradius = None, None, None
        casehasejector = 1 if "ejector" in casemarks else 0
        if casehasejector:  # ejectore de bakılcaksa ve silah ejectorlüyse
            ejectorparams = casemarks["ejector"]["points"]
            ejectorcenter = Augmenter.findcenterofpolygon(ejectorparams)
            ejectorradius = Augmenter.getradiusofpolygon(ejectorparams)
        markdictorg = {"caseid": caseid, "hasejector": casehasejector, "centercenter": centercenter,
                       "centerradius": centerradius, "ejectorcenter": ejectorcenter, "ejectorradius": ejectorradius,"ejectorparams": ejectorparams}
        # end

        # görselleri çek
        imdictorg = {}

        filetypes =self.augconf.inpfiletypes # bu şekildeydi ama zaten kullanılmayacakları çekmesin diye aşağıdaki iki satıra çevrildi
        # aşağıdaki halden bu tek satıra çevirirsen direkt sanki augmenter okuyor da sonra train için tekrar işleniyor gibi olur ama gerek yok yani
        #filetypes = self.trainconf.dataset.useonlychannels
        #if filetypes is None: filetypes = self.augconf.inpfiletypes

        for x in filetypes:
            imdictorg[x] = readrawimg(casefolder + "/000/" + x)

        return imdictorg,metadictorg, markdictorg

    def prepareexistingsingleformodel(self, imdict: dict, metadict: dict = None, markdict: dict = None):
        cropcenters = []
        if self.augconf.centercroptype:
            cropcenters.append(markdict['centercenter'])
            if self.augconf.includeejector:
                if markdict["hasejector"]:  # ejectore de bakılcaksa ve silah ejectorlüyse
                    cropcenters.append(markdict["ejectorcenter"])

        imlist = []
        #filetypes = self.trainconf.dataset.useonlychannels
        #if filetypes is None: filetypes = self.augconf.inpfiletypes
        filetypes = self.augconf.inpfiletypes
        for x in filetypes:
            ri = imdict[x]
            ri = fixreadimnpdims(ri)  # channel fisrt yap görseli iki boyutluysa da 3 boyutlu hale detir channel first şeklinde
            if x == "pq.tiff": ri = ri[:-1, :, :]  # son channel hep 0 oluyor pq'da
            if ri.max() > 1: ri = ri / 255  # zaten max 1 ise dokanma 1'den büyükse 255 maxtır diyoruz bölüyoruz
            if self.augconf.zerooutoutsideofmarks:
                i = maskcircle(ri, markdict["centercenter"], markdict["centerradius"])
                if self.augconf.includeejector and markdict["hasejector"]:
                    i = i + maskpolygon(ri, markdict["ejectorparams"])
                imlist.append(i)
            else:
                imlist.append(ri)
        imraw = np.concatenate(imlist, axis=0)
        # end

        # crop varsa cropla ilgili alanları
        if cropcenters:
            im = [cropnparound(imraw, self.augconf.edgelens, x) for x in cropcenters]
            if self.augconf.includeejector and not markdict["hasejector"]: im.append(np.zeros(im[0].shape))
            im = np.concatenate(im, axis=0)
        else:
            im = imraw
        # end

        # resize et ve ejector augmentationda var ama trainde yoksa diye layerlerı güncelle train için kullanılan channelları al sadece aynı zamanda
        im = resizenp(resizenp(im, downsizeratio=self.augconf.downsizeratio),
                      downsizeratio=self.trainconf.dataset.downsizeratio)
        #im = im[:self.trainconf.dataset.inpshape[0], :, :] #ejectorsuz ise şayet ejectoru düş !!buna gerek kalmadı artık channel bilgisi kullanıyoruz direkt
        im = np.concatenate([im[s] for s in self.trainconf.dataset.channelslicestobeused], axis=0)
        im = np.expand_dims(im, axis=0)

        #meta part
        if self.trainconf.dataset.withmeta:
            #meta = self.normalizer(pd.DataFrame.from_dict(metadict))[ [x for x in self.trainconf.dataset.metaorder if x !="caseid"] ].to_numpy() #caseid gelmeyecek buraya
            meta = self.normalizer.normalize(pd.DataFrame([metadict]))[[x for x in self.trainconf.dataset.metaorder if x != "caseid"]].to_numpy()  # caseid gelmeyecek buraya
        else:
            meta=None

        return im, meta






    @staticmethod
    def findmatchingfolders(base_folder, pattern):
        # Path nesnesi oluşturma
        base_path = Path(base_folder)

        # Eşleşen klasörleri bulma
        matching_folders = list(base_path.rglob(pattern))

        return matching_folders