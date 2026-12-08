import pandas as pd
from torch.nn.functional import embedding

from Im2Match.train.utils.saveobj import loadobj
from Im2Match.train.models.Model import Model
from Im2Match.preprocess.normalizer import Normalizer
from Im2Match.train.config import Config
import os
import torch
import glob
import numpy as np
import gc



class Im2Embedding:
    def __init__(self,**kwargs):
        """
        trainid verilebilir
        modelpath verilebilir bu kodun yanında bir klasör adı verilebilir
        hiç bişi verilmezse bu kodun içinde aynı seviyedeki modeli kullanır varsa yoksa zaten o da hata
        @param kwargs:
        """

        #load edebilmek için pkl fileları train paketini sys.modules e eklemen lazım
        import sys
        from Im2Match import train
        sys.modules['train'] = train

        sep = os.sep
        herepath = sep.join(os.path.realpath(__file__).split(sep)[:-1])

        if "trainid" not in kwargs:
            #self.conf = loadobj(glob.glob(herepath+ sep+ (kwargs["modelpath"] if "modelpath" in kwargs else "") +sep+"*pkl")[0])
            self.conf=Config(glob.glob(herepath+ sep+ (kwargs["modelpath"] if "modelpath" in kwargs else "") +sep+"*conf")[0])
            self.model = Model(self.conf.model)
            self.model.load_state_dict(loadobj(glob.glob(herepath+sep+ (kwargs["modelpath"] if "modelpath" in kwargs else "") + sep +"*mdl")[0]))
        else:
            runbase = os.path.join(herepath,"..","..","results", str(kwargs["trainid"])) + sep
            isfold = kwargs.get("isfold",None)
            if isfold is not None: runbase += str(isfold)+sep
            #self.conf = loadobj(runbase + "conf.pkl")
            self.conf = Config(runbase + "conf.conf")
            self.model = Model(self.conf.model)
            modeldict= loadobj(runbase + "model/bestmodeldict.mdl")
            #modeldict = loadobj(runbase + "model/epoch-2024.mdl")
            try:
                self.model.load_state_dict(modeldict)
            except:#TODO: BURAYI AT DISTRIBUTED DUZELDI ARTIK SADECE MODEL ID 15 İÇİN BU ALTTAKİ BLOK
                modeldict = {k.split('.', 1)[1]:v for k,v in modeldict.items()}
                self.model.load_state_dict(modeldict)
            try: self.normalizer =Normalizer()(self.conf.augmentationbaseconfig.normalizerconf)
            except: self.normalizer = Normalizer()(runbase+"data/metadatanormalizer.dict")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.tensordtype = torch.float16 if self.conf.dataset.usehalfprecision else torch.float32


    def __call__(self, imdf:pd.DataFrame, metadf:pd.DataFrame | None = None) -> pd.DataFrame:
        """

        Args:
            im: np array batch, channel, height, width
            meta: np array batch, metalen

        Returns:

        """

        if (metadf is not None):
            if (set(imdf.caseid)!=set(metadf.caseid)): raise ValueError("imdf ve metadf aynı caseidlere sahip değil")
            metadf = metadf.set_index('caseid').reindex(imdf['caseid']).reset_index()
            #meta = self.normalizer.normalize(metadf).drop("caseid",axis=1).values.astype(float) #externalusedataloader normalize ediyor zaten
            meta = np.concatenate(metadf.meta.tolist(), axis=0).astype(float)
        else:
            meta=None

        #im=np.stack(imdf.im.tolist()).astype(float)
        im = np.concatenate(imdf.im.tolist(), axis=0).astype(float)

        # with torch.no_grad():
        #     embeddings = self.model(torch.tensor(im, dtype=self.tensordtype).to(self.device),
        #                       torch.tensor(meta, dtype=self.tensordtype).to(self.device) if self.conf.dataset.withmeta else None).detach().cpu().numpy()
        embeddings = self.getpred(im,meta)

        return pd.DataFrame({"caseid": imdf.caseid.tolist(), "embedding": embeddings.embedding.tolist()})

    def getpred(self, im:np.array,meta:np.array) -> pd.DataFrame:
        num_splits = 1
        total_samples = len(im)

        while True:
            try:
                # Her yeni bölme denemesinde GPU'yu temizle
                torch.cuda.empty_cache()
                gc.collect()

                all_embeddings = []

                # Veriyi numpy ile num_splits kadar parçaya böl
                im_chunks = np.array_split(im, num_splits)
                if self.conf.dataset.withmeta:
                    meta_chunks = np.array_split(meta, num_splits)
                else:
                    meta_chunks = [None] * num_splits

                with torch.no_grad():
                    for i in range(num_splits):
                        im_tensor = torch.tensor(im_chunks[i], dtype=self.tensordtype).to(self.device)

                        if meta_chunks[i] is not None:
                            meta_tensor = torch.tensor(meta_chunks[i], dtype=self.tensordtype).to(self.device)
                        else:
                            meta_tensor = None

                        # Modelden geçir ve CPU'ya alıp numpy'a çevir
                        out = self.model(im_tensor, meta_tensor)
                        all_embeddings.append(out.detach().cpu().numpy())

                        # Döngü içinde anlık RAM/VRAM şişmesini önlemek için tensörleri sil
                        del im_tensor, meta_tensor, out

                # Tüm parçalar başarılıysa birleştir ve döngüden çık
                final_embeddings = np.concatenate(all_embeddings, axis=0)
                break

            except RuntimeError as e:
                # Hata GPU bellek yetersizliği ise
                if "out of memory" in str(e).lower():
                    num_splits *= 2
                    # Bellek hatası sonrası kalan kalıntıları temizle
                    del all_embeddings
                    torch.cuda.empty_cache()
                    gc.collect()

                    # Güvenlik önlemi: Veri boyutu kadar parçaya bölünmüşse ve hala sığmıyorsa
                    if num_splits > total_samples:
                        raise RuntimeError(
                            "Veri tekil satırlara bölünmesine rağmen GPU'ya sığmıyor! Model veya veri boyutu çok büyük.")
                else:
                    # OOM dışında bir hata varsa doğrudan fırlat
                    raise e

        return pd.DataFrame({"embedding": list(final_embeddings)})


        # with torch.no_grad():
        #     embeddings = self.model(torch.tensor(im, dtype=self.tensordtype).to(self.device),
        #                       torch.tensor(meta, dtype=self.tensordtype).to(self.device) if self.conf.dataset.withmeta else None).detach().cpu().numpy()
        # return pd.DataFrame({"embedding": list(embeddings)})

    @staticmethod
    def padarr(arr, outshape,padzonlytop=False):
        zf, yf, xf = outshape
        z, y, x = arr.shape

        ypad = (yf - y)
        xpad = (xf - x)
        zpad = (zf - z)

        if padzonlytop:
            # pad z always from top
            outarr = np.pad(arr, (
                    (zpad,0),
                    (ypad // 2, ypad // 2 + ypad % 2),
                    (xpad // 2, xpad // 2 + xpad % 2)),
              mode='constant')
        else:
            outarr = np.pad(arr, (
                    (zpad // 2, zpad // 2 + zpad % 2),
                    (ypad // 2, ypad // 2 + ypad % 2),
                    (xpad // 2, xpad // 2 + xpad % 2)),
              mode='constant')

        return outarr

    @staticmethod
    def croparr(arr, outshape,padzonlytop=False):
        z, y, x = arr.shape
        zf, yf, xf = outshape
        ztmp, ytmp, xtmp = z - zf, y - yf, x - xf

        if padzonlytop:
            outarr= arr[
                   ztmp:,
                   ytmp // 2:ytmp // 2 + yf,
                   xtmp // 2:xtmp // 2 + xf]
        else:
            outarr= arr[
                   ztmp // 2:ztmp // 2 + zf,
                   ytmp // 2:ytmp // 2 + yf,
                   xtmp // 2:xtmp // 2 + xf]

        return outarr
