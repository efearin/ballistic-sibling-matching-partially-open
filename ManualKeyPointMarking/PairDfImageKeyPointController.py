from Im2Match.preprocess.augmenter import Augmenter
from pathlib import Path
import pandas as pd
from Im2Match.analysis.rawpathfinder import RawPathFinder
from Im2Match.preprocess.utils import readimg
import os
import numpy as np
import sys

class PairDfImageKeyPointController:

    def __init__ (self,**kwargs):

        #controllables
        self.rawpathids = kwargs.get("rawpathids",[116, 200, 1000])
        self.imtype=kwargs.get("imtype",["pq.tiff"]) #hangi görsele bakıp işaretleme yapacağız
        #3 kanal dolana kadar baştan alıyor mesela [pq.tiff,texture.tiff] ile [pq.tiff,texture.tiff,"height.tiff"] aynı görsel aslında ilk iki kanal pqdan sonraki 1 texture'dan sonra zaten dolmuş oluyo
        #controllables end

        base_dir = (
            Path(sys.executable).parent
            if getattr(sys, "frozen", False)
            else Path(__file__).parent)

        self.basedir=base_dir
        self.dfpath = base_dir / "df.pkl"
        if Path(self.dfpath).is_file():
            self.df = pd.read_pickle(str(self.dfpath))
        else:
            augmenter = Augmenter(isonline=False,istest=False,rawpathids=self.rawpathids)
            augmenter.createsistergraph()
            sistersgraph = augmenter.sistersgraph
            self.df = sistersgraph.getallpossiblecouplesdf()
            self.df[["seen"]] = False
            self.df["pairid"] = range(len(self.df))
            self.df[["sister1points","sister2points","pointscores","im2angle","difficulty","note"]]=None


        self.rawpathfinder=RawPathFinder()

    def getprev(self,data):
        if data["currentpairid"] ==0:
            print("İlk ikili zaten, önceki yok.")
            return None
        else:
            #print(data["currentpairid"])
            row = self.df[self.df["pairid"]==(data["currentpairid"]-1)]
            self.df.loc[row.index.item(), 'seen'] = False
            self.df.to_pickle(self.basedir / "df.pkl")
            self.df.to_csv(self.basedir / "df.csv", index=False)
            return {
                    "pairid":int(row.pairid.item()),
                    "im1id":str(row.sister1.item()),"im2id":str(row.sister2.item()),
                    "im1":self._getimg(row.sister1.item()),
                    "im2":self._getimg(row.sister2.item()),
            }

    def getnext(self):
        unseen_df = self.df[self.df["seen"] == False]

        if len(unseen_df):
            idx = unseen_df.index[0]
            row = self.df.loc[idx]
            return {
                    "pairid":int(row.pairid),
                    "im1id":str(row.sister1),"im2id":str(row.sister2),
                    "im1":self._getimg(row.sister1),
                    "im2":self._getimg(row.sister2),
            }
        else:
            print("Sütunda hiç dolu değer yok.")
            return None

    def _getimg(self,imid):
        im = None
        for x in self.imtype:
            if im is not None and im.shape[0]>2: break
            layer = readimg(os.path.join(self.rawpathfinder(imid), "000", x))
            if x == "pq.tiff": layer = layer[:-1,:,:]
            im = np.concatenate([im, layer], axis=0) if im is not None else layer

        #dim0'ı 3'e tamamla eksik kalan kadar son layerı kopyalar
        needed = max(0, 3 - im.shape[0])
        im = np.pad(im, ((0, needed), (0, 0), (0, 0)), mode="edge")

        return im

    def numofseen(self):
        return len(self.df[self.df.seen==True])

    def __len__(self):
        return len(self.df)

    def saveinfo(self,data):

        # print(data)
        idx = self.df.index[self.df["pairid"] == data["pairid"]]

        if not idx.empty:
            i = idx[0]

            # 2. Hücre hücre (.at kullanarak) güvenli atama yap
            self.df.at[i, "seen"] = True
            self.df.at[i, "sister1points"] = data.get("im1points",None)
            self.df.at[i, "sister2points"] = data.get("im2points",None)
            self.df.at[i, "pointscores"] = data.get("pointscores",None)
            self.df.at[i, "im2angle"] = data.get("im2angle",None)
            self.df.at[i, "difficulty"] = data.get("difficulty", None)
            self.df.at[i, "note"] = data.get("note", "")

            self.df.to_pickle(self.basedir / "df.pkl")
            self.df.to_csv(self.basedir / "df.csv", index=False)

        else:
            print(f"Uyarı: pairid {data['pairid']} bulunamadı!")






#PairDfImageKeyPointController().getnext()
