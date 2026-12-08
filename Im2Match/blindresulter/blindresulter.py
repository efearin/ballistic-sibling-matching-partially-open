from sklearn.metrics import pairwise_distances
import pandas as pd
import multiprocessing
import shutil
from pathlib import Path
import os

from Im2Match.usetrainedmodel.externalusemodel import Im2Embedding
from Im2Match.usetrainedmodel.externalusedataloader import DataLoader
from Im2Match.train.utils.saveobj import *
from Im2Match.analysis.utils import *
from Im2Match.preprocess.sisters import SistersGraph
from Im2Match.train.folder import createfolder
from Im2Match.analysis.utils import getstatsstr


#TODO: compares oluştururken modelin gördüğü size'da mı basıyoruz yoksa orjinal sizeda mı görseller resize edilmeden yani onu kontrol et!!

class BlindResulter:
    def __init__(self, **kwargs):
        """
        analyzeon: tuple olacak
        Args:
            **kwargs:
        """
        #independent controllables
        self.istest = kwargs.get("istest", True)
        self.trainid = kwargs.get("trainid", 99999 if self.istest else None)
        self.casepaths = kwargs.get("casepaths",[])
        self.blindresultid = kwargs.get("blindresultid",0)
        self.showfirstnpred = kwargs.get("showfirstnpred", 5)
        #end

        self.independentvars = vars(self).copy()

        #for histograms
        self.widthofhitrankbins = 2
        self.nomofbins=100
        self.ymaxlim=10
        #end
        #for distancematris figure
        self.figsizelenmultip =0.4
        #end
        #for caseidstrings
        self.numofline=1
        #end

        #dependent ones

        self.im2embeddingmodel = Im2Embedding(trainid=self.trainid)
        self.dataloader = DataLoader(trainid=self.trainid)


        imchannelsraw = self.im2embeddingmodel.conf.dataset.useonlychannels
        # None ise imchannelsraw augmentationdan gelenlerin hepsi kullanılıyor channel olarak
        if  imchannelsraw is None :  imchannelsraw = self.im2embeddingmodel.conf.augmentationbaseconfig.inpfiletypes #channelcompares görselleri kullancak bunu figür oluştururken
        self.imchannels=[]
        for x in imchannelsraw:
            if x=="pq.tiff":self.imchannels+=["p","q"]
            else:self.imchannels+=[x[:-5]]
        #self.dataloader = DataLoader(self.im2embeddingmodel.conf.basedonaugmentation, self.im2embeddingmodel.conf.dataset)



    def __call__(self):
        self.createanalysisfolder()
        self.createembeddingsdf()
        self.createdistancematrix()
        self.createbychannelresults()
        self.createvisualofdistancematrix()
        self.createcompareandhist()
        return self.blindresultspath

    def createanalysisfolder(self):
        # analysis folderını oluştur
        runpath = "../results/" + str(self.im2embeddingmodel.conf.trainid) + "/"
        self.blindresultspath = createfolder(runpath + "blindresults/" + str(self.blindresultid) + "/")
        # end

        # gerekli alt klasörleri oluştur
        self.bychannelpath = createfolder(self.blindresultspath + "bychannel/")
        self.bychanneldistancepath = createfolder(self.bychannelpath + "distances/")
        self.bychannelembeddingpath = createfolder(self.bychannelpath + "embeddings/")
        self.histpath = createfolder(self.blindresultspath + "histograms/")
        self.comparepath = createfolder(self.blindresultspath + "compares/")
        self.channelcomparepath = createfolder(self.blindresultspath + "compareschannels/")
        #end

        # config dosyasını output et
        saveobj(self.independentvars, self.blindresultspath + "conf.conf")
        with open(self.blindresultspath + "conf.txt", "w") as file:
            file.write(str(self.independentvars))
        # end

        #create readme file
        with open(self.blindresultspath + "README.txt", "w") as file: file.write("distancematrix nxn boyutunda tüm caseidlerin birbirine göre distanceleri\n"
                                                                                 "gerçek sisterlarda a b'nin sisterıysa b de a nın sisterı simetrik olmak zorunda distance matrix mavi kutuları diagonale olarak\n"
                                                                                 "ama predlerde durum farklı a'nın en yakınında b var ama b'nin en yakınında c var olabilir ondan kırmızı renkteki predler diagonal simetrik değil distance matrix görselinde\n"
                                                                                 "distance matrix predleri yani kırmızı olanlar şu şekilde yapılıyor. column caseid al predleri al sonra o columnda işaretle sonra yan columna geç şeklinde.")



    def createembeddingsdf(self):
        # embeddingsdfyi oluştur
        ids = []
        for x in self.casepaths:
            ids.append(pd.Series([yol.name for yol in Path(x).iterdir() if yol.is_dir()]))
        ids = pd.concat(ids, ignore_index=True)

        allids = pd.Series(ids.values.ravel()).dropna().unique()
        pd.Series(allids).to_pickle(os.path.join(self.blindresultspath,"caseids.pkl"))
        pd.Series(allids).to_csv(os.path.join(self.blindresultspath, "caseids.csv"), index=False)

        self.imsdf, self.metasdf = self.dataloader(list(allids))
        self.embeddingsdf = self.im2embeddingmodel(self.imsdf, self.metasdf)
        self.embeddingsdf.to_pickle(self.blindresultspath + "embeddingdf.pkl")
        self.embeddingsdf.to_csv(self.blindresultspath + "embeddingdf.csv",index=False)
        #end

    def createdistancematrix(self):
        #distance martisi oluştur ve df olarak kaydet nxn boyutunda
        distancematrix = pairwise_distances(np.vstack(self.embeddingsdf["embedding"].values),metric=self.im2embeddingmodel.conf.loss.distance)
        self.distancedf = pd.DataFrame(distancematrix, index=self.embeddingsdf.caseid, columns=self.embeddingsdf.caseid)
        self.distancedf.to_pickle(self.blindresultspath + "distancematrix.pkl")
        self.distancedf.to_csv(self.blindresultspath + "distancematrix.csv")
        #end

    def createvisualofdistancematrix(self):
        createvisualofdistancematrix_withoutreals(self.distancedf,self.blindresultspath + "distancematrix.png",
                                     showfirstnpred=self.showfirstnpred,
                                     numofline=self.numofline,figsizelenmultip=self.figsizelenmultip)


    def createbychannelresults(self):
        #distancedfs içindekiler tüm kanallar sırasıyla kapatılarak elde edilen distance df ler
        with open(self.bychannelpath + "README.txt", "w") as file: file.write("her bir kanal sırasıyla kapatılıyor ve modele veriliyor sonuçları kıyaslamak için sonrasında nasıl davranıyor kanallar diye")

        if "embeddingsdf" not in vars(self): self.createembeddingsdf()
        if "distancedf" not in vars(self): self.createdistancematrix()

        self.distancedf.to_csv(self.bychanneldistancepath + "allinuse.csv", index=False)
        self.distancedf.to_pickle(self.bychanneldistancepath + "allinuse.pkl")

        self.embeddingsdf.to_csv(self.bychannelembeddingpath + "allinuse.csv", index=False)
        self.embeddingsdf.to_pickle(self.bychannelembeddingpath +"allinuse.pkl")

        def _channelzerooutapply(im,chidx):
            zerooutim = im.copy()
            zerooutim[:,chidx,:,:]=0
            return zerooutim

        for idx, ch in enumerate(self.imchannels):

            #görselleri al ilgili kanalı hepsinde kapat
            imsdfclosedch = self.imsdf.copy(deep=True)
            imsdfclosedch.im = imsdfclosedch.im.apply(_channelzerooutapply,chidx=idx)
            #end

            #görsel kanalları kapalı halde embeddingleri al
            embeddinfsdfsclosedch = self.im2embeddingmodel(imsdfclosedch, self.metasdf)
            embeddinfsdfsclosedch.to_csv(self.bychannelembeddingpath+ch+"_missing.csv", index=False)
            embeddinfsdfsclosedch.to_pickle(self.bychannelembeddingpath + ch + "_missing.pkl")
            #end

            #distance matrix ve df oluştur df'yi kaydet
            distancematrixclosedch = pairwise_distances(np.vstack(embeddinfsdfsclosedch["embedding"].values),metric=self.im2embeddingmodel.conf.loss.distance)
            distancedfclosedch = pd.DataFrame(distancematrixclosedch, index=embeddinfsdfsclosedch.caseid,columns=embeddinfsdfsclosedch.caseid)
            distancedfclosedch.to_csv(self.bychanneldistancepath+ch+"_missing.csv")
            distancedfclosedch.to_pickle(self.bychanneldistancepath + ch + "_missing.pkl")
            #end


    def createcompareandhist(self):
        # histograms her bir caseid için sisterın mesafesi ve diğerlerinin dağılımını gösteren grafikler
        # hitrankdf içindeki sisterranks'i de oluştur
        # ve de compares oluştur comparesde ilk satır ilk görsel caseid ile kıyaslayacağımız ilk satırdaki kalanlar real sisterları
        #ikinci satırda soldan sağa ilk 5 pred var sıralı olarak en possible'dan en olmayana
        #bir de channelcompares geldi tüm boyutları ayrı ayrı grayscale olarak basıyor bu compares ile aynı mavi çizgiye kadar sister sonra en soldaki görsel için kardeş predleri en yakından uzağa

        plt.figure(figsize=(6.4, 4.8), dpi=100)

        with open(self.histpath + "README.txt", "w") as file: file.write("distribution of distances of all caseids to input caseid, real sisters should be on 0 ideally (if model is perfect)")
        with open(self.comparepath + "README.txt", "w") as file: file.write("first img (top left) is input, second row is for predictions of models, from left to right prediction distance increase (first n prediction from first to n)")
        with open(self.comparepath + "README.txt", "w") as file: file.write("similar to compare but all channels in individual frame. each row is different channel. each column is different caseid. left most is input, right of blueline predictions of model for input from closest to intput (leftmost on the right side of line) to least close, images are in grayscale with vmin van max value 0 255 (not autoadjusted according to the min and max pixel values available in images)")

        self.singlecasehistsbins = np.linspace(0, self.distancedf.values.max(), self.nomofbins + 1)

        numofcpucoretobeused = multiprocessing.cpu_count() - 1
        if self.istest: numofcpucoretobeused=1

        pool = multiprocessing.Pool(processes=numofcpucoretobeused)
        analyserobj=SimpleNamespace(**{k:getattr(self,k) for k in ["distancedf","ymaxlim","histpath","singlecasehistsbins","showfirstnpred","dataloader","numofline","comparepath","channelcomparepath","imchannels"] })
        pool.starmap(compareandhistcreator, [(analyserobj,caseid, dists) for caseid, dists in self.distancedf.items()])






