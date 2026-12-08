"""
filtrelenmiş analiz için öncelikle analizin analyzer ile yapılmış olması lazım
analyzer ile oluşturulmuş olan distance matrisler ve sistergraphlarının alt kümelerinden analiz yapıyor bu
mesela aynı aliberde olanları kendi içinde analiz etmek gibi yani "x" caliber değerindekilerin sadece kendi içinde distance matrisi oluşturuluyor gibi mesela
metanın içindeki kategorik olanlara göre filtreleme yapıyor kullanmak istediğin filtreleri metanın içine cat- uzantılı olarak kategorik olarak verirsen filtreler
normalizer'ın kategorikleri encode nasıl yaptığı bilgisi de yani encodemapdf de kullanılıyor normalizer conf içindeki o yüzden normalizer öndesinde ekle metaya filtrelemek istediklerini
"""
from .utils import *
from matplotlib import pyplot as plt
import multiprocessing
from types import SimpleNamespace

from Im2Match.train.folder import createfolder
from Im2Match.train.utils.saveobj import *
from Im2Match.preprocess.sisters import SistersGraph
from Im2Match.usetrainedmodel.externalusedataloader import DataLoader
from Im2Match.preprocess.augmenter import Augmenter
from Im2Match.train.utils.saveobj import loadobj


class FilteredAnalyzer:
    def __init__(self,**kwargs):
        # independent controllables
        self.filteredanalyseon = kwargs.get("filteredanalyseon",[19,1]) #trainid, analysisid ikilisi
        self.metafilter = kwargs.get("metafilter","caliber")
        self.checkwithinfirstnpred = kwargs.get("checkwithinfirstnpred", 5)
        #end

        self.independentvars = vars(self).copy()

        #for histograms
        self.widthofhitrankbins = 2
        self.nomofbins=100
        self.ymaxlim=50
        #end
        #for distancematris figure
        self.figsizelenmultip =0.4
        #end
        #for caseidstrings
        self.numofline=3
        #end

        # dependent ones
        self.dataloader = DataLoader(trainid=self.filteredanalyseon[0]) #sadece createcompareandhist kullanıyor onun içine alınabilir yüklemesi uzun süren bir şey bu çünkü

        self.basetrainpath = f"../results/{self.filteredanalyseon[0]}/"
        self.baseanalysispath = f"{self.basetrainpath}analysis/{self.filteredanalyseon[1]}/"

        self.baseaugconf = loadobj(self.basetrainpath+"baseconfs/augmentation-config.dict") #trainin kullandığı datanın augconfu bu
        self.basetrainconf = loadobj(self.basetrainpath+"conf.conf")
        self.baseanalysisconf = loadobj(self.baseanalysispath+"conf.conf") #analiz baseaugconf dışındaki bir datayla yapılmış olabilir metadf'yi bununkinden çek

        self.encodemapdf = self.baseaugconf["normalizerconf"]["categoricalparams"][self.metafilter]

        imchannelsraw = self.baseaugconf["inpfiletypes"] #channelcompares görselleri kullancak bunu figür oluştururken
        self.imchannels=[]
        for x in imchannelsraw:
            if x=="pq.tiff":self.imchannels+=["p","q"]
            else:self.imchannels+=[x[:-5]]
        #end

        # required files
        self.sistergraph = SistersGraph(self.baseanalysispath + "sistergraph.gml") # hepsinin oldıuğu sister graph
        self.distancedf = pd.read_pickle(self.baseanalysispath+"distancematrix.pkl")

        #gerekli tüm metadf'leri toplaman lazım
        # analiz baseaugconf dışındaki bir datayla yapılmış olabilir metadf'yi self.baseaugconf["preparedpath"] şeklinde çekme asla
        metadfs = [] #analizde kullanılan
        if sum([1 if x[0]=="path" else 0 for x in self.baseanalysisconf["analyseon"] ]):
            #path var ise şayet var olan tüm datalardan oluşan bir metadf oluştur
            #kalanlarına bakmaya gerek yok o zaman da hepsi olacak zaten
            augmenter = Augmenter(isonline=False,rawpathids=[116,200,1000])
            self.metadf=Augmenter.getrawmetadf(augmenter.rawpaths,augmenter.caseidslist,augmenter.problematiccaseids)

        else:
            #path yoksa tek tek topla
            for x in self.baseanalysisconf["analyseon"]:
                if x[0] == "augid":
                    augid = x[1]
                    metadfs.append(pd.read_pickle(f"../dataset_offline/prepared/{augid}/metadata_raw.pkl"))
                elif x[0] == "trainid":
                    augid = loadobj(f"../results/{x[1]}/conf.conf")["basedonaugmentation"]
                    metadfs.append(pd.read_pickle(f"../dataset_offline/prepared/{augid}/metadata_raw.pkl"))
            self.metadf = pd.concat(metadfs,axis=0)
            self.metadf = self.metadf.drop_duplicates(subset='caseid', keep='first')
            #end

        #filtrelenmiş hallerini alt distancedf olarak çıakr
        self.distancedfsfiltered={}
        for metatype in self.metadf[self.metafilter].unique():
            holdcaseids = self.metadf[self.metadf[self.metafilter]==metatype].caseid
            if len(holdcaseids):
                self.distancedfsfiltered[metatype] = self.distancedf.loc[self.distancedf.index.intersection(holdcaseids), self.distancedf.columns.intersection(holdcaseids)]
        #end


    def __call__(self):
        self.createanalysisfolder()
        self.createhitranks()
        self.createchannelimportanceanalysis()
        self.createvisualofdistancematrix()
        self.createcompareandhist()

    def filterdistancedf(self,distancedf,holdcaseids):
        return  distancedf.loc[distancedf.index.intersection(holdcaseids), distancedf.columns.intersection(holdcaseids)]

    def createanalysisfolder(self):

        self.analysispath = createfolder(self.baseanalysispath+"filteredanalysis/"+self.metafilter+"/")

        #self.sisterspath = createfolder(self.analysispath+"sisters/")
        self.visualdistancepath = createfolder(self.analysispath+"visualdistancematrixes/")
        #self.hitrankpath = createfolder(self.analysispath+"hitranks/")
        self.comparepath = createfolder(self.analysispath+"compares/")
        self.channelimportancespath = createfolder(self.analysispath+"channelimportance/")
        self.channelcomparepath = createfolder(self.analysispath + "channelcompares/")
        self.histpath = createfolder(self.analysispath + "histograms/")

        # config dosyasını output et
        saveobj(self.independentvars, self.analysispath + "conf.conf")
        with open(self.analysispath + "conf.txt", "w") as file:
            file.write(str(self.independentvars))
        # end

        # readme oluştur
        with open(self.analysispath + "README.txt", "w") as file: file.write("hitrankdf içindeki hitrank modelin en düşük rank ile bulduğu sisterın ranki, sisterranks ise satırdaki caseid'nin tüm sisterlarının rankleri \n"
                                                                        "sistersrankdist sisterranksin histogramı, hitrank'in histogramı da hitrankdist\n"
                                                                        "distancematrix nxn boyutunda tüm caseidlerin birbirine göre distanceleri, ")

    def createhitranks(self):
        """
        distancedf'yi ve hitranki parça parça oluştur
        sonra hitrankin hepsini görebilmek için birleştirilmişini oluştur birleştir
        distancedf birleştirilemez ama
        Returns:

        """
        allhitrankdfs=[]
        for metatype,distancedffiltered in self.distancedfsfiltered.items():

            # hitrankdf oluştur kaydet histogramı oluştur kaydet
            hitrankdf = pd.DataFrame(columns=["caseid", self.metafilter ,"hitrank","sisterranks"])
            for x in list(distancedffiltered.columns):
                sisters = self.sistergraph.getsisterof(x) #buraaa
                ranks=[]
                for sister in sisters:
                    rank,_ = getrankanddistincol(distancedffiltered,x,sister)
                    ranks.append(rank)

                hitrankdf.loc[len(hitrankdf)] = [x, metatype,min(ranks), ranks]

            #hitrankdf.to_csv(self.hitrankpath + metatype+"_hitrankdf.csv", index=False)
            #hitrankdf.to_pickle(self.hitrankpath + metatype+"_hitrankdf.pkl")

            allhitrankdfs.append(hitrankdf)

            # bu alttakine gerek yok kalibre kalibre hist oluşturuyor
            # bins = np.arange(1, hitrankdf['hitrank'].max() + self.widthofhitrankbins, self.widthofhitrankbins)
            # plt.figure(figsize=(8.4, 4.8))
            # plt.hist(hitrankdf.hitrank, bins=bins, alpha=1)
            # plt.title("historgam of ranks of first sister hit for all caseids")
            # plt.savefig(self.hitrankpath + metatype+"_hitrankdist.png")
            ## end

        #tümhitrankleri birleştirip tek bir tane yap
        self.hitrankdf = pd.concat(allhitrankdfs,axis=0)
        self.hitrankdf.to_csv(self.analysispath + "hitrankdf.csv", index=False)
        self.hitrankdf.to_pickle(self.analysispath + "hitrankdf.pkl")

        # bins = np.linspace(1, hitrankdf['hitrank'].max(), self.nomofbins)
        bins = np.arange(1, self.hitrankdf['hitrank'].max() + self.widthofhitrankbins, self.widthofhitrankbins)
        plt.figure(figsize=(8.4, 4.8))
        plt.hist(self.hitrankdf.hitrank, bins=bins, alpha=1)
        plt.title("historgam of ranks of first sister hit for all caseids")
        plt.savefig(self.analysispath + "hitrankdist.png")
        ## end

        #bins = np.linspace(0, max(allranks), self.nomofbins // 2)
        allranks = sum(self.hitrankdf.sisterranks, []) #flattened version of sisterranks
        bins = np.arange(1, max(allranks) + self.widthofhitrankbins, self.widthofhitrankbins)
        plt.figure(figsize=(8.4, 4.8))
        plt.hist(allranks, bins=bins)
        plt.title("histogram of ranks of all real sisters for all caseids \nincluding multiple sisters in cases (numofsis>2)", fontsize=8)
        plt.savefig(self.analysispath + "sistersranksdist.png")
        # end

    def createchannelimportanceanalysis(self):

        hitrankdfclosedchannel = self.hitrankdf.copy()
        hitrankdfclosedchannel.drop("sisterranks",axis=1,inplace=True)
        hitrankdfclosedchannel.rename(columns={"hitrank": "allinuse"}, inplace=True)

        for ch in self.imchannels:
            distancedfclosedchannel = pd.read_pickle(self.baseanalysispath + "/channelimportance/distances/" + ch + "_missing.pkl")
            hitrankdfs = []
            for metatype,distancedffiltered in self.distancedfsfiltered.items():
                hitrankdf = pd.DataFrame(columns=["caseid", ch+"_missing"])
                for x in list(distancedffiltered.columns):
                    sisters = self.sistergraph.getsisterof(x)  # buraaa
                    ranks = []
                    for sister in sisters:
                        rank, _ = getrankanddistincol(distancedfclosedchannel, x, sister)
                        ranks.append(rank)
                    hitrankdf.loc[len(hitrankdf)] = [x, min(ranks)]

                hitrankdfs.append(hitrankdf)

            hitrankdfclosedchannel = pd.merge(hitrankdfclosedchannel, pd.concat(hitrankdfs,axis=0), on='caseid', how='inner')

        # hitrankdf'yi yaz
        hitrankdfclosedchannel.to_pickle(self.channelimportancespath+"hitrankdf.pkl")
        hitrankdfclosedchannel.to_csv(self.channelimportancespath + "hitrankdf.csv",index=False)

        #2'li istatistikleri çıkar ve yaz
        colnamesexceptcaseid = [x for x in hitrankdfclosedchannel.columns if x not in ["caseid",self.metafilter] ]
        statsstr = getstatsstr(hitrankdfclosedchannel,colnamesexceptcaseid)
        with open(self.channelimportancespath+ "stats.txt", "w") as file:file.write(statsstr)

        fig = histogrammer(hitrankdfclosedchannel,colnamesexceptcaseid,title="first hit rank histogram")

        plt.tight_layout()
        fig.savefig(self.channelimportancespath + "hitrankdist.png")
        plt.cla()  # Mevcut eksenleri temizle
        plt.clf()  # Figürü temizle
        plt.close(fig)  # Bellekten kaldır
        # end


    def createvisualofdistancematrix(self):
        for metatype,distancedffiltered in self.distancedfsfiltered.items():
            if len(distancedffiltered):
                sistergraphfiltered = self.sistergraph.createsubsistergraphofself(distancedffiltered.columns.to_list())
                createvisualofdistancematrix(distancedffiltered,sistergraphfiltered,self.visualdistancepath+metatype + "_distancematrix.png",
                                         checkwithinfirstnpred=self.checkwithinfirstnpred,
                                         numofline=self.numofline,figsizelenmultip=self.figsizelenmultip)

    def createcompareandhist(self):
        for metatype,distancedffiltered in self.distancedfsfiltered.items():

            if not len(distancedffiltered): continue

            plt.figure(figsize=(6.4, 4.8), dpi=100)

            numofcpucoretobeused = multiprocessing.cpu_count() - 1

            singlecasehistsbins = np.linspace(0, distancedffiltered.values.max(), self.nomofbins + 1)

            pool = multiprocessing.Pool(processes=numofcpucoretobeused)
            analyserobj = SimpleNamespace(**{k: getattr(self, k) for k in
                                             ["ymaxlim", "histpath",
                                              "checkwithinfirstnpred", "dataloader", "numofline", "comparepath",
                                              "channelcomparepath", "imchannels"]})
            analyserobj.__dict__.update({'sistergraph': self.sistergraph, "distancedf": distancedffiltered , "singlecasehistsbins": singlecasehistsbins})
            pool.starmap(compareandhistcreator,
                                       [(analyserobj, caseid, dists) for caseid, dists in distancedffiltered.items()])




