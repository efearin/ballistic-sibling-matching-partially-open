import os
from asyncio.subprocess import Process
import pandas as pd
import numpy as np
import random
import pickle
import multiprocessing
from types import SimpleNamespace
from math import floor
from .utils import (getfirstfile, getfirstfolder, markparser, readxml, makepath, readimg,
                                       rotatenpandpoints, scalenpandpoints, cropnparound, multiplynp,
                                       xmlpath2dict, maskpolygon, maskcircle,
                                       resizenp, shiftnp, sortdf, displayimgs,displaynps)
from .sisters import SistersGraph
from .normalizer import Normalizer
from pathlib import Path

"""
marks.xml içindeki circle'ların pointleri center, a point on circle şeklinde tüm noktalar x, y şeklinde 
y yukarıdan aşağıya artıyor görselde x soldan sağa 

utils.displaynps kullanabilirsin görselleri test etmek için
"""
class Augmenter:
    def __init__(self,isonline:bool,**kwargs):

        random.seed(0) #DO NOT CHANGE

        self.augfor="Im2Match" #DO NOT CHANGE

        self.isonline = isonline

        # distributed için hızlı offline sonuç almak için aşağıdaki
        # online ise aşağıdakinin bir anlamı yok zaten
        # dikkat her makinede randseed 0 olarak başlayacak aug parametreleri aynı olacak
        # yani tek makinada aug yapmakla dağıtık yapmak farklı aman dikkat
        # bu olay bir de datasetlerin ikisinin de yani distributed olan da olmayanın da fill yaptığı
        # yani drop last yapmadığı duruma göre yapılıyor aman dikkat!!!!
        if not isonline:
            self.augcaseids = kwargs.get("augcaseids", None)  # none ise hepsi toksa list of string sadece augcaseidlerin _0 _1 _2 si yapılacak
            self.onlyzeroaugcaseids = kwargs.get("onlyzeroaugcaseids", []) #val ve test için sadece _0 kullanılıyor ondan onlara aug yapma hiç boşa bunların sadece _0'ı oluşturulacak
            self.worldsize=kwargs.get("worldsize", 1)
            self.noderank = kwargs.get("noderank", 1)

            #bu problemartics olanlar elle toplananlar denk geldilçe yaz buraya bunlar kullanılmayacak
        self.problematiccaseids={"HIDDEN", #1000 içinde pq.tiff yok içinde pq.hz diye bir şey var
                                 }

        self.istest=kwargs.get("istest", False)  #true ise tek core kullanıyor paralelleştirme yok
        # sistersgraph'ından connected 8 grup alıyo sadece kalanlarını eliyor Sisters ile ilgili olanlar ve çıktı görselleri daha az sayıda oluyor sadece
        #onun dışında metalar normalizasyonlar marklar hep full set aynı zamanda crop sınırları da tüm görsellere göre belirleniyor yani aslında test olmayan halin sadece sisterları azaltılmış
        #görselleri haliyle azaltılmış hali gönül rahatlığıyla kullanılabilir


        ####CONTROLLABLES####
        self.augid = kwargs.get("augid", 99999 if self.istest else 30)  # farklı augmentationlar için farklı id'ler
        self.rawpathids = kwargs.get("rawpathids", [116,200,1000])  # 116,1000, 200 şu an
        self.inpfiletypes = kwargs.get("inpfiletypes", ["pq.tiff","texture.tiff","height.tiff"])     # if ends with "/" all files in folder ex: raw/ includes all filetypes in raw folder , "pq.tiff","texture.tiff"
                                                                        # rawpathids içindeki tüm hepsinde olmalı buraya yazdığın typelar
        self.outfiletypes = kwargs.get("outfiletypes", [])  # emptylist or filetypes bazı görselleri verip diğerini tahminle çıkarsın demek için bu var mesel texture verdim depth görselini çıkarmaya çalışsın gibi
                                                            # rawpathids içindeki tüm hepsinde olmalı buraya yazdığın typelar

        self.downsizeratio = kwargs.get("downsizeratio", 8) #width ve height bu sayıya bölünüyor küçültmek için
        self.numofaug = kwargs.get("numofaug", float('inf') if isonline else (3 if self.istest else 10) )   # num of augmentation populated from single
                                                    # if 0 only raw images
                                                    # _0 suffixed is always without augmentation
                                                    # in total numofaug+1 in and out for single caseid
        self.centercroptype = kwargs.get("centercroptype","firepin")  # center crop bu none ise crop yok tüm görsel "breech", "prime", "firepin"
        self.includeejector = kwargs.get("includeejector",True)  # True ise ejector mark olanlarda ejector'ı da alıyor yoksa 0 matris kullanıyor onlar için False ise yok zaten hiç

        # numofaug 0 ise aşağıdakiler None'a dönüştürülüyor
        self.rotate = kwargs.get("rotate", 180)  # +- rotate pivot is center in degree
        self.scale = kwargs.get("scale",0.01)  # 0.01 üzerine çıkma 0.02 belki +- enlarge reduce random within [1-scale, 1+scale]
        self.multip = kwargs.get("multip", 0.1)  # +- random multip within [1-multip, 1+multip]
        self.multipglobally = kwargs.get("multipglobally", False)   # false ise her görsel okuması için filetypes içindeki başka başka multiplier seçer her bir layer için yani mesela pq için ayrı height için ayrı gibi
                                                                    # true ise tüm birleştirilmiş filetypes içindeki görselleri sabit bir katsayıyla çarpar
                                                                    # output imge hiçbir şekilde multiply edilmiyor inpimg ne olusa olsun çıktı görseli olacaksa aynı olmalı
        self.zerooutoutsideofmarks = kwargs.get("zerooutoutsideofmarks", False)  # True ise şayet markların sışındaki alanları 0 yapıyor her bir channelda
                                                                                # her bir case'in kendine özgü center circle ve ejector poligon için ayrı ayrı
        self.shift = kwargs.get("shift", 200) #merkezde kalmıyor marklı alanlar frame içinde sağa sola oynuyor True ise shift edebildiği kadar edebilir sınırlar içinde 10 gibi int verirsen her yöne 10 piksel oynar bu 10 piksel downsize edilmeden önceki görselde 10 piksel unutma
        if self.shift: self.shiftglobally = kwargs.get("shiftglobally", False)#centercircle ve ejector false ise kendi içinde frame içinde rastgele bir yer alıyor centerler birlikte ejectorlar birlikte hareket ediyor tüm layerlarda
        #end of CONTROLLABLES

        self.createnecessaryparams(kwargs)

        if isonline: self.prepareforonlineaugment()

    def createnecessaryparams(self,kwargs):
        ##do not change below
        self.rawpaths = self.getrawpaths(self)
        #self.preparedpath = "../dataset_offline/prepared/"
        self.preparedpath = Path(__file__).resolve().parent.parent.parent / "dataset_offline" / "prepared"
        if self.centercroptype is None: self.includeejector = False # crop yoksa center'da her yer dahil zaten include ejector False olmalı yoksa eklemeye çalışacak sorun olur
        if not self.numofaug: self.rotate, self.scale, self.multip, self.multipglobally, self.shift, self.shiftglobally = None, None, None, None, None,None
        if self.shift and self.numofaug==1: raise ValueError("shift olacaksa augmentation 1'den büyük olmalı 1 olamaz. sadece merkezde olanları elemek için _0 kullanılmayacak train'de haliyle sadece _1 üzerinden eğitim yapılamaz _1 ve _2 olamı en azından.")
        # end

        #get original image height width
        #aşağıya rawshape olarak alındı alttaki
        #self.orgimhw = readimg(self.rawpaths[0] + getfirstfolder(self.rawpaths[0]) + "/000/" + self.inpfiletypes[0])[1:]

        ##get exact filetypes
        self.inpfiletypes = self.getexactfileslist(self,self.inpfiletypes)
        self.outfiletypes = self.getexactfileslist(self,self.outfiletypes)
        ##end

        #fiziki dosyası olup sisterda olmayan ya da tam tersi olanları bul ve problematiklere ekle
        self.updateproblematics_pathsister(self)
        #end

        ##some preperations


        self.auglog = pd.DataFrame(columns=["caseid", "rotate", "scale", "multiply", "centercenter", "ejectorcenter"])

        self.caseidslist=[]
        for rawpath in self.rawpaths: self.caseidslist.append([f for f in os.listdir(rawpath) if ( ((rawpath / f).is_dir()) and (f not in self.problematiccaseids) ) ])
        #if self.istest: self.caseidslist = [x[:8] for x in self.caseidslist]


        self.inpchannelsizes=[2 if x=="pq.tiff" else 1 for x in self.inpfiletypes]
        if self.outfiletypes: self.outchannelsizes=[2 if x=="pq.tiff" else 1 for x in self.inpfiletypes]

        #self.rawshape = readimg(self.rawpaths[0] + self.caseidslist[0][0] + "/000/" + self.inpfiletypes[0]).shape[1:]
        self.rawshape = readimg(self.rawpaths[0] / self.caseidslist[0][0] / "000" / self.inpfiletypes[0]).shape[1:]


    def offlineaugment(self):
        self.prepareforofflineaugment()
        self.prepareaugs()
        self.outputconfigfile()

    def prepareforofflineaugment(self):
        """distributed için ayrıldı burası offlineaugment içinden geri sokma"""
        self.createfolders()
        self.createmarksdfandedgelens()
        self.preparesisterdf()
        self.preparemetadf(self)
        if self.istest: self.shrinkcaseids()
        self.outputconfigfile() #replace edilecek yine en sonra offlineaugment içinde bu sadece distributed için gerekli

    def createfolders(self):
        self.preparedpath = makepath(self.preparedpath / str(self.augid) )
        self.inppath = makepath(self.preparedpath / "inps")
        if self.outfiletypes: self.outpath = makepath(self.preparedpath /  "outs")

    def createmarksdfandedgelens(self):
        """
        bunun ayrılması gerekti class objesi oluşturup da output vermeden tutabilmek gerekiyor çünkü
        Returns:
        """
        self.marksdf = self.getmarksdf(self)
        self.edgelens = self.getedgelens()



    @staticmethod
    def updateproblematics_pathsister(self):
        # bu path sister uymayanları buluyor metadf oluşturulduktan sonra metası sorunlu olanlar için updateproblematics_meta kullan daha sonra
        # fiziki dosyası olup sisterda olmayan ya da tam tersi olanları bul ve problematiklere ekle
        #caseidsfrompathsset fiziki dosya isimlerinden gelen caseidler
        caseidslist=[]
        for rawpath in self.rawpaths: caseidslist.append([f for f in os.listdir(rawpath) if ( ((rawpath / f).is_dir()) and (f not in self.problematiccaseids) ) ])
        caseidsfrompathsset = set(item for sublist in caseidslist for item in sublist)

        #caseidsfromsistersset sisters.csv dosyalarından gelenler
        sistersdf=[]
        for rawpathid, rawpath in zip(self.rawpathids, self.rawpaths):
            # if rawpathid == 116     : sistersdf.append(pd.read_csv("/".join(rawpath.split("/")[:-2])+"/sister.pair.txt", sep=',', header=None)) #116 için
            # elif rawpathid==1000    : sistersdf.append(pd.read_csv(rawpath+"random_1000_series.csv", header=None)) #1000 için
            # elif rawpathid==200     : sistersdf.append(pd.read_csv(rawpath+"200_series.csv", sep=";", header=None))
            if rawpathid == 116     : sistersdf.append(pd.read_csv(os.path.join(rawpath,"..","sister.pair.txt"), sep=',', header=None)) #116 için
            elif rawpathid==1000    : sistersdf.append(pd.read_csv(os.path.join(rawpath,"random_1000_series.csv"), header=None)) #1000 için
            elif rawpathid==200     : sistersdf.append(pd.read_csv(os.path.join(rawpath,"200_series.csv"), sep=";", header=None))
        sistersdf=pd.concat(sistersdf,ignore_index=True)
        sistersdf=sistersdf[~sistersdf.isin(self.problematiccaseids).any(axis=1)]
        caseidsfromsistersset= set(pd.unique(sistersdf.values.ravel()))

        #farkları güncelle
        self.problematiccaseids=self.problematiccaseids.union( (caseidsfromsistersset - caseidsfrompathsset) | (caseidsfrompathsset - caseidsfromsistersset) )



    def shrinkcaseids(self,numofsisterstohold=8):
        """test ise ve sister evreni küçültülmüşse tüm datasetleri sisters graph'ını kullanarak küçüklt"""
        if self.istest: self.sistersgraph = SistersGraph(self.sistersgraph.getallsistersdf()[:numofsisterstohold])
        self.sistersgraph.save(self.preparedpath / "sistergraph.gml")

        sistercouples = self.sistersgraph.getallpossiblecouplesdf()
        sistercouples.to_csv(self.preparedpath / "sistercouples.csv",index=False)
        sistercouples.to_pickle(self.preparedpath / "sistercouples.pkl")

        sistersdf = self.sistersgraph.getallsistersdf()
        sistersdf.to_csv(self.preparedpath / "sisters.csv",index=False)
        sistersdf.to_pickle(self.preparedpath / "sisters.pkl")

        caseidstohold = self.sistersgraph.getallcaseids()
        self.caseidslist=[ list(pd.Series(x)[pd.Series(x).isin(caseidstohold)]) for x in self.caseidslist]

    @staticmethod
    def getrawpaths(self):
        #rawbasepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset_offline","raw")
        rawbasepath = Path(__file__).resolve().parent.parent.parent / "dataset_offline" / "raw"
        rawpaths=[]
        for rawpathid in self.rawpathids:

            # if rawpathid == 116:rawpaths.append("../dataset_offline/raw/Seleced_Sisters_raw_116/Seleced_Sisters_raw_9x19_116/evidence_list/")
            # elif rawpathid == 1000:rawpaths.append("../dataset_offline/raw/selected_Sisters_3D_1000/")
            # elif rawpathid == 200:rawpaths.append("../dataset_offline/raw/random_200_sisters/")

            if rawpathid == 116:       rawpaths.append( rawbasepath / "Seleced_Sisters_raw_116" / "Seleced_Sisters_raw_9x19_116" / "evidence_list")
            elif rawpathid == 1000:    rawpaths.append( rawbasepath / "selected_Sisters_3D_1000")
            elif rawpathid == 200:     rawpaths.append( rawbasepath / "random_200_sisters")

        return rawpaths

    @staticmethod
    def getexactfileslist(self,filelist):
        # firstcasefolder=self.rawpaths[0] + getfirstfolder(self.rawpaths[0]) + "/000/"
        firstcasefolder = self.rawpaths[0] / getfirstfolder(self.rawpaths[0]) / "000"
        exactfilelist=[]
        for x in filelist:
            if x.endswith("/"): exactfilelist+=[x+y for y in sorted(os.listdir(firstcasefolder / x))] #todo burası neden var anlamadım ya
            else: exactfilelist.append(x)
        return exactfilelist

    @staticmethod
    def polygonpointsapply(row):
        xvals = [item[0] for item in row]
        yvals = [item[1] for item in row]
        return max(xvals)-min(xvals), max(yvals)-min(yvals)

    @staticmethod
    def findcenterofpolygon(points):
        t,r,d,l =Augmenter.getbordersofpolygonrect(points)
        return (r+l)/2, (d+t)/2

    @staticmethod
    def getbordersofpolygonrect(points):
        """polygonun en üst en sağ en alt en sol değerlerini dönüyor sırayla"""
        xvals = [item[0] for item in points]
        yvals = [item[1] for item in points]
        return min(yvals), max(xvals), max(yvals), min(xvals)

    @staticmethod
    def getspansofpolygonrect(points):
        """ topdown span (yspan), leftrightspan (xspan) şeklinde dönüyor"""
        t,r,d,l=Augmenter.getbordersofpolygonrect(points)
        return d-t, r-l

    @staticmethod
    def getradiusofpolygon(points):
        return max(Augmenter.getspansofpolygonrect(points))/2

    @staticmethod
    def getspaces(edgelen:int,circle=None,ejector=None):
        """
        Args:
            framelen: kare olduğu için tek kenarı
            marklimits: top right down left order
        Returns: (topdown , leftright) merkeze konumlandırdığı için sol ve sağda aynı yukarıda ve aşağıda aynı boşluk var
        topdown boşluk +- topdown boşluk şeklinde oynayabilir olarak kullanılmalı tek tarafındaki boşluk toplam boşluk değil
        """
        spans = [] # order of elements : [topdown span (yspan), leftright span (xspan)]
        if circle is not None: spans.append([circle["radius"]*2]*2)
        if ejector is not None: spans.append(Process.getspansofpolygonrect(ejector.points))
        yspan = max([item[0] for item in spans])
        xspan = max([item[1] for item in spans])
        return (edgelen-yspan)/2, (edgelen-xspan)/2


    def getcropsize(self):

        minedgelens={}
        for col in [ x for x in self.marksdf.columns if x!="caseid"]:
            if col=="ejector":
                xyedgelens = self.marksdf[col].dropna().str.get("points").apply(lambda row: pd.Series(self.polygonpointsapply(row)))
                xyedgelens.columns=["xlen","ylen"]
                edgelen = xyedgelens.values.max()
                minedgelens[col] = [edgelen, edgelen]
                #alttaki satır ayrı ayrı seçiyor bize ama kare lazım açıklaması aşağıda
                #minedgelens[col] = [xyedgelens["xlen"].max(), xyedgelens["ylen"].max()]
                # mermiyi augment ederken döndürürsek ejector her türlü içinde kalsın alanın diye ejectı'ı içine alan en küçük daire olarak crop düşünüyoruz
                # o yüzden kare olması lazım crop alanın minedgelenslerden en büyük olanı iki boyutta da seç!!
            else:
                #plt.hist( self.marksdf[col].str.get("radius"),bins=50)
                #plt.show()
                edgelen = 2 * self.marksdf[col].str.get("radius").max()
                minedgelens[col] = [edgelen,edgelen]
        return minedgelens

    @staticmethod
    def getmarksdf(self,savefile=True):
        """

        Args:
            caseids:

        Returns: all in x,y order for points

        """
        marksdf = pd.DataFrame(columns=["caseid", "firepin", "prime", "breech", "ejector"])
        for rawpath,caseids in zip(self.rawpaths,self.caseidslist):
            for caseid in caseids:
                marks = markparser(readxml(rawpath / caseid / "000" / "marks.xml"))
                marksdf.loc[len(marksdf)]=[caseid,marks["firepin"],marks["prime"],marks["breech"],marks.get("ejector",None)]

        if savefile:
            marksdf.to_csv(self.preparedpath / "marks.csv", index=False)
            marksdf.to_pickle(self.preparedpath / "marks.pkl")

        return marksdf

    def getedgelens(self):
        """

        Args:
            marksdf: x,y şeklinde tğm değerler

        Returns: x,y şeklinde

        """
        if self.centercroptype is None: return None

        #center and side edgelen
        minedgelens = self.getcropsize()
        edgelens = {}

        edgelens["center"] = minedgelens[self.centercroptype]
        edgelens["ejector"] = None if not self.includeejector else minedgelens["ejector"]

        if edgelens["ejector"] is None: return edgelens[("center")]
        else: return [ max(edgelens["center"][0],edgelens["ejector"][0]), max(edgelens["center"][1],edgelens["ejector"][1]) ]


    def createsistergraph(self):
        """
        preparesisterdf içine alma kulanılabilir ayrıca olsun augmenter save etmeden
        """
        ##pair csv file düzenle kaydet
        sistersdf=[]
        for rawpathid, rawpath in zip(self.rawpathids, self.rawpaths):
            # if rawpathid == 116     : sistersdf.append(pd.read_csv("/".join(rawpath.split("/")[:-2])+"/sister.pair.txt", sep=',', header=None)) #116 için
            # elif rawpathid==1000    : sistersdf.append(pd.read_csv(rawpath+"random_1000_series.csv", header=None)) #1000 için
            # elif rawpathid==200     : sistersdf.append(pd.read_csv(rawpath+"200_series.csv", sep=";", header=None))
            if rawpathid == 116     : sistersdf.append(pd.read_csv(rawpath.parent / "sister.pair.txt", sep=',', header=None)) #116 için
            elif rawpathid==1000    : sistersdf.append(pd.read_csv(rawpath / "random_1000_series.csv", header=None)) #1000 için
            elif rawpathid==200     : sistersdf.append(pd.read_csv(rawpath / "200_series.csv", sep=";", header=None))
        sistersdf=pd.concat(sistersdf,ignore_index=True)
        sistersdf=sistersdf[~sistersdf.isin(self.problematiccaseids).any(axis=1)]

        sistersdf = pd.DataFrame( {'0': sistersdf[[0, 1]].min(axis=1),'1': sistersdf[[0, 1]].max(axis=1) })
        sistersdf = sistersdf.drop_duplicates()

        self.sistersgraph = SistersGraph(sistersdf)

    def preparesisterdf(self):
        self.createsistergraph()
        self.sistersgraph.save(self.preparedpath / "sistergraph.gml")

        sistercouples = self.sistersgraph.getallpossiblecouplesdf()
        sistercouples = sortdf(sistercouples)

        sistercouples.to_csv(self.preparedpath / "sistercouples.csv",index=False)
        sistercouples.to_pickle(self.preparedpath / "sistercouples.pkl")

        sistersdf = self.sistersgraph.getallsistersdf()
        sistersdf = sortdf(sistersdf)
        sistersdf.to_csv(self.preparedpath / "sisters.csv",index=False)
        sistersdf.to_pickle(self.preparedpath / "sisters.pkl")

        ##end

    @staticmethod
    def preparemetadf(self):

        metadf = self.getrawmetadf(self.rawpaths, self.caseidslist, self.problematiccaseids)
        #self.rawmetadf = metadf.copy()

        metadf.to_csv(self.preparedpath / "metadata_raw.csv", index=False)
        metadf.to_pickle(self.preparedpath / "metadata_raw.pkl")

        ##normalise metadata dataframe
        categoricals = ["caliber"]
        untouch = ["caseid"]
        normalizer = Normalizer()
        metadf=normalizer(metadf,categoricals,untouch)
        #self.metadf = metadf
        normalizer.save(self.preparedpath / "metadatanormalizer.dict")
        self.normalizerconf=normalizer.getsavedict()
        metadf.to_csv(self.preparedpath / "metadata.csv", index=False)
        metadf.to_pickle(self.preparedpath / "metadata.pkl")
        self.metalen = len(metadf.columns)-1 #kaydedilecek conf içine
        #end


    @staticmethod
    def getrawmetadf(rawpaths,caseidslist,problematiccaseids=[]):

        ##metadata dataframe'i oluştur ve döndür
        metadf = []
        for rawpath, caseids in zip(rawpaths, caseidslist):
            metadf.append(pd.DataFrame([xmlpath2dict(rawpath / x / "000" / "metadata.xml") for x in caseids]))
        metadf = pd.concat(metadf, ignore_index=True)
        metadf = metadf[~metadf.id.isin(problematiccaseids)]
        # caseid sütununda tekrar eden değerleri bul
        duplicates = metadf[metadf.duplicated(subset=['id'], keep="first")]
        # Tekrar edenlerin tekini tut kalanını sil
        metadf = metadf.drop(duplicates.index)  # TODO:duplicate'ları silerken id aynıysa birini tut kanalnarı sil diyoruz id dışındaki metaların aynı olup olmadığının kontrolü yok özdeş mi bakılabilir

        metadf.rename(columns={'id': 'caseid'}, inplace=True)
        metadf.date = pd.to_datetime(metadf.date, format='%a %b %d %H:%M:%S %Y')
        for x in ['ejectorAngle', 'maxDepthInMicrons', 'widthInMicrons']: metadf[x] = metadf[x].astype(float)
        metadf = metadf.sort_values(by='caseid')

        return metadf



    def prepareaugs(self):
        numofcpucoretobeused = multiprocessing.cpu_count() - 1
        #if self.istest: numofcpucoretobeused = 1
        auglog=[]
        for rawpath,caseids in zip(self.rawpaths, self.caseidslist):

            if not caseids: continue

            params = SimpleNamespace(**{x:vars(self)[x] for x in [  "onlyzeroaugcaseids",
                                                                    "centercroptype","marksdf","includeejector",
                                                                    "inpfiletypes",
                                                                    "zerooutoutsideofmarks","edgelens","inppath","outfiletypes","outpath",
                                                                    "downsizeratio",
                                                                    "numofaug","rotate","scale","multip","multipglobally",
                                                                    "shift","shiftglobally"] if x in vars(self)})
            params.rawpath=rawpath

            pool = multiprocessing.Pool(processes=numofcpucoretobeused)
            caseidstobeauged = list(set(caseids) & set(self.augcaseids)) if self.augcaseids is not None else caseids
            if len(caseidstobeauged)>0:
                results = pool.starmap(offlineaugmentation,[(caseid, params) for caseid in caseidstobeauged])
                pool.close()
                pool.join()
                auglog.append(pd.concat(results).reset_index(drop=True))

        auglog = pd.concat(auglog, ignore_index=True)
        ##tüm augların nasıl yapıldığı bilgisini kaydet
        auglog.to_csv(self.preparedpath / "auglog.csv", index=False)
        auglog.to_pickle(self.preparedpath / "auglog.pkl")
        ##end

    def outputconfigfile(self):
        ##get imshapes
        # if len(self.inpfiletypes): self.inpshape = np.load(getfirstfile(self.preparedpath+"inps/",fileextension=".npy")).shape
        # if len(self.outfiletypes): self.outshape = np.load(getfirstfile(self.preparedpath+"outs/",fileextension=".npy")).shape
        if len(self.inpfiletypes): self.inpshape = ([sum(self.inpchannelsizes) * (2 if (self.includeejector and self.centercroptype is not None) else 1)] +
                                                    [int(x)//self.downsizeratio for x in (self.edgelens if self.edgelens else self.rawshape) ])
        if len(self.outfiletypes): self.outshape = ([sum(self.outchannelsizes) * (2 if (self.includeejector and self.centercroptype is not None)  else 1)]+
                                                    [int(x)//self.downsizeratio for x in (self.edgelens if self.edgelens else self.rawshape)])
        ##end


        ##config dosyasını hem txt hem dict olarak kaydet
        configstosave = ["istest",
                         "normalizerconf",
                         "rawshape",
                         "augcaseids","onlyzeroaugcaseids",
                         "worldsize", "noderank",
                         "problematiccaseids",
                         "augid", "rawpathids", "rawpaths", "preparedpath",
                         "inpfiletypes","outfiletypes",
                         "inpchannelsizes","outchannelsizes",
                         "centercroptype", "includeejector", "zerooutoutsideofmarks",
                         "numofaug", "rotate", "scale", "multip",
                         "multipglobally",
                         "inpshape", "outshape", "metalen",
                         "shift","shiftglobally",
                         "edgelens", #downsize öncesi edgelen bu  işlem çıktısında inpshape'e bak
                         "downsizeratio"]

        with open(self.preparedpath / "config.txt", 'w') as file:
            # Listeyi satır satır dosyaya yaz
            for var in configstosave:
                if var in vars(self): file.write(var + ": " + str(vars(self)[var]) + '\n')

        with open(self.preparedpath / "config.dict", 'wb') as file:
            pickle.dump({var: vars(self)[var] for var in configstosave if var in vars(self)}, file)
        ##end

    def _prepareforonlineaugmentapply(self,caseid):

        #hangi yolda olduğunu bul önce
        for idx, x in enumerate(self.caseidslist):
            if caseid in x: rawpath = self.rawpaths[idx]

        ## center of center circle and ejector if in use
        # radius of center circle and ejector (ejector bir çembere sığsa şeklinde)
        casehasejector = None
        cropcentersraw = []
        radiusesraw = []
        if self.centercroptype:
            casemarks = self.marksdf[self.marksdf.caseid == caseid]
            centercirclemarkparamsraw = casemarks[self.centercroptype].iloc[0]
            cropcentersraw.append(centercirclemarkparamsraw["center"])
            radiusesraw.append(centercirclemarkparamsraw["radius"])
            if self.includeejector:
                casehasejector = not casemarks.ejector.isnull().values[0]
                if casehasejector:  # ejectore de bakılcaksa ve silah ejectorlüyse
                    ejectorpolygonmarkparamsraw = casemarks["ejector"].iloc[0]["points"]
                    cropcentersraw.append(Augmenter.findcenterofpolygon(ejectorpolygonmarkparamsraw))
                    radiusesraw.append(Augmenter.getradiusofpolygon(ejectorpolygonmarkparamsraw))
        # end

        # create non augmented raw based inp and out

        # tüm hepsini oku maskeleniyorsa maskele
        inpimrawlist = []
        for x in self.inpfiletypes:
            ri = readimg(rawpath / caseid / "000" / x)
            if x == "pq.tiff": ri = ri[:-1, :, :]  # pq.tiff'te hep son layer 0 array yersiz tutmak
            if self.zerooutoutsideofmarks:
                i = maskcircle(ri, centercirclemarkparamsraw["center"], centercirclemarkparamsraw["radius"])
                if self.includeejector and casehasejector:
                    i = i + maskpolygon(ri, ejectorpolygonmarkparamsraw)
                inpimrawlist.append(i)
            else:
                inpimrawlist.append(ri)
        inpimraw = np.concatenate(inpimrawlist, axis=0)

        if self.outfiletypes:
            ## oku ve gerekiyorsa maskele
            outimrawlist = []
            for x in self.outfiletypes:
                ri = readimg(rawpath / caseid / "000"/ x)
                if self.zerooutoutsideofmarks:
                    i = maskcircle(ri, centercirclemarkparamsraw["center"], centercirclemarkparamsraw["radius"])
                    if self.includeejector and casehasejector:
                        i = i + maskpolygon(ri, ejectorpolygonmarkparamsraw)
                    outimrawlist.append(i)
                else:
                    outimrawlist.append(ri)
            outimraw = np.concatenate(outimrawlist, axis=0)

        return casehasejector, cropcentersraw, radiusesraw, inpimrawlist, outimrawlist if self.outfiletypes else None

    def prepareforonlineaugment(self):
        """ online ise augmentation tüm raw imgleri burası tutacak dataset id ile istedikçe verecek """

        self.createfolders()
        self.createmarksdfandedgelens()

        self.preparesisterdf()
        self.preparemetadf(self)
        if self.istest: self.shrinkcaseids()
        self.outputconfigfile()

        caseidsseries = self.sistersgraph.getallcaseids()
        # self.rawimgdf =pd.DataFrame(caseidsseries.swifter.apply(self._prepareforonlineaugmentapply).tolist(),
        #                             columns=["casehasejector","cropcentersraw","radiusesraw","inpimrawlist","outimrawlist"])
        self.rawimgdf = pd.DataFrame(caseidsseries.apply(self._prepareforonlineaugmentapply).tolist(),
                                     columns=["casehasejector", "cropcentersraw", "radiusesraw", "inpimrawlist","outimrawlist"])
        self.rawimgdf["caseid"] = caseidsseries


    def __call__(self,caseid):
        """onlineaugment bu aslında bunu her çağırdığında augment yapıp atıyor"""

        rawrow = self.rawimgdf[self.rawimgdf.caseid == caseid]

        inpimrawlist= rawrow.inpimrawlist.values[0]
        radiusesraw = rawrow.radiusesraw.values[0]
        cropcentersraw = rawrow.cropcentersraw.values[0]
        casehasejector = rawrow.casehasejector.values[0]
        outimrawlist = rawrow.outimrawlist.values[0]

        inpimraw=np.concatenate(inpimrawlist, axis=0)

        r, s = random.uniform(-self.rotate,self.rotate), random.uniform(1-self.scale,1+self.scale) # rotate, scale

        #aşağıda shiftleri çıkar inputta da outputta da kullan
        shifts = [[0, 0]] * len(radiusesraw)
        if cropcentersraw:
            if self.shift:
                spaces = [self.edgelens[0] / 2 - s * radious for radious in radiusesraw]
                if self.shiftglobally:
                    space = min(spaces)
                    if type(self.shift)==int: space=min(space,self.shift)
                    shifts = [floor(random.uniform(-space, space)), floor(random.uniform(-space, space))] * len(spaces)
                else:
                    # shifts = [[floor(random.uniform(-space, space)), floor(random.uniform(-space, space))] for space in spaces]
                    shifts=[]
                    for space in spaces:
                        if self.shift: space = min(self.shift, space)
                        shifts.append( [floor(random.uniform(-space, space)), floor(random.uniform(-space, space))] )
        #end


        #inimp
        m = random.uniform(1 - self.multip, 1 + self.multip) if self.multipglobally else [random.uniform(1 - self.multip, 1 + self.multip) for x in self.inpchannelsizes]  # multiplier sadece inpimglerde bu outta yok asla
        inpim = multiplynp(inpimraw, m) if self.multipglobally else np.concatenate( [multiplynp(inpimrawlist[x], m[x]) for x in range(len(m))], axis=0)

        if cropcentersraw:

            inpim, inpcenters = rotatenpandpoints(inpim, r, cropcentersraw)
            inpim, inpcenters = scalenpandpoints(inpim, s, inpcenters)
            inpim = [cropnparound(shiftnp(inpim,shift[0],shift[1]), self.edgelens, center) for center,shift in zip(inpcenters,shifts)]

            if self.includeejector and not casehasejector: inpim.append(np.zeros(inpim[0].shape))
            inpim = np.concatenate(inpim, axis=0)

        else:
            """centerlar crop edilmiyorsa shift yok zaten rotate ediyor o yeterince kapsar"""
            inpim = rotatenpandpoints(inpim, r)
            inpim = scalenpandpoints(inpim, s)


        inpim = resizenp(inpim, downsizeratio=self.downsizeratio)
        inpim = inpim.astype(np.uint8)
        if inpim.shape[0] != 1 : np.squeeze(inpim)
        #end

        outim=None

        #outimp
        if self.outfiletypes:

            outimraw = np.concatenate(outimrawlist, axis=0)

            if rawrow.cropcentersraw:
                outim, outcenters = rotatenpandpoints(outimraw, r, cropcentersraw) #outcenters ile inpcenters aynı olmak zorunda
                outim, outcenters = scalenpandpoints(outim, s, outcenters)
                outim = [cropnparound(shiftnp(outim,shift[0],shift[1]), self.edgelens, center)  for center,shift in zip(outcenters,shifts)]
                if self.includeejector and not casehasejector: outim.append(np.zeros(outim[0].shape))
                outim = np.concatenate(outim, axis=0)

            else:
                """centerlar crop edilmiyorsa shift yok zaten rotate ediyor o yeterince kapsar"""
                outim = rotatenpandpoints(outimraw, r)
                outim = scalenpandpoints(outim, s)

            outim = resizenp(outim, downsizeratio=self.downsizeratio)
            outim = outim.astype(np.uint8)

            if outim.shape[0] != 1: np.squeeze(outim)

        return inpim, outim


##augmentation paralelleştirilmiş fonksiyon
def offlineaugmentation( caseid ,params ):

    auglog = pd.DataFrame(columns=["caseid", "rotate", "scale", "multiply", "shift", "centercenter", "ejectorcenter"])

    #kendi hallerini ve augmented hallerini oluştur

    #imstodisplay=[]
    #outs = []

    imgssavename = caseid + "_0.npy"

    ## center of center circle and ejector if in use
    # radius of center circle and ejector (ejector bir çembere sığsa şeklinde)
    cropcentersraw=[]
    radiusesraw=[]
    if params.centercroptype :
        casemarks = params.marksdf[params.marksdf.caseid == caseid]
        centercirclemarkparamsraw = casemarks[params.centercroptype].iloc[0]
        cropcentersraw.append(centercirclemarkparamsraw["center"])
        radiusesraw.append(centercirclemarkparamsraw["radius"])
        if params.includeejector:
            casehasejector = not casemarks.ejector.isnull().values[0]
            if casehasejector: #ejectore de bakılcaksa ve silah ejectorlüyse
                ejectorpolygonmarkparamsraw = casemarks["ejector"].iloc[0]["points"]
                cropcentersraw.append(Augmenter.findcenterofpolygon(ejectorpolygonmarkparamsraw))
                radiusesraw.append(Augmenter.getradiusofpolygon(ejectorpolygonmarkparamsraw))
    #end

    #create non augmented raw based inp and out

    # tüm hepsini oku maskeleniyorsa maskele
    inpimrawlist=[]
    for x in params.inpfiletypes:
        ri = readimg(params.rawpath / caseid / "000" / x)
        if x=="pq.tiff":ri=ri[:-1,:,:] # pq.tiff'te hep son layer 0 array yersiz tutmak
        if params.zerooutoutsideofmarks:
            i = maskcircle(ri, centercirclemarkparamsraw["center"], centercirclemarkparamsraw["radius"])
            if params.includeejector and casehasejector:
                i = i+ maskpolygon(ri, ejectorpolygonmarkparamsraw)
            inpimrawlist.append(i)
        else:
            inpimrawlist.append(ri)

    inpchannelsizes=[x.shape[0] for x in inpimrawlist] #TODO:self.inpchannelsizes kullan bunun yerine
    inpimraw = np.concatenate(inpimrawlist, axis=0)

    #croplanıyorsa cropla
    if cropcentersraw:
        inpim = [cropnparound(inpimraw, params.edgelens, x) for x in cropcentersraw]
        if params.includeejector and not casehasejector: inpim.append(np.zeros(inpim[0].shape))
        inpim = np.concatenate(inpim, axis = 0)
    else: inpim=inpimraw

    #kaydet
    inpim = resizenp(inpim,downsizeratio=params.downsizeratio)
    inpim = inpim.astype(np.uint8)
    np.save(params.inppath / imgssavename, np.squeeze(inpim) if inpim.shape[0]!=1 else inpim )


    if params.outfiletypes:
        ## oku ve gerekiyorsa maskele
        outimrawlist = []
        for x in params.outfiletypes:
            ri = readimg(params.rawpath / caseid / "000" / x)
            if params.zerooutoutsideofmarks:
                i = maskcircle(ri, centercirclemarkparamsraw["center"], centercirclemarkparamsraw["radius"])
                if params.includeejector and casehasejector:
                    i = i + maskpolygon(ri, ejectorpolygonmarkparamsraw)
                outimrawlist.append(i)
            else:
                outimrawlist.append(ri)

        outimraw = np.concatenate(outimrawlist, axis=0)
        # TODO:self.outchannelsizes kullan bunun yerine ama o kısım eksik kontrol et belki de gerek yoktur!!!

        #croplanıyorsa cropla
        if cropcentersraw:
            outim = [cropnparound(outimraw, params.edgelens, x) for x in cropcentersraw]
            if params.includeejector and not casehasejector: outim.append(np.zeros(outim[0].shape))
            outim = np.concatenate(outim, axis=0)
        else: outim=outimraw

        #kaydet
        outim = resizenp(outim, downsizeratio=params.downsizeratio)
        outim = outim.astype(np.uint8)
        np.save(params.outpath / imgssavename, np.squeeze(outim) if inpim.shape[0] != 1 else outim)


    auglog.loc[len(auglog)] = [imgssavename,
                               0,1,1, [0,0] if params.shiftglobally else [[0, 0]] * len(radiusesraw),
                               list(cropcentersraw[0]) if cropcentersraw else None ,
                               list(cropcentersraw[1]) if len(cropcentersraw)==2 else None]

    if caseid in params.onlyzeroaugcaseids: return auglog # sadece _0 oluşturulacak listenin içindeyse _1 ve devamını oluşturma

    ##create augmentations
    for augid in range(1,params.numofaug+1):

        imgssavename =  caseid + "_"+str(augid)+".npy"

        r, s = random.uniform(-params.rotate,params.rotate), random.uniform(1-params.scale,1+params.scale) # rotate, scale
        #aşağıda shiftleri çıkar inputta da outputta da kullan
        shifts = [[0, 0]] * len(radiusesraw)
        if cropcentersraw:
            if params.shift:
                spaces = [params.edgelens[0] / 2 - s * radious for radious in radiusesraw]
                if params.shiftglobally:
                    space = min(spaces)
                    if type(params.shift)==int: space=min(space,params.shift)
                    shifts = [[floor(random.uniform(-space, space)), floor(random.uniform(-space, space))]] * len(spaces)
                else:
                    # shifts = [[floor(random.uniform(-space, space)), floor(random.uniform(-space, space))] for space in spaces]
                    shifts=[]
                    for space in spaces:
                        if params.shift: space = min(params.shift, space)
                        shifts.append( [floor(random.uniform(-space, space)), floor(random.uniform(-space, space))] )


        #inimp
        m = random.uniform(1 - params.multip, 1 + params.multip) if params.multipglobally else [random.uniform(1 - params.multip, 1 + params.multip) for x in inpchannelsizes]  # multiplier sadece inpimglerde bu outta yok asla
        inpim = multiplynp(inpimraw, m) if params.multipglobally else np.concatenate( [multiplynp(inpimrawlist[x], m[x]) for x in range(len(m))], axis=0)

        if cropcentersraw:

            inpim, inpcenters = rotatenpandpoints(inpim, r, cropcentersraw)
            inpim, inpcenters = scalenpandpoints(inpim, s, inpcenters)
            inpim = [cropnparound(shiftnp(inpim,shift[0],shift[1]), params.edgelens, center) for center,shift in zip(inpcenters,shifts)]

            if params.includeejector and not casehasejector: inpim.append(np.zeros(inpim[0].shape))
            inpim = np.concatenate(inpim, axis=0)

        else:
            """centerlar crop edilmiyorsa shift yok zaten rotate ediyor o yeterince kapsar"""
            inpim = rotatenpandpoints(inpim, r)
            inpim = scalenpandpoints(inpim, s)


        inpim = resizenp(inpim, downsizeratio=params.downsizeratio)
        inpim = inpim.astype(np.uint8)
        np.save(params.inppath / imgssavename, np.squeeze(inpim) if inpim.shape[0] != 1 else inpim)
        #end

        #outimp
        if params.outfiletypes:

            if cropcentersraw:
                outim, outcenters = rotatenpandpoints(outimraw, r, cropcentersraw) #outcenters ile inpcenters aynı olmak zorunda
                outim, outcenters = scalenpandpoints(outim, s, outcenters)
                outim = [cropnparound(shiftnp(outim,shift[0],shift[1]), params.edgelens, center)  for center,shift in zip(outcenters,shifts)]
                if params.includeejector and not casehasejector: outim.append(np.zeros(outim[0].shape))
                outim = np.concatenate(outim, axis=0)

            else:
                """centerlar crop edilmiyorsa shift yok zaten rotate ediyor o yeterince kapsar"""
                outim = rotatenpandpoints(outimraw, r)
                outim = scalenpandpoints(outim, s)

            outim = resizenp(outim, downsizeratio=params.downsizeratio)
            outim = outim.astype(np.uint8)
            np.save(params.outpath / imgssavename, np.squeeze(outim) if inpim.shape[0] != 1 else outim)
        #end

        auglog.loc[len(auglog)] = [imgssavename,
                                   r, s, m, shifts[0] if params.shiftglobally else shifts,
                                   inpcenters[0] if inpcenters else None ,
                                   inpcenters[1] if len(inpcenters)==2 else None] #outcenters ile inpcenters aynı olmak zorunda

    return auglog

