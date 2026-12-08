#from copyreg import pickle
from types import SimpleNamespace
import pandas as pd
import os

from .utils.saveobj import *
from .utils.convdimchange import layerdimchange,convdimchange,pooldimchange
from .utils.slicemerger import mergeslicelist
from math import prod,perm
import warnings, sys

"""


"""

class Conf():
    def __init__(self,conf,kwargs):
        """
        Indipendent yaratılacak değişkenler buraya
        Yani kullanıcının değiştirmek için hükmedebileceği
        """
        self.independentvars=None

    def createdependents(self,conf):
        """
        Dependent olarak otomatik independentler ile yaratılacaklar buraya
        Buraya kullanıcı müdahalese seçim şansı yok
        """
        pass

    def __eq__(self, other):
        if self.independentvars!=other.independentvars: return False
        for k,v in vars(self).items():
            if isinstance(v,Conf):
                if v.independentvars != getattr(other,k).independentvars: return False
        return True

    def save (self,path):
        d = self.getindependents()
        saveobj(d,path)

    def getindependents(self):
        d=self.independentvars
        for k, v in vars(self).items():
            if isinstance(v, Conf):
                d = d | {k+"_"+kk:vv for kk,vv in v.independentvars.items()}
        return d


class Config(Conf):

    def __init__(self,*args,**kwargs):

        """
        string path verirsen args olarak load eder ordan dict file'ı vermen lazım o dict fileda da independent vars var
        dependent olanları da ona göre oluşturuyor
        save ederken independentvarsları dict olarak kaydediyor
        if you add something new keep namespace usage instead of using dicts
        :param istest: binary if true data is limited model is simpler just to test if everything works
        """

        self.trainfor = "Im2Match"  # DONOTCHANGE

        if args: kwargs = loadobj(args[0])

        self.istest= kwargs.get("istest",True)
        self.randstate = kwargs.get("randstate",0)
        self.trainid= kwargs.get("trainid",99999 if self.istest else 30)
        self.isfold = kwargs.get("isfold", None) #fold ise inte gelecek buraya kaçıncı fold olduğu yani

        self.outputeachandeveryepoch= kwargs.get("outputeachandeveryepoch",5)

        self.epoch = kwargs.get("epoch", 3 if self.istest else 20) #tek bir sistercouple pass tek bir augmenatation suffix pair için bu asıl epoch allaugcombinationsincludedepoch
        self.gradaccumulation =kwargs.get("dataset_gradaccumulation", 3 if self.istest else 1) # yüksek batch sığmıyorsa mesela 16 batchsize olabiliyorsa sadece bunu2 yapıp 32 batchsizemış gibi eğitebilirsin uzun sürer ama stabil olur 16 lıkları akümüle ediyor böyle olunca
        self.basedonaugmentation = kwargs.get("basedonaugmentation",99999 if self.istest else 30) # augmentationid dataset_offline/prepared/ içindeki klasörlemeden birinin adı ya da direkt dict de olabilir

        #TODO: alttakiler regime olarak direkt verilebilir ya hiç sonradan hesaplanmasına gerek yok gibi
        self.initialcontrastiveepoch = kwargs.get("initialcontrastiveepoch", 1 if self.istest else 2)  # allaugcombinationsincludedepoch olmadan epoch içinden kaçıyla başta contrastive eğitelim
        self.marginstartend = kwargs.get("marginstartend", [[[0.05,0.3],0.3]] ) # [((0.05,0.3),0.3), ((0.3,0.5),0.2)] mesela epochların 0.3'ü kadar epochta önce 0.05'ten 0.3'e çıkıyor lineer sonra tüm epochların 0.2'sinde 0.5'e kadar çıkıyor sonra da sabit kalıyor demek

        self.independentvars=vars(self).copy()

        self.folder = FolderConf(self, kwargs)
        self.loss = LossConf(self, kwargs)
        self.dataset = DatasetConf(self, kwargs)
        self.model = ModelConf(self,kwargs)
        self.optim = OptimConf(self,kwargs)

        self.createdependents()


    def createdependents(self):


        if self.gradaccumulation is None: self.gradaccumulation=1

        self.deleteexistingoutfolder = True if self.istest else False

        if type(self.basedonaugmentation)==dict:
            self.augmentationbaseconfig = SimpleNamespace(**self.basedonaugmentation)
        else:
            augmentationbaseconfigpath = f'../results/{self.trainid}/baseconfs/augmentation-config.dict'
            self.augmentationbaseconfig = SimpleNamespace(**loadobj(augmentationbaseconfigpath)) if os.path.isfile(augmentationbaseconfigpath) else SimpleNamespace(**loadobj(f'../dataset_offline/prepared/{self.basedonaugmentation}/config.dict'))
        self.basedonaugmentation = self.augmentationbaseconfig.augid
        self.independentvars["basedonaugmentation"] = self.basedonaugmentation

        #alttaki sıralama önemli
        self.folder.createdependents(self)
        self.loss.createdependents(self)
        self.dataset.createdependents(self)
        self.optim.createdependents(self)
        self.model.createdependents(self)

        self.allaugcombinationsincludedepoch = (self.dataset.numofiminuseforsinglecase**2)*self.epoch if not self.dataset.onlineaugmenter else self.epoch
        self.allaugcombinationsincludedinitialcontrastiveepoch = (self.dataset.numofiminuseforsinglecase**2)*self.initialcontrastiveepoch if not self.dataset.onlineaugmenter else self.initialcontrastiveepoch
        self.allaugcombinationsincludedoutputeachandeveryepoch = (self.dataset.numofiminuseforsinglecase**2)*self.outputeachandeveryepoch if not self.dataset.onlineaugmenter else self.outputeachandeveryepoch

        self.marginregime=[]
        for (strtval,endval),epochpercent in self.marginstartend: self.marginregime += [strtval + (x / (self.allaugcombinationsincludedepoch*epochpercent)) * (endval - strtval) for x in range(int(self.allaugcombinationsincludedepoch*epochpercent))]
        if len(self.marginregime)<self.allaugcombinationsincludedepoch: self.marginregime+=[endval]*(self.allaugcombinationsincludedepoch-len(self.marginregime))

        if self.model.useoutlayernormalization :
            warnings.warn("modelin çıktı katmanında normalizasyon var -> margin değerinin upper limitine dikkat et. örneğin l2 kullanıyorsan mesafe metriği olarak normalize edilmiş birim kürede max iki nokta uzaklıklığı 2 olabilir.")
            if self.marginregime[-1] >= 2:
                sys.exit("l2 norm ile outlayerda normalization var ve margin son değerin 2'den büyük ne yapmaya çalışıyorsun git burdan.")


        self.lossregime = (["contrastive" for x in range(self.allaugcombinationsincludedinitialcontrastiveepoch)] +
                           ["triplet" for x in range(self.allaugcombinationsincludedepoch-self.allaugcombinationsincludedinitialcontrastiveepoch)])


    def updaterankandworldsize(self,rank,worldsize):
        self.rank = rank #must be
        self.worldsize= worldsize #must be

        self.dataset.rank = rank
        self.dataset.worldsize = worldsize

        self.model.rank=rank
        self.model.worldsize = worldsize



class LossConf(Conf):
    def __init__(self,conf:Config,kwargs):
        self.distance=kwargs.get("loss_distance","l2") #cosine, l2
        self.independentvars = vars(self).copy()

    def createdependents(self,conf):
        self.losstype = "triplet" if conf.initialcontrastiveepoch==0 else "contrastive"   # triplet or contrastive
        self.margin=conf.marginstartend[0][0]


class FolderConf(Conf):
    def __init__(self,conf:Config,kwargs):

        self.independentvars = vars(self).copy()
        pass
    def createdependents(self,conf:Config):
        self.root = '../results/'+str(conf.trainid)+"/"
        self.isfold = conf.isfold
        if conf.isfold is not None: self.root+=str(conf.isfold)+"/"
        self.trainid = conf.trainid


class DatasetConf(Conf):
    def __init__(self,conf:Config,kwargs):

        self.onlineaugmenter = kwargs.get("dataset_onlineaugmenter", None) #False ya da aufmenter'ın kendisi preprocess.augmenter Augmenter() tipinde olmalı

        self.holdallimgsinmemory = kwargs.get("dataset_holdallimgsinmemory", True) # sadece train set için bu val ve test set memoryde sürekli zaten train memoryde tutulsun mu her item çağrıldığında hddden mi okun - ram yetersizse bunu False yap yoksa sorun data kaç gb olacak öncemli
        self.usehalfprecision = kwargs.get("dataset_usehalfprecision", False) # output etti gpu'daki tensoru 16 bit tutar float16 olarak yani False ise float32 tutar gpu'ya daha fazla sıkıştırıp girdiden feragat etmek için kullanılabilir
                                      # bunu kullanınca modelin çok küçük olması ve gradyanların da çok büyük küçük flan olmaması lazım hemen nan gelmeye başlıyor yoksa losslar kapalı tutmak her durumda daha iyi

        self.withmeta =  kwargs.get("dataset_withmeta", ["widthInMicrons","maxDepthInMicrons"]) #metadata kullanılacak mı True False ya da liste kullanılacak olan metadf columnlarının True ise tüm available olanlar False ise hiçbiri Liste ise kullanılacak aug içindeki metanın columnnamelerinden olmalı

        self.includeejector = kwargs.get("dataset_includeejector",False)

        self.useonlychannels = kwargs.get("dataset_useonlychannels", None)  # None ise tüm var olanlar augmentationdan gelen ya da
                                                                            # str list kanalların augmentation içinde tutulan isimlerle ör: ["pq.tiff","texture.tiff"]
                                                                            # int list ise de augmentation içinde tutulan kanalların indexleri ör: [0,1] gibi

        self.downsizeratio = kwargs.get("dataset_downsizeratio",2 if conf.istest else 1) # 3 ise mesela 1/3'ü olacak height ve width verilmeden önce modele

        self.usesubset = kwargs.get("dataset_usesubset",None) # şayet augid'nin içinde bir subset kullanılacaksa preparedsubsets içinden bir subsetid int olarak verilmeli kullanılmayacak tüm data kullanılacaksa None ya da False

        self.trainpercent = kwargs.get("dataset_trainpercent", 0.5 if conf.istest else 0.8)
        self.validationpercent= kwargs.get("dataset_validationpercent", 0.5)
        # if train and validation percent is 0.5 then train validation and test is 0.5, 0.25, 0.25 if validation percent is 0 no validation use
        self.usestricttestset = kwargs.get("dataset_usestricttestset", None if conf.istest else (f"../dataset_offline/preparedsubsets/{self.usesubset}/test.pkl"
                                                                                                 if self.usesubset  else
                                                                                                 #"../dataset_offline/prepared/stricttestset_from1000.txt"
                                                                                                 None
                                                                                                 )) # True ise testsetindeki caseidleri içeren file'ın yolunu ver ya da False "../dataset_offline/prepared/stricttestset_from1000.txt"
        self.usestrictvalset = kwargs.get("dataset_usestrictvalset", None if conf.istest else (f"../dataset_offline/preparedsubsets/{self.usesubset}/val.pkl"
                                                                                                 if self.usesubset  else
                                                                                                 #"../dataset_offline/prepared/strictvalset_from1000.txt"
                                                                                                 None
                                                                                                 )) # True ise testsetindeki caseidleri içeren file'ın yolunu ver ya da False "../dataset_offline/prepared/stricttestset_from1000.txt"
        self.batch =  kwargs.get("dataset_batch", 3 if conf.istest else 16) # trainon daki her bir tipin batch i bu ona göre!!

        # augmentation 3 yap dedmim mesela preprocesste 4 tane var her bir görselden
        # ben 2 yaparsam bu numofimforsinglecase parametresini _0 ve _1 kullanılacak
        # yani orjinal ve 1 augmente edilmiş, None verirsen olan tüm hepsini kullanır
        # orjinal kullanılmıyorsa trainde yani _0 olanlar sadece test validationdaysa şayet _1 seçilir sadece trainde 2 yazarsan buna dikkat!!
        self.numofimforsinglecase = kwargs.get("dataset_numofimforsinglecase", None) #None or int

        self.usemining = kwargs.get("dataset_usemining", ("semihard",2) if conf.istest else ("semihard",16)) #2 #true ise batchsize kadarına bakar False ya da None ise yapmaz mining random tamamen int ise de batchsize'ın verdiğin int katı kadar görselin arasından bulur en zorluları
        #hard ya da semihard olabilir ya da None olabilir None ise random pick negatiflerden

        self.independentvars = vars(self).copy()


    def createdependents(self,conf):

        if self.downsizeratio is None: self.downsizeratio =1

        if self.onlineaugmenter :
            self.holdallimgsinmemory = False
            if conf.basedonaugmentation != self.onlineaugmenter.augid:
                warnings.warn(f"Online augmenter is in use and augmenter id is not matching with the basedonaugmentation id.\n "
                              f"Augmenter id is taken bassis.\n"
                              f"conf.basedonaugmentation={conf.basedonaugmentation} and conf.dataset.onlineaugmenter.augid={conf.onlineaugmenter.augid}\n"
                              f"conf.basedonaugmentation has changed to {conf.onlineaugmenter.augid}")
                conf.basedonaugmentation= conf.onlineaugmenter.augid
                conf.augmentationbaseconfig = SimpleNamespace(**loadobj(f'../dataset_offline/prepared/{self.basedonaugmentation}/config.dict'))

        #if self.usestricttestset: self.stricttestset = pd.Series(open(self.usestricttestset, 'r', encoding='utf-8').read().splitlines()).sort_values()

        if self.usestricttestset is None and self.usestrictvalset is not None: sys.exit("strict test set kullanmamışsın ama strict val set kullanmışsın. strict test belirlemeden strict val belirleyemezsin. ya vali de serbest bırak ya da testi de strictle")
        if self.usestricttestset is not None:  self.validationpercent = -1
        if self.usestrictvalset is not None : self.trainpercent = -1


        preparedpath = conf.augmentationbaseconfig.preparedpath
        self.metadf = preparedpath / "metadata.pkl"
        self.sistersdf = preparedpath / "sisters.pkl"
        self.sistercouples = preparedpath / "sistercouples.pkl"
        self.imgdf = preparedpath / "auglog.pkl"
        self.inputpath = preparedpath / "inps/"

        self.metaorder = conf.augmentationbaseconfig.normalizerconf["outcolorder"]
        if type(self.withmeta)==list: self.metaorder = [x for x in self.metaorder if x in self.withmeta]

        if (not conf.augmentationbaseconfig.includeejector) and (self.includeejector):
            self.includeejector = False #augmentation görsellerine dahil edilmemiş ejector zaten False olmak zorunda
            warnings.warn("Ejector kullanılsın demişsin ama augmentation base ejectoru dahil etmemiş. hazırlanan görsellerde ejector yok. otomatik olarak includeejector False olarak değiştirildi")

        self.inpshape = list(conf.augmentationbaseconfig.inpshape)

        if self.useonlychannels is None: self.useonlychannels = conf.augmentationbaseconfig.inpfiletypes
        elif type(self.useonlychannels[0]) == int: self.useonlychannels = [conf.augmentationbaseconfig.inpfiletypes[i] for i in self.useonlychannels]
        useonlychannelsreordered = []
        self.channelslicestobeused = []
        inpshapechsize = 0
        for idx, (ch,chsize) in enumerate(zip(conf.augmentationbaseconfig.inpfiletypes, conf.augmentationbaseconfig.inpchannelsizes)):
            if ch in self.useonlychannels:
                inpshapechsize+=chsize
                useonlychannelsreordered.append(ch)
                chstrtidx = sum(conf.augmentationbaseconfig.inpchannelsizes[:idx])
                self.channelslicestobeused.append(slice(chstrtidx,chstrtidx+chsize))
        self.useonlychannels = useonlychannelsreordered
        if self.includeejector:
            offset = sum(conf.augmentationbaseconfig.inpchannelsizes)
            channelslicestobeusedforejector = [slice(s.start + offset, s.stop + offset, s.step) for s in self.channelslicestobeused]
            self.channelslicestobeused = self.channelslicestobeused+channelslicestobeusedforejector
            inpshapechsize*=2
        self.channelslicestobeused = mergeslicelist(self.channelslicestobeused)
        self.inpshape[0] = inpshapechsize
        #if (not self.includeejector) and conf.augmentationbaseconfig.includeejector: self.inpshape[0] //= 2

        self.inpshape[1], self.inpshape[2] = self.inpshape[1] // self.downsizeratio, self.inpshape[2] // self.downsizeratio


        self.numofdata = min(100,len(pd.read_pickle(self.sistersdf))) if conf.istest else None  # testte az datayla çalışmak için augmenter'de test şeklinde yapılmışsa sisters.csv satır sayısından çok olmaması lazım bunun
        self.rand = conf.randstate

        if self.numofimforsinglecase is None: self.numofimforsinglecase = conf.augmentationbaseconfig.numofaug + 1
        self.numofiminuseforsinglecase = self.numofimforsinglecase

        self.skiporiginals = False
        if (not self.onlineaugmenter) and conf.augmentationbaseconfig.shift and self.numofimforsinglecase>1:
            warnings.warn("Orjinal görseller merkezde tamamen. Augmentationlarda ise shift var."
                          "Merkez ağırlığını arttırır modelin. _0ların hepsinin shiftsiz, _1, _2 gibi kalanların da shiftli olması \n"
                          "Şayet eğitim olmuyorsa dertlenme\n"
                          "Ama eğitim oluyorsa Eğitim sadece augmentationlar üzerinden eğitim yapılacak, orjinaller kullanılmayacak!"
                          "Yani numofimgforsinglecase değerinin 1 eksiği kadar görselle eğitim yapılacak!")
            self.skiporiginals=True
            self.numofiminuseforsinglecase-=1


class OptimConf(Conf):
    def __init__(self,conf:Config,kwargs):
        self.lr= kwargs.get("optim_lr",0.01 if conf.istest else 0.0001)  #0.0001
        self.independentvars = vars(self).copy()

    def createdependents(self,conf):
        self.type = 'adam'  # todo: no other choice for now not in use isolate optim procedure burayı takmıyor şu an adam seçiyor otomatik


class ModelConf(Conf):
    def __init__(self,conf:Config,kwargs):

        self.outembeddinglen = kwargs.get("model_outembeddinglen", 3 if conf.istest else 128) #128

        self.activation = kwargs.get("model_activation","relu")  # relu or leakyrelu

        # conv configleri
        self.useprestructuredconvmodel = kwargs.get("model_useprestructuredconvmodel", False) #False ya da str "densenet" var sadece şu an

        if self.useprestructuredconvmodel:
            #buraya eklediklerin lagaluga ondan sabit tut bunların mimarisini kendinin oluşturduğu gibi esneklik yok bunlarda parametresiz
            """densenet 4x81x81 input alıyor 256x5x5 output veriyor conv model olarak sadece trainid 19 gibi olunca çalışır yani 8'de bir olmalı görsel mesela"""
            pass
        else:
            self.autochannel =kwargs.get("model_autochannel", False)
            if self.autochannel:
                self.convdepth = kwargs.get("model_convdepth",2 if conf.istest else 5)  # 5 4 in original.  mul*(base^depth) kernels in each node at depth
                self.channelmul = kwargs.get("model_channelmul", 2 if conf.istest else 32)  # mul*(base^depth) kernels in each node at depth 16
                self.channelmulbase = kwargs.get("model_channelbasemul",2)  # 2 in original
            else:
                self.channels = kwargs.get("model_channels", [16,32] if conf.istest else [64,128,256,256] ) #64,128,256,256 bu baz alınır diğer verilenlerin boyu bununla aynı değilse
                # 80x80 civarı ise mesela input görselinin y,x'i [64,128,256,256] kullan
                # 160x160 ise [64,128,256,256,512]
                # 320x320 ise [64,128,256,256,512,512]
                # 640x640 ise [64,128,256,256,512,512,512]

            self.convnorm = kwargs.get("model_convnorm", "batch" )  #"batch" if conf.dataset.batch>16 else "layer" # batch for batchnorm layer for layernorm none for no norm # None ise norm yok "batch" ya da "layer" norm
            self.convdropoutp = kwargs.get("model_dropoutp", [0])  # 0,0.1,0.2,0.3] [0.1, 0.2...] convdepth uzunluğunda olmalı [0, 0.1, 0.2, 0.3]
            self.seblockreduction = kwargs.get("model_seblockreduction", None)  # None ise se block kullanılmıyor

            self.convparams=kwargs.get("model_convparams",{"kernel":3, "stride":1, "padding":1, "dilation":1})
            self.maxpoolparams=kwargs.get("model_maxpoolparams",{"kernel":2 if not conf.istest else 5,
                                                                 "stride":2 if not conf.istest else 5,
                                                                 "padding":0, "dilation":1})
            self.endofconvisadaptivepool = kwargs.get("model_endofconvisadaptivepool", False) #TODO:sonradan eklendi


        #fc configleri
        self.fcnorm = kwargs.get("model_fcnorm", "batch") # "batch" if conf.dataset.batch>16 else "layer" None ise norm yok "batch" ya da "layer" norm
        self.fcdepth = kwargs.get("model_fcdepth",2) #2
        self.fcdropoutp = kwargs.get("model_dropoutp", [0]) # 0.3,0.4,0.5 soncu dropout düşüyor hep

        self.independentvars = vars(self).copy()


    def createdependents(self,conf):

        def listize (x,listlen):
            def toproperlen(y:list):
                if len(y)>listlen: return y[:self.convdepth] #olan kadarını al
                elif len(y)<listlen: return y + [y[-1]] * (listlen - len(y)) #son elemanı tekrarla eşit olana kadar
                else: return y
            if type(x)!=list:return toproperlen([x])
            else: return  toproperlen(x)

        self.rand=conf.randstate
        self.usehalfprecision = conf.dataset.usehalfprecision
        self.inpshape=conf.dataset.inpshape
        self.withmeta = conf.dataset.withmeta

        # CONV PART
        if self.useprestructuredconvmodel:
            # direkt strict olarak modeli oluştur fc'ye geleni yaz gec esneklik flan yok bunlarda yayın için lagaluga yapıyorum
            #fcinplen'leri hesaplamalısın burada ne kullanacaksan
            if self.useprestructuredconvmodel == "densenet": fcinplen = 6400
        else:

            if not self.autochannel: self.convdepth = len(self.channels)

            convdropoutps = listize(self.convdropoutp, self.convdepth)
            seblockreductions = listize(self.seblockreduction,self.convdepth)
            norms=listize(self.convnorm,self.convdepth)
            activations=listize(self.activation,self.convdepth)

            if type(self.convparams)!=list: convparams=  listize(SimpleNamespace(**self.convparams),self.convdepth )
            else: convparams= listize([SimpleNamespace(**x) for x in self.convparams],self.convdepth)

            if type(self.maxpoolparams)!=list: maxpoolparams=  listize(SimpleNamespace(**self.maxpoolparams),self.convdepth)
            else: maxpoolparams= listize([SimpleNamespace(**x) for x in self.maxpoolparams],self.convdepth)

            self.convlayersparams={}
            for x in range(self.convdepth):
                inpshape=self.inpshape if not x else self.convlayersparams[x-1].outshape
                outch = self.channels[x] if not self.autochannel else  self.channelmulbase*(self.channelmul**x)
                convparam=convparams[x]
                maxpoolparam=maxpoolparams[x]
                dropoutp = convdropoutps[x]
                sereduction = seblockreductions[x]
                norm = norms[x]
                activation = activations[x]

                inhw=inpshape[1] if not x else self.convlayersparams[x-1].outshape[1]
                midhw = convdimchange(inhw, convparam.kernel, convparam.stride, convparam.padding,convparam.dilation)  # conv sonrası girdiden
                outhw= pooldimchange(midhw,maxpoolparam.kernel,maxpoolparam.stride,maxpoolparam.padding,maxpoolparam.dilation) #conv ve maxpool sonrası girişten çıkış yani
                midshape = [outch,midhw,midhw]
                outshape=[outch,outhw,outhw]
                self.convlayersparams[x]=SimpleNamespace(**{"inpshape":inpshape,"midshape":midshape,"outshape":outshape,
                                                            "convparam":convparam,"maxpoolparam":maxpoolparam,
                                                            "dropoutp":dropoutp,"sereduction":sereduction,"norm":norm,"activation":activation})

                #del self.channels, self.convdropoutp, self.convnorm, self.autochannel, self.convparams, self.maxpoolparams, self.seblockreduction

            #FC PART
            # fcinplen hesapla
            convoutshape = self.convlayersparams[self.convdepth - 1].outshape
            fcinplen = convoutshape[0] if self.endofconvisadaptivepool else prod(convoutshape)  # adaptive pool channel,y,x alıp channel,1,1 çıkarıyor
            #end


        #FC PART ORTAK OLAN

        #fcinpleni güncelle meta olma durumuna göre
        if self.withmeta:
            if type(self.withmeta) == list:
                self.metalen = len(self.withmeta)
            elif type(self.withmeta) == bool:
                self.metalen = conf.augmentationbaseconfig.metalen
            fcinplen += self.metalen
        # end

        norms = listize(self.fcnorm, self.fcdepth)
        fcdropoutps = listize(self.fcdropoutp, self.fcdepth)
        activations = listize(self.activation, self.fcdepth)

        slope = (self.outembeddinglen - fcinplen) / self.fcdepth

        self.fclayersparams={}
        for idx,x in enumerate(range(self.fcdepth)):
            inplen = fcinplen if not x else int(fcinplen+slope*x)
            outlen = self.outembeddinglen if x == self.fcdepth-1 else int(fcinplen+slope*(x+1))
            dropoutp=fcdropoutps[x]
            norm = norms[x]
            activation=activations[x]
            self.fclayersparams[x] = SimpleNamespace(**{"inplen":inplen,"outlen":outlen,
                                                        "dropoutp":dropoutp if idx!=self.fcdepth-1 else None,
                                                        "norm":norm if idx!=self.fcdepth-1 else None,
                                                        "activation":activation if idx!=self.fcdepth-1 else None})



        #her daim normalize etmem lazım yoksa shrink ediyor dünya ya da arada contrastive sonra triplet yapıcaksın

        # Neden Embedding Uzayı Sürekli "Shrink" Ediyor (Büzüşüyor)?
        # Neden genişlemiyor (expand etmiyor) da içeriye doğru çöküyor?
        # Bunun arkasında 3 temel dinamik vardır:A. Çekim Gücü Sonsuzdur,
        # İtme Gücü İse Sınırlıdır (Gravitational Collapse)Triplet veya Contrastive kayıp fonksiyonlarını bir yay sistemi gibi düşünebilirsin:
        # Pozitifler (Sisters): Aralarındaki mesafe sıfır olana kadar loss üretirler.
        # Yani pozitifleri birbirine doğru çeken kuvvet asla durmaz; mesafeyi sürekli $0$'a doğru sıkıştırır.
        # Negatifler (Others): Birbirini sadece belirlenen margin ($m$) sınırına kadar iter.
        # İki negatifin mesafesi $m$'yi geçtiği anda gradyanları tamamen sıfır ($0$) olur.
        # Sonuç: Negatifler belirli bir güvenli mesafeye ulaştığında modeli itmeyi bırakır,
        # ama pozitifler sürekli birbirini merkeze doğru çekmeye devam eder.
        # Tüm uzay bu asimetri yüzünden bir karadelik gibi kendi içine doğru büzüşür (shrink).

        # Normalizasyon yapmadığında modelin eline şu "hile" (shortcut) fırsatını verirsin:
        # Bir sınıfın diğerinden farkını (morfolojisini, desenini, mikro yapısını) öğrenmek zordur;
        # çünkü bunun için konvolüsyon filtrelerini çok hassas ayarlaması gerekir.
        # Ama bütün ağırlıkları küçülterek vektör boylarını $10.0$'dan $0.1$'e indirmek çok kolaydır.
        # Vektör boyları küçüldüğünde iki nokta arasındaki Öklid mesafesi $d = \Vert{}\mathbf{z}_1 - \mathbf{z}_2\Vert{}$ otomatik olarak küçülür,
        # loss fonksiyonu düşer ve model "Ben öğrendim" der. Oysa aslında desen öğrenmemiş, sadece uzayı orijine doğru çökertmiştir.

        self.useoutlayernormalization = True # if conf.loss.distance == "cosine" else False

        #FC PART BİTTİ




