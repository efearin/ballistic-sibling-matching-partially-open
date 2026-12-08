from __future__ import annotations
import torch
import numpy as np
import matplotlib.pyplot as plt
#import matplotlib as mpl
#mpl.use('WebAgg') #for truba use "WebAgg" #TODO: Truba kullanıyorsan bunu aç!
from copy import deepcopy
import os
import shutil
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import subprocess
from itertools import product
import netifaces


from Im2Match.train.loss import Loss
from Im2Match.train.folder import Folder,deletefolder
from Im2Match.train.log import Log
from Im2Match.train.utils.saveobj import saveobj,loadobj
from Im2Match.train.utils.namespacestr import getnamespacestr
from Im2Match.train.utils.slack import send
from Im2Match.train.utils.gpuusage import gpuusages
from typing import TYPE_CHECKING
from Im2Match.train.config import Config
from Im2Match.train.utils.slack import send
from Im2Match.train.procedures.procedure_new import gettrainmetrics,getvaltestmetrics,getlogcols

from ..dataset import gettraintestitersdistributed
from ..models.Model import ModelDistributed
from Im2Match_distributed.distributedconfig import DistributedConfig

if TYPE_CHECKING:
    from types import SimpleNamespace



def setup():

    torch.distributed.init_process_group(backend="nccl")

    # torch.distributed.init_process_group(backend="nccl", #"nccl" gloo
    #                                      init_method="tcp://"+os.environ["MASTER_ADDR"]+":"+os.environ["MASTER_PORT"],
    #                                      rank=int(os.environ["RANK"]),
    #                                      world_size=int(os.environ["WORLD_SIZE"]) ) #torch.distributed.init_process_group(backend="nccl",rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]))
    
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0"))) # şunu da kullanabilirsin torch.cuda.set_device(DDP.get_rank()) int(os.getenv("LOCAL_RANK", "0")) int(os.environ["LOCAL_RANK"])

def cleanup():
    torch.distributed.destroy_process_group()

def avgacrossranks(inpdict:dict):
    """
    trainlogstats: {'trainloss': 0.45, 'accuracy': 0.82, ...} gibi float değerlerden oluşan bir dict
    """
    world_size = dist.get_world_size()
    for key, val in inpdict.items():
        # Her metrik için scalar'ı tensor'e çevir
        tensor_val = torch.tensor(val, dtype=torch.float32, device='cuda')
        # Tüm rank'lerde topla
        dist.all_reduce(tensor_val, op=dist.ReduceOp.SUM)
        # Ortalamayı bul
        tensor_val = tensor_val / world_size
        # Dict'i güncelle
        inpdict[key] = tensor_val.item()

    return inpdict

class NodeLogger:
    def __init__(self,isactive:bool =True,loggroups: str | [str] ="all"):
        """
        Args:
            isactive: True ise log tutuyor False ise tutmuyor
            loggroups: "all" ya da list of str ["procedure","stat","df","grad"]
        """
        self.text = ""
        self.isactive = isactive
        self.loggroups = loggroups
    def __call__(self, newtxt,loggroup=None):
        if self.isactive:
            if (loggroup is None and self.loggroups=="all") or (loggroup in self.loggroups):
                self.text += newtxt + "\n"
                self.save()
    def save(self):
        with open(f"NodeLogger.txt", 'w') as f:
            f.write(self.text)

def main(distributedconf,conf=None):


    nodelogger = NodeLogger(isactive=True if conf.istest else False,loggroups=["procedure"])
    nodelogger(f"node ip: {netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']}","procedure")

    nodelogger("ncll setup started","procedure")
    setup()
    nodelogger("ncll setup successful","procedure")

    worldsize = torch.distributed.get_world_size()
    globalrank = int(os.environ["RANK"])
    localrank=int(os.getenv("LOCAL_RANK", "0")) #labda zaten 1 gpu var her makinada local rank hep 0 olacak yani. şu da kullanılabilir torch.nn.parallel.DistributedDataParallel.get_rank()
    nodelogger(f"worldsize: {worldsize}, node global rank: {globalrank}, local rank: {localrank}","procedure")

    #torch.autograd.set_detect_anomaly(True) # batchnorm sıkıntısı oluyor bazen onu takip etmek için bunu aç
    if conf is None: conf = Config(istest=1)
    conf.gradaccumulation=1 # gradaccumulation is not allowed in distributed!!

    distributedobjects = [None,None]
    if globalrank==0:

        # aşağıdakine gerek yok distributed yapılan aug sonrası unify ediyoruz artık tüm veriyi
        # # distributed olarak yapıldıysa augmentation ve distributed conflar aynı değilse çık direkt hata verip
        # if DistributedConfig(None,None,f"../dataset_offline/prepared/{conf.basedonaugmentation}/config_distributed.conf") != distributedconf:
        #     errtxt = "!!! distributedconfig missmatch - already exists one in use not the given"
        #     print(errtxt)
        #     nodelogger(errtxt)
        #     exit()

        if conf.deleteexistingoutfolder: deletefolder(conf.folder.root + str(conf.folder.trainid) + '/')
        cont = True if os.path.exists(conf.folder.root+str(conf.folder.trainid)) else False #TODO:cont not in use in distributed train

        #TODO: cont=1 ise problem var zıplama yapıyor loss'lar devam ederken optimizer sorunu gibi duruyo her epoch'ta kaydetmese de modeli ve kalanları düzgün yüklüyor mu kontrol et
        #TODO: cont ise config'in çoğu yeri aynı olmak zorunda onu kontrol eden bir kod iyi olabilir epoch farklı olabilir mesela
        # ama diğerleri aynı olmalı model flan özellikle yoksa bozulur ya da randseed mesela yoksa farklı train test datadan devam eder!

        folder = Folder(conf.folder)

        distributedconf.save(folder.runroot + "distributedconfig.conf")
        with open(folder.runroot  + "/distributedconfig.txt", 'w') as f:
            f.write(str(distributedconf.__dict__))
        logcols = getlogcols(folder)

        distributedobjects = [cont,logcols]

    # tüm makinalara bunları dağıt şimdi
    dist.broadcast_object_list(distributedobjects, src=0)
    cont,logcols = distributedobjects


    lossfunc = Loss(conf.loss)

    model = ModelDistributed(conf.model,lossfunc)
    #convert_sync_batchnorm öncesinde bu optimizer'ı oluştur yoksa batchnormlar sync olmuyor önemli
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model) #batchnormlar sync olmalı tüm gpu'larda
    model.cuda()
    model = DDP(model,device_ids=[localrank], broadcast_buffers=True) # output_device=local_rank
    #TODO: şu an batchnormlar düzgün çalışıyor ama loss hesabını bir nn.Module içinde yapmak gerekiyor o yüzden model wrapper'ımız var
    #broadcast_buffers=False bunu yaparsan batchnormlar sync olmaz her makina kendisine göre batchnorm yapıyor ama wrapper'sız çalıştırabilirsin
    # true yaparsan batchnormlar düzgün çalışır ama wrapper model lazım olur şu anki gibi. wrapper kullanmadan true yaparsan da backward hatası alırsın
    #şu thdreade bak https://github.com/pytorch/pytorch/issues/66504

    train, val, test = gettraintestitersdistributed(conf.dataset,globalrank,worldsize,nodelogger=nodelogger)

    remaininggradaccupiece=len(train.dataset)%conf.gradaccumulation #trian'de sonda kaç parça kalıyor accumulationda
    remaininggradaccustrtidx=len(train.dataset)-remaininggradaccupiece

    if cont:

        loadedobjects=[None,None,None] #ana makinadan yüklenip diğer makinalara dağıtılacak olan objeler liste olarak tutulacak

        # rank 0'da sadece dosyalar orada yükle
        if globalrank==0: #sadece global rank makina 0'da dosyalar var
            oldconf = Config(**loadobj(folder.runroot + "conf.conf"))
            if conf != oldconf:
                send("!!! config missmatch - already exists one in use not the given")
                conf = oldconf

            log = Log(loadfrom=folder.result + "results.csv")

            model.module.model.load_state_dict(loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".mdl"))
            # TODO: currentprimary-1 olmayabilir şayet her 1 epochta output etmiyorsan dikkat bilinen bir olay ama yazmıcam geçirmek için bişi

            optim = loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".opt")

            bestmodeldict = loadobj(folder.model + "bestmodeldict.mdl")
            bestsilhouette = log.df["val_silhouette"].max()  # max 1 olabilir silüet

            loadedobjects=[conf,log,optim]
        #end

        # tüm makinalara bunları dağıt şimdi
        dist.broadcast_object_list(loadedobjects, src=0)
        conf,log,optim=loadedobjects

        for param in model.module.model.parameters(): #modeli diğer makinalara geçir
            dist.broadcast(param.data, src=0)
        #end

    else:
        if globalrank == 0: #sadece ana makinada kaydet
            conf.save(folder.runroot + 'conf.conf')
            with open(folder.runroot + 'conf.txt', 'w') as f:
                f.write(getnamespacestr(conf))

            # veriler için kullanılan normalizer'ı kopyala sonrasında augmentation kaybolsa da erişebilir olsun
            shutil.copy(conf.augmentationbaseconfig.preparedpath + "metadatanormalizer.dict",folder.data + "metadatanormalizer.dict")
            shutil.copy(conf.augmentationbaseconfig.preparedpath + "metadatanormalizer.txt",folder.data + "metadatanormalizer.txt")
            shutil.copy(conf.augmentationbaseconfig.preparedpath + "config.dict",f"{folder.baseconfs}augmentation-config.dict")
            shutil.copy(conf.augmentationbaseconfig.preparedpath + "config.txt",f"{folder.baseconfs}augmentation-config.txt")

            # save all datasets
            train.dataset.save(folder.data + 'train')
            val.dataset.save(folder.data + "val")
            test.dataset.save(folder.data + 'test')

            bestmodeldict = None
            bestsilhouette = -1  # silüet minimum -1 olabilir

        log = Log(cols=logcols)
        optim = torch.optim.Adam(model.parameters(), lr=conf.optim.lr)

    dist.barrier()  # bu gerekli olamayabilir

    if conf.dataset.usemining:
        train.dataset.createmodelreferenceformining(model.module.model,lossfunc)
        val.dataset.createmodelreferenceformining(model.module.model, lossfunc)
        test.dataset.createmodelreferenceformining(model.module.model, lossfunc)

    nodelogger(f"train len: {len(train)}","df")
    nodelogger(f"train numofbatches: {len(train.dataset)}","df")
    nodelogger(f"train numofsisters: {train.dataset.dflen}","df")

    nodelogger(f"train starting","procedure")
    for epoch in range(len(log),conf.allaugcombinationsincludedepoch):

        nodelogger(f"epoch: {epoch}")

        #loss tipleri arasında transition varsa optimizer'ı sıfırla
        if conf.lossregime[epoch-1] != conf.lossregime[epoch]:
            optim.zero_grad(set_to_none=True)  # Gradients sıfırlanır
            optim.state.clear()  # Optimizer state sıfırlanır
        #end

        lossfunc.update(conf.lossregime[epoch], conf.marginregime[epoch])

        log.add(losstype=lossfunc.conf.losstype, margin=lossfunc.conf.margin)

        trainlogstats={x:[] for x in log.df.columns if ( (x not in ['epoch',"margin","losstype"]) and (x.startswith("train")) ) } #epoch sonunda average edilerek log dosyasına bir satır olarak girilecek istatistikleri tutar

        model.train()

        nodelogger("\ttrain")

        for index, d in enumerate(iter(train)):

            nodelogger(f"\t\tbatch index: {index}","df")
            nodelogger(f"\t\tbatchsizes "
                       f"{len(d["anchorim"])} "
                       f"{len(d["anchormeta"]) if conf.dataset.withmeta else None} "
                       f"{len(d["posim"])} "
                       f"{len(d["posmeta"]) if conf.dataset.withmeta else None} "
                       f"{len(d["negim"])} {len(d["negmeta"]) if conf.dataset.withmeta else None}","df")
            nodelogger(f"\t\tanchorim initial vals: {d["anchorim"].flatten()[:3]}","df")

            #[x.cuda() for x in d.values() if x is not None ]
            d = {k:(v if v is None else v.cuda()) for k, v in d.items()}

            [trainlogstats[k].append(v) for k, v in gettrainmetrics(d, model.module.model, lossfunc).items()]

            loss = model(d)
            lossdiv = remaininggradaccupiece if index>=remaininggradaccustrtidx else conf.gradaccumulation
            loss = loss / lossdiv
            loss.backward()

            nodelogger(f"\t\tfirst n grads after backward: {next((p.grad.view(-1)[:5] for group in optim.param_groups for p in group['params'] if p.grad is not None),None)}","grad")
            nodelogger(f"\t\tfirst n weights after backward: {next(model.module.model.parameters()).flatten()[:3]}","grad")

            if (index + 1) % conf.gradaccumulation == 0 or (index + 1) == len(train):
                optim.step()
                optim.zero_grad()

            trainlogstats["train_loss"].append(loss.detach().cpu().item() * lossdiv)

        trainlogstats={x: (sum(y) / len(y) if len(y) > 0 else 0) for x, y in trainlogstats.items()}
        nodelogger(f"\ttrainlogstats before dist: {trainlogstats}","stat")
        trainlogstats = avgacrossranks(trainlogstats)
        nodelogger(f"\ttrainlogstats after dist: {trainlogstats}","stat")
        log.add(**trainlogstats)

        if epoch==1:send(gpuusages())

        dist.barrier()

        model.eval()
        if globalrank==0:
            with torch.no_grad():
                nodelogger("\tvalidation","procedure")
                vallogstats ={"val_"+key:val for key,val in getvaltestmetrics(val.dataset.getsistersdfasmodelinput(),model.module.model,lossfunc).items()}
                nodelogger(f"\tvallogstats after dist: {vallogstats}","stat")
                log.add(vallogstats)

                nodelogger("\ttest","procedure")
                testlogstats = {"test_"+key:val for key,val in getvaltestmetrics(test.dataset.getsistersdfasmodelinput(), model.module.model, lossfunc).items()}
                nodelogger(f"\ttestlogstats after dist: {testlogstats}","stat")
                log.add(testlogstats)

        log.nextprimary()
        dist.barrier()

        if globalrank==0: # save sadece global 0'da olacak
            ##sadece takip etmek için aşağıdakiler o yüzden tmp adında adı değiştirip olması gerekenin yerine yazma cont yapazsın sonra model kaydedilmiyor keza
            log.save(folder.result + 'results_tmp.csv' )
            nodelogger("results saved","procedure")
            #end

            if bestsilhouette < log.getcurrent("val_silhouette"):
                bestmodeldict = deepcopy(model.module.model.state_dict())
                bestsilhouette=log.getcurrent("val_silhouette")
                nodelogger("best model updated","procedure")

            #output results in each and every 5 epochs and at last
            if not epoch%conf.allaugcombinationsincludedoutputeachandeveryepoch or epoch == conf.allaugcombinationsincludedepoch-1:
                saveobj(model.module.model.state_dict(), folder.model+"epoch-"+str(epoch)+".mdl")
                saveobj(optim,folder.model + "epoch-"+ str(log.currentprimary - 1) + ".opt")
                log.save(folder.result + 'results.csv' )
                saveobj(bestmodeldict, folder.model+'bestmodeldict.mdl')
                nodelogger("checkpoint saved","procedure")

        dist.barrier()

    cleanup()