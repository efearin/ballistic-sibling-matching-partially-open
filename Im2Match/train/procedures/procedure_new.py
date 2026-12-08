#import matplotlib as mpl
#mpl.use('WebAgg') #for truba use "WebAgg" #TODO: Truba kullanıyorsan bunu aç!

from __future__ import annotations

import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
import os
import shutil
from itertools import product
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score, pairwise_distances
import time

from ..loss import Loss
from ..dataset_new import gettraintestiters
from ..folder import Folder, deletefolder
from ..log import Log
from ..utils.saveobj import saveobj,loadobj
from ..utils.namespacestr import getnamespacestr
from ..models.Model import Model
from ..config import Config
from ..utils.slack import send
from ..utils.gpuusage import gpuusages


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from types import SimpleNamespace


def gettrainmetrics(d:dict, model:torch.nn.DataParallel|Model,lossfunc:Loss): #TODO: loss içindeki distanceyi de kullanabilirsin direkt
    prev_mode = model.training
    model.eval()
    modeldevice = next(model.parameters()).device

    numofpiece = 1 #tek parça tüm df'yi geçirmeye çalış olmuyorsa parça sayısını arttır geçene kadar hepsi
    success = False
    while not success:
        try:
            anchorembed,posembed,negembed=[],[],[]
            for x in range(numofpiece):
                d_={k:v[x*v.shape[0]//numofpiece: (x+1)*v.shape[0]//numofpiece if x!=numofpiece-1 else v.shape[0]] if v is not None else None for k,v in d.items()}
                with torch.no_grad():
                    anchorembed.append(model(d_["anchorim"].to(modeldevice, non_blocking=True),None if d_["anchormeta"] is None else d_["anchormeta"].to(modeldevice, non_blocking=True)).to("cpu"))
                    posembed.append(model(d_["posim"].to(modeldevice, non_blocking=True), None if d_["posmeta"] is None else d_["posmeta"].to(modeldevice, non_blocking=True)).to("cpu"))
                    negembed.append(model(d_["negim"].to(modeldevice, non_blocking=True),None if d_["negmeta"] is None else d_["negmeta"].to(modeldevice, non_blocking=True)).to("cpu"))
            success = True
        except:
            numofpiece += 1

    anchorembed, posembed, negembed = torch.cat(anchorembed, dim=0), torch.cat(posembed, dim=0), torch.cat(negembed,dim=0)

    if prev_mode: model.train()

    return gettrainmetricsfromembeddings(anchorembed, posembed, negembed,lossfunc)

def gettrainmetricsfromembeddings(anchorembed, posembed, negembed,lossfunc:Loss): #TODO: loss içindeki distanceyi de kullanabilirsin direkt


    with torch.no_grad():
        posdists, negdists = lossfunc.getpairdistance(anchorembed, posembed, negembed)

        posdists, negdists = posdists.detach().to("cpu").numpy(),negdists.detach().to("cpu").numpy()

    posneggap = negdists - posdists
    posneggapmean,posneggapvar = posneggap.mean(),posneggap.var()

    posmean, posvar = posdists.mean(), posdists.var()
    negmean, negvar = negdists.mean(), negdists.var()

    numdisthold, nummargindisthold =sum(posdists < negdists), sum( (posdists + lossfunc.conf.margin) < negdists)

    #print(f"\t\tlosstype: {lossfunc.conf.losstype} margin: {lossfunc.conf.margin}\n\t\tpositive distances mean: {posdists.mean()}, var: {posdists.var()}\n\t\tnegative distances mean: {negdists.mean()}, var: {negdists.var()}")

    return {"train_posmean":posmean,"train_posvar":posvar,
            "train_negmean":negmean,"train_negvar":negvar,
            "train_numdisthold":numdisthold,"train_nummargindisthold":nummargindisthold,
            "train_posneggapmean":posneggapmean,"train_posneggapvar":posneggapvar}

def getvaltestmetrics(sisters:pd.DataFrame,model:torch.nn.DataParallel|Model,lossfunc:Loss):

    #embeddingleri çıkar
    prev_mode = model.training
    model.eval()
    modeldevice = next(model.parameters()).device

    numofpiece = 2 #tek parça tüm df'yi geçirmeye çalış olmuyorsa parça sayısını arttır geçene kadar hepsi
    success = False
    while not success:
        try:
            sistersembeddings=[]
            for x in range(numofpiece):
                sisters_=sisters[x*len(sisters)//numofpiece:(x+1)*len(sisters)//numofpiece if x!=numofpiece-1 else len(sisters)]
                with torch.no_grad():
                    sistersembeddings.append(sisters_.map(lambda x: model(*[y.to(modeldevice, non_blocking=True) for y in x]).to("cpu").squeeze() if isinstance(x, list)  else np.nan))
            success = True
        except:
            numofpiece += 1
    sistersembeddings=pd.concat(sistersembeddings, ignore_index=True)
    #end

    #modeli eski haline çevir
    if prev_mode: model.train()
    #end

    #Aşağıda çoklu sınıf şeklinde her satırdakiler başka bir sınıf şeklinde yani bir anda tüm metrikler toplanıyor
    # 1. DataFrame'i stack ederek uzun formata dönüştür
    stacked = sistersembeddings.stack().reset_index(level=1, drop=True)

    #Boş olmayanları al ve embedding ile etiketleri çıkar
    all_embeddings = stacked.dropna().tolist()  # Boş olmayan embeddingler
    all_labels = stacked.dropna().index.tolist()  # Satır indeksleri etiket olarak

    # Numpy array'e dönüştür
    X = np.array(all_embeddings)  # Embeddingler
    y = np.array(all_labels)  # Etiketler

    # Silüet skoru hesaplama
    silhouette = silhouette_score(X, y,metric="euclidean" if lossfunc.conf.distance=="l2" else "cosine")

    #birbirine en yakın olan iki clusterın arasındaki mesafe ile clusterlar arasındaki ortalama mesafeyi hesapla
    unique_labels = np.unique(y)
    #İki cluster arasındaki minimum mesafeyi hesapla iki sınıfın birbirine en yakın iki elemanı arasındaki fark olarak
    min_intercluster_distance = np.inf
    # Sınıflar arası ortalama mesafe
    mean_intercluster_distances = []
    var_intercluster_distances = []
    #sınıf içindeki ikili mesafelerin ortalaması ve var'ı
    mean_intracluster_distances = []
    var_intracluster_distances = []

    for i in unique_labels:
        for j in unique_labels:
            if i != j:
                # i sınıfı ile j sınıfı arasındaki mesafeler
                cluster_i = X[y == i]
                cluster_j = X[y == j]

                pairwisedist = pairwise_distances(cluster_i, cluster_j,metric="euclidean" if lossfunc.conf.distance=="l2" else "cosine")

                #en yakın iki cluster arasındaki mesafe
                dist=pairwisedist.min()
                min_intercluster_distance = min(min_intercluster_distance, dist)

                #clusterlar arası ortalama mesafe
                mean_intercluster_distances.append(pairwisedist.mean())
                var_intercluster_distances.append(pairwisedist.var())

            else:
                cluster_i = X[y == i]
                pairwisedist = pairwise_distances(cluster_i, cluster_i,metric="euclidean" if lossfunc.conf.distance=="l2" else "cosine")
                mean_intracluster_distances.append(pairwisedist.mean())
                var_intracluster_distances.append(pairwisedist.var())

    return {"silhouette":silhouette,
            "closestother":min_intercluster_distance, #iki faklı classtan alınan ikilinin en yakın olanının mesafesi
            "sistersmean":sum(mean_intracluster_distances)/len(mean_intracluster_distances), "sistersvar":sum(var_intracluster_distances)/len(var_intracluster_distances),  # sisterların ikili ikili birbirine mesafesinin ortalaması var variencesi
            "intermean":sum(mean_intercluster_distances)/len(mean_intercluster_distances), "intervar":sum(var_intercluster_distances)/len(var_intercluster_distances)
            }

def getlogcols(folder):
    logcols = (["epoch","losstype","margin"]+
               [x[0]+"_"+x[1] for x in product(["train"],[  "loss","numdisthold","nummargindisthold",
                                                            "posneggapmean","posneggapvar",
                                                            "posmean","negmean","posvar","negvar"])]+
               [x[0] + "_" + x[1] for x in product(["test","val"], ["silhouette", #çok sınıflı silüet skoru her bir sınıf farklı sisterlardan oluşuyor genelde 2li ama 4lü olan sisterlar da var #TODO: silüeti oluşturan metrikler de ayrı ayrı incelenebilir cluster meanlerinin mesafesi birbirine olan gibi
                                                                    "closestother", #iki farklı sınıfa ait ikililerden en yakın olanın uzaklığı birbirine
                                                                    "sistersmean","sistersvar", #sisterların ikili ikili birbirine mesafesinin ortalaması var variencesi
                                                                    "intermean","intervar" #sınıflar arası mesafenin mean ve var'ı ikili ikili şekilde yine bir sister bir dışarıdan şeklinde
                                                                    ])]
               )

    #colmn açıklamalarını output et
    with open(folder.result  + 'readme.txt', 'w') as f:
        f.write("numdisthold: num of positive distance < negative distance\n"
                "nummargindisthold: num of positive distance + margin < negative distance\n"
                "posmean: anchor positive distance'lerin mean'i şeklinde. Diğerleri de benzer şekilde\n"
                "posneggapmean: her bir anchor positive negative üçlüsünde anchor positive distance (posdist) ile anchor negative distance (negdist) arasındaki farkların (negative-positive şeklinde eksi çıkmasın genelde değerler diye) ortalaması\n"
                "numdisthold,nummargindisthold,posneggapmean,posneggapvar,posmean,negmean,posvar,negvar: bunlar train içinden toplanıyor sadece her satırdaki train'den sadece yani.\n"
                "Train gerçekleşmeden önce her batch'te hesaplanıyor sonra train gerçekleşiyor.\n"
                "Her batch'ten toplanan tüm değerlerin sonra ortalaması alınıyor her epoch bittiğinde ve ilgili satıra yazılıyor.\n"
                "Num of ile başlayanlar batch size içindeki ortalama 16 ise batch size ortalama 16 içinden şeklinde oluyor.\n"
                "Yani batch size arttıkça bu değerler artabilir. Farklı batchsizeları kıyaslamak için batchsize ile normalize et.\n"
                "\n"
                "silüet skoru: -1 1 arasında 1 en iy ayrım 0 karmaşa demek -1 ters ayrım\n"
                "closest other: farklı iki sisterdan olacak şekilde tüm mermilerden seçilen iki merminin birbirine en yakın olanının uzaklığı\n"
                "sistermean: inclass distance mean bu intermean de diğer sisterlarla olan uzaklığın ortalaması şeklinde")
    return logcols

def main(conf):
    send("Procedure preperation has started")

    send(gpuusages())#başta bir gpu bilgisini alalım available ne kadar var kaç tane bağlı

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if conf is None: conf = Config(istest=1)
    if conf.deleteexistingoutfolder: deletefolder(conf.folder.root + str(conf.folder.trainid) + '/')

    cont = True if os.path.exists(conf.folder.root+str(conf.folder.trainid)) else False

    #TODO: cont=1 ise problem var zıplama yapıyor loss'lar devam ederken optimizer sorunu gibi duruyo her epoch'ta kaydetmese de modeli ve kalanları düzgün yüklüyor mu kontrol et

    folder = Folder(conf.folder)
    logcols = getlogcols(folder)
    model = Model(conf.model)
    lossfunc = Loss(conf.loss)
    train, val, test = gettraintestiters(conf.dataset)

    remaininggradaccupiece=len(train)%conf.gradaccumulation #trian'de sonda kaç parça kalıyor accumulationda
    remaininggradaccustrtidx=len(train)-remaininggradaccupiece

    if cont:

        oldconf = Config(**loadobj(folder.runroot+"conf.conf"))
        if conf!=oldconf:
            send("!!! config missmatch - already exists one in use not the given")
            conf = oldconf

        log = Log(loadfrom=folder.result + "results.csv")

        model.load_state_dict(loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".mdl"))
        # TODO: currentprimary-1 olmayabilir şayet her 1 epochta output etmiyorsan dikkat bilinen bir olay ama yazmıcam geçirmek için bişi

        optim =loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".opt")

        bestmodeldict = loadobj(folder.model + "bestmodeldict.mdl")
        bestsilhouette=log.df["val_silhouette"].max() # max 1 olabilir silüet

    else:

        conf.save(folder.runroot + 'conf.conf')
        with open(folder.runroot + 'conf.txt', 'w') as f:
            f.write(getnamespacestr(conf))

        log = Log(cols=logcols)
        optim = torch.optim.Adam(model.parameters(), lr=conf.optim.lr)

        bestmodeldict = None
        bestsilhouette = -1 # silüet minimum -1 olabilir

        # veriler için kullanılan normalizer'ı kopyala sonrasında augmentation kaybolsa da erişebilir olsun
        shutil.copy(conf.augmentationbaseconfig.preparedpath + "metadatanormalizer.dict",folder.data + "metadatanormalizer.dict")
        shutil.copy(conf.augmentationbaseconfig.preparedpath + "metadatanormalizer.txt",folder.data + "metadatanormalizer.txt")
        shutil.copy(conf.augmentationbaseconfig.preparedpath + "config.dict",f"{folder.baseconfs}augmentation-config.dict")
        shutil.copy(conf.augmentationbaseconfig.preparedpath + "config.txt",f"{folder.baseconfs}augmentation-config.txt")
        if conf.dataset.usesubset:
            shutil.copy(f"../dataset_offline/preparedsubsets/{conf.dataset.usesubset}/config.dict",f"{folder.baseconfs}subset-config.dict")
            shutil.copy(f"../dataset_offline/preparedsubsets/{conf.dataset.usesubset}/config.txt",f"{folder.baseconfs}subset-config.txt")


        #save all datasets
        train.save(folder.data + 'train')
        val.save(folder.data + "val")
        test.save(folder.data + 'test')

    model.to(device, non_blocking=True) #bu eskiden alt satırın altındaydı yanlıştı
    model= torch.nn.DataParallel(model)


    if conf.dataset.usemining:
        train.createmodelreferenceformining(model,lossfunc)
        val.createmodelreferenceformining(model, lossfunc)
        test.createmodelreferenceformining(model, lossfunc)

    send("Procedure preperation ended, train has started")

    firstepoch = len(log)
    for epoch in range(firstepoch,conf.allaugcombinationsincludedepoch):


        #loss tipleri arasında transition varsa optimizer'ı sıfırla
        if conf.lossregime[epoch-1] != conf.lossregime[epoch]:
            optim.zero_grad(set_to_none=True)  # Gradients sıfırlanır
            optim.state.clear()  # Optimizer state sıfırlanır
        #end

        lossfunc.update(conf.lossregime[epoch], conf.marginregime[epoch])

        log.add(losstype=lossfunc.conf.losstype, margin=lossfunc.conf.margin)

        trainlogstats={x:[] for x in log.df.columns if ( (x not in ['epoch',"margin","losstype"]) and (x.startswith("train")) ) } #epoch sonunda average edilerek log dosyasına bir satır olarak girilecek istatistikleri tutar

        model.train()

        for index, d in enumerate(train):


            #[x.to(device) for x in d.values() if x is not None ]
            d = {k: (v if v is None else v.to(device, non_blocking=True)) for k, v in d.items()}

            #bu alttakini kullanıyorken modelden sonrasında gettrainmetricsfromembeddings kullanarak statları toplamaya başladık
            #[trainlogstats[k].append(v) for k, v in gettrainmetrics(d, model, lossfunc).items()]

            anchorembedding = model(d["anchorim"], d["anchormeta"])
            posembedding = model(d["posim"], d["posmeta"])
            negembedding = model(d["negim"], d["negmeta"])

            [trainlogstats[k].append(v) for k, v in gettrainmetricsfromembeddings(anchorembedding,posembedding,negembedding, lossfunc).items()]

            loss = lossfunc(anchorembedding,posembedding,negembedding)
            lossdiv = remaininggradaccupiece if index>=remaininggradaccustrtidx else conf.gradaccumulation
            loss = loss / lossdiv
            loss.backward()

            if (index + 1) % conf.gradaccumulation == 0 or (index + 1) == len(train):
                optim.step()
                optim.zero_grad()

            trainlogstats["train_loss"].append(loss.detach().cpu().item() * lossdiv)

        trainlogstats={x: (sum(y) / len(y) if len(y) > 0 else 0) for x, y in trainlogstats.items()}
        log.add(**trainlogstats)

        if epoch==firstepoch or epoch == firstepoch+1 :send(gpuusages())

        model.eval()
        with torch.no_grad():

            log.add({"val_"+key:val for key,val in getvaltestmetrics(val.getsistersdfasmodelinput(),model,lossfunc).items()})

            log.add({"test_"+key:val for key,val in getvaltestmetrics(test.getsistersdfasmodelinput(), model, lossfunc).items()})


        log.nextprimary()

        ##sadece takip etmek için aşağıdakiler o yüzden tmp adında adı değiştirip olması gerekenin yerine yazma cont yapazsın sonra model kaydedilmiyor keza
        log.save(folder.result + 'results_tmp.csv' )
        #end

        if bestsilhouette < log.getcurrent("val_silhouette"):
            bestmodeldict = deepcopy(model.module.state_dict())
            bestsilhouette=log.getcurrent("val_silhouette")


        #output results in each and every 5 epochs and at last
        if not epoch%conf.allaugcombinationsincludedoutputeachandeveryepoch or epoch == conf.allaugcombinationsincludedepoch-1:
            saveobj(model.module.state_dict(), folder.model+"epoch-"+str(epoch)+".mdl")
            saveobj(optim,folder.model + "epoch-"+ str(log.currentprimary - 1) + ".opt")
            log.save(folder.result + 'results.csv' )
            saveobj(bestmodeldict, folder.model+'bestmodeldict.mdl')
            #del bestmodeldict

        send("epoch: "+str(epoch)+" done")