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
from ..dataset import gettraintestiters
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

_gettrainmetrics_numofpiece =1 #train metrikleri toplarken kaç parçaya bölüyor datayı bölmeden başlat ilk bölmede güncellenerek kullanılacak sonrasında hep
_getvaltestmetrics_numofpiece_val =1 #benzer şekilde val ve test için
_getvaltestmetrics_numofpiece_test =1 #benzer şekilde val ve test için

def gettrainmetrics(d:dict, model:torch.nn.DataParallel|Model,lossfunc:Loss): #TODO: loss içindeki distanceyi de kullanabilirsin direkt
    prev_mode = model.training
    model.eval()
    modeldevice = next(model.parameters()).device

    global _gettrainmetrics_numofpiece
    numofpiece = _gettrainmetrics_numofpiece #tek parça tüm df'yi geçirmeye çalış olmuyorsa parça sayısını arttır geçene kadar hepsi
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
    _gettrainmetrics_numofpiece=numofpiece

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

def getvaltestmetrics(sisters:pd.DataFrame,model:torch.nn.DataParallel|Model,lossfunc:Loss,istest=None):
    """istest değeri sadece numofpiece değerine karar vermek için yoksa bir anlamı yok buraya pass edilmesinin"""

    #veri kaç parçaya bölünecek onu bul önceki değerlerden
    if istest is None: numofpiece =1 #baştan başla numofpiece değerini bul tek seferlik
    else:
        global _getvaltestmetrics_numofpiece_test, _getvaltestmetrics_numofpiece_val
        if istest==1: numofpiece =_getvaltestmetrics_numofpiece_test
        elif istest==0: numofpiece = _getvaltestmetrics_numofpiece_val
    #end

    #embeddingleri çıkar
    prev_mode = model.training
    model.eval()
    modeldevice = next(model.parameters()).device

    success = False
    while not success:
        try:
            sistersembeddings=[]
            for x in range(numofpiece):
                sisters_=sisters[x*len(sisters)//numofpiece:(x+1)*len(sisters)//numofpiece if x!=numofpiece-1 else len(sisters)]
                with torch.no_grad():

                    #bu alttaki gibi lambda verince batch değil aslında tek tek hesaplıyor ondan mantığı kalmıyor numof piece'in
                    #sistersembeddings.append(sisters_.map(lambda x: model(*[y.to(modeldevice, non_blocking=True) for y in x]).to("cpu").squeeze() if isinstance(x, list)  else np.nan))

                    # 1. sisters_ dilimindeki geçerli (liste olan) hücrelerin koordinatlarını ve girdilerini topla
                    cells = []
                    for row_name in sisters_.index:
                        for col_name in sisters_.columns:
                            val = sisters_.at[row_name, col_name]
                            if isinstance(val, list):
                                cells.append((row_name, col_name, val))

                    # 2. Hücre varsa tek seferde batch yapıp modelden geçir
                    if cells:
                        num_args = len(cells[0][2])
                        batched_inputs = []
                        for arg_idx in range(num_args):
                            arg_tensors = [c[2][arg_idx] for c in cells]
                            if arg_tensors[0] is None:
                                batched_inputs.append(None)
                            else:
                                # Tensörler (1, C, H, W) ise cat, (C, H, W) ise stack ile birleştir
                                if arg_tensors[0].dim() in (2, 4):
                                    b_tensor = torch.cat(arg_tensors, dim=0)
                                else:
                                    b_tensor = torch.stack(arg_tensors, dim=0)
                                batched_inputs.append(b_tensor.to(modeldevice, non_blocking=True))

                        # TEK FORWARD PASS (DataParallel verimli çalışır, CPU kilitlenmez)
                        outputs = model(*batched_inputs).to("cpu")

                        # 3. Çıktıları orijinal sisters_ yapısındaki DataFrame'e geri yerleştir
                        sisters_embed = pd.DataFrame(np.nan, index=sisters_.index, columns=sisters_.columns,dtype=object)
                        for (r_name, c_name, _), emb in zip(cells, outputs):
                            sisters_embed.at[r_name, c_name] = emb.squeeze()
                    else:
                        sisters_embed = pd.DataFrame(np.nan, index=sisters_.index, columns=sisters_.columns,dtype=object)

                    sistersembeddings.append(sisters_embed)

            success = True
        except:
            numofpiece += 1

    sistersembeddings=pd.concat(sistersembeddings, ignore_index=True)
    #end embeddingleri çıkar

    #numofpiece değerini güncelle istest None değilse yani tek seferlik değilse sakla bu bilgiyi her seferinde baştan böle böle denemesin sonra
    if istest==1: _getvaltestmetrics_numofpiece_test=numofpiece
    elif istest==0: _getvaltestmetrics_numofpiece_val=numofpiece
    #end (none ise istest zaten kendi içinde buluyor kaç parça olacağını baştan)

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
    dist_metric = "euclidean" if lossfunc.conf.distance == "l2" else "cosine"
    silhouette = silhouette_score(X, y,metric=dist_metric)

    #OLD PART START

    # #birbirine en yakın olan iki clusterın arasındaki mesafe ile clusterlar arasındaki ortalama mesafeyi hesapla
    # unique_labels = np.unique(y)
    # #İki cluster arasındaki minimum mesafeyi hesapla iki sınıfın birbirine en yakın iki elemanı arasındaki fark olarak
    # min_intercluster_distance = np.inf
    # # Sınıflar arası ortalama mesafe
    # mean_intercluster_distances = []
    # var_intercluster_distances = []
    # #sınıf içindeki ikili mesafelerin ortalaması ve var'ı
    # mean_intracluster_distances = []
    # var_intracluster_distances = []
    # #her bir sınıf için diğer sınıftakiyle en yakın mesafe - kendi sınıfındakilerle en uzak mesafe değeri
    # #bunun mean var ve kaç tanede pozitif değer aldığını yani pozitif değer sayısını kullanacaksın
    # closestinterminusfarestintra = []

    # for i in unique_labels: #aslolan i i'nin kendisi ve diğerleri ile olan tüm metriklerini toplayacağım
    #
    #     closestother = np.inf
    #     farestsister = 0
    #
    #     for j in unique_labels:
    #         if i != j:
    #             # i sınıfı ile j sınıfı arasındaki mesafeler
    #             cluster_i = X[y == i]
    #             cluster_j = X[y == j]
    #
    #             pairwisedist = pairwise_distances(cluster_i, cluster_j,metric="euclidean" if lossfunc.conf.distance=="l2" else "cosine")
    #
    #             #en yakın iki cluster arasındaki mesafe
    #             dist=pairwisedist.min()
    #             min_intercluster_distance = min(min_intercluster_distance, dist)
    #
    #             closestother=min(closestother,dist)
    #
    #             #clusterlar arası ortalama mesafe
    #             mean_intercluster_distances.append(pairwisedist.mean())
    #             var_intercluster_distances.append(pairwisedist.var())
    #
    #         else:
    #             cluster_i = X[y == i]
    #
    #             pairwisedist = pairwise_distances(cluster_i, cluster_i,metric="euclidean" if lossfunc.conf.distance=="l2" else "cosine")
    #
    #             #cluster içi en uzak mesafe en uzak iki sister arası mesafe
    #             dist=pairwisedist.max()
    #
    #             farestsister=max(farestsister,dist)
    #
    #             mean_intracluster_distances.append(pairwisedist.mean())
    #             var_intracluster_distances.append(pairwisedist.var())
    #
    #     closestinterminusfarestintra.append(closestother-farestsister)
    #
    # closestinterminusfarestintra = np.asarray(closestinterminusfarestintra)
    #
    # return {"silhouette":silhouette,
    #         "closestother":min_intercluster_distance, #iki faklı classtan alınan ikilinin en yakın olanının mesafesi
    #         "sistersmean":sum(mean_intracluster_distances)/len(mean_intracluster_distances), "sistersvar":sum(var_intracluster_distances)/len(var_intracluster_distances),  # sisterların ikili ikili birbirine mesafesinin ortalaması var variencesi
    #         "intermean":sum(mean_intercluster_distances)/len(mean_intercluster_distances), "intervar":sum(var_intercluster_distances)/len(var_intercluster_distances),
    #         "closestotherfarestsisterdiffmean":closestinterminusfarestintra.mean(),
    #         "closestotherfarestsisterdiffvar" : closestinterminusfarestintra.var(),
    #         "closestotherfarestsisterdiffhold": np.sum(closestinterminusfarestintra > 0)
    #         }

    # OLD PART END

    # 1. TÜM İKİLİ MESAFELERİ TEK SEFERDE HESAPLA (M x M)
    # 250.000 kez fonksiyon çağırmak yerine tek bir C/BLAS operasyonu:

    D = pairwise_distances(X, metric=dist_metric)

    # Sınıf içi ve sınıflar arası maskeler
    same_class_mask = (y[:, None] == y[None, :])
    diff_class_mask = ~same_class_mask

    # 2. GLOBAL DEĞERLER (Doğrudan vektörel)
    # En yakın iki farklı sınıf elemanının mesafesi
    min_intercluster_distance = D[diff_class_mask].min() if np.any(diff_class_mask) else np.inf

    # Sınıflar arası ortalama ve varyans
    inter_dists = D[diff_class_mask]
    intermean = inter_dists.mean() if len(inter_dists) > 0 else 0.0
    intervar = inter_dists.var() if len(inter_dists) > 0 else 0.0

    # 3. SINIF BAZLI METRİKLER (İç içe N^2 değil, sadece tek N döngüsü)
    unique_labels = np.unique(y)
    mean_intracluster_distances = []
    var_intracluster_distances = []
    closestinterminusfarestintra = []
    closestinteroverfarestintra = []

    for i in unique_labels:
        idx_i = np.where(y == i)[0]
        idx_other = np.where(y != i)[0]

        # Sınıf içi mesafeler alt matrisi
        intra_block = D[np.ix_(idx_i, idx_i)]
        farestsister = intra_block.max() if intra_block.size > 0 else 0.0

        mean_intracluster_distances.append(intra_block.mean())
        var_intracluster_distances.append(intra_block.var())

        # Sınıf dışı en yakın mesafe
        inter_block = D[np.ix_(idx_i, idx_other)]
        closestother = inter_block.min() if inter_block.size > 0 else np.inf

        closestinterminusfarestintra.append(closestother - farestsister)
        closestinteroverfarestintra.append(closestother / (farestsister + 1e-6))

    #toplananları ndarray yap
    closestinterminusfarestintra = np.asarray(closestinterminusfarestintra)
    closestinteroverfarestintra = np.asarray(closestinteroverfarestintra)
    #end

    #closestinterminusfarestintra olan yani ratio olmayanları al
    k = max(1, int(len(closestinterminusfarestintra) * 0.10))
    closestinterminusfarestintraworst10percentmean = np.partition(closestinterminusfarestintra, k)[:k].mean()
    closestinterminusfarestintra10thpercetile = np.percentile(closestinterminusfarestintra, 10)
    #end

    #closestinteroverfarestintra olan yani ratio olanları al
    #loglu olanı da oluştur
    k = max(1, int(len(closestinteroverfarestintra) * 0.10))
    closestinteroverfarestintraworst10percentmean = np.partition(closestinteroverfarestintra, k)[:k].mean()
    closestinteroverfarestintra10thpercetile = np.percentile(closestinteroverfarestintra, 10)

    # -------------------------------------------------------------
    # SİSTER SIRALAMA (RANK) VE RETRIEVAL METRİKLERİ (R-PREC, mAP)
    # -------------------------------------------------------------
    N = len(y)

    # Kendisi hariç aynı sınıftaki (sister) elemanların maskesi
    sister_mask = same_class_mask.copy()
    np.fill_diagonal(sister_mask, False)

    # Köşegeni -inf yaparak örneğin kendisine mesafesini 0. sıraya alıyoruz.
    # Böylece en yakın diğer komşu 1, sonraki 2 ... şeklinde 1-based rank alır.
    np.fill_diagonal(D, -np.inf)
    order = np.argsort(D, axis=1)  # Her satır için mesafeye göre sıralı eleman indeksleri
    ranks = np.argsort(order, axis=1)  # Her elemanın sorguya olan sıra numarası (1-based)
    np.fill_diagonal(D, 0.0)  # D matrisini orijinal haline geri döndürün

    # 1. YAKLAŞIM: Tüm sister sıralamalarını tek bir havuzda toplama
    sister_ranks = ranks[sister_mask]
    sister_ranks_mean = sister_ranks.mean() if len(sister_ranks) > 0 else 0.0
    sister_ranks_var = sister_ranks.var() if len(sister_ranks) > 0 else 0.0

    # 2. YAKLAŞIM: Örnek başına sister sıralaması ortalaması
    sister_counts = sister_mask.sum(axis=1)  # Her örneğin toplam sister sayısı (R)
    has_sisters = sister_counts > 0

    if np.any(has_sisters):
        valid_sister_counts = sister_counts[has_sisters]

        # --- Örnek Başına Ortalama Rank ---
        per_sample_mean_ranks = (ranks * sister_mask).sum(axis=1)[has_sisters] / valid_sister_counts
        per_sample_sister_ranks_mean = per_sample_mean_ranks.mean()
        per_sample_sister_ranks_var = per_sample_mean_ranks.var()

        # --- 3. METRİK: R-Precision (Precision@R) ---
        # Her örneğin ilk R komşusu arasına giren kardeş sayısı / R
        in_top_r = sister_mask & (ranks <= sister_counts[:, None])
        r_precisions = in_top_r.sum(axis=1)[has_sisters] / valid_sister_counts
        mean_r_precision = r_precisions.mean()
        var_r_precision = r_precisions.var()

        # --- 4. METRİK: mAP (Mean Average Precision) ---
        # order[:, 1:]: 0. indeks kendisi (-inf) olduğu için komşuları alıyoruz (N x N-1)
        sorted_neighbors = order[:, 1:]
        sorted_is_sister = np.take_along_axis(sister_mask, sorted_neighbors, axis=1)

        # 1. sıradan k. sıraya kadar kümülatif doğru eşleşme sayısı (Precision@k payı)
        cum_hits = np.cumsum(sorted_is_sister, axis=1)
        rank_positions = np.arange(1, N)[None, :]  # [1, 2, ..., N-1] (Precision@k paydası)
        precision_at_k = cum_hits / rank_positions

        # Sadece kardeşlerin bulunduğu sıralardaki hassasiyetlerin ortalaması (AP)
        ap_per_sample = (precision_at_k * sorted_is_sister).sum(axis=1)[has_sisters] / valid_sister_counts
        mean_average_precision = ap_per_sample.mean()
        var_average_precision = ap_per_sample.var()

    else:
        per_sample_sister_ranks_mean = 0.0
        per_sample_sister_ranks_var = 0.0
        mean_r_precision = 0.0
        var_r_precision = 0.0
        mean_average_precision = 0.0
        var_average_precision = 0.0
    #####END######



    return {"silhouette": silhouette,
            "closestother": min_intercluster_distance,
            "sistersmean": sum(mean_intracluster_distances) / len(mean_intracluster_distances) if mean_intracluster_distances else 0.0,
            "sistersvar": sum(var_intracluster_distances) / len(var_intracluster_distances) if var_intracluster_distances else 0.0,
            "intermean": intermean,
            "intervar": intervar,
            "closestotherfarestsisterdiffmean": closestinterminusfarestintra.mean() if len(closestinterminusfarestintra) > 0 else 0.0,
            "closestotherfarestsisterdiffvar": closestinterminusfarestintra.var() if len(closestinterminusfarestintra) > 0 else 0.0,
            "closestotherfarestsisterdiffhold": int(np.sum(closestinterminusfarestintra > 0)),
            "closestotherfarestsisterworst10percentmean":closestinterminusfarestintraworst10percentmean,
            "closestotherminusfarestsister10thpercetile": closestinterminusfarestintra10thpercetile,
            "closestotheroverfarestsistermean": closestinteroverfarestintra.mean(),
            "closestotheroverfarestsistervar": closestinteroverfarestintra.var(),
            "closestotheroverfarestsisterworst10percentmean": closestinteroverfarestintraworst10percentmean,
            "closestotheroverfarestsister10thpercetile": closestinteroverfarestintra10thpercetile,
            "sisterranksmean": sister_ranks_mean,
            "sisterranksvar": sister_ranks_var,
            "persamplesisterranksmean": per_sample_sister_ranks_mean,
            "persamplesisterranksvar": per_sample_sister_ranks_var,
            "rprecisionmean": mean_r_precision,
            "rprecisionvar": var_r_precision,
            "mapmean": mean_average_precision,
            "mapvar": var_average_precision
            }



def getlogcols(folder):
    logcols = (["epoch","losstype","margin"]+
               [x[0]+"_"+x[1] for x in product(["train"],[  "loss","numdisthold","nummargindisthold",
                                                            "posneggapmean","posneggapvar",
                                                            "posmean","negmean","posvar","negvar"])]+
               [x[0] + "_" + x[1] for x in product(["test","val"], ["silhouette", #çok sınıflı silüet skoru her bir sınıf farklı sisterlardan oluşuyor genelde 2li ama 4lü olan sisterlar da var #TODO: silüeti oluşturan metrikler de ayrı ayrı incelenebilir cluster meanlerinin mesafesi birbirine olan gibi
                                                                    "closestother", #iki farklı sınıfa ait ikililerden en yakın olanın uzaklığı birbirine
                                                                    "closestotherfarestsisterdiffmean","closestotherfarestsisterdiffvar","closestotherfarestsisterdiffhold",
                                                                    "closestotherfarestsisterworst10percentmean", "closestotherminusfarestsister10thpercetile",
                                                                    "closestotheroverfarestsisterworst10percentmean","closestotheroverfarestsister10thpercetile",
                                                                    "sistersmean","sistersvar", #sisterların ikili ikili birbirine mesafesinin ortalaması var variencesi
                                                                    "intermean","intervar" #sınıflar arası mesafenin mean ve var'ı ikili ikili şekilde yine bir sister bir dışarıdan şeklinde
                                                                    "sisterranksmean","sisterranksvar", #kardeşler kaçıncı sırada gelmiş ortalama ve varyansı
                                                                    "persamplesisterranksmean","persamplesisterranksvar" #çoklu kardeşlik varsa normalize edilmiş gibi düşün açıklama not olarak kaydedilen file içinde var
                                                                    "rprecisionmean","rprecisionvar",
                                                                    "mapmean","mapvar" #gold standart bu
                                                                    ])]
               )

    #colmn açıklamalarını output et
    with open(folder.result  + 'readme.txt', 'w') as f:
        f.write("numdisthold: num of positive distance < negative distance\n"
                "nummargindisthold: num of positive distance + margin < negative distance\n"
                "posmean: anchor positive distance'lerin mean'i şeklinde. Diğerleri de benzer şekilde\n"
                "posneggapmean: her bir anchor positive negative üçlüsünde anchor positive distance (posdist) ile anchor negative distance (negdist) arasındaki farkların (negative-positive şeklinde eksi çıkmasın genelde değerler diye) ortalaması\n"
                "numdisthold,nummargindisthold,posneggapmean,posneggapvar,posmean,negmean,posvar,negvar: bunlar train içinden toplanıyor sadece her satırdaki train'den sadece yani.\n"
                "closestotherfarestsisterdiff: test ya da val setini alıyoruz, her bir sınıf için o sınıfataki sisterlardan birine en yakın o sisterlardan olmayan other class distancesi eksi sınıf içindeki en uzak iki sisterın distancesi hesaplanıyor. bu her sınıf için yapılıyor. "
                "sonra bunların pozitif olanlarının sayısı (yani olması gereken gibi olan kaç class var. buraya margin de eklenebilir) ve uzaklık farkının mean ve var'ı toplanıyor.\n"
                "closestotherfarestsisterworst10percentmean: closestotherfarestsister mesafe farkları her sınıf için hesaplanıp iyiden kötüye dizildiğinde en kötü olan (yani bu değeri en küçük olan) %10'un ortalama değeri\n"
                "closestotherminusfarestsister10thpercetile: closestotherfarestsister mesafelerini yine küçükten büyüğe dizdiğimizde en küçük %10'uncunun değeri. yani %90'ı için verinin bu sayıdan yukarıda demek.\n"
                "persamplesisterrankmean: kalabalık gruplar domine etmeisn sisterrankmean'i diye bunu koydum. mesela bir gurup 3 kişiden oluşuyor birini sorguladım biri 5 diğeri 7. sırada geldi bu sorguyu sanki tek kardeşi varmış gibi 6. sırada geldi olarak yazıyorum.\n"
                "rprecisionmean: Her veri noktasının veri kümesinde kaç kardeşi varsa (R), en yakın ilk R komşuya bakılır. 3 kardeşi olan bir örnek için en yakın ilk 3 komşuya bakılır.Kardeşlerin kendi arasındaki sırası (1, 2 veya 3) önemsizdir; 3'ü de ilk 3 içindeyse tam puan ($3/3 = \mathbf{1.0}$) alır.Kardeşler 1, 2 ve 5. sırada geldiyse (ilk 3 içinde 2 kardeş var) puanı $2/3 = \mathbf{0.67}$ olur.\n"
                "mapmean: (Mean Average Precision) — Altın Standart. Kardeşlerin üst sıralarda gelmesini kademeli olarak ödüllendirir. Recall@1 gibi 2. sıraya düşene $0$ vermez; sıranın gerilemesine orantılı yumuşak bir ceza keser. Sıralama: [Yabancı, Yabancı, Kardeş, Kardeş, Yabancı, Kardeş...]1. Sıra (Yabancı): Atla2. Sıra (Yabancı): Atla3. Sıra (Kardeş): İlk 3 elemanın sadece 1'i kardeş $\rightarrow 1/3 \approx \mathbf{0.33}$4. Sıra (Kardeş): İlk 4 elemanın 2'si kardeş $\rightarrow 2/4 = \mathbf{0.50}$5. Sıra (Yabancı): Atla6. Sıra (Kardeş): İlk 6 elemanın 3'ü kardeş $\rightarrow 3/6 = \mathbf{0.50}$\n"
                ""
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

        # optim =loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".opt") #bunu kullanırsan devam ederken atlama yaşar alttaki gibiyiz save ederken de değiştirildi
        # 1. Optimizer'ı önce güncel model parametrelerine bağla:
        optim = torch.optim.Adam(model.parameters(), lr=conf.optim.lr)
        # 2. Kaydedilen state_dict'i yükle:
        optim.load_state_dict(loadobj(folder.model + "epoch-" + str(log.currentprimary - 1) + ".opt"))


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
        shutil.copy(conf.augmentationbaseconfig.preparedpath / "metadatanormalizer.dict",folder.data + "metadatanormalizer.dict")
        shutil.copy(conf.augmentationbaseconfig.preparedpath / "metadatanormalizer.txt",folder.data + "metadatanormalizer.txt")
        shutil.copy(conf.augmentationbaseconfig.preparedpath / "config.dict",f"{folder.baseconfs}augmentation-config.dict")
        shutil.copy(conf.augmentationbaseconfig.preparedpath / "config.txt",f"{folder.baseconfs}augmentation-config.txt")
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

        if epoch in [0,1,2]:
            epochstarttime = time.perf_counter()

        #loss tipleri arasında transition varsa optimizer'ı sıfırla
        if epoch > 0 and conf.lossregime[epoch-1] != conf.lossregime[epoch]:
            optim.zero_grad(set_to_none=True)  # Gradients sıfırlanır
            optim.state.clear()  # Optimizer state sıfırlanır
        #end

        lossfunc.update(conf.lossregime[epoch], conf.marginregime[epoch])

        log.add(losstype=lossfunc.conf.losstype, margin=lossfunc.conf.margin)

        trainlogstats={x:[] for x in log.df.columns if ( (x not in ['epoch',"margin","losstype"]) and (x.startswith("train")) ) } #epoch sonunda average edilerek log dosyasına bir satır olarak girilecek istatistikleri tutar

        model.train()

        for index, d in enumerate(iter(train)):


            #[x.to(device) for x in d.values() if x is not None ]
            d = {k: (v if v is None else v.to(device, non_blocking=True)) for k, v in d.items()}

            #bu alttakini kullanıyorken modelden sonrasında gettrainmetricsfromembeddings kullanarak statları toplamaya başladık
            #[trainlogstats[k].append(v) for k, v in gettrainmetrics(d, model, lossfunc).items()]

            anchorembedding = model(d["anchorim"], d["anchormeta"])
            posembedding = model(d["posim"], d["posmeta"])
            negembedding = model(d["negim"], d["negmeta"])

            [trainlogstats[k].append(v) for k, v in gettrainmetricsfromembeddings(anchorembedding,posembedding,negembedding, lossfunc).items()]

            loss = lossfunc(anchorembedding,posembedding,negembedding)
            trainlogstats["train_loss"].append(loss.item())

            lossdiv = remaininggradaccupiece if index>=remaininggradaccustrtidx else conf.gradaccumulation
            loss = loss / lossdiv
            loss.backward()

            if (index + 1) % conf.gradaccumulation == 0 or (index + 1) == len(train):
                optim.step()
                optim.zero_grad()


        trainlogstats={x: (sum(y) / len(y) if len(y) > 0 else 0) for x, y in trainlogstats.items()}
        log.add(**trainlogstats)

        if epoch==firstepoch or epoch == firstepoch+1 :send(gpuusages())

        model.eval()
        with torch.no_grad():

            log.add({"val_"+key:val for key,val in getvaltestmetrics(val.getsistersdfasmodelinput(),model,lossfunc,istest=0).items()})

            log.add({"test_"+key:val for key,val in getvaltestmetrics(test.getsistersdfasmodelinput(), model, lossfunc,istest=1).items()})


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
            #saveobj(optim,folder.model + "epoch-"+ str(log.currentprimary - 1) + ".opt")
            saveobj(optim.state_dict(),folder.model + "epoch-"+ str(log.currentprimary - 1) + ".opt")
            log.save(folder.result + 'results.csv' )
            saveobj(bestmodeldict, folder.model+'bestmodeldict.mdl')
            #del bestmodeldict

        send("epoch: "+str(epoch)+" done")

        if epoch in [0, 1, 2]:
            send(f"epoch time: {time.perf_counter() - epochstarttime}")