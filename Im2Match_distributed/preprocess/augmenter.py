import sys

from Im2Match.preprocess.augmenter import Augmenter
from Im2Match.train.config import Config
from Im2Match.train.dataset_new import gettraintestsisters
import pandas as pd
from math import ceil
import subprocess
import os

""" 
    her makina sadece kendi caseidlerini augment etsin offline augmenter için 
    ama bunun için config dosyası ile datasetleri oluşturmak lazım datasetleri oluşturma da augmenter'ın çıktılarını kullanıyo
    şu an kilit tüm her şeyi buraya taşımak sıkıntı olabilir bir bak 
    simüle etmek lazım tüm process'i ya da ayırmak lazım buraları diğerlerinden burada bir call daha lazım sorun bunlar hep
"""

"""
Augmenter ve config parametreleri önceden hazırlanmış olmalı ve değişmemeli 
aynı sayıda makina olmalı ve aynı rank değerini almalı tüm makinalar
"""

def main(distributedconfig):
    worldsize = distributedconfig.worldsize
    noderank = distributedconfig.noderank

    #configleri ve gerekli çıktı datasetlerini çıkartmak için burası
    Augmenter(isonline=False).prepareforofflineaugment()
    conf = Config()
    trainsisters, valsisters, testsisters = gettraintestsisters(conf.dataset)
    print(f"trainsisterslen {len(trainsisters)} valsisterslen {len(valsisters)} testsisterslen {len(testsisters)}")
    trainsisters.to_csv("trainsisters.csv")
    valsisters.to_csv("valsisters.csv")
    testsisters.to_csv("testsisters.csv")
    #end

    #train için sistercouples çıkar sonra worldsize ve rank'e göre gerekli olan caseidleri çıkar
    caseids = sorted(trainsisters.stack().dropna().unique().tolist())  # all caseids in this df

    #unify edilmeyecekse herkes kendi datasını kullanacaksa ona göre sistercouple'lar üzerinden dağıt dataset objesinin yaptığı gibi
    if not distributedconfig.ispreprocessunified:
        sistercouples = pd.read_pickle(conf.dataset.sistercouples)
        sistercouples = sistercouples[sistercouples.isin(caseids).any( axis=1)]
        sistercouples.reset_index(drop=True, inplace=True)

        datasetdflen = len(sistercouples)
        datasetlength = ceil(datasetdflen / conf.dataset.batch) # aynı zamanda distributed dataset dflen bu tabi

        distributeddatasetlength = ceil(datasetlength/ worldsize)

        item = 0 #distributed dataset itemi çağırıyoruz gibi
        sistercouplesparts=[]
        nodecaseids=[]
        while item<distributeddatasetlength:

            #distributed dataset
            datasetidx = (item * worldsize + noderank) % datasetlength

            #dataset
            datasetdfstrtidx = (conf.dataset.batch * datasetidx) % datasetdflen
            datasetdfendidx = (datasetdfstrtidx + conf.dataset.batch) % datasetdflen
            if conf.dataset.batch>=datasetdflen:
                sistercouplesparts.append(slice(0,datasetdflen))
                nodecaseids+=sistercouples[sistercouplesparts[-1]].values.flatten().tolist()
            else:
                if datasetdfendidx < datasetdfstrtidx:
                    sistercouplesparts.append(slice(datasetdfstrtidx,datasetdflen))
                    nodecaseids += sistercouples[sistercouplesparts[-1]].values.flatten().tolist()
                    if datasetdfendidx:
                        sistercouplesparts.append(slice(0,datasetdfendidx))
                        nodecaseids += sistercouples[sistercouplesparts[-1]].values.flatten().tolist()
                else:
                    sistercouplesparts.append(slice(datasetdfstrtidx,datasetdfendidx))
                    nodecaseids += sistercouples[sistercouplesparts[-1]].values.flatten().tolist()
            item+=1

        uniquenodecaseids = list(set(nodecaseids)) #df'de başa dönenler olabilir droplast olmadığı için duplicate olanları ele
    #end

    # unified edilecek zaten direkt caseidleri paylaş
    else:
        numofcaseonmachine = ceil(len(caseids)/distributedconfig.worldsize)
        print(f"toplam caseid traindeki tüm len {len(caseids)} {caseids}" )
        print(f"train set içindeki augment edilecek caseidlerin yani _0 dışında suffixi olanların sayısı {numofcaseonmachine}")
        print(f"start idx: {(distributedconfig.noderank*numofcaseonmachine) } end idx: {((distributedconfig.noderank+1)*numofcaseonmachine)}")
        uniquenodecaseids = caseids[ (distributedconfig.noderank*numofcaseonmachine) : ((distributedconfig.noderank+1)*numofcaseonmachine) ]
        print(f"bu makinada aug edilecekle len {len(uniquenodecaseids)} {uniquenodecaseids}")

    #end

    numofdataerr = False if len(uniquenodecaseids)>0 else True
    # test ve validation bu node üzerinde olacak
    if noderank==0:
        onlyzeroaugcaseids = valsisters.dropna(how='all').stack().tolist() + testsisters.dropna(how='all').stack().tolist()
        if len(onlyzeroaugcaseids)==0:numofdataerr=True
        augcaseids=uniquenodecaseids + onlyzeroaugcaseids
        augmenter = Augmenter(isonline=False,worldsize=worldsize,noderank=noderank,augcaseids=augcaseids,onlyzeroaugcaseids=onlyzeroaugcaseids)
    #end

    # node 0 değilse test ve validationı salla
    else:
        augmenter = Augmenter(isonline=False, worldsize=worldsize, noderank=noderank, augcaseids=uniquenodecaseids)
    #end


    #augmenter hazır augment et makinada başlasın şayet augment edilecek veri var ise yoksa hiç girme
    if not numofdataerr:
        augmenter.offlineaugment()
    else:
        print(f"worldsize çok büyük caseid sayısına kıyasla bazı makinalarda aug edilecek veri yok \n"
              f"veri sayısı makina sayısından az en az bir caseid olmalı her makinede augment edilecek")
        sys.exit()
    #end

    #config dosyasını distributed için save et
    distributedconfig.save(augmenter.preparedpath+"/config_distributed.conf")
    with open(augmenter.preparedpath+"config_distributed.txt", 'w') as f:
        f.write(str(distributedconfig.__dict__))


    # Bu burada olamaz tüm işlerin bittiğini tüm makinalarda kontrol etmen lazım ya da aman aşağıdakileri açma
    # #Distribute et direkt burada direkt hiç dışarıdan çağırmasın
    # #bunun olabilmesi için FileSpreader tüm node'larda olmalı mutlaka aman dikkat
    # if noderank == 0 and distributedconfig.ispreprocessunified:
    #     filespreaderpath = os.path.dirname(__file__)+"../FileSpreader"
    #     subprocess.run(f"~/anaconda3/bin/conda run -n base python unifyaugs.py --allnodeaddrs {' '.join(distributedconfig.allnodeaddrs)} --path {conf.augmentationbaseconfig.preparedpath}",cwd=filespreaderpath,shell=True)

