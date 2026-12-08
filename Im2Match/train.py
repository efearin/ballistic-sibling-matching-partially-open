import sys
import os
from copy import deepcopy

# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from math import ceil
from train.config import Config
from train.procedures.procedure import main as procedure
from train.utils.slack import send
from preprocess.augmenter import Augmenter
from train.utils.saveobj import loadobj
import time
import pandas as pd
import multiprocessing as mp
from Im2Match.preprocess.sisters import SistersGraph


def main (conf:Config=None):
    if conf is None: conf = Config(istest=1)
    send("trainid: "+str(conf.trainid)+" start")
    procedure(conf)
    send("trainid: " + str(conf.trainid) + " end")

def runprocesses(processlist,numofprocesssametime = 2):
    if numofprocesssametime == 1 or len(processlist) == 1:
        main(*processlist[0]._args)
    else:
        numofpacks = ceil(len(processlist) / numofprocesssametime)
        for pack in range(numofpacks):
            packprocess = processlist[
                          pack * numofprocesssametime:(pack + 1) * numofprocesssametime if pack != numofpacks - 1 else None]
            for p in packprocess:
                p.start()
            for p in packprocess:
                p.join()

def prepareforfoldrunconfs(conf:Config,numoffold:int):

    sistersdf = pd.read_pickle(str(conf.dataset.sistersdf))
    sistersdf = (
        sistersdf.sort_values(by=sistersdf.columns[0])
        .sample(frac=1, random_state=0)
        .reset_index(drop=True)
    )

    slicelen = len(sistersdf)//(numoffold)
    slicestartendidxs=[]

    for x in range(numoffold): slicestartendidxs.append([slicelen*x, slicelen*(x+1) if x<numoffold-1 else len(sistersdf) ])

    confsinfold = []
    for x in range(numoffold):
        indeps = conf.getindependents()

        #indeps["trainid"] = str(indeps["trainid"])
        indeps["isfold"] = x


        sub_df = sistersdf.iloc[slicestartendidxs[x][0]:slicestartendidxs[x][1]]
        indeps["dataset_usestricttestset"] = pd.Series(sub_df.to_numpy().flatten()).dropna().reset_index(drop=True)

        sub_df = sistersdf.iloc[slicestartendidxs[(x+1)%len(slicestartendidxs)][0]:slicestartendidxs[(x+1)%len(slicestartendidxs)][1]]
        indeps["dataset_usestrictvalset"] =pd.Series(sub_df.to_numpy().flatten()).dropna().reset_index(drop=True)

        confsinfold.append(Config(**indeps))



    return confsinfold


def foldrun(conf,numoffold=6):
    confinfolds = prepareforfoldrunconfs(conf,numoffold=numoffold)
    for conf in confinfolds:
        #if conf.trainid[-1] in ["0","1","2"]: continue
        main(conf)



if __name__ == "__main__":


    wholetrainstarttime = time.time()

    baseconfpath = None #  "../results/19/conf.conf"  # path or None daha önce yapılmış bir tanesini temel al
    if baseconfpath is not None:
        baseconf = loadobj(baseconfpath)
        # üzerinde değişik yapmak istiyorsan baseconf'un burada yap
        #baseconf["initialcontrastiveepoch"]=100
        baseconf["basedonaugmentation"]=22
        baseconf["trainid"] = 23
        #baseconf["initialcontrastiveepoch"] = 0
        #baseconf["model_useprestructuredconvmodel"] = "densenet"
        baseconf["epoch"] = 20
        #baseconf["dataset_batch"] = 256
        #baseconf["includeejector"]=True
        #baseconf["dataset_usemining"] = False
        #baseconf["dataset_downsizeratio"]=2
        ##değişiklikler tamamlandı

        main(Config(**baseconf))

    # main(Config(**({"trainid": 100, "istest": True, "basedonaugmentation": 99999,
    #                 "dataset_useonlychannels": ["pq.tiff"]}
    #                if baseconfpath is None else baseconf)))
    # main(Config(**({"trainid": 2000, "istest": False, "basedonaugmentation": 2000, "trainpercent" : 0.7,"epoch":25, "outputeachandeveryepoch":5,
    #                 "dataset_useonlychannels": list(range(0,16)), "marginstartend": [[[0.05,0.3],0.3]], "dataset_batch": 16, "dataset_withmeta":False }
    #                )))
    # main(Config(**({"trainid": 2001, "istest": False, "basedonaugmentation": 2000, "trainpercent" : 0.7,"epoch":25, "outputeachandeveryepoch":5,
    #                 "dataset_useonlychannels": list(range(0,8)), "marginstartend": [[[0.05,0.3],0.3]], "dataset_batch": 16 ,"dataset_withmeta":False}
    #                )))
    # main(Config(**({"trainid": 2002, "istest": False, "basedonaugmentation": 2000, "trainpercent" : 0.7,"epoch":25, "outputeachandeveryepoch":5,
    #                 "dataset_useonlychannels": list(range(8,16)), "marginstartend": [[[0.05,0.3],0.3]], "dataset_batch": 16, "dataset_withmeta":False}
    #                )))

    # main(Config(**({
    #     "trainid": 2020, "istest": False, "basedonaugmentation": 2020,
    #     "dataset_useonlychannels": ["pq.tiff"], "dataset_withmeta":False,
    #     "dataset_usestricttestset": None, "dataset_usestrictvalset": None,
    #     "dataset_batch":64
    #     }
    # )))

    main(Config(**({
        "istest": True
        }
    )))

    #foldrun(Config(**({ "istest": True})),numoffold=4)

    # foldrun(Config(**({"trainid": 2013, "istest": False, "basedonaugmentation": 2000, "epoch":25, "outputeachandeveryepoch":5,
    #                                     "dataset_useonlychannels": list(range(16,17)), "marginstartend": [[[0.05,0.3],0.3]], "dataset_batch": 16, "dataset_withmeta":False }
    #                                     )))





    wholetraintime = (time.time() - wholetrainstarttime)/60
    send(f"Whole trian time: {wholetraintime:.2f} minutes")

