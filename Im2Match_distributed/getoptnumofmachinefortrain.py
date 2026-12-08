import sys
import os
import importlib.util


def loadtrainmodule():
    """hem train package hem de train module aynı yolda modül içinden train parser'ı almak için
    module olanı import edecek bir şey lazım"""
    module_name = 'train_py'  # Farklı bir isim vererek karışıklığı önleyin
    #file_path = os.path.join(os.path.dirname(__file__), 'train.py')
    file_path = os.path.join(os.getcwd(), 'train.py')
    print(f"file_path {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    train_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_module)

    return train_module

with open("environmentvariables.txt", "w") as file:
    for key, value in os.environ.items():
        file.write(f"{key}: {value}\n")

import pandas as pd
from math import ceil

"""
bu train öncesi tek bir makinada çağırılarak optimal makina sayısı öğrenilebilir ana makinada çağır bunu 
"""


if __name__ == "__main__":

    # Mevcut dizini al ve sys.path'e ekle
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)

    parent_dir = os.path.dirname(current_dir) #Im2Match'e erişebilmek için bu sadece
    sys.path.append(parent_dir)

    from Im2Match.train.config import Config
    from Im2Match.train.dataset_new import gettraintestsisters
    trainmodule = loadtrainmodule() #hem modül hem de paket var train isimli modül olanının içindekini almak için iöport paketi önceler

    trainconfkwargs = trainmodule.parserforafter(after=os.path.basename(__file__))
    print(f"trainconfkwargs: {trainconfkwargs}")
    conf=Config(**trainconfkwargs)
    datasetconf=conf.dataset

    worldsize=trainconfkwargs["worldsize"]
    minnumofmachine=trainconfkwargs["minnumofmachine"]

    trainsisters, _, _ =gettraintestsisters(datasetconf)
    caseids = trainsisters.stack()
    sistercouples = pd.read_pickle(datasetconf.sistercouples)
    trainsistercouplelen = len(sistercouples[sistercouples.isin(list(caseids)).any(axis=1)])
    traindatasetlen = ceil(trainsistercouplelen / datasetconf.batch)

    idlenumofmachines = [ x-(traindatasetlen%x) for x in range(1,(worldsize+1)) ]
    idlenumofmachines = idlenumofmachines[(minnumofmachine-1):]
    optimumnumberofmachines = max(i for i, x in enumerate(idlenumofmachines) if x == min(idlenumofmachines))+minnumofmachine

    print(optimumnumberofmachines) # en son bu yazılmalı bu en son yazılanı alıyor diğer taraf sadece altına asla print koyma





