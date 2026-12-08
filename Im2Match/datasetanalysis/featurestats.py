"""
bunu yapmadan önce preprocess çalıştırılmış ve prepared altında analizin yapılacağı id'de klasör içinde

"""

import pandas as pd
from Im2Match.train.folder import createfolder
from Im2Match.preprocess.sisters import SistersGraph


def getstatsbyfeature(augid = 50, feature="caliber"):
    """
    metadata_raw.pkl oluşturulmuş olmalıfiltreleme için. mesela caliber isitatistiklerini çıkarmak için hangi caliberden kaç tane var gibi
    marks.pkl oluşturulmuş olmalı mesela ejector kaçında var istatistiği için
    """
    metadata = pd.read_pickle(f"../dataset_offline/prepared/{augid}/metadata_raw.pkl")
    uniquefeatures = metadata[feature].value_counts()

    path = createfolder(f"../dataset_offline/prepared/{augid}/analysis/")

    print(uniquefeatures)

    print()

    sistercouples = pd.read_pickle(f"../dataset_offline/prepared/{augid}/sistercouples.pkl")
    for x in uniquefeatures:
        pass

    marks = pd.read_pickle(f"../dataset_offline/prepared/{augid}/marks.pkl")
    calibercaseids = metadata[metadata.caliber == "9 x 19"].caseid
    calibermarks = marks[marks.caseid.isin(calibercaseids)]
    numhasnoejector = calibermarks['ejector'].isnull().sum()
    numhasejector = len(calibermarks)-numhasnoejector
    print(f"has ejector: {numhasejector}\nhas no ejector: {numhasnoejector}")

