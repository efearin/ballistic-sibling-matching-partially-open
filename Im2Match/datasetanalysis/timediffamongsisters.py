
"""
bunu yapmadan önce preprocess çalıştırılmış ve prepared altında analizin yapılacağı id'de klasör içinde
sistergraph.gml ve metadata_raw oluşturulmuş olmalı
"""
import pandas as pd
from matplotlib import pyplot as plt
from Im2Match.train.folder import createfolder

def gettimediffdistributions(augid=20):
    """
    bu fonksiyon şunu yapıyor: sister olan caseidlerin timelarını alıp süre farkını gün cinsinden hesaplıyor (2'den fazla caseidden oluşuyorsa ise sister grubu birbirine en uzak iki tarihi alıyor)
    sonra bunun histini meanini min maxını çıkarıyor işte
    """
    metadf = pd.read_pickle(f"../dataset_offline/prepared/{augid}/metadata_raw.pkl")
    sistersdf = pd.read_pickle(f"../dataset_offline/prepared/{augid}/sisters.pkl")

    replacedict = metadf.set_index('caseid')['date'].to_dict()
    sistersdf = sistersdf.replace(replacedict)

    oldest = sistersdf.min(axis=1)
    latest = sistersdf.max(axis=1)

    diffs = (latest - oldest).dt.days

    plt.rcParams['font.size'] = 10
    plt.hist(diffs,bins="fd")

    ax = plt.gca()
    ax.set_box_aspect(1 / 3.5)

    path = createfolder(f"../dataset_offline/prepared/{augid}/analysis/")
    plt.xlabel("Days")
    plt.ylabel("Frequency")
    #plt.title(f"How far apart in time the sister images are collected.\n"
    #          f"min:{diffs.min():.2f}, max:{diffs.max():.2f}, mean:{diffs.mean():.2f}, median:{diffs.median():.2f}")


    plt.savefig(path+"daydiffsamongsisters.png")

    a=5
