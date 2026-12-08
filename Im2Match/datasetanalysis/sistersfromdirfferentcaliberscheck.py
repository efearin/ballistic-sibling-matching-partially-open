"""
bunu yapmadan önce preprocess çalıştırılmış ve prepared altında analizin yapılacağı id'de klasör içinde
sistergraph.gml ve metadata_raw oluşturulmuş olmalı
"""
import pandas as pd
from Im2Match.preprocess.sisters import SistersGraph
import networkx as nx

def sistersfromdirfferentcaliberscheck(augid=20):
    """ farklı kalibrede sisterlar olamaz
        datasette aykırı bir durum var mı ona bakıyor
    Args:
        augid:
    Returns:
    """

    sistergraph = SistersGraph(f"../dataset_offline/prepared/{augid}/sistergraph.gml")
    metadata = pd.read_pickle(f"../dataset_offline/prepared/{augid}/metadata_raw.pkl")
    print("sisters with different calibers:")
    for sisters in nx.connected_components(sistergraph.G):
        calibers = set()
        for sister in sisters:
            calibers.add(metadata[metadata.caseid==sister].caliber.values[0])
        if len(calibers)>1: print(f"{sisters}: {calibers}")

