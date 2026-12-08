from Im2Match.analysis import analyzer
from Im2Match.analysis.analyzer import Analyzer
import sys
import os
from pathlib import Path
import pandas as pd
from Im2Match.analysis.analyzer import Analyzer
from Im2Match.train.folder import createfolder
from Im2Match.preprocess.sisters import SistersGraph


class Foldanalyzer:

    def __init__(self, **kwargs):

        #independent controllables
        self.istest = kwargs.get("istest", True)
        self.trainid = kwargs.get("trainid", 99999 if self.istest else None)
        # getrankson ile analyseon farkı şu mesela getrankson test sisters ise onların ranklerini kendi içinde hesaplıyor
        # mesela tests caseid sayısı 20 ise max rank 20 olacak yani
        # ama train val test hepsini alırsan zaten var olanların yerleri bellilerin arasında da rankinge bakıosun
        # özellikle küçükse test setin bunu böyle yapmak daha mantıklı
        # test settekilerin rankingi böylece 40 70 filan çıkabilir
        # analyseon'da ise bu ranking hesapladıklarının hangilerini kale alıcaksın var
        # mesela burada testi seçebilirsin işte kalanlarını sallayıp
        self.rankingson = kwargs.get("rankingson", [("trainid", self.trainid, y) for y in ["trainsisters.pkl", "valsisters.pkl","testsisters.pkl"]])  # bu işin defaultu
                                                    # liste olarak olmalı analyse'a göre relavent yol ya da trainid içindeki dataset klasöründekilerden biri testsisters.pkl gibi pkl vermeye çalış csv de kabul ediyor ama pkl en iyisi
                                                    # ("augid",99999),
                                                    # ("augid",augid),
                                                    # ("trainid",self.trainid,"testsisters.pkl"),
                                                    # ("caseiddfpath","pathtoasistersoranycaseiddf"),
        self.analyseon = kwargs.get("analyseon",[("trainid",self.trainid,"testsisters.pkl")])  #bu işin defaultu kendi test seti üzerinde olandır
                                    # liste olarak olmalı analyse'a göre relavent yol ya da trainid içindeki dataset klasöründekilerden biri testsisters.pkl gibi pkl vermeye çalış csv de kabul ediyor ama pkl en iyisi
                                    #("augid",99999),
                                    #("augid",augid),
                                    #("trainid",self.trainid,"testsisters.pkl"),
                                    #("caseiddfpath","pathtoasistersoranycaseiddf"),

        self.analysisid = kwargs.get("analysisid",0)
        self.showfirstnpred = kwargs.get("showfirstnpred", 5)
        #end

        self.independentvars = vars(self).copy()

        self.trainidpath = Path(__file__).resolve().parent.parent.parent / "results" / str(self.trainid)


    def __call__(self):
        """ mesela 2010 fol yapıldı 2010-1, 2010-2 gibi sonuçlar var results içinde bunların hepsini analizid -1 olacak şekilde analizliyor tüm train test val seti kullanarak
        test setin dışındakileri de eklememizin sebebi tets içindekilerin sisterlarının kaçıncı öneri sırasında geldiğine bakarken yüm train ve val de olsun kendi içinde teste bakmasın diye
        yani mesela test içinde 1. sıradadır ama tüm hepsinde sisterı 10. sırada öneriyor olabilir test içinde baksın diyorsan test seti seç sadece
        sonra bu rankinglerden test setin içindekilerinki sadece kullanılacak kalanları atılacak
        ve tamamı sonra birleştirilecek çünkü mesela -1 olandan 1. slice'ın test setininki geliyor diğerinden diğerininki
        böylece tüm trian setini test set olarak rankinglemiş oluyoruz verinin az olduğu setlerde bunu böyle yap ama genel sonuç için fold maliyetli çok büyük setse foldu salla"""

        hitrankdfs=[]
        distancematrixdfs=[]
        embeddingsdfs=[]
        sistergraph = None
        for x in [p for p in self.trainidpath.glob("[0-9]*") if p.is_dir()]:
            Analyzer(istest=self.istest, trainid=self.trainid, isfold=x.name, rankingson = self.rankingson, analyseon=self.analyseon, analysisid=self.analysisid)()
            caseids = pd.read_pickle(x/"analysis"/str(self.analysisid)/"analyseoncaseids.pkl")

            distancematrixdfs.append(pd.read_pickle(x/"analysis"/str(self.analysisid)/"rankingsondistancematrix.pkl").loc[caseids,caseids])

            hitrankdf = pd.read_pickle(x / "analysis" / str(self.analysisid) / "analyseonhitrankdf.pkl")
            hitrankdf["foldid"]=x.name
            hitrankdfs.append(hitrankdf)

            embeddingsdf = pd.read_pickle(x / "analysis" / str(self.analysisid) / "rankingsonembeddingdf.pkl")
            embeddingsdf = embeddingsdf[embeddingsdf.caseid.isin(caseids)]
            embeddingsdf["foldid"] = x.name
            embeddingsdfs.append(embeddingsdf)

            sg = SistersGraph(str(x / "analysis" / str(self.analysisid) / "analyseonsistergraph.gml"))
            sistergraph = (sistergraph+sg) if sistergraph is not None else sg

        with open(self.trainidpath / "README.txt", "w") as file:
            file.write("bu klasördeki analyseon olanların tamamı foldidlerin analyseonlarının birleşmesinden oluşanlar\n"
                       "o yüzden mesela caseid 1 2 3 mesela foldid1 de var caseid 4 5 6 foldid2 de varsa distancelerde 1den 4'e olan distance None olarak görünüyor\n"
                       "hitranklerle embeddinglerde hangi foldidden geldiği bilgisi tutuluyor idlerin gerekirse ordan da filtrelenebilir")

        distancematrixdfs = pd.concat( distancematrixdfs)
        distancematrixdfs.to_csv(self.trainidpath / "analyseondistancematrix.csv",index=False)
        distancematrixdfs.to_pickle(self.trainidpath / "analyseondistancematrix.pkl")

        hitrankdfs = pd.concat(hitrankdfs, ignore_index=True)
        hitrankdfs.to_csv(self.trainidpath / "analyseonhitrankdf.csv",index=False)
        hitrankdfs.to_pickle(self.trainidpath / "analyseonhitrankdf.pkl")

        embeddingsdfs = pd.concat(embeddingsdfs, ignore_index=True)
        embeddingsdfs.to_csv(self.trainidpath / "rankingsonembeddingdf.csv",index=False)
        embeddingsdfs.to_pickle(self.trainidpath / "rankingsonembeddingdf.csv")

        cipath = createfolder(self.trainidpath / "ci_stats")
        Analyzer.generate_bootstrap_ci_analysis(hitrankdfs.hitrank.values, cipath)
        Analyzer.generate_cmc_stats(hitrankdfs.hitrank.values, cipath)








