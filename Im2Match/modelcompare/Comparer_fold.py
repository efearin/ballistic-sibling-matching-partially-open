from operator import index
from statistics import correlation
from typing import Union

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from itertools import combinations
from skbio.stats.distance import mantel
from skbio import DistanceMatrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
from typing import Union
from pathlib import Path

from Im2Match.analysis.utils import *
from Im2Match.train.utils.saveobj import *
from Im2Match.preprocess.sisters import SistersGraph
from Im2Match.train.folder import createfolder
from Im2Match.preprocess.augmenter import Augmenter

class Comparer_fold:

    def __init__(self,listofmodels,pickonlycaseids: list | None = None):
        """
        ÖNEMLİ their distance matrix'te diagonal 0 gelmiyor her zaman bir görselin kendisine mesafesi 0'dan büyük geliyor yani bazen örnek HIDDEN
        createdistancematrixanalysis altında their gelirse diagonalini zorla 0 yapıyoruz

        Args:
            listofmodels:
                        en az bir tane (int,int, opsiyonel int) şeklinde vermen lazım trainid'ye sahip bir tane

                        "their" olanlar onların modelinin çıktıları dataset_offline/raw/merged_results.csv içindekileri

                         (int,int) trainid, analysisid şeklinde bu analsisidlerin tamamı aynı sisterslar ile yapılmış olmalı dikkat et aynı test verisinde olmalı yani compare için
                         trainid direkt içinde analysis içinde analysisid klasörü olmalı yani önceden modeller eğitildikten sonra analyze.py çalıştırılmış olmalı
                         temelde results/<trainid>/analysis/<analysisid>/hitrankdf.pkl kullanıyor

                         (int, int, str) şeklindeyse trainid, analysisid, metafilter şeklinde (19, 1, "caliber") gibi mesela results/<trainid>/analysis/<analysisid>/filteredanalysis/<metafilter>/hitrankdf.pkl kullanılıyor

                         (str,str) şeklindeyse ("their","caliber") gibi örneğin onların sonuçlarının filtrelenmiş hali kullanılıyor

                         compare ilk their olmayan modelin analizinin yapıldığı set baz alınarak yapılır ve tüm their olmayan modeller aynı setle yapılmış olmalı
                         mesela test set üzerinden yapılıyorsa aynı test set olmalı hepsinde

                         şayet their varsa içinde listenin buraya verilen modellerin analizlerinin 1000 lik set içindeki verilerle yapılmış olması lazım
                         keza their içinde 116 olan setten hiçbir şey yok analiz test üzerinde yapılıyorsa mesela modellerde testin 1000lik setten olduğuna emin ol
                         config içindeki dataset confiğinde trainde stricttestset kullanarak mesela yapabilirsin
            pickonlycaseids:
                        şimdi mesela test setim var ama tüm train validation test set birlikte verildiğinde test setindekilerin rankinglerini doğru bulabiliyor mu yapabilmek için bu örneğin
                        analizlerin yapıldığı setlerin içindeki sadece şu caseiddekileri al diyoruz
                        analizi mesela train val test setlerin tamamını birleştirip yaptık ama kıyaslama diyoruz ki sadece test setindekileri seç ve onların rankinglerini kıyasla diyoruz
                        liste olarak verilmezse none ise tüm caseidler kıyaslamaya dahil edilir
                        liste verildiğinde ise aşağıdaki 3 tuplelar seçilmiş şekilde liste olabilir yani listenin her elemanı aşağıdakilerden birinin formatında olmalı
                            - ("caseiddfpath", <path str>) şeklinde direkt caseidleri içeren pkl dosyasının yolu
                            - ("trainid", <id int>, "testsisters.pkl") şeklinde trainid ve test setin içindeki caseidler ya da işte trainsisters.pkl şeklinde traindekiler gibi
        Returns:            = ("augid", <id int>) şeklinde augid içindeki kullanılan tüm caseidler
            modelcompare içine kıyaslamaları atıyor istatistikleri görselleri

        """
        self.pickonlycaseids = pickonlycaseids
        self.selfpath = Path(__file__).resolve().parent
        if type(pickonlycaseids) == list:
            pickonlydf = []
            for x in pickonlycaseids:
                if x[0] == "trainid":
                    pickonlydf.append(pd.read_pickle( self.selfpath.parent.parent / "results" / str(x[1]) / "data" / x[2]))
                elif x[0] == "augid":
                    pickonlydf.append(pd.read_pickle(self.selfpath.parent.parent / "dataset_offline" / "prepared" / str(x[1]) / "sisters.pkl"))
                elif x[0] == "caseiddfpath":  # yol verilmişse direkt
                    try:
                        pickonlydf.append(pd.read_pickle(x[1]))
                    except:
                        pickonlydf.append(pd.read_csv(x[1]))
            values = pd.concat(pickonlydf).to_numpy().ravel()
            self.pickonlyset = set(values[~pd.isna(values)])


        # listof modelin içindekileri sıraya diz önce artan int'ler sonra artan stringler
        # aynı modelleri kıyaslayan sıralamaları farklı duplicate kıyaslamalar oluşmasın diye bu
        self.listofmodels = sorted(listofmodels, key=lambda x: (isinstance(x[0], str), x[0]))
        # listofmodels = sorted(listofmodels, key=lambda x: (isinstance(x, str), x if isinstance(x, int) else float('inf')))
        # end


        self.listofmodelsinstr = ["(" + ", ".join(str(x) for x in model) + ")" for model in self.listofmodels]
        # listofmodelsinstr = list(map(str, listofmodels))

        #kıyaslamada their var mı hiç
        self.hastheirincomparison = any(t[0].startswith("their") for t in self.listofmodels if isinstance(t[0], str))

        # çıktı klasörü yolu
        self.outpath = "../modelcompare/" + "-".join(map(str, self.listofmodelsinstr)) + "/"
        self.distancepath = self.outpath+"distancematrix/"
        self.intersectpath = self.outpath+"caseidrankintersections/"

    def __call__(self):
        createfolder(self.outpath)
        createfolder(self.distancepath)


        self.createhitrankdf() #bu kaydetme işi aşağıdaki gibi ayrıldı fold olarak yapılanların işini kolaylaştırmak için
        self.createhitrankdfvisualsandstats()

        self.createintersection()
        self.createrankchangeofcaseidbymodelsdist()

        if not bool(sum([1 if x[0][-1]=="-" else 0 for x in self.listofmodels])):
            self.createdistancematrixanalysis()
            self.createcmcvisual()

    def createintersection(self):

        #controller x ekseninde nereye kadar gitsin
        maxrank = 10 #self.df[ x for x in self.df.columns if x not in ["hitrank", "frommodelsuffixed"}].max().max()
        #end controller

        createfolder(self.intersectpath)
        modelcouplelist = list(combinations(self.listofmodels, 2))

        #####intersect unionları çiz
        for modela, modelb in modelcouplelist :

            modelaname, modelbname = str(modela).replace("'", ""), str(modelb).replace("'", "")

            aintersect=[]
            bintersect=[]
            abintersect=[]

            for rank in range(1,maxrank):

                seta = set(self.df[self.df[modelaname] == rank].caseid)
                setb = set(self.df[self.df[modelbname] == rank].caseid)
                lenintersect = len(seta & setb)
                lenunion = len(seta | setb)
                aintersect.append(lenintersect/len(seta) if len(seta) else 0)
                bintersect.append(lenintersect / len(setb)  if len(setb) else 0)
                abintersect.append(lenintersect / lenunion  if lenunion else 0 )

            plt.plot( aintersect, marker="o", color="royalblue", label="intersect/"+modelaname)
            plt.plot(bintersect, marker="o", color="crimson", label="intersect/"+modelbname)
            plt.plot(abintersect, marker="o", color="black", label="intersect/union")
            plt.xlabel("sisterranks")
            plt.xlabel("percent")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.savefig( self.intersectpath+modelaname+"-"+modelbname+".png" )
            plt.clf()
            plt.cla()
        #intersectunionlar çizildi

    def createrankchangeofcaseidbymodelsdist(self):

        #controllables
        nrankchangebelow = 6 #istatistiklerde rank değişimi bu değerden az olan kaç caseid var diye bakıyor title olarak yazılanda
        xlim = 30 # None ya da int - grafik çok geniş gösteriyorsa +- bu değer olarak sınırları göster None ise otomatik
        #

        createfolder(self.intersectpath)
        modelcouplelist = list(combinations(self.listofmodels, 2))

        #x lim maxminini hesapla histlerdeki
        diff_data = []
        absmeans=[]
        absvars=[]
        percentofrankchangebelowns =[]
        for modela, modelb in modelcouplelist:
            modelaname = str(modela).replace("'", "")
            modelbname = str(modelb).replace("'", "")
            diff = (self.df[modelaname] - self.df[modelbname]).dropna()
            diff_data.append((modelaname, modelbname, diff))
            absmeans.append(diff.abs().mean())
            absvars.append(diff.abs().var())
            percentofrankchangebelowns.append(sum(diff.abs()<6)/len(diff))

        global_min = min(diff.min() for _, _, diff in diff_data)
        global_max = max(diff.max() for _, _, diff in diff_data)
        # end: x lim maxminini hesapla histlerdeki

        #ylim aynı olsun diye sabit binleri oluştur
        num_bins = global_max-global_min
        common_bins = np.linspace(global_min, global_max, num_bins + 1)
        #end

        #bir hasta bir modelde hangi rankte diğer modelde hangi rankte ona bakıcaz ranki çok değişiyorsa modeller farklı çalışıyor
        fig, axes = plt.subplots(len(modelcouplelist), 1, figsize=(8, 10), sharex=True)
        max_freq = 0
        for ax, (modela, modelb),absmean,absvar, percentofrankchangebelown in zip(axes, modelcouplelist,absmeans,absvars,percentofrankchangebelowns):
            modelaname, modelbname = str(modela).replace("'", ""), str(modelb).replace("'", "")
            counts, _, _ = ax.hist(self.df[modelaname]-self.df[modelbname], bins=common_bins)
            max_freq = max(max_freq, counts.max() if len(counts) > 0 else 0)
            ax.set_xlabel(modelaname+"-"+modelbname)
            ax.set_ylabel("amount")
            ax.set_title(f"absmean:{absmean:.2f} absvar:{absvar:.2f}\npercentofrankchangebelow{nrankchangebelow}:{percentofrankchangebelown:.2f}",fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)

        #Tüm eksenlere ortak sınırları uygula
        margin_y = max_freq * 1.05  # Üstten %5 pay bırak
        for ax in axes:
            if xlim is  None: ax.set_xlim(global_min, global_max)
            else: ax.set_xlim(-xlim, xlim)
            ax.set_ylim(0, margin_y)


        plt.tight_layout()
        plt.savefig(self.outpath+"rankchangeofcaseidbymodelsdist.png")
        plt.clf()
        plt.cla()
        #end








    def createcmcvisual(self):
        """
        sadece 90 olanı çıkarıyor şu an
        their için bir şey yapmıyor şu an sadece results içinde var olanları yapıyor
        """

        colors = ["b","r","g","c","m","y","darkorange","indigo"]
        plt.figure(figsize=(10, 6))

        for c, model in zip(colors, self.listofmodels):
            if model[0]=="their": continue
            tmpdf = pd.read_pickle(f"../results/{model[0]}/analysis/{model[1]}/ci_stats/cmc_ci_percent_90.pkl")
            xlist = list(range(1,len(tmpdf)+1))
            plt.fill_between(xlist, tmpdf.lower, tmpdf.upper, color=c, alpha=0.3)
            #if model[0]==19: label = "Proposed"
            #if model[0] == 20: label = "Contrastive"
            plt.plot(xlist, tmpdf.core, color=c, marker='o', linewidth=2, markersize=6,label=f"{model}")


        # c) Eksen ve Başlık Ayarları
        plt.title(f'Cumulative Match Characteristic (CMC) Curve', fontsize=14, fontweight='regular')
        plt.xlabel('Rank (K)', fontsize=12, fontweight='regular')
        plt.ylabel('Identification Probability (%)', fontsize=12, fontweight='regular')

        # X ekseninde tüm K değerlerinin (1, 2, 3...) görünmesini sağla
        plt.xticks(xlist)

        # Y ekseninin sınırlarını biraz nefes alacak şekilde ayarla
        # Eğer model çok başarılıysa alt sınırı 0 yerine daha yukarıdan başlatabiliriz
        #y_min = max(0, min(cmc_lower) - 5)
        #y_min = 0
        #plt.ylim(y_min, 102)

        # Izgara çizgileri ve lejant
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(loc='lower right', fontsize=11)

        # Boşlukları otomatik ayarla ve ekrana bas
        plt.tight_layout()
        plt.savefig(self.outpath+f"cmc_compare.png")  # Makale için yüksek çözünürlüklü kaydeder
        plt.clf()
        plt.cla()




    def createhitrankdf(self,outputfile=True):


        def gethitrankdfforfold(foldbasetrainid,analysisid):
            # mesela 2020 ise baseid 2020-  şeklinde başlayanların hepsinin içindeki analizidleri kullanarak 1 tane oluşturuyor
            hitrankdfs = []
            for x in [p for p in (Path(__file__).resolve().parent.parent.parent / "results").glob(foldbasetrainid+"*") if p.is_dir()]:
                hitrankdfpath  = x / "analysis" / str(analysisid)
                if metafilter: hitrankdfpath / "filteredanaysis" / str(metafilter)
                hitrankdfpath = hitrankdfpath / "hitrankdf.pkl"
                df = pd.read_pickle(hitrankdfpath )
                df = df[df.caseid.isin(set(pd.read_pickle(x / "data" / "testsisters.pkl").to_numpy().ravel()))] #herkes sadece kendi test setindekileri alacak
                df["frommodelsuffixed"] = x.name.split("-")[-1]
                hitrankdfs.append(df)
            return pd.concat(hitrankdfs, ignore_index=True)



        ##hitrankdf yi oluştur df olarak
        # önce their'siz olanları ekle
        runpath = "../results/"
        for idx, (trainid, analysisid, *remain) in enumerate([x for x in self.listofmodels if x[0] != "their"]):
            metafilter = remain[0] if remain else None

            if not idx:

                if trainid[-1]=="-":
                    df = gethitrankdfforfold(trainid,analysisid)
                else:
                    hitrankpath = runpath + str(trainid) + "/analysis/" + str(analysisid) + ("/filteredanalysis/" + str(metafilter) + "/hitrankdf.pkl" if metafilter else "/hitrankdf.pkl")
                    df = pd.read_pickle(hitrankpath)

                df = df[['caseid', 'hitrank'] + ([metafilter] if metafilter else []) + (["frommodelsuffixed"] if "frommodelsuffixed" in df.columns else [])]
                df.rename(columns={"hitrank": self.listofmodelsinstr[idx]}, inplace=True)

                if self.hastheirincomparison :
                    sistergraph = SistersGraph(
                        runpath + str(trainid) + "/analysis/" + str(analysisid) + "/sistergraph.gml")
            else:

                if trainid[-1]=="-":
                    df_ = gethitrankdfforfold(trainid, analysisid)
                else:
                    hitrankpath = runpath + str(trainid) + "/analysis/" + str(analysisid) + ("/filteredanalysis/" + str(metafilter) + "/hitrankdf.pkl" if metafilter else "/hitrankdf.pkl")
                    # df[str(idx)]= pd.read_pickle(resultspath+str(trainid)+"/analysis/hitrankdf.pkl")["hitrank"]
                    # df[listofmodelsinstr[idx]] =  pd.read_pickle(runpath+str(trainid)+"/analysis/"+str(analysisid)+"/hitrankdf.pkl")["hitrank"]
                    df_ = pd.read_pickle(hitrankpath)

                df_ = df_[['caseid', 'hitrank'] + ([metafilter] if (metafilter and metafilter not in df.columns) else []) + (["frommodelsuffixed"] if "frommodelsuffixed" in df.columns else [])]
                df_.rename(columns={"hitrank": self.listofmodelsinstr[idx]}, inplace=True)
                df = pd.merge(df, df_, on="caseid", how="left")

        # theirli varsa distancedf'yi al bir kere sonra hep bunu kullan her seferinde oluşturma
        if self.hastheirincomparison :
            self.theirdistancedf = createtheirdistancedf(df.caseid if df is not None else None)

        # theirli olanları ekle
        for idx, (_, *remain) in enumerate([x for x in self.listofmodels if x[0] == "their"]):
            metafilter = remain[0] if remain else None
            hitranks = []

            colname = "(their" + (", " + metafilter + ")" if metafilter else ")")

            if metafilter:
                # unique filtre metalarını çıkar
                if metafilter not in df.columns:
                    # metadf oluştur filtrelemek için şayet filtre sütunu yoksa their olmayanlardan önceden oluşturulmuş olan
                    augmenter = Augmenter(isonline=False, rawpathids=[1000],augid=np.inf)  # their 1000'lik sette var sadece metadf oluştur
                    # sistergraph = augmenter.createsistergraph()
                    metadf = Augmenter.getrawmetadf(augmenter.rawpaths, augmenter.caseidslist,augmenter.problematiccaseids)
                    metatypeuniques = metadf[metafilter].unique()
                else:
                    metatypeuniques = df[metafilter].unique()
                # end

                subhitranks = []
                for metatype in metatypeuniques:
                    holdcaseids = df[df[metafilter] == metatype].caseid if metafilter in df.columns else metadf[
                        metadf[metafilter] == metatype].caseid
                    if len(holdcaseids):
                        subhitrank = pd.DataFrame(columns=["caseid", colname])
                        theirdistancedfsfiltered = self.theirdistancedf.loc[self.theirdistancedf.index.intersection(holdcaseids), self.theirdistancedf.columns.intersection( holdcaseids)]

                        for caseid in holdcaseids:
                            subhitrank.loc[len(subhitrank)] = [caseid, getfirsthitrank(theirdistancedfsfiltered, caseid,sistergraph.getsisterof(caseid))]

                        subhitranks.append(subhitrank)

                df = pd.merge(df, pd.concat(subhitranks, axis=0), on="caseid", how="inner")


            else:
                for _, row in df.iterrows():
                    caseid = row.caseid
                    hitranks.append(getfirsthitrank(self.theirdistancedf, caseid, sistergraph.getsisterof(caseid)))
                df[colname] = pd.Series(hitranks)
        # end

        df = df.dropna()

        if self.pickonlycaseids is not None:
            df = df[df.caseid.isin(self.pickonlyset)]

        if outputfile:
            df.to_pickle(self.outpath + "hitranks.pkl")
            df.to_csv(self.outpath + "hitranks.csv", index=False)

        self.df = df
        return df

    def createhitrankdfvisualsandstats(self):

        # plt.rcParams.update({
        #     'font.size': 16,  # Genel yazı boyutu (varsayılan 10'dur)
        #     'axes.titlesize': 24,  # Grafik başlıkları daha büyük olsun
        #     'axes.labelsize': 16,  # Eksen isimleri (xlabel, ylabel)
        #     'xtick.labelsize': 16,  # X eksenindeki sayılar
        #     'ytick.labelsize': 16,  # Y eksenindeki sayılar
        #     'legend.fontsize': 16,  # Legend yazıları
        # })

        fig_height_per_plot = 2
        total_height = fig_height_per_plot * (len(self.listofmodels) + 1)

        #hist distributionını çıkar
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        fig, axes = plt.subplots(len(self.listofmodels)+1, 1, figsize = (10,total_height))

        #hepsinin yani tüm histlerin üstüste basıldığı yani birlikte göründüğü ilk görseli oluştur sonra da ayrı ayrı hepsi alt alta
        axes[0].set_title("first hit rank histogram")
        bins = np.linspace(0, self.df[self.listofmodelsinstr].values.max(), 100)
        for idx,x in enumerate(self.listofmodelsinstr):
            axes[0].hist(self.df[str(x)], bins=bins,alpha=1/len(self.listofmodels), label=x, color=colors[idx])
            axes[1+idx].hist(self.df[str(x)], bins=bins,alpha=1/len(self.listofmodels), color=colors[idx])
        axes[0].legend()

        #ylim ve xlimleri eşitle hepsinde ilk görselden aldıkların yap hepsini
        y_min, y_max = axes[0].get_ylim()
        x_min, x_max = axes[0].get_xlim()

        # ####YAYIN İÇİN DÜZENLEME
        # # tail'ler çok görünmesin diye y limitini kısıtla güncelle yayın için
        # x_min, x_max = 0, 100
        # axes[0].set_ylim(y_min, y_max)
        # axes[0].set_xlim(x_min, x_max)
        # ##DÜZENLEME BİTTİ

        for idx in range(len(self.listofmodels)):
            axes[idx+1].set_ylim(y_min, y_max)
            axes[idx + 1].set_xlim(x_min, x_max)
        #end
        plt.tight_layout()
        plt.savefig(self.outpath+"hitrankdist.png",dpi=500)
        plt.clf()
        plt.cla()
        #end

        #istatistikleri oluştur
        statsstr = getstatsstr(self.df,self.listofmodelsinstr)
        with open(self.outpath + "stats.txt", "w") as file: file.write(statsstr)



    def createdistancematrixanalysis(self):

        correlationdf = pd.DataFrame(columns=["modela","modelb","mantel_corr","mantel_p","n"])

        for modela, modelb in list(combinations(self.listofmodels, 2)):

            distancea = self.theirdistancedf if modela[0]=="their" else pd.read_pickle("../results/" + str(modela[0]) + "/analysis/" + str(modela[1])+"/distancematrix.pkl")
            distanceb = self.theirdistancedf if modelb[0] == "their" else pd.read_pickle("../results/" + str(modelb[0]) + "/analysis/" + str(modelb[1]) + "/distancematrix.pkl")

            distancea = distancea.loc[distancea.index.intersection(self.df.caseid), distancea.columns.intersection(self.df.caseid)]
            distanceb = distanceb.loc[distanceb.index.intersection(self.df.caseid), distanceb.columns.intersection(self.df.caseid)]

            #aynı sırada olması lazım column ve row indexlerin
            distancea = distancea.loc[self.df.caseid, self.df.caseid]
            distanceb = distanceb.loc[self.df.caseid, self.df.caseid]

            # görsel olarak bas distance matrixleri direkt
            plt.clf()  # figür içeriğini temizler
            plt.cla()  # axes içeriğini temizler
            distance2seea = distancea.copy(deep=True)
            sns.heatmap(distance2seea, cmap="viridis", square=True)
            plt.savefig(self.distancepath+str(modela)+".png")
            plt.clf()  # figür içeriğini temizler
            plt.cla()  # axes içeriğini temizler
            distance2seeb = distanceb.copy(deep=True)
            sns.heatmap(distance2seeb, cmap="viridis", square=True)
            plt.savefig(self.distancepath+str(modelb)+".png")
            plt.clf()  # figür içeriğini temizler
            plt.cla()  # axes içeriğini temizler
            #end

            #their olanın diagonali 0 gelmiyor her zaman zoraki 0 yap
            np.fill_diagonal(distancea.values, 0)
            np.fill_diagonal(distanceb.values, 0)

            distancea = DistanceMatrix(distancea.values.astype(np.float32), ids=distancea.index.tolist())
            distanceb = DistanceMatrix(distanceb.values.astype(np.float32), ids=distanceb.index.tolist())

            corr, p_value, n = mantel(distancea, distanceb, method='pearson', permutations=999)

            correlationdf.loc[len(correlationdf)] = [modela,modelb,corr,p_value,n]





        correlationdf.to_pickle(self.outpath+"correlationdf.pkl")
        correlationdf.to_csv(self.outpath + "correlationdf.csv",index=False)

def createtheirdistancedf(allcaseids=None):

    selfpath = os.path.dirname(os.path.abspath(__file__))

    theirdistancedf = pd.read_csv(os.path.join(selfpath,"..","..","dataset_offline","raw","1000_merged_results.csv"), delimiter=':', header=None, names=["sis1", "sis2", "prob", "rest"])
    theirdistancedf.drop(["rest"], inplace=True, axis=1)

    if allcaseids is not None: theirdistancedf = theirdistancedf[theirdistancedf["sis1"].isin(allcaseids) & theirdistancedf["sis2"].isin(allcaseids)]

    # sis1 sis2 için a,b ile a,b ve b,a aynı. aynı olanların ilkini al aşağıda
    # Her satırda sis1 ve sis2'yi sıralı bir şekilde birleştirmek için numpy kullanımı
    pairs = np.sort(theirdistancedf[["sis1", "sis2"]].values, axis=1)
    # Benzersiz çiftleri bul
    unique_mask = ~pd.DataFrame(pairs).duplicated(keep="first")
    # Benzersiz olan satırları filtrele
    theirdistancedf = theirdistancedf[unique_mask.values].reset_index(drop=True)
    # end

    theirdistancedf.reset_index(drop=True, inplace=True)

    # Pivot table ile mesafe matrisi oluşturma
    theirdistancedf = theirdistancedf.pivot_table(index="sis1", columns="sis2", values="prob")
    # Simetrik hale getirme: NaN olan hücreleri doldurma
    theirdistancedf = theirdistancedf.combine_first(theirdistancedf.T)
    # (1 - probability) dönüşümü ile probabilityi distanceye çevir
    theirdistancedf = theirdistancedf.where(theirdistancedf.isna(), 1 - theirdistancedf)

    return theirdistancedf

