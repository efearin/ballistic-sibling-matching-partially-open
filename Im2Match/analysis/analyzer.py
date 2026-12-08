import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances
import pandas as pd
import multiprocessing
import shutil
import cv2
import matplotlib.colors as mcolors
from pathlib import Path
from typing import List, Union
import numpy as np

from Im2Match.train.utils.saveobj import *
from Im2Match.usetrainedmodel.externalusemodel import Im2Embedding
from Im2Match.usetrainedmodel.externalusedataloader import DataLoader
from Im2Match.train.loss import Loss
from Im2Match.train.utils.saveobj import *
from .utils import *
from Im2Match.preprocess.sisters import SistersGraph
from Im2Match.train.folder import createfolder
from Im2Match.analysis.utils import getstatsstr, getrankanddistincol
from sklearn.metrics import roc_curve, auc
from scipy.ndimage import gaussian_filter

#TODO: compares oluştururken modelin gördüğü size'da mı basıyoruz yoksa orjinal sizeda mı görseller resize edilmeden yani onu kontrol et!!

class Analyzer:
    def __init__(self, **kwargs):
        """
        analyzeon: tuple olacak
        Args:
            **kwargs:
        """
        #independent controllables
        self.istest = kwargs.get("istest", True)
        self.trainid = kwargs.get("trainid", 99999 if self.istest else None)
        self.isfold = kwargs.get("isfold", None)
        # getrankson ile analyseon farkı şu mesela getrankson test sisters ise onların ranklerini kendi içinde hesaplıyor
        # mesela tests caseid sayısı 20 ise max rank 20 olacak yani
        # ama train val test hepsini alırsan zaten var olanların yerleri bellilerin arasında da rankinge bakıosun
        # özellikle küçükse test setin bunu böyle yapmak daha mantıklı
        # test settekilerin rankingi böylece 40 70 filan çıkabilir
        # analyseon'da ise bu ranking hesapladıklarının hangilerini kale alıcaksın var
        # mesela burada testi seçebilirsin işte kalanlarını sallayıp
        self.rankingson = kwargs.get("rankingson", [("trainid", self.trainid, y) for y in
                                                    ["trainsisters.pkl", "valsisters.pkl",
                                                     "testsisters.pkl"]])  # bu işin defaultu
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

        #for histograms
        self.widthofhitrankbins = 2
        self.nomofbins=100
        self.ymaxlim=50
        #end
        #for distancematris figure
        self.figsizelenmultip =0.4
        #end
        #for caseidstrings
        self.numofline=3
        #end

        #dependent ones

        self.im2embeddingmodel = Im2Embedding(trainid=self.trainid,isfold=self.isfold)
        self.dataloader = DataLoader(trainid=self.trainid, isfold=self.isfold)
        self.loss_fn = Loss(self.im2embeddingmodel.conf.loss)

        #TODO: Buradasın şu aşağıdaki satırlar DataLoader içine girmeli
        imchannelsraw = self.im2embeddingmodel.conf.dataset.useonlychannels
        # None ise imchannelsraw augmentationdan gelenlerin hepsi kullanılıyor channel olarak
        if  imchannelsraw is None :  imchannelsraw = self.im2embeddingmodel.conf.augmentationbaseconfig.inpfiletypes #channelcompares görselleri kullancak bunu figür oluştururken
        self.imchannels=[]
        for x in imchannelsraw:
            if x=="pq.tiff":self.imchannels+=["p","q"]
            else:self.imchannels+=[x[:-5]]
        #self.dataloader = DataLoader(self.im2embeddingmodel.conf.basedonaugmentation, self.im2embeddingmodel.conf.dataset)

        #pathler
        self.selfpath = Path(__file__).resolve().parent
        self.trainpath = self.selfpath.parent.parent / "results" / str(self.trainid)
        self.sourcebasepath = self.trainpath / str(self.isfold) if self.isfold else self.trainpath
        self.analysispath = self.sourcebasepath / "analysis" / str(self.analysisid)
        self.baseaugpath = 5



    def __call__(self):
        self.createanalysisfolder()
        self.createembeddingsdf()
        self.createdistancematrixandrankings()
        self.prepareforspotanalysisui()
        #self.dospotanalysis()
        #self.createbootstrap_ci_stats()
        #self.create_cmc_stats()
        # self.createrocauc() # önerilmez bunu yapmak triplet ve contrastive lossta keza sabit bir mesafede decision boundry oluşturmaz yapısı gereği amacı o değil klasik embedded temelli olmayan modeller için işlevsel
        # self.createchannelimportanceanalysis()
        # self.createvisualofdistancematrix()
        # self.createcompareandhist()
        return self.analysispath

    @staticmethod
    def overlay_heatmap_on_image(
            heatmap: np.ndarray,
            img: np.ndarray,
            max_alpha: float = 0.6,
            smooth: bool = True,
            as_uint8: bool = True,
    ) -> np.ndarray:
        """Parametreler:

            heatmap: (H_hm, W_hm) boyutunda mesafe değişim matrisi (küçük/downscaled
            olabilir)
            img: (1, C, H, W), (C, H, W) veya (H, W) boyutunda orijinal/hedef görsel
            max_alpha: Isı haritasının en belirgin noktalardaki maksimum opaklığı
            (0.0 - 1.0)
            smooth: True ise pikseller arası yumuşak geçiş (bilinear), False ise
            keskin dama/yama sınırları (nearest)
            as_uint8: True ise [0, 255] uint8 RGB array döner, False ise [0.0, 1.0]
            float32 döner

        Dönüş:
            blended_img: (H_target, W_target, 3) boyutunda birleştirilmiş RGB görsel
        """
        # 1. Görseli tek kanala (H_target, W_target) indirgeme
        im_arr = np.asarray(img).squeeze()
        if im_arr.ndim == 3:
            # (C, H, W) ise kanalların ortalamasını al
            im_gray = im_arr.mean(axis=0)
        elif im_arr.ndim == 2:
            im_gray = im_arr
        else:
            raise ValueError(
                f"Beklenmeyen görsel boyutu: {img.shape}. (H, W) veya (C, H, W) olmalıdır."
            )

        H_target, W_target = im_gray.shape

        # Görseli [0, 1] aralığına normalize et ve 3 kanallı RGB taban oluştur
        im_norm = (im_gray - im_gray.min()) / (
                im_gray.max() - im_gray.min() + 1e-9
        )
        base_rgb = np.repeat(im_norm[..., np.newaxis], 3, axis=-1)

        # 2. Isı haritasını hedef görsel boyutuna büyütme (Enlarge / Resize)
        H_hm, W_hm = heatmap.shape
        if (H_hm, W_hm) != (H_target, W_target):
            interp = cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST
            # cv2.resize (width, height) yani (W, H) bekler
            heatmap_resized = cv2.resize(
                heatmap.astype(np.float32), (W_target, H_target), interpolation=interp
            )
        else:
            heatmap_resized = heatmap

        # 3. Sıfır merkezli simetrik colormap oluşturma (Negatif: Kırmızı, Pozitif: Mavi)
        max_abs = np.max(np.abs(heatmap_resized))
        if max_abs == 0:
            max_abs = 1e-9

        norm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)
        cmap = plt.get_cmap("bwr_r")

        # RGBA renk haritası: shape (H, W, 4), değerler [0, 1]
        colored_heatmap = cmap(norm(heatmap_resized))
        heatmap_rgb = colored_heatmap[..., :3]

        # 4. Dinamik Şeffaflık (Alpha) ve Alfa Harmanlama (Alpha Blending)
        # Değişimin olmadığı (0) yerler tamamen şeffaf kalır, orijinal dokuyu bozmaz
        alpha = (
                (np.abs(heatmap_resized) / max_abs) * max_alpha
        )[..., np.newaxis]

        # Blending denklemi: (1 - α) * Base + α * Overlay
        blended = (1.0 - alpha) * base_rgb + alpha * heatmap_rgb

        if as_uint8:
            return (np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8)
        return np.clip(blended, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def generate_occlusion_patches(img_array: np.ndarray, n_y: int = 30, n_x: int = 30) -> pd.DataFrame:
        """
        Parametreler:
            img_array: (1, C, H, W) boyutunda numpy array
            n_y: Y eksenindeki parça sayısı (satır)
            n_x: X eksenindeki parça sayısı (sütun)

        Dönüş:
            pd.DataFrame: ['patchcenter', 'patch', 'im'] sütunlarını içeren DataFrame (1 tabanlı indeks)
        """
        _, C, H, W = img_array.shape

        # Y ve X için sınır piksellerini eşit parçalara böl
        # Boyutlar tam bölünmese bile piksellerin dışarı taşmaması için round ile sınır belirlenir
        y_edges = np.round(np.linspace(0, H, n_y + 1)).astype(int)
        x_edges = np.round(np.linspace(0, W, n_x + 1)).astype(int)

        # Blur parametresi: Patch boyutuna adaptif sigma
        # Tipik bir yama boyutunun ~1/3'ü civarı sigma, o alandaki dokuyu tamamen bastırır
        avg_patch_h = H / n_y
        avg_patch_w = W / n_x
        sigma_y = max(1.0, avg_patch_h / 3.0)
        sigma_x = max(1.0, avg_patch_w / 3.0)

        # 1. Tüm görselin önceden blurlanmış bir kopyasını al (döngü içinde 900 kez filtre çalıştırmamak için)
        # sigma: batch=0, channel=0, Y=sigma_y, X=sigma_x
        blurred_base = gaussian_filter(img_array, sigma=(0, 0, sigma_y, sigma_x))

        records = []

        for r in range(n_y):
            y_start, y_end = y_edges[r], y_edges[r + 1]
            center_y = int((y_start + y_end) // 2)

            for c in range(n_x):
                x_start, x_end = x_edges[c], x_edges[c + 1]
                center_x = int((x_start + x_end) // 2)

                # Orijinal görselin kopyasını oluştur ve sadece ilgili yamayı blurla değiştir
                occluded_img = img_array.copy()
                occluded_img[:, :, y_start:y_end, x_start:x_end] = blurred_base[:, :, y_start:y_end, x_start:x_end]

                records.append({
                    'patchcenter': [center_y, center_x],
                    'patch': [r, c],
                    'im': occluded_img
                })

        df = pd.DataFrame(records)

        return df

    def prepareforspotanalysisui(self):
        # Ayarlar
        xynumofpatch = 4 if self.istest else 8
        bestranklowerlimit = 3 if self.istest else 5  # sadece hitranki bu dahil buraya kadar olanları alıyor mesela bu 1 ise sadece hitranki 1 olanları alıyor bir de en kötü yüzdelik dilimi alıyor spot analiz yapmak için ayrı ayrı
        crowdn = 2 if self.istest else 10 #kaç etrafındaki alınacak sister dışındaki
        # ilk int closest otherlardan kaçına bakıp mean alacağı, ikincisi de yüzde kaçta keseceği mesela 10 ise en kalabalık alanı mesafelerin %10unda olan yer olarak al şeklinde
        includedistancechangeagainstclosestother = True
        worstpercentinranking = 10 if self.istest else 10 #rankinglerin en kötü %10'unu dahil et hitrank 1 olanların yanına bir de
        ####

        analyseonhitrankdf = self.rankingsonhitrankdf[self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)]
        analyseondistancedf = self.rankingsondistancedf.loc[self.analyseoncaseids, self.analyseoncaseids]

        #GET WORST RANK UPPER LİMİT
        worstrankupperlimit = int(np.percentile(np.concatenate(analyseonhitrankdf['sisterranks'].to_numpy()), 100-worstpercentinranking))

        #OUTPUT CONF FILE
        locs = locals()[x]
        conf = {x: locs for x in ["xynumofpatch","bestranklowerlimit","crowdn","includedistancechangeagainstclosestother","worstpercentinranking","worstrankupperlimit"]}
        saveobj(conf ,self.spotpath / "conf.conf")
        with open(self.spotpath/"conf.txt", "w", encoding="utf-8") as dosya:dosya.write(f"{conf}")

        #boş df oluştur
        cols = ["caseid", "sister", "rank", "reverserank", "aroundothers", "reversearoundothers"]
        df = pd.DataFrame(columns=cols)

        # GET ALL
        for _, row in analyseonhitrankdf.iterrows():
            caseid = row.caseid

            #alt üst limitin dışındaysa rankte devam et
            if all(bestranklowerlimit < x < worstrankupperlimit for x in row.sisterranks): continue

            #aralıkltaysa best mi worst mu karar ver ekle
            for sister, rank in getallsistersandranks(self.rankingsondistancedf, self.rankingsonsistergraph,caseid):

                #DF yi ekle
                reverserank = rankofcasetosister(self.rankingsondistancedf, self.rankingsonsistergraph, sister,caseid)
                aroundothers = getclosestn(self.rankingsondistancedf, caseid, crowdn,onlyother=True,sistergraph=self.rankingsonsistergraph)
                reversearoundothers = getclosestn(self.rankingsondistancedf, sister, crowdn, onlyother=True,sistergraph=self.rankingsonsistergraph)
                df.loc[len(df)] = [caseid,sister,rank,reverserank,aroundothers,reversearoundothers]

        df.to_csv(self.spotpath / "df.csv",index=False)
        df.to_pickle(self.spotpath / "df.pkl")

        #aşağıda reverseleri de oluşturuyoruz tersi de olanları sil direkt heatmapte duplicate oluşturmasın
        mask = ~pd.DataFrame(np.sort(df[["caseid","sister"]].to_numpy(), axis=1)).duplicated(keep="first")
        toheatmap = df[mask]

        #heatmapleri oluştur
        for _,row in toheatmap.iterrows():
            caseid, sister = row.caseid, row.sister
            heatmapsister, imsister, embedsclosedsister = self.get_heatmap_im_embedsclosed(caseid, sister,xynumofpatch=xynumofpatch,useclosestother=includedistancechangeagainstclosestother)
            embedsclosedsister.to_pickle( self.spotpath / (caseid + " " + sister + ".pkl"))
            embedsclosedsister.to_csv( self.spotpath / (caseid + " " + sister + ".csv"))
            np.save(self.spotpath / (caseid + " " + sister + ".npy"), heatmapsister )

            #Reverseleri de oluştur
            heatmapcaseid, imcaseid, embedsclosedcaseid = self.get_heatmap_im_embedsclosed(caseid, sister,xynumofpatch=xynumofpatch, reverse = True, useclosestother=includedistancechangeagainstclosestother)
            embedsclosedcaseid.to_pickle( self.spotpath / (sister + " " + caseid + ".pkl"))
            embedsclosedcaseid.to_csv( self.spotpath / (sister + " " + caseid + ".csv"))
            np.save(self.spotpath / (sister + " " + caseid + ".npy"), heatmapcaseid)


    def dospotanalysis(self):
        # Ayarlar
        xynumofpatch = 16
        overlaymaxalpha = 0.7
        bestranklowerlimit = 2  # sadece hitranki bu dahil buraya kadar olanları alıyor mesela bu 1 ise sadece hitranki 1 olanları alıyor bir de en kötü yüzdelik dilimi alıyor spot analiz yapmak için ayrı ayrı
        symmetricalranksonly = True #true ise caseid sorgulandığında sisterı 1de gelen durumu direkt almıyoruz sister sorgulandığında da caseid ranki 1'de geleni alıyoruz
        includedistancechangeagainstclosestother = True #False ise sadece sisterpatchleri mesela kapatıldığında caseidden uzaklaşıp yakınlaşıyor muya bakıyorken True ise (closestothera oln mesafe - caseidye olan mesafe) değeri nasıl değişiyora bakıyoruz
        selectdensearea = (2,50) #None ise etrafı kalabalık alanlara bakmıyor (numofclosestotherstocheck, crowdestpercentile) ise etrafı kalabalık olan alanları işleme katıyor sadece, ilk int closest otherlardan kaçına bakıp mean alacağı, ikincisi de yüzde kaçta keseceği mesela 10 ise en kalabalık alanı mesafelerin %10unda olan yer olarak al şeklinde
        worstpercentinranking = 10 #rankinglerin en kötü %10'unu dahil et hitrank 1 olanların yanına bir de
        addreverseheatmap = True # False ise caseid dorgulamasında sisterını rank 1'de getirmiş mesela sisterın sadece bölgesel kapamasını yapıp heatmap oluşturuyor, True ise caseidnin de kapamasını yapıp sisterdan uzaklaşmasına göre oluşturuyor

        ###
        with open(self.spotpath/"readme.txt", "w", encoding="utf-8") as dosya:
            dosya.write(f"sadece analyseon içindeki hitranki {bestranklowerlimit} ve daha küçük olan eşleşmeleri iyi olarak ve rankingi en kötü yüzde {worstpercentinranking} gelenleri yapıyor bu.\n"
                        f"bir de sorgusu yapılan görsellerin isimlendirmesinde ilk sırada olan, ikinci olan kardesi. Asıl olan yani ilk sıradaki isimli sabit tutuluyor kardeşinin noktaları kapatılıyor. sorgusu yapılanın değil aman dikkat\n"
                        f"oluşturulan görsellerde de soldan sağa caseid, sister, sisters heatmap şeklinde. addreverseheatmap true ise caseidsistermap geliyor bu 3lünün en soluna\n"
                        f"mavi renkteki alanlar o alan kapatılınca sister caseid olandan uzaklaşmış demek, kırmızı olan alanlarda ise sisterda o alanlar kapatıldığında caseidye yakınlaşmaış\n"
                        f""
                        f"bestranklowerlimit = 1  # sadece hitranki bu dahil buraya kadar olanları alıyor mesela bu 1 ise sadece hitranki 1 olanları alıyor bir de en kötü yüzdelik dilimi alıyor spot analiz yapmak için ayrı ayrı\n"
                        f"symmetricalranksonly = True #true ise caseid sorgulandığında sisterı 1de gelen durumu direkt almıyoruz sister sorgulandığında da caseid ranki 1'de geleni alıyoruz\n"
                        f"includedistancechangeagainstclosestother = d distance fonksitonu olsun p patch edilecek olan asıl (sister), h hold edilen (caseid), pd (p nin bir patchi kapatılmış hali patched yani) olsun\n"
                        f"False ise bu değer d(pd,c)-d(p,c) hesapalnıyor \n"
                        f"True ise [d(pd,h)-d(pd-c)]-[d(p,h),d(p,c)] hesaplanıyor\n"
                        f"patched edilince uzaklaşan değer pozitif yani kötüye gidenler pozitif model oralara demek ki bakıyor diyoruz.\n"
                        f"worstpercentinranking = 10 #rankinglerin en kötü %10'unu dahil et hitrank 1 olanların yanına bir de\n"
                        f"addreverseheatmap = True # False ise caseid dorgulamasında sisterını rank 1'de getirmiş mesela sisterın sadece bölgesel kapamasını yapıp heatmap oluşturuyor, True ise caseidnin de kapamasını yapıp sisterdan uzaklaşmasına göre oluşturuyor")



        analyseonhitrankdf = self.rankingsonhitrankdf[self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)]
        analyseondistancedf = self.rankingsondistancedf.loc[self.analyseoncaseids, self.analyseoncaseids]

        #GET WORST RANK UPPER LİMİT
        worstrankupperlimit = int(np.percentile(np.concatenate(analyseonhitrankdf['sisterranks'].to_numpy()), 100-worstpercentinranking))

        #FİLTER CROWDED AREAS

        incrowd =[]
        if selectdensearea is not None:
            maxdistanceofcrowd = None
            crowdedistancedf = pd.DataFrame(columns=["caseid", "meandist"])

            closestn, densepercentile = selectdensearea
            if closestn < 1:
                raise ValueError("selectdensearea içindeki n en az 1 olmalı.")
            if not 0 <= densepercentile <= 100:
                raise ValueError("selectdensearea yüzdesi 0 ile 100 arasında olmalı.")

            records = []
            for caseid in analyseondistancedf.columns:
                nearest_distances = (
                    analyseondistancedf[caseid]
                    .drop(index=caseid)
                    .nsmallest(closestn)
                )
                if not nearest_distances.empty:
                    records.append({
                        "caseid": caseid,
                        "meandist": nearest_distances.mean(),
                    })

            crowdedistancedf = pd.DataFrame(records, columns=["caseid", "meandist"])
            if crowdedistancedf.empty:
                raise ValueError("Yoğun alan filtresi için hesaplanabilir mesafe bulunamadı.")

            crowdedistancedf.to_csv(self.spotpath / "crowddistdf.csv", index=False)
            crowdedistancedf.to_pickle(self.spotpath / "crowddistdf.pkl")

            maxdistanceofcrowd = np.percentile(
                crowdedistancedf["meandist"],
                densepercentile,
            )

            with open(self.spotpath / "readme.txt", "w", encoding="utf-8") as dosya:
                dosya.write(f"maxdistanceofcrowd: {maxdistanceofcrowd}")

            incrowd = crowdedistancedf.loc[
                crowdedistancedf["meandist"] < maxdistanceofcrowd, "caseid"
            ].tolist()
        ##################


        # GET BEST AND WORST COUPLES IN RANKİNG
        bests=[]
        worsts=[]
        for _, row in analyseonhitrankdf.iterrows():
            if all(bestranklowerlimit < x < worstrankupperlimit for x in row.sisterranks): continue
            for sister, rank in getallsistersandranks(self.rankingsondistancedf, self.rankingsonsistergraph, row.caseid):
                if rank <= bestranklowerlimit:
                    if symmetricalranksonly:
                        for sisterofsister, rankofsisterofsister in getallsistersandranks(self.rankingsondistancedf, self.rankingsonsistergraph, sister):
                            if rankofsisterofsister<= bestranklowerlimit:
                                bests.append((row.caseid, sister))
                    else:
                        bests.append((row.caseid, sister))
                elif rank >= worstrankupperlimit:
                    if symmetricalranksonly:
                        for sisterofsister, rankofsisterofsister in getallsistersandranks(self.rankingsondistancedf, self.rankingsonsistergraph, sister):
                            if rankofsisterofsister >= bestranklowerlimit:
                                bests.append((row.caseid, sister))
                    else:
                        worsts.append((row.caseid, sister))
        ###########


        ###OUTPUT BESTS AND WORSTS
        for casesisterlist, isbests in [(bests, 1), (worsts, 0)]:
            for caseid, sister in casesisterlist:

                heatmapsister, imsister, embedsclosedsister = self.get_heatmap_im_embedsclosed(caseid,sister,xynumofpatch=xynumofpatch)

                embedsclosedsister.to_pickle( (self.spotbestspath if isbests else self.spotworstspath ) / (caseid + " " + sister + ".pkl"))
                embedsclosedsister.to_csv( (self.spotbestspath if isbests else self.spotworstspath ) / (caseid + " " + sister + ".csv"))

                # 6. FONKSİYONU ÇAĞIRMA (Overlay)
                # Not: Elinde orijinal yüksek çözünürlüklü görsel varsa 'im' yerine doğrudan onu verebilirsin
                blended_rgb_sister = self.overlay_heatmap_on_image(
                    heatmap=heatmapsister,
                    img=imsister,  # veya varsa im_high_res
                    max_alpha=overlaymaxalpha,
                    smooth=True,  # Geçişler yumuşak olsun (dama çizgisi kalsın istersen False yap)
                    as_uint8=True,  # [0, 255] uint8 RGB döner
                )

                np.save( (self.spotbestsheatmappath if isbests else self.spotworstsheatmappath ) / (caseid+" "+sister+".npy") ,heatmapsister)
                #plt.imsave( (self.spotbestsoverlaypath if isbests else self.spotworstsoverlaypath) / (caseid+" "+sister+".png"), blended_rgb_sister)

                # sister image'ı oluştur nparray olarak ama buna gerek yok dataloaderdan çekmeye get_heatmap_im_embedsclosed imsister olarak dönüyor zaten
                #sisterim, _ = self.dataloader([sister])
                #sisterim = sisterim.im.item()
                #sisterim = np.asarray(sisterim).squeeze()
                sisterim = np.asarray(imsister).squeeze()
                if sisterim.shape[0] > 3: sisterim = sisterim[:3]
                elif sisterim.shape[0] < 3:sisterim = np.pad(sisterim, ((0, 3 - sisterim.shape[0]), (0, 0), (0, 0)), mode='edge')
                sisterim = sisterim.transpose(1, 2, 0)
                sisterim = (sisterim*255).astype(np.uint8)

                if addreverseheatmap:
                    heatmapcaseid, imcaseid, embedsclosedcaseid = self.get_heatmap_im_embedsclosed(caseid, sister, xynumofpatch=xynumofpatch, reverse=True)

                    embedsclosedcaseid.to_pickle(
                        (self.spotbestspath if isbests else self.spotworstspath) / (caseid + " " + sister + " reverse.pkl"))
                    embedsclosedcaseid.to_csv(
                        (self.spotbestspath if isbests else self.spotworstspath) / (caseid + " " + sister + " reverse.csv"))

                    # 6. FONKSİYONU ÇAĞIRMA (Overlay)
                    # Not: Elinde orijinal yüksek çözünürlüklü görsel varsa 'im' yerine doğrudan onu verebilirsin
                    blended_rgb_caseid = self.overlay_heatmap_on_image(
                        heatmap=heatmapcaseid,
                        img=imcaseid,  # veya varsa im_high_res
                        max_alpha=overlaymaxalpha,
                        smooth=True,  # Geçişler yumuşak olsun (dama çizgisi kalsın istersen False yap)
                        as_uint8=True,  # [0, 255] uint8 RGB döner
                    )

                    #caseid image'ı oluştur nparray olarak
                    caseim = np.asarray(imcaseid).squeeze()
                    if caseim.shape[0]>3: caseim = caseim[:3]
                    elif caseim.shape[0] < 3:caseim = np.pad(caseim, ((0, 3 - caseim.shape[0]), (0, 0), (0, 0)), mode='edge')
                    caseim = caseim.transpose(1, 2, 0)
                    caseim = (caseim*255).astype(np.uint8)

                    #self.get_paired_occlusion_heatmaps(embedsclosedcaseid,embedsclosedsister)

                else:

                    #caseid image'ı oluştur nparray olarak
                    caseim, _ = self.dataloader([caseid])
                    caseim = caseim.im.item()
                    caseim = np.asarray(caseim).squeeze()
                    if caseim.shape[0]>3: caseim = caseim[:3]
                    elif caseim.shape[0] < 3:caseim = np.pad(caseim, ((0, 3 - caseim.shape[0]), (0, 0), (0, 0)), mode='edge')
                    caseim = caseim.transpose(1, 2, 0)
                    caseim = (caseim*255).astype(np.uint8)



                #print(f"caseim shape {caseim.shape}, sisterim shape {sisterim.shape}, sisterim heatmap shape {blended_rgb_sister.shape}")
                comp = np.hstack( ([blended_rgb_caseid] if addreverseheatmap else []) + [caseim, sisterim, blended_rgb_sister])
                plt.imsave( (self.spotbestsoverlaypath if isbests else self.spotworstsoverlaypath) / (caseid+" "+sister+" comp.png"), comp)

    def get_paired_occlusion_heatmaps(self,embedsclosedcaseid, embedsclosedsister):
        """
        İki görseldeki yamalar aynı anda kapatılmış gibi, kapalı embeddinglerin
        tüm çapraz mesafelerini hesaplar.

        Dönüşte closest ve farthest senaryoları bulunur. Her senaryo hem caseid
        hem sister görseli için, orijinal görüntü üzerine bindirilebilecek bir
        heatmap ve en iyi/en kötü yama çiftinin bilgilerini içerir.
        """
        required_columns = {"embedding", "patch"}
        for name, df in (
                ("embedsclosedsister", embedsclosedsister),
                ("embedsclosedcaseid", embedsclosedcaseid),
        ):
            missing = required_columns.difference(df.columns)
            if missing:
                raise ValueError(f"{name} içinde gerekli sütunlar yok: {sorted(missing)}")
            if df.empty:
                raise ValueError(f"{name} boş; eşlenik heatmap üretilemiyor.")

        def get_embeddings(df, name):
            embeddings = np.stack([
                np.asarray(embedding, dtype=np.float64).reshape(-1)
                for embedding in df["embedding"]
            ])
            if not np.isfinite(embeddings).all():
                raise ValueError(f"{name} embeddingleri sonlu olmayan değer içeriyor.")
            return embeddings

        def get_patch_coordinates(df, name):
            coordinates = [
                tuple(int(value) for value in patch)
                for patch in df["patch"]
            ]
            if any(len(patch) != 2 for patch in coordinates):
                raise ValueError(f"{name} içindeki patch değerleri (satır, sütun) olmalı.")
            if len(set(coordinates)) != len(coordinates):
                raise ValueError(f"{name} içinde yinelenen patch koordinatları var.")
            if any(row < 0 or col < 0 for row, col in coordinates):
                raise ValueError(f"{name} patch koordinatları negatif olamaz.")
            return coordinates

        sister_embeddings = get_embeddings(embedsclosedsister, "embedsclosedsister")
        caseid_embeddings = get_embeddings(embedsclosedcaseid, "embedsclosedcaseid")
        sister_patches = get_patch_coordinates(embedsclosedsister, "embedsclosedsister")
        caseid_patches = get_patch_coordinates(embedsclosedcaseid, "embedsclosedcaseid")

        if sister_embeddings.shape[1] != caseid_embeddings.shape[1]:
            raise ValueError("Caseid ve sister embedding boyutları eşleşmiyor.")

        distance_name = str(self.im2embeddingmodel.conf.loss.distance).lower()
        if distance_name in ("l2", "euclidean"):
            metric = "euclidean"
        elif "cos" in distance_name:
            metric = "cosine"
        else:
            raise ValueError(f"Bilinmeyen mesafe metriği: {distance_name}")

        # Satırlar caseid yamaları, sütunlar sister yamalarıdır.
        distances = pairwise_distances(
            caseid_embeddings,
            sister_embeddings,
            metric=metric,
        )

        def make_heatmap(values, patches):
            height = max(row for row, _ in patches) + 1
            width = max(col for _, col in patches) + 1
            heatmap = np.zeros((height, width), dtype=np.float32)
            for (row, col), value in zip(patches, values):
                heatmap[row, col] = value
            return heatmap

        closest_index = np.unravel_index(np.argmin(distances), distances.shape)
        farthest_index = np.unravel_index(np.argmax(distances), distances.shape)

        def make_result(mode, case_values, sister_values, pair_index):
            case_index, sister_index = pair_index
            return {
                "caseid_heatmap": make_heatmap(case_values, caseid_patches),
                "sister_heatmap": make_heatmap(sister_values, sister_patches),
                "distance": float(distances[case_index, sister_index]),
                "caseid_patch": caseid_patches[case_index],
                "sister_patch": sister_patches[sister_index],
            }

        return {
            "closest": make_result(
                "closest",
                distances.min(axis=1),
                distances.min(axis=0),
                closest_index,
            ),
            "farthest": make_result(
                "farthest",
                distances.max(axis=1),
                distances.max(axis=0),
                farthest_index,
            ),
        }

    def get_heatmap_im_embedsclosed(self, caseid, sister, xynumofpatch = 30, reverse=False, useclosestother = False ):
        """
        Varsayılan olarak caseid görselinin embeddingini sabit tutar ve sister görselinin
        yamalarını sırayla kapatarak mesafe değişimlerinden heatmap oluşturur.
        Args:
            caseid: Embeddingi varsayılan olarak sabit tutulacak görsel.
            sister: Varsayılan olarak yamaları kapatılacak görsel.
            xynumofpatch: Her eksendeki yama sayısı.
            reverse: True ise sister embeddingini sabit tutar ve caseid görselinin
                yamalarını kapatır.
            useclosestother: False olduğuda d distance fonksiyonu olsun mutlak distance yani l2 norm düşün d(hold,patched)-d(hold,patch)
                            True olduğunda ise closestother'ını kullanacak holdun ve [d(patched,hold)-d(patched-closestother)]-[d(patch,hold)-d(patch,closestother)] olarak hesaplıyor
        Returns:

        """

        # ne sabit tutulacak ne patchlenecek ona karar ver
        if reverse:
            hold, patch = sister, caseid
        else:
            hold, patch = caseid, sister
        #####

        #closest other ile mesafe hesaplanacaksa closest otherını çek hold edilenin
        if useclosestother: closestother=getclosestn(self.rankingsondistancedf,hold,n=1,onlyother=True,sistergraph=self.rankingsonsistergraph)[0]

        #mesafe metriğini al
        #metric = str(self.im2embeddingmodel.conf.loss.distance).lower()

        #########

        # 1. Görselleri ve Embedding'leri Yükle
        patchim, patchmeta = self.dataloader([patch])
        # patchembed = self.im2embeddingmodel(patchim, patchmeta )
        patchembed = self.rankingsonembeddingsdf[self.rankingsonembeddingsdf.caseid == patch].embedding.item()

        patchim = patchim.im[0]
        if patchim.ndim == 3:
            patchim = patchim[np.newaxis, ...]

        # holdim, holdmeta = self.dataloader([hold])
        # holdembed = self.im2embeddingmodel(holdim, holdmeta)
        holdembed = self.rankingsonembeddingsdf[self.rankingsonembeddingsdf.caseid == hold].embedding.item()

        if useclosestother : closestotherembed = self.rankingsonembeddingsdf[self.rankingsonembeddingsdf.caseid == closestother].embedding.item()

        # 2. Yamaları Kapat ve Embedding Çıkar
        imclosed = self.generate_occlusion_patches(
            patchim, n_y=xynumofpatch, n_x=xynumofpatch
        )
        if patchmeta is not None:
            patchmeta = pd.concat([patchmeta.iloc[0:1]] * len(imclosed), ignore_index=True)
            patchmeta.caseid = list(range(len(patchmeta)))

        imclosed["caseid"] = list(imclosed.index)

        embedsclosed = self.im2embeddingmodel(imclosed, patchmeta)

        # patchcenter ve patch sütunlarını aktar
        embedsclosed[["patchcenter", "patch"]] = imclosed[
            ["patchcenter", "patch"]
        ].values

        # 3. Vektörize Mesafe Hesabı
        # 3. Mesafeleri Hesapla
        closed_vecs = np.stack(embedsclosed["embedding"].values)  # (N, D)
        other_vec = closestotherembed if useclosestother else None

        d_closed_hold, d_closed_other = self.loss_fn.getpairdistance(
            closed_vecs, holdembed, other_vec
        )
        d_patch_hold, d_patch_other = self.loss_fn.getpairdistance(
            patchembed, holdembed, other_vec
        )

        if useclosestother:
            d_closed = d_closed_hold - d_closed_other
            d_patch = (d_patch_hold - d_patch_other).item()
        else:
            d_closed = d_closed_hold
            d_patch = d_patch_hold.item()

        # 4. İSTEDİĞİN SÜTUN: Değişimleri DataFrame'e ekle
        # Pozitif (+) -> Bölge kapandığında mesafe arttı (Kritik/Modelin baktığı alan)
        # Negatif (-) -> Bölge kapandığında mesafe azaldı (Modeli yanıltan/gürültülü alan)
        diff_scores = d_closed - d_patch
        embedsclosed["dist_diff"] = diff_scores

        # 5. Heatmap Matrisini (H, W) Oluştur
        H, W = patchim.shape[-2], patchim.shape[-1]
        heatmap = np.zeros((H, W), dtype=np.float32)

        y_edges = np.round(
            np.linspace(0, H, xynumofpatch + 1)
        ).astype(int)
        x_edges = np.round(
            np.linspace(0, W, xynumofpatch + 1)
        ).astype(int)

        for _, patch_row in embedsclosed.iterrows():
            r, c = patch_row["patch"]
            score = patch_row["dist_diff"]
            heatmap[
                y_edges[r]: y_edges[r + 1],
                x_edges[c]: x_edges[c + 1],
            ] = score


        return heatmap, patchim, embedsclosed





    def createanalysisfolder(self):
        # analysis folderını oluştur
        self.analysispath = createfolder(self.analysispath)
        rankingson_baseconfigs = createfolder(self.analysispath /"rankingson_baseconfigs")
        anayseon_baseconfigs = createfolder(self.analysispath / "analyseon_baseconfigs")
        # end

        # gerekli alt klasörleri oluştur
        self.cnahhelimportancepath = createfolder(self.analysispath / "channelimportance")
        self.cnahhelimportancedistancepath = createfolder(self.cnahhelimportancepath / "distances")
        self.cnahhelimportanceembeddingpath = createfolder(self.cnahhelimportancepath / "embeddings")
        self.histpath = createfolder(self.analysispath / "histograms")
        self.comparepath = createfolder(self.analysispath / "compares")
        self.channelcomparepath = createfolder(self.analysispath / "compareschannels")
        self.cipath = createfolder(self.analysispath / "ci_stats")
        self.spotpath = createfolder(self.analysispath / "spots")
        self.spotheatmaps = createfolder(self.spotpath / "heatmaps")
        self.spotbestspath = createfolder(self.spotpath / "bests")
        self.spotworstspath = createfolder(self.spotpath / "worsts")
        self.spotbestsheatmappath = createfolder(self.spotbestspath / "heatmaps")
        self.spotbestsoverlaypath = createfolder(self.spotbestspath / "overlays")
        self.spotworstsheatmappath = createfolder(self.spotworstspath / "heatmaps")
        self.spotworstsoverlaypath = createfolder(self.spotworstspath / "overlays")
        #end

        # config dosyasını output et
        saveobj(self.independentvars, self.analysispath / "conf.conf")
        with open(self.analysispath / "conf.txt", "w") as file:
            file.write(str(self.independentvars))
        # end

        #create readme file
        with open(self.analysispath / "README.txt", "w") as file: file.write("hitrankdf içindeki hitrank modelin en düşük rank ile bulduğu sisterın ranki, sisterranks ise satırdaki caseid'nin tüm sisterlarının rankleri \n"
                                                                        "sistersrankdist sisterranksin histogramı, hitrank'in histogramı da hitrankdist\n"
                                                                        "distancematrix nxn boyutunda tüm caseidlerin birbirine göre distanceleri. \n"
                                                                             "gerçek sisterlarda a b'nin sisterıysa b de a nın sisterı simetrik olmak zorunda distance matrix mavi kutuları diagonale olarak\n"
                                                                             "ama predlerde durum farklı a'nın en yakınında b var ama b'nin en yakınında c var olabilir ondan kırmızı renkteki predler diagonal simetrik değil distance matrix görselinde\n"
                                                                             "distance matrix predleri yani kırmızı olanlar şu şekilde yapılıyor. column caseid al predleri al sonra o columnda işaretle sonra yan columna geç şeklinde.\n"
                                                                             "şimdi bir rankingson var bir de analyseon var. analyseon rankingsonun alt kümesi olmak zorunda. \n"
                                                                             "mesela rankingson train val test set birlikte ise ve analyseon testset ise test setin rankingleri test setin içinde hesaplanmıyor, tüm evrende hesaplanıyor yani train embeddingi ranking olarak araya girmiş olabilir sister test sette deha büyük rankingli çıkabilir.\n"
                                                                             "spots altındakiler analyseon içindekilerden rank 1 olarak sisterı bulanlar sadece. spots/overlays içindeki görsellerde mavi o nokta görselde kapatıldığında sisterından uzaklaşıyor kırmızı o nokta kapatıldığında sisterına yaklaşıyor demek\n"
                                                                             )

        with open(self.cipath/"readme.txt", "w", encoding="utf-8") as dosya:
            dosya.write("n_iteration (mesela 1000) defa caseid seti içinden tüm caseidlerin sayısı kadar (test set ise mesela test set sayısı kadar) rastgele cese id çekiyor (yine test setin içinden) ve bunların yüzde kaçında ilk withinfirstnpred (mesela 10) predictionda model sisterı bulmuş onu çıkarıyoruz bir de tüm bu set kadar olan caseidlerin hitranklerini hepsinin alıp bunun medyanını çıkarıyoruz\n"
                            "elimizde n_iteration (mesela 1000) uzunluklu iki liste var biri medyan biri yüzde listesi. yüzde listesinin ilk ve son  100-ci_percentilles/2 (mesela 95 ise baş ve son 2.5'luk kısmını) atıyoruz ve kalan kısmın en düşük ve yüksek percenti buluyoruz.\n"
                            "bu bize en kötü %95 confidence ile modelimiz %bilmem kaç ilk withinfirstnpreds (mesela 10)'da buluyor diyor sister'ı diyor.\n"
                            "benzer şekilde elimizde medyan listesi de var. medyan için de en iyi ve kötüleri attığımızda %95 güvenle medyan en kötü şuna düşer diyoruz sister bulmanın.\n"
                            "görsellerdeki orta çizgi tamamının, yani tüm daığılımın mean'i %95 99 flan değil. yani kenarlar atılmamış halde tamamı\n"
                            "statdf içinde de her satır first n pred içinde toplanan değerler. yani her satırdan bir görsel oluşturuluyor aslında hit 'within...png' adında\n\n"
                            "cmc_curve_with_ci ise yüzde 90 güven aralığının ardan hit within first n pred'teki n değerine göre lower ve upper çizgileri. \n"
                            "ortada giden koyu da bu görselde tüm dağılımın mean'i (90 aralığının değil tümünün). yani üstte anlatılan grafik mesela ilk 2 predictionda hit etmesi için oluşturulmuşsa o grafiğin üst grafiği bu grafikte n=2 değerini sanki kesmişiz de gragiğe yandan bakmışıza denk geliyor\n"
                            "üstteki grafiğin üst kısmının orta siyah çizgisi bu grafiğin ortasındaki kalın çizgisi yani, %90 çizgileri de bu grafiğin yukarıda ve aşağıda iz halınde devam eden çizgisi\n"
                            "cmcdf içindekiler de o cmc görselini çizerken ortadaki çizgi ve üst alt sınırları")

        # analyse ın içindeki analiz yapılacak olan configleri ya da sisterları caseidleri base olarak kaydet analiz içine
        for baseconfigpath, on in zip([rankingson_baseconfigs,anayseon_baseconfigs],[self.rankingson,self.analyseon]):
            for x in on:
                if x[0] == "augid":
                    augbasepath = self.selfpath.parent.parent / "dataset_offline" / "prepared/" / str(x[1])
                    shutil.copy( augbasepath / "config.dict",
                                baseconfigpath / f"{x}_config.dict")
                    shutil.copy(augbasepath / "config.txt",
                                baseconfigpath / f"{x}_config.txt")
                    shutil.copy(augbasepath / "sisters.csv",
                                baseconfigpath / f"{x}_sisters.csv")
                    shutil.copy(augbasepath / "sisters.pkl",
                                baseconfigpath / f"{x}_sisters.pkl")
                elif x[0] == "trainid":

                    filename = x[2][:-3] + "pkl"

                    trainbasepath = self.selfpath.parent.parent / "results" / str(x[1])
                    if self.isfold is not None: trainbasepath = trainbasepath / str(self.isfold)
                    configsourcepath = trainbasepath / "data" / filename

                    shutil.copy(configsourcepath,baseconfigpath / f"{x}.pkl")

                    filename = filename[:-3] + "csv"
                    configsourcepath = trainbasepath / "data" / filename
                    shutil.copy(configsourcepath, baseconfigpath / f"{x}.csv")

                elif x[0] == "caseiddfpath":
                    shutil.copy(x[1], baseconfigpath / f"{x[0]}_{x[1].split('/')[-1]}")




    def createembeddingsdf(self):
        # embeddingsdfyi oluştur
        df = []

        for x in self.rankingson:
            if x[0]=="trainid":
                path = self.selfpath.parent.parent / "results" / str(x[1]) / (str(self.isfold if self.isfold is not None else "")) / "data" / str(x[2])
                df.append(pd.read_pickle(path))
            elif x[0]=="augid":
                path = self.selfpath.parent.parent / "dataset_offline" / "prepared" / str(x[1]) / "sisters.pkl"
                df.append(pd.read_pickle(path))
            elif x[0]=="caseiddfpath":#yol verilmişse direkt
                try: df.append(pd.read_pickle(x[1]))
                except: df.append(pd.read_csv(x[1]))
        df = pd.concat(df, ignore_index=True)

        if self.istest: df = df[:20]
        self.rankingsonsistergraph = SistersGraph(df)
        self.rankingsonsistergraph.save(self.analysispath / "rankingsonsistergraph.gml")
        rankingsonsistersdf = self.rankingsonsistergraph.getallsistersdf()
        rankingsonsistersdf.to_pickle(self.analysispath / "rankingsonsisters.pkl")
        rankingsonsistersdf.to_csv(self.analysispath / "rankingsonsisters.csv",index=False)
        rankingsonallids = pd.Series(df.values.ravel()).dropna().unique()
        self.rankingsonimsdf, self.rankingsonmetasdf = self.dataloader(list(rankingsonallids))
        self.rankingsonembeddingsdf = self.im2embeddingmodel(self.rankingsonimsdf, self.rankingsonmetasdf)

        self.rankingsonembeddingsdf.to_pickle(self.analysispath / "rankingsonembeddingdf.pkl")
        self.rankingsonembeddingsdf.to_csv(self.analysispath / "rankingsonembeddingdf.csv",index=False)
        #end

        #analyseonları ayır şimdi
        df = []
        for x in self.analyseon:
            if x[0] == "trainid":
                path = self.selfpath.parent.parent / "results" / str(x[1]) / (
                    str(self.isfold if self.isfold is not None else "")) / "data" / str(x[2])
                df.append(pd.read_pickle(path))
            elif x[0] == "augid":
                path = self.selfpath.parent.parent / "dataset_offline" / "prepared" / str(x[1]) / "sisters.pkl"
                df.append(pd.read_pickle(path))
            elif x[0] == "caseiddfpath":  # yol verilmişse direkt
                try:
                    df.append(pd.read_pickle(x[1]))
                except:
                    df.append(pd.read_csv(x[1]))
        df = pd.concat(df, ignore_index=True)

        if self.istest: df = df[:5]
        self.analyseonsistergraph = SistersGraph(df)
        self.analyseonsistergraph.save(self.analysispath / "analyseonsistergraph.gml")
        self.analyseoncaseids = self.analyseonsistergraph.getallcaseids()
        self.analyseoncaseids.to_pickle(self.analysispath / "analyseoncaseids.pkl")
        self.analyseoncaseids.to_csv(self.analysispath / "analyseoncaseids.csv", index=False)
        # analyseonsistersdf = self.analyseonsistergraph.getallsistersdf()
        # analyseonsistersdf.to_pickle(self.analysispath / "analyseonsisters.pkl")
        # analyseonsistersdf.to_csv(self.analysispath / "analyseonsisters.csv",index=False)
        # analyseonallids = pd.Series(df.values.ravel()).dropna().unique()
        #
        # self.analyseonembeddingsdf = self.rankingsonembeddingsdf[self.rankingsonembeddingsdf.caseid.isin(analyseonallids)]
        # self.analyseonembeddingsdf.to_pickle(self.analysispath / "analyseonembeddingdf.pkl")
        # self.analyseonembeddingsdf.to_csv(self.analysispath / "analyseonembeddingdf.csv",index=False)
        #end

    def create_cmc_stats(self):

        """Sınıfın mevcut verilerini filtreleyip static metodu çalıştırır."""
        analyseonhitrankdf = self.rankingsonhitrankdf[
            self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)
        ]
        ranks = analyseonhitrankdf["hitrank"].values

        # Static metodu çağır ve dönen dataframe'i kaydet
        self.cmcdf = self.generate_cmc_stats(
            ranks=ranks,
            save_dir=self.cipath,
            max_k=20,
            ci_percentille=90,
            n_iterations=1000,
            dpi=300,
        )



    def createbootstrap_ci_stats(self):

        analyseonhitrankdf = self.rankingsonhitrankdf[
            self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)
        ]
        ranks = analyseonhitrankdf["hitrank"].values

        # Bağımsız fonksiyonu çağır
        self.cistatdf = self.generate_bootstrap_ci_analysis(
            ranks=ranks,
            save_dir=self.cipath,
            withinfirstnpreds=[5, 10, 20],
            ci_percentilles=[99, 95, 90],
            n_iterations=1000,
        )



    def createdistancematrixandrankings(self):
        #distance martisi oluştur ve df olarak kaydet nxn boyutunda
        rankingsondistancematrix = pairwise_distances(np.vstack(self.rankingsonembeddingsdf["embedding"].values),metric=self.im2embeddingmodel.conf.loss.distance)
        self.rankingsondistancedf = pd.DataFrame(rankingsondistancematrix, index=self.rankingsonembeddingsdf.caseid, columns=self.rankingsonembeddingsdf.caseid)
        self.rankingsondistancedf.to_pickle(self.analysispath / "rankingsondistancematrix.pkl")
        self.rankingsondistancedf.to_csv(self.analysispath / "rankingsondistancematrix.csv")

        # analyseoncaseids = self.analyseonsistergraph.getallcaseids()
        # self.analyseondistancedf = self.rankingsondistancedf.loc[analyseoncaseids, analyseoncaseids].copy()
        # self.analyseondistancedf.to_pickle(self.analysispath / "analyseondistancematrix.pkl")
        # self.analyseondistancedf.to_csv(self.analysispath / "analyseondistancematrix.csv")
        #end

        #hitrankdf oluştur kaydet histogramı oluştur kaydet
        self.rankingsonhitrankdf = pd.DataFrame(columns=["caseid", "hitrank", "sisterranks"])
        for x in list(self.rankingsondistancedf.columns):
            sisters = self.rankingsonsistergraph.getsisterof(x)
            ranks = []
            for sister in sisters:
                rank, _ = getrankanddistincol(self.rankingsondistancedf, x, sister)
                ranks.append(rank)
            self.rankingsonhitrankdf.loc[len(self.rankingsonhitrankdf)] = [x, min(ranks),ranks]
        self.rankingsonhitrankdf.to_csv(self.analysispath / "rankingsonhitrankdf.csv",index=False)
        self.rankingsonhitrankdf.to_pickle(self.analysispath / "rankingsonhitrankdf.pkl")

        analyseonhitrankdf = self.rankingsonhitrankdf[self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)]
        analyseonhitrankdf.to_csv(self.analysispath / "analyseonhitrankdf.csv",index=False)
        analyseonhitrankdf.to_pickle(self.analysispath / "analyseonhitrankdf.pkl")


        #bins = np.linspace(1, hitrankdf['hitrank'].max(), self.nomofbins)
        bins = np.arange(1, analyseonhitrankdf['hitrank'].max() + self.widthofhitrankbins, self.widthofhitrankbins)
        plt.figure(figsize=(8.4, 4.8))
        plt.hist(analyseonhitrankdf.hitrank, bins=bins, alpha=1)
        plt.title("historgam of ranks of first sister hit for all caseids")
        plt.savefig(self.analysispath / "analyseonhitrankdist.png")
        ## end


        #bins = np.linspace(0, max(allranks), self.nomofbins // 2)
        analyseonallranks = sum(analyseonhitrankdf.sisterranks, []) #flattened version of sisterranks
        bins = np.arange(1, max(analyseonallranks) + self.widthofhitrankbins, self.widthofhitrankbins)
        plt.figure(figsize=(8.4, 4.8))
        plt.hist(analyseonallranks, bins=bins)
        plt.title("histogram of ranks of all real sisters for all caseids \nincluding multiple sisters in cases (numofsis>2)", fontsize=8)
        plt.savefig(self.analysispath / "analyseonsistersranksdist.png")
        # end

    def createrocauc(self):
        # 3. Uzaklık Matrisindeki Tüm Benzersiz Çiftleri (Pairs) Çıkarma
        analyseondistancedf = self.rankingsondistancedf.loc[self.analyseoncaseids, self.analyseoncaseids]
        items = self.analyseoncaseids  # Tüm görsellerin ID listesi
        y_true = []
        y_scores = []

        # Matrisin üst üçgenini dönüyoruz (i < j)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                item1 = items[i]
                item2 = items[j]

                # Çiftin aralarındaki uzaklık değerini matristen alma
                dist = analyseondistancedf.loc[item1, item2]

                # Bu çift kardeşler (sisters) listesinde var mı?
                y_true.append(1 if self.analyseonsistergraph.issistercouples([item1,item2]) else 0) # aynı class kardeş 0 farklı

                # ROC eğrisi yüksek skorları "1" kabul eder.
                # L2 uzaklığında düşük değer = kardeş demek olduğu için eksi (-) ile çarpıyoruz.
                y_scores.append(-dist)

        # 4. ROC AUC Hesaplama
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        # Konsola bilgileri yazdırma
        # print(f"Toplam Çift Sayısı: {len(y_true)}")
        # print(f"Pozitif (Sister) Çift Sayısı: {sum(y_true)}")
        # print(f"Negatif (Farklı Class) Çift Sayısı: {len(y_true) - sum(y_true)}")
        # print(f"Hesaplanan AUC Skoru: {roc_auc:.4f}")

        # 5. ROC Eğrisini Çizdirme
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([-0.02, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('fpr')
        plt.ylabel('tpr')
        plt.title('Tüm Sınıflar Üzerinden L2 Uzaklık ROC Eğrisi')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(self.analysispath /"rocauc.png")



    def createvisualofdistancematrix(self):
        analyseondistancedf = self.rankingsondistancedf.loc[self.analyseoncaseids, self.analyseoncaseids]
        createvisualofdistancematrix(analyseondistancedf,self.analyseonsistergraph,self.analysispath / "analyseondistancematrix.png",
                                     showfirstnpred=self.showfirstnpred,
                                     numofline=self.numofline,figsizelenmultip=self.figsizelenmultip)


    def createchannelimportanceanalysis(self):
        #distancedfs içindekiler tüm kanallar sırasıyla kapatılarak elde edilen distance df ler
        with open(self.cnahhelimportancepath / "README.txt", "w") as file:
            file.write("her bir kanal sırasıyla kapatılıyor ve modele veriliyor kıyaslanarak hangisinin daha önemli kanal olduğu çıkıyor\n"
                       "distances ve embeddings klasörleri içindekiler rankingson kullanılarak hazırlananlar yani en kapsamlı hali direkt\n"
                       "rankingler ama analyseon olarak da rankingson olarak da var\n"
                       "mesela rankingson train val test set ama analyseon test set ise test set eleman sayısı 10 olsa da mesela rankingi 15 çıkabilir rankinglerini rankingson üzerinden alıyor çünkü")

        if "rankingsonembeddingsdf" not in vars(self): self.createembeddingsdf()
        if "rankingsondistancedf" not in vars(self): self.createdistancematrixandrankings()

        rankingsonhitrankdfclosedchannel =self.rankingsonhitrankdf.copy()
        rankingsonhitrankdfclosedchannel.rename(columns={"hitrank":"allinuse"},inplace=True)

        analyseonhitrankdfclosedchannel = self.rankingsonhitrankdf[self.rankingsonhitrankdf.caseid.isin(self.analyseoncaseids)]
        analyseonhitrankdfclosedchannel.rename(columns={"hitrank":"allinuse"},inplace=True)

        self.rankingsondistancedf.to_csv(self.cnahhelimportancedistancepath / "rankingsonallinuse.csv", index=False)
        self.rankingsondistancedf.to_pickle(self.cnahhelimportancedistancepath / "rankingsonallinuse.pkl")
        #self.analyseondistancedf.to_csv(self.cnahhelimportancedistancepath / "analyseonallinuse.csv", index=False)
        #self.analyseondistancedf.to_pickle(self.cnahhelimportancedistancepath / "analyseonallinuse.pkl")

        self.rankingsonembeddingsdf.to_csv(self.cnahhelimportanceembeddingpath / "allinuse.csv", index=False)
        self.rankingsonembeddingsdf.to_pickle(self.cnahhelimportanceembeddingpath / "allinuse.pkl")

        def _channelzerooutapply(im,chidx):
            zerooutim = im.copy()
            zerooutim[:,chidx,:,:]=0
            return zerooutim

        for idx, ch in enumerate(self.imchannels):

            ch = ch.replace("/","-")

            #görselleri al ilgili kanalı hepsinde kapat
            rankingsonimsdfclosedch = self.rankingsonimsdf.copy(deep=True)
            rankingsonimsdfclosedch.im = rankingsonimsdfclosedch.im.apply(_channelzerooutapply,chidx=idx)
            #end

            #görsel kanalları kapalı halde embeddingleri al
            rankingsonembeddinfsdfsclosedch = self.im2embeddingmodel(rankingsonimsdfclosedch, self.rankingsonmetasdf)
            rankingsonembeddinfsdfsclosedch.to_csv(self.cnahhelimportanceembeddingpath / (ch+"_missing.csv"), index=False)
            rankingsonembeddinfsdfsclosedch.to_pickle(self.cnahhelimportanceembeddingpath / (ch + "_missing.pkl") )
            #end

            #distance matrix ve df oluştur df'yi kaydet
            rankingsondistancematrixclosedch = pairwise_distances(np.vstack(rankingsonembeddinfsdfsclosedch["embedding"].values),metric=self.im2embeddingmodel.conf.loss.distance)
            rankingsondistancedfclosedch = pd.DataFrame(rankingsondistancematrixclosedch, index=rankingsonembeddinfsdfsclosedch.caseid,columns=rankingsonembeddinfsdfsclosedch.caseid)
            rankingsondistancedfclosedch.to_csv(self.cnahhelimportancedistancepath / (ch+"_missing.csv"))
            rankingsondistancedfclosedch.to_pickle(self.cnahhelimportancedistancepath / (ch + "_missing.pkl" ) )
            #end

            #missingleri için hitrankleri oluştur
            rankingsonhitrankdfclosedchannel[ch+"_missing"] = rankingsonhitrankdfclosedchannel['caseid'].apply(lambda x: getfirsthitrank(rankingsondistancedfclosedch, x, self.rankingsonsistergraph.getsisterof(x)) )
            analyseonhitrankdfclosedchannel[ch+"_missing"] = analyseonhitrankdfclosedchannel['caseid'].apply(lambda x: getfirsthitrank(rankingsondistancedfclosedch, x, self.rankingsonsistergraph.getsisterof(x)) )
            #end

        #hitrankdf'yi yaz
        rankingsonhitrankdfclosedchannel.to_csv(self.cnahhelimportancepath / "rankingsonhitrankdf.csv", index=False)
        rankingsonhitrankdfclosedchannel.to_pickle(self.cnahhelimportancepath / "rankingsonhitrankdf.pkl")
        analyseonhitrankdfclosedchannel.to_csv(self.cnahhelimportancepath / "analyseonhitrankdf.csv", index=False)
        analyseonhitrankdfclosedchannel.to_pickle(self.cnahhelimportancepath / "analyseonhitrankdf.pkl")

        #2'li istatistikleri çıkar ve yaz
        colnamesexceptcaseid = [x for x in analyseonhitrankdfclosedchannel.columns if x not in  ["caseid","sisterranks"] ]
        statsstr = getstatsstr(analyseonhitrankdfclosedchannel,colnamesexceptcaseid)
        with open(self.cnahhelimportancepath / "analyseonstats.txt", "w") as file:file.write(statsstr)

        fig = histogrammer(analyseonhitrankdfclosedchannel,colnamesexceptcaseid,title="first hit rank histogram")

        plt.tight_layout()
        fig.savefig(self.cnahhelimportancepath / "analyseonhitrankdist.png")
        plt.cla()  # Mevcut eksenleri temizle
        plt.clf()  # Figürü temizle
        plt.close(fig)  # Bellekten kaldır
        # end


    def createcompareandhist(self):
        # histograms her bir caseid için sisterın mesafesi ve diğerlerinin dağılımını gösteren grafikler
        # hitrankdf içindeki sisterranks'i de oluştur
        # ve de compares oluştur comparesde ilk satır ilk görsel caseid ile kıyaslayacağımız ilk satırdaki kalanlar real sisterları
        #ikinci satırda soldan sağa ilk 5 pred var sıralı olarak en possible'dan en olmayana
        #bir de channelcompares geldi tüm boyutları ayrı ayrı grayscale olarak basıyor bu compares ile aynı mavi çizgiye kadar sister sonra en soldaki görsel için kardeş predleri en yakından uzağa

        plt.figure(figsize=(6.4, 4.8), dpi=100)

        with open(self.histpath / "README.txt", "w") as file: file.write("distribution of distances of all caseids to input caseid, real sisters are marked in red on distribution they should be on 0 ideally (if model is perfect)")
        with open(self.comparepath / "README.txt", "w") as file: file.write("first img (top left) is input, remaining imgs in first row are sisters of input, second row is for predictions of models, from left to right prediction distance increase (first n prediction from first to n)")
        with open(self.comparepath / "README.txt", "w") as file: file.write("similar to compare but all channels in individual frame. each row is different channel. each column is different caseid. left most is input, right of the input up to blue verticle line sisters of input, right of blueline predictions of model for input from closest to intput (leftmost on the right side of line) to least close, images are in grayscale with vmin van max value 0 255 (not autoadjusted according to the min and max pixel values available in images)")


        analyseondistancedf = self.rankingsondistancedf.loc[self.analyseoncaseids, self.analyseoncaseids]
        self.singlecasehistsbins = np.linspace(0, analyseondistancedf.values.max(), self.nomofbins + 1)

        numofcpucoretobeused = multiprocessing.cpu_count() - 1
        if self.istest: numofcpucoretobeused=1

        pool = multiprocessing.Pool(processes=numofcpucoretobeused)
        poolargslist=[]
        for _,row in self.rankingsondistancedf.iterrows():
            if row.name in list(self.analyseoncaseids):
                obj = {
                "caseid": row.name,
                "distances": row,
                "sisterswithrankanddist" : [ (x,getrankanddistincol(self.rankingsondistancedf,row.name,x)) for x in self.analyseonsistergraph.getsisterof(row.name)], #gerçek sisterlar
                "sisterpreds" : getpredsister(self.rankingsondistancedf, row.name, self.showfirstnpred) #modelin onerdikleri
                }

                obj = obj | {k: getattr(self, k) for k in
                 ["ymaxlim", "histpath", "singlecasehistsbins", "showfirstnpred",
                  "dataloader", "numofline", "comparepath", "channelcomparepath", "imchannels"]}

                poolargslist.append(SimpleNamespace(obj))

        pool.map(compareandhistcreatoropt, poolargslist)


        #analyserobj=SimpleNamespace(**{k:getattr(self,k) for k in ["sistergraph","distancedf","ymaxlim","histpath","singlecasehistsbins","showfirstnpred","dataloader","numofline","comparepath","channelcomparepath","imchannels"] })
        #pool.starmap(compareandhistcreator, [(analyserobj,caseid, dists) for caseid, dists in self.distancedf.items()])



    @staticmethod
    def generate_bootstrap_ci_analysis(
        ranks: np.ndarray,
        save_dir: Union[str, Path],
        withinfirstnpreds: List[int] = [5, 10, 20],
        ci_percentilles: List[int] = [99, 95, 90],
        n_iterations: int = 1000,
    ) -> pd.DataFrame:
        """Belirtilen rank dizisi üzerinde bootstrap güven aralığı analizini yapar,

        histogram grafiklerini oluşturup kaydeder ve özet istatistik tablosunu
        döner.
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        ranks = np.asarray(ranks)
        n_samples = len(ranks)
        if n_samples == 0:
            raise ValueError("Gönderilen ranks dizisi boş olamaz.")

        statdfdict = {
            key: []
            for key in [
                "hitwithinfirstnpred",
                "meanofholdpercent",
                "meanofhitrankmedian",
            ]
        }
        vertical_ci_colors = plt.cm.Reds(
            np.linspace(1.0, 0.2, len(ci_percentilles))
        )[::-1]

        for withinfirstnpred in withinfirstnpreds:
            statdfdict["hitwithinfirstnpred"].append(withinfirstnpred)

            holdpercentages = []
            hitrankmedians = []

            # Bootstrap örneklemesi
            for _ in range(n_iterations):
                bootstrap_sample = np.random.choice(
                    ranks, size=n_samples, replace=True
                )
                holdpercentages.append(
                    np.mean(bootstrap_sample <= withinfirstnpred) * 100.0
                )
                hitrankmedians.append(np.median(bootstrap_sample))

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

            ax1.set_title(
                f"Finding sister within first {withinfirstnpred} graphs\n"
                f"Vertical lines from outer to inner: {sorted(ci_percentilles, reverse=True)}\n"
                f"Black vertical line is mean",
                fontsize=10,
            )
            ax1.set_xlabel(f"Identification rate at rank {withinfirstnpred} (%)")
            ax1.set_ylabel("Number of occurrences")

            ax2.set_title(
                f"Median of sister rank within first {withinfirstnpred} prediction",
                fontsize=10,
            )
            ax2.set_xlabel("Median rank")
            ax2.set_ylabel("Number of occurrences")

            ax1.hist(holdpercentages, bins="fd", color="b", alpha=0.7)
            ax2.hist(hitrankmedians, bins="fd", color="b", alpha=0.7)

            y_max1 = ax1.get_ylim()[1]
            y_max2 = ax2.get_ylim()[1]

            last_idx = 0
            for idx, percentile in enumerate(ci_percentilles):
                last_idx = idx
                kuyruk_payi = (100.0 - percentile) / 2.0

                hold_lower = np.percentile(holdpercentages, kuyruk_payi)
                hold_upper = np.percentile(holdpercentages, 100.0 - kuyruk_payi)

                median_lower = np.percentile(hitrankmedians, kuyruk_payi)
                median_upper = np.percentile(hitrankmedians, 100.0 - kuyruk_payi)

                # İstatistik sözlüğüne kaydet
                statdfdict.setdefault(f"{percentile}_holdpercent_upper", []).append(
                    hold_upper
                )
                statdfdict.setdefault(f"{percentile}_holdpercent_lower", []).append(
                    hold_lower
                )
                statdfdict.setdefault(
                    f"{percentile}_hitrankmedian_upper", []
                ).append(median_upper)
                statdfdict.setdefault(
                    f"{percentile}_hitrankmedian_lower", []
                ).append(median_lower)

                # ax1 dikey çizgiler ve metinler
                color = vertical_ci_colors[idx]
                y_pos1 = y_max1 * (0.9 - 0.1 * idx)

                ax1.axvline(hold_lower, color=color, linestyle="--", linewidth=1)
                ax1.text(
                    hold_lower,
                    y_pos1,
                    f"{hold_lower:.1f}",
                    color="b",
                    ha="center",
                    va="center",
                    bbox=dict(
                        facecolor="white", alpha=0.8, edgecolor="none", pad=1
                    ),
                )

                ax1.axvline(hold_upper, color=color, linestyle="--", linewidth=1)
                ax1.text(
                    hold_upper,
                    y_pos1,
                    f"{hold_upper:.1f}",
                    color="b",
                    ha="center",
                    va="center",
                    bbox=dict(
                        facecolor="white", alpha=0.8, edgecolor="none", pad=1
                    ),
                )

            # Ortalama değerleri ekle
            hold_mean = np.mean(holdpercentages)
            median_mean = np.mean(hitrankmedians)

            statdfdict["meanofholdpercent"].append(hold_mean)
            statdfdict["meanofhitrankmedian"].append(median_mean)

            y_mean_pos1 = y_max1 * (0.9 - 0.1 * (last_idx + 1))
            y_mean_pos2 = y_max2 * (0.9 - 0.1 * (last_idx + 1))

            ax1.axvline(hold_mean, color="black", linestyle="dotted", linewidth=1)
            ax1.text(
                hold_mean,
                y_mean_pos1,
                f"{hold_mean:.1f}",
                color="b",
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
            )

            ax2.axvline(median_mean, color="black", linestyle="dotted", linewidth=1)
            ax2.text(
                median_mean,
                y_mean_pos2,
                f"{median_mean:.1f}",
                color="b",
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
            )

            plt.tight_layout()
            plt.savefig(
                save_path / f"hit_within_{withinfirstnpred}.png", dpi=200
            )
            plt.close(fig)

        cistatdf = pd.DataFrame.from_dict(statdfdict)
        cistatdf.to_csv(save_path / "ci_stats.csv", index=False)
        cistatdf.to_pickle(save_path / "ci_stats.pkl")

        return cistatdf

    @staticmethod
    def generate_cmc_stats(
            ranks: np.ndarray,
            save_dir: Union[str, Path],
            max_k: int = 20,
            ci_percentille: float = 90,
            n_iterations: int = 1000,
            dpi: int = 300,
    ) -> pd.DataFrame:
        """Rank dizisi üzerinden bootstrap ile CMC (Cumulative Match

        Characteristic) eğrisini ve güven aralığını hesaplar, CSV/PKL/PNG olarak
        kaydeder.
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        ranks = np.asarray(ranks)
        n_samples = len(ranks)
        if n_samples == 0:
            raise ValueError("Gönderilen ranks dizisi boş olamaz.")

        k_values = np.arange(1, max_k + 1)
        original_cmc = []
        cmc_lower = []
        cmc_upper = []

        kuyruk_payi = (100.0 - ci_percentille) / 2.0

        # --- Her K değeri için hesaplama ---
        for k in k_values:
            orig_success = np.mean(ranks <= k) * 100.0
            original_cmc.append(orig_success)

            bootstrap_scores = []
            for _ in range(n_iterations):
                bootstrap_sample = np.random.choice(
                    ranks, size=n_samples, replace=True
                )
                bootstrap_scores.append(
                    np.mean(bootstrap_sample <= k) * 100.0
                )

            cmc_lower.append(np.percentile(bootstrap_scores, kuyruk_payi))
            cmc_upper.append(
                np.percentile(bootstrap_scores, 100.0 - kuyruk_payi)
            )

        cmcdf = pd.DataFrame(
            {
                "k": k_values,
                "core": original_cmc,
                "lower": cmc_lower,
                "upper": cmc_upper,
            }
        )

        cmcdf.to_csv(
            save_path / f"cmc_ci_percent_{ci_percentille}.csv", index=False
        )
        cmcdf.to_pickle(save_path / f"cmc_ci_percent_{ci_percentille}.pkl")

        # --- Grafik Çizimi ---
        fig, ax = plt.subplots(figsize=(10, 6))

        # Güven aralığı gölgelendirmesi
        ax.fill_between(
            k_values,
            cmc_lower,
            cmc_upper,
            color="#4A90E2",
            alpha=0.3,
            label=f"%{ci_percentille} Güven Aralığı",
        )

        # Orijinal CMC eğrisi
        ax.plot(
            k_values,
            original_cmc,
            color="#003366",
            marker="o",
            linewidth=2,
            markersize=6,
            label="Orijinal CMC Eğrisi",
        )

        ax.set_title(
            f"Cumulative Match Characteristic (CMC) Curve (n={n_iterations})",
            fontsize=13,
        )
        ax.set_xlabel("Rank (K)", fontsize=11)
        ax.set_ylabel("Identification Probability (%)", fontsize=11)
        ax.set_xticks(k_values)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=11)

        plt.tight_layout()
        plt.savefig(
            save_path / f"cmc_ci_percent_{ci_percentille}.png", dpi=dpi
        )
        plt.close(fig)

        return cmcdf