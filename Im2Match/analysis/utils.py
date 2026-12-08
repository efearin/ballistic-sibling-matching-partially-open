import numpy as np
import pandas as pd
from itertools import combinations
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
import os
import seaborn as sns
from types import SimpleNamespace

def strmultiline(inp: str,numofline=2):
    """input stringini numofline satır yapıyor"""
    outp = ""
    piecelen = len(inp) // numofline
    for idx in range(numofline):
        outp += inp[idx * piecelen:(idx + 1) * piecelen] + "\n"
    return outp[:-2]

def getfirsthitrank(distancedf, colname, sisters: list):
    """ilk vurduğu sisterin kaçıncı sırada olduğunu dönüyor"""
    sorted_col = distancedf[colname].sort_values()
    sorted_indices = pd.Series(sorted_col.index).reset_index(drop=True)
    return int(sorted_indices.isin(pd.Series(sisters)).idxmax())

def getrankanddistincol(distancedf, column_name, target_caseid):
    """Gerçek sisterların yani target_caseidlerin yakınlık sırasında kaçıncı sırada geldiğine bakıyor ve o sırayı (rank) distance ile birlikte dönüyor"""
    sorted_col = distancedf[column_name].sort_values()
    # sorted_col=sorted_col[1:] #en yakın kendisini vericek onu düşür
    sorted_indices = sorted_col.index.tolist()
    rank = sorted_indices.index(target_caseid)
    return rank, sorted_col.iloc[rank] #rank, distance

def getclosestn(distancedf, caseid, n=5, onlyother=False, sistergraph = None):
    """caseidye en yakın n id'yi dönüyor, closesttan faresta doğru
     onlyother True yapılırsa sistergraph da verilmek zorunda o zaman kendi karseşi olmayan n taneyi dönüyor"""

    ntocache = n
    if onlyother:
        sisters= sistergraph.getsisterof(caseid)
        ntocache+=len(sisters)
    nclosests = getpredsister(distancedf,caseid,ntocache)
    if onlyother: nclosests = [x for x in nclosests if x not in sisters]
    return nclosests[:n]

def rankofcasetosister(distancedf,sistersgraph, caseid, sister):
    """caseidnin spesifik sisterı kaçıncı sırada pred ettiği bu"""
    for sis,rank in getallsistersandranks(distancedf,sistersgraph,caseid):
        if sis==sister:return rank


def getallsistersandranks(distancedf, sistersgraph, caseid):
    """verilen caseid'nin tüm sisterlarını ve onların kaçıncı sırada geldiğini dönüyor
    dönen liste ranki en düşükten en yükseğe sıralı olarak dönüyor yani en yakın sister en başta.
    Rank sıfırdan başlar ve caseid'nin kendisi de sıralamaya dahildir."""
    returnlist = []
    sisters = sistersgraph.getsisterof(caseid)
    sorted_indices = distancedf[caseid].sort_values().index.tolist()
    for sister in sisters:
        sisterrank = sorted_indices.index(sister)
        returnlist.append([sister,sisterrank])

    return sorted(returnlist, key=lambda sister_and_rank: sister_and_rank[1])

def getpredsister(distancedf, column_name, firstnpreds=1):
    """distancesi en düşük ilk fistnpreds caseid lerini döüyor"""
    sorted_col = distancedf[column_name].sort_values()
    sorted_col = sorted_col[1:]
    sorted_indices = sorted_col.index.tolist()
    return sorted_indices[:firstnpreds]

def nptodisplayable(im):
    if len(im.shape) == 2:
        im = np.stack((im,) * 3, axis=-1)
        im = np.transpose(im, (2, 0, 1))
    elif len(im.shape) == 3:
        if im.shape[0] == 1:
            return np.repeat(im, 3, axis=0)
        elif im.shape[0] == 2:
            im = np.pad(im, ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0)
        else:
            im = im[:3, :, :]
    return np.transpose(im, (1, 2, 0)).astype(np.uint8)

def getstatsstr(df,colsincompare:list[str]):
    """
    ikili ikili hitrankleri kıyaslayarak metrikler çıkarıyor otomatik olarak string halinde dönüyor
    Args:
        df: hitranklerin olduğu df bu ilk vuranlar var yani columnlarda caseid ve hitrank columnları var
        colsincompare: hangi columnların kıyaslanacağının listesi bu da col name strlerin listesi yani

    Returns:

    """
    statsstr=""
    for a,b in combinations(colsincompare,2):

        abetters = (df[b] > df[a])
        bbetters = (df[a] > df[b])

        numofabetter = abetters.sum()
        numofbbetter = bbetters.sum()

        abetterinavg = (df[b]- df[a])[abetters].mean()
        bbetterinavg = (df[a]- df[b])[bbetters].mean()

        statsstr+=(f"comparison metrics of {a}-{b}:\n\n"
                     f"\tnum of {a} better: {numofabetter}\n"
                     f"\tnum of {b} better: {numofbbetter}\n\n"
                     f"\tin {a} better caseids, {a} is better with an average rank of: {abetterinavg}\n"
                     f"\tin {b} better caseids, {b} is better with an average rank of: {bbetterinavg}\n\n")
    return statsstr

def histogrammer(df,cols:list[str],widthofeachbin=2,title="",firstylabel="all together"):
    """
    hitrankleri histogramlıyor bu
    ilk satırda hepsi ortak sonra hepsi tek tek histogramlar basıyor alt alta
    tüm histogramların y ve x limitleri aynı 
    Args:
        df:
        cols:

    Returns:

    """
    # histogramları çıkar ve yaz
    # tüm hitranklerin histogramı bu ilk satırda hepsi birlikte altında tekil tekil hepsi birlikte ve missingler
    maxval,minval = df[cols].values.max(), df[cols].values.min()
    bins = np.linspace(minval, maxval, maxval // widthofeachbin)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(len(cols) + 1, 1, figsize=(8, 2 * len(cols)),
                             gridspec_kw={'height_ratios': [1] * (len(cols) + 1)}) #hepsi aynı boyda olsun
    axes[0].set_title(title)
    axes[0].set_ylabel(firstylabel)

    #ilk görseli layer layer ve altındakileri tek tek dolsur
    for idx, col in enumerate(cols):
        axes[0].hist(df[col], bins=bins, alpha=1 / len(cols), label=col,
                     color=colors[idx% len(colors)])
        axes[1 + idx].hist(df[col], bins=bins, alpha=1, color=colors[idx% len(colors)])
        axes[1 + idx].set_ylabel(col)
    axes[0].legend() #sadeve ilk görsele legend yeterli
    #end

    # ylim ve xlimleri eşitle hepsinde ilk görselden aldıkların yap hepsini
    y_min, y_max = axes[0].get_ylim()
    x_min, x_max = axes[0].get_xlim()
    for idx in range(1, len(axes)):
        axes[idx].set_ylim(y_min, y_max)
        axes[idx].set_xlim(x_min, x_max)
    # end

    return fig

def createvisualofdistancematrix_withoutreals(distancedf,savepath=None,showfirstnpred=3, numofline=3,figsizelenmultip=0.4):
    #distancematrisinin görsel halini oluştur en koyu kırmızı en possible prediction renk açıldıkça daha düşük oluyor
    #
    distancedf_formatted = distancedf.copy()
    distancedf_formatted.columns = [strmultiline(col,numofline) for col in distancedf_formatted.columns]
    distancedf_formatted.index = [strmultiline(row,numofline) for row in distancedf_formatted.index]
    figsizelen = len(distancedf.columns) * figsizelenmultip
    plt.figure(figsize=(figsizelen, figsizelen), dpi=250)
    ax = sns.heatmap(
        distancedf_formatted,
        annot=True,
        fmt=".4f",
        cmap="Greens",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Distance"},
        annot_kws={"size": 2}
    )
    reds = [mcolors.to_hex(plt.cm.Reds(i)) for i in np.linspace(0.2, 1, showfirstnpred)][::-1]
    #reds = [mcolors.to_hex(mpl.colormaps['Reds'](i)) for i in np.linspace(0.2, 1, checkwithinfirstnpred)][::-1]

    for colidx, caseid in  enumerate(distancedf.columns): #collarda yürüyorum ser seferinde bir sağa geçiyorum
        preds = getpredsister(distancedf, caseid, showfirstnpred)
        for idx,pred in enumerate(preds):
            rowidx = distancedf.index.get_loc(pred)
            ax.add_patch(plt.Rectangle((colidx + 0.1, rowidx + 0.1), 0.8, 0.8, fill=False, edgecolor=reds[idx], lw=1))

    plt.xticks(rotation=45, ha="right", fontsize=2)
    plt.yticks(rotation=0, fontsize=2)
    plt.subplots_adjust(left=0.3, bottom=0.3)
    if savepath is not None:
        plt.title("cell vales are distances between row and column images\ndarkest red is first prediction\nfirst get a col caseid, find preds and mark on that column",fontsize=6)
        plt.savefig(savepath)
        plt.cla()
        plt.clf()
        plt.close()
    else:
        return plt,ax

def createvisualofdistancematrix(distancedf, sistergraph, savepath,showfirstnpred=3, numofline=3,figsizelenmultip=0.4):
    """

    Args:
        distancedf:
        sistergraph:
        savepath: .png uzantılı yol file adıyla birlikte direk

    Returns:

    """

    #predleri ekle heatmap oluşturup col öncelikli yani col'u alıyoruz
    plt, ax = createvisualofdistancematrix_withoutreals(distancedf=distancedf,savepath=None,showfirstnpred=showfirstnpred,numofline=numofline,figsizelenmultip=figsizelenmultip)


    #aşağıda görsel üzerine predleri ve realları işaretleme
    sistercouplesdf = sistergraph.getallpossiblecouplesdf()
    for _, row in sistercouplesdf.iterrows():
        try:
            # real sisterları ekle mavi kare olarak
            row_index = distancedf.index.get_loc(row["sister1"])
            col_index = distancedf.columns.get_loc(row["sister2"])
        except:
            a=5
        ax.add_patch(plt.Rectangle((row_index, col_index), 1, 1, fill=False, edgecolor='blue', lw=1))
        ax.add_patch(plt.Rectangle((col_index, row_index), 1, 1, fill=False, edgecolor='blue', lw=1))


    plt.title("cell vales are distances between row and column images\nblue: realsisters, red: predsisters\ndarkest red is first prediction\nfirst take a col caseid and mark preds on that col",fontsize=6)
    plt.xticks(rotation=45, ha="right", fontsize=2)
    plt.yticks(rotation=0, fontsize=2)
    plt.subplots_adjust(left=0.3, bottom=0.3)
    plt.savefig(savepath)
    plt.cla()
    plt.clf()
    plt.close()

def createvisualofdistancematrix_old(distancedf, sistergraph, savepath,showfirstnpred=3, numofline=3,figsizelenmultip=0.4):
    """NOT IN USE"""
    #distancematrisinin görsel halini oluştur en koyu kırmızı en possible prediction renk açıldıkça daha düşük oluyor
    #
    distancedf_formatted = distancedf.copy()
    distancedf_formatted.columns = [strmultiline(col,numofline) for col in distancedf_formatted.columns]
    distancedf_formatted.index = [strmultiline(row,numofline) for row in distancedf_formatted.index]
    figsizelen = len(distancedf.columns) * figsizelenmultip
    plt.figure(figsize=(figsizelen, figsizelen), dpi=250)
    ax = sns.heatmap(
        distancedf_formatted,
        annot=True,
        fmt=".4f",
        cmap="Greens",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Distance"},
        annot_kws={"size": 2}
    )
    reds = [mcolors.to_hex(plt.cm.Reds(i)) for i in np.linspace(0.2, 1, showfirstnpred)][::-1]
    #reds = [mcolors.to_hex(mpl.colormaps['Reds'](i)) for i in np.linspace(0.2, 1, checkwithinfirstnpred)][::-1]

    #aşağıda görsel üzerine predleri ve realları işaretleme
    sistercouplesdf = sistergraph.getallpossiblecouplesdf()
    for _, row in sistercouplesdf.iterrows():

        try:
            # real sisterları ekle mavi kare olarak
            row_index = distancedf.index.get_loc(row["sister1"])
            col_index = distancedf.columns.get_loc(row["sister2"])
        except:
            a=5

        ax.add_patch(plt.Rectangle((row_index, col_index), 1, 1, fill=False, edgecolor='blue', lw=1))
        ax.add_patch(plt.Rectangle((col_index, row_index), 1, 1, fill=False, edgecolor='blue', lw=1))

        # pred sisterları ekle kırmızı kare olarak
        # 1.sister'ın pred sisterlarını işaretle
        predsistersof1 = getpredsister(distancedf, row["sister1"], showfirstnpred)
        row_index = distancedf.index.get_loc(row["sister1"])
        col_indexes = [distancedf.columns.get_loc(x) for x in predsistersof1]
        for idx, col_index in enumerate(col_indexes):
            ax.add_patch(plt.Rectangle((col_index + 0.1, row_index + 0.1), 0.8, 0.8, fill=False, edgecolor=reds[idx], lw=1))
            ax.add_patch(plt.Rectangle((row_index + 0.1, col_index + 0.1), 0.8, 0.8, fill=False, edgecolor=reds[idx], lw=1))

        # 2.sister'ın pred sisterlarını işaretle
        predsistersof2 = getpredsister(distancedf,row["sister2"], showfirstnpred)
        row_index = distancedf.index.get_loc(row["sister2"])
        col_indexes = [distancedf.columns.get_loc(x) for x in predsistersof2]
        for idx, col_index in enumerate(col_indexes):
            ax.add_patch(plt.Rectangle((col_index + 0.1, row_index + 0.1), 0.8, 0.8, fill=False, edgecolor=reds[idx], lw=1))
            ax.add_patch(plt.Rectangle((row_index + 0.1, col_index + 0.1), 0.8, 0.8, fill=False, edgecolor=reds[idx], lw=1))

    plt.title("cell vales are distances between row and column images\nblue: realsisters, red: predsisters\ndarkest red is first prediction",fontsize=6)
    plt.xticks(rotation=45, ha="right", fontsize=2)
    plt.yticks(rotation=0, fontsize=2)
    plt.subplots_adjust(left=0.3, bottom=0.3)
    plt.savefig(savepath)
    plt.cla()
    plt.clf()
    plt.close()



def compareandhistcreator(analyserobj:SimpleNamespace,caseid:str,dists):
    """
    BİR ALTTAKİ compareandhistcreator FONKSİYONUNU KULLANSAN DAHA İYİ SANKİ
    ANALYZER ONU KULLANIYOR
    """
    #histogram image
    plt.hist(dists, bins=analyserobj.singlecasehistsbins, color='blue', edgecolor='black', alpha=0.7)
    if hasattr(analyserobj,"sistergraph"):
        #groundtruth varsa analiz içinden çağrılıyorsa yani sistergraph verilmişse onu da bas
        #yoksa salla direkt dist bas
        ranks, rankdists = [], []
        sisters = analyserobj.sistergraph.getsisterof(caseid)
        for x in sisters:
            rank, rankdist = getrankanddistincol(analyserobj.distancedf,caseid, x)
            ranks.append(rank)
            rankdists.append(rankdist)
        for value in rankdists:
            plt.axvline(value, color='red', linestyle='--', linewidth=1)
            plt.text(value, plt.gca().get_ylim()[1] * 0.9, f'{value:.2f}', color='black', ha='center', fontsize=8)
        plt.title(caseid + f"\npred ranks of real sisters={ranks}", fontsize=8)
    plt.ylim([0, analyserobj.ymaxlim])
    plt.savefig(analyserobj.histpath + caseid + ".png")
    #plt.cla()
    #plt.clf()
    plt.close("all")
    #end

    # compare oluştur bunlar solda input sağda predicted sister ortada da inputun gerçek sisterlarının tamamı şeklinde
    #channelcompare'i de aynı anda oluştur en soldaki input çizgüye kadar sisterlar sonrası prediction
    #c compare cc channelcompare kısaltmalarda
    predsisters = getpredsister(analyserobj.distancedf, caseid, analyserobj.showfirstnpred)

    c_imnamesfirstrow = [caseid]
    if hasattr(analyserobj, "sistergraph"): c_imnamesfirstrow+=sisters #groundtruth verilmişse real sisterları da bas ilk satıra

    c_imnamessecondrow = predsisters
    c_numofcols = max(len(c_imnamesfirstrow), len(c_imnamessecondrow))

    cc_imnames = c_imnamesfirstrow + c_imnamessecondrow
    cc_numofcols = len(cc_imnames)
    cc_numofrows = len(analyserobj.imchannels)

    c_fig, c_axes = plt.subplots(2, c_numofcols) #c_ olanların hepsi compare
    if hasattr(analyserobj, "sistergraph"): c_fig.suptitle(f"pred ranks of real sisters={ranks}", fontsize=6)

    cc_fig, cc_axes = plt.subplots(cc_numofrows, len(cc_imnames)) #cc_ olanların hepsi channelcompare
    if hasattr(analyserobj, "sistergraph"): cc_fig.suptitle(f"pred ranks of real sisters={ranks}", fontsize=6)

    # real sisterları ekle ilk satırda en soldaki sorgulamayı yaptığımız
    for idx, imname in enumerate(c_imnamesfirstrow):
        im, _ = analyserobj.dataloader.getcaseidimmeta(imname)
        im = np.squeeze(im["im"].values[0],axis=0)*255
        imtitle =strmultiline(imname,analyserobj.numofline) #birkaç satıra çevrilmiş caseid

        c_axes[0, idx].imshow(nptodisplayable(im))
        c_axes[0, idx].axis('off')
        c_axes[0, idx].set_title(imtitle, fontsize=6)

        for ch in range(cc_numofrows):
            cc_axes[ch, idx].imshow(im[ch],cmap='gray', vmin=0, vmax=255)
            if ch==0: cc_axes[ch, idx].set_title(imtitle, fontsize=6)
            if idx==0: #ylabel gibi channel name ekle ama ylabel değil satıra direkt
                y_pos = (cc_axes[ch, 0].get_position().y0 + cc_axes[ch, 0].get_position().y1) / 2
                cc_fig.text(0.02, y_pos, analyserobj.imchannels[ch], fontsize=6, va="top", ha="center",rotation=90)
                #cc_axes[ch, idx].set_ylabel(analyserobj.imchannels[ch], fontsize=6)
            cc_axes[ch, idx].axis('off')

    #cc_ için predler başlayacak dikine çizgi çek
    # Seçilen sütunların sınırlarını al
    left_col_right = cc_axes[0, len(c_imnamesfirstrow) - 1].get_position().x1  # k. sütunun sağ kenarı
    right_col_left = cc_axes[0, len(c_imnamesfirstrow)].get_position().x0  # k+1. sütunun sol kenarı
    # En üst satırın üst sınırı ve en alt satırın alt sınırını hesapla
    top_y = cc_axes[0, 0].get_position().y1  # İlk satırın üst kenarı
    bottom_y = cc_axes[-1, 0].get_position().y0  # Son satırın alt kenarı
    # Orta noktayı hesapla
    middle_x = (left_col_right + right_col_left) / 2
    # Çizgiyi ekle (figür koordinat sistemine göre)
    cc_fig.add_artist(plt.Line2D([middle_x, middle_x], [bottom_y, top_y],transform=cc_fig.transFigure, color="blue", linewidth=1))
    #end

    # pred sisterları ekle ikincisatırda en soldaki modelin en yakın verdiği pred sağa doğru ilk görsele yani sorgulanana olan mesafe artıyor
    for idx, imname in enumerate(c_imnamessecondrow):
        im, _ = analyserobj.dataloader.getcaseidimmeta(imname)
        im = np.squeeze(im["im"].values[0],axis=0)*255
        imtitle=strmultiline(imname,analyserobj.numofline)

        c_axes[1, idx].imshow(nptodisplayable(im))
        c_axes[1, idx].axis('off')
        c_axes[1, idx].set_title(imtitle, fontsize=6)

        for ch in range(cc_numofrows):
            cc_axes[ch, len(c_imnamesfirstrow)+idx].imshow(im[ch],cmap='gray', vmin=0, vmax=255)
            if ch==0: cc_axes[ch, len(c_imnamesfirstrow)+idx].set_title(imtitle, fontsize=6)
            cc_axes[ch, len(c_imnamesfirstrow)+idx].axis('off')


    # kullanılmayanları kapat
    for x in range(c_numofcols - len(c_imnamesfirstrow)): c_axes[0, x + len(c_imnamesfirstrow)].axis('off')
    for x in range(c_numofcols - analyserobj.showfirstnpred): c_axes[0, 1 + analyserobj.showfirstnpred].axis('off')

    c_fig.savefig(analyserobj.comparepath + caseid + ".png")
    cc_fig.savefig(analyserobj.channelcomparepath + caseid + ".png")

    #plt.cla()
    #plt.clf()
    #plt.close(c_fig)
    #plt.close(cc_fig)
    plt.close("all")

def compareandhistcreatoropt(a:SimpleNamespace):

    #histogram image
    plt.hist(a.distances, bins=a.singlecasehistsbins, color='blue', edgecolor='black', alpha=0.7)
    if hasattr(a,"sisterswithrankanddist"):
        #groundtruth varsa analiz içinden çağrılıyorsa yani sistergraph verilmişse onu da bas
        #yoksa salla direkt dist bas
        ranks=[]
        sistercaseids = []
        for sistercaseid, (rank,dist) in a.sisterswithrankanddist:
            plt.axvline(dist, color='red', linestyle='--', linewidth=1)
            plt.text(dist, plt.gca().get_ylim()[1] * 0.9, f'{dist:.2f}', color='black', ha='center', fontsize=8)
            ranks.append(rank)
            sistercaseids.append(sistercaseid)
        plt.title(a.caseid + f"\npred ranks of real sisters={ranks}", fontsize=8)
    plt.ylim([0, a.ymaxlim])
    plt.savefig(a.histpath / (a.caseid + ".png"))
    #plt.cla()
    #plt.clf()
    plt.close("all")
    #end

    # compare oluştur bunlar solda input sağda predicted sister ortada da inputun gerçek sisterlarının tamamı şeklinde
    #channelcompare'i de aynı anda oluştur en soldaki input çizgüye kadar sisterlar sonrası prediction
    #c compare cc channelcompare kısaltmalarda

    c_imnamesfirstrow = [a.caseid]
    if hasattr(a, "sisterswithrankanddist"): c_imnamesfirstrow+=sistercaseids #groundtruth verilmişse real sisterları da bas ilk satıra

    c_imnamessecondrow = a.sisterpreds
    c_numofcols = max(len(c_imnamesfirstrow), len(c_imnamessecondrow))

    cc_imnames = c_imnamesfirstrow + c_imnamessecondrow
    cc_numofcols = len(cc_imnames)
    cc_numofrows = len(a.imchannels)

    c_fig, c_axes = plt.subplots(2, c_numofcols) #c_ olanların hepsi compare
    if hasattr(a, "sisterswithrankanddist"): c_fig.suptitle(f"pred ranks of real sisters={ranks}", fontsize=6)

    cc_fig, cc_axes = plt.subplots(cc_numofrows, len(cc_imnames)) #cc_ olanların hepsi channelcompare
    if hasattr(a, "sisters"): cc_fig.suptitle(f"pred ranks of real sisters={ranks}", fontsize=6)

    # real sisterları ekle ilk satırda en soldaki sorgulamayı yaptığımız
    for idx, imname in enumerate(c_imnamesfirstrow):
        im, _ = a.dataloader.getcaseidimmeta(imname)
        im = np.squeeze(im["im"].values[0],axis=0)*255
        imtitle =strmultiline(imname,a.numofline) #birkaç satıra çevrilmiş caseid

        c_axes[0, idx].imshow(nptodisplayable(im))
        c_axes[0, idx].axis('off')
        c_axes[0, idx].set_title(imtitle, fontsize=6)

        for ch in range(cc_numofrows):
            cc_axes[ch, idx].imshow(im[ch],cmap='gray', vmin=0, vmax=255)
            if ch==0: cc_axes[ch, idx].set_title(imtitle, fontsize=6)
            if idx==0: #ylabel gibi channel name ekle ama ylabel değil satıra direkt
                y_pos = (cc_axes[ch, 0].get_position().y0 + cc_axes[ch, 0].get_position().y1) / 2
                cc_fig.text(0.02, y_pos, a.imchannels[ch], fontsize=6, va="top", ha="center",rotation=90)
                #cc_axes[ch, idx].set_ylabel(analyserobj.imchannels[ch], fontsize=6)
            cc_axes[ch, idx].axis('off')

    #cc_ için predler başlayacak dikine çizgi çek
    # Seçilen sütunların sınırlarını al
    left_col_right = cc_axes[0, len(c_imnamesfirstrow) - 1].get_position().x1  # k. sütunun sağ kenarı
    right_col_left = cc_axes[0, len(c_imnamesfirstrow)].get_position().x0  # k+1. sütunun sol kenarı
    # En üst satırın üst sınırı ve en alt satırın alt sınırını hesapla
    top_y = cc_axes[0, 0].get_position().y1  # İlk satırın üst kenarı
    bottom_y = cc_axes[-1, 0].get_position().y0  # Son satırın alt kenarı
    # Orta noktayı hesapla
    middle_x = (left_col_right + right_col_left) / 2
    # Çizgiyi ekle (figür koordinat sistemine göre)
    cc_fig.add_artist(plt.Line2D([middle_x, middle_x], [bottom_y, top_y],transform=cc_fig.transFigure, color="blue", linewidth=1))
    #end

    # pred sisterları ekle ikincisatırda en soldaki modelin en yakın verdiği pred sağa doğru ilk görsele yani sorgulanana olan mesafe artıyor
    for idx, imname in enumerate(c_imnamessecondrow):
        im, _ = a.dataloader.getcaseidimmeta(imname)
        im = np.squeeze(im["im"].values[0],axis=0)*255
        imtitle=strmultiline(imname,a.numofline)

        c_axes[1, idx].imshow(nptodisplayable(im))
        c_axes[1, idx].axis('off')
        c_axes[1, idx].set_title(imtitle, fontsize=6)

        for ch in range(cc_numofrows):
            cc_axes[ch, len(c_imnamesfirstrow)+idx].imshow(im[ch],cmap='gray', vmin=0, vmax=255)
            if ch==0: cc_axes[ch, len(c_imnamesfirstrow)+idx].set_title(imtitle, fontsize=6)
            cc_axes[ch, len(c_imnamesfirstrow)+idx].axis('off')


    # kullanılmayanları kapat
    for x in range(c_numofcols - len(c_imnamesfirstrow)): c_axes[0, x + len(c_imnamesfirstrow)].axis('off')
    for x in range(c_numofcols - a.showfirstnpred): c_axes[0, 1 + a.showfirstnpred].axis('off')

    c_fig.savefig(a.comparepath / (a.caseid + ".png") )
    cc_fig.savefig(a.channelcomparepath / (a.caseid + ".png") )

    #plt.cla()
    #plt.clf()
    #plt.close(c_fig)
    #plt.close(cc_fig)
    plt.close("all")

