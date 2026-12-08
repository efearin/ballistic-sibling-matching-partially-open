import os
from Im2Match.train.folder import createfolder
from Im2Match.preprocesssubset.utils.configout import ConfigOuter
from Im2Match.modelcompare.Comparer import createtheirdistancedf
import pandas as pd
import pickle
import numpy as np

"""
NOT IN USE NOT COMPLETE
"""


def main(baseaugid=50,subsetid=50,testpercent = 0.1):



    selfpath = os.path.dirname(os.path.abspath(__file__))

    subsetpath =  os.path.join(selfpath, "..","..","..","dataset_offline","preparedsubsets",str(subsetid))
    baseaugpath = os.path.join(selfpath, "..","..","..","dataset_offline","prepared",str(baseaugid))
    raw1000path=os.path.join(selfpath, "..","..","..","dataset_offline","raw","selected_Sisters_3D_1000")

    metadf = pd.read_pickle(os.path.join(baseaugpath,"metadata_raw.pkl"))
    marksdf = pd.read_pickle(os.path.join(baseaugpath,"marks.pkl"))

    calibercaseids = metadf[metadf.caliber == "9 x 19"].caseid
    calibermarks = marksdf[marksdf.caseid.isin(calibercaseids)]
    calibermarks.caseid.to_pickle(subsetpath+"/all.pkl")
    calibermarks.caseid.to_csv(subsetpath + "/all.csv",index=False)
    calibermarks["hasejector"] = ~calibermarks['ejector'].isnull()

    allcaseshasejectorratio = calibermarks["hasejector"].sum()/len(calibermarks)

    #sisterların tamamında ejector var ise hasejector o sister grubu için 1 yoksa 0 çünkü sistem birinde var birinde yoksa ejectorı kullanamayacak matchingte veri olarak
    #train test ayırırken ve oranları buldururken sisterlar olarak kullan
    sistersdf = pd.read_pickle(baseaugpath+"/sisters.pkl")
    msk = sistersdf.isin(calibermarks[calibermarks.hasejector==True].caseid.values) | sistersdf.isna()
    allsistershasejectormsk =msk.all(axis=1)
    sistershasejectorratio = allsistershasejectormsk.sum()/len(allsistershasejectormsk)

    testsetlen = int(testpercent*len(sistersdf))

    allcasesfrom1000 = [f for f in os.listdir(raw1000path) if os.path.isdir(os.path.join(raw1000path, f))]

    sistersdf = sistersdf.sample(frac=1, random_state=0).reset_index(drop=True)

    theirdistancedf = createtheirdistancedf()

    #TODO: burada kalındı aşağıdaki getsistersclosenessfonksiyonuna gidip gelicek bu hangi sisterların sisterlıklarını bulmak zor kolay ayırabilmek için

    sistersdffrom1000 = sistersdf[sistersdf.isin(allcasesfrom1000)[0]]
    mskfrom1000 = sistersdffrom1000.isin(calibermarks[calibermarks.hasejector==True].caseid.values) | sistersdffrom1000.isna()
    allsistershasejectormskfrom1000 =mskfrom1000.all(axis=1)

    testsethasejetors = sistersdffrom1000[allsistershasejectormskfrom1000][:int(testsetlen*sistershasejectorratio)] #tüm sisterları ejector olanlar
    testsetnoejectors = sistersdffrom1000[~allsistershasejectormskfrom1000][:testsetlen-len(testsethasejetors)] #tüm sisterları has ejector olamayanlar
    testset = pd.concat([testsetnoejectors,testsethasejetors]).reset_index(drop=True)
    testset = testset.sample(frac=1, random_state=0).reset_index(drop=True)
    testset.stack().reset_index(drop=True).to_pickle(subsetpath+"/test.pkl")
    testset.stack().reset_index(drop=True).to_csv(subsetpath + "/test.csv",index=False)


    with open(subsetpath+"/readme.txt", "w", encoding="utf-8") as dosya:
        dosya.write(f"baseaugid: {baseaugid}\n"
                    f"kullanılan procedure: {os.path.abspath(__file__)}\n"
                    f"kalibre olarak sadece 9x19 alındı\n"
                    f"testpercent: {testpercent}\n"
                    f"tüm kovanların hasejector oranı: {allcaseshasejectorratio}\n"
                    f"sisters datasetinde bir sister grubundaki tüm kovanların has ejector olma oranı: {sistershasejectorratio}\n"
                    f"test seti oluşturulurken hasejector oranı korundu ama sister grubundaki tüm kovanlarda has ejector olma oranıyla korundu\n"
                    f"sebebi: bir sister couple düşünelim birinde ejector var diğerinde yok modele match için ejector tarafından eşleşme verisi zaten gelemeyecek\n"
                    f"o yüzden tüm sisterlarda has ejector var mı verisi asıl önemli olan\n"
                    f"test set 1000 olan veri setinden seçildi\n"
                    f"sebebi: sadece 1000 olan sette balistika'nın yakınlık sonuçları var diğerlerinde yok")

    ##confs out
    confdict = {"subsetid":subsetid,"procedure": os.path.abspath(__file__),"baseaugid":baseaugid,"testpercent":testpercent}
    with open(subsetpath + "/config.dict", 'wb') as file:
        pickle.dump(confdict, file)
    with open(subsetpath + "/config.txt", 'w') as file:
        # Listeyi satır satır dosyaya yaz
        for key, val in confdict.items():
            file.write(key + ": " + str(val) + '\n')
    # end

def getsisterscloseness(sisterdf,distancedf,typeofsimplification = "max"):
    """
    sisterdfdeki her bir satırdaki sisterları alıyor o ikililerin yakınlıklarını topluyor birbirine distancedf'den
    bu toplanan distancelerin en uzaklıkların typeofsimplification olanını alıyor o sisterlar için
    mesela max ise birbirine en uzak olan ikili ne kadar uzak onu alıyor sonra bundan zor ve kolay olarak ikiye ayrılcak sisterlar
    zor ve kolay satısını aynı tutmak için test train set içinde ama bu tabi balistika baz alınarak yapılıyor aslında bizim modelin zor kolay dedikleri arasında yapılabilir
    bir de onu ekle mesela
    Args:
        sisterdf:
        distancedf:
        typeofsimplification:

    Returns:

    """
    pass