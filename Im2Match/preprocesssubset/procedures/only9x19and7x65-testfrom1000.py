import os
from Im2Match.train.folder import createfolder
from Im2Match.preprocesssubset.utils.configout import ConfigOuter
import pandas as pd
import pickle
import numpy as np

def main(baseaugid=50,subsetid=50,testpercent = 0.1, valpercent=0):

    selfpath = os.path.dirname(os.path.abspath(__file__))

    subsetpath =  os.path.join(selfpath, "..","..","..","dataset_offline","preparedsubsets",str(subsetid))
    baseaugpath = os.path.join(selfpath, "..","..","..","dataset_offline","prepared",str(baseaugid))
    raw1000path = os.path.join(selfpath, "..","..","..","dataset_offline","raw","selected_Sisters_3D_1000")

    metadf = pd.read_pickle(os.path.join(baseaugpath,"metadata_raw.pkl"))
    sistersdf = pd.read_pickle(baseaugpath + "/sisters.pkl")
    sistersdf=sistersdf.sample(frac=1, random_state=0).reset_index(drop=True)

    allcasesfrom1000 = [f for f in os.listdir(raw1000path) if os.path.isdir(os.path.join(raw1000path, f))]

    alllist = []
    testlist=[]
    vallist=[]
    for c in ["9 x 19", "9 x 19 Glock", "7.65 x 17"]:
        ccaseids = metadf[metadf.caliber==c].caseid
        csistersdf = sistersdf[(sistersdf.isin(ccaseids.tolist()) | sistersdf.isna()).all(axis=1)]
        c1000sistersdf = csistersdf[(csistersdf.isin(allcasesfrom1000) | csistersdf.isna()).all(axis=1)]

        alllist.append(csistersdf.stack().reset_index(drop=True))

        testend = len(csistersdf)*testpercent
        testlist.append(c1000sistersdf[:int(testend)].stack().reset_index(drop=True))
        if valpercent!=0:
            valend = testend+len(csistersdf) * valpercent
            vallist.append(c1000sistersdf[int(testend):int(valend)].stack().reset_index(drop=True))

    allcaseids = pd.concat(alllist).reset_index(drop=True)
    allcaseids.to_pickle(subsetpath+"/all.pkl")
    allcaseids.to_csv(subsetpath + "/all.csv",index=False)

    testset = pd.concat(testlist).reset_index(drop=True)
    testset = testset.sample(frac=1, random_state=0).reset_index(drop=True)
    testset.reset_index(drop=True).to_pickle(subsetpath+"/test.pkl")
    testset.reset_index(drop=True).to_csv(subsetpath + "/test.csv",index=False)

    if valpercent!=0:
        valset = pd.concat(testlist).reset_index(drop=True)
        valset = valset.sample(frac=1, random_state=0).reset_index(drop=True)
        valset.reset_index(drop=True).to_pickle(subsetpath + "/val.pkl")
        valset.reset_index(drop=True).to_csv(subsetpath + "/val.csv", index=False)



    with open(subsetpath+"/readme.txt", "w", encoding="utf-8") as dosya:
        dosya.write(f"baseaugid: {baseaugid}\n"
                    f"kullanılan procedure: {os.path.abspath(__file__)}\n"
                    f"kalibre olarak sadece 9x19, 9x19 glock ve 7x65 alındı\n"
                    f"testpercent: {testpercent}\n"
                    f"valpercent: {valpercent}\n"
                    f"9x19, 9x19 glock ve 7x65 alındı sadece bunlarmış asıl %90 caselerin \n"
                    f"df içinde de toplam 2456 caseid var 1471 9x19, 628 7.65x17, 9x19 glock 138\n"
                    f"ejector en son kullanılan alanmış. önce firepin sonra breach face en son ejector ve bazılarında aceleyle işaretlenmemiş olabilirmiş.\n"
                    f"bu yüzden ejectora tüm sisterların sahip olma oranı korunmadı test ve val set içinde.\n"
                    f"ayrıca zaten mesela bir grup mermi var 3'lü diğer grup 4'lü bu grrubun kardeşliği 1. gruptan 2. mermi ile ikinci gruptan 3. mermiden yakalanmış ve ejector asıl kontrol edilmiş olsun mesela.\n"
                    f"ama bize verirken ikili kardeşlik ilk grubun 1. mermisi ile ikinci grubun 3. mermisini vermişler mesela ve 1. gruptan verilenin ejector izi işaretlenmemiş bir sebepten. \n"
                    f"bu durumda birinde var birinde yok olarak var zaten haliyle ejectordan bulunmuş olmasına rağmen ejectordan yakalanamaz. Bu yaklaşım patlar ejectoru oran olarak koruma sallandı o yüzden.\n"
                    f"kalibrelerin her birinin test ve val içindeki oranları korundu ama. Glock olan dahil."
                    f"test set 1000 olan veri setinden seçildi\n"
                    f"sebebi: sadece 1000 olan sette balistika'nın yakınlık sonuçları var diğerlerinde yok")

    ##confs out
    confdict = {"subsetid":subsetid,"procedure": os.path.abspath(__file__),"baseaugid":baseaugid,"testpercent":testpercent,"valpercent":valpercent}
    with open(subsetpath + "/config.dict", 'wb') as file:
        pickle.dump(confdict, file)
    with open(subsetpath + "/config.txt", 'w') as file:
        # Listeyi satır satır dosyaya yaz
        for key, val in confdict.items():
            file.write(key + ": " + str(val) + '\n')
    # end


