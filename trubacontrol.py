
from TrubaContol.functions import Functions

"""
verimlerini izlemek için işlerin
seff <JOBID> 
"""

""" kodu kullanmayıp sbatch ile manuel çalıştıracaksan
    balistika'nin içindeki spesifik projeye girmek lazım 
    girip ordan çağır ilgili sh'ı Im2Match'in içine gir ve çalıştır mesela Im2Match/train.py'ı
"""

"""
Erken bitmesi gereken iş var ise attack fonksiyonu üzerinden çalıştır
debug kuyruk pahalı ve süreli ama süre bittiğinde iş bitmemişse tekrar kuyruğa hemen yolluyor 
kaldığı yerden devam ediyor
"""


prj="Im2Match_analyze"
#prj="Im2Match_preprocess"
#ex: Im2Match_train

with Functions() as f :
    f.queueoccupancy() #kuyrukları ve doluluk oranlarını basıyor

    #f.deleteremoteresults("*") # you can give a list of folder names too
    #f.sendcodetoremote(prj) # önceki kodu da siliyo bu
    #f.pullresults(runid=16,onlyfolders=["outputs","result","model"],onlymissingfiles=True)

    f.startremoterun(prj,includedatatohome2scratchcopy= False, usesync=False) #start remoterun sendcodetoremote yapıo zaten o da esi kodu silip var olan kodu atıo uzağa sadece bunu çalıştırsan yeter
    f.printqueuestatus()# kuyruğa koyduğun iş bekliyor mu çalışıyor mu kontrol etmek için

    #pruneremoteoutputs(20,after)
    #f.attack(prj,numofattack=4,chckmin=0.5) # atağın içinde sendcode var send code da önceki kodu silip yenisini yolluyo direkt
    #f.tolerantwaituntilnoremotejob(chckmin=0.5)