import time
import pandas as pd
import numpy as np
import os
import time
from .control import Control

class Functions:
    def __enter__(self):
        self.c=Control(setupvpn=False)
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.c.disconnect()

    def pullresults(self,runid,onlyfolders=None,onlymissingfiles=True):
        if not onlymissingfiles: os.mkdir("results/"+str(runid))
        if onlyfolders==None:
            self.c.receive("/truba/home/HIDDEN/IIT2/results/"+str(runid)+"/","results/"+str(runid),onlymissingfiles)
        else:
            for x in onlyfolders:
                if not onlymissingfiles: os.mkdir("results/" + str(runid)+"/"+x+"/")
                self.c.receive("/truba/home/HIDDEN/IIT2/results/"+str(runid)+"/"+x ,"results/"+str(runid)+"/"+x,onlymissingfiles)


    def isremotejob(self):
        """
        remote makinada herhangi bir iş var mı çalışan ya da sırada bekleyen False ise remote makinada iş yok hiç
        @return:
        """
        if self.c.command("squeue -u HIDDEN").count("\n") == 1:return False
        return True

    def waituntilnoremotejob(self,chckmin:float=0.5):
        while self.isremotejob(): time.sleep(chckmin*60)

    def tolerantwaituntilnoremotejob(self,chckmin:float=0.5):
        for _ in range(3):
            try:
                self.waituntilnoremotejob(chckmin)
                break
            except:
                time.sleep(chckmin * 60)
                pass

    def attack(self,prj:str,numofattack:int=5,chckmin:float=0.5):
        for runidx in range(numofattack):

            self.tolerantwaituntilnoremotejob(chckmin)
            if not runidx:self.startremoterun(prj)
            else:self.startremoterunwithoutsendcode(prj)  # ilk çalıştırmadan sonra kod artık orda zaten kodu baştan atmadan çalıştır

            # if self.c.command("squeue -u HIDDEN").count("\n")==1:
            #     if not runidx: self.startremoterun(prj)
            #     else: self.startremoterunwithoutsendcode(prj) #ilk çalıştırmadan sonra kod artık orda zaten kodu baştan atmadan çalıştır
            # while self.c.command("squeue -u HIDDEN").count("\n")>1:
            #     time.sleep(chckmin*60)

    def startremoterun(self,prj:str,includedatatohome2scratchcopy:bool=False,usesync=True):
        """

        Args:
            prj:
            includedatatohome2scratchcopy: data home içinde scratch içinde değilse kopyala onu da diyoruz ilk seferden sonra gerekmiyor
            usesync: sync değilse tamamını silip hedeftekilerin lokaldekileri baştan atıyor yoksa değişimleri yapıyor sadece çok dosya yoksa kullanma

        Returns:

        """


        prjmain,prjrun = prj.split("_")#Im2Match_train

        self.sendcodetoremote()

        if includedatatohome2scratchcopy: #tüm balistika klasörünün içini olduğu gibi at scratche
            if not usesync:
                print(self.c.command("rm -rf " + self.c.scratchpath))
                print(self.c.command(f"cp -r {self.c.homepath} {self.c.scratchpath}"))
            else:
                print(self.c.command(f"rsync -av --delete {self.c.homepath} {self.c.scratchpath}"))
        else:
            print(self.c.command(f"rm -rf {self.c.scratchpath}{prjmain}")) #sadece kod projesini at kalanlar kalsın
            print(self.c.command(f"cp -r {self.c.homepath}{prjmain} {self.c.scratchpath}{prjmain}"))

        print(self.c.command("cd "+ self.c.scratchpath+prjmain+"/; dos2unix "+prjrun+".sh"))
        print(self.c.command("cd "+self.c.scratchpath+prjmain+"/; sbatch " + prjrun + ".sh"))
        #"cd /truba/home/HIDDEN/IIT2/HeartMskFinder/; sbatch HeartMskFinder.sh"

    def startremoterunwithoutsendcode(self,prj:str):
        """ sadece attack'ta kodun zaten orda olduğunu bildiğimiz ilk çalıştırmada sonraki çalıştırmalar için kullan"""
        prjmain, prjrun = prj.split("_")  # Im2Match_train
        print(self.c.command("cd "+self.c.scratchpath + prjmain + "/; sbatch " + prjrun + ".sh"))

    def sendcodetoremote(self):
        #Im2Loc içinde bazen Im2Match flan kullanılıyor ondan ikisini de güncellemeli önemli burası
        for prjmain in ["Im2Loc","Im2Match"]:
            self.c.pathchck(self.c.homepath)
            if self.c.pathchck(f"{self.c.homepath}{prjmain}"): #varsa sil yoksa devam
                self.c.command(f"cd {self.c.homepath}{prjmain}; rm -r *")
            ignores = self.getignores(prjmain)
            self.c.send(prjmain, self.c.homepath+prjmain,ignores=ignores)

    def getignores(self,prjmain:str):
        filename = prjmain+'/truba_ignore' #her proje klasörünün altında bu isimle file saklanıyor
        with open(filename, 'r') as file:
            ignores = file.readlines()
        return [ignore.strip() for ignore in ignores]

    def deleteremoteresults(self,folderstodelete):
        """

        @param folderstodelete: list of folders to delete or "*" to delete all
        @return:
        """
        if folderstodelete=="*":
            self.c.pathchck(self.c.homepath+"results/")
            self.c.command(f"cd {self.c.homepath}results/ ; rm -r *")
            #self.c.command("rm -r /truba/home/HIDDEN/IIT/results/*")
        else:
            for folder in folderstodelete:
                self.c.command(f"cd {self.c.homepath}results/"+folder+"; rm -r *")
                #self.c.command("rm -r /truba/home/HIDDEN/IIT2/results/"+folder)

    def queueoccupancy(self):
        print(self.c.command("lssrv"))
        print(self.c.command("sinfo"))
        print(self.c.command("scontrol show partition"))

    def syncremoteresults(self,folderstosync):
        #TODO: Buradasın
        pass

    def removeremotefoldermatching(self,path,match):
        for x in match:
            self.c.command("cd "+path+"; rm "+str(x)+"-*")

    def printqueuestatus(self):
        print(self.c.command("squeue -u HIDDEN"))

    def pruneremoteoutputs(self,onein,after):
        """
        NOT IN USE Düzenlenmesi lazım baştan
        """
        all = pd.Series(self.c.command("cd /arf/home/HIDDEN/IIT/results/0/model;ls ").split("\n")).str.split("-").str[0].unique()
        all = all[all != ""]
        all=np.sort(all.astype(int))
        all=[x for x in all if x>after]
        stays=[ x  for idx, x in enumerate(all) if ((not idx%onein) or (idx==len(all)-1))]
        delete = [x for x in all if x not in stays]
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/model/",delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/test/", delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/testinp/", delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/testmsk/", delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/val/", delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/valinp/", delete)
        self.removeremotefoldermatching("/arf/home/HIDDEN/IIT/results/0/outputs/valmsk/", delete)