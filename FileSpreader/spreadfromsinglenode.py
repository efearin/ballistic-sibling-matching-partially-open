from math import ceil
from copy import deepcopy
import netifaces
import getpass
import argparse

from utils import *


def spreadfromsinglenode(paths:str | list[str], targetaddrs:str|list[str]=None,delifexists=True):
    """
    zaten labda olan bir bilgisayar üzerinde bu çalıştırılınca diğerlerine dağıtacak kendi üzerindekileri
    Args:
        paths: home path'teymişiz gibi yazılmalı yollar balistika/Im2Match gibi mesela
        targetaddrs: HIDDEN@HIDDEN gibi
        delifexists: folder ise mesela spread edilen daha önceden var ise uzak makinada onu siliyor yüklemeye başlamadan önce
                    ya da silmiyor o uzantıda kalanlar kalıyor

    Returns:

    """
    if targetaddrs=="None": targetaddrs=None
    if type(paths)==str: paths = [paths]
    if targetaddrs is None: targetaddrs = getalives()
    localaddr = getpass.getuser() +"@"+ netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    if localaddr in targetaddrs: targetaddrs.remove(localaddr)
    if type(targetaddrs)==str: targetaddrs = [targetaddrs]

    print(f"spreadfromsinglenode @ {localaddr} -> paths:{paths}, targetaddrs:{targetaddrs}, delifexists:{delifexists}")

    skiptargetaddrs = []
    remainingtargetaddrs = deepcopy(targetaddrs)
    print(f"remaningaddr: {remainingtargetaddrs}")

    homepath = os.path.expanduser("~")+"/"

    for targetaddr in targetaddrs:

        if targetaddr in skiptargetaddrs: continue

        conn = getsshclientbyaddr(targetaddr)

        for path in paths:
            isfolder = os.path.isdir(homepath+path)
            if isfolder:
                if delifexists and conn.run(f"test -e {path}", warn=True).ok: conn.run(f'rm -rf {path}')
                conn.run(f'mkdir -p {path}')
            print(f"localpath: {path}, remotepath: {path}, isfolder: {isfolder}")
            upload(conn,homepath+path,path,isfolder) #home'a gelene kadar aslında bu yani

        conn.close()

        remainingtargetaddrs.remove(targetaddr)
        mididx = ceil(len(remainingtargetaddrs)/2)
        assignedtoremotemachinetargetaddrs = remainingtargetaddrs[mididx:]
        print(f"{assignedtoremotemachinetargetaddrs} assigned to {targetaddr} if empty not assignd although written here")
        skiptargetaddrs+=assignedtoremotemachinetargetaddrs
        remainingtargetaddrs = remainingtargetaddrs[:mididx]
        print(f"remaningaddr: {remainingtargetaddrs}")

        if len(assignedtoremotemachinetargetaddrs)>0:
            startxinyatz("spreadfromsinglenode.py","balistika/FileSpreader",targetaddr,
                         args=f"--paths {' '.join(paths)} "
                              f"--targetaddrs {' '.join(assignedtoremotemachinetargetaddrs)} "
                              f"--delifexists {delifexists}",killallbeforestart=False)





if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", nargs="+", type=str, help="paths to be spread in string as list")
    parser.add_argument("--targetaddrs", nargs="+", type=str, help="target addresses list as string")
    parser.add_argument("--delifexists", type=bool, default=True, help="spread edilen dosya ise ve önceden varsa önce silsin mi ")
    args = parser.parse_args()
    spreadfromsinglenode(paths=args.paths, targetaddrs=args.targetaddrs,delifexists=args.delifexists)