import os
from copy import deepcopy
import subprocess
import netifaces
import getpass
import argparse

from utils import *


def unifyamongnodes(path:str ,allnodeaddrs:list[str],unifytype:str="cyclic"):
    """
    dışarıdan ilk bunu çalıştıracak bu tüm makinalarda augselfunify çalıştıracak augselfunify da spreadfile ile yayacak tüm makinalara
    dışarıdan allnodeaddrs içindeki herhangi bir makinadan bu çağırılabilir
    Args:
        augpath: home based yine bu tabi
        targetaddr:

    Returns:

    """

    selfaddr = getpass.getuser() + "@" + netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    filepath = os.path.dirname(__file__)
    home = os.path.expanduser("~") + "/"
    homepath = home + path + "/"

    print(f"unifyamongnodes @ {selfaddr} -> path:{path}, allnodeaddrs:{allnodeaddrs}")

    ###########
    ##zip all files on machines first
    def zipfilestobespread(addr):

        if addr == selfaddr:
            print(f"unifyamongnodes @ {addr} -> num of file in path before zip {len(os.listdir(homepath))}")
            subprocess.run(f"zip -r {path}/{addr}.zip {path}/.", cwd=home, check=True, shell=True) #yoldaki alt klasörler dahil her şeyi ziple
            #subprocess.run(f"zip {homepath}/{selfaddr}.zip * -x '*.zip'", cwd=homepath, check=True, shell=True) #.zip dışındaki her şeyi ziple

        else:
            conn = getsshclientbyaddr(addr)
            numoffilesbeforezip = conn.run(f'find {path} -type f | wc -l', hide=True).stdout.strip()
            print(f"unifyamongnodes @ {addr} -> num of file in path before zip {numoffilesbeforezip}")
            with conn.cd(home): conn.run(f"zip -r {path}/{addr}.zip {path}/.", hide=True, warn=True) #yoldaki alt klasörler dahil her şeyi ziple
            #conn.run(f"zip {homepath}/{selfaddr}.zip * -x '*.zip'", cwd=homepath, hide=True,warn=True) #.zip dışındaki her şeyi ziple
            conn.close()

    threads = []
    for addr in allnodeaddrs:
        thread = threading.Thread(target=zipfilestobespread, args=(addr,))
        threads.append(thread)
        thread.start()

    # Tüm işlemleri bekle
    for thread in threads:
        thread.join()

    #############
    ##spread

    if unifytype=="cyclic":
        cyclic(path,allnodeaddrs)
    elif unifytype=="spread":
        spread(path,allnodeaddrs)

    ##############
    ##unzip all


    def unzipall(addr):

        if addr == selfaddr:
            print(f"unifyamongnodes @ {addr} -> num of file in path before unzip {len(os.listdir(homepath))}")
            for zipfile in [x for x in allnodeaddrs if x != addr]:
                subprocess.run(f"unzip -o {path}/{zipfile}.zip", cwd=home, shell=True, check=True)
                subprocess.run(f"rm {path}/{zipfile}.zip", cwd=home, shell=True, check=True)

            subprocess.run(f"rm {path}/{addr}.zip", cwd=home, shell=True, check=True)
            print(f"unifyamongnodes @ {addr} -> num of file in path after unzip and remove of zip files {len(os.listdir(homepath))}")

        else:
            conn = getsshclientbyaddr(addr)
            numoffilesbeforezip = conn.run(f'find {path} -type f | wc -l', hide=True).stdout.strip()
            print(f"unifyamongnodes @ {addr} -> num of file in path before unzip {numoffilesbeforezip}")
            for zipfile in [x for x in allnodeaddrs if x != addr]:
                with conn.cd(home): conn.run(f"unzip -o {path}/{zipfile}.zip", hide=True, warn=True)
                with conn.cd(home):conn.run(f"rm {path}/{zipfile}.zip", hide=True, warn=True)
            with conn.cd(home):conn.run(f"rm {path}/{addr}.zip", hide=True, warn=True)
            numoffilesbeforezip = conn.run(f'find {path} -type f | wc -l', hide=True).stdout.strip()
            print(f"unifyamongnodes @ {addr} -> num of file in path after unzip and remove of zip files {numoffilesbeforezip}")
            conn.close()

    #unziple tüm parçaları
    threads = []
    for addr in allnodeaddrs:
        thread = threading.Thread(target=unzipall, args=(addr,))
        threads.append(thread)
        thread.start()

    # Tüm işlemleri bekle
    for thread in threads:
        thread.join()

    print(f"unifyamongnodes @ {selfaddr} -> num of file in path after unzip en remove of zip files {len(os.listdir(homepath))}")

def cyclic(path,allnodeaddrs):

    selfaddr = getpass.getuser() + "@" + netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    filepath = os.path.dirname(__file__)
    home = os.path.expanduser("~") + "/"
    homepath = home + path + "/"

    filepieceslist = allnodeaddrs

    def filetonext(addr,toaddr,filepiece):
        if addr == selfaddr:
            subprocess.run(f"~/anaconda3/bin/conda run -n base && python filetonext.py --toaddr {toaddr} --path {path}/{filepiece}.zip",
                           cwd= filepath , shell=True)
        else:
            startxinyatz("filetonext.py", filepath, addr, killallbeforestart=False, args=f"--toaddr {toaddr} --path {path}/{filepiece}.zip")

    for _ in range(len(allnodeaddrs)-1):

        threads = []
        for addr in allnodeaddrs:
            thread = threading.Thread(target=filetonext,
                                      args=(addr, allnodeaddrs[(allnodeaddrs.index(addr)+1)%len(allnodeaddrs)] ,
                                            filepieceslist[allnodeaddrs.index(addr)],))
            threads.append(thread)
            thread.start()

        # Tüm işlemleri bekle
        for thread in threads:
            thread.join()

        filepieceslist = filepieceslist[-1:] + filepieceslist[:-1]

def spread(path,allnodeaddrs):

    selfaddr = getpass.getuser() + "@" + netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    filepath = os.path.dirname(__file__)
    home = os.path.expanduser("~") + "/"
    homepath = home + path + "/"

    def filetoall(addr,allnodeaddrs):
        if addr == selfaddr:
            subprocess.run(f"~/anaconda3/bin/conda run -n base && python spreadfromsinglenode.py "
                           f"--paths {path}/{addr}.zip --targetaddrs {" ".join(allnodeaddrs)}",
                           cwd= filepath , shell=True)
        else:
            startxinyatz("spreadfromsinglenode.py", filepath, addr, killallbeforestart=False,
                         args=f"--paths {path}/{addr}.zip --targetaddrs {" ".join(allnodeaddrs)}")

    threads = []
    allnodeaddrsorder = deepcopy(allnodeaddrs)
    for addr in allnodeaddrs:
        thread = threading.Thread(target=filetoall, args=(addr, allnodeaddrsorder,))
        threads.append(thread)
        thread.start()
        allnodeaddrsorder=allnodeaddrsorder[1:] + allnodeaddrsorder[:1]

    # Tüm işlemleri bekle
    for thread in threads:
        thread.join()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--allnodeaddrs", type=str, nargs="+", help="all nodes addresses in torchrun")
    parser.add_argument("--path", type=str, help="tek bir folder yolu olmalı")
    parser.add_argument("--unifytype", default="cyclic", type=str, help="cyclic ise dönerek yapıyor en güvenli bu\n"
                                                                        "spread ise spreadfromsinglenode çalıştırıyor tüm nodelarda veri kaybı olabilir")
    args = parser.parse_args()

    unifyamongnodes(path=args.path,allnodeaddrs=args.allnodeaddrs,unifytype=args.unifytype)