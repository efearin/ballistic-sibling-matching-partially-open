import argparse
import netifaces
import getpass
import subprocess
from utils import *

def unifyaugs(path ,allnodeaddrs,unifytype="cyclic"):
    """
    bunu dışarıdan çağırma unifyaugs çağıracak bunu sadece
    Args:
        path: home'dan gibi olmalı yol oath of augmentation ex: balistika/dataset_offline/prepared/0
        targetaddr:

    Returns:

    """

    selfaddr = getpass.getuser() + "@" + netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    filepath = os.path.dirname(__file__)
    home = os.path.expanduser("~") + "/"
    homepath = home + path + "/"

    #allauglogs dosyası oluştursun herkes ve kendilerininkini içine koysunlar sonra da augloglarını spread etsinler

    def createallauglogs(addr):

        logs2spread = [f"{path}/allauglogs/{addr}_auglog.pkl", f"{path}/allauglogs/{addr}_auglog.csv"]

        print(f"unifyauglogs @ {selfaddr} -> logs2spread:{logs2spread}, allnodeaddrs:{allnodeaddrs}")

        if addr == selfaddr:
            subprocess.run(f"mkdir -p {path}/allauglogs", cwd=home, check=True, shell=True)
            subprocess.run(f"cp {path}/auglog.pkl {logs2spread[0]}", cwd=home, check=True, shell=True)
            subprocess.run(f"cp {path}/auglog.csv {logs2spread[1]}", cwd=home, check=True, shell=True)
            subprocess.run(f"~/anaconda3/bin/conda run -n base && "
                           f"python spreadfromsinglenode.py "
                           f"--paths {" ".join(logs2spread)} "
                           f"--targetaddrs {" ".join(allnodeaddrs)} --delifexists=False",
                           cwd=filepath, check=True, shell=True)
        else:
            conn = getsshclientbyaddr(addr)
            conn.run(f"mkdir -p {path}/allauglogs", hide=True, warn=True)
            conn.run(f"cp {path}/auglog.pkl {logs2spread[0]}", hide=True, warn=True)
            conn.run(f"cp {path}/auglog.csv {logs2spread[1]}", hide=True, warn=True)
            startxinyatz("spreadfromsinglenode.py",filepath,addr,killallbeforestart=False,
                         args=f"--paths {" ".join(logs2spread)} --targetaddrs {" ".join(allnodeaddrs)} --delifexists=False")
            conn.close()

    threads = []
    for addr in allnodeaddrs:
        thread = threading.Thread(target=createallauglogs, args=(addr,))
        threads.append(thread)
        thread.start()

    # Tüm işlemleri bekle
    for thread in threads:
        thread.join()

    ########
    #tüm augloglar allauglogs içinde toplanınca hepsini birleştir path içindeki auglogun adını güncelle ve yeni olanı auglog adıyla yaz

    def concatallauglogs(addr):

        if addr == selfaddr:
            subprocess.run(f"~/anaconda3/bin/conda run -n base && "
                           f"python concatallauglogs.py "
                           f"--path {path} ",
                           cwd=filepath, check=True, shell=True)
        else:
            conn = getsshclientbyaddr(addr)
            startxinyatz("concatallauglogs.py",filepath,addr,killallbeforestart=False,
                         args=f"--path {path}")
            conn.close()

    threads = []
    for addr in allnodeaddrs:
        thread = threading.Thread(target=concatallauglogs, args=(addr,))
        threads.append(thread)
        thread.start()

    # Tüm işlemleri bekle
    for thread in threads:
        thread.join()



    ########
    #Tüm görselleri inps içindeki unify et
    subprocess.run(f"~/anaconda3/bin/conda run -n base && python unifyamongnodes.py "
                   f"--path {path}/inps "
                   f"--allnodeaddrs {" ".join(allnodeaddrs)}",
                   cwd=filepath, check=True, shell=True)

    #Şimdi de augmentationlar spread edilsin
    # def augstoall(addr):
    #     if addr == selfaddr:
    #         subprocess.run(f"~/anaconda3/bin/conda run -n base && python unifyamongnodes.py "
    #                        f"--path {path}/inps "
    #                        f"--allnodeaddrs {" ".join(allnodeaddrs)}",
    #                        cwd=filepath,check=True, shell=True)
    #     else:
    #         conn = getsshclientbyaddr(addr)
    #         startxinyatz("unifyamongnodes.py", filepath, addr,
    #                      args=f"--path {path}/inps "
    #                           f"--allnodeaddrs {" ".join(allnodeaddrs)}", killallbeforestart=False)
    #         conn.close()
    #
    # threads = []
    # for addr in allnodeaddrs:
    #     thread = threading.Thread(target=augstoall, args=(addr,))
    #     threads.append(thread)
    #     thread.start()
    #
    # # Tüm işlemleri bekle
    # for thread in threads:
    #     thread.join()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--allnodeaddrs", type=str, nargs="+", help="all nodes addresses in torchrun")
    parser.add_argument("--path", type=str, help="augpath from home location ex: balistika/dataset_offline/prepared/0")
    parser.add_argument("--unifytype", default="cyclic", type=str, help="cyclic ise dönerek yapıyor en güvenli bu\n"
                                                                        "spread ise spreadfromsinglenode çalıştırıyor tüm nodelarda veri kaybı olabilir")
    args = parser.parse_args()

    unifyaugs(args.path,args.allnodeaddrs,args.unifytype)