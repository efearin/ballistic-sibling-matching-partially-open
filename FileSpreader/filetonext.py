import argparse
import netifaces
import getpass
from utils import *

"""
unifyamongnodes kullanıyor bunu sadece
"""

def filetonext(path, toaddr):
    localaddr = getpass.getuser() + "@"+netifaces.ifaddresses('eno1')[netifaces.AF_INET][0]['addr']
    print(f"filetonext @ {localaddr} -> path:{path}, toaddr:{toaddr}")
    home = os.path.expanduser("~") + "/"
    conn= getsshclientbyaddr(toaddr)
    conn.put(home+path,path)
    conn.close()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--toaddr", type=str, help="all nodes addresses in torchrun")
    parser.add_argument("--path", type=str, help="augpath from home location")
    args = parser.parse_args()

    filetonext(args.path,args.toaddr)