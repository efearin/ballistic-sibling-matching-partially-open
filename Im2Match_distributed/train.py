import sys
import os
import ast
import argparse

"""
export CUDA_VISIBLE_DEVICES=0 
kullan konsoldan öncelikle tüm makinalarda aynısını kullan tek gpu var hepsinde 
tüm makinalarda 
cd balistika/Im2Match_distributed 
ile klasöre gir 
main için
torchrun #TODO: burayı düzelt
workerlar için 
torchrun 

"""

def parserforafter(after:str="train.py"):
    """
    train.py sonrasında yazılan argümanlar için bu
    argümanların boşluksız olması lazım --batch=30 mesela örnek olarak
    Returns:

    """
    args = sys.argv #tüm argümanları al

    args=args[args.index(after):] #train.py sonrası önemli benim için öncesi torchrun parametreleri
    print(f"args: {args}")
    args_dict = {}

    # Tüm argümanları dolaş ve -- ile başlayanları al
    for arg in args:
        if arg.startswith("--"):
            key,val =arg.split('=', 1)
            key = key[2:]  # '--' kısmını atıyoruz
            try:
                val = ast.literal_eval(val) #type'ını stirngten çevir olması gereken ne ise ona
            except:
                pass #çeviremiyorsa string olarak kalsın ip gibi noktalı değerler gelince string olarak tutmalı zaten
            args_dict[key] = val
    print(f"args_dict: {args_dict}")
    return args_dict


if __name__ == "__main__":
    """
    argümanların boşluksız olması lazım --batch=30 mesela örnek olarak
    conf içindeki tüm independent variable'lar args olarak verilebilir örnek aşağıdaki
    f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && conda activate base && torchrun --rdzv_id=456 --rdzv_backend=c10d --rdzv_endpoint=<rdzvaddr>:29400  train.py --trainid=40 > output.txt 2> error.txt"
    """

    #socket.gethostbyname = lambda x: x  # IP adresi çözümlemesini kapatır

    # Mevcut dizini al ve sys.path'e ekle
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)

    parent_dir = os.path.dirname(current_dir) #Im2Match'e erişebilmek için bu sadece
    sys.path.append(parent_dir)

    from Im2Match.train.config import Config
    from train.procedures.procedure import main as procedure
    from distributedconfig import DistributedConfig # Im2Match dependency var ondan burada yukarı taşıma

    trainconfkwargs = parserforafter()

    distributedconf = DistributedConfig(noderank=trainconfkwargs["noderank"], allnodeaddrs=trainconfkwargs["allnodeaddrs"])

    procedure(distributedconf,Config(**trainconfkwargs))

