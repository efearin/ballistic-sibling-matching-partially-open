import argparse
import sys
import os



"""
Bu sadece offline augmentation için çağırılmalı online augmentationda buna gerek yok çağırmaya 
distributed olmayan augmenteri online olarak ver
"""

if __name__ == "__main__":
    # Mevcut dizini al ve sys.path'e ekle
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)

    parent_dir = os.path.dirname(current_dir) # Im2Match'e erişebilmek için bu sadece
    sys.path.append(parent_dir)

    from preprocess.augmenter import main
    from distributedconfig import DistributedConfig # Im2Match dependency var ondan burada yukarı taşıma

    print(f"sys.argv: {sys.argv}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--allnodeaddrs", type=str, nargs="+", help="all nodes addresses in torchrun")
    parser.add_argument("--noderank", type=int, help="noderank in torchrun")
    args = parser.parse_args()

    print(f"allnodeaddrs: {args.allnodeaddrs} noderank {args.noderank}")

    distributedconfig = DistributedConfig(noderank=args.noderank, allnodeaddrs=args.allnodeaddrs)

    main(distributedconfig)
