import sys
import os
import pickle
import time

# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Im2Match.preprocess.augmenter import Augmenter
from Im2Match.train.utils.slack import send

wholepreprocessstarttime = time.time()

baseconfpath = None #"../results/19/baseconfs/augmentation-config.dict" #None # "../results/19/baseconfs/augmentation-config.dict" #path or None daha önce yapılmış bir tanesini temel al
if baseconfpath is not None:
    with open(baseconfpath, 'rb') as file:
        baseconf = pickle.load(file)
        baseconf["augid"] = 22
        baseconf["downsizeratio"]=4
        baseconf["augcaseids"] = None
        #üzerinde değişik yapmak istiyorsan baseconf'un burada yap
        # baseconf["rotate"]=90 #baseconf içindeki rotate'i değiştirdik
        ##değişiklikler tamamlandı

        Augmenter(isonline=False,**baseconf).offlineaugment()

else:
    # Augmenter(isonline=False,
    #           istest=False,
    #           augid=60,
    #           downsizeratio=1,
    #           centercroptype="firepin",
    #           includeejector=True,
    #           multipglobally=False,
    #           shiftglobally=False
    #           ).offlineaugment()
    Augmenter(augid=2021, isonline=False, istest=False, numofaug=5,
              inpfiletypes = ["pq.tiff"],centercroptype="firepin",downsizeratio=4,includeejector=False,
              rawpathids=[1000,116,200],).offlineaugment()
    # Augmenter(isonline=False,
    #           istest=False,
    #           augid = 2000,
    #           downsizeratio=4,
    #           numofaug = 9,
    #           rawpathids=[116],
    #           centercroptype="firepin",
    #           inpfiletypes = ["raw/","pq.tiff"],
    #           includeejector=False,
    #           multipglobally=False,
    #           shiftglobally=True
    #           ).offlineaugment()

    # Augmenter(isonline=False,
    #           istest=False,
    #           augid=70,
    #           downsizeratio=1,
    #           numofaug = 2,
    #           centercroptype="firepin",
    #           inpfiletypes = ["pq.tiff"],
    #           includeejector=False,
    #           multipglobally=True,
    #           shiftglobally=True
    #           ).offlineaugment()

wholepreprocesstime = (time.time() - wholepreprocessstarttime)/60
send(f"Whole preprocess time: {wholepreprocesstime:.2f} minutes")