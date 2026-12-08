"""
preprocess ile yaratılan bir tane augid'nin subsetini oluşturuyor bu caseid olarak sadece
dataset_offline/preparedsubsets altında bir subsetid klasörü açarak  augid içinden sadece bir kısmın kullanılmasını sağlar
"""

import sys
import os
import pickle
import time

# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

wholepreprocessstarttime = time.time()

from preprocesssubset.main import main
from Im2Match.train.utils.slack import send

main(baseaugid=70,subsetid=70,procedure="only9x19and7x65-testfrom1000.py",testpercent=0.1,valpercent=0.1)
#main(baseaugid=60,subsetid=60,procedure="only9x19and7x65-testfrom1000.py",testpercent=0.1,valpercent=0.1)

wholepreprocesstime = (time.time() - wholepreprocessstarttime)/60
send(f"Whole preprocesssubset time: {wholepreprocesstime:.2f} minutes")