import sys
import os

# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blindresulter.blindresulter import BlindResulter

BlindResulter(istest=False, trainid=64,casepaths=["../dataset_offline/raw/egm_20xmuaddel_Test_Set"],blindresultid=1)()
