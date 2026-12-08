import sys
import os

# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""
ÖNEMLİ their distance matrix'te diagonal 0 gelmiyor her zaman bir görselin kendisine mesafesi 0'dan büyük geliyor yani bazen
örnek HIDDEN  HIDDEN    HIDDEN
bir sürü var böyle olan!! yine en yakın kendisine kendisi ama 0 değil!! bir matrix kıyaslamalarında zorla diagonal 0 yapıyoruz

farklı farklı eğitilen modelleri kıyaslama yapıyor
their şeklinde yazıklarımız balistikanın eski teknikleriyle olanlar
tek bir model eğitiminin analizini istiyorsan anlyze kullan
bunu çalıştırmak için kıyaslayacağın modellerin hepsinin önce analyze ile analizinin yapılmış olması lazım
onun içindeki istatistikleri kullanıyor

trainid, analysisid ikilisi verebilirsin ya da filtered olanlardan analiz yapacaksan
trainif, analysisid, metafilter üçlüsü verebilirsin 19, 0, caliber gibi mesela dikkat et kıyaslama yapılacaklar aynı yollardan geçmiş olmalı
"""

from Im2Match.modelcompare.Comparer import Comparer
from Im2Match.modelcompare.Comparer_fold import Comparer_fold


#Comparer([(50,1),(51,1),(52,1),(53,1)])()
#Comparer([("their",),(19,1),(20,1)])()
#Comparer([("their","caliber"),(19,1,"caliber")])()
#Comparer([(20,1,"caliber"),(19,1,"caliber")])()

#Comparer([(64,1),(64,2)])()
#Comparer([(64,1),(69,1)])()
#Comparer([(19,1),(21,1),(22,1),(23,1)])()
#Comparer([(19,5),(20,5)])()
#Comparer([(2000,1),(2001,1),(2002,1),(2003,1)], [("trainid",2000,"testsisters.pkl")])()
#Comparer([(2010,1),(2001,1),(2002,1),(2003,1)], [("trainid",2000,"testsisters.pkl")])()

Comparer_fold([("2010-",-1),("2011-",-1),("2012-",-1),("2013-",-1)])()
