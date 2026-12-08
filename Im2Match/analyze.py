import sys
import os


# Mevcut dosyanın bulunduğu dizinin bir üstünü path'e ekle Im2Match. şeklinde erişebilmek için
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.analyzer import Analyzer
from analysis.foldanalyzer import Foldanalyzer
from analysis.filteredanalyzer import FilteredAnalyzer

"""
meğitilmiş modeli analiz etmek için bu 
tek bir trainid nin analizlerini çıkarıyor kıyaslama istiyorsan modelcompare kullan
"""


#Analyzer(istest=False,trainid=99999, analyseon=[("trainid",99999,"trainsisters.pkl")])()

#Analyzer(istest=False,trainid=19, analyseon=[("augid",200)], analysisid=0)()
#Analyzer(istest=False,trainid=19, analyseon=[("trainid",19,"testsisters.pkl")], analysisid=5)()
# Analyzer(istest=False,trainid=2000, analyseon=[("trainid",2000,"testsisters.pkl"),("trainid",2000,"trainsisters.pkl"),("trainid",2000,"valsisters.pkl")], analysisid=1)()
# Analyzer(istest=False,trainid=2001, analyseon=[("trainid",2000,"testsisters.pkl"),("trainid",2000,"trainsisters.pkl"),("trainid",2000,"valsisters.pkl")], analysisid=1)()
# Analyzer(istest=False,trainid=2002, analyseon=[("trainid",2000,"testsisters.pkl"),("trainid",2000,"trainsisters.pkl"),("trainid",2000,"valsisters.pkl")], analysisid=1)()
# Analyzer(istest=False,trainid=2003, analyseon=[("trainid",2000,"testsisters.pkl"),("trainid",2000,"trainsisters.pkl"),("trainid",2000,"valsisters.pkl")], analysisid=1)()
#Analyzer(istest=False, trainid="2020",analyseon=[("trainid",2020,"trainsisters.pkl")] )()
#Foldanalyzer(istest=False,trainid=99999, analysisid=0)()
Analyzer(istest=False, trainid="2020")()
#Analyzer(istest=False, trainid="99999" )()

if __name__ == "__main__":
    pass
    #Analyzer(istest=False, trainid="2020" )()
    #Foldanalyzer(istest=False,trainid=99999, analysisid=0)()




#Analyzer(istest=False,trainid=15, analyseon=[("augid",200)], analysisid=0)()

#Analyzer(istest=False,trainid=50, analyseon=[("trainid",50,"testsisters.pkl")], analysisid=1)()
#Analyzer(istest=False,trainid=51, analyseon=[("trainid",50,"testsisters.pkl")], analysisid=1)()
#Analyzer(istest=False,trainid=52, analyseon=[("trainid",50,"testsisters.pkl")], analysisid=1)()
#Analyzer(istest=False,trainid=53, analyseon=[("trainid",50,"testsisters.pkl")], analysisid=1)()

#Analyzer(istest=False,trainid=64, analyseon=[("trainid",64,"testsisters.pkl")], analysisid=1)()
#Analyzer(istest=False,trainid=65, analyseon=[("trainid",64,"testsisters.pkl")], analysisid=1)()
#Analyzer(istest=False,trainid=66, analyseon=[("trainid",64,"testsisters.pkl")], analysisid=1)()

#Analyzer(istest=False,trainid=99999, analyseon=[("trainid",99999,"testsisters.pkl"),("trainid",99999,"valsisters.pkl")], analysisid=2)()
#Analyzer(istest=False,trainid=19, analyseon=[("trainid",15,"testsisters.pkl")], analysisid=1)()


#### FILTERED ANALYSIS IF NEEDED ####
#FilteredAnalyzer(filteredanalyseon=[19,1],metafilter="caliber")()
#FilteredAnalyzer(filteredanalyseon=[20,1],metafilter="caliber")()
#FilteredAnalyzer(filteredanalyseon=[99999,2],metafilter="caliber")()

