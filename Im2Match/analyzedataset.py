
"""
dataseti analiz etmek için bu da
bunu yapmadan önce preprocess çalıştırılmış ve prepared altında analizin yapılacağı id'de klasör içinde
sistergraph.gml ve metadata_raw oluşturulmuş olmalı
"""
from datasetanalysis.sistersfromdirfferentcaliberscheck import sistersfromdirfferentcaliberscheck
from datasetanalysis.featurestats import getstatsbyfeature
from datasetanalysis.timediffamongsisters import gettimediffdistributions

#gettimediffdistributions(augid=20)
getstatsbyfeature(20,"caliber")
sistersfromdirfferentcaliberscheck(50)
"""
calibercheck
augid 30 ile elde edilen sonuç aşağıdaki gibi 116 1000 ve 200 tüm hepsi var bu augid 30'da
sisters with different calibers:
{'HIDDEN', 'HIDDEN'}: {'.45 Auto', '.45 Colt'} 1000lik sette """