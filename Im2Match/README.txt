.sh dosyaları truba için


çalıştırılacak kodlar sırası ile

preprocess ile önce augid hazırla
subset kullanacaksan bu augidnin içinden onu hazırla preprocesssubset ile kullanmayıp direkt augid'yi de kullanabilirsin
train test seti sabitlemek ve özel seçilimler yapmak için subset


configleri ayarla önce bir şey çalıştırmadan
    train/config.py içinden tek çalıştırma için karar verebilirsin ya da default değerleri belirleyebilirsin
    ya da train.py içinde configleri kwargslarla oluşturabilirsin ya da bazı değişiklikler defaultta yapılacaksa yapabilirsin
train.py ile train başlat results/<caseid>/ içinetüm her şeyi yazacak modelleri dataseti çıktıları vs
train sırasında visualizeresults.py çalıştırarak train metriklerini takip edebilirsin
analyze.py çalıştır trainid'deki modeli analiz etsin performans metriklerini çıkarsın results/<caseid>/analysis içine
birden fazla modelin kıyaslamasını yapmak için modelcompare.py çalıştır modelcompare/ içine kıyasına ilişkin klasör açıp yazıcak içine