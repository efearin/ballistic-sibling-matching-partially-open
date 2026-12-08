"""
node2cluster projesi lab dışındaki bir makinadan burayı çağırıp lab içerisinde gerekli verilerin dolaşmasını sağlıyor
tek başına bir anlamı yok buranın node2cluster ile çağırılmalı projenin file controllerı bu aslında

spreadfromsinglenode:   folder ya da file
                        bir makinada bir veri var ve o diğer makinalara dağıtılacaksa bunu çağır
                        algoritma şmyle işliyor a makinasında veri mesela a makinasında bu çağırıldı
                        b makinasına veriyi veriyor kalan hedef makinaların yarısını onlara atsın diye b ye veriyor görev olarak
                        kalan yarısı için de aynı işlemi tekrarlıyor b de aynı şekilde attığına yarısını verip kendi kalanlarının deva mediyor
                        bu şekilde yayılıyor

unifyamongnodes:      file olmaz folder
                        tüm makinalarda aynı klasör yollarını unify ediyor bileşimini alıyor
                        a makinasında a parçası b makinasında b parçası varsa işlem bitince a makinasında da a ve b
                        b makinasında da a ve b parçaları oluyor
                        algoritma şöyle çalışıyor verilen yolun içinde .zip uzantılı olmayan tüm veriyi rarlıyor tüm makinalarda
                        sonra cyclic olarak rarlanmış verileri makinadan makinaya geçiriyor ta ki tüm zipler herkeste olana kadar
                        sonra diğer makinalardan gelen zipleri açıyor ve zip dosyalarını ziliyor

filetonext:             unifyamongnodes çağırıyor bunu sadece veri parçasını bir sonraki makinaya geçirmek için sürekli bu çağırılıyor

unifyaugs:              augmentation'ı unify etmek için bu
                        spreadfromsingle node kullanarak tüm augmentation klasörü içindeki auglog dosyalarını allauglogs klasörü açıp içinde atıyor
                        tüm makinalarda tüm augloglar hangi makiadan geldiyse o auglog o makinanın adresi olacak şekilde allauglogs klasöründe oluyor
                        unifyamongnodes ile de inps klasörünün içindeki tüm augmentation .npy file'larını unify ediyor

utils:                  bu aslında kontol projesinden alınma ama burada ve orada fonksiyonlar farklı olabilir
                        neler kullanılmıyorsa silinebilir var olanlar diğer projedekiyle eşlenebilir hatta yapılsa iyi olur
"""