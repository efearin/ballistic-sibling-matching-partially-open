#addzlayer = 6  # üste ya da alta bu kadar layer ekle fazladan random mesela 2 üste 4 alta gibi
# random olması önemli yoksa bir taraf 0' alışır 21'di layer sayısı gan outun bu 27 yapıyor
# test ederken orjinal görseli al sadece tepeye ekle pad buna vermeden layer olarak
# kalp tepeden taşıyorsa bile tamamlar

# if addzlayer:
#     totop = random.randint(0,addzlayer)
#     tobottom = addzlayer-totop
#     ganim = np.pad(ganim, ((totop, tobottom),(0,0),(0,0)),mode='constant')
#     im = np.pad(im, ((totop, tobottom), (0, 0), (0, 0)), mode='constant')
#     massim = np.pad(massim, ((totop, tobottom), (0, 0), (0, 0)), mode='constant')
#     ganmassim = np.pad(ganmassim, ((totop, tobottom), (0, 0), (0, 0)), mode='constant')
#
