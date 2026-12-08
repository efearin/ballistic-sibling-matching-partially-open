import torch.nn as nn
from collections import OrderedDict

def getdensenetconvmodel():

    from torchvision.models.densenet import _DenseBlock, _Transition

    features = nn.Sequential(OrderedDict([
        # 1. GİRİŞ: 4 Kanal -> 64 Kanal | 81x81 -> 40x40
        ('conv0', nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=False)),
        ('norm0', nn.BatchNorm2d(64)),
        ('relu0', nn.ReLU(inplace=True)),
        # HATA DÜZELTME 1: Orijinal modelinizdeki "maxpoolparam" kernel=2, stride=2, padding=0 şeklindeydi.
        # Eğer kernel=3, padding=1 yaparsanız 81x81 giriş 41x41'e düşer, 40x40 olmaz!
        ('pool0', nn.MaxPool2d(kernel_size=2, stride=2, padding=0)),

        # 2. BLOK 1: 64 Kanal -> 128 Kanal | 40x40 -> 20x20
        ('denseblock1', _DenseBlock(num_layers=4, num_input_features=64, bn_size=4, growth_rate=32, drop_rate=0)),
        # HATA DÜZELTME 2: 64 + (4 * 32) = 192 kanal çıkar. Bu yüzden num_input_features 192 olmalıdır.
        ('transition1', _Transition(num_input_features=192, num_output_features=128)),

        # 3. BLOK 2: 128 Kanal -> 256 Kanal | 20x20 -> 10x10
        ('denseblock2', _DenseBlock(num_layers=4, num_input_features=128, bn_size=4, growth_rate=32, drop_rate=0)),
        # HATA DÜZELTME 3: 128 + (6 * 32) = 320 kanal çıkar. Bu yüzden num_input_features 320 olmalıdır.
        ('transition2', _Transition(num_input_features=256, num_output_features=256)),

        # 4. BLOK 3: 256 -> 384 -> 256 Kanal | 10x10 -> 5x5
        ('denseblock3', _DenseBlock(num_layers=4, num_input_features=256, bn_size=4, growth_rate=32, drop_rate=0)),
        # HATA DÜZELTME 4: 256 + (4 * 32) = 384 kanal çıkar. Bu yüzden num_input_features 384 olmalıdır.
        ('transition3', _Transition(num_input_features=384, num_output_features=256)),

        # Son normalizasyon ve aktivasyon
        ('norm5', nn.BatchNorm2d(256)),
        ('relu5', nn.ReLU(inplace=True)),

        # Final çıkışı: 256 x 5 x 5 = 6400 (Tam bağlatılı katmanlara sorunsuz girer)
        ("out_flatten", nn.Flatten(start_dim=1))
    ]))

    # features = nn.Sequential(OrderedDict([
    #     # 1. GİRİŞ: 4 Kanal -> 64 Kanal | 81x81 -> 40x40
    #     ('conv0', nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=False)),
    #     ('norm0', nn.BatchNorm2d(64)),
    #     ('relu0', nn.ReLU(inplace=True)),
    #     ('pool0', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
    #
    #     # 2. BLOK 1: 64 Kanal -> 128 Kanal | 40x40 -> 20x20
    #     ('denseblock1', _DenseBlock(num_layers=4, num_input_features=64, bn_size=4, growth_rate=16, drop_rate=0)),
    #     ('transition1', _Transition(num_input_features=128, num_output_features=128)),
    #
    #     # 3. BLOK 2: 128 Kanal -> 256 Kanal | 20x20 -> 10x10
    #     ('denseblock2', _DenseBlock(num_layers=8, num_input_features=128, bn_size=4, growth_rate=16, drop_rate=0)),
    #     ('transition2', _Transition(num_input_features=256, num_output_features=256)),
    #
    #     # 4. BLOK 3: 256 -> 352 -> 256 Kanal | 10x10 -> 5x5
    #     ('denseblock3', _DenseBlock(num_layers=6, num_input_features=256, bn_size=4, growth_rate=16, drop_rate=0)),
    #     ('transition3', _Transition(num_input_features=352, num_output_features=256)),
    #
    #     # Son normalizasyon ve aktivasyon (Ağın sağlığı için önemlidir)
    #     ('norm5', nn.BatchNorm2d(256)),
    #     ('relu5', nn.ReLU(inplace=True)),
    #
    #     ("out_flatten", nn.Flatten(start_dim=1))
    #
    # ]))

    return features