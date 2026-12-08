from torch import nn
import torch

def initweights(model:torch.nn.Sequential):
    """
    modeli verme sequentialları ver buna bir de bunun yerine batch normalization kullanmak lazım asıl o daha iyi sonuç veriyor Im2Loc için
    aralarda relu kullanıyorum o yüzden he initalization ile init yapıyor weightleri
    son katmanda sigmoid kullanıyorsan son katmanda xavier initialization yapıyor yoksa onda da he initalization
    Args:
        model:

    Returns:

    """
    layers = list(model.modules())  # Tüm modülleri al
    num_layers = len(layers)

    for i, layer in enumerate(layers):
        # Eğer katman Linear veya Conv2d ise
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            # Kendinden sonra gelen ilk aktivasyonu bul
            next_activation = None
            for j in range(i + 1, num_layers):
                if isinstance(layers[j], (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU)):
                    next_activation = layers[j]
                    break

            # Eğer bir aktivasyon bulunduysa ona göre initialization yap
            if isinstance(next_activation, nn.Sigmoid):
                torch.nn.init.xavier_uniform_(layer.weight,gain=0.5)
            else:
                # Varsayılan olarak ReLU'ya uygun He initialization
                torch.nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu',a=0.1)

            # Bias her durumda sıfırla
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)