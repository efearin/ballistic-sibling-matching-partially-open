import torch
from copy import deepcopy
import contextlib
import numpy as np

class Loss():
    def __init__(self,conf):

        self.conf = deepcopy(conf)
        self.createdistanceandloss()

    def createdistanceandloss(self):

        if self.conf.distance == "l2":
            self.pairdistfunc = lambda x,y: torch.nn.functional.pairwise_distance(x,y, p=2) #loss hesaplarken ikili dist bakarken
            self.allpairdistfunc = lambda anchorembed, negembed: torch.cdist(anchorembed, negembed, p=2) # girdilerin shape'i (batch,embed), çıktı (batchofanchor, batchofneg)
            # #adı negembed kalmış ama herhangi bir embed aslında negative mining için kullanıldığında böyle kullanılıyor diye öyle bıraktım şimdilik
        elif self.conf.distance == "cosine":
            self.pairdistfunc = lambda x, y: 1.0 - torch.nn.functional.cosine_similarity(x, y, dim=1) #loss hesaplarken ikili dist bakarken
            self.allpairdistfunc = lambda anchorembed, negembed: 1.0 - torch.mm(
                torch.nn.functional.normalize(anchorembed, p=2, dim=1),
                torch.nn.functional.normalize(negembed, p=2, dim=1).T
            )
            # OLD # self.allpairdistfunc = lambda anchorembed, negembed: 1-torch.mm(anchorembed, negembed.T)# girdilerin shape'i (batch,embed), çıktı (batchofanchor, batchofneg)
            # #adı negembed kalmış ama herhangi bir embed aslında negative mining için kullanıldığında böyle kullanılıyor diye öyle bıraktım şimdilik

        if self.conf.losstype == "triplet":
            self.lossfunc=  torch.nn.TripletMarginWithDistanceLoss(distance_function=self.pairdistfunc,margin=self.conf.margin)
        elif self.conf.losstype == "contrastive":
            self.lossfunc= lambda anchorembed, posembed, negembed: torch.mean(torch.pow(self.pairdistfunc(anchorembed,posembed), 2) +  torch.pow(torch.clamp(self.conf.margin - self.pairdistfunc(anchorembed,negembed), min=0.0), 2))


    def update(self,losstype=None,margin=None):
        if losstype is not None or margin is not None:
            if losstype is not None and losstype!=self.conf.losstype: self.conf.losstype=losstype
            if margin is not None and margin!=self.conf.margin: self.conf.margin=margin
            self.createdistanceandloss()

    def _compute_dists(self, dist_fn, anchorembed, posembed=None, negembed=None, is_pair=True):
        return_numpy = isinstance(anchorembed, np.ndarray)
        target_device = (
            anchorembed.device
            if isinstance(anchorembed, torch.Tensor)
            else torch.device("cpu")
        )
        target_dtype = (
            anchorembed.dtype
            if isinstance(anchorembed, torch.Tensor)
            else torch.float32
        )

        def _prep(x):
            if x is None:
                return None
            t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=target_dtype)
            if t.device != target_device or t.dtype != target_dtype:
                t = t.to(device=target_device, dtype=target_dtype)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            return t

        a = _prep(anchorembed)
        p = _prep(posembed)
        n = _prep(negembed)

        # PairwiseDistance iki girdinin de aynı (N, D) shape'inde olmasını beklediği için
        # tek vektör (1, D) gelirse kopyasız expand yap
        if is_pair and a.shape[0] > 1:
            if p is not None and p.shape[0] == 1:
                p = p.expand(a.shape[0], -1)
            if n is not None and n.shape[0] == 1:
                n = n.expand(a.shape[0], -1)

        ctx = torch.no_grad() if return_numpy else contextlib.nullcontext()
        with ctx:
            d_pos = dist_fn(a, p) if p is not None else None
            d_neg = dist_fn(a, n) if n is not None else None

        if return_numpy:
            return [
                d_pos.detach().cpu().numpy() if d_pos is not None else None,
                d_neg.detach().cpu().numpy() if d_neg is not None else None,
            ]
        return [d_pos, d_neg]

    def getpairdistance(self, anchorembed, posembed=None, negembed=None):
        """ sıralı olarak hesaplar x'in 1.siyle y'nin birincisi 2. ile 2. şeklinde
            posdist dataset içindeki negativeminingte bunu kullanır
            ya da genel mesafe basmak için embeddinglerin bunu kullan
        inp: (batch,embedsize) şeklinde inputların ikisi de
        out: (batch,) şeklinde outputların ikisi de posdist,negdist"""
        return self._compute_dists(
            self.pairdistfunc, anchorembed, posembed, negembed, is_pair=True
        )

    def getalldistances(self, anchorembed, posembed=None, negembed=None):
        """tüm olası distance çiftlerini hesaplar fataset içindeki hard negative mininglerde negative distanceyi bununla hesapla
            genel distance basmak için getpairdistance kullan bunun diagonalleri zaten onun döndüğü de tüm embedlerin batch'i aynı olduğu zaman
        inp: (batchofanchor,embedsize), (batchofpos,embedsize), (batchofneg,embedsize)
        out: (batchofanchor,batchofpos), (batchofanchor,batchofneg)
            posdist,negdist sırasıyla"""
        return self._compute_dists(
            self.allpairdistfunc, anchorembed, posembed, negembed, is_pair=False
        )


    def __call__(self, anchor, positive=None, negative=None):
        """train test sırasında direkt loss hesaplarken kullanılıyor kolay olsun diye bu direkt batch,embed şeklinde alıyor"""
        return self.lossfunc(anchor, positive, negative)


